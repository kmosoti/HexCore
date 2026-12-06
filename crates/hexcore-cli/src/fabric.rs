//! Persistent `fabric-adapter` JSONL client forwarding HexCore `tool_execution`
//! and `agent_run` observations into a local FabricO11y Spindle daemon.
//!
//! Time complexity: O(1) per emitted observation (bounded JSONL write + reply read).
//! Space complexity: O(1) fixed line buffer per client.

use std::env;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use llm_openai_compat::push_json_escaped;

/// Resolves the default Spindle Unix socket path without hardcoded host paths.
pub fn resolve_spindle_socket(explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(s) = explicit
        && !s.trim().is_empty()
    {
        return Some(PathBuf::from(s.trim()));
    }
    if let Ok(s) = env::var("SPINDLE_SOCKET")
        && !s.trim().is_empty()
    {
        return Some(PathBuf::from(s.trim()));
    }
    if let Ok(runtime) = env::var("XDG_RUNTIME_DIR")
        && !runtime.trim().is_empty()
    {
        let candidate = PathBuf::from(runtime).join("spindle").join("spindle.sock");
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

struct AdapterProc {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    line_buf: String,
    accepted_count: u64,
}

impl AdapterProc {
    fn send_cmd(&mut self, json_line: &str) -> Result<String, String> {
        self.stdin
            .write_all(json_line.as_bytes())
            .and_then(|()| self.stdin.write_all(b"\n"))
            .and_then(|()| self.stdin.flush())
            .map_err(|e| format!("fabric-adapter write failed: {e}"))?;
        self.line_buf.clear();
        let n = self
            .stdout
            .read_line(&mut self.line_buf)
            .map_err(|e| format!("fabric-adapter read failed: {e}"))?;
        if n == 0 {
            return Err(String::from("fabric-adapter closed stdout unexpectedly"));
        }
        let reply = self.line_buf.trim().to_owned();
        if reply.contains("\"error\"") {
            return Err(format!("fabric-adapter error: {reply}"));
        }
        Ok(reply)
    }

    fn record_with_retry(&mut self, data_json: &str) -> Result<(), String> {
        let ts_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let req =
            format!("{{\"command\":\"record\",\"timestamp_ns\":{ts_ns},\"data\":{data_json}}}");
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let reply = self.send_cmd(&req)?;
            if reply.contains("\"accepted\"") {
                self.accepted_count += 1;
                return Ok(());
            }
            if reply.contains("\"contended\"") || reply.contains("\"full\"") {
                if Instant::now() >= deadline {
                    return Err(format!("fabric-adapter admission deadline: {reply}"));
                }
                std::thread::sleep(Duration::from_millis(2));
                continue;
            }
            return Err(format!("fabric-adapter refused observation: {reply}"));
        }
    }
}

/// Thread-safe handle to a single persistent `fabric-adapter` process.
pub struct FabricSink {
    proc: Mutex<AdapterProc>,
    socket: PathBuf,
}

impl FabricSink {
    /// Spawns one persistent `fabric-adapter <socket> <producer>` process.
    pub fn connect(socket: &Path, producer: &str) -> Result<Self, String> {
        let bin = env::var("FABRIC_ADAPTER").unwrap_or_else(|_| String::from("fabric-adapter"));
        let mut child = Command::new(&bin)
            .arg(socket)
            .arg(producer)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to spawn `{bin}` for {}: {e}", socket.display()))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| String::from("fabric-adapter stdin unavailable"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| String::from("fabric-adapter stdout unavailable"))?;
        Ok(Self {
            proc: Mutex::new(AdapterProc {
                child,
                stdin,
                stdout: BufReader::new(stdout),
                line_buf: String::new(),
                accepted_count: 0,
            }),
            socket: socket.to_path_buf(),
        })
    }

    #[must_use]
    pub fn socket(&self) -> &Path {
        &self.socket
    }

    /// Emits a typed `tool_execution` observation to Spindle.
    pub fn record_tool_execution(
        &self,
        tool: &str,
        run_id: &str,
        duration_ns: u128,
        status: &str,
    ) -> Result<(), String> {
        let mut data = String::with_capacity(160);
        data.push_str("{\"kind\":\"tool_execution\",\"tool\":");
        push_json_escaped(&mut data, tool);
        data.push_str(",\"run_id\":");
        push_json_escaped(&mut data, run_id);
        data.push_str(&format!(",\"duration_ns\":{duration_ns},\"status\":"));
        push_json_escaped(&mut data, status);
        data.push('}');
        self.proc
            .lock()
            .map_err(|_| String::from("fabric sink mutex poisoned"))?
            .record_with_retry(&data)
    }

    /// Emits a typed `agent_run` observation to Spindle.
    pub fn record_agent_run(
        &self,
        agent: &str,
        run_id: &str,
        duration_ns: u128,
        status: &str,
    ) -> Result<(), String> {
        let mut data = String::with_capacity(160);
        data.push_str("{\"kind\":\"agent_run\",\"agent\":");
        push_json_escaped(&mut data, agent);
        data.push_str(",\"run_id\":");
        push_json_escaped(&mut data, run_id);
        data.push_str(&format!(",\"duration_ns\":{duration_ns},\"status\":"));
        push_json_escaped(&mut data, status);
        data.push('}');
        self.proc
            .lock()
            .map_err(|_| String::from("fabric sink mutex poisoned"))?
            .record_with_retry(&data)
    }

    /// Flushes all accepted observations into durable Spindle custody and
    /// returns `(accepted_count, raw_custody_receipt_json)`.
    pub fn flush(&self, timeout_ms: u64) -> Result<(u64, String), String> {
        let mut guard = self
            .proc
            .lock()
            .map_err(|_| String::from("fabric sink mutex poisoned"))?;
        let reply = guard.send_cmd(&format!(
            "{{\"command\":\"flush\",\"timeout_ms\":{timeout_ms}}}"
        ))?;
        Ok((guard.accepted_count, reply))
    }
}

impl Drop for FabricSink {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.proc.lock() {
            let _ = guard.child.kill();
            let _ = guard.child.wait();
        }
    }
}
