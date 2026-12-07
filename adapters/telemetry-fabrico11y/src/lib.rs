#![forbid(unsafe_code)]

//! FabricO11y telemetry adapter (`TelemetryPort`) with an in-memory offline
//! sink and a non-blocking bounded-channel `fabric-adapter` pipeline.
//!
//! Time complexity: O(1) amortized enqueue per observation (`sync_channel`
//! `try_send` without blocking the agent loop).
//! Space complexity: O(C + F), where C is the bounded channel capacity and F
//! is `<= 64` flat fields per `json_log`.

use std::env;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hexcore_ports::telemetry::{
    CustodyReceipt, SessionObservation, TelemetryErrorCode, TelemetryPort, TelemetrySinkError,
    ToolObservation, TurnObservation,
};

/// Maximum flat attribute entries allowed per FabricO11y `json_log` payload.
pub const MAX_JSON_LOG_FIELDS: usize = 64;

/// Maximum key length enforced by FabricO11y `json_log` validation.
pub const MAX_JSON_LOG_KEY_BYTES: usize = 256;

/// Default bounded pipeline queue capacity between the agent loop and writer thread.
pub const DEFAULT_PIPELINE_CAPACITY: usize = 1_024;

/// Resolves the Spindle Unix socket path without hardcoded host paths (`O(1)`).
#[must_use]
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

pub use hexcore_ports::json::push_json_escaped;

/// Deterministic offline [`TelemetryPort`] storing every turn, tool, and
/// session observation in memory for assertions.
#[derive(Debug, Default)]
pub struct InMemoryTelemetrySink {
    turns: Mutex<Vec<TurnObservation>>,
    tools: Mutex<Vec<ToolObservation>>,
    sessions: Mutex<Vec<SessionObservation>>,
    seq: AtomicU64,
}

impl InMemoryTelemetrySink {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn turns(&self) -> Vec<TurnObservation> {
        self.turns.lock().map(|g| g.clone()).unwrap_or_default()
    }

    #[must_use]
    pub fn tools(&self) -> Vec<ToolObservation> {
        self.tools.lock().map(|g| g.clone()).unwrap_or_default()
    }

    #[must_use]
    pub fn sessions(&self) -> Vec<SessionObservation> {
        self.sessions.lock().map(|g| g.clone()).unwrap_or_default()
    }

    fn next_receipt(&self) -> CustodyReceipt {
        let sequence_id = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        CustodyReceipt {
            accepted: true,
            sequence_id,
            queue_wait_ns: 0,
            dropped_backpressure: false,
            error: None,
        }
    }
}

impl TelemetryPort for InMemoryTelemetrySink {
    fn record_turn(&self, obs: &TurnObservation) -> CustodyReceipt {
        if let Ok(mut g) = self.turns.lock() {
            g.push(obs.clone());
        }
        self.next_receipt()
    }

    fn record_tool(&self, obs: &ToolObservation) -> CustodyReceipt {
        if let Ok(mut g) = self.tools.lock() {
            g.push(obs.clone());
        }
        self.next_receipt()
    }

    fn record_session(&self, obs: &SessionObservation) -> CustodyReceipt {
        if let Ok(mut g) = self.sessions.lock() {
            g.push(obs.clone());
        }
        self.next_receipt()
    }

    fn flush(&self) -> Result<u64, TelemetrySinkError> {
        Ok(self.seq.load(Ordering::Relaxed))
    }
}

/// Line-oriented command transport to `fabric-adapter` (or an offline fake).
pub trait LineTransport: Send {
    fn send_cmd(&mut self, json_line: &str) -> Result<String, String>;
}

struct FabricAdapterTransport {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    line_buf: String,
}

impl FabricAdapterTransport {
    fn spawn(socket: &Path, producer: &str) -> Result<Self, String> {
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
            child,
            stdin,
            stdout: BufReader::new(stdout),
            line_buf: String::new(),
        })
    }
}

impl LineTransport for FabricAdapterTransport {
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
}

impl Drop for FabricAdapterTransport {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

enum PipelineMsg {
    Record {
        timestamp_ns: u128,
        data_json: String,
    },
    Flush(mpsc::SyncSender<Result<u64, String>>),
    Shutdown,
}

/// Non-blocking bounded-channel [`TelemetryPort`] shipping typed `agent_run`,
/// `tool_execution`, `json_log`, and `metric` payloads to FabricO11y Spindle.
pub struct FabricSpindlePipeline {
    tx: Option<SyncSender<PipelineMsg>>,
    worker: Option<JoinHandle<()>>,
    socket: PathBuf,
    queued_seq: AtomicU64,
    dropped_backpressure: AtomicU64,
    last_error: Arc<Mutex<Option<String>>>,
}

impl FabricSpindlePipeline {
    /// Connects to a running local Spindle daemon via `fabric-adapter` (`O(1)`).
    pub fn connect(socket: &Path, producer: &str) -> Result<Self, String> {
        let transport = FabricAdapterTransport::spawn(socket, producer)?;
        Ok(Self::with_transport(
            Box::new(transport),
            socket.to_path_buf(),
            DEFAULT_PIPELINE_CAPACITY,
        ))
    }

    /// Constructs a pipeline around an explicit [`LineTransport`] and channel
    /// capacity for offline testing.
    #[must_use]
    pub fn with_transport(
        transport: Box<dyn LineTransport>,
        socket: PathBuf,
        capacity: usize,
    ) -> Self {
        let cap = capacity.max(1);
        let (tx, rx) = mpsc::sync_channel::<PipelineMsg>(cap);
        let last_error = Arc::new(Mutex::new(None));
        let err_ref = Arc::clone(&last_error);
        let worker = thread::spawn(move || {
            run_writer_loop(transport, rx, err_ref);
        });
        Self {
            tx: Some(tx),
            worker: Some(worker),
            socket,
            queued_seq: AtomicU64::new(0),
            dropped_backpressure: AtomicU64::new(0),
            last_error,
        }
    }

    #[must_use]
    pub fn socket(&self) -> &Path {
        &self.socket
    }

    #[must_use]
    pub fn dropped_backpressure(&self) -> u64 {
        self.dropped_backpressure.load(Ordering::Relaxed)
    }

    fn enqueue_data(&self, data_json: String) -> CustodyReceipt {
        let seq = self.queued_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let t0 = Instant::now();
        let Some(tx) = &self.tx else {
            return CustodyReceipt {
                accepted: false,
                sequence_id: seq,
                queue_wait_ns: 0,
                dropped_backpressure: false,
                error: Some(String::from("telemetry pipeline shut down")),
            };
        };
        let timestamp_ns = now_ns();
        let res = tx.try_send(PipelineMsg::Record {
            timestamp_ns,
            data_json,
        });
        let queue_wait_ns = t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        match res {
            Ok(()) => CustodyReceipt {
                accepted: true,
                sequence_id: seq,
                queue_wait_ns,
                dropped_backpressure: false,
                error: self.last_error.lock().ok().and_then(|g| g.clone()),
            },
            Err(TrySendError::Full(_)) => {
                self.dropped_backpressure.fetch_add(1, Ordering::Relaxed);
                CustodyReceipt {
                    accepted: false,
                    sequence_id: seq,
                    queue_wait_ns,
                    dropped_backpressure: true,
                    error: Some(String::from("telemetry channel full")),
                }
            }
            Err(TrySendError::Disconnected(_)) => CustodyReceipt {
                accepted: false,
                sequence_id: seq,
                queue_wait_ns,
                dropped_backpressure: false,
                error: Some(String::from("telemetry worker disconnected")),
            },
        }
    }
}

impl TelemetryPort for FabricSpindlePipeline {
    fn record_turn(&self, obs: &TurnObservation) -> CustodyReceipt {
        let mut receipt = match encode_turn_log_json(obs) {
            Ok(log_json) => self.enqueue_data(log_json),
            Err(e) => CustodyReceipt {
                accepted: false,
                error: Some(e),
                ..CustodyReceipt::default()
            },
        };
        for metric_json in encode_turn_metrics_json(obs) {
            receipt = receipt.merge(self.enqueue_data(metric_json));
        }
        receipt
    }

    fn record_tool(&self, obs: &ToolObservation) -> CustodyReceipt {
        let status = if obs.policy_denied {
            "cancelled"
        } else if obs.ok {
            "ok"
        } else {
            "error"
        };
        let mut trace_json = String::with_capacity(192);
        trace_json.push_str("{\"kind\":\"tool_execution\",\"tool\":");
        push_json_escaped(&mut trace_json, &obs.tool_name);
        trace_json.push_str(",\"run_id\":");
        push_json_escaped(&mut trace_json, &obs.run_id);
        trace_json.push_str(&format!(",\"duration_ns\":{},\"status\":", obs.duration_ns));
        push_json_escaped(&mut trace_json, status);
        trace_json.push('}');

        let mut receipt = self.enqueue_data(trace_json);
        match encode_tool_log_json(obs) {
            Ok(log_json) => receipt = receipt.merge(self.enqueue_data(log_json)),
            Err(e) => {
                receipt = receipt.merge(CustodyReceipt {
                    accepted: false,
                    error: Some(e),
                    ..CustodyReceipt::default()
                });
            }
        }
        receipt
    }

    fn record_session(&self, obs: &SessionObservation) -> CustodyReceipt {
        let status = if obs.ok { "ok" } else { "error" };
        let mut trace_json = String::with_capacity(192);
        trace_json.push_str("{\"kind\":\"agent_run\",\"agent\":");
        push_json_escaped(&mut trace_json, &obs.work_item_id);
        trace_json.push_str(",\"run_id\":");
        push_json_escaped(&mut trace_json, &obs.run_id);
        trace_json.push_str(&format!(",\"duration_ns\":{},\"status\":", obs.duration_ns));
        push_json_escaped(&mut trace_json, status);
        trace_json.push('}');

        let mut receipt = self.enqueue_data(trace_json);
        match encode_session_log_json(obs) {
            Ok(log_json) => receipt = receipt.merge(self.enqueue_data(log_json)),
            Err(e) => {
                receipt = receipt.merge(CustodyReceipt {
                    accepted: false,
                    error: Some(e),
                    ..CustodyReceipt::default()
                });
            }
        }
        match encode_metric_json(
            "hexcore.session.cost_micro_usd",
            "micro_usd",
            obs.cost_micro_usd as f64,
            "counter",
        ) {
            Ok(cost_metric) => receipt = receipt.merge(self.enqueue_data(cost_metric)),
            Err(e) => {
                receipt = receipt.merge(CustodyReceipt {
                    accepted: false,
                    error: Some(e),
                    ..CustodyReceipt::default()
                });
            }
        }
        receipt
    }

    fn flush(&self) -> Result<u64, TelemetrySinkError> {
        let Some(tx) = &self.tx else {
            return Err(TelemetrySinkError {
                code: TelemetryErrorCode::Disconnected,
                detail: String::from("telemetry pipeline shut down"),
            });
        };
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        tx.send(PipelineMsg::Flush(ack_tx))
            .map_err(|_| TelemetrySinkError {
                code: TelemetryErrorCode::Disconnected,
                detail: String::from("telemetry worker disconnected before flush"),
            })?;
        ack_rx
            .recv_timeout(Duration::from_secs(10))
            .map_err(|e| TelemetrySinkError {
                code: TelemetryErrorCode::Timeout,
                detail: format!("telemetry flush wait failed: {e}"),
            })?
            .map_err(|detail| TelemetrySinkError {
                code: TelemetryErrorCode::Disconnected,
                detail,
            })
    }
}

impl Drop for FabricSpindlePipeline {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(PipelineMsg::Shutdown);
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn run_writer_loop(
    mut transport: Box<dyn LineTransport>,
    rx: mpsc::Receiver<PipelineMsg>,
    last_error: Arc<Mutex<Option<String>>>,
) {
    let mut accepted_count: u64 = 0;
    while let Ok(msg) = rx.recv() {
        match msg {
            PipelineMsg::Record {
                timestamp_ns,
                data_json,
            } => {
                let cmd = format!(
                    "{{\"command\":\"record\",\"timestamp_ns\":{timestamp_ns},\"data\":{data_json}}}"
                );
                match record_with_retry(&mut *transport, &cmd) {
                    Ok(()) => accepted_count += 1,
                    Err(e) => {
                        if let Ok(mut g) = last_error.lock() {
                            *g = Some(e);
                        }
                    }
                }
            }
            PipelineMsg::Flush(ack) => {
                let res = transport
                    .send_cmd("{\"command\":\"flush\",\"timeout_ms\":5000}")
                    .and_then(|_| {
                        if accepted_count == 0
                            && let Ok(g) = last_error.lock()
                            && let Some(err) = g.as_ref()
                        {
                            return Err(err.clone());
                        }
                        Ok(accepted_count)
                    });
                let _ = ack.send(res);
            }
            PipelineMsg::Shutdown => {
                let _ = transport.send_cmd("{\"command\":\"flush\",\"timeout_ms\":2000}");
                break;
            }
        }
    }
}

fn record_with_retry(transport: &mut dyn LineTransport, json_line: &str) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let reply = transport.send_cmd(json_line)?;
        if reply.contains("\"accepted\"") {
            return Ok(());
        }
        if reply.contains("\"contended\"") || reply.contains("\"full\"") {
            if Instant::now() >= deadline {
                return Err(format!("fabric-adapter admission deadline: {reply}"));
            }
            thread::sleep(Duration::from_millis(2));
            continue;
        }
        return Err(format!("fabric-adapter refused observation: {reply}"));
    }
}

fn now_ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}

struct JsonLogBuilder {
    buf: String,
    count: usize,
}

impl JsonLogBuilder {
    fn new() -> Self {
        Self {
            buf: String::from("{\"kind\":\"json_log\",\"fields\":{"),
            count: 0,
        }
    }

    fn validate_key(key: &str) -> Result<(), String> {
        if key.is_empty() || key.len() > MAX_JSON_LOG_KEY_BYTES || key.contains('\0') {
            return Err(format!("invalid json_log field key `{key}`"));
        }
        Ok(())
    }

    fn push_raw(&mut self, key: &str, raw_val: &str) -> Result<(), String> {
        Self::validate_key(key)?;
        if self.count >= MAX_JSON_LOG_FIELDS {
            return Err(format!(
                "json_log field count exceeds FabricO11y max of {MAX_JSON_LOG_FIELDS}"
            ));
        }
        if self.count > 0 {
            self.buf.push(',');
        }
        push_json_escaped(&mut self.buf, key);
        self.buf.push(':');
        self.buf.push_str(raw_val);
        self.count += 1;
        Ok(())
    }

    fn str_field(&mut self, key: &str, val: &str) -> Result<(), String> {
        let sanitized = val.replace('\0', " ");
        let mut encoded = String::with_capacity(sanitized.len() + 2);
        push_json_escaped(&mut encoded, &sanitized);
        self.push_raw(key, &encoded)
    }

    fn u64_field(&mut self, key: &str, val: u64) -> Result<(), String> {
        self.push_raw(key, &val.to_string())
    }

    fn bool_field(&mut self, key: &str, val: bool) -> Result<(), String> {
        self.push_raw(key, if val { "true" } else { "false" })
    }

    fn finish(mut self) -> String {
        self.buf.push_str("}}");
        self.buf
    }
}

fn encode_metric_json(
    name: &str,
    unit: &str,
    value: f64,
    metric_type: &str,
) -> Result<String, String> {
    if !value.is_finite() {
        return Err(format!("non-finite metric value for `{name}`"));
    }
    if metric_type == "counter" && value < 0.0 {
        return Err(format!("negative counter metric for `{name}`"));
    }
    let mut out = String::with_capacity(160);
    out.push_str("{\"kind\":\"metric\",\"name\":");
    push_json_escaped(&mut out, name);
    out.push_str(",\"unit\":");
    push_json_escaped(&mut out, unit);
    out.push_str(&format!(",\"value\":{value},\"metric_type\":"));
    push_json_escaped(&mut out, metric_type);
    out.push_str(",\"reset\":false}");
    Ok(out)
}

fn encode_tool_log_json(obs: &ToolObservation) -> Result<String, String> {
    let mut b = JsonLogBuilder::new();
    let level = if obs.ok {
        "info"
    } else if obs.policy_denied {
        "warn"
    } else {
        "error"
    };
    b.str_field("level", level)?;
    b.str_field("message", "hexcore.tool")?;
    b.str_field("correlation_id", &obs.correlation_id)?;
    b.str_field("run_id", &obs.run_id)?;
    b.str_field("work_item_id", &obs.work_item_id)?;
    b.u64_field("turn_index", u64::from(obs.turn_index))?;
    b.u64_field("call_index", u64::from(obs.call_index))?;
    b.str_field("tool_name", &obs.tool_name)?;
    b.bool_field("ok", obs.ok)?;
    b.bool_field("policy_denied", obs.policy_denied)?;
    b.u64_field("duration_ns", obs.duration_ns)?;
    b.u64_field("result_bytes", obs.result_bytes as u64)?;
    if let Some(code) = &obs.error_code {
        b.str_field("error_code", code)?;
    }
    Ok(b.finish())
}

fn encode_turn_log_json(obs: &TurnObservation) -> Result<String, String> {
    let mut b = JsonLogBuilder::new();
    let level = if !obs.harness_inefficiencies.is_empty() {
        "warn"
    } else {
        "info"
    };
    let model_list: Vec<&str> = obs
        .model_inefficiencies
        .iter()
        .map(|c| c.as_str())
        .collect();
    let harness_list: Vec<&str> = obs
        .harness_inefficiencies
        .iter()
        .map(|c| c.as_str())
        .collect();

    b.str_field("level", level)?;
    b.str_field("message", "hexcore.turn")?;
    b.str_field("correlation_id", &obs.correlation_id)?;
    b.str_field("run_id", &obs.run_id)?;
    b.str_field("work_item_id", &obs.work_item_id)?;
    b.str_field("provider", &obs.provider)?;
    b.str_field("model", &obs.model)?;
    b.str_field("service_tier", &obs.service_tier)?;
    b.u64_field("turn_index", u64::from(obs.turn_index))?;
    b.str_field("step_phase", &obs.step_phase)?;
    b.u64_field("prefix_digest", obs.prefix_digest)?;
    b.bool_field("prefix_digest_changed", obs.prefix_digest_changed)?;
    b.u64_field("tokens_billed_input", obs.tokens.billed_input)?;
    b.u64_field("tokens_cached_read", obs.tokens.cached_read)?;
    b.u64_field("tokens_uncached_input", obs.tokens.uncached_input)?;
    b.u64_field("tokens_billed_output", obs.tokens.billed_output)?;
    b.u64_field("tokens_reasoning", obs.tokens.reasoning_tokens)?;
    b.u64_field("tokens_visible_output", obs.tokens.visible_output_tokens)?;
    b.u64_field("cache_hit_bps", u64::from(obs.tokens.cache_hit_bps()))?;
    b.u64_field(
        "reasoning_share_bps",
        u64::from(obs.tokens.reasoning_share_bps()),
    )?;
    b.u64_field("ttft_ns", obs.ttft_ns)?;
    b.u64_field("stream_ns", obs.stream_ns)?;
    b.u64_field("sse_frames", u64::from(obs.sse_frames))?;
    b.u64_field("capacity_retries", u64::from(obs.capacity_retries))?;
    b.u64_field("visible_output_chars", obs.visible_output_chars as u64)?;
    b.u64_field("reasoning_chars", obs.reasoning_chars as u64)?;
    b.bool_field("reasoning_preserved", obs.reasoning_preserved_in_payload)?;
    b.u64_field("tool_calls_emitted", u64::from(obs.tool_calls_emitted))?;
    b.str_field("stop_reason", &obs.stop_reason)?;
    b.u64_field("model_inefficiency_count", model_list.len() as u64)?;
    b.u64_field("harness_inefficiency_count", harness_list.len() as u64)?;
    b.str_field("model_inefficiencies", &model_list.join(","))?;
    b.str_field("harness_inefficiencies", &harness_list.join(","))?;
    Ok(b.finish())
}

fn encode_turn_metrics_json(obs: &TurnObservation) -> Vec<String> {
    let specs = [
        (
            "hexcore.tokens.input",
            "tokens",
            obs.tokens.billed_input as f64,
            "counter",
        ),
        (
            "hexcore.tokens.cached_read",
            "tokens",
            obs.tokens.cached_read as f64,
            "counter",
        ),
        (
            "hexcore.tokens.reasoning",
            "tokens",
            obs.tokens.reasoning_tokens as f64,
            "counter",
        ),
        (
            "hexcore.tokens.visible_output",
            "tokens",
            obs.tokens.visible_output_tokens as f64,
            "counter",
        ),
        ("hexcore.turn.ttft_ns", "ns", obs.ttft_ns as f64, "gauge"),
    ];
    specs
        .into_iter()
        .filter_map(|(n, u, v, t)| encode_metric_json(n, u, v, t).ok())
        .collect()
}

fn encode_session_log_json(obs: &SessionObservation) -> Result<String, String> {
    let mut b = JsonLogBuilder::new();
    let level = if obs.ok { "info" } else { "error" };
    let model_list: Vec<&str> = obs
        .model_inefficiencies
        .iter()
        .map(|c| c.as_str())
        .collect();
    let harness_list: Vec<&str> = obs
        .harness_inefficiencies
        .iter()
        .map(|c| c.as_str())
        .collect();

    b.str_field("level", level)?;
    b.str_field("message", "hexcore.session")?;
    b.str_field("correlation_id", &obs.correlation_id)?;
    b.str_field("run_id", &obs.run_id)?;
    b.str_field("work_item_id", &obs.work_item_id)?;
    if let Some(src) = &obs.source_ref {
        b.str_field("source_ref", src)?;
    }
    b.str_field("domain", &obs.domain)?;
    b.str_field("provider", &obs.provider)?;
    b.str_field("model", &obs.model)?;
    b.bool_field("ok", obs.ok)?;
    b.u64_field("turns", u64::from(obs.turns))?;
    b.u64_field("tool_calls", u64::from(obs.tool_calls))?;
    b.u64_field("duration_ns", obs.duration_ns)?;
    b.u64_field("tokens_billed_input", obs.tokens.billed_input)?;
    b.u64_field("tokens_cached_read", obs.tokens.cached_read)?;
    b.u64_field("tokens_uncached_input", obs.tokens.uncached_input)?;
    b.u64_field("tokens_billed_output", obs.tokens.billed_output)?;
    b.u64_field("tokens_reasoning", obs.tokens.reasoning_tokens)?;
    b.u64_field("tokens_visible_output", obs.tokens.visible_output_tokens)?;
    b.u64_field("cache_hit_bps", u64::from(obs.tokens.cache_hit_bps()))?;
    b.u64_field(
        "reasoning_share_bps",
        u64::from(obs.tokens.reasoning_share_bps()),
    )?;
    b.u64_field("verified_citations", u64::from(obs.verified_citations))?;
    b.u64_field("invalid_citations", u64::from(obs.invalid_citations))?;
    b.u64_field("cost_micro_usd", obs.cost_micro_usd)?;
    b.str_field("model_inefficiencies", &model_list.join(","))?;
    b.str_field("harness_inefficiencies", &harness_list.join(","))?;
    Ok(b.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_kernel::telemetry::{
        HarnessInefficiencyClass, ModelInefficiencyClass, TokenBreakdown,
    };

    #[derive(Default)]
    struct MockTransport {
        lines: Arc<Mutex<Vec<String>>>,
        block_first: bool,
        calls: usize,
    }

    impl LineTransport for MockTransport {
        fn send_cmd(&mut self, json_line: &str) -> Result<String, String> {
            self.calls += 1;
            if self.block_first && self.calls == 1 {
                thread::sleep(Duration::from_millis(30));
            }
            if let Ok(mut g) = self.lines.lock() {
                g.push(json_line.to_owned());
            }
            if json_line.contains("\"flush\"") {
                Ok(String::from("{\"status\":\"flushed\"}"))
            } else {
                Ok(String::from("{\"status\":\"accepted\"}"))
            }
        }
    }

    #[test]
    fn in_memory_sink_records_all_three_observation_kinds() {
        let sink = InMemoryTelemetrySink::new();
        let mut obs = TurnObservation {
            correlation_id: String::from("corr-1"),
            run_id: String::from("run-1"),
            work_item_id: String::from("item-1"),
            provider: String::from("fake"),
            model: String::from("fake-model"),
            service_tier: String::from("standard"),
            turn_index: 0,
            step_phase: String::from("InboxChecked"),
            prefix_digest: 42,
            prefix_digest_changed: false,
            tokens: TokenBreakdown::from_provider_usage(100, 80, 40, 25),
            ttft_ns: 1_000,
            stream_ns: 2_000,
            sse_frames: 3,
            capacity_retries: 0,
            visible_output_chars: 120,
            reasoning_chars: 300,
            reasoning_preserved_in_payload: true,
            tool_calls_emitted: 1,
            stop_reason: String::from("ToolUse"),
            model_inefficiencies: vec![ModelInefficiencyClass::RepeatedToolSignature],
            harness_inefficiencies: vec![HarnessInefficiencyClass::ChannelBackpressure],
        };
        assert!(sink.record_turn(&obs).accepted);
        obs.turn_index = 1;
        assert!(sink.record_turn(&obs).accepted);
        assert_eq!(sink.turns().len(), 2);
        assert_eq!(sink.flush(), Ok(2));
    }

    #[test]
    fn json_log_field_count_stays_within_fabrico11y_limit_and_pipeline_flushes() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let transport = MockTransport {
            lines: Arc::clone(&lines),
            block_first: false,
            calls: 0,
        };
        let pipeline =
            FabricSpindlePipeline::with_transport(Box::new(transport), PathBuf::from("mock"), 64);

        let turn = TurnObservation {
            correlation_id: String::from("corr-99"),
            run_id: String::from("run-99"),
            work_item_id: String::from("fabric-epic-224"),
            provider: String::from("fireworks"),
            model: String::from("nemotron"),
            service_tier: String::from("standard"),
            turn_index: 0,
            step_phase: String::from("InboxChecked"),
            prefix_digest: 777,
            prefix_digest_changed: false,
            tokens: TokenBreakdown::from_provider_usage(1000, 750, 500, 300),
            ttft_ns: 50_000,
            stream_ns: 120_000,
            sse_frames: 12,
            capacity_retries: 0,
            visible_output_chars: 400,
            reasoning_chars: 900,
            reasoning_preserved_in_payload: true,
            tool_calls_emitted: 2,
            stop_reason: String::from("ToolUse"),
            model_inefficiencies: Vec::new(),
            harness_inefficiencies: Vec::new(),
        };
        let turn_log = encode_turn_log_json(&turn).expect("turn json");
        assert!(turn_log.contains("\"kind\":\"json_log\""));
        assert!(turn_log.contains("\"message\":\"hexcore.turn\""));

        let r1 = pipeline.record_turn(&turn);
        assert!(r1.accepted);

        let session = SessionObservation {
            correlation_id: String::from("corr-99"),
            run_id: String::from("run-99"),
            work_item_id: String::from("fabric-epic-224"),
            source_ref: Some(String::from("FabricO11y#224")),
            domain: String::from("epic_audit"),
            provider: String::from("fireworks"),
            model: String::from("nemotron"),
            ok: true,
            turns: 1,
            tool_calls: 0,
            duration_ns: 250_000,
            tokens: turn.tokens,
            verified_citations: 3,
            invalid_citations: 0,
            cost_micro_usd: 150,
            model_inefficiencies: Vec::new(),
            harness_inefficiencies: Vec::new(),
            error: None,
        };
        let r2 = pipeline.record_session(&session);
        assert!(r2.accepted);

        let count = pipeline.flush().expect("flush");
        assert!(count >= 8);
        let captured = lines.lock().expect("lines");
        assert!(
            captured
                .iter()
                .any(|l| l.contains("\"kind\":\"agent_run\""))
        );
        assert!(captured.iter().any(|l| l.contains("\"kind\":\"json_log\"")));
        assert!(captured.iter().any(|l| l.contains("\"kind\":\"metric\"")));
        assert!(
            captured
                .iter()
                .filter(|l| l.contains("\"command\":\"record\""))
                .all(|l| !l.contains("\"context\"")),
            "Spindle record envelopes must never include unsupported `context`"
        );
    }

    struct RejectingTransport;
    impl LineTransport for RejectingTransport {
        fn send_cmd(&mut self, json_line: &str) -> Result<String, String> {
            if json_line.contains("\"flush\"") {
                Ok(String::from("{\"receipt\":null}"))
            } else {
                Err(String::from(
                    "fabric-adapter error: {\"error\":\"unknown field\"}",
                ))
            }
        }
    }

    #[test]
    fn flush_surfaces_custody_error_when_zero_records_accepted() {
        let pipeline = FabricSpindlePipeline::with_transport(
            Box::new(RejectingTransport),
            PathBuf::from("mock"),
            16,
        );
        let _ = pipeline.record_tool(&ToolObservation {
            correlation_id: String::from("c"),
            run_id: String::from("r"),
            work_item_id: String::from("w"),
            turn_index: 0,
            call_index: 0,
            tool_name: String::from("read_file_slice"),
            arguments_json: String::from("{}"),
            ok: true,
            policy_denied: false,
            duration_ns: 10,
            result_bytes: 5,
            error_code: None,
        });
        let err = pipeline.flush().unwrap_err();
        assert!(err.detail.contains("unknown field"));
    }

    #[test]
    fn json_log_builder_enforces_64_field_ceiling() {
        let mut b = JsonLogBuilder::new();
        for i in 0..MAX_JSON_LOG_FIELDS {
            b.u64_field(&format!("k_{i}"), i as u64).expect("under cap");
        }
        let err = b.u64_field("overflow", 1).unwrap_err();
        assert!(err.contains("exceeds"));
    }

    #[test]
    fn bounded_pipeline_reports_backpressure_without_blocking_when_full() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let transport = MockTransport {
            lines,
            block_first: true,
            calls: 0,
        };
        let pipeline =
            FabricSpindlePipeline::with_transport(Box::new(transport), PathBuf::from("mock"), 1);

        let tool = ToolObservation {
            correlation_id: String::from("c"),
            run_id: String::from("r"),
            work_item_id: String::from("w"),
            turn_index: 0,
            call_index: 0,
            tool_name: String::from("search_repo"),
            arguments_json: String::from("{}"),
            ok: true,
            policy_denied: false,
            duration_ns: 10,
            result_bytes: 5,
            error_code: None,
        };
        let mut saw_backpressure = false;
        for _ in 0..16 {
            let receipt = pipeline.record_tool(&tool);
            if receipt.dropped_backpressure {
                saw_backpressure = true;
                break;
            }
        }
        assert!(saw_backpressure);
        assert!(pipeline.dropped_backpressure() > 0);
    }
}
