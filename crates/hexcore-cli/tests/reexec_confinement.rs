#![cfg(target_os = "linux")]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};

#[allow(unsafe_code)]
fn run_reexec_request(sandbox_root: &std::path::Path, request_line: &str) -> (i32, String, String) {
    let (mut parent_sock, child_sock) = UnixStream::pair().expect("UnixStream::pair succeeds");
    let raw_child = child_sock.as_raw_fd();

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_hexcore"));
    cmd.env("HEXCORE_SANDBOX_ROOT", sandbox_root)
        .args(["--internal-sandbox-reexec", "--pipe-fd", "5"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    // SAFETY: `pre_exec` runs strictly between `fork` and `exec` using async-signal-safe `dup2`/`fcntl`.
    unsafe {
        cmd.pre_exec(move || {
            if raw_child != 5 && libc::dup2(raw_child, 5) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::fcntl(5, libc::F_SETFD, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let mut child = cmd.spawn().expect("spawn hexcore reexec");
    drop(child_sock);

    let _ = parent_sock.write_all(request_line.as_bytes());
    let _ = parent_sock.flush();

    let mut response = String::new();
    let _ = BufReader::new(&parent_sock).read_line(&mut response);
    let mut stderr_text = String::new();
    if let Some(mut err_pipe) = child.stderr.take() {
        let _ = err_pipe.read_to_string(&mut stderr_text);
    }
    let status = child.wait().expect("wait child");
    (status.code().unwrap_or(-1), response, stderr_text)
}

#[test]
fn closed_pipe_fd_fails_closed_with_exit_78() {
    let status = Command::new(env!("CARGO_BIN_EXE_hexcore"))
        .args(["--internal-sandbox-reexec", "--pipe-fd", "99"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .status()
        .expect("spawn hexcore reexec");
    assert_eq!(status.code(), Some(78));
}

#[test]
fn reexec_confines_process_or_fails_closed_when_landlock_unavailable() {
    let tmp = std::env::temp_dir().join(format!("hexcore-reexec-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("src")).unwrap();
    fs::write(tmp.join("src/sample.txt"), "confined-ok").unwrap();

    if hexcore_sandbox::probe_in_process_confinement_support().is_err() {
        // Containerized or microVM kernel without Landlock LSM enabled: must fail closed (exit 78).
        let (code, _resp, stderr_text) = run_reexec_request(&tmp, "{\"op\":\"ping\"}\n");
        assert_eq!(
            code, 78,
            "missing Landlock LSM must fail closed with exit 78, got {code}: {stderr_text}"
        );
        assert!(
            stderr_text.contains("fail-closed"),
            "expected fail-closed diagnostic on stderr: {stderr_text}"
        );
        let _ = fs::remove_dir_all(&tmp);
        return;
    }

    let (code_ping, resp_ping, err_ping) = run_reexec_request(&tmp, "{\"op\":\"ping\"}\n");
    assert_eq!(code_ping, 0, "ping failed ({err_ping}): {resp_ping}");
    assert!(resp_ping.contains("\"ok\":true"));
    assert!(resp_ping.contains("linux-landlock-seccomp"));

    let (code_read, resp_read, err_read) = run_reexec_request(
        &tmp,
        "{\"op\":\"read_beneath\",\"rel_path\":\"src\\u002fsample.txt\"}\n",
    );
    assert_eq!(
        code_read, 0,
        "read_beneath failed ({err_read}): {resp_read}"
    );
    assert!(resp_read.contains("\"ok\":true"));
    assert!(resp_read.contains("confined-ok"));

    let (code_esc, resp_esc, err_esc) = run_reexec_request(
        &tmp,
        "{\"op\":\"read_beneath\",\"rel_path\":\"../Cargo.toml\"}\n",
    );
    assert_eq!(code_esc, 0, "escape probe failed ({err_esc}): {resp_esc}");
    assert!(resp_esc.contains("\"ok\":false"));
    assert!(resp_esc.contains("PolicyViolation"));

    let (code_net, resp_net, err_net) = run_reexec_request(&tmp, "{\"op\":\"probe_net\"}\n");
    assert_eq!(code_net, 0, "net probe failed ({err_net}): {resp_net}");
    assert!(
        resp_net.contains("\"blocked\":true"),
        "network must be blocked: {resp_net}"
    );

    let _ = fs::remove_dir_all(&tmp);
}
