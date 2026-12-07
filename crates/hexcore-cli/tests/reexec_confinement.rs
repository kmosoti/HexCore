#![cfg(target_os = "linux")]

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};

#[allow(unsafe_code)]
fn run_reexec_request(sandbox_root: &std::path::Path, request_line: &str) -> (i32, String) {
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

    parent_sock
        .write_all(request_line.as_bytes())
        .expect("write reexec request");
    parent_sock.flush().expect("flush reexec request");

    let mut response = String::new();
    let _ = BufReader::new(&parent_sock).read_line(&mut response);
    let status = child.wait().expect("wait child");
    (status.code().unwrap_or(-1), response)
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
fn reexec_confines_process_and_enforces_openat2_and_seccomp() {
    let tmp = std::env::temp_dir().join(format!("hexcore-reexec-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("src")).unwrap();
    fs::write(tmp.join("src/sample.txt"), "confined-ok").unwrap();

    let (code_ping, resp_ping) = run_reexec_request(&tmp, "{\"op\":\"ping\"}\n");
    assert_eq!(code_ping, 0, "ping failed: {resp_ping}");
    assert!(resp_ping.contains("\"ok\":true"));
    assert!(resp_ping.contains("linux-landlock-seccomp"));

    let (code_read, resp_read) = run_reexec_request(
        &tmp,
        "{\"op\":\"read_beneath\",\"rel_path\":\"src/sample.txt\"}\n",
    );
    assert_eq!(code_read, 0, "read_beneath failed: {resp_read}");
    assert!(resp_read.contains("\"ok\":true"));
    assert!(resp_read.contains("confined-ok"));

    let (code_esc, resp_esc) = run_reexec_request(
        &tmp,
        "{\"op\":\"read_beneath\",\"rel_path\":\"../Cargo.toml\"}\n",
    );
    assert_eq!(code_esc, 0, "escape probe failed: {resp_esc}");
    assert!(resp_esc.contains("\"ok\":false"));
    assert!(resp_esc.contains("PolicyViolation"));

    let (code_net, resp_net) = run_reexec_request(&tmp, "{\"op\":\"probe_net\"}\n");
    assert_eq!(code_net, 0, "net probe failed: {resp_net}");
    assert!(
        resp_net.contains("\"blocked\":true"),
        "network must be blocked: {resp_net}"
    );

    let _ = fs::remove_dir_all(&tmp);
}
