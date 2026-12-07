//! Pre-main process hardening and fail-closed sandbox bootstrap for `hexcore-cli`.

use std::collections::BTreeSet;
use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process;

use hexcore_ports::containment::{
    ConfinementAttestation, SandboxBootstrapPort, SandboxConfinedProof, SandboxError,
    attest_sandbox_confined,
};
use hexcore_ports::json::{Json, json_quote};

use crate::cli::FORBIDDEN_LOADER_VARS;

/// Concrete `hexcore-cli` implementation of [`SandboxBootstrapPort`].
#[derive(Debug, Default)]
pub struct CliSandboxBootstrap {
    pub status: Option<HardeningStatus>,
}

impl CliSandboxBootstrap {
    /// Creates an uninitialized bootstrap state.
    #[must_use]
    pub const fn new() -> Self {
        Self { status: None }
    }

    /// Validates an OS confinement attestation against [`attest_sandbox_confined`].
    pub fn attest_confined(
        &self,
        att: &ConfinementAttestation,
    ) -> Result<SandboxConfinedProof, SandboxError> {
        attest_sandbox_confined(att)
    }
}

impl SandboxBootstrapPort for CliSandboxBootstrap {
    fn harden_pre_main(&mut self) -> Result<(), SandboxError> {
        let status = harden_pre_main()?;
        self.status = Some(status);
        Ok(())
    }

    fn fail_closed(&self, err: SandboxError) -> ! {
        fail_closed(&format!("{err:?}"))
    }
}

/// Result of pre-thread process hardening checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardeningStatus {
    pub core_dumps_disabled: bool,
    pub ptrace_disabled: bool,
    pub loader_env_clean: bool,
    pub child_env: Vec<(String, String)>,
}

/// Checks an environment variable key iterator for dynamic-linker injection variables (`O(E_env)`).
pub fn verify_loader_env<'a, I>(keys: I) -> Result<(), String>
where
    I: IntoIterator<Item = &'a str>,
{
    for key in keys {
        if FORBIDDEN_LOADER_VARS.contains(&key) {
            return Err(format!("forbidden dynamic-linker variable `{key}` present"));
        }
    }
    Ok(())
}

/// Executes pre-thread binary hardening prior to runtime or executor initialization.
pub fn harden_pre_main() -> Result<HardeningStatus, SandboxError> {
    let os_vars: Vec<(String, String)> = env::vars_os()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.to_string_lossy().into_owned(),
            )
        })
        .collect();
    verify_loader_env(os_vars.iter().map(|(k, _)| k.as_str()))
        .map_err(SandboxError::ConfinementUnavailable)?;
    hexcore_sandbox::harden_process_pre_main()?;
    let child_env = crate::cli::scrub_child_env_allowlist(
        os_vars.iter().map(|(k, v)| (k.as_str(), v.as_str())),
    );
    Ok(HardeningStatus {
        core_dumps_disabled: true,
        ptrace_disabled: true,
        loader_env_clean: true,
        child_env,
    })
}

/// Fails closed when kernel confinement or hardening cannot initialize (`-> !`).
pub fn fail_closed(reason: &str) -> ! {
    eprintln!("hexcore-cli fatal containment failure (fail-closed): {reason}");
    process::exit(78);
}

/// Dispatches `--internal-sandbox-reexec` inside OS confinement (Landlock + seccomp + openat2),
/// failing closed with exit code `78` if the control pipe or kernel confinement fails.
#[allow(unsafe_code)]
pub fn execute_sandbox_reexec(pipe_fd: i32, bootstrap: &mut CliSandboxBootstrap) -> ! {
    if !hexcore_sandbox::is_valid_open_fd(pipe_fd) {
        bootstrap.fail_closed(SandboxError::ConfinementUnavailable(String::from(
            "refusing --internal-sandbox-reexec without valid open pipe descriptor >= 3",
        )));
    }
    if bootstrap.status.is_none()
        && let Err(err) = bootstrap.harden_pre_main()
    {
        bootstrap.fail_closed(err);
    }

    let sandbox_root = env::var_os("HEXCORE_SANDBOX_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));

    // Scrub every environment variable outside CHILD_ENV_ALLOWLIST while still pre-thread
    // so `confine_current_process` verifies a secret-free environment before minting proof.
    let keep: BTreeSet<String> = bootstrap
        .status
        .as_ref()
        .map(|s| s.child_env.iter().map(|(k, _)| k.clone()).collect())
        .unwrap_or_default();
    let keys_to_remove: Vec<String> = env::vars_os()
        .filter_map(|(k, _)| {
            let ks = k.to_string_lossy().into_owned();
            (!keep.contains(&ks)).then_some(ks)
        })
        .collect();
    for key in keys_to_remove {
        // SAFETY: `execute_sandbox_reexec` runs pre-runtime on the single startup thread.
        unsafe {
            env::remove_var(key);
        }
    }

    let attestation = match hexcore_sandbox::confine_current_process(&sandbox_root, false) {
        Ok(att) => att,
        Err(err) => bootstrap.fail_closed(err),
    };
    if let Err(err) = bootstrap.attest_confined(&attestation) {
        bootstrap.fail_closed(err);
    }

    serve_confined_reexec_request(pipe_fd, &sandbox_root, bootstrap)
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn serve_confined_reexec_request(
    pipe_fd: i32,
    sandbox_root: &std::path::Path,
    bootstrap: &CliSandboxBootstrap,
) -> ! {
    use std::fs::File;
    use std::os::fd::FromRawFd;

    // SAFETY: `is_valid_open_fd(pipe_fd)` verified `pipe_fd >= 3` is an open inherited fd.
    let pipe_in = unsafe { File::from_raw_fd(pipe_fd) };
    let mut pipe_out = match pipe_in.try_clone() {
        Ok(f) => f,
        Err(err) => bootstrap.fail_closed(SandboxError::BridgeProtocolError(format!(
            "failed to clone reexec pipe descriptor: {err}"
        ))),
    };

    let mut line = String::new();
    let mut reader = BufReader::new(pipe_in.take(64 * 1024));
    match reader.read_line(&mut line) {
        Ok(0) => bootstrap.fail_closed(SandboxError::BridgeProtocolError(String::from(
            "EOF on confined reexec pipe before request",
        ))),
        Ok(_) => {}
        Err(err) => bootstrap.fail_closed(SandboxError::BridgeProtocolError(format!(
            "failed to read reexec request: {err}"
        ))),
    }

    let response = handle_confined_request(line.trim(), sandbox_root);
    if let Err(err) = pipe_out
        .write_all(response.as_bytes())
        .and_then(|()| pipe_out.flush())
    {
        bootstrap.fail_closed(SandboxError::BridgeProtocolError(format!(
            "failed to write reexec response: {err}"
        )));
    }
    process::exit(0);
}

#[cfg(not(target_os = "linux"))]
fn serve_confined_reexec_request(
    _pipe_fd: i32,
    _sandbox_root: &std::path::Path,
    bootstrap: &CliSandboxBootstrap,
) -> ! {
    bootstrap.fail_closed(SandboxError::ConfinementUnavailable(String::from(
        "confined --internal-sandbox-reexec loop requires Linux",
    )));
}

fn handle_confined_request(req: &str, sandbox_root: &std::path::Path) -> String {
    let parsed = match Json::parse(req) {
        Ok(doc) => doc,
        Err(err) => {
            return format!(
                "{{\"ok\":false,\"error\":{}}}\n",
                json_quote(&format!("invalid JSON request: {err}"))
            );
        }
    };
    let Some(op) = parsed.field("op").and_then(Json::as_str) else {
        return String::from("{\"ok\":false,\"error\":\"missing op\"}\n");
    };
    match op {
        "ping" => String::from("{\"ok\":true,\"platform\":\"linux-landlock-seccomp\"}\n"),
        "read_beneath" => {
            let Some(rel_path) = parsed.field("rel_path").and_then(Json::as_str) else {
                return String::from("{\"ok\":false,\"error\":\"missing rel_path\"}\n");
            };
            match hexcore_sandbox::open_beneath_readonly(sandbox_root, rel_path) {
                Ok(file) => {
                    let mut buf = String::new();
                    match file.take(64 * 1024).read_to_string(&mut buf) {
                        Ok(_) => format!("{{\"ok\":true,\"content\":{}}}\n", json_quote(&buf)),
                        Err(e) => {
                            format!(
                                "{{\"ok\":false,\"error\":{}}}\n",
                                json_quote(&e.to_string())
                            )
                        }
                    }
                }
                Err(err) => {
                    format!(
                        "{{\"ok\":false,\"error\":{}}}\n",
                        json_quote(&format!("{err:?}"))
                    )
                }
            }
        }
        "probe_net" => match std::net::TcpListener::bind("127.0.0.1:0") {
            Ok(_) => String::from("{\"ok\":true,\"blocked\":false}\n"),
            Err(err) => format!(
                "{{\"ok\":false,\"blocked\":true,\"error\":{}}}\n",
                json_quote(&err.to_string())
            ),
        },
        other => format!(
            "{{\"ok\":false,\"error\":{}}}\n",
            json_quote(&format!("unsupported op `{other}`"))
        ),
    }
}

#[cfg(test)]
mod tests {
    use hexcore_ports::containment::{
        ConfinementAttestation, SandboxBootstrapPort, SandboxError, SandboxPlatform,
    };

    use super::{CliSandboxBootstrap, handle_confined_request, harden_pre_main, verify_loader_env};

    #[test]
    fn rejects_forbidden_loader_injection_vars_and_parses_escaped_json_requests() {
        assert!(verify_loader_env(["PATH", "HOME"]).is_ok());
        assert!(verify_loader_env(["PATH", "LD_PRELOAD"]).is_err());
        assert!(verify_loader_env(["DYLD_INSERT_LIBRARIES"]).is_err());

        // Substring spoofing inside an unrelated field must not hijack `op`.
        let spoofed = r#"{"note":"\"op\":\"probe_net\"","op":"ping"}"#;
        let resp = handle_confined_request(spoofed, std::path::Path::new("."));
        assert!(resp.contains("\"platform\":\"linux-landlock-seccomp\""));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pre_main_hardening_disables_coredumps_and_dumpable() {
        let status = harden_pre_main().expect("Linux pre-main hardening must succeed");
        assert!(status.core_dumps_disabled);
        assert!(status.ptrace_disabled);
        assert!(status.loader_env_clean);

        let mut bootstrap = CliSandboxBootstrap::new();
        assert!(bootstrap.harden_pre_main().is_ok());
        assert!(bootstrap.status.is_some());

        let incomplete = ConfinementAttestation {
            platform: SandboxPlatform::LinuxBwrapLandlockSeccomp,
            filesystem_restricted: true,
            network_isolated: false,
            syscall_filtered: true,
            ptrace_disabled: true,
            core_dumps_disabled: true,
            env_secrets_scrubbed: true,
        };
        assert!(matches!(
            bootstrap.attest_confined(&incomplete),
            Err(SandboxError::ConfinementUnavailable(_))
        ));
    }
}
