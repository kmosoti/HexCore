//! Pre-main process hardening and fail-closed sandbox bootstrap for `hexcore-cli`.

use std::env;
use std::process;

use hexcore_ports::containment::{
    ConfinementAttestation, SandboxBootstrapPort, SandboxConfinedProof, SandboxError,
    SandboxPlatform, attest_sandbox_confined,
};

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
        let status = harden_pre_main().map_err(SandboxError::ConfinementUnavailable)?;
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
pub fn harden_pre_main() -> Result<HardeningStatus, String> {
    let os_vars: Vec<(String, String)> = env::vars_os()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.to_string_lossy().into_owned(),
            )
        })
        .collect();
    verify_loader_env(os_vars.iter().map(|(k, _)| k.as_str()))?;
    let mut status = os_hardening::apply_and_verify()?;
    status.child_env = crate::cli::scrub_child_env_allowlist(
        os_vars.iter().map(|(k, v)| (k.as_str(), v.as_str())),
    );
    Ok(status)
}

/// Fails closed when kernel confinement or hardening cannot initialize (`-> !`).
pub fn fail_closed(reason: &str) -> ! {
    eprintln!("hexcore-cli fatal containment failure (fail-closed): {reason}");
    process::exit(78);
}

/// Dispatches `--internal-sandbox-reexec` in fail-closed mode until OS backend attaches.
pub fn execute_sandbox_reexec(pipe_fd: i32, bootstrap: &mut CliSandboxBootstrap) -> ! {
    if pipe_fd < 3 {
        bootstrap.fail_closed(SandboxError::ConfinementUnavailable(String::from(
            "refusing --internal-sandbox-reexec with stdio pipe descriptor",
        )));
    }
    if let Err(err) = bootstrap.harden_pre_main() {
        bootstrap.fail_closed(err);
    }
    let unmounted_attestation = ConfinementAttestation {
        platform: SandboxPlatform::LinuxBwrapLandlockSeccomp,
        filesystem_restricted: false,
        network_isolated: false,
        syscall_filtered: false,
        ptrace_disabled: bootstrap.status.as_ref().is_some_and(|s| s.ptrace_disabled),
        core_dumps_disabled: bootstrap
            .status
            .as_ref()
            .is_some_and(|s| s.core_dumps_disabled),
        env_secrets_scrubbed: bootstrap
            .status
            .as_ref()
            .is_some_and(|s| s.loader_env_clean),
    };
    match bootstrap.attest_confined(&unmounted_attestation) {
        Err(err) => bootstrap.fail_closed(err),
        Ok(_) => bootstrap.fail_closed(SandboxError::ConfinementUnavailable(String::from(
            "unexpected sandbox attestation without OS confinement backend",
        ))),
    }
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
mod os_hardening {
    use super::HardeningStatus;

    const RLIMIT_CORE: i32 = 4;
    const PR_GET_DUMPABLE: i32 = 3;
    const PR_SET_DUMPABLE: i32 = 4;

    #[repr(C)]
    struct Rlimit {
        rlim_cur: u64,
        rlim_max: u64,
    }

    unsafe extern "C" {
        fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
        fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
        fn prctl(option: i32, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> i32;
    }

    pub fn apply_and_verify() -> Result<HardeningStatus, String> {
        let zero = Rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `zero` is an initialized stack `Rlimit` valid for the `setrlimit` call.
        if unsafe { setrlimit(RLIMIT_CORE, &raw const zero) } != 0 {
            return Err(String::from("setrlimit(RLIMIT_CORE, 0) failed"));
        }

        let mut observed = Rlimit {
            rlim_cur: u64::MAX,
            rlim_max: u64::MAX,
        };
        // SAFETY: `observed` is valid writable stack storage for `getrlimit`.
        if unsafe { getrlimit(RLIMIT_CORE, &raw mut observed) } != 0
            || observed.rlim_cur != 0
            || observed.rlim_max != 0
        {
            return Err(String::from("RLIMIT_CORE failed post-set verification"));
        }

        // SAFETY: `PR_SET_DUMPABLE` takes scalar integer arguments with no pointers.
        if unsafe { prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) } != 0 {
            return Err(String::from("prctl(PR_SET_DUMPABLE, 0) failed"));
        }
        // SAFETY: `PR_GET_DUMPABLE` queries scalar dumpable flag with no pointers.
        if unsafe { prctl(PR_GET_DUMPABLE, 0, 0, 0, 0) } != 0 {
            return Err(String::from("PR_GET_DUMPABLE failed post-set verification"));
        }

        Ok(HardeningStatus {
            core_dumps_disabled: true,
            ptrace_disabled: true,
            loader_env_clean: true,
            child_env: Vec::new(),
        })
    }
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod os_hardening {
    use super::HardeningStatus;

    const RLIMIT_CORE: i32 = 4;
    const PT_DENY_ATTACH: i32 = 31;

    #[repr(C)]
    struct Rlimit {
        rlim_cur: u64,
        rlim_max: u64,
    }

    unsafe extern "C" {
        fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
        fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
        fn ptrace(request: i32, pid: i32, addr: *mut u8, data: i32) -> i32;
    }

    pub fn apply_and_verify() -> Result<HardeningStatus, String> {
        let zero = Rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `zero` is an initialized stack `Rlimit` valid for `setrlimit`.
        if unsafe { setrlimit(RLIMIT_CORE, &raw const zero) } != 0 {
            return Err(String::from("setrlimit(RLIMIT_CORE, 0) failed"));
        }
        let mut observed = Rlimit {
            rlim_cur: u64::MAX,
            rlim_max: u64::MAX,
        };
        // SAFETY: `observed` is valid writable stack storage for `getrlimit`.
        if unsafe { getrlimit(RLIMIT_CORE, &raw mut observed) } != 0 || observed.rlim_cur != 0 {
            return Err(String::from("RLIMIT_CORE failed post-set verification"));
        }
        // SAFETY: `PT_DENY_ATTACH` ignores `addr` (`null`) on macOS.
        if unsafe { ptrace(PT_DENY_ATTACH, 0, core::ptr::null_mut(), 0) } != 0 {
            return Err(String::from("ptrace(PT_DENY_ATTACH) failed"));
        }
        Ok(HardeningStatus {
            core_dumps_disabled: true,
            ptrace_disabled: true,
            loader_env_clean: true,
            child_env: Vec::new(),
        })
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod os_hardening {
    use super::HardeningStatus;

    pub fn apply_and_verify() -> Result<HardeningStatus, String> {
        Err(String::from(
            "pre-main kernel hardening is unimplemented for this target OS",
        ))
    }
}

#[cfg(test)]
mod tests {
    use hexcore_ports::containment::{
        ConfinementAttestation, SandboxBootstrapPort, SandboxError, SandboxPlatform,
    };

    use super::{CliSandboxBootstrap, harden_pre_main, verify_loader_env};

    #[test]
    fn rejects_forbidden_loader_injection_vars() {
        assert!(verify_loader_env(["PATH", "HOME"]).is_ok());
        assert!(verify_loader_env(["PATH", "LD_PRELOAD"]).is_err());
        assert!(verify_loader_env(["DYLD_INSERT_LIBRARIES"]).is_err());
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
