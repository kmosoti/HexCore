//! Deny-by-default OS containment adapter (`openat2`, Landlock LSM, seccomp-BPF, `bwrap`).
//!
//! Provides kernel-enforced beneath-root read opening (`openat2(RESOLVE_BENEATH |
//! RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS)`), pre-main core-dump and ptrace
//! hardening, fail-closed in-process confinement (Landlock LSM + seccomp-BPF
//! including `io_uring` and `socket`/`socketpair` lockdown + verified environment
//! scrubbing), and isolated child execution via `bubblewrap --seccomp` (`OsSandboxPort`).
//!
//! Time complexity:
//! - `harden_process_pre_main`: `O(1)` syscalls (`setrlimit`, `getrlimit`, `prctl`/`ptrace`).
//! - `open_beneath_readonly`: `O(L_path)` kernel path walk in `openat2`.
//! - `confine_current_process`: `O(P + S + E_env)` where `P` is Landlock paths,
//!   `S` is blocked syscalls, and `E_env` is environment variable count.
//! - `LinuxOsSandbox::spawn_confined`: `O(S + B_out)` bounded pipe copy capped at `max_output_bytes`.
//!
//! Space complexity: `O(B_out)` capped stdout/stderr buffers plus `O(S)` BPF instructions.

use std::path::{Path, PathBuf};

pub mod confined_fs;
pub use confined_fs::LinuxConfinedFs;

use hexcore_kernel::lease::ActiveLeaseProof;
use hexcore_ports::containment::{
    ConfinedCommand, ConfinedOutput, ConfinementAttestation, OsSandboxPort, RuntimeGatedProof,
    SandboxConfinedProof, SandboxError, SandboxPlatform,
};

/// Default per-stream cap (`256 KiB`) for confined child stdout and stderr pipes.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 256 * 1024;

/// Non-secret environment variable keys permitted inside an attested confined process.
pub const ALLOWED_CONFINED_ENV_KEYS: &[&str] = &["PATH", "TERM", "LANG", "LC_ALL", "HOME"];

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
mod imp {
    use core::ffi::{c_char, c_int, c_long, c_void};
    use core::mem::size_of;
    use std::env;
    use std::ffi::CString;
    use std::fs::{self, File};
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};

    use super::*;

    const RLIMIT_CORE: c_int = 4;
    const PR_GET_DUMPABLE: c_int = 3;
    const PR_SET_DUMPABLE: c_int = 4;
    const PR_SET_SECCOMP: c_int = 22;
    const PR_SET_NO_NEW_PRIVS: c_int = 38;
    const SECCOMP_MODE_FILTER: usize = 2;

    const F_GETFD: c_int = 1;
    const F_SETFD: c_int = 2;
    const O_RDONLY: c_int = 0;
    const O_CLOEXEC: c_int = 0o200_0000;
    const O_PATH: c_int = 0o1000_0000;

    const RESOLVE_NO_MAGICLINKS: u64 = 0x02;
    const RESOLVE_NO_SYMLINKS: u64 = 0x04;
    const RESOLVE_BENEATH: u64 = 0x08;

    const SYS_OPENAT2: c_long = 437;
    const SYS_LANDLOCK_CREATE_RULESET: c_long = 444;
    const SYS_LANDLOCK_ADD_RULE: c_long = 445;
    const SYS_LANDLOCK_RESTRICT_SELF: c_long = 446;

    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
    const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

    const LANDLOCK_ACCESS_FS_EXECUTE: u64 = 1 << 0;
    const LANDLOCK_ACCESS_FS_READ_FILE: u64 = 1 << 2;
    const LANDLOCK_ACCESS_FS_READ_DIR: u64 = 1 << 3;
    const LANDLOCK_ACCESS_FS_REFER: u64 = 1 << 13;
    const LANDLOCK_ACCESS_FS_TRUNCATE: u64 = 1 << 14;
    const LANDLOCK_ACCESS_NET_BIND_TCP: u64 = 1 << 0;
    const LANDLOCK_ACCESS_NET_CONNECT_TCP: u64 = 1 << 1;

    const FS_ABI1_ALL: u64 = (1 << 13) - 1;
    const FS_READ_EXEC_DIR: u64 =
        LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR;
    const FS_READ_EXEC_FILE: u64 = LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE;
    const FS_RW_ALL: u64 = FS_ABI1_ALL | LANDLOCK_ACCESS_FS_TRUNCATE;

    const EPERM: i32 = 1;
    const ENOENT: i32 = 2;
    const EACCES: i32 = 13;
    const EXDEV: i32 = 18;
    const ENOTDIR: i32 = 20;
    const EISDIR: i32 = 21;
    const ELOOP: i32 = 40;

    const BPF_LD_W_ABS: u16 = 0x20;
    const BPF_JMP_JEQ_K: u16 = 0x15;
    const BPF_RET_K: u16 = 0x06;
    const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
    const SECCOMP_RET_ERRNO_EPERM: u32 = 0x0005_0000 | (EPERM as u32);
    const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;

    #[cfg(target_arch = "x86_64")]
    const EXPECTED_AUDIT_ARCH: u32 = 0xc000_003e;
    #[cfg(target_arch = "aarch64")]
    const EXPECTED_AUDIT_ARCH: u32 = 0xc000_00b7;

    #[cfg(target_arch = "x86_64")]
    const BLOCKED_SYSCALLS: &[u32] = &[
        41,  // socket
        53,  // socketpair
        101, // ptrace
        155, // pivot_root
        165, // mount
        166, // umount2
        175, // init_module
        176, // delete_module
        246, // kexec_load
        248, // add_key
        249, // request_key
        250, // keyctl
        298, // perf_event_open
        313, // finit_module
        320, // kexec_file_load
        321, // bpf
        425, // io_uring_setup (blocks asynchronous kernel worker seccomp bypass)
        426, // io_uring_enter
        427, // io_uring_register
    ];

    #[cfg(target_arch = "aarch64")]
    const BLOCKED_SYSCALLS: &[u32] = &[
        198, // socket
        199, // socketpair
        117, // ptrace
        41,  // pivot_root
        40,  // mount
        39,  // umount2
        105, // init_module
        106, // delete_module
        104, // kexec_load
        217, // add_key
        218, // request_key
        219, // keyctl
        241, // perf_event_open
        273, // finit_module
        294, // kexec_file_load
        280, // bpf
        425, // io_uring_setup (blocks asynchronous kernel worker seccomp bypass)
        426, // io_uring_enter
        427, // io_uring_register
    ];

    #[repr(C)]
    struct Rlimit {
        rlim_cur: u64,
        rlim_max: u64,
    }

    #[repr(C)]
    struct OpenHow {
        flags: u64,
        mode: u64,
        resolve: u64,
    }

    #[repr(C)]
    struct LandlockRulesetAttr {
        handled_access_fs: u64,
        handled_access_net: u64,
    }

    #[repr(C, packed)]
    struct LandlockPathBeneathAttr {
        allowed_access: u64,
        parent_fd: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SockFilter {
        code: u16,
        jt: u8,
        jf: u8,
        k: u32,
    }

    #[repr(C)]
    struct SockFprog {
        len: u16,
        filter: *const SockFilter,
    }

    unsafe extern "C" {
        fn syscall(number: c_long, ...) -> c_long;
        fn prctl(option: c_int, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> c_int;
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
        fn setrlimit(resource: c_int, rlim: *const Rlimit) -> c_int;
        fn getrlimit(resource: c_int, rlim: *mut Rlimit) -> c_int;
    }

    pub fn is_valid_open_fd(fd: i32) -> bool {
        if fd < 3 {
            return false;
        }
        // SAFETY: `F_GETFD` queries descriptor flags without dereferencing any pointer.
        unsafe { fcntl(fd, F_GETFD) >= 0 }
    }

    pub fn harden_process_pre_main() -> Result<(), SandboxError> {
        let zero = Rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `zero` is valid initialized stack storage for `RLIMIT_CORE`.
        if unsafe { setrlimit(RLIMIT_CORE, &raw const zero) } != 0 {
            return Err(SandboxError::ConfinementUnavailable(format!(
                "setrlimit(RLIMIT_CORE, 0) failed: {}",
                std::io::Error::last_os_error()
            )));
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
            return Err(SandboxError::ConfinementUnavailable(String::from(
                "RLIMIT_CORE failed post-set verification",
            )));
        }
        // SAFETY: `PR_SET_DUMPABLE` and `PR_GET_DUMPABLE` take integer arguments only.
        if unsafe { prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) } != 0
            || unsafe { prctl(PR_GET_DUMPABLE, 0, 0, 0, 0) } != 0
        {
            return Err(SandboxError::ConfinementUnavailable(String::from(
                "PR_SET_DUMPABLE verification failed",
            )));
        }
        Ok(())
    }

    pub fn open_beneath_readonly(root: &Path, rel: &str) -> Result<File, SandboxError> {
        let trimmed = rel.trim();
        let clean = trimmed.strip_prefix("./").unwrap_or(trimmed);
        if clean.is_empty()
            || clean == "."
            || clean.starts_with('/')
            || clean.as_bytes().contains(&0)
        {
            return Err(SandboxError::PolicyViolation(format!(
                "unsafe relative path `{rel}`"
            )));
        }

        let canon_root = fs::canonicalize(root).map_err(|e| {
            SandboxError::ConfinementUnavailable(format!(
                "cannot canonicalize sandbox root {}: {e}",
                root.display()
            ))
        })?;
        if !canon_root.is_dir() {
            return Err(SandboxError::ConfinementUnavailable(format!(
                "sandbox root {} is not a directory",
                canon_root.display()
            )));
        }

        let dir_file = File::open(&canon_root).map_err(|e| {
            SandboxError::ConfinementUnavailable(format!(
                "cannot open sandbox root directory {}: {e}",
                canon_root.display()
            ))
        })?;
        let c_rel = CString::new(clean)
            .map_err(|_| SandboxError::PolicyViolation(format!("NUL byte in path `{rel}`")))?;
        let how = OpenHow {
            flags: (O_RDONLY | O_CLOEXEC) as u64,
            mode: 0,
            resolve: RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS,
        };

        // SAFETY: `dir_file` is an open directory fd, `c_rel` is NUL-terminated, and
        // `how` is an initialized `OpenHow` struct matching `size_of::<OpenHow>()`.
        let fd = unsafe {
            syscall(
                SYS_OPENAT2,
                dir_file.as_raw_fd() as c_long,
                c_rel.as_ptr(),
                &raw const how,
                size_of::<OpenHow>(),
            )
        };
        if fd < 0 {
            let os_err = std::io::Error::last_os_error();
            return Err(match os_err.raw_os_error() {
                Some(EXDEV | ELOOP | EACCES | EPERM) => SandboxError::PolicyViolation(format!(
                    "openat2 denied traversal or symlink escape on `{rel}`: {os_err}"
                )),
                Some(ENOENT | ENOTDIR | EISDIR) => {
                    SandboxError::SpawnFailed(format!("path `{rel}` unavailable: {os_err}"))
                }
                _ => SandboxError::ConfinementUnavailable(format!(
                    "openat2 failed on `{rel}`: {os_err}"
                )),
            });
        }

        // SAFETY: `fd >= 0` is a newly opened descriptor returned by `SYS_OPENAT2`.
        Ok(unsafe { File::from_raw_fd(fd as RawFd) })
    }

    pub fn landlock_abi_version() -> Result<i32, SandboxError> {
        // SAFETY: Passing `NULL`, `0`, and `LANDLOCK_CREATE_RULESET_VERSION` queries the ABI.
        let abi = unsafe {
            syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                core::ptr::null::<c_void>(),
                0usize,
                LANDLOCK_CREATE_RULESET_VERSION,
            )
        };
        if abi < 1 {
            return Err(SandboxError::ConfinementUnavailable(format!(
                "Landlock LSM unavailable: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(abi as i32)
    }

    pub fn probe_in_process_confinement_support() -> Result<(), SandboxError> {
        let _abi = landlock_abi_version()?;
        Ok(())
    }

    fn apply_landlock(canon_workspace: &Path, allow_write: bool) -> Result<(), SandboxError> {
        let abi = landlock_abi_version()?;
        let mut handled_fs = FS_ABI1_ALL;
        if abi >= 2 {
            handled_fs |= LANDLOCK_ACCESS_FS_REFER;
        }
        if abi >= 3 {
            handled_fs |= LANDLOCK_ACCESS_FS_TRUNCATE;
        }
        let handled_net = if abi >= 4 {
            LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP
        } else {
            0
        };
        let attr = LandlockRulesetAttr {
            handled_access_fs: handled_fs,
            handled_access_net: handled_net,
        };
        let attr_size = if abi >= 4 {
            size_of::<LandlockRulesetAttr>()
        } else {
            size_of::<u64>()
        };
        // SAFETY: `attr` matches kernel ruleset attr prefix for detected `abi`.
        let ruleset_raw = unsafe {
            syscall(
                SYS_LANDLOCK_CREATE_RULESET,
                &raw const attr,
                attr_size,
                0u32,
            )
        };
        if ruleset_raw < 0 {
            return Err(SandboxError::ConfinementUnavailable(format!(
                "landlock_create_ruleset failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: `ruleset_raw >= 0` is a valid Landlock ruleset descriptor.
        let ruleset = unsafe { OwnedFd::from_raw_fd(ruleset_raw as RawFd) };

        for sys_path in ["/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache"] {
            let p = Path::new(sys_path);
            if !p.exists() {
                continue;
            }
            let Ok(canon) = fs::canonicalize(p) else {
                continue;
            };
            let allowed = if canon.is_dir() {
                FS_READ_EXEC_DIR & handled_fs
            } else {
                FS_READ_EXEC_FILE & handled_fs
            };
            add_landlock_path_rule(&ruleset, &canon, allowed)?;
        }

        let ws_rights = if allow_write {
            FS_RW_ALL & handled_fs
        } else {
            (LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR) & handled_fs
        };
        add_landlock_path_rule(&ruleset, canon_workspace, ws_rights)?;

        // SAFETY: `ruleset` is open and `NO_NEW_PRIVS` was set before this call.
        let restricted = unsafe { syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset.as_raw_fd(), 0u32) };
        if restricted < 0 {
            return Err(SandboxError::ConfinementUnavailable(format!(
                "landlock_restrict_self failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(())
    }

    fn add_landlock_path_rule(
        ruleset: &OwnedFd,
        path: &Path,
        allowed_access: u64,
    ) -> Result<(), SandboxError> {
        let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
            SandboxError::PolicyViolation(format!("NUL byte in path {}", path.display()))
        })?;
        // SAFETY: `c_path` is NUL-terminated; `O_PATH | O_CLOEXEC` requires zero create mode.
        let raw_fd = unsafe { open(c_path.as_ptr(), O_PATH | O_CLOEXEC) };
        if raw_fd < 0 {
            return Err(SandboxError::ConfinementUnavailable(format!(
                "failed to open Landlock path {}: {}",
                path.display(),
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: `raw_fd >= 0` is a freshly opened `O_PATH` descriptor.
        let path_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let rule = LandlockPathBeneathAttr {
            allowed_access,
            parent_fd: path_fd.as_raw_fd(),
        };
        // SAFETY: `ruleset` and `path_fd` are open fds and `rule` is initialized.
        let rc = unsafe {
            syscall(
                SYS_LANDLOCK_ADD_RULE,
                ruleset.as_raw_fd(),
                LANDLOCK_RULE_PATH_BENEATH,
                &raw const rule,
                0u32,
            )
        };
        if rc < 0 {
            return Err(SandboxError::ConfinementUnavailable(format!(
                "landlock_add_rule({}) failed: {}",
                path.display(),
                std::io::Error::last_os_error()
            )));
        }
        Ok(())
    }

    fn build_seccomp_insns() -> Vec<SockFilter> {
        let mut insns = Vec::with_capacity(6 + BLOCKED_SYSCALLS.len());
        // Verify ABI architecture (`seccomp_data.arch` at byte offset 4).
        insns.push(SockFilter {
            code: BPF_LD_W_ABS,
            jt: 0,
            jf: 0,
            k: 4,
        });
        insns.push(SockFilter {
            code: BPF_JMP_JEQ_K,
            jt: 1,
            jf: 0,
            k: EXPECTED_AUDIT_ARCH,
        });
        insns.push(SockFilter {
            code: BPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_KILL_PROCESS,
        });
        // Load syscall number (`seccomp_data.nr` at byte offset 0).
        insns.push(SockFilter {
            code: BPF_LD_W_ABS,
            jt: 0,
            jf: 0,
            k: 0,
        });
        for (idx, &nr) in BLOCKED_SYSCALLS.iter().enumerate() {
            let skip_to_deny = (BLOCKED_SYSCALLS.len() - idx) as u8;
            insns.push(SockFilter {
                code: BPF_JMP_JEQ_K,
                jt: skip_to_deny,
                jf: 0,
                k: nr,
            });
        }
        insns.push(SockFilter {
            code: BPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ALLOW,
        });
        insns.push(SockFilter {
            code: BPF_RET_K,
            jt: 0,
            jf: 0,
            k: SECCOMP_RET_ERRNO_EPERM,
        });
        insns
    }

    fn apply_seccomp_filter() -> Result<(), SandboxError> {
        let insns = build_seccomp_insns();
        let prog = SockFprog {
            len: insns.len() as u16,
            filter: insns.as_ptr(),
        };
        // SAFETY: `prog` points to an initialized valid BPF instruction slice of length `prog.len`.
        if unsafe {
            prctl(
                PR_SET_SECCOMP,
                SECCOMP_MODE_FILTER,
                (&raw const prog) as usize,
                0,
                0,
            )
        } != 0
        {
            return Err(SandboxError::ConfinementUnavailable(format!(
                "prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER) failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        Ok(())
    }

    fn create_seccomp_pipe() -> Result<std::io::PipeReader, SandboxError> {
        let insns = build_seccomp_insns();
        let (rx, mut tx) = std::io::pipe().map_err(|e| {
            SandboxError::ConfinementUnavailable(format!("failed to open seccomp pipe: {e}"))
        })?;
        let byte_len = insns.len() * size_of::<SockFilter>();
        // SAFETY: `SockFilter` is `#[repr(C)]` with initialized fields and zero padding (`u16 + u8 + u8 + u32 = 8 B`).
        let bytes = unsafe { core::slice::from_raw_parts(insns.as_ptr().cast::<u8>(), byte_len) };
        tx.write_all(bytes).map_err(|e| {
            SandboxError::ConfinementUnavailable(format!("failed to write seccomp filter: {e}"))
        })?;
        drop(tx);
        Ok(rx)
    }

    fn attach_bwrap_seccomp_fd(cmd: &mut Command, seccomp_rx: &std::io::PipeReader) {
        let raw_fd = seccomp_rx.as_raw_fd();
        cmd.args(["--seccomp", &raw_fd.to_string()]);
        // SAFETY: `pre_exec` runs between `fork` and `exec` in the child; `fcntl(F_SETFD, 0)`
        // is async-signal-safe and clears `FD_CLOEXEC` only for `bwrap` in the child process.
        unsafe {
            cmd.pre_exec(move || {
                if fcntl(raw_fd, F_SETFD, 0) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    fn verify_env_allowlisted() -> bool {
        env::vars_os().all(|(k, _)| {
            k.to_str()
                .is_some_and(|key| ALLOWED_CONFINED_ENV_KEYS.contains(&key))
        })
    }

    pub fn confine_current_process(
        workspace_root: &Path,
        allow_write: bool,
    ) -> Result<ConfinementAttestation, SandboxError> {
        let canon_ws = fs::canonicalize(workspace_root).map_err(|e| {
            SandboxError::ConfinementUnavailable(format!(
                "cannot canonicalize sandbox workspace {}: {e}",
                workspace_root.display()
            ))
        })?;
        if !canon_ws.is_dir() {
            return Err(SandboxError::ConfinementUnavailable(format!(
                "sandbox workspace {} is not a directory",
                canon_ws.display()
            )));
        }

        harden_process_pre_main()?;
        // SAFETY: `PR_SET_NO_NEW_PRIVS` takes integer arguments only.
        if unsafe { prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
            return Err(SandboxError::ConfinementUnavailable(format!(
                "PR_SET_NO_NEW_PRIVS failed: {}",
                std::io::Error::last_os_error()
            )));
        }

        let env_secrets_scrubbed = verify_env_allowlisted();
        apply_landlock(&canon_ws, allow_write)?;
        apply_seccomp_filter()?;

        Ok(ConfinementAttestation {
            platform: SandboxPlatform::LinuxBwrapLandlockSeccomp,
            filesystem_restricted: true,
            network_isolated: true,
            syscall_filtered: true,
            ptrace_disabled: true,
            core_dumps_disabled: true,
            env_secrets_scrubbed,
        })
    }

    fn append_root_mount(cmd: &mut Command, path: &str) {
        let p = Path::new(path);
        match fs::symlink_metadata(p) {
            Ok(meta) if meta.file_type().is_symlink() => {
                if let Ok(target) = fs::read_link(p) {
                    let target_str = target.to_string_lossy();
                    let rel_target = target_str.strip_prefix('/').unwrap_or(&target_str);
                    cmd.args(["--symlink", rel_target, path]);
                }
            }
            Ok(meta) if meta.is_dir() => {
                cmd.args(["--ro-bind", path, path]);
            }
            _ => {}
        }
    }

    pub fn verify_bwrap_and_kernel(
        bwrap_path: &Path,
    ) -> Result<ConfinementAttestation, SandboxError> {
        harden_process_pre_main()?;
        let _abi = landlock_abi_version()?;
        if !bwrap_path.is_file() {
            return Err(SandboxError::ConfinementUnavailable(format!(
                "bwrap binary not found at {}",
                bwrap_path.display()
            )));
        }
        let seccomp_rx = create_seccomp_pipe()?;
        let mut cmd = Command::new(bwrap_path);
        cmd.args(["--unshare-all", "--die-with-parent", "--clearenv"]);
        cmd.args(["--ro-bind", "/usr", "/usr"]);
        for sys_link in ["/bin", "/lib", "/lib64"] {
            append_root_mount(&mut cmd, sys_link);
        }
        attach_bwrap_seccomp_fd(&mut cmd, &seccomp_rx);
        cmd.args(["--proc", "/proc", "--dev", "/dev", "--", "/usr/bin/true"]);
        let out = cmd.stdin(Stdio::null()).output().map_err(|e| {
            SandboxError::ConfinementUnavailable(format!(
                "failed to launch bwrap probe {}: {e}",
                bwrap_path.display()
            ))
        })?;
        drop(seccomp_rx);
        if !out.status.success() {
            return Err(SandboxError::ConfinementUnavailable(format!(
                "bwrap --unshare-all --seccomp probe failed ({}): {}",
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            )));
        }

        Ok(ConfinementAttestation {
            platform: SandboxPlatform::LinuxBwrapLandlockSeccomp,
            filesystem_restricted: true,
            network_isolated: true,
            syscall_filtered: true,
            ptrace_disabled: true,
            core_dumps_disabled: true,
            env_secrets_scrubbed: true,
        })
    }

    fn read_capped<R: Read + Send>(mut reader: R, cap: usize) -> std::io::Result<(Vec<u8>, bool)> {
        let mut buf = Vec::with_capacity(cap.min(8192));
        let mut handle = reader.by_ref().take((cap as u64).saturating_add(1));
        handle.read_to_end(&mut buf)?;
        let exceeded = buf.len() > cap;
        if exceeded {
            buf.truncate(cap);
        }
        Ok((buf, exceeded))
    }

    pub fn spawn_bwrap_confined(
        bwrap_path: &Path,
        max_output_bytes: usize,
        cmd_spec: &ConfinedCommand,
    ) -> Result<ConfinedOutput, SandboxError> {
        let canon_ws = fs::canonicalize(&cmd_spec.workspace_root).map_err(|e| {
            SandboxError::SpawnFailed(format!(
                "invalid workspace_root `{}`: {e}",
                cmd_spec.workspace_root
            ))
        })?;
        if !canon_ws.is_dir() {
            return Err(SandboxError::SpawnFailed(format!(
                "workspace_root `{}` is not a directory",
                canon_ws.display()
            )));
        }

        let seccomp_rx = create_seccomp_pipe()?;
        let mut cmd = Command::new(bwrap_path);
        cmd.args([
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--ro-bind",
            "/usr",
            "/usr",
        ]);
        for sys_link in ["/bin", "/lib", "/lib64"] {
            append_root_mount(&mut cmd, sys_link);
        }
        let canon_str = canon_ws.to_string_lossy();
        cmd.args(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]);
        cmd.args([
            "--ro-bind",
            &canon_str,
            "/workspace",
            "--chdir",
            "/workspace",
        ]);
        for raw_mask in &cmd_spec.masked_rel_paths {
            let clean = raw_mask
                .trim()
                .trim_start_matches("./")
                .trim_end_matches('/');
            if clean.is_empty() || clean == "." {
                continue;
            }
            if clean.starts_with('/')
                || clean.starts_with('\\')
                || clean.contains('\0')
                || Path::new(clean).components().any(|c| {
                    matches!(
                        c,
                        std::path::Component::ParentDir
                            | std::path::Component::RootDir
                            | std::path::Component::Prefix(_)
                    )
                })
            {
                return Err(SandboxError::PolicyViolation(format!(
                    "unsafe masked relative path `{raw_mask}`"
                )));
            }
            let target = canon_ws.join(clean);
            if let Ok(meta) = fs::symlink_metadata(&target) {
                let mount_dst = format!("/workspace/{clean}");
                if meta.is_dir() {
                    cmd.args(["--tmpfs", &mount_dst]);
                } else {
                    cmd.args(["--ro-bind", "/dev/null", &mount_dst]);
                }
            }
        }
        if Path::new("/etc/ld.so.cache").is_file() {
            cmd.args(["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]);
        }
        if Path::new("/etc/alternatives").is_dir() {
            cmd.args(["--ro-bind", "/etc/alternatives", "/etc/alternatives"]);
        }
        attach_bwrap_seccomp_fd(&mut cmd, &seccomp_rx);
        cmd.arg("--").arg(&cmd_spec.program).args(&cmd_spec.args);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| SandboxError::SpawnFailed(format!("bwrap spawn failed: {e}")))?;
        drop(seccomp_rx);
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| SandboxError::SpawnFailed(String::from("missing stdout pipe")))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| SandboxError::SpawnFailed(String::from("missing stderr pipe")))?;

        let (out_res, err_res) = std::thread::scope(|s| {
            let h_out = s.spawn(|| read_capped(stdout, max_output_bytes));
            let h_err = s.spawn(|| read_capped(stderr, max_output_bytes));
            let o = h_out
                .join()
                .map_err(|_| std::io::Error::other("stdout reader panicked"));
            let e = h_err
                .join()
                .map_err(|_| std::io::Error::other("stderr reader panicked"));
            (o, e)
        });

        let (stdout_bytes, out_exceeded) = out_res
            .and_then(|r| r)
            .map_err(|e| SandboxError::SpawnFailed(format!("stdout pipe read failed: {e}")))?;
        let (stderr_bytes, err_exceeded) = err_res
            .and_then(|r| r)
            .map_err(|e| SandboxError::SpawnFailed(format!("stderr pipe read failed: {e}")))?;

        if out_exceeded || err_exceeded {
            let _ = child.kill();
            let _ = child.wait();
            return Err(SandboxError::OutputLimitExceeded {
                observed_bytes: max_output_bytes.saturating_add(1),
                limit_bytes: max_output_bytes,
            });
        }

        let status = child
            .wait()
            .map_err(|e| SandboxError::SpawnFailed(format!("child wait failed: {e}")))?;

        Ok(ConfinedOutput {
            exit_code: status.code().unwrap_or(-1),
            stdout_preview: String::from_utf8_lossy(&stdout_bytes).into_owned(),
            stderr_preview: String::from_utf8_lossy(&stderr_bytes).into_owned(),
            spilled_handle_id: None,
        })
    }

    pub fn resolve_default_bwrap() -> PathBuf {
        for candidate in ["/usr/bin/bwrap", "/bin/bwrap"] {
            let p = PathBuf::from(candidate);
            if p.is_file() {
                return p;
            }
        }
        PathBuf::from("/usr/bin/bwrap")
    }
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod imp {
    use std::fs::File;
    use std::path::{Path, PathBuf};

    use super::*;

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

    pub fn is_valid_open_fd(_fd: i32) -> bool {
        false
    }

    pub fn harden_process_pre_main() -> Result<(), SandboxError> {
        let zero = Rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `zero` is an initialized stack `Rlimit` valid for `setrlimit`.
        if unsafe { setrlimit(RLIMIT_CORE, &raw const zero) } != 0 {
            return Err(SandboxError::ConfinementUnavailable(String::from(
                "setrlimit(RLIMIT_CORE, 0) failed",
            )));
        }
        let mut observed = Rlimit {
            rlim_cur: u64::MAX,
            rlim_max: u64::MAX,
        };
        // SAFETY: `observed` is valid writable stack storage for `getrlimit`.
        if unsafe { getrlimit(RLIMIT_CORE, &raw mut observed) } != 0 || observed.rlim_cur != 0 {
            return Err(SandboxError::ConfinementUnavailable(String::from(
                "RLIMIT_CORE failed post-set verification",
            )));
        }
        // SAFETY: `PT_DENY_ATTACH` ignores `addr` (`null`) on macOS.
        if unsafe { ptrace(PT_DENY_ATTACH, 0, core::ptr::null_mut(), 0) } != 0 {
            return Err(SandboxError::ConfinementUnavailable(String::from(
                "ptrace(PT_DENY_ATTACH) failed",
            )));
        }
        Ok(())
    }

    pub fn probe_in_process_confinement_support() -> Result<(), SandboxError> {
        Err(SandboxError::ConfinementUnavailable(String::from(
            "Landlock + seccomp confinement requires Linux",
        )))
    }

    pub fn open_beneath_readonly(_root: &Path, _rel: &str) -> Result<File, SandboxError> {
        Err(SandboxError::ConfinementUnavailable(String::from(
            "openat2 RESOLVE_BENEATH confinement requires Linux",
        )))
    }

    pub fn confine_current_process(
        _workspace_root: &Path,
        _allow_write: bool,
    ) -> Result<ConfinementAttestation, SandboxError> {
        Err(SandboxError::ConfinementUnavailable(String::from(
            "Landlock + seccomp confinement requires Linux",
        )))
    }

    pub fn verify_bwrap_and_kernel(
        _bwrap_path: &Path,
    ) -> Result<ConfinementAttestation, SandboxError> {
        Err(SandboxError::ConfinementUnavailable(String::from(
            "Linux OS sandbox backend unavailable on macOS",
        )))
    }

    pub fn spawn_bwrap_confined(
        _bwrap_path: &Path,
        _max_output_bytes: usize,
        _cmd_spec: &ConfinedCommand,
    ) -> Result<ConfinedOutput, SandboxError> {
        Err(SandboxError::ConfinementUnavailable(String::from(
            "Linux OS sandbox backend unavailable on macOS",
        )))
    }

    pub fn resolve_default_bwrap() -> PathBuf {
        PathBuf::from("bwrap")
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod imp {
    use std::fs::File;
    use std::path::{Path, PathBuf};

    use super::*;

    pub fn is_valid_open_fd(_fd: i32) -> bool {
        false
    }

    pub fn harden_process_pre_main() -> Result<(), SandboxError> {
        Err(SandboxError::ConfinementUnavailable(String::from(
            "pre-main kernel hardening is unimplemented for this target OS",
        )))
    }

    pub fn probe_in_process_confinement_support() -> Result<(), SandboxError> {
        Err(SandboxError::ConfinementUnavailable(String::from(
            "Landlock + seccomp confinement requires Linux",
        )))
    }

    pub fn open_beneath_readonly(_root: &Path, _rel: &str) -> Result<File, SandboxError> {
        Err(SandboxError::ConfinementUnavailable(String::from(
            "openat2 RESOLVE_BENEATH confinement requires Linux",
        )))
    }

    pub fn confine_current_process(
        _workspace_root: &Path,
        _allow_write: bool,
    ) -> Result<ConfinementAttestation, SandboxError> {
        Err(SandboxError::ConfinementUnavailable(String::from(
            "Landlock + seccomp confinement requires Linux",
        )))
    }

    pub fn verify_bwrap_and_kernel(
        _bwrap_path: &Path,
    ) -> Result<ConfinementAttestation, SandboxError> {
        Err(SandboxError::ConfinementUnavailable(String::from(
            "Linux OS sandbox backend unavailable on non-Linux target",
        )))
    }

    pub fn spawn_bwrap_confined(
        _bwrap_path: &Path,
        _max_output_bytes: usize,
        _cmd_spec: &ConfinedCommand,
    ) -> Result<ConfinedOutput, SandboxError> {
        Err(SandboxError::ConfinementUnavailable(String::from(
            "Linux OS sandbox backend unavailable on non-Linux target",
        )))
    }

    pub fn resolve_default_bwrap() -> PathBuf {
        PathBuf::from("bwrap")
    }
}

/// Checks that `fd >= 3` refers to a currently open OS file descriptor (`O(1)`).
#[must_use]
pub fn is_valid_open_fd(fd: i32) -> bool {
    imp::is_valid_open_fd(fd)
}

/// Disables core dumps (`RLIMIT_CORE = 0`) and ptrace attach (`PR_SET_DUMPABLE = 0` / `PT_DENY_ATTACH`)
/// with post-set kernel readback verification (`O(1)`).
pub fn harden_process_pre_main() -> Result<(), SandboxError> {
    imp::harden_process_pre_main()
}

/// Probes whether the active kernel supports in-process Landlock + seccomp confinement (`O(1)`).
pub fn probe_in_process_confinement_support() -> Result<(), SandboxError> {
    imp::probe_in_process_confinement_support()
}

/// Opens `rel` strictly beneath `root` using kernel `openat2(RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS)`.
pub fn open_beneath_readonly(root: &Path, rel: &str) -> Result<std::fs::File, SandboxError> {
    imp::open_beneath_readonly(root, rel)
}

/// Confines the current process in-place with `RLIMIT_CORE=0`, `PR_SET_DUMPABLE=0`,
/// `PR_SET_NO_NEW_PRIVS`, Linux Landlock LSM, and a seccomp-BPF syscall filter.
///
/// Sets `env_secrets_scrubbed: true` on the returned attestation *only* when every
/// remaining process environment variable key belongs to [`ALLOWED_CONFINED_ENV_KEYS`].
pub fn confine_current_process(
    workspace_root: &Path,
    allow_write: bool,
) -> Result<ConfinementAttestation, SandboxError> {
    imp::confine_current_process(workspace_root, allow_write)
}

/// Concrete [`OsSandboxPort`] backend backed by `bubblewrap` (`--unshare-all --seccomp`), Landlock, and pipes.
#[derive(Debug, Clone)]
pub struct LinuxOsSandbox {
    bwrap_path: PathBuf,
    max_output_bytes: usize,
}

impl LinuxOsSandbox {
    /// Creates a sandbox backend with explicit `bwrap` binary path and per-stream pipe cap.
    #[must_use]
    pub fn with_bwrap_path(bwrap_path: impl Into<PathBuf>, max_output_bytes: usize) -> Self {
        Self {
            bwrap_path: bwrap_path.into(),
            max_output_bytes: max_output_bytes.max(1),
        }
    }
}

impl Default for LinuxOsSandbox {
    fn default() -> Self {
        Self::with_bwrap_path(imp::resolve_default_bwrap(), DEFAULT_MAX_OUTPUT_BYTES)
    }
}

impl OsSandboxPort for LinuxOsSandbox {
    fn verify_confinement(&self) -> Result<ConfinementAttestation, SandboxError> {
        imp::verify_bwrap_and_kernel(&self.bwrap_path)
    }

    fn spawn_confined(
        &mut self,
        cmd: ConfinedCommand,
        _lease: &ActiveLeaseProof,
        _gate: RuntimeGatedProof,
        _confined: &SandboxConfinedProof,
    ) -> Result<ConfinedOutput, SandboxError> {
        imp::spawn_bwrap_confined(&self.bwrap_path, self.max_output_bytes, &cmd)
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::env;
    use std::fs;
    use std::io::Read;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;

    use hexcore_kernel::lease::LeaseState;
    use hexcore_kernel::ledger::{WorkItemId, WorkerId};
    use hexcore_ports::containment::{
        ConfinedCommand, EvaluatorTier, GateDecision, InterventionVerdict, OsSandboxPort,
        PolicyEvaluator, PolicyGate, ResolvedArgs, SandboxError, attest_sandbox_confined,
    };

    use super::{LinuxOsSandbox, harden_process_pre_main, open_beneath_readonly};

    struct AllowAllRule;

    impl PolicyEvaluator for AllowAllRule {
        fn evaluator_id(&self) -> &'static str {
            "allow-all-test"
        }

        fn tier(&self) -> EvaluatorTier {
            EvaluatorTier::Tier0FastPredicate
        }

        fn evaluate(&mut self, _args: &ResolvedArgs) -> InterventionVerdict {
            InterventionVerdict::Proceed
        }
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let path = env::temp_dir().join(format!("hexcore-sbx-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn pre_main_hardening_succeeds_and_open_beneath_blocks_symlinks_and_traversal() {
        harden_process_pre_main().expect("pre-main hardening succeeds");

        let dir = TempDir::new("openat2");
        let root = dir.path.join("repo");
        let outside = dir.path.join("outside.txt");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        fs::write(&outside, "SECRET=top-secret\n").unwrap();
        symlink(&outside, root.join("src/escape.rs")).unwrap();

        let mut f = open_beneath_readonly(&root, "src/lib.rs").expect("in-tree file opens");
        let mut contents = String::new();
        f.read_to_string(&mut contents).unwrap();
        assert_eq!(contents, "pub fn ok() {}\n");

        assert!(matches!(
            open_beneath_readonly(&root, "../outside.txt"),
            Err(SandboxError::PolicyViolation(_))
        ));
        assert!(matches!(
            open_beneath_readonly(&root, "src/escape.rs"),
            Err(SandboxError::PolicyViolation(_))
        ));
        assert!(matches!(
            open_beneath_readonly(&root, "/etc/passwd"),
            Err(SandboxError::PolicyViolation(_))
        ));
    }

    #[test]
    fn missing_bwrap_fails_closed() {
        let sbx = LinuxOsSandbox::with_bwrap_path("/nonexistent/bwrap-binary", 4096);
        assert!(matches!(
            sbx.verify_confinement(),
            Err(SandboxError::ConfinementUnavailable(_))
        ));
    }

    #[test]
    fn bwrap_confinement_enforces_seccomp_scrubs_env_and_caps_output() {
        let dir = TempDir::new("bwrap");
        fs::write(dir.path.join("hello.txt"), "confined-data\n").unwrap();

        let mut sbx = LinuxOsSandbox::default();
        let Ok(attestation) = sbx.verify_confinement() else {
            assert!(matches!(
                sbx.verify_confinement(),
                Err(SandboxError::ConfinementUnavailable(_))
            ));
            return;
        };

        let confined_proof = attest_sandbox_confined(&attestation).expect("valid attestation");
        let mut lease_state = LeaseState::new(WorkItemId(42));
        let lease_guard = lease_state.claim_lease(WorkerId(1), 0).unwrap();
        let mut gate = PolicyGate::new();
        gate.register(Box::new(AllowAllRule));

        let proof_env = match gate.evaluate(ResolvedArgs {
            tool_name: String::from("spawn"),
            call_id: String::from("c1"),
            canonical_json: String::from("{\"cmd\":\"env\"}"),
        }) {
            GateDecision::Cleared { proof, .. } => proof,
            other => panic!("unexpected gate decision: {other:?}"),
        };

        let out = sbx
            .spawn_confined(
                ConfinedCommand {
                    program: String::from("/usr/bin/env"),
                    args: vec![],
                    workspace_root: dir.path.to_string_lossy().into_owned(),
                    is_mcp_server: false,
                    masked_rel_paths: Vec::new(),
                },
                lease_guard.proof(),
                proof_env,
                &confined_proof,
            )
            .expect("bwrap env succeeds");
        assert_eq!(out.exit_code, 0);
        assert!(!out.stdout_preview.contains("FIREWORKS_API_KEY"));
        assert!(!out.stdout_preview.contains("GITHUB_TOKEN"));

        let mut capped = LinuxOsSandbox::with_bwrap_path(super::imp::resolve_default_bwrap(), 128);
        let proof_cap = match gate.evaluate(ResolvedArgs {
            tool_name: String::from("spawn"),
            call_id: String::from("c2"),
            canonical_json: String::from("{\"cmd\":\"yes\"}"),
        }) {
            GateDecision::Cleared { proof, .. } => proof,
            other => panic!("unexpected gate decision: {other:?}"),
        };
        let overflow = capped.spawn_confined(
            ConfinedCommand {
                program: String::from("/usr/bin/head"),
                args: vec![
                    String::from("-c"),
                    String::from("4096"),
                    String::from("/dev/zero"),
                ],
                workspace_root: dir.path.to_string_lossy().into_owned(),
                is_mcp_server: false,
                masked_rel_paths: Vec::new(),
            },
            lease_guard.proof(),
            proof_cap,
            &confined_proof,
        );
        assert!(matches!(
            overflow,
            Err(SandboxError::OutputLimitExceeded {
                limit_bytes: 128,
                ..
            })
        ));

        fs::create_dir_all(dir.path.join("secrets")).expect("mkdir secrets");
        fs::write(dir.path.join("secrets/api_token.txt"), "top-secret-token\n")
            .expect("write secret");
        let proof_mask = match gate.evaluate(ResolvedArgs {
            tool_name: String::from("spawn"),
            call_id: String::from("c3"),
            canonical_json: String::from("{\"cmd\":\"cat\"}"),
        }) {
            GateDecision::Cleared { proof, .. } => proof,
            other => panic!("unexpected gate decision: {other:?}"),
        };
        let masked_out = sbx
            .spawn_confined(
                ConfinedCommand {
                    program: String::from("/usr/bin/cat"),
                    args: vec![String::from("/workspace/secrets/api_token.txt")],
                    workspace_root: dir.path.to_string_lossy().into_owned(),
                    is_mcp_server: false,
                    masked_rel_paths: vec![String::from("secrets")],
                },
                lease_guard.proof(),
                proof_mask,
                &confined_proof,
            )
            .expect("bwrap masked spawn runs");
        assert_ne!(masked_out.exit_code, 0);
        assert!(!masked_out.stdout_preview.contains("top-secret-token"));

        let _ = lease_guard.commit(&mut lease_state);
    }
}
