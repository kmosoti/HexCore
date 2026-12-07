//! Kernel-enforced confined filesystem adapter (`LinuxConfinedFs`) implementing
//! [`hexcore_ports::containment::ConfinedFsPort`].
//!
//! Uses Linux `openat2(RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS)`
//! for all read-only file and directory opens, plus mode-preserving (`fstat` -> `fchmod`
//! copying `st_mode & 0o7777`), crash-safe (`fsync(tmp_fd)` -> `renameat2(..., RENAME_NOREPLACE)`
//! -> `fsync(parent_dirfd)`) atomic swaps.
//!
//! Time complexity:
//! - `open_beneath_readonly` / `open_dir_beneath`: `O(L_path)` kernel walk + `O(E_dir)` `getdents64`.
//! - `atomic_swap_beneath`: `O(B_existing + B_new)` SHA-256 pre-image verification,
//!   temp write, `fchmod`, `fsync`, `renameat2`, and parent `fsync`.
//!
//! Space complexity: `O(B_existing)` for pre-image verification and `O(E_dir)` for directory entries.

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
mod os_imp {
    use core::ffi::{c_char, c_int, c_long};
    use core::mem::{DropGuard, size_of};
    use core::sync::atomic::{AtomicU64, Ordering};
    use std::ffi::CString;
    use std::fs::{self, File};
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd, RawFd};
    use std::os::unix::fs::MetadataExt;
    use std::path::{Component, Path, PathBuf};
    use std::sync::Arc;

    use super::sha256;
    use hexcore_kernel::lease::ActiveLeaseProof;
    use hexcore_ports::containment::{
        ConfinedDirEntry, ConfinedEntryKind, ConfinedFsPort, ConfinedReadFile, PreImageDigest,
        RuntimeGatedProof, SandboxError, SwapMode,
    };

    const O_RDONLY: c_int = 0;
    const O_WRONLY: c_int = 1;
    const O_CREAT: c_int = 0o100;
    const O_EXCL: c_int = 0o200;
    const O_CLOEXEC: c_int = 0o200_0000;

    #[cfg(target_arch = "x86_64")]
    const O_DIRECTORY: c_int = 0o200_000;
    #[cfg(target_arch = "aarch64")]
    const O_DIRECTORY: c_int = 0o40_000;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    const O_DIRECTORY: c_int = 0o200_000;

    const RESOLVE_NO_MAGICLINKS: u64 = 0x02;
    const RESOLVE_NO_SYMLINKS: u64 = 0x04;
    const RESOLVE_BENEATH: u64 = 0x08;
    const RESOLVE_CONFINED: u64 = RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS;

    const RENAME_NOREPLACE: u32 = 1 << 0;

    const SYS_OPENAT2: c_long = 437;

    #[cfg(target_arch = "x86_64")]
    const SYS_GETDENTS64: c_long = 217;
    #[cfg(target_arch = "aarch64")]
    const SYS_GETDENTS64: c_long = 61;

    #[cfg(target_arch = "x86_64")]
    const SYS_RENAMEAT2: c_long = 316;
    #[cfg(target_arch = "aarch64")]
    const SYS_RENAMEAT2: c_long = 276;

    #[cfg(target_arch = "x86_64")]
    const SYS_STATX: c_long = 332;
    #[cfg(target_arch = "aarch64")]
    const SYS_STATX: c_long = 291;

    const AT_SYMLINK_NOFOLLOW: c_int = 0x100;
    const STATX_TYPE: u32 = 0x0001;
    const S_IFMT: u16 = 0o170000;
    const S_IFDIR: u16 = 0o040000;
    const S_IFREG: u16 = 0o100000;
    const S_IFLNK: u16 = 0o120000;

    const DT_UNKNOWN: u8 = 0;
    const DT_DIR: u8 = 4;
    const DT_REG: u8 = 8;
    const DT_LNK: u8 = 10;

    const EPERM: i32 = 1;
    const ENOENT: i32 = 2;
    const EACCES: i32 = 13;
    const EEXIST: i32 = 17;
    const EXDEV: i32 = 18;
    const ENOTDIR: i32 = 20;
    const EISDIR: i32 = 21;
    const ELOOP: i32 = 40;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    #[repr(C)]
    struct OpenHow {
        flags: u64,
        mode: u64,
        resolve: u64,
    }

    #[repr(C)]
    struct StatxTimestamp {
        tv_sec: i64,
        tv_nsec: u32,
        __reserved: i32,
    }

    #[repr(C)]
    struct Statx {
        stx_mask: u32,
        stx_blksize: u32,
        stx_attributes: u64,
        stx_nlink: u32,
        stx_uid: u32,
        stx_gid: u32,
        stx_mode: u16,
        __spare0: [u16; 1],
        stx_ino: u64,
        stx_size: u64,
        stx_blocks: u64,
        stx_attributes_mask: u64,
        stx_atime: StatxTimestamp,
        stx_btime: StatxTimestamp,
        stx_ctime: StatxTimestamp,
        stx_mtime: StatxTimestamp,
        stx_rdev_major: u32,
        stx_rdev_minor: u32,
        stx_dev_major: u32,
        stx_dev_minor: u32,
        stx_mnt_id: u64,
        stx_dio_mem_align: u32,
        stx_dio_offset_align: u32,
        __spare3: [u64; 12],
    }

    unsafe extern "C" {
        fn syscall(number: c_long, ...) -> c_long;
        fn fchmod(fd: c_int, mode: u32) -> c_int;
        fn fsync(fd: c_int) -> c_int;
        fn unlinkat(dirfd: c_int, pathname: *const c_char, flags: c_int) -> c_int;
    }

    /// Kernel-confined Linux filesystem adapter implementing [`ConfinedFsPort`].
    #[derive(Debug, Clone)]
    pub struct LinuxConfinedFs {
        root: PathBuf,
        root_dir: Arc<File>,
    }

    impl LinuxConfinedFs {
        /// Opens and pins `root` as a confined directory descriptor (`O(L_path)`).
        pub fn new(root: impl AsRef<Path>) -> Result<Self, SandboxError> {
            let root_ref = root.as_ref();
            let canon_root = fs::canonicalize(root_ref).map_err(|e| {
                SandboxError::ConfinementUnavailable(format!(
                    "cannot canonicalize confined root {}: {e}",
                    root_ref.display()
                ))
            })?;
            if !canon_root.is_dir() {
                return Err(SandboxError::ConfinementUnavailable(format!(
                    "confined root {} is not a directory",
                    canon_root.display()
                )));
            }
            let c_root = CString::new(canon_root.to_string_lossy().as_bytes()).map_err(|_| {
                SandboxError::PolicyViolation(String::from("NUL byte in confined root path"))
            })?;
            let how = OpenHow {
                flags: (O_RDONLY | O_DIRECTORY | O_CLOEXEC) as u64,
                mode: 0,
                resolve: 0,
            };
            // SAFETY: `c_root` is NUL-terminated and `how` matches `size_of::<OpenHow>()`.
            let fd = unsafe {
                syscall(
                    SYS_OPENAT2,
                    -100i32 as c_long,
                    c_root.as_ptr(),
                    &raw const how,
                    size_of::<OpenHow>(),
                )
            };
            if fd < 0 {
                let err = std::io::Error::last_os_error();
                return Err(SandboxError::ConfinementUnavailable(format!(
                    "cannot open confined root {}: {err}",
                    canon_root.display()
                )));
            }
            // SAFETY: `fd >= 0` is a fresh open directory descriptor.
            let root_dir = unsafe { File::from_raw_fd(fd as RawFd) };
            Ok(Self {
                root: canon_root,
                root_dir: Arc::new(root_dir),
            })
        }

        /// Canonical workspace root path (`O(1)`).
        #[must_use]
        pub fn root(&self) -> &Path {
            &self.root
        }

        /// Opens regular file `rel_path` strictly beneath `root` using
        /// `openat2(RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS)` (`O(L_path)`).
        pub fn open_file_beneath_readonly(&self, rel_path: &str) -> Result<File, SandboxError> {
            let clean = normalize_non_root_rel(rel_path)?;
            let file = openat2_raw(
                self.root_dir.as_raw_fd(),
                clean,
                O_RDONLY | O_CLOEXEC,
                0,
                rel_path,
            )?;
            let meta = file.metadata().map_err(|e| {
                SandboxError::IoError(format!("fstat failed for `{rel_path}`: {e}"))
            })?;
            if meta.is_dir() {
                return Err(SandboxError::PolicyViolation(format!(
                    "path `{rel_path}` is a directory"
                )));
            }
            Ok(file)
        }

        /// Opens directory `rel_path` (or `"."` for root) strictly beneath `root` using
        /// `openat2(O_DIRECTORY, RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS)` (`O(L_path)`).
        pub fn open_dir_fd_beneath(&self, rel_path: &str) -> Result<File, SandboxError> {
            let clean = normalize_dir_rel(rel_path)?;
            openat2_raw(
                self.root_dir.as_raw_fd(),
                clean,
                O_RDONLY | O_DIRECTORY | O_CLOEXEC,
                0,
                rel_path,
            )
        }
    }

    impl ConfinedFsPort for LinuxConfinedFs {
        fn open_beneath_readonly(&self, rel_path: &str) -> Result<ConfinedReadFile, SandboxError> {
            let file = self.open_file_beneath_readonly(rel_path)?;
            let meta = file.metadata().map_err(|e| {
                SandboxError::IoError(format!("fstat failed for `{rel_path}`: {e}"))
            })?;
            Ok(ConfinedReadFile {
                size_bytes: meta.len(),
                reader: Box::new(file),
            })
        }

        fn open_dir_beneath(&self, rel_path: &str) -> Result<Vec<ConfinedDirEntry>, SandboxError> {
            let dir_file = self.open_dir_fd_beneath(rel_path)?;
            let dir_fd = dir_file.as_raw_fd();
            let mut buf = vec![0u8; 8192];
            let mut entries = Vec::new();

            loop {
                // SAFETY: `dir_fd` is an open directory fd and `buf` is valid writable storage.
                let nread = unsafe { syscall(SYS_GETDENTS64, dir_fd, buf.as_mut_ptr(), buf.len()) };
                if nread < 0 {
                    return Err(SandboxError::IoError(format!(
                        "getdents64 failed on `{rel_path}`: {}",
                        std::io::Error::last_os_error()
                    )));
                }
                if nread == 0 {
                    break;
                }
                let limit = nread as usize;
                let mut pos = 0usize;
                while pos + 19 <= limit {
                    let reclen = u16::from_ne_bytes([buf[pos + 16], buf[pos + 17]]) as usize;
                    if reclen < 19 || pos + reclen > limit {
                        break;
                    }
                    let d_type = buf[pos + 18];
                    let name_slice = &buf[pos + 19..pos + reclen];
                    let nul_pos = name_slice
                        .iter()
                        .position(|&b| b == 0)
                        .unwrap_or(name_slice.len());
                    let raw_name = &name_slice[..nul_pos];
                    if raw_name != b"."
                        && raw_name != b".."
                        && let Ok(name_str) = core::str::from_utf8(raw_name)
                    {
                        let kind = match d_type {
                            DT_DIR => ConfinedEntryKind::Directory,
                            DT_REG => ConfinedEntryKind::File,
                            DT_LNK => ConfinedEntryKind::Symlink,
                            DT_UNKNOWN => statx_kind_nofollow(dir_fd, raw_name),
                            _ => ConfinedEntryKind::Other,
                        };
                        entries.push(ConfinedDirEntry {
                            name: name_str.to_owned(),
                            kind,
                        });
                    }
                    pos += reclen;
                }
            }
            entries.sort_by(|a, b| a.name.cmp(&b.name));
            Ok(entries)
        }

        fn atomic_swap_beneath(
            &mut self,
            rel_path: &str,
            new_bytes: &[u8],
            expected_pre_image: PreImageDigest,
            mode: SwapMode,
            _lease: &ActiveLeaseProof,
            _gate: RuntimeGatedProof,
        ) -> Result<[u8; 32], SandboxError> {
            let clean = normalize_non_root_rel(rel_path)?;
            let (parent_rel, file_name) = match clean.rsplit_once('/') {
                Some((parent, name)) => (parent, name),
                None => (".", clean),
            };
            if file_name.is_empty() || file_name == "." || file_name == ".." {
                return Err(SandboxError::PolicyViolation(format!(
                    "invalid atomic swap target `{rel_path}`"
                )));
            }

            let parent_dir = self.open_dir_fd_beneath(parent_rel)?;
            let parent_fd = parent_dir.as_raw_fd();

            let preserved_mode =
                match openat2_raw_errno(parent_fd, file_name, O_RDONLY | O_CLOEXEC, 0, rel_path) {
                    Ok(mut existing) => {
                        let meta = existing.metadata().map_err(|e| {
                            SandboxError::IoError(format!("fstat failed for `{rel_path}`: {e}"))
                        })?;
                        if meta.is_dir() {
                            return Err(SandboxError::PolicyViolation(format!(
                                "cannot atomically swap directory `{rel_path}`"
                            )));
                        }
                        let mut buf = Vec::new();
                        existing.read_to_end(&mut buf).map_err(|e| {
                            SandboxError::IoError(format!(
                                "failed to read pre-image for `{rel_path}`: {e}"
                            ))
                        })?;
                        let actual_digest = sha256(&buf);
                        match expected_pre_image {
                            PreImageDigest::Absent => {
                                return Err(SandboxError::AlreadyExists(format!(
                                    "target `{rel_path}` already exists (expected absent)"
                                )));
                            }
                            PreImageDigest::Present(expected) if actual_digest != expected => {
                                return Err(SandboxError::PreImageMismatch {
                                    expected: PreImageDigest::Present(expected),
                                    actual: PreImageDigest::Present(actual_digest),
                                });
                            }
                            PreImageDigest::Present(_) => {}
                        }
                        if matches!(mode, SwapMode::CreateNoReplace) {
                            return Err(SandboxError::AlreadyExists(format!(
                                "target `{rel_path}` already exists under CreateNoReplace"
                            )));
                        }
                        meta.mode() & 0o7777
                    }
                    Err((ENOENT, _)) => {
                        if let PreImageDigest::Present(expected) = expected_pre_image {
                            return Err(SandboxError::PreImageMismatch {
                                expected: PreImageDigest::Present(expected),
                                actual: PreImageDigest::Absent,
                            });
                        }
                        0o644
                    }
                    Err((_, mapped)) => return Err(mapped),
                };

            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_name = format!(".hexcore-swap-{}-{seq}.tmp", std::process::id());
            let c_tmp = CString::new(tmp_name.as_str()).map_err(|_| {
                SandboxError::PolicyViolation(String::from("NUL byte in swap temp name"))
            })?;
            let c_target = CString::new(file_name).map_err(|_| {
                SandboxError::PolicyViolation(format!("NUL byte in target name `{rel_path}`"))
            })?;

            let mut tmp_file = openat2_raw(
                parent_fd,
                &tmp_name,
                O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                0o600,
                &tmp_name,
            )?;

            let cleanup_guard = DropGuard::new((parent_fd, c_tmp.clone()), |(dir_fd, name)| {
                // SAFETY: `dir_fd` remains open across `cleanup_guard` scope and `name` is NUL-terminated.
                unsafe {
                    let _ = unlinkat(dir_fd, name.as_ptr(), 0);
                }
            });

            tmp_file.write_all(new_bytes).map_err(|e| {
                SandboxError::IoError(format!("failed writing temp file for `{rel_path}`: {e}"))
            })?;

            let tmp_fd = tmp_file.as_raw_fd();
            // SAFETY: `tmp_fd` is an open file descriptor we exclusively created.
            if unsafe { fchmod(tmp_fd, preserved_mode) } != 0 {
                return Err(SandboxError::IoError(format!(
                    "fchmod failed for `{rel_path}`: {}",
                    std::io::Error::last_os_error()
                )));
            }
            // SAFETY: `tmp_fd` is an open file descriptor flushed before atomic rename.
            if unsafe { fsync(tmp_fd) } != 0 {
                return Err(SandboxError::IoError(format!(
                    "fsync(tmp_fd) failed for `{rel_path}`: {}",
                    std::io::Error::last_os_error()
                )));
            }
            drop(tmp_file);

            let rename_flags: u32 = if matches!(mode, SwapMode::CreateNoReplace)
                || matches!(expected_pre_image, PreImageDigest::Absent)
            {
                RENAME_NOREPLACE
            } else {
                0
            };

            // SAFETY: `parent_fd` is an open directory fd; `c_tmp` and `c_target` are NUL-terminated names.
            let rc = unsafe {
                syscall(
                    SYS_RENAMEAT2,
                    parent_fd,
                    c_tmp.as_ptr(),
                    parent_fd,
                    c_target.as_ptr(),
                    rename_flags,
                )
            };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(EEXIST) {
                    return Err(SandboxError::AlreadyExists(format!(
                        "RENAME_NOREPLACE rejected existing target `{rel_path}`"
                    )));
                }
                return Err(SandboxError::IoError(format!(
                    "renameat2 failed for `{rel_path}`: {err}"
                )));
            }

            let _ = DropGuard::dismiss(cleanup_guard);

            // SAFETY: `parent_fd` is an open directory descriptor synced for rename durability.
            if unsafe { fsync(parent_fd) } != 0 {
                return Err(SandboxError::IoError(format!(
                    "fsync(parent_dirfd) failed for `{rel_path}`: {}",
                    std::io::Error::last_os_error()
                )));
            }

            Ok(sha256(new_bytes))
        }
    }

    fn statx_kind_nofollow(dir_fd: RawFd, raw_name: &[u8]) -> ConfinedEntryKind {
        let Ok(c_name) = CString::new(raw_name) else {
            return ConfinedEntryKind::Other;
        };
        // SAFETY: `Statx` is a plain-old-data `#[repr(C)]` kernel ABI struct; all-zero is valid.
        let mut stx: Statx = unsafe { core::mem::zeroed() };
        // SAFETY: `dir_fd` is open, `c_name` is NUL-terminated, `stx` is writable stack storage.
        let rc = unsafe {
            syscall(
                SYS_STATX,
                dir_fd,
                c_name.as_ptr(),
                AT_SYMLINK_NOFOLLOW,
                STATX_TYPE,
                &raw mut stx,
            )
        };
        if rc != 0 {
            return ConfinedEntryKind::Other;
        }
        match stx.stx_mode & S_IFMT {
            S_IFDIR => ConfinedEntryKind::Directory,
            S_IFREG => ConfinedEntryKind::File,
            S_IFLNK => ConfinedEntryKind::Symlink,
            _ => ConfinedEntryKind::Other,
        }
    }

    fn normalize_non_root_rel(rel: &str) -> Result<&str, SandboxError> {
        let trimmed = rel.trim();
        let clean = trimmed.strip_prefix("./").unwrap_or(trimmed);
        if clean.is_empty()
            || clean == "."
            || clean.starts_with('/')
            || clean.starts_with('\\')
            || clean.contains('\0')
        {
            return Err(SandboxError::PolicyViolation(format!(
                "unsafe relative path `{rel}`"
            )));
        }
        for comp in Path::new(clean).components() {
            if matches!(
                comp,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            ) {
                return Err(SandboxError::PolicyViolation(format!(
                    "unsafe path traversal component in `{rel}`"
                )));
            }
        }
        Ok(clean)
    }

    fn normalize_dir_rel(rel: &str) -> Result<&str, SandboxError> {
        let trimmed = rel.trim();
        let clean = trimmed.strip_prefix("./").unwrap_or(trimmed);
        if clean.is_empty() || clean == "." {
            return Ok(".");
        }
        normalize_non_root_rel(clean)
    }

    fn openat2_raw(
        dir_fd: RawFd,
        rel: &str,
        flags: c_int,
        mode: u64,
        display_rel: &str,
    ) -> Result<File, SandboxError> {
        openat2_raw_errno(dir_fd, rel, flags, mode, display_rel).map_err(|(_, err)| err)
    }

    fn openat2_raw_errno(
        dir_fd: RawFd,
        rel: &str,
        flags: c_int,
        mode: u64,
        display_rel: &str,
    ) -> Result<File, (i32, SandboxError)> {
        let c_rel = CString::new(rel).map_err(|_| {
            (
                0,
                SandboxError::PolicyViolation(format!("NUL byte in path `{display_rel}`")),
            )
        })?;
        let how = OpenHow {
            flags: flags as u64,
            mode,
            resolve: RESOLVE_CONFINED,
        };
        // SAFETY: `dir_fd` is an open directory fd, `c_rel` is NUL-terminated, and
        // `how` matches `size_of::<OpenHow>()`.
        let fd = unsafe {
            syscall(
                SYS_OPENAT2,
                dir_fd as c_long,
                c_rel.as_ptr(),
                &raw const how,
                size_of::<OpenHow>(),
            )
        };
        if fd < 0 {
            let os_err = std::io::Error::last_os_error();
            let code = os_err.raw_os_error().unwrap_or(0);
            let mapped = match code {
                EXDEV | ELOOP | EACCES | EPERM => SandboxError::PolicyViolation(format!(
                    "openat2 denied traversal or symlink escape on `{display_rel}`: {os_err}"
                )),
                ENOENT => {
                    SandboxError::NotFound(format!("path `{display_rel}` not found: {os_err}"))
                }
                ENOTDIR | EISDIR => {
                    SandboxError::IoError(format!("path `{display_rel}` unavailable: {os_err}"))
                }
                _ => SandboxError::ConfinementUnavailable(format!(
                    "openat2 failed on `{display_rel}`: {os_err}"
                )),
            };
            return Err((code, mapped));
        }
        // SAFETY: `fd >= 0` is a newly opened descriptor returned by `SYS_OPENAT2`.
        Ok(unsafe { File::from_raw_fd(fd as RawFd) })
    }

    pub use LinuxConfinedFs as ConfinedFsBackend;
}

#[cfg(not(target_os = "linux"))]
mod os_imp {
    use std::path::{Path, PathBuf};

    use hexcore_kernel::lease::ActiveLeaseProof;
    use hexcore_ports::containment::{
        ConfinedDirEntry, ConfinedFsPort, ConfinedReadFile, PreImageDigest, RuntimeGatedProof,
        SandboxError, SwapMode,
    };

    /// Kernel-confined filesystem adapter (Linux `openat2`/`renameat2`; unavailable on this OS).
    #[derive(Debug, Clone)]
    pub struct LinuxConfinedFs {
        root: PathBuf,
    }

    impl LinuxConfinedFs {
        pub fn new(root: impl AsRef<Path>) -> Result<Self, SandboxError> {
            let _ = root.as_ref();
            Err(SandboxError::ConfinementUnavailable(String::from(
                "LinuxConfinedFs requires Linux openat2/renameat2",
            )))
        }

        #[must_use]
        pub fn root(&self) -> &Path {
            &self.root
        }
    }

    impl ConfinedFsPort for LinuxConfinedFs {
        fn open_beneath_readonly(&self, _rel_path: &str) -> Result<ConfinedReadFile, SandboxError> {
            Err(SandboxError::ConfinementUnavailable(String::from(
                "LinuxConfinedFs requires Linux openat2",
            )))
        }

        fn open_dir_beneath(&self, _rel_path: &str) -> Result<Vec<ConfinedDirEntry>, SandboxError> {
            Err(SandboxError::ConfinementUnavailable(String::from(
                "LinuxConfinedFs requires Linux openat2",
            )))
        }

        fn atomic_swap_beneath(
            &mut self,
            _rel_path: &str,
            _new_bytes: &[u8],
            _expected_pre_image: PreImageDigest,
            _mode: SwapMode,
            _lease: &ActiveLeaseProof,
            _gate: RuntimeGatedProof,
        ) -> Result<[u8; 32], SandboxError> {
            Err(SandboxError::ConfinementUnavailable(String::from(
                "LinuxConfinedFs requires Linux openat2/renameat2",
            )))
        }
    }

    pub use LinuxConfinedFs as ConfinedFsBackend;
}

pub use os_imp::ConfinedFsBackend as LinuxConfinedFs;

/// Computes the FIPS 180-4 SHA-256 digest of `data` (`O(B)` time, `O(1)` space).
#[must_use]
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut block_idx = 0usize;
    let total_blocks = (data.len() + 9).div_ceil(64);

    while block_idx < total_blocks {
        let mut block = [0u8; 64];
        let start = block_idx * 64;
        if start < data.len() {
            let copy_len = (data.len() - start).min(64);
            block[..copy_len].copy_from_slice(&data[start..start + copy_len]);
            if copy_len < 64 {
                block[copy_len] = 0x80;
            }
        } else if start == data.len() {
            block[0] = 0x80;
        }
        if block_idx + 1 == total_blocks {
            block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        }

        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
        block_idx += 1;
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::env;
    use std::fs;
    use std::io::Read;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::path::PathBuf;

    use hexcore_kernel::lease::LeaseState;
    use hexcore_kernel::ledger::{WorkItemId, WorkerId};
    use hexcore_ports::containment::{
        ConfinedEntryKind, ConfinedFsPort, EvaluatorTier, GateDecision, InterventionVerdict,
        PolicyEvaluator, PolicyGate, PreImageDigest, ResolvedArgs, RuntimeGatedProof, SandboxError,
        SwapMode,
    };

    use super::{LinuxConfinedFs, sha256};

    struct AllowAll;
    impl PolicyEvaluator for AllowAll {
        fn evaluator_id(&self) -> &'static str {
            "allow-all"
        }
        fn tier(&self) -> EvaluatorTier {
            EvaluatorTier::Tier0FastPredicate
        }
        fn evaluate(&mut self, _args: &ResolvedArgs) -> InterventionVerdict {
            InterventionVerdict::Proceed
        }
    }

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            let path = env::temp_dir().join(format!("hexcore-cfs-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn clear_gate() -> RuntimeGatedProof {
        let mut gate = PolicyGate::new();
        gate.register(Box::new(AllowAll));
        match gate.evaluate(ResolvedArgs {
            tool_name: String::from("patch_apply"),
            call_id: String::from("c1"),
            canonical_json: String::from("{}"),
        }) {
            GateDecision::Cleared { proof, .. } => proof,
            other => panic!("unexpected gate decision: {other:?}"),
        }
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            hex_of(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_of(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    fn hex_of(bytes: &[u8; 32]) -> String {
        let mut s = String::with_capacity(64);
        for b in bytes {
            use core::fmt::Write as _;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    #[test]
    fn linux_confined_fs_implements_port_preserves_modes_and_enforces_noreplace_and_toctou() {
        let tmp = TempDir::new("ops");
        let root = tmp.0.join("repo");
        let outside = tmp.0.join("outside.txt");
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/tool_exec"), "#!/bin/sh\necho old\n").unwrap();
        fs::set_permissions(
            root.join("src/tool_exec"),
            fs::Permissions::from_mode(0o751),
        )
        .unwrap();
        fs::write(&outside, "secret").unwrap();
        symlink(&outside, root.join("src/link.txt")).unwrap();

        let mut cfs = LinuxConfinedFs::new(&root).expect("confined fs opens root");

        let mut f = cfs.open_beneath_readonly("src/tool_exec").unwrap();
        let mut text = String::new();
        f.read_to_string(&mut text).unwrap();
        assert_eq!(text, "#!/bin/sh\necho old\n");

        assert!(matches!(
            cfs.open_beneath_readonly("src/link.txt"),
            Err(SandboxError::PolicyViolation(_))
        ));
        assert!(matches!(
            cfs.open_dir_beneath("../"),
            Err(SandboxError::PolicyViolation(_))
        ));

        let entries = cfs.open_dir_beneath("src").unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].name, "link.txt");
        assert_eq!(entries[0].kind, ConfinedEntryKind::Symlink);
        assert_eq!(entries[1].name, "tool_exec");
        assert_eq!(entries[1].kind, ConfinedEntryKind::File);

        let mut lease_state = LeaseState::new(WorkItemId(9));
        let lease_guard = lease_state.claim_lease(WorkerId(1), 0).unwrap();

        // Wrong pre-image digest fails closed (TOCTOU guard).
        assert!(matches!(
            cfs.atomic_swap_beneath(
                "src/tool_exec",
                b"bad",
                PreImageDigest::Present([0xAA; 32]),
                SwapMode::ReplaceExisting,
                lease_guard.proof(),
                clear_gate(),
            ),
            Err(SandboxError::PreImageMismatch { .. })
        ));
        assert_eq!(
            fs::read_to_string(root.join("src/tool_exec")).unwrap(),
            "#!/bin/sh\necho old\n"
        );

        // Matching pre-image swaps atomically and preserves 0o751 mode.
        let pre_digest = sha256(b"#!/bin/sh\necho old\n");
        let post_digest = cfs
            .atomic_swap_beneath(
                "src/tool_exec",
                b"#!/bin/sh\necho new\n",
                PreImageDigest::Present(pre_digest),
                SwapMode::ReplaceExisting,
                lease_guard.proof(),
                clear_gate(),
            )
            .expect("matching digest atomic swap succeeds");
        assert_eq!(post_digest, sha256(b"#!/bin/sh\necho new\n"));
        assert_eq!(
            fs::read_to_string(root.join("src/tool_exec")).unwrap(),
            "#!/bin/sh\necho new\n"
        );
        let mode = fs::metadata(root.join("src/tool_exec"))
            .unwrap()
            .permissions()
            .mode()
            & 0o7777;
        assert_eq!(mode, 0o751);

        // PreImageDigest::Absent also rejects existing target even with ReplaceExisting.
        assert!(matches!(
            cfs.atomic_swap_beneath(
                "src/tool_exec",
                b"overwrite",
                PreImageDigest::Absent,
                SwapMode::ReplaceExisting,
                lease_guard.proof(),
                clear_gate(),
            ),
            Err(SandboxError::AlreadyExists(_))
        ));

        // CreateNoReplace fails when file already exists and succeeds when absent.
        assert!(matches!(
            cfs.atomic_swap_beneath(
                "src/tool_exec",
                b"overwrite",
                PreImageDigest::Absent,
                SwapMode::CreateNoReplace,
                lease_guard.proof(),
                clear_gate(),
            ),
            Err(SandboxError::AlreadyExists(_))
        ));
        let created_digest = cfs
            .atomic_swap_beneath(
                "src/new_file.txt",
                b"hello",
                PreImageDigest::Absent,
                SwapMode::CreateNoReplace,
                lease_guard.proof(),
                clear_gate(),
            )
            .expect("CreateNoReplace creates new file");
        assert_eq!(created_digest, sha256(b"hello"));
        assert_eq!(
            fs::read_to_string(root.join("src/new_file.txt")).unwrap(),
            "hello"
        );

        // Symlink target cannot be swapped either.
        assert!(matches!(
            cfs.atomic_swap_beneath(
                "src/link.txt",
                b"escape",
                PreImageDigest::Absent,
                SwapMode::ReplaceExisting,
                lease_guard.proof(),
                clear_gate(),
            ),
            Err(SandboxError::PolicyViolation(_))
        ));

        let _ = lease_guard.commit(&mut lease_state);
    }
}
