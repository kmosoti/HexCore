#![forbid(unsafe_code)]

//! Confined workspace tool implementations for HexCore (`patch`, `read`, `search`, `exec`, `arena`).
//!
//! Enforces `#![forbid(unsafe_code)]`, zero external dependencies, and `xtask arch` Rule 3
//! (depends solely on `hexcore-ports` and `hexcore-kernel`). Driven filesystem and spill-store
//! capabilities are injected via [`ConfinedFsPort`] and [`SpillStore`].
//!
//! Complexity bounds are documented on every tool class module and public entrypoint.

extern crate alloc;

use core::fmt;
use std::io::Read;

use hexcore_ports::containment::SandboxError;

pub mod exec;
pub mod fs_port;
pub mod patch;
pub mod read;
pub mod search;

pub use fs_port::FakeConfinedFs;
pub use hexcore_ports::containment::{
    ConfinedDirEntry, ConfinedEntryKind, ConfinedFsPort, ConfinedReadFile, PreImageDigest, SwapMode,
};

/// Reads up to `max_bytes` from a [`ConfinedFsPort`] file handle (`O(B_read)`).
pub(crate) fn read_confined_bytes<F: ConfinedFsPort>(
    fs: &F,
    rel_path: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, WorkspaceError> {
    let file = fs.open_beneath_readonly(rel_path)?;
    if file.size_bytes > max_bytes as u64 {
        return Err(WorkspaceError::InvalidArgument(format!(
            "file `{rel_path}` ({} B) exceeds {max_bytes}-byte read limit",
            file.size_bytes
        )));
    }
    let cap = usize::try_from(file.size_bytes)
        .unwrap_or(max_bytes)
        .min(max_bytes);
    let mut buf = Vec::with_capacity(cap);
    let mut limited = file.reader.take((max_bytes as u64).saturating_add(1));
    limited
        .read_to_end(&mut buf)
        .map_err(|e| WorkspaceError::Sandbox(SandboxError::IoError(e.to_string())))?;
    if buf.len() > max_bytes {
        return Err(WorkspaceError::InvalidArgument(format!(
            "file `{rel_path}` exceeded {max_bytes}-byte read limit"
        )));
    }
    Ok(buf)
}

/// Opaque monotonic handle referencing a spilled payload in [`SpillStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpillHandle(pub u64);

/// Line-window slice returned by [`SpillStore::slice_lines`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpillLineWindow {
    pub handle: SpillHandle,
    pub start_line: usize,
    pub end_line: usize,
    pub total_lines: usize,
    pub total_bytes: usize,
    pub truncated: bool,
    pub content: String,
}

/// Abstract cross-step spill store so `hexcore-workspace` keeps zero dependency on `hexcore-arena`.
///
/// `hexcore-runtime` bridges `hexcore_arena::SessionSpillStore` to this trait.
pub trait SpillStore {
    /// Stores `bytes` and returns a monotonic [`SpillHandle`].
    fn put_bytes(&mut self, bytes: &[u8]) -> Result<SpillHandle, WorkspaceError>;

    /// Borrows the raw payload bytes addressed by `handle`, if still resident.
    fn get_bytes(&self, handle: SpillHandle) -> Option<&[u8]>;

    /// Extracts 1-based inclusive line window `[start_line, end_line]` capped at `max_bytes`.
    fn slice_lines(
        &self,
        handle: SpillHandle,
        start_line: usize,
        end_line: usize,
        max_bytes: usize,
    ) -> Option<SpillLineWindow>;
}

/// Errors emitted across workspace tool classes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkspaceError {
    Sandbox(SandboxError),
    InvalidArgument(String),
    BinaryFile {
        path: String,
    },
    InvalidUtf8 {
        path: String,
    },
    HunkNotFound {
        hunk_index: usize,
    },
    AmbiguousMatch {
        hunk_index: usize,
        candidate_lines: Vec<usize>,
    },
    DigestMismatch {
        path: String,
        expected: [u8; 32],
        actual: [u8; 32],
    },
    ArenaAllocationFailed,
    RegexCompileError(String),
    RegexTooComplex {
        states: usize,
        max_states: usize,
    },
    SpillMissing(SpillHandle),
    SpillStoreError(String),
}

impl From<SandboxError> for WorkspaceError {
    fn from(err: SandboxError) -> Self {
        Self::Sandbox(err)
    }
}

impl fmt::Display for WorkspaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sandbox(e) => write!(f, "sandbox containment error: {e:?}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::BinaryFile { path } => write!(f, "binary file rejected: `{path}`"),
            Self::InvalidUtf8 { path } => write!(f, "file is not valid UTF-8: `{path}`"),
            Self::HunkNotFound { hunk_index } => {
                write!(f, "patch hunk #{hunk_index} did not match target file")
            }
            Self::AmbiguousMatch {
                hunk_index,
                candidate_lines,
            } => write!(
                f,
                "patch hunk #{hunk_index} matched ambiguously at lines {candidate_lines:?}"
            ),
            Self::DigestMismatch { path, .. } => {
                write!(f, "digest mismatch on `{path}` (file modified externally)")
            }
            Self::ArenaAllocationFailed => {
                f.write_str("arena allocator exhausted while building candidate patch image")
            }
            Self::RegexCompileError(msg) => write!(f, "invalid regex: {msg}"),
            Self::RegexTooComplex { states, max_states } => write!(
                f,
                "regex requires {states} NFA states, exceeding bound {max_states}"
            ),
            Self::SpillMissing(h) => write!(f, "spill handle {} not found or evicted", h.0),
            Self::SpillStoreError(msg) => write!(f, "spill store error: {msg}"),
        }
    }
}

impl std::error::Error for WorkspaceError {}

/// Stateful workspace tool facade parameterized over confined filesystem `F` (`O(1)` construction).
#[derive(Debug)]
pub struct WorkspaceTools<F> {
    fs: F,
}

impl<F> WorkspaceTools<F> {
    /// Wraps a confined filesystem backend `fs` (`O(1)`).
    #[must_use]
    pub const fn new(fs: F) -> Self {
        Self { fs }
    }

    /// Borrows the underlying confined filesystem backend (`O(1)`).
    #[must_use]
    pub const fn fs(&self) -> &F {
        &self.fs
    }

    /// Mutably borrows the underlying confined filesystem backend (`O(1)`).
    pub const fn fs_mut(&mut self) -> &mut F {
        &mut self.fs
    }
}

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
