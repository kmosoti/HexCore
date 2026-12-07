//! Deterministic in-memory [`ConfinedFsPort`] test double for unit tests.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;

use hexcore_kernel::lease::ActiveLeaseProof;
use hexcore_ports::containment::{
    ConfinedDirEntry, ConfinedEntryKind, ConfinedFsPort, ConfinedReadFile, PreImageDigest,
    RuntimeGatedProof, SandboxError, SwapMode,
};

/// Deterministic in-memory [`ConfinedFsPort`] test double simulating TOCTOU conflicts,
/// `EXDEV` cross-device escapes, symlinks, and `RENAME_NOREPLACE`.
#[derive(Debug, Default, Clone)]
pub struct FakeConfinedFs {
    files: BTreeMap<String, Vec<u8>>,
    symlinks: BTreeSet<String>,
    exdev_paths: BTreeSet<String>,
}

impl FakeConfinedFs {
    /// Creates an empty in-memory confined filesystem (`O(1)`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Seeds or mutates an in-memory file directly (simulating external edits / TOCTOU) (`O(B)`).
    pub fn insert_file(&mut self, rel: impl Into<String>, bytes: impl Into<Vec<u8>>) {
        let norm = normalize_fake_rel(&rel.into()).unwrap_or_default();
        self.files.insert(norm, bytes.into());
    }

    /// Registers a simulated symlink path that rejects read/write traversal (`O(L)`).
    pub fn insert_symlink(&mut self, rel: impl Into<String>) {
        let norm = normalize_fake_rel(&rel.into()).unwrap_or_default();
        self.symlinks.insert(norm);
    }

    /// Registers a path that simulates an `EXDEV` cross-mount rename error (`O(L)`).
    pub fn insert_exdev(&mut self, rel: impl Into<String>) {
        let norm = normalize_fake_rel(&rel.into()).unwrap_or_default();
        self.exdev_paths.insert(norm);
    }

    /// Reads raw file bytes for test assertions (`O(log N)`).
    #[must_use]
    pub fn raw_file(&self, rel: &str) -> Option<&[u8]> {
        let norm = normalize_fake_rel(rel).ok()?;
        self.files.get(&norm).map(Vec::as_slice)
    }

    fn check_ancestors(&self, clean: &str) -> Result<(), SandboxError> {
        let mut prefix = String::new();
        for seg in clean.split('/') {
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(seg);
            if self.symlinks.contains(&prefix) {
                return Err(SandboxError::PolicyViolation(format!(
                    "openat2 denied symlink traversal on `{clean}`"
                )));
            }
            if self.exdev_paths.contains(&prefix) {
                return Err(SandboxError::PolicyViolation(format!(
                    "EXDEV cross-device boundary denied on `{clean}`"
                )));
            }
        }
        Ok(())
    }
}

impl ConfinedFsPort for FakeConfinedFs {
    fn open_beneath_readonly(&self, rel: &str) -> Result<ConfinedReadFile, SandboxError> {
        let clean = normalize_fake_rel(rel)?;
        if clean == "." {
            return Err(SandboxError::PolicyViolation(String::from(
                "cannot open root directory as regular file",
            )));
        }
        self.check_ancestors(&clean)?;
        let bytes =
            self.files.get(&clean).cloned().ok_or_else(|| {
                SandboxError::NotFound(format!("path `{rel}` unavailable: ENOENT"))
            })?;
        let size_bytes = bytes.len() as u64;
        Ok(ConfinedReadFile {
            size_bytes,
            reader: Box::new(Cursor::new(bytes)),
        })
    }

    fn open_dir_beneath(&self, rel: &str) -> Result<Vec<ConfinedDirEntry>, SandboxError> {
        let clean = normalize_fake_rel(rel)?;
        if clean != "." {
            self.check_ancestors(&clean)?;
        }
        let prefix = if clean == "." {
            String::new()
        } else {
            format!("{clean}/")
        };

        let mut entries: BTreeMap<String, ConfinedDirEntry> = BTreeMap::new();
        for path in self.files.keys() {
            let Some(rest) = path.strip_prefix(&prefix) else {
                continue;
            };
            if rest.is_empty() {
                continue;
            }
            if let Some((dir_name, _)) = rest.split_once('/') {
                entries
                    .entry(dir_name.to_owned())
                    .or_insert_with(|| ConfinedDirEntry {
                        name: dir_name.to_owned(),
                        kind: ConfinedEntryKind::Directory,
                    });
            } else {
                entries.insert(
                    rest.to_owned(),
                    ConfinedDirEntry {
                        name: rest.to_owned(),
                        kind: ConfinedEntryKind::File,
                    },
                );
            }
        }
        for sym in &self.symlinks {
            let Some(rest) = sym.strip_prefix(&prefix) else {
                continue;
            };
            if !rest.is_empty() && !rest.contains('/') {
                entries.insert(
                    rest.to_owned(),
                    ConfinedDirEntry {
                        name: rest.to_owned(),
                        kind: ConfinedEntryKind::Symlink,
                    },
                );
            }
        }
        Ok(entries.into_values().collect())
    }

    fn atomic_swap_beneath(
        &mut self,
        rel: &str,
        new_bytes: &[u8],
        expected_pre_image: PreImageDigest,
        mode: SwapMode,
        _lease: &ActiveLeaseProof,
        _gate: RuntimeGatedProof,
    ) -> Result<[u8; 32], SandboxError> {
        let clean = normalize_fake_rel(rel)?;
        if clean == "." {
            return Err(SandboxError::PolicyViolation(String::from(
                "cannot swap root directory",
            )));
        }
        self.check_ancestors(&clean)?;

        match self.files.get(&clean) {
            Some(existing) => {
                let actual = crate::sha256(existing);
                match expected_pre_image {
                    PreImageDigest::Absent => {
                        return Err(SandboxError::AlreadyExists(format!(
                            "target `{rel}` already exists (expected absent)"
                        )));
                    }
                    PreImageDigest::Present(expected) if actual != expected => {
                        return Err(SandboxError::PreImageMismatch {
                            expected: PreImageDigest::Present(expected),
                            actual: PreImageDigest::Present(actual),
                        });
                    }
                    PreImageDigest::Present(_) => {}
                }
                if matches!(mode, SwapMode::CreateNoReplace) {
                    return Err(SandboxError::AlreadyExists(format!(
                        "RENAME_NOREPLACE rejected existing target `{rel}`"
                    )));
                }
            }
            None => {
                if let PreImageDigest::Present(expected) = expected_pre_image {
                    return Err(SandboxError::PreImageMismatch {
                        expected: PreImageDigest::Present(expected),
                        actual: PreImageDigest::Absent,
                    });
                }
            }
        }

        self.files.insert(clean, new_bytes.to_vec());
        Ok(crate::sha256(new_bytes))
    }
}

fn normalize_fake_rel(rel: &str) -> Result<String, SandboxError> {
    let trimmed = rel.trim();
    let clean = trimmed.strip_prefix("./").unwrap_or(trimmed);
    if clean.is_empty() || clean == "." {
        return Ok(String::from("."));
    }
    if clean.starts_with('/') || clean.starts_with('\\') || clean.contains('\0') {
        return Err(SandboxError::PolicyViolation(format!(
            "unsafe relative path `{rel}`"
        )));
    }
    let mut parts = Vec::new();
    for seg in clean.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(SandboxError::PolicyViolation(format!(
                "path traversal denied on `{rel}`"
            )));
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        Ok(String::from("."))
    } else {
        Ok(parts.join("/"))
    }
}
