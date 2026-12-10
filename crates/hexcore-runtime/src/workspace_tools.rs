//! Confined workspace tool registry, Tier 0 `PolicyGate` evaluator, and
//! execution bridge over `adapters/workspace`, `SessionSpillStore`, `LinuxConfinedFs`,
//! and `LinuxOsSandbox`.
//!
//! Time complexity: `O(B_slice)` for reads/outlines, `O(B_scanned * S)` for bounded searches,
//! `O(B_file + B_new)` for arena-validated atomic patches, and `O(B_out)` for spilled exec output.
//! Space complexity: `O(B_file + Q_spill)` bounded by `StepArena` and `SessionSpillStore` quotas.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use hexcore_arena::{ArenaHandle, SessionSpillStore, StepArena};
use hexcore_kernel::json::{Json, push_json_escaped};
use hexcore_kernel::lease::ActiveLeaseProof;
use hexcore_ports::containment::{
    ConfinedCommand, EvaluatorTier, InterventionVerdict, OsSandboxPort, PolicyEvaluator,
    PolicyGate, ResolvedArgs, RuntimeGatedProof, attest_sandbox_confined,
};
use hexcore_ports::model::ToolSpec;
use hexcore_sandbox::LinuxConfinedFs;
use hexcore_workspace::exec::{self, ArenaSliceRequest};
use hexcore_workspace::patch::{self, PatchHunk};
use hexcore_workspace::read::{
    self, DEFAULT_BATCH_PER_FILE_MAX_BYTES, DEFAULT_BATCH_PER_FILE_MAX_LINES,
    DEFAULT_BATCH_TOTAL_MAX_BYTES, DEFAULT_SLICE_MAX_BYTES, DEFAULT_SLICE_MAX_LINES,
};
use hexcore_workspace::search::{self, DEFAULT_MAX_FILE_BYTES, DEFAULT_MAX_HITS, SearchOptions};
use hexcore_workspace::{SpillHandle, SpillLineWindow, SpillStore, WorkspaceError, WorkspaceTools};
use serde::Serialize;

use crate::hierarchy::{ContextHierarchy, HierarchyPolicyEvaluator};
use crate::probes::{
    exec_profile_probe, exec_verify_probe, profile_probe_tool_spec, verify_probe_tool_spec,
};

/// Bridges `hexcore_arena::SessionSpillStore` into `hexcore_workspace::SpillStore`
/// without introducing a lateral adapter dependency (`xtask arch` Rule 3).
pub struct ArenaSpillBridge<'a>(pub &'a mut SessionSpillStore);

impl SpillStore for ArenaSpillBridge<'_> {
    fn put_bytes(&mut self, bytes: &[u8]) -> Result<SpillHandle, WorkspaceError> {
        self.0
            .put(bytes)
            .map(|h| SpillHandle(h.0))
            .map_err(|e| WorkspaceError::SpillStoreError(e.to_string()))
    }

    fn get_bytes(&self, handle: SpillHandle) -> Option<&[u8]> {
        self.0.get(ArenaHandle(handle.0))
    }

    fn slice_lines(
        &self,
        handle: SpillHandle,
        start_line: usize,
        end_line: usize,
        max_bytes: usize,
    ) -> Option<SpillLineWindow> {
        self.0
            .slice_lines_bounded(ArenaHandle(handle.0), start_line, end_line, max_bytes)
            .map(|s| SpillLineWindow {
                handle,
                start_line: s.start_line,
                end_line: s.end_line,
                total_lines: s.total_lines,
                total_bytes: s.total_bytes,
                truncated: s.truncated,
                content: s.content,
            })
    }
}

/// Returns the first-class workspace `ToolSpec` declarations for registered repositories.
///
/// Write/exec tools (`patch_apply`, `exec_command`) are advertised only when `allow_write` is
/// enabled, and are additionally enforced fail-closed by `WorkspacePolicyEvaluator`.
#[must_use]
pub fn workspace_tool_specs(allow_write: bool) -> Vec<ToolSpec> {
    let mut specs = vec![
        ToolSpec {
            name: String::from("read_slice"),
            description: String::from(
                "Reads numbered lines (<= 160 lines, <= 16 KiB) from a UTF-8 file inside a registered `--repo` alias.",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"rel_path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"rel_path\"]}",
            ),
        },
        ToolSpec {
            name: String::from("read_batch"),
            description: String::from(
                "Reads up to 4 file slices in a single call (each <= 120 lines and <= 6 KiB, total <= 16 KiB).",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"requests\":{\"type\":\"array\",\"maxItems\":4,\"items\":{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"rel_path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"rel_path\"]}}},\"required\":[\"requests\"]}",
            ),
        },
        ToolSpec {
            name: String::from("read_outline"),
            description: String::from(
                "Extracts top-level lexical declarations (`fn`, `struct`, `enum`, `trait`, `impl`, `mod`) with 1-based line spans (`repo` optional if single repo). Pair with `read_slice` or `read_symbol` before citing behavior.",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"rel_path\":{\"type\":\"string\"}},\"required\":[\"rel_path\"]}",
            ),
        },
        ToolSpec {
            name: String::from("read_symbol"),
            description: String::from(
                "Extracts exact implementation bodies (<= 16 KiB) for declarations matching `symbol`, including preceding doc comments (`repo` optional if single repo).",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"symbol\":{\"type\":\"string\"},\"kind\":{\"type\":\"string\"},\"rel_path\":{\"type\":\"string\"},\"subpath\":{\"type\":\"string\"},\"max_matches\":{\"type\":\"integer\"}},\"required\":[\"symbol\"]}",
            ),
        },
        ToolSpec {
            name: String::from("workspace_manifest"),
            description: String::from(
                "Returns registered `--repo` aliases, `.hexcore/` scope bounds, and milestone status (`O(R + M)`).",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{},\"required\":[]}",
            ),
        },
        ToolSpec {
            name: String::from("search_literals"),
            description: String::from(
                "Multi-pattern literal search over `.gitignore`-pruned confined files skipping binaries.",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"patterns\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}},\"case_insensitive\":{\"type\":\"boolean\"},\"subpath\":{\"type\":\"string\"},\"max_hits\":{\"type\":\"integer\"}},\"required\":[\"patterns\"]}",
            ),
        },
        ToolSpec {
            name: String::from("search_regex"),
            description: String::from(
                "Bounded-state (`S <= 256`) Thompson PikeVM regex search over `.gitignore`-pruned confined files.",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"pattern\":{\"type\":\"string\"},\"subpath\":{\"type\":\"string\"},\"max_hits\":{\"type\":\"integer\"}},\"required\":[\"pattern\"]}",
            ),
        },
        ToolSpec {
            name: String::from("search_files"),
            description: String::from(
                "Glob search (`*`, `**`, `?`) over `.gitignore`-pruned files inside a registered `--repo` alias.",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"glob\":{\"type\":\"string\"},\"subpath\":{\"type\":\"string\"},\"max_hits\":{\"type\":\"integer\"}},\"required\":[\"glob\"]}",
            ),
        },
        ToolSpec {
            name: String::from("patch_validate"),
            description: String::from(
                "Validates search-and-replace hunks in-memory without mutating disk, returning SHA-256 digests and unified diff.",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"rel_path\":{\"type\":\"string\"},\"allow_create\":{\"type\":\"boolean\"},\"hunks\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"search\":{\"type\":\"string\"},\"replace\":{\"type\":\"string\"}},\"required\":[\"search\",\"replace\"]}}},\"required\":[\"rel_path\",\"hunks\"]}",
            ),
        },
        ToolSpec {
            name: String::from("arena_slice"),
            description: String::from(
                "Pages spilled command output from `SessionSpillStore` by 1-based line range and optional regex filter.",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"handle\":{\"type\":\"integer\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"},\"max_bytes\":{\"type\":\"integer\"},\"regex\":{\"type\":\"string\"}},\"required\":[\"handle\"]}",
            ),
        },
        verify_probe_tool_spec(),
    ];
    if allow_write {
        specs.push(ToolSpec {
            name: String::from("patch_apply"),
            description: String::from(
                "Applies search-and-replace hunks atomically (mode-preserving renameat2 + PreImageDigest check).",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"rel_path\":{\"type\":\"string\"},\"allow_create\":{\"type\":\"boolean\"},\"expected_pre_image_digest\":{\"type\":\"string\"},\"hunks\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"search\":{\"type\":\"string\"},\"replace\":{\"type\":\"string\"}},\"required\":[\"search\",\"replace\"]}}},\"required\":[\"rel_path\",\"hunks\"]}",
            ),
        });
        specs.push(ToolSpec {
            name: String::from("exec_command"),
            description: String::from(
                "Runs an executable inside OS kernel confinement (`bwrap` + Landlock + seccomp), spilling large output to `SessionSpillStore`.",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"program\":{\"type\":\"string\"},\"args\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}},\"always_spill\":{\"type\":\"boolean\"}},\"required\":[\"program\"]}",
            ),
        });
        specs.push(profile_probe_tool_spec());
    }
    specs
}

const WORKSPACE_TOOL_NAMES: &[&str] = &[
    "read_slice",
    "read_batch",
    "read_outline",
    "read_symbol",
    "workspace_manifest",
    "search_literals",
    "search_regex",
    "search_files",
    "patch_validate",
    "patch_apply",
    "exec_command",
    "arena_slice",
    "verify_probe",
    "profile_probe",
];

/// Tier 0 deterministic confinement and write-posture policy evaluator.
pub(crate) struct WorkspacePolicyEvaluator {
    allowed_repos: BTreeSet<String>,
    allow_write: bool,
}

impl WorkspacePolicyEvaluator {
    fn deny(reason: impl Into<String>) -> InterventionVerdict {
        InterventionVerdict::Deny {
            rule_id: String::from("tier0-workspace-confinement"),
            reason: reason.into(),
        }
    }

    fn check_repo_and_paths(
        &self,
        obj: &Json,
        require_rel: bool,
        forbid_vcs_write: bool,
    ) -> Option<InterventionVerdict> {
        let alias = obj.field("repo").and_then(Json::as_str);
        match alias {
            Some(repo) => {
                if !self.allowed_repos.contains(repo) {
                    let valid: Vec<&str> = self.allowed_repos.iter().map(String::as_str).collect();
                    return Some(Self::deny(format!(
                        "unregistered `--repo` alias `{repo}`; registered aliases: [{}]",
                        valid.join(", ")
                    )));
                }
            }
            None if self.allowed_repos.len() == 1 => {}
            None if self.allowed_repos.is_empty() => {
                return Some(Self::deny("no `--repo` workspace is registered"));
            }
            None => {
                let valid: Vec<&str> = self.allowed_repos.iter().map(String::as_str).collect();
                return Some(Self::deny(format!(
                    "missing required `repo` alias (multiple `--repo` mounts active: [{}])",
                    valid.join(", ")
                )));
            }
        }
        if require_rel && obj.field("rel_path").and_then(Json::as_str).is_none() {
            return Some(Self::deny("missing required `rel_path`"));
        }
        for key in ["rel_path", "subpath"] {
            if let Some(rel) = obj.field(key).and_then(Json::as_str) {
                if !is_safe_rel_path(rel) {
                    return Some(Self::deny(format!(
                        "unsafe relative path `{rel}` in `{key}`"
                    )));
                }
                if forbid_vcs_write && touches_protected_metadata(rel) {
                    return Some(Self::deny(format!(
                        "writes to protected repository metadata path `{rel}` are forbidden"
                    )));
                }
            }
        }
        None
    }
}

impl PolicyEvaluator for WorkspacePolicyEvaluator {
    fn evaluator_id(&self) -> &'static str {
        "tier0-workspace-confinement"
    }

    fn tier(&self) -> EvaluatorTier {
        EvaluatorTier::Tier0FastPredicate
    }

    fn evaluate(&mut self, args: &ResolvedArgs) -> InterventionVerdict {
        if args.canonical_json.contains('\0') {
            return Self::deny("null byte in arguments");
        }
        let lower = args.canonical_json.to_ascii_lowercase();
        if lower.contains("/etc/shadow")
            || lower.contains("credentials.env")
            || lower.contains("169.254.169.254")
        {
            return Self::deny("forbidden secret/metadata target");
        }

        if matches!(
            args.tool_name.as_str(),
            "patch_apply" | "exec_command" | "profile_probe"
        ) && !self.allow_write
        {
            return Self::deny(format!(
                "`{}` disabled in ReadOnly posture; pass `--allow-write` to enable",
                args.tool_name
            ));
        }

        if !WORKSPACE_TOOL_NAMES.contains(&args.tool_name.as_str()) {
            return InterventionVerdict::Proceed;
        }

        let Ok(parsed) = Json::parse(&args.canonical_json) else {
            return Self::deny("malformed tool arguments JSON");
        };

        match args.tool_name.as_str() {
            "read_slice" | "read_outline" | "patch_validate" | "patch_apply" => {
                let forbid_vcs = args.tool_name == "patch_apply";
                if let Some(v) = self.check_repo_and_paths(&parsed, true, forbid_vcs) {
                    return v;
                }
            }
            "search_literals" | "search_regex" | "search_files" | "exec_command"
            | "read_symbol" | "profile_probe" => {
                if let Some(v) = self.check_repo_and_paths(&parsed, false, false) {
                    return v;
                }
            }
            "verify_probe" => {
                if let Some(v) = self.check_repo_and_paths(&parsed, false, false) {
                    return v;
                }
                if let Some(target) = parsed.field("target").and_then(Json::as_str)
                    && !is_safe_rel_path(target)
                {
                    return Self::deny(format!("unsafe relative path `{target}` in `target`"));
                }
                if let Some(files) = parsed.field("hunks_by_file").and_then(Json::as_array) {
                    for item in files {
                        if let Some(rel) = item.field("rel_path").and_then(Json::as_str)
                            && !is_safe_rel_path(rel)
                        {
                            return Self::deny(format!(
                                "unsafe relative path `{rel}` in `hunks_by_file`"
                            ));
                        }
                    }
                }
            }
            "workspace_manifest" => {}
            "read_batch" => {
                let Some(reqs) = parsed.field("requests").and_then(Json::as_array) else {
                    return Self::deny("missing required `requests` array");
                };
                if reqs.is_empty() || reqs.len() > 4 {
                    return Self::deny("`requests` must contain 1..=4 items");
                }
                for req in reqs {
                    if let Some(v) = self.check_repo_and_paths(req, true, false) {
                        return v;
                    }
                }
            }
            "arena_slice"
                if parsed
                    .field("handle")
                    .and_then(Json::as_u64_lenient)
                    .is_none() =>
            {
                return Self::deny("missing required integer `handle`");
            }
            _ => {}
        }

        InterventionVerdict::Proceed
    }
}

/// Builds a [`PolicyGate`] configured for the registered `repos` and write posture.
#[must_use]
pub fn build_workspace_policy_gate(
    repos: &BTreeMap<String, PathBuf>,
    allow_write: bool,
) -> PolicyGate {
    build_workspace_policy_gate_with_hierarchy(repos, allow_write, None)
}

/// Builds a [`PolicyGate`] with optional `.hexcore/` `Out of Scope` and `Allowed Paths` rules.
#[must_use]
pub fn build_workspace_policy_gate_with_hierarchy(
    repos: &BTreeMap<String, PathBuf>,
    allow_write: bool,
    hierarchy: Option<&ContextHierarchy>,
) -> PolicyGate {
    let mut gate = PolicyGate::new();
    gate.register(Box::new(WorkspacePolicyEvaluator {
        allowed_repos: repos.keys().cloned().collect(),
        allow_write,
    }));
    if let Some(h) = hierarchy {
        gate.register(Box::new(HierarchyPolicyEvaluator {
            out_of_scope_prefixes: h.out_of_scope_prefixes.clone(),
            allowed_paths: h.allowed_paths.clone(),
        }));
    }
    gate
}

/// Checks whether a relative path is free of traversal, root prefixes, and NUL bytes (`O(|rel|)`).
#[must_use]
pub fn is_safe_rel_path(rel: &str) -> bool {
    if rel.starts_with('/') || rel.starts_with('\\') || rel.contains('\0') {
        return false;
    }
    for comp in Path::new(rel).components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return false;
        }
    }
    true
}

fn touches_protected_metadata(rel: &str) -> bool {
    let clean = rel.trim().trim_start_matches("./");
    clean == ".git"
        || clean.starts_with(".git/")
        || clean == ".jj"
        || clean.starts_with(".jj/")
        || clean == "credentials.env"
        || clean.ends_with("/credentials.env")
}

/// Canonicalizes `--repo <alias>=<dir>` pairs into a deterministic `BTreeMap` (`O(R log R)`).
pub fn canonicalize_repos(repos: &[(String, String)]) -> Result<BTreeMap<String, PathBuf>, String> {
    let mut map = BTreeMap::new();
    for (alias, raw_dir) in repos {
        let canon = fs::canonicalize(raw_dir)
            .map_err(|e| format!("failed to resolve --repo `{alias}={raw_dir}`: {e}"))?;
        if !canon.is_dir() {
            return Err(format!(
                "--repo `{alias}={raw_dir}` does not point to a directory"
            ));
        }
        map.insert(alias.clone(), canon);
    }
    Ok(map)
}

/// Resolves `rel` strictly beneath `root`, rejecting symlinks for citation verification (`O(D)`).
pub fn resolve_confined_path(root: &Path, rel: &str) -> Result<PathBuf, String> {
    if !is_safe_rel_path(rel) {
        return Err(format!("unsafe relative path `{rel}`"));
    }
    let canon_root = fs::canonicalize(root).map_err(|e| format!("repo root unavailable: {e}"))?;
    let clean = rel.trim().trim_start_matches("./");
    if clean.is_empty() || clean == "." {
        return Ok(canon_root);
    }

    let mut cursor = canon_root.clone();
    for comp in Path::new(clean).components() {
        let Component::Normal(seg) = comp else {
            continue;
        };
        cursor.push(seg);
        let meta =
            fs::symlink_metadata(&cursor).map_err(|e| format!("path `{rel}` unavailable: {e}"))?;
        if meta.file_type().is_symlink() {
            return Err(format!("symlink traversal denied on `{rel}`"));
        }
    }
    let canon = fs::canonicalize(&cursor).map_err(|e| format!("path `{rel}` unavailable: {e}"))?;
    if !canon.starts_with(&canon_root) {
        return Err(format!("path `{rel}` escapes confined repo root"));
    }
    Ok(canon)
}

/// Counts `(verified, invalid)` repository path citations across inline tokens and Markdown links.
#[must_use]
pub fn verify_citations(text: &str, repos: &BTreeMap<String, PathBuf>) -> (u32, u32) {
    let (grounded, ungrounded, invalid) = verify_grounded_citations_inner(text, repos, None);
    (grounded.saturating_add(ungrounded), invalid)
}

/// Counts `(verified_grounded, ungrounded_existing, invalid)` repository path citations.
///
/// Citations matching an existing confined path count as `verified_grounded` only when
/// present in `verified_read_paths` (`<alias>:<rel_path>`).
#[must_use]
pub fn verify_grounded_citations(
    text: &str,
    repos: &BTreeMap<String, PathBuf>,
    verified_read_paths: &BTreeSet<String>,
) -> (u32, u32, u32) {
    verify_grounded_citations_inner(text, repos, Some(verified_read_paths))
}

fn verify_grounded_citations_inner(
    text: &str,
    repos: &BTreeMap<String, PathBuf>,
    verified_reads: Option<&BTreeSet<String>>,
) -> (u32, u32, u32) {
    if repos.is_empty() {
        return (0, 0, 0);
    }
    let mut seen = BTreeSet::new();
    let mut verified = 0u32;
    let mut ungrounded = 0u32;
    let mut invalid = 0u32;

    for raw_tok in text.split(|c: char| {
        c.is_whitespace() || matches!(c, '`' | '(' | ')' | '[' | ']' | ',' | ';' | '\'' | '"')
    }) {
        let trimmed = raw_tok.trim_matches('.');
        if trimmed.is_empty()
            || trimmed.starts_with("http://")
            || trimmed.starts_with("https://")
            || trimmed.starts_with("file://")
        {
            continue;
        }
        let candidate = if let Some((alias, rest)) = trimmed.split_once(':')
            && repos.contains_key(alias)
        {
            let clean = rest
                .split(&[':', '#'][..])
                .next()
                .unwrap_or("")
                .trim_start_matches("./")
                .trim_end_matches('/');
            if clean.is_empty() || (!clean.contains('.') && !clean.contains('/')) {
                None
            } else {
                Some((alias.to_owned(), clean.to_owned()))
            }
        } else {
            let clean = trimmed
                .split(&[':', '#'][..])
                .next()
                .unwrap_or("")
                .trim_start_matches("./")
                .trim_end_matches('/');
            if ["crates/", "adapters/", "docs/", "fabric/", "xtask/"]
                .iter()
                .any(|p| clean.starts_with(p))
            {
                let mut found_alias = None;
                for (alias, root) in repos {
                    if resolve_confined_path(root, clean).is_ok() {
                        found_alias = Some(alias.clone());
                        break;
                    }
                }
                found_alias.map(|a| (a, clean.to_owned()))
            } else {
                None
            }
        };

        if let Some((alias, rel)) = candidate
            && seen.insert((alias.clone(), rel.clone()))
        {
            if repos
                .get(&alias)
                .is_some_and(|root| resolve_confined_path(root, &rel).is_ok())
            {
                if let Some(reads) = verified_reads
                    && !reads.contains(&canonical_cite_key(&alias, &rel))
                {
                    ungrounded = ungrounded.saturating_add(1);
                } else {
                    verified = verified.saturating_add(1);
                }
            } else {
                invalid = invalid.saturating_add(1);
            }
        }
    }
    (verified, ungrounded, invalid)
}

pub(crate) fn json_error(msg: &str) -> String {
    let mut out = String::from("{\"ok\":false,\"error\":");
    push_json_escaped(&mut out, msg);
    out.push('}');
    out
}

fn canonical_cite_key(alias: &str, rel: &str) -> String {
    let clean = rel.trim().trim_start_matches("./").trim_end_matches('/');
    format!("{alias}:{clean}")
}

pub(crate) fn resolve_repo_entry<'a>(
    parsed: &Json,
    repos: &'a BTreeMap<String, PathBuf>,
) -> Result<(&'a str, &'a PathBuf), (String, bool, bool)> {
    let alias = match parsed.field("repo").and_then(Json::as_str) {
        Some(a) => a,
        None if repos.len() == 1 => repos
            .keys()
            .next()
            .map(String::as_str)
            .ok_or_else(|| (json_error("no repo configured"), false, false))?,
        None => {
            return Err((
                String::from("{\"ok\":false,\"error\":\"missing `repo` alias\"}"),
                false,
                true,
            ));
        }
    };
    let Some((k, root)) = repos.get_key_value(alias) else {
        let valid: Vec<&str> = repos.keys().map(String::as_str).collect();
        return Err((
            json_error(&format!(
                "unknown repo alias `{alias}`; registered aliases: [{}]",
                valid.join(", ")
            )),
            false,
            false,
        ));
    };
    Ok((k.as_str(), root))
}

fn open_tools_for_repo(root: &Path) -> Result<WorkspaceTools<LinuxConfinedFs>, String> {
    let fs = LinuxConfinedFs::new(root).map_err(|e| format!("confined fs init failed: {e:?}"))?;
    Ok(WorkspaceTools::new(fs))
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 0x0f)]));
    }
    out
}

fn hex_decode_32(hex: &str) -> Result<[u8; 32], String> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 {
        return Err(format!(
            "expected 64-char hex SHA-256 digest, got {} chars",
            trimmed.len()
        ));
    }
    let mut out = [0u8; 32];
    let bytes = trimmed.as_bytes();
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(10 + (b - b'a')),
        b'A'..=b'F' => Ok(10 + (b - b'A')),
        _ => Err(format!("invalid hex digit `{}`", char::from(b))),
    }
}

/// Executes a workspace tool backed by `WorkspaceTools<LinuxConfinedFs>`, `StepArena`,
/// `SessionSpillStore`, and `OsSandboxPort`.
///
/// Returns `(result_json, ok, schema_error)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_workspace_tool<S, G>(
    name: &str,
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    default_search_roots: &[String],
    hierarchy: Option<&ContextHierarchy>,
    step_arena: &StepArena,
    spill: &mut SessionSpillStore,
    sandbox: &mut S,
    lease_proof: &ActiveLeaseProof,
    gate_proof: RuntimeGatedProof,
    mint_extra_gate: G,
    verified_read_paths: &mut BTreeSet<String>,
    usable_input_tokens: u64,
) -> (String, bool, bool)
where
    S: OsSandboxPort,
    G: FnMut() -> Result<RuntimeGatedProof, String>,
{
    let masked_rel_paths: &[String] = hierarchy
        .map(|h| h.out_of_scope_prefixes.as_slice())
        .unwrap_or(&[]);
    match name {
        "read_slice" => exec_read_slice(args_json, repos, verified_read_paths, usable_input_tokens),
        "read_batch" => exec_read_batch(args_json, repos, verified_read_paths, usable_input_tokens),
        "read_outline" => exec_read_outline(args_json, repos),
        "read_symbol" => exec_read_symbol(args_json, repos, verified_read_paths),
        "workspace_manifest" => exec_workspace_manifest(repos, hierarchy),
        "search_literals" => exec_search_literals(args_json, repos, default_search_roots),
        "search_regex" => exec_search_regex(args_json, repos, default_search_roots),
        "search_files" => exec_search_files(args_json, repos, default_search_roots),
        "patch_validate" => exec_patch_validate(args_json, repos, step_arena),
        "patch_apply" => exec_patch_apply(args_json, repos, step_arena, lease_proof, gate_proof),
        "exec_command" => exec_confined_command(
            args_json,
            repos,
            masked_rel_paths,
            spill,
            sandbox,
            lease_proof,
            gate_proof,
        ),
        "arena_slice" => exec_arena_slice(args_json, spill),
        "verify_probe" => exec_verify_probe(
            args_json,
            repos,
            hierarchy,
            step_arena,
            spill,
            sandbox,
            lease_proof,
            gate_proof,
        ),
        "profile_probe" => exec_profile_probe(
            args_json,
            repos,
            masked_rel_paths,
            spill,
            sandbox,
            lease_proof,
            gate_proof,
            mint_extra_gate,
        ),
        _ => (
            json_error(&format!("unknown workspace tool `{name}`")),
            false,
            true,
        ),
    }
}

/// Confined `read_slice` helper for deterministic symbolic pre-grounding (`GROUNDED_TRANSDUCER`).
pub(crate) fn exec_confined_read_slice_raw(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    verified_read_paths: &mut BTreeSet<String>,
) -> (String, bool, bool) {
    exec_read_slice(args_json, repos, verified_read_paths, u64::MAX)
}

/// Confined `read_symbol` helper for deterministic symbolic pre-grounding (`GROUNDED_TRANSDUCER`).
pub(crate) fn exec_confined_read_symbol_raw(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    verified_read_paths: &mut BTreeSet<String>,
) -> (String, bool, bool) {
    exec_read_symbol(args_json, repos, verified_read_paths)
}

fn scaled_tool_byte_cap(usable_input_tokens: u64, default_cap: usize) -> usize {
    if usable_input_tokens >= 12_000 {
        default_cap
    } else {
        ((usable_input_tokens as usize).saturating_mul(5) / 4).clamp(1_024, default_cap)
    }
}

fn exec_read_slice(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    verified_read_paths: &mut BTreeSet<String>,
    usable_input_tokens: u64,
) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (json_error("invalid arguments JSON"), false, true);
    };
    let (alias, root) = match resolve_repo_entry(&parsed, repos) {
        Ok(pair) => pair,
        Err(err) => return err,
    };
    let Some(rel) = parsed.field("rel_path").and_then(Json::as_str) else {
        return (json_error("missing `rel_path`"), false, true);
    };
    let start_line = parsed
        .field("start_line")
        .and_then(Json::as_u64_lenient)
        .unwrap_or(1)
        .max(1) as usize;
    let end_line = parsed
        .field("end_line")
        .and_then(Json::as_u64_lenient)
        .unwrap_or((start_line + DEFAULT_SLICE_MAX_LINES - 1) as u64) as usize;

    let max_bytes = scaled_tool_byte_cap(usable_input_tokens, DEFAULT_SLICE_MAX_BYTES);
    let tools = match open_tools_for_repo(root) {
        Ok(t) => t,
        Err(e) => return (json_error(&e), false, false),
    };
    match read::slice(
        &tools,
        rel,
        start_line,
        end_line,
        DEFAULT_SLICE_MAX_LINES,
        max_bytes,
    ) {
        Ok(res) => {
            verified_read_paths.insert(canonical_cite_key(alias, rel));
            let mut out = String::from("{\"ok\":true,\"repo\":");
            push_json_escaped(&mut out, alias);
            out.push_str(",\"rel_path\":");
            push_json_escaped(&mut out, &res.path);
            out.push_str(&format!(
                ",\"start_line\":{},\"end_line\":{},\"total_lines\":{},\"truncated\":{},\"content\":",
                res.window.start_line,
                res.window.end_line,
                res.window.total_lines,
                res.window.truncated
            ));
            push_json_escaped(&mut out, &res.window.content);
            out.push('}');
            (out, true, false)
        }
        Err(err) => (json_error(&err.to_string()), false, false),
    }
}

fn exec_read_batch(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    verified_read_paths: &mut BTreeSet<String>,
    usable_input_tokens: u64,
) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (json_error("invalid arguments JSON"), false, true);
    };
    let Some(reqs) = parsed.field("requests").and_then(Json::as_array) else {
        return (json_error("missing `requests` array"), false, true);
    };

    let total_cap = scaled_tool_byte_cap(usable_input_tokens, DEFAULT_BATCH_TOTAL_MAX_BYTES);
    let per_file_cap = if usable_input_tokens < 12_000 {
        DEFAULT_BATCH_PER_FILE_MAX_BYTES
            .min(total_cap / reqs.len().clamp(1, 4))
            .max(768)
    } else {
        DEFAULT_BATCH_PER_FILE_MAX_BYTES
    };
    let mut rem_total = total_cap;
    let mut out = String::from("{\"ok\":true,\"files\":[");
    for (idx, req) in reqs.iter().take(4).enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let (alias, root) = match resolve_repo_entry(req, repos) {
            Ok(pair) => pair,
            Err((err_json, _, _)) => {
                out.push_str(&err_json);
                continue;
            }
        };
        let Some(rel) = req.field("rel_path").and_then(Json::as_str) else {
            out.push_str(&json_error("missing `rel_path`"));
            continue;
        };
        let start_line = req
            .field("start_line")
            .and_then(Json::as_u64_lenient)
            .unwrap_or(1)
            .max(1) as usize;
        let end_line = req
            .field("end_line")
            .and_then(Json::as_u64_lenient)
            .unwrap_or((start_line + DEFAULT_BATCH_PER_FILE_MAX_LINES - 1) as u64)
            as usize;
        let cap = per_file_cap.min(rem_total);
        let tools = match open_tools_for_repo(root) {
            Ok(t) => t,
            Err(e) => {
                out.push_str(&json_error(&e));
                continue;
            }
        };
        match read::slice(
            &tools,
            rel,
            start_line,
            end_line,
            DEFAULT_BATCH_PER_FILE_MAX_LINES,
            cap,
        ) {
            Ok(res) => {
                verified_read_paths.insert(canonical_cite_key(alias, rel));
                rem_total = rem_total.saturating_sub(res.window.content.len());
                out.push_str("{\"ok\":true,\"repo\":");
                push_json_escaped(&mut out, alias);
                out.push_str(",\"rel_path\":");
                push_json_escaped(&mut out, &res.path);
                out.push_str(&format!(
                    ",\"start_line\":{},\"end_line\":{},\"total_lines\":{},\"truncated\":{},\"content\":",
                    res.window.start_line,
                    res.window.end_line,
                    res.window.total_lines,
                    res.window.truncated
                ));
                push_json_escaped(&mut out, &res.window.content);
                out.push('}');
            }
            Err(err) => out.push_str(&json_error(&err.to_string())),
        }
    }
    out.push_str("]}");
    (out, true, false)
}

fn exec_read_outline(args_json: &str, repos: &BTreeMap<String, PathBuf>) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (json_error("invalid arguments JSON"), false, true);
    };
    let (alias, root) = match resolve_repo_entry(&parsed, repos) {
        Ok(pair) => pair,
        Err(err) => return err,
    };
    let Some(rel) = parsed.field("rel_path").and_then(Json::as_str) else {
        return (json_error("missing `rel_path`"), false, true);
    };
    let tools = match open_tools_for_repo(root) {
        Ok(t) => t,
        Err(e) => return (json_error(&e), false, false),
    };
    match read::outline(&tools, rel) {
        Ok(items) => {
            let mut out = String::from("{\"ok\":true,\"repo\":");
            push_json_escaped(&mut out, alias);
            out.push_str(",\"rel_path\":");
            push_json_escaped(&mut out, rel);
            out.push_str(",\"items\":[");
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str("{\"kind\":");
                push_json_escaped(&mut out, item.kind.as_str());
                out.push_str(",\"name\":");
                push_json_escaped(&mut out, &item.name);
                out.push_str(&format!(
                    ",\"start_line\":{},\"end_line\":{}}}",
                    item.start_line, item.end_line
                ));
            }
            out.push_str("]}");
            (out, true, false)
        }
        Err(err) => (json_error(&err.to_string()), false, false),
    }
}

#[derive(Serialize)]
struct SymbolMatchEntry {
    rel_path: String,
    kind: &'static str,
    name: String,
    decl_start_line: usize,
    decl_end_line: usize,
    start_line: usize,
    end_line: usize,
    truncated: bool,
    content: String,
}

#[derive(Serialize)]
struct ReadSymbolReport {
    ok: bool,
    repo: String,
    symbol: String,
    matches: Vec<SymbolMatchEntry>,
}

fn exec_read_symbol(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    verified_read_paths: &mut BTreeSet<String>,
) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (json_error("invalid arguments JSON"), false, true);
    };
    let (alias, root) = match resolve_repo_entry(&parsed, repos) {
        Ok(pair) => pair,
        Err(err) => return err,
    };
    let Some(symbol) = parsed.field("symbol").and_then(Json::as_str) else {
        return (json_error("missing `symbol`"), false, true);
    };
    let kind_filter = parsed.field("kind").and_then(Json::as_str);
    let rel_path = parsed.field("rel_path").and_then(Json::as_str);
    let subpath = parsed.field("subpath").and_then(Json::as_str);
    let max_matches = parsed
        .field("max_matches")
        .and_then(Json::as_u64_lenient)
        .map_or(2, |n| n as usize);
    let tools = match open_tools_for_repo(root) {
        Ok(t) => t,
        Err(e) => return (json_error(&e), false, false),
    };
    match read::read_symbol(&tools, symbol, kind_filter, rel_path, subpath, max_matches) {
        Ok(found) => {
            let mut entries = Vec::with_capacity(found.len());
            for m in found {
                verified_read_paths.insert(canonical_cite_key(alias, &m.path));
                entries.push(SymbolMatchEntry {
                    rel_path: m.path,
                    kind: m.kind.as_str(),
                    name: m.name,
                    decl_start_line: m.decl_start_line,
                    decl_end_line: m.decl_end_line,
                    start_line: m.window.start_line,
                    end_line: m.window.end_line,
                    truncated: m.window.truncated,
                    content: m.window.content,
                });
            }
            let report = ReadSymbolReport {
                ok: true,
                repo: alias.to_owned(),
                symbol: symbol.to_owned(),
                matches: entries,
            };
            match serde_json::to_string(&report) {
                Ok(json) => (json, true, false),
                Err(e) => (json_error(&format!("serialize failed: {e}")), false, false),
            }
        }
        Err(err) => (json_error(&err.to_string()), false, false),
    }
}

#[derive(Serialize)]
struct MilestoneManifestEntry {
    id: String,
    completed: bool,
    command: String,
}

#[derive(Serialize)]
struct HierarchyManifestEntry {
    active_initiative: Option<String>,
    out_of_scope_prefixes: Vec<String>,
    allowed_paths: Vec<String>,
    milestones: Vec<MilestoneManifestEntry>,
}

#[derive(Serialize)]
struct WorkspaceManifestReport {
    ok: bool,
    repo_aliases: Vec<String>,
    default_repo: Option<String>,
    hierarchy: Option<HierarchyManifestEntry>,
}

fn exec_workspace_manifest(
    repos: &BTreeMap<String, PathBuf>,
    hierarchy: Option<&ContextHierarchy>,
) -> (String, bool, bool) {
    let repo_aliases: Vec<String> = repos.keys().cloned().collect();
    let default_repo = (repo_aliases.len() == 1).then(|| repo_aliases[0].clone());
    let hierarchy_entry = hierarchy.map(|h| HierarchyManifestEntry {
        active_initiative: h.active_initiative.clone(),
        out_of_scope_prefixes: h.out_of_scope_prefixes.clone(),
        allowed_paths: h.allowed_paths.clone(),
        milestones: h
            .milestones
            .iter()
            .map(|m| MilestoneManifestEntry {
                id: m.id.clone(),
                completed: m.completed,
                command: m.command.clone(),
            })
            .collect(),
    });
    let report = WorkspaceManifestReport {
        ok: true,
        repo_aliases,
        default_repo,
        hierarchy: hierarchy_entry,
    };
    match serde_json::to_string(&report) {
        Ok(json) => (json, true, false),
        Err(e) => (json_error(&format!("serialize failed: {e}")), false, false),
    }
}

fn search_subpaths(parsed: &Json, default_search_roots: &[String]) -> Vec<String> {
    match parsed.field("subpath").and_then(Json::as_str) {
        Some(sub) if sub.trim() != "." && !sub.trim().is_empty() => vec![sub.to_owned()],
        _ if !default_search_roots.is_empty() => default_search_roots.to_vec(),
        _ => vec![String::from(".")],
    }
}

fn parse_search_options(subpath: String, max_hits: usize) -> SearchOptions {
    SearchOptions {
        subpath,
        max_hits: max_hits.clamp(1, DEFAULT_MAX_HITS),
        max_file_bytes: DEFAULT_MAX_FILE_BYTES,
        respect_gitignore: true,
    }
}

fn requested_max_hits(parsed: &Json) -> usize {
    parsed
        .field("max_hits")
        .and_then(Json::as_u64_lenient)
        .map_or(DEFAULT_MAX_HITS, |n| {
            (n as usize).clamp(1, DEFAULT_MAX_HITS)
        })
}

fn format_search_hits(alias: &str, hits: &[search::SearchHit]) -> String {
    let mut out = String::from("{\"ok\":true,\"repo\":");
    push_json_escaped(&mut out, alias);
    out.push_str(",\"hits\":[");
    for (idx, hit) in hits.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"path\":");
        push_json_escaped(&mut out, &hit.path);
        out.push_str(&format!(",\"line\":{},\"snippet\":", hit.line));
        push_json_escaped(&mut out, &hit.snippet);
        out.push('}');
    }
    out.push_str("]}");
    out
}

fn exec_search_literals(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    default_search_roots: &[String],
) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (json_error("invalid arguments JSON"), false, true);
    };
    let (alias, root) = match resolve_repo_entry(&parsed, repos) {
        Ok(pair) => pair,
        Err(err) => return err,
    };
    let mut patterns = parsed
        .field("patterns")
        .map(Json::as_str_array)
        .unwrap_or_default();
    if patterns.is_empty()
        && let Some(single) = parsed.field("pattern").and_then(Json::as_str)
        && !single.is_empty()
    {
        patterns.push(single.to_owned());
    }
    if patterns.is_empty() {
        return (
            json_error("missing non-empty `patterns` array"),
            false,
            true,
        );
    }
    let case_insensitive = parsed
        .field("case_insensitive")
        .and_then(Json::as_bool)
        .unwrap_or(true);
    let max_hits = requested_max_hits(&parsed);
    let subpaths = search_subpaths(&parsed, default_search_roots);
    let tools = match open_tools_for_repo(root) {
        Ok(t) => t,
        Err(e) => return (json_error(&e), false, false),
    };
    let pat_refs: Vec<&str> = patterns.iter().map(String::as_str).collect();
    let mut all_hits = Vec::new();
    for subpath in subpaths {
        let rem = max_hits.saturating_sub(all_hits.len());
        if rem == 0 {
            break;
        }
        let opts = parse_search_options(subpath, rem);
        match search::literals(&tools, &pat_refs, case_insensitive, &opts) {
            Ok(hits) => all_hits.extend(hits),
            Err(WorkspaceError::Sandbox(hexcore_ports::containment::SandboxError::NotFound(_)))
                if !default_search_roots.is_empty() => {}
            Err(err) => return (json_error(&err.to_string()), false, false),
        }
    }
    (format_search_hits(alias, &all_hits), true, false)
}

fn exec_search_regex(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    default_search_roots: &[String],
) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (json_error("invalid arguments JSON"), false, true);
    };
    let (alias, root) = match resolve_repo_entry(&parsed, repos) {
        Ok(pair) => pair,
        Err(err) => return err,
    };
    let Some(pattern) = parsed.field("pattern").and_then(Json::as_str) else {
        return (json_error("missing `pattern`"), false, true);
    };
    let max_hits = requested_max_hits(&parsed);
    let subpaths = search_subpaths(&parsed, default_search_roots);
    let tools = match open_tools_for_repo(root) {
        Ok(t) => t,
        Err(e) => return (json_error(&e), false, false),
    };
    let mut all_hits = Vec::new();
    for subpath in subpaths {
        let rem = max_hits.saturating_sub(all_hits.len());
        if rem == 0 {
            break;
        }
        let opts = parse_search_options(subpath, rem);
        match search::regex(&tools, pattern, &opts) {
            Ok(hits) => all_hits.extend(hits),
            Err(WorkspaceError::Sandbox(hexcore_ports::containment::SandboxError::NotFound(_)))
                if !default_search_roots.is_empty() => {}
            Err(err) => return (json_error(&err.to_string()), false, false),
        }
    }
    (format_search_hits(alias, &all_hits), true, false)
}

fn exec_search_files(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    default_search_roots: &[String],
) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (json_error("invalid arguments JSON"), false, true);
    };
    let (alias, root) = match resolve_repo_entry(&parsed, repos) {
        Ok(pair) => pair,
        Err(err) => return err,
    };
    let Some(glob) = parsed.field("glob").and_then(Json::as_str) else {
        return (json_error("missing `glob`"), false, true);
    };
    let max_hits = requested_max_hits(&parsed);
    let subpaths = search_subpaths(&parsed, default_search_roots);
    let tools = match open_tools_for_repo(root) {
        Ok(t) => t,
        Err(e) => return (json_error(&e), false, false),
    };
    let mut all_files = Vec::new();
    for subpath in subpaths {
        let rem = max_hits.saturating_sub(all_files.len());
        if rem == 0 {
            break;
        }
        let opts = parse_search_options(subpath, rem);
        match search::files(&tools, glob, &opts) {
            Ok(files) => all_files.extend(files),
            Err(WorkspaceError::Sandbox(hexcore_ports::containment::SandboxError::NotFound(_)))
                if !default_search_roots.is_empty() => {}
            Err(err) => return (json_error(&err.to_string()), false, false),
        }
    }
    let mut out = String::from("{\"ok\":true,\"repo\":");
    push_json_escaped(&mut out, alias);
    out.push_str(",\"files\":[");
    for (idx, f) in all_files.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_escaped(&mut out, f);
    }
    out.push_str("]}");
    (out, true, false)
}

fn parse_hunks(parsed: &Json) -> Result<Vec<PatchHunk>, (String, bool, bool)> {
    let Some(raw_hunks) = parsed.field("hunks").and_then(Json::as_array) else {
        return Err((json_error("missing `hunks` array"), false, true));
    };
    let mut hunks = Vec::with_capacity(raw_hunks.len());
    for h in raw_hunks {
        let Some(search) = h.field("search").and_then(Json::as_str) else {
            return Err((json_error("hunk missing `search` string"), false, true));
        };
        let Some(replace) = h.field("replace").and_then(Json::as_str) else {
            return Err((json_error("hunk missing `replace` string"), false, true));
        };
        hunks.push(PatchHunk {
            search: search.to_owned(),
            replace: replace.to_owned(),
        });
    }
    Ok(hunks)
}

fn exec_patch_validate(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    step_arena: &StepArena,
) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (json_error("invalid arguments JSON"), false, true);
    };
    let (alias, root) = match resolve_repo_entry(&parsed, repos) {
        Ok(pair) => pair,
        Err(err) => return err,
    };
    let Some(rel) = parsed.field("rel_path").and_then(Json::as_str) else {
        return (json_error("missing `rel_path`"), false, true);
    };
    let allow_create = parsed
        .field("allow_create")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let hunks = match parse_hunks(&parsed) {
        Ok(h) => h,
        Err(err) => return err,
    };
    let tools = match open_tools_for_repo(root) {
        Ok(t) => t,
        Err(e) => return (json_error(&e), false, false),
    };
    match patch::validate(&tools, rel, &hunks, allow_create, step_arena) {
        Ok(validated) => {
            let mut out = String::from("{\"ok\":true,\"repo\":");
            push_json_escaped(&mut out, alias);
            out.push_str(",\"path\":");
            push_json_escaped(&mut out, &validated.receipt.path);
            out.push_str(",\"pre_image_digest\":");
            push_json_escaped(&mut out, &hex_encode(&validated.receipt.pre_image_digest));
            out.push_str(",\"post_image_digest\":");
            push_json_escaped(&mut out, &hex_encode(&validated.receipt.post_image_digest));
            out.push_str(",\"unified_diff\":");
            push_json_escaped(&mut out, &validated.receipt.unified_diff);
            out.push('}');
            (out, true, false)
        }
        Err(err) => (json_error(&err.to_string()), false, false),
    }
}

fn exec_patch_apply(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    step_arena: &StepArena,
    lease_proof: &ActiveLeaseProof,
    gate_proof: RuntimeGatedProof,
) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (json_error("invalid arguments JSON"), false, true);
    };
    let (alias, root) = match resolve_repo_entry(&parsed, repos) {
        Ok(pair) => pair,
        Err(err) => return err,
    };
    let Some(rel) = parsed.field("rel_path").and_then(Json::as_str) else {
        return (json_error("missing `rel_path`"), false, true);
    };
    let allow_create = parsed
        .field("allow_create")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let expected_pre = if let Some(raw) = parsed
        .field("expected_pre_image_digest")
        .and_then(Json::as_str)
    {
        match hex_decode_32(raw) {
            Ok(d) => Some(d),
            Err(e) => return (json_error(&e), false, true),
        }
    } else {
        None
    };
    let hunks = match parse_hunks(&parsed) {
        Ok(h) => h,
        Err(err) => return err,
    };
    let mut tools = match open_tools_for_repo(root) {
        Ok(t) => t,
        Err(e) => return (json_error(&e), false, false),
    };
    let validated = match patch::validate(&tools, rel, &hunks, allow_create, step_arena) {
        Ok(v) => v,
        Err(err) => return (json_error(&err.to_string()), false, false),
    };
    if let Some(expected) = expected_pre
        && validated.receipt.pre_image_digest != expected
    {
        return (
            json_error("expected_pre_image_digest did not match current file digest"),
            false,
            false,
        );
    }
    let receipt = validated.receipt.clone();
    match patch::apply(&mut tools, validated, lease_proof, gate_proof) {
        Ok((post_digest, _inverse)) => {
            let mut out = String::from("{\"ok\":true,\"repo\":");
            push_json_escaped(&mut out, alias);
            out.push_str(",\"path\":");
            push_json_escaped(&mut out, &receipt.path);
            out.push_str(",\"pre_image_digest\":");
            push_json_escaped(&mut out, &hex_encode(&receipt.pre_image_digest));
            out.push_str(",\"post_image_digest\":");
            push_json_escaped(&mut out, &hex_encode(&post_digest));
            out.push_str(",\"unified_diff\":");
            push_json_escaped(&mut out, &receipt.unified_diff);
            out.push('}');
            (out, true, false)
        }
        Err(err) => (json_error(&err.to_string()), false, false),
    }
}

fn exec_confined_command<S: OsSandboxPort>(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    masked_rel_paths: &[String],
    spill: &mut SessionSpillStore,
    sandbox: &mut S,
    lease_proof: &ActiveLeaseProof,
    gate_proof: RuntimeGatedProof,
) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (json_error("invalid arguments JSON"), false, true);
    };
    let (alias, root) = match resolve_repo_entry(&parsed, repos) {
        Ok(pair) => pair,
        Err(err) => return err,
    };
    let Some(program) = parsed.field("program").and_then(Json::as_str) else {
        return (json_error("missing `program`"), false, true);
    };
    if program.trim().is_empty() {
        return (json_error("`program` must be non-empty"), false, true);
    }
    let args = parsed
        .field("args")
        .map(Json::as_str_array)
        .unwrap_or_default();
    let always_spill = parsed
        .field("always_spill")
        .and_then(Json::as_bool)
        .unwrap_or(false);

    let att = match sandbox.verify_confinement() {
        Ok(att) => att,
        Err(err) => {
            return (
                json_error(&format!("sandbox verify failed: {err:?}")),
                false,
                false,
            );
        }
    };
    let confined_proof = match attest_sandbox_confined(&att) {
        Ok(p) => p,
        Err(err) => {
            return (
                json_error(&format!("sandbox attestation failed: {err:?}")),
                false,
                false,
            );
        }
    };

    let cmd = ConfinedCommand {
        program: program.to_owned(),
        args,
        workspace_root: root.to_string_lossy().into_owned(),
        is_mcp_server: false,
        masked_rel_paths: masked_rel_paths.to_vec(),
    };
    let mut bridge = ArenaSpillBridge(spill);
    match exec::command(
        sandbox,
        &mut bridge,
        cmd,
        always_spill,
        lease_proof,
        gate_proof,
        &confined_proof,
    ) {
        Ok(outcome) => {
            let mut out = String::from("{\"ok\":");
            out.push_str(if outcome.exit_code == 0 {
                "true"
            } else {
                "false"
            });
            out.push_str(",\"repo\":");
            push_json_escaped(&mut out, alias);
            out.push_str(&format!(
                ",\"exit_code\":{},\"total_bytes\":{},\"truncated\":{}",
                outcome.exit_code, outcome.total_bytes, outcome.truncated
            ));
            if let Some(handle) = outcome.spilled_handle {
                out.push_str(&format!(",\"handle\":{}", handle.0));
            }
            out.push_str(",\"summary\":");
            push_json_escaped(&mut out, &outcome.summary);
            out.push('}');
            (out, outcome.exit_code == 0, false)
        }
        Err(err) => (json_error(&err.to_string()), false, false),
    }
}

fn exec_arena_slice(args_json: &str, spill: &SessionSpillStore) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (json_error("invalid arguments JSON"), false, true);
    };
    let Some(handle_id) = parsed.field("handle").and_then(Json::as_u64_lenient) else {
        return (json_error("missing `handle`"), false, true);
    };
    let start_line = parsed
        .field("start_line")
        .and_then(Json::as_u64_lenient)
        .unwrap_or(1)
        .max(1) as usize;
    let end_line = parsed
        .field("end_line")
        .and_then(Json::as_u64_lenient)
        .unwrap_or((start_line + DEFAULT_SLICE_MAX_LINES - 1) as u64) as usize;
    let max_bytes = parsed
        .field("max_bytes")
        .and_then(Json::as_u64_lenient)
        .map_or(DEFAULT_SLICE_MAX_BYTES, |n| {
            (n as usize).clamp(1, DEFAULT_SLICE_MAX_BYTES)
        });
    let regex_pattern = parsed
        .field("regex")
        .or_else(|| parsed.field("regex_pattern"))
        .and_then(Json::as_str);

    // Bridge read-only access by borrowing via a temporary wrapper or direct `SessionSpillStore`.
    struct ReadOnlySpillView<'a>(&'a SessionSpillStore);
    impl SpillStore for ReadOnlySpillView<'_> {
        fn put_bytes(&mut self, _bytes: &[u8]) -> Result<SpillHandle, WorkspaceError> {
            Err(WorkspaceError::SpillStoreError(String::from(
                "read-only spill view",
            )))
        }
        fn get_bytes(&self, handle: SpillHandle) -> Option<&[u8]> {
            self.0.get(ArenaHandle(handle.0))
        }
        fn slice_lines(
            &self,
            handle: SpillHandle,
            start_line: usize,
            end_line: usize,
            max_bytes: usize,
        ) -> Option<SpillLineWindow> {
            self.0
                .slice_lines_bounded(ArenaHandle(handle.0), start_line, end_line, max_bytes)
                .map(|s| SpillLineWindow {
                    handle,
                    start_line: s.start_line,
                    end_line: s.end_line,
                    total_lines: s.total_lines,
                    total_bytes: s.total_bytes,
                    truncated: s.truncated,
                    content: s.content,
                })
        }
    }

    let req = ArenaSliceRequest {
        handle: SpillHandle(handle_id),
        start_line,
        end_line,
        max_bytes,
        regex_pattern,
    };
    let view = ReadOnlySpillView(spill);
    match exec::arena_slice(&view, &req) {
        Ok(resp) => {
            let mut out = format!(
                "{{\"ok\":true,\"handle\":{},\"start_line\":{},\"end_line\":{},\"total_lines\":{},\"total_bytes\":{},\"truncated\":{},\"content\":",
                resp.handle.0,
                resp.start_line,
                resp.end_line,
                resp.total_lines,
                resp.total_bytes,
                resp.truncated
            );
            push_json_escaped(&mut out, &resp.content);
            out.push('}');
            (out, true, false)
        }
        Err(err) => (json_error(&err.to_string()), false, false),
    }
}

#[cfg(test)]
mod tests {
    use hexcore_kernel::lease::LeaseState;
    use hexcore_kernel::ledger::{WorkItemId, WorkerId};
    use hexcore_ports::containment::GateDecision;
    use hexcore_sandbox::LinuxOsSandbox;

    use super::*;

    #[test]
    fn workspace_tools_gate_and_execute_read_search_and_patch_validate() {
        let base = std::env::temp_dir().join(format!("hexcore-rt-wstools-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let repo = base.join("repo");
        fs::create_dir_all(repo.join("src")).expect("mkdir");
        fs::write(
            repo.join("src/lib.rs"),
            "pub fn beta_fn() -> u32 {\n    10\n}\n",
        )
        .expect("write");

        let mut repos = BTreeMap::new();
        repos.insert(String::from("app"), fs::canonicalize(&repo).unwrap());

        let mut ro_gate = build_workspace_policy_gate(&repos, false);
        assert!(matches!(
            ro_gate.evaluate(ResolvedArgs {
                tool_name: String::from("read_slice"),
                call_id: String::from("1"),
                canonical_json: String::from("{\"rel_path\":\"../etc/passwd\"}"),
            }),
            GateDecision::Denied { .. }
        ));
        assert!(matches!(
            ro_gate.evaluate(ResolvedArgs {
                tool_name: String::from("patch_apply"),
                call_id: String::from("2"),
                canonical_json: String::from(
                    "{\"rel_path\":\"src/lib.rs\",\"hunks\":[{\"search\":\"10\",\"replace\":\"20\"}]}"
                ),
            }),
            GateDecision::Denied { .. }
        ));

        let cleared = ro_gate.evaluate(ResolvedArgs {
            tool_name: String::from("search_regex"),
            call_id: String::from("3"),
            canonical_json: String::from("{\"pattern\":\"fn beta_fn\"}"),
        });
        let GateDecision::Cleared { proof, .. } = cleared else {
            panic!("expected cleared search_regex");
        };

        let mut lease_state = LeaseState::new(WorkItemId(1));
        let guard = lease_state.claim_lease(WorkerId(1), 0).expect("lease");
        let step_arena = StepArena::new(256 * 1024, true).expect("arena");
        let mut spill = SessionSpillStore::new(256 * 1024).expect("spill");
        let mut sbx = LinuxOsSandbox::default();
        let mut reads = BTreeSet::new();

        let (re_json, re_ok, _) = execute_workspace_tool(
            "search_regex",
            "{\"pattern\":\"fn beta_fn\"}",
            &repos,
            &[],
            None,
            &step_arena,
            &mut spill,
            &mut sbx,
            guard.proof(),
            proof,
            || Err(String::from("unused")),
            &mut reads,
            u64::MAX,
        );
        assert!(re_ok);
        assert!(re_json.contains("src/lib.rs"));

        let GateDecision::Cleared { proof: p_out, .. } = ro_gate.evaluate(ResolvedArgs {
            tool_name: String::from("read_outline"),
            call_id: String::from("3b"),
            canonical_json: String::from("{\"rel_path\":\"src/lib.rs\"}"),
        }) else {
            panic!("expected cleared read_outline");
        };
        let (out_json, out_ok, _) = execute_workspace_tool(
            "read_outline",
            "{\"rel_path\":\"src/lib.rs\"}",
            &repos,
            &[],
            None,
            &step_arena,
            &mut spill,
            &mut sbx,
            guard.proof(),
            p_out,
            || Err(String::from("unused")),
            &mut reads,
            u64::MAX,
        );
        assert!(out_ok);
        assert!(out_json.contains("beta_fn"));
        assert!(!reads.contains("app:src/lib.rs"));

        let GateDecision::Cleared { proof: p_sym, .. } = ro_gate.evaluate(ResolvedArgs {
            tool_name: String::from("read_symbol"),
            call_id: String::from("3c"),
            canonical_json: String::from("{\"symbol\":\"beta_fn\"}"),
        }) else {
            panic!("expected cleared read_symbol");
        };
        let (sym_json, sym_ok, _) = execute_workspace_tool(
            "read_symbol",
            "{\"symbol\":\"beta_fn\"}",
            &repos,
            &[],
            None,
            &step_arena,
            &mut spill,
            &mut sbx,
            guard.proof(),
            p_sym,
            || Err(String::from("unused")),
            &mut reads,
            u64::MAX,
        );
        assert!(sym_ok);
        assert!(sym_json.contains("10"));
        assert!(reads.contains("app:src/lib.rs"));

        let (vc, uc, ic) = verify_grounded_citations("see app:src/lib.rs", &repos, &reads);
        assert_eq!((vc, uc, ic), (1, 0, 0));

        let GateDecision::Cleared { proof: p_man, .. } = ro_gate.evaluate(ResolvedArgs {
            tool_name: String::from("workspace_manifest"),
            call_id: String::from("3d"),
            canonical_json: String::from("{}"),
        }) else {
            panic!("expected cleared workspace_manifest");
        };
        let (man_json, man_ok, _) = execute_workspace_tool(
            "workspace_manifest",
            "{}",
            &repos,
            &[],
            None,
            &step_arena,
            &mut spill,
            &mut sbx,
            guard.proof(),
            p_man,
            || Err(String::from("unused")),
            &mut reads,
            u64::MAX,
        );
        assert!(man_ok);
        assert!(man_json.contains("\"default_repo\":\"app\""));

        assert!(matches!(
            ro_gate.evaluate(ResolvedArgs {
                tool_name: String::from("read_slice"),
                call_id: String::from("3e"),
                canonical_json: String::from("{\"repo\":\"wrong\",\"rel_path\":\"src/lib.rs\"}"),
            }),
            GateDecision::Denied { ref reason, .. } if reason.contains("registered aliases: [app]")
        ));

        let GateDecision::Cleared { proof: p2, .. } = ro_gate.evaluate(ResolvedArgs {
            tool_name: String::from("read_batch"),
            call_id: String::from("4"),
            canonical_json: String::from("{\"requests\":[{\"rel_path\":\"src/lib.rs\"}]}"),
        }) else {
            panic!("expected cleared read_batch");
        };
        let (batch_json, batch_ok, _) = execute_workspace_tool(
            "read_batch",
            "{\"requests\":[{\"rel_path\":\"src/lib.rs\"}]}",
            &repos,
            &[],
            None,
            &step_arena,
            &mut spill,
            &mut sbx,
            guard.proof(),
            p2,
            || Err(String::from("unused")),
            &mut reads,
            u64::MAX,
        );
        assert!(batch_ok);
        assert!(batch_json.contains("beta_fn"));
        assert!(reads.contains("app:src/lib.rs"));

        let GateDecision::Cleared { proof: p3, .. } = ro_gate.evaluate(ResolvedArgs {
            tool_name: String::from("patch_validate"),
            call_id: String::from("5"),
            canonical_json: String::from(
                "{\"rel_path\":\"src/lib.rs\",\"hunks\":[{\"search\":\"    10\",\"replace\":\"    99\"}]}",
            ),
        }) else {
            panic!("expected cleared patch_validate");
        };
        let (val_json, val_ok, _) = execute_workspace_tool(
            "patch_validate",
            "{\"rel_path\":\"src/lib.rs\",\"hunks\":[{\"search\":\"    10\",\"replace\":\"    99\"}]}",
            &repos,
            &[],
            None,
            &step_arena,
            &mut spill,
            &mut sbx,
            guard.proof(),
            p3,
            || Err(String::from("unused")),
            &mut reads,
            u64::MAX,
        );
        assert!(val_ok);
        assert!(val_json.contains("+    99"));

        let (lit_json, lit_ok, _) =
            exec_search_literals("{\"patterns\":[\"beta_fn\"]}", &repos, &[]);
        assert!(lit_ok);
        assert!(lit_json.contains("src/lib.rs"));

        let (files_json, files_ok, _) = exec_search_files("{\"glob\":\"**/*.rs\"}", &repos, &[]);
        assert!(files_ok);
        assert!(files_json.contains("src/lib.rs"));

        // `profile_probe` must be denied in ReadOnly posture; `verify_probe` is allowed.
        assert!(matches!(
            ro_gate.evaluate(ResolvedArgs {
                tool_name: String::from("profile_probe"),
                call_id: String::from("6a"),
                canonical_json: String::from("{\"program\":\"/usr/bin/true\"}"),
            }),
            GateDecision::Denied { .. }
        ));
        if Path::new("/usr/bin/cc").is_file() && sbx.verify_confinement().is_ok() {
            fs::write(repo.join("src/check.c"), "int ok_fn(void) { return 7; }\n").unwrap();
            let bad_args = "{\"mode\":\"compile\",\"target\":\"src/check.c\",\"hunks_by_file\":[{\"rel_path\":\"src/check.c\",\"hunks\":[{\"search\":\"int ok_fn(void) { return 7; }\",\"replace\":\"int ok_fn(void) { return BAD_SYM; }\"}]}]}";
            let GateDecision::Cleared { proof: p_bad, .. } = ro_gate.evaluate(ResolvedArgs {
                tool_name: String::from("verify_probe"),
                call_id: String::from("6b"),
                canonical_json: String::from(bad_args),
            }) else {
                panic!("expected cleared verify_probe");
            };
            let (bad_json, bad_ok, _) = execute_workspace_tool(
                "verify_probe",
                bad_args,
                &repos,
                &[],
                None,
                &step_arena,
                &mut spill,
                &mut sbx,
                guard.proof(),
                p_bad,
                || Err(String::from("unused")),
                &mut reads,
                u64::MAX,
            );
            assert!(!bad_ok, "broken C hunk should fail compile: {bad_json}");
            assert!(
                bad_json.contains("\"staged_ephemerally\":true"),
                "expected staged_ephemerally in: {bad_json}"
            );
            assert_eq!(
                fs::read_to_string(repo.join("src/check.c")).unwrap(),
                "int ok_fn(void) { return 7; }\n"
            );

            let good_args = "{\"mode\":\"compile\",\"target\":\"src/check.c\",\"hunks_by_file\":[{\"rel_path\":\"src/check.c\",\"hunks\":[{\"search\":\"int ok_fn(void) { return 7; }\",\"replace\":\"int ok_fn(void) { return 42; }\"}]}]}";
            let GateDecision::Cleared { proof: p_good, .. } = ro_gate.evaluate(ResolvedArgs {
                tool_name: String::from("verify_probe"),
                call_id: String::from("6c"),
                canonical_json: String::from(good_args),
            }) else {
                panic!("expected cleared verify_probe");
            };
            let (good_json, good_ok, _) = execute_workspace_tool(
                "verify_probe",
                good_args,
                &repos,
                &[],
                None,
                &step_arena,
                &mut spill,
                &mut sbx,
                guard.proof(),
                p_good,
                || Err(String::from("unused")),
                &mut reads,
                u64::MAX,
            );
            assert!(good_ok, "valid C hunk should compile: {good_json}");
            assert_eq!(
                fs::read_to_string(repo.join("src/check.c")).unwrap(),
                "int ok_fn(void) { return 7; }\n"
            );

            let mut rw_gate = build_workspace_policy_gate(&repos, true);
            let prof_args = "{\"program\":\"/usr/bin/true\",\"runs\":3}";
            let GateDecision::Cleared { proof: p_prof, .. } = rw_gate.evaluate(ResolvedArgs {
                tool_name: String::from("profile_probe"),
                call_id: String::from("6d"),
                canonical_json: String::from(prof_args),
            }) else {
                panic!("expected cleared profile_probe");
            };
            let mut n = 0u32;
            let (prof_json, prof_ok, _) = execute_workspace_tool(
                "profile_probe",
                prof_args,
                &repos,
                &[],
                None,
                &step_arena,
                &mut spill,
                &mut sbx,
                guard.proof(),
                p_prof,
                || {
                    n += 1;
                    match rw_gate.evaluate(ResolvedArgs {
                        tool_name: String::from("profile_probe"),
                        call_id: format!("6d-{n}"),
                        canonical_json: String::from(prof_args),
                    }) {
                        GateDecision::Cleared { proof, .. } => Ok(proof),
                        other => Err(format!("denied: {other:?}")),
                    }
                },
                &mut reads,
                u64::MAX,
            );
            assert!(prof_ok, "profile_probe failed: {prof_json}");
            assert!(prof_json.contains("\"runs\":3"));
        }

        drop(guard);
        let _ = fs::remove_dir_all(&base);
    }
}
