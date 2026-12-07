//! Class A workspace patching tools: rolling line-hash exact match, unique
//! whitespace-normalized fallback, arena-allocated candidate post-images,
//! atomic lease/gate-proved commits, and digest-checked rollback.
//!
//! Time complexity:
//! - `validate`: `O(B_file + B_hunks)` for line indexing, polynomial rolling-hash
//!   matching, candidate assembly in caller `Allocator`, and unified diff generation.
//! - `apply`: `O(B_file + B_new)` via `ConfinedFsPort::atomic_swap_beneath`.
//! - `rollback`: `O(B_current + B_restored)` verifying `current_digest == post_image_digest`.
//!
//! Space complexity: `O(B_file + B_new)` inside caller allocator `A` for candidate post-image.

use core::alloc::Allocator;

use hexcore_kernel::lease::ActiveLeaseProof;
use hexcore_ports::containment::RuntimeGatedProof;

use crate::{
    ConfinedFsPort, PreImageDigest, SwapMode, WorkspaceError, WorkspaceTools, read_confined_bytes,
    sha256,
};

/// Maximum source file size accepted by `patch::validate` / `patch::rollback` (`16 MiB`).
pub const MAX_PATCH_FILE_BYTES: usize = 16 * 1024 * 1024;

const ROLLING_BASE: u64 = 0x9e37_79b9_7f4a_7c15;

/// Single search-and-replace hunk applied to a target file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchHunk {
    pub search: String,
    pub replace: String,
}

/// Receipt returned by [`validate`] describing the exact pre/post image digests and diff.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchReceipt {
    pub path: String,
    pub pre_image_digest: [u8; 32],
    pub post_image_digest: [u8; 32],
    pub unified_diff: String,
}

/// Exact byte span inside the post-image replaced during [`rollback`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InverseSpan {
    pub post_start_byte: usize,
    pub post_end_byte: usize,
    pub original_bytes: Vec<u8>,
}

/// Inverse patch metadata returned by [`apply`] and consumed by [`rollback`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InverseHunk {
    pub path: String,
    pub pre_image_digest: [u8; 32],
    pub post_image_digest: [u8; 32],
    pub spans: Vec<InverseSpan>,
    pub created_new: bool,
}

/// Validated candidate patch whose post-image buffer resides inside caller allocator `A`
/// (e.g. `&StepArena`).
#[derive(Debug)]
pub struct ValidatedPatch<A: Allocator> {
    pub receipt: PatchReceipt,
    pub expected_pre_image: PreImageDigest,
    pub swap_mode: SwapMode,
    pub candidate_bytes: Vec<u8, A>,
    pub inverse_hunk: InverseHunk,
}

#[derive(Debug, Clone, Copy)]
struct LineSlice<'a> {
    start_byte: usize,
    end_byte: usize,
    raw_with_eol: &'a [u8],
    trimmed_eol: &'a str,
}

#[derive(Debug, Clone)]
struct MatchedEdit {
    hunk_index: usize,
    start_line: usize,
    end_line: usize,
    start_byte: usize,
    end_byte: usize,
    matched_original: String,
    replacement_bytes: String,
}

/// Validates `hunks` against `rel_path` without mutating disk, allocating the candidate
/// post-image inside `alloc` (`O(B_file + B_hunks)`).
///
/// Exact line matching runs first via polynomial rolling line hashes; if zero exact matches
/// exist, unique whitespace-normalized fallback runs (`count == 1`; ambiguous matches fail
/// closed with 1-based candidate line numbers).
pub fn validate<F: ConfinedFsPort, A: Allocator>(
    tools: &WorkspaceTools<F>,
    rel_path: &str,
    hunks: &[PatchHunk],
    allow_create: bool,
    alloc: A,
) -> Result<ValidatedPatch<A>, WorkspaceError> {
    if hunks.is_empty() {
        return Err(WorkspaceError::InvalidArgument(String::from(
            "patch requires at least one hunk",
        )));
    }

    let read_res = read_confined_bytes(tools.fs(), rel_path, MAX_PATCH_FILE_BYTES);
    match read_res {
        Ok(bytes) => {
            if bytes.iter().take(8192).any(|&b| b == 0) {
                return Err(WorkspaceError::BinaryFile {
                    path: rel_path.to_owned(),
                });
            }
            let text = core::str::from_utf8(&bytes).map_err(|_| WorkspaceError::InvalidUtf8 {
                path: rel_path.to_owned(),
            })?;
            validate_existing(rel_path, text, &bytes, hunks, alloc)
        }
        Err(WorkspaceError::Sandbox(hexcore_ports::containment::SandboxError::NotFound(_)))
            if allow_create && hunks.len() == 1 && hunks[0].search.is_empty() =>
        {
            let new_text = &hunks[0].replace;
            let mut candidate = Vec::new_in(alloc);
            candidate
                .try_reserve_exact(new_text.len())
                .map_err(|_| WorkspaceError::ArenaAllocationFailed)?;
            candidate.extend_from_slice(new_text.as_bytes());
            let post_digest = sha256(&candidate);
            let unified_diff = format_new_file_diff(rel_path, new_text);
            let receipt = PatchReceipt {
                path: rel_path.to_owned(),
                pre_image_digest: [0u8; 32],
                post_image_digest: post_digest,
                unified_diff,
            };
            let inverse_hunk = InverseHunk {
                path: rel_path.to_owned(),
                pre_image_digest: [0u8; 32],
                post_image_digest: post_digest,
                spans: vec![InverseSpan {
                    post_start_byte: 0,
                    post_end_byte: new_text.len(),
                    original_bytes: Vec::new(),
                }],
                created_new: true,
            };
            Ok(ValidatedPatch {
                receipt,
                expected_pre_image: PreImageDigest::Absent,
                swap_mode: SwapMode::CreateNoReplace,
                candidate_bytes: candidate,
                inverse_hunk,
            })
        }
        Err(err) => Err(err),
    }
}

/// Commits a [`ValidatedPatch`] atomically through `ConfinedFsPort::atomic_swap_beneath`,
/// requiring `&ActiveLeaseProof`, `RuntimeGatedProof`, and matching `PreImageDigest`
/// (`O(B_existing + B_new)`).
pub fn apply<F: ConfinedFsPort, A: Allocator>(
    tools: &mut WorkspaceTools<F>,
    validated: ValidatedPatch<A>,
    lease: &ActiveLeaseProof,
    gate: RuntimeGatedProof,
) -> Result<([u8; 32], InverseHunk), WorkspaceError> {
    let committed_digest = tools.fs_mut().atomic_swap_beneath(
        &validated.receipt.path,
        &validated.candidate_bytes,
        validated.expected_pre_image,
        validated.swap_mode,
        lease,
        gate,
    )?;
    if committed_digest != validated.receipt.post_image_digest {
        return Err(WorkspaceError::DigestMismatch {
            path: validated.receipt.path,
            expected: validated.receipt.post_image_digest,
            actual: committed_digest,
        });
    }
    Ok((committed_digest, validated.inverse_hunk))
}

/// Rolls back an applied patch after verifying `current_digest == inverse.post_image_digest`
/// (`O(B_current + B_restored)`).
pub fn rollback<F: ConfinedFsPort, A: Allocator>(
    tools: &mut WorkspaceTools<F>,
    inverse: &InverseHunk,
    lease: &ActiveLeaseProof,
    gate: RuntimeGatedProof,
    alloc: A,
) -> Result<[u8; 32], WorkspaceError> {
    if inverse.created_new {
        return Err(WorkspaceError::InvalidArgument(format!(
            "cannot rollback newly created file `{}` without unlink capability",
            inverse.path
        )));
    }
    let current_bytes = read_confined_bytes(tools.fs(), &inverse.path, MAX_PATCH_FILE_BYTES)?;
    let current_digest = sha256(&current_bytes);
    if current_digest != inverse.post_image_digest {
        return Err(WorkspaceError::DigestMismatch {
            path: inverse.path.clone(),
            expected: inverse.post_image_digest,
            actual: current_digest,
        });
    }

    let mut delta_sum: isize = 0;
    let mut prev_end = 0usize;
    for span in &inverse.spans {
        if span.post_start_byte < prev_end
            || span.post_start_byte > span.post_end_byte
            || span.post_end_byte > current_bytes.len()
        {
            return Err(WorkspaceError::InvalidArgument(format!(
                "corrupt inverse span [{}, {}) for `{}`",
                span.post_start_byte, span.post_end_byte, inverse.path
            )));
        }
        delta_sum += span.original_bytes.len() as isize
            - (span.post_end_byte - span.post_start_byte) as isize;
        prev_end = span.post_end_byte;
    }

    let restored_cap = (current_bytes.len() as isize + delta_sum).max(0) as usize;
    let mut restored_bytes = Vec::new_in(alloc);
    restored_bytes
        .try_reserve_exact(restored_cap)
        .map_err(|_| WorkspaceError::ArenaAllocationFailed)?;

    let mut cursor = 0usize;
    for span in &inverse.spans {
        restored_bytes.extend_from_slice(&current_bytes[cursor..span.post_start_byte]);
        restored_bytes.extend_from_slice(&span.original_bytes);
        cursor = span.post_end_byte;
    }
    restored_bytes.extend_from_slice(&current_bytes[cursor..]);

    let restored_digest = sha256(&restored_bytes);
    if restored_digest != inverse.pre_image_digest {
        return Err(WorkspaceError::DigestMismatch {
            path: inverse.path.clone(),
            expected: inverse.pre_image_digest,
            actual: restored_digest,
        });
    }
    let restored = tools.fs_mut().atomic_swap_beneath(
        &inverse.path,
        &restored_bytes,
        PreImageDigest::Present(inverse.post_image_digest),
        SwapMode::ReplaceExisting,
        lease,
        gate,
    )?;
    Ok(restored)
}

fn validate_existing<A: Allocator>(
    rel_path: &str,
    text: &str,
    bytes: &[u8],
    hunks: &[PatchHunk],
    alloc: A,
) -> Result<ValidatedPatch<A>, WorkspaceError> {
    let lines = split_lines_preserving_eol(text);
    let exact_hashes = compute_line_hashes(&lines, false);
    let norm_strings: Vec<String> = lines.iter().map(|l| normalize_ws(l.trimmed_eol)).collect();
    let norm_hashes = compute_str_hashes(&norm_strings);

    let mut edits = Vec::with_capacity(hunks.len());
    for (hunk_index, hunk) in hunks.iter().enumerate() {
        if hunk.search.is_empty() {
            return Err(WorkspaceError::InvalidArgument(format!(
                "hunk #{hunk_index} search block must be non-empty for existing file `{rel_path}`"
            )));
        }
        let search_lines = split_lines_preserving_eol(&hunk.search);
        if search_lines.is_empty() {
            return Err(WorkspaceError::HunkNotFound { hunk_index });
        }

        let match_start = find_unique_match(
            hunk_index,
            &lines,
            &exact_hashes,
            &norm_strings,
            &norm_hashes,
            &search_lines,
        )?;
        let match_end = match_start + search_lines.len();
        let start_byte = lines[match_start].start_byte;
        let end_byte = lines[match_end - 1].end_byte;
        let matched_original = text[start_byte..end_byte].to_owned();

        let mut replacement_bytes = hunk.replace.clone();
        // Preserve trailing line ending if target slice ended with `\n` and replacement omitted it.
        let orig_ends_nl = matched_original.ends_with('\n');
        if orig_ends_nl && !replacement_bytes.is_empty() && !replacement_bytes.ends_with('\n') {
            replacement_bytes.push('\n');
        }

        edits.push(MatchedEdit {
            hunk_index,
            start_line: match_start,
            end_line: match_end,
            start_byte,
            end_byte,
            matched_original,
            replacement_bytes,
        });
    }

    edits.sort_by_key(|e| e.start_byte);
    for pair in edits.windows(2) {
        if pair[0].end_byte > pair[1].start_byte {
            return Err(WorkspaceError::InvalidArgument(format!(
                "hunks #{} and #{} overlap in `{rel_path}`",
                pair[0].hunk_index, pair[1].hunk_index
            )));
        }
    }

    let delta_sum: isize = edits
        .iter()
        .map(|e| e.replacement_bytes.len() as isize - (e.end_byte - e.start_byte) as isize)
        .sum();
    let expected_cap = (bytes.len() as isize + delta_sum).max(0) as usize;
    let mut candidate = Vec::new_in(alloc);
    candidate
        .try_reserve_exact(expected_cap)
        .map_err(|_| WorkspaceError::ArenaAllocationFailed)?;

    let mut cursor = 0usize;
    let mut inverse_spans = Vec::with_capacity(edits.len());
    for edit in &edits {
        candidate.extend_from_slice(&bytes[cursor..edit.start_byte]);
        let post_start_byte = candidate.len();
        candidate.extend_from_slice(edit.replacement_bytes.as_bytes());
        let post_end_byte = candidate.len();
        cursor = edit.end_byte;
        inverse_spans.push(InverseSpan {
            post_start_byte,
            post_end_byte,
            original_bytes: edit.matched_original.as_bytes().to_vec(),
        });
    }
    candidate.extend_from_slice(&bytes[cursor..]);

    let pre_digest = sha256(bytes);
    let post_digest = sha256(&candidate);
    let unified_diff = format_unified_diff(rel_path, &lines, &edits);

    let receipt = PatchReceipt {
        path: rel_path.to_owned(),
        pre_image_digest: pre_digest,
        post_image_digest: post_digest,
        unified_diff,
    };
    let inverse_hunk = InverseHunk {
        path: rel_path.to_owned(),
        pre_image_digest: pre_digest,
        post_image_digest: post_digest,
        spans: inverse_spans,
        created_new: false,
    };

    Ok(ValidatedPatch {
        receipt,
        expected_pre_image: PreImageDigest::Present(pre_digest),
        swap_mode: SwapMode::ReplaceExisting,
        candidate_bytes: candidate,
        inverse_hunk,
    })
}

fn find_unique_match(
    hunk_index: usize,
    file_lines: &[LineSlice<'_>],
    file_exact_hashes: &[u64],
    file_norm_lines: &[String],
    file_norm_hashes: &[u64],
    search_lines: &[LineSlice<'_>],
) -> Result<usize, WorkspaceError> {
    let k = search_lines.len();
    if k > file_lines.len() {
        return Err(WorkspaceError::HunkNotFound { hunk_index });
    }

    // Phase 1: Rolling line-hash exact match.
    let search_exact_hashes = compute_line_hashes(search_lines, false);
    let exact_hits = rolling_window_matches(file_exact_hashes, &search_exact_hashes, |start| {
        (0..k).all(|j| file_lines[start + j].trimmed_eol == search_lines[j].trimmed_eol)
    });
    if exact_hits.len() == 1 {
        return Ok(exact_hits[0]);
    }
    if exact_hits.len() > 1 {
        return Err(WorkspaceError::AmbiguousMatch {
            hunk_index,
            candidate_lines: exact_hits.into_iter().map(|idx| idx + 1).collect(),
        });
    }

    // Phase 2: Unique whitespace-normalized fallback.
    let search_norm: Vec<String> = search_lines
        .iter()
        .map(|l| normalize_ws(l.trimmed_eol))
        .collect();
    let search_norm_hashes = compute_str_hashes(&search_norm);
    let norm_hits = rolling_window_matches(file_norm_hashes, &search_norm_hashes, |start| {
        (0..k).all(|j| file_norm_lines[start + j] == search_norm[j])
    });
    if norm_hits.len() == 1 {
        return Ok(norm_hits[0]);
    }
    if norm_hits.len() > 1 {
        return Err(WorkspaceError::AmbiguousMatch {
            hunk_index,
            candidate_lines: norm_hits.into_iter().map(|idx| idx + 1).collect(),
        });
    }

    Err(WorkspaceError::HunkNotFound { hunk_index })
}

fn rolling_window_matches(
    haystack_hashes: &[u64],
    needle_hashes: &[u64],
    verify: impl Fn(usize) -> bool,
) -> Vec<usize> {
    let n = haystack_hashes.len();
    let k = needle_hashes.len();
    if k == 0 || k > n {
        return Vec::new();
    }

    let mut pow_k = 1u64;
    let mut needle_hash = 0u64;
    let mut window_hash = 0u64;
    for i in 0..k {
        pow_k = pow_k.wrapping_mul(ROLLING_BASE);
        needle_hash = needle_hash
            .wrapping_mul(ROLLING_BASE)
            .wrapping_add(needle_hashes[i]);
        window_hash = window_hash
            .wrapping_mul(ROLLING_BASE)
            .wrapping_add(haystack_hashes[i]);
    }

    let mut hits = Vec::new();
    if window_hash == needle_hash && verify(0) {
        hits.push(0);
    }
    for start in 1..=(n - k) {
        let outgoing = haystack_hashes[start - 1].wrapping_mul(pow_k);
        window_hash = window_hash
            .wrapping_mul(ROLLING_BASE)
            .wrapping_add(haystack_hashes[start + k - 1])
            .wrapping_sub(outgoing);
        if window_hash == needle_hash && verify(start) {
            hits.push(start);
        }
    }
    hits
}

fn split_lines_preserving_eol(text: &str) -> Vec<LineSlice<'_>> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            let end = idx + 1;
            let raw = &bytes[start..end];
            let trimmed = text[start..end].trim_end_matches(['\r', '\n']);
            out.push(LineSlice {
                start_byte: start,
                end_byte: end,
                raw_with_eol: raw,
                trimmed_eol: trimmed,
            });
            start = end;
        }
    }
    if start < bytes.len() {
        let end = bytes.len();
        out.push(LineSlice {
            start_byte: start,
            end_byte: end,
            raw_with_eol: &bytes[start..end],
            trimmed_eol: text[start..end].trim_end_matches(['\r', '\n']),
        });
    }
    out
}

fn compute_line_hashes(lines: &[LineSlice<'_>], _norm: bool) -> Vec<u64> {
    lines
        .iter()
        .map(|l| fnv1a_64(l.trimmed_eol.as_bytes()))
        .collect()
}

fn compute_str_hashes(lines: &[String]) -> Vec<u64> {
    lines.iter().map(|s| fnv1a_64(s.as_bytes())).collect()
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn normalize_ws(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_ws = false;
    for ch in line.trim().chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    out
}

fn format_new_file_diff(path: &str, content: &str) -> String {
    let new_lines = split_lines_preserving_eol(content);
    let mut diff = format!(
        "--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,{} @@\n",
        new_lines.len()
    );
    for l in new_lines {
        diff.push('+');
        diff.push_str(l.trimmed_eol);
        diff.push('\n');
    }
    diff
}

fn format_unified_diff(path: &str, lines: &[LineSlice<'_>], edits: &[MatchedEdit]) -> String {
    use core::fmt::Write as _;

    let mut diff = format!("--- a/{path}\n+++ b/{path}\n");
    let mut line_delta: isize = 0;
    for edit in edits {
        let ctx_before_start = edit.start_line.saturating_sub(3);
        let ctx_after_end = (edit.end_line + 3).min(lines.len());
        let rep_lines = split_lines_preserving_eol(&edit.replacement_bytes);

        let old_count = ctx_after_end - ctx_before_start;
        let orig_count = edit.end_line - edit.start_line;
        let new_count = old_count - orig_count + rep_lines.len();
        let old_start_1 = ctx_before_start + 1;
        let new_start_1 = ((ctx_before_start as isize) + 1 + line_delta).max(1);

        let _ = writeln!(
            &mut diff,
            "@@ -{old_start_1},{old_count} +{new_start_1},{new_count} @@"
        );
        for line in &lines[ctx_before_start..edit.start_line] {
            diff.push(' ');
            diff.push_str(line.trimmed_eol);
            diff.push('\n');
        }
        for line in &lines[edit.start_line..edit.end_line] {
            diff.push('-');
            diff.push_str(line.trimmed_eol);
            diff.push('\n');
        }
        for line in &rep_lines {
            diff.push('+');
            diff.push_str(line.trimmed_eol);
            diff.push('\n');
        }
        for line in &lines[edit.end_line..ctx_after_end] {
            diff.push(' ');
            diff.push_str(line.trimmed_eol);
            diff.push('\n');
        }
        let _ = lines[edit.start_line].raw_with_eol;
        line_delta += (rep_lines.len() as isize) - (orig_count as isize);
    }
    diff
}

#[cfg(test)]
mod tests {
    use alloc::alloc::Global;

    use hexcore_kernel::lease::LeaseState;
    use hexcore_kernel::ledger::{WorkItemId, WorkerId};
    use hexcore_ports::containment::{
        EvaluatorTier, GateDecision, InterventionVerdict, PolicyEvaluator, PolicyGate,
        ResolvedArgs, RuntimeGatedProof, SandboxError,
    };

    use super::*;
    use crate::FakeConfinedFs;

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

    fn clear_gate() -> RuntimeGatedProof {
        let mut gate = PolicyGate::new();
        gate.register(Box::new(AllowAll));
        match gate.evaluate(ResolvedArgs {
            tool_name: String::from("patch"),
            call_id: String::from("p1"),
            canonical_json: String::from("{}"),
        }) {
            GateDecision::Cleared { proof, .. } => proof,
            other => panic!("unexpected decision: {other:?}"),
        }
    }

    #[test]
    fn exact_match_whitespace_fallback_ambiguous_fail_closed_and_rollback() {
        let mut fake = FakeConfinedFs::new();
        fake.insert_file(
            "src/lib.rs",
            b"fn alpha() {\n    let   x = 1;\n}\n\nfn dup() {}\nfn dup() {}\n".to_vec(),
        );
        let mut tools = WorkspaceTools::new(fake);

        // Ambiguous match fails closed with candidate line numbers [5, 6].
        let ambig = validate(
            &tools,
            "src/lib.rs",
            &[PatchHunk {
                search: String::from("fn dup() {}"),
                replace: String::from("fn dup_fixed() {}"),
            }],
            false,
            Global,
        )
        .unwrap_err();
        assert_eq!(
            ambig,
            WorkspaceError::AmbiguousMatch {
                hunk_index: 0,
                candidate_lines: vec![5, 6],
            }
        );

        // Unique whitespace-normalized fallback matches line 2 (`let   x = 1;` vs `let x = 1;`).
        let validated = validate(
            &tools,
            "src/lib.rs",
            &[PatchHunk {
                search: String::from("fn alpha() {\n  let x = 1;\n}"),
                replace: String::from("fn alpha() {\n    let x = 42;\n}"),
            }],
            false,
            Global,
        )
        .expect("unique whitespace-normalized patch validates");
        assert!(validated.receipt.unified_diff.contains("-    let   x = 1;"));
        assert!(validated.receipt.unified_diff.contains("+    let x = 42;"));

        let mut lease_state = LeaseState::new(WorkItemId(1));
        let lease_guard = lease_state.claim_lease(WorkerId(1), 0).unwrap();

        let (post_digest, inverse) =
            apply(&mut tools, validated, lease_guard.proof(), clear_gate())
                .expect("apply succeeds");
        assert_eq!(
            tools.fs().raw_file("src/lib.rs").unwrap(),
            b"fn alpha() {\n    let x = 42;\n}\n\nfn dup() {}\nfn dup() {}\n"
        );

        // Rollback succeeds when current digest matches post_image_digest.
        let restored_digest = rollback(
            &mut tools,
            &inverse,
            lease_guard.proof(),
            clear_gate(),
            Global,
        )
        .expect("rollback succeeds");
        assert_eq!(restored_digest, inverse.pre_image_digest);
        assert_eq!(
            tools.fs().raw_file("src/lib.rs").unwrap(),
            b"fn alpha() {\n    let   x = 1;\n}\n\nfn dup() {}\nfn dup() {}\n"
        );

        // Re-apply then simulate external edit -> rollback must reject with DigestMismatch.
        let revalidated = validate(
            &tools,
            "src/lib.rs",
            &[PatchHunk {
                search: String::from("let x = 1;"),
                replace: String::from("let x = 99;"),
            }],
            false,
            Global,
        )
        .unwrap();
        let (post2, inverse2) =
            apply(&mut tools, revalidated, lease_guard.proof(), clear_gate()).unwrap();
        assert_ne!(post2, post_digest);

        tools
            .fs_mut()
            .insert_file("src/lib.rs", b"// external edit\n".to_vec());
        let rb_err = rollback(
            &mut tools,
            &inverse2,
            lease_guard.proof(),
            clear_gate(),
            Global,
        )
        .unwrap_err();
        assert!(matches!(rb_err, WorkspaceError::DigestMismatch { .. }));

        let _ = lease_guard.commit(&mut lease_state);
    }

    #[test]
    fn toctou_exdev_symlink_and_noreplace_fail_closed() {
        let mut fake = FakeConfinedFs::new();
        fake.insert_file("src/target.rs", b"fn v1() {}\n".to_vec());
        fake.insert_file("src/existing.txt", b"taken\n".to_vec());
        fake.insert_symlink("src/sym.rs");
        fake.insert_exdev("cross/mount.rs");
        fake.insert_file("cross/mount.rs", b"fn x() {}\n".to_vec());

        let mut tools = WorkspaceTools::new(fake);
        let mut lease_state = LeaseState::new(WorkItemId(2));
        let lease_guard = lease_state.claim_lease(WorkerId(1), 0).unwrap();

        // TOCTOU: validate on v1, external edit happens before apply -> apply rejects.
        let validated = validate(
            &tools,
            "src/target.rs",
            &[PatchHunk {
                search: String::from("fn v1() {}"),
                replace: String::from("fn v2() {}"),
            }],
            false,
            Global,
        )
        .unwrap();
        tools
            .fs_mut()
            .insert_file("src/target.rs", b"fn external() {}\n".to_vec());
        let apply_err =
            apply(&mut tools, validated, lease_guard.proof(), clear_gate()).unwrap_err();
        assert!(matches!(
            apply_err,
            WorkspaceError::Sandbox(SandboxError::PreImageMismatch { .. })
        ));

        // Symlink rejected.
        let sym_err = validate(
            &tools,
            "src/sym.rs",
            &[PatchHunk {
                search: String::from("a"),
                replace: String::from("b"),
            }],
            false,
            Global,
        )
        .unwrap_err();
        assert!(matches!(
            sym_err,
            WorkspaceError::Sandbox(SandboxError::PolicyViolation(_))
        ));

        // EXDEV rejected.
        let exdev_err = validate(
            &tools,
            "cross/mount.rs",
            &[PatchHunk {
                search: String::from("x"),
                replace: String::from("y"),
            }],
            false,
            Global,
        )
        .unwrap_err();
        assert!(matches!(
            exdev_err,
            WorkspaceError::Sandbox(SandboxError::PolicyViolation(_))
        ));

        // RENAME_NOREPLACE enforced when creating over existing file.
        let create_err = tools
            .fs_mut()
            .atomic_swap_beneath(
                "src/existing.txt",
                b"new",
                PreImageDigest::Absent,
                SwapMode::CreateNoReplace,
                lease_guard.proof(),
                clear_gate(),
            )
            .unwrap_err();
        assert!(matches!(create_err, SandboxError::AlreadyExists(_)));

        let _ = lease_guard.commit(&mut lease_state);
    }

    #[test]
    fn rollback_handles_line_deletions_and_non_unique_replacement_lines() {
        let mut fake = FakeConfinedFs::new();
        let initial = b"fn block_a() -> bool {\n    let flag = false;\n    flag\n}\n\nfn block_b() -> bool {\n    let flag = true;\n    flag\n}\n\nfn dead_code() {}\n".to_vec();
        fake.insert_file("src/flags.rs", initial.clone());
        let mut tools = WorkspaceTools::new(fake);

        let mut lease_state = LeaseState::new(WorkItemId(3));
        let lease_guard = lease_state.claim_lease(WorkerId(1), 0).unwrap();

        // 1. Line deletion rollback (`replace == ""`)
        let del_val = validate(
            &tools,
            "src/flags.rs",
            &[PatchHunk {
                search: String::from("fn dead_code() {}"),
                replace: String::new(),
            }],
            false,
            Global,
        )
        .unwrap();
        let (_del_post, del_inv) =
            apply(&mut tools, del_val, lease_guard.proof(), clear_gate()).unwrap();
        assert!(
            !String::from_utf8_lossy(tools.fs().raw_file("src/flags.rs").unwrap())
                .contains("dead_code")
        );
        let restored_from_del = rollback(
            &mut tools,
            &del_inv,
            lease_guard.proof(),
            clear_gate(),
            Global,
        )
        .unwrap();
        assert_eq!(restored_from_del, sha256(&initial));
        assert_eq!(tools.fs().raw_file("src/flags.rs").unwrap(), initial);

        // 2. Non-unique replacement rollback (`let flag = false;` -> `let flag = true;` when block_b already has `let flag = true;`)
        let dup_val = validate(
            &tools,
            "src/flags.rs",
            &[PatchHunk {
                search: String::from("    let flag = false;"),
                replace: String::from("    let flag = true;"),
            }],
            false,
            Global,
        )
        .unwrap();
        let (_dup_post, dup_inv) =
            apply(&mut tools, dup_val, lease_guard.proof(), clear_gate()).unwrap();
        let restored_from_dup = rollback(
            &mut tools,
            &dup_inv,
            lease_guard.proof(),
            clear_gate(),
            Global,
        )
        .unwrap();
        assert_eq!(restored_from_dup, sha256(&initial));
        assert_eq!(tools.fs().raw_file("src/flags.rs").unwrap(), initial);

        let _ = lease_guard.commit(&mut lease_state);
    }
}
