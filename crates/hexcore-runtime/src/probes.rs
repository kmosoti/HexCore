//! Emergence-amplifying confined verification and profiling probes (`verify_probe`, `profile_probe`).
//!
//! `verify_probe` stages optional in-memory `patch_validate` hunks inside an ephemeral
//! `DropGuard`-cleaned copy so compiler/test/Kani checks never mutate the caller's repository.
//!
//! Time complexity: `O(B_staged + B_hunks)` staging + bounded subprocess execution.
//! Space complexity: `O(B_staged + Q_spill)` capped at `32 MiB` staging bytes.

use std::collections::BTreeMap;
use std::fs;
use std::mem::DropGuard;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use hexcore_arena::{SessionSpillStore, StepArena};
use hexcore_kernel::epistemic::{ObligationId, OracleWarrantProof};
use hexcore_kernel::json::Json;
use hexcore_kernel::lease::ActiveLeaseProof;
use hexcore_ports::blackboard::{CounterexampleWitness, OracleKind};
use hexcore_ports::containment::{
    ConfinedCommand, OsSandboxPort, RuntimeGatedProof, SandboxConfinedProof,
    attest_sandbox_confined,
};
use hexcore_ports::model::ToolSpec;
use hexcore_ports::verification::{CheckStatus, GateRejection, TerminalReceipt, sha256_bytes};
use hexcore_sandbox::LinuxConfinedFs;
use hexcore_verification::{extract_counterexample_witness, verify_differential_falsifiability};
use hexcore_workspace::WorkspaceTools;
use hexcore_workspace::exec::{self, MAX_INLINE_SUMMARY_BYTES};
use hexcore_workspace::patch::{self, PatchHunk};
use serde::Serialize;

use crate::hierarchy::ContextHierarchy;
use crate::workspace_tools::{ArenaSpillBridge, is_safe_rel_path, json_error, resolve_repo_entry};

const MAX_STAGED_BYTES: usize = 32 * 1024 * 1024;
const MAX_STAGED_FILES: usize = 2_048;
static STAGE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Tool declaration for read-only ephemeral compiler/test/Kani verification (`verify_probe`).
#[must_use]
pub fn verify_probe_tool_spec() -> ToolSpec {
    ToolSpec {
        name: String::from("verify_probe"),
        description: String::from(
            "Validates optional in-memory `hunks_by_file` inside an ephemeral sandboxed copy (zero repo mutation) and runs `compile`, `test`, or `kani` checks (`repo` optional if single repo).",
        ),
        parameters_json: String::from(
            "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"mode\":{\"type\":\"string\",\"enum\":[\"compile\",\"test\",\"kani\"]},\"target\":{\"type\":\"string\"},\"hunks_by_file\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"rel_path\":{\"type\":\"string\"},\"allow_create\":{\"type\":\"boolean\"},\"hunks\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"search\":{\"type\":\"string\"},\"replace\":{\"type\":\"string\"}},\"required\":[\"search\",\"replace\"]}}},\"required\":[\"rel_path\",\"hunks\"]}}},\"required\":[\"mode\"]}",
        ),
    }
}

/// Tool declaration for bounded sandboxed timing runs (`profile_probe`, `--allow-write` posture).
#[must_use]
pub fn profile_probe_tool_spec() -> ToolSpec {
    ToolSpec {
        name: String::from("profile_probe"),
        description: String::from(
            "Executes a binary 1..=7 times inside OS kernel confinement (`bwrap` + Landlock + seccomp), reporting min/median/max wall-clock microseconds and spilling full output.",
        ),
        parameters_json: String::from(
            "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"program\":{\"type\":\"string\"},\"args\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}},\"runs\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":7}},\"required\":[\"program\"]}",
        ),
    }
}

#[derive(Serialize)]
struct VerifyProbeReport {
    ok: bool,
    repo: String,
    mode: String,
    program: String,
    args: Vec<String>,
    exit_code: i32,
    staged_ephemerally: bool,
    staged_file_count: usize,
    spilled_handle: Option<u64>,
    truncated: bool,
    diagnostics_preview: String,
}

#[derive(Serialize)]
struct ProfileProbeReport {
    ok: bool,
    repo: String,
    program: String,
    runs: usize,
    min_us: u128,
    median_us: u128,
    max_us: u128,
    last_exit_code: i32,
    total_bytes: usize,
    spilled_handle: Option<u64>,
    truncated: bool,
    output_preview: String,
}

struct FilePatchSpec {
    rel_path: String,
    allow_create: bool,
    hunks: Vec<PatchHunk>,
}

type StagedCandidates = Vec<(String, Vec<u8>)>;
type ProbeArgError = (String, bool, bool);
type DifferentialFailure = Box<(GateRejection, CounterexampleWitness)>;

/// Executes `verify_probe` in an ephemeral staged workspace or read-only repo mount.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_verify_probe<S: OsSandboxPort>(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    hierarchy: Option<&ContextHierarchy>,
    step_arena: &StepArena,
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
    let Some(mode) = parsed.field("mode").and_then(Json::as_str) else {
        return (
            json_error("missing `mode` (`compile`, `test`, or `kani`)"),
            false,
            true,
        );
    };
    if !matches!(mode, "compile" | "test" | "kani") {
        return (
            json_error("`mode` must be `compile`, `test`, or `kani`"),
            false,
            true,
        );
    }
    let target = parsed
        .field("target")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(t) = target
        && !is_safe_probe_target(t)
    {
        return (
            json_error(
                "unsafe relative path in `target` (flags and shell metacharacters are forbidden)",
            ),
            false,
            true,
        );
    }

    let file_specs = match parse_hunks_by_file(&parsed) {
        Ok(specs) => specs,
        Err(err) => return err,
    };

    let masked_rel_paths: &[String] = hierarchy
        .map(|h| h.out_of_scope_prefixes.as_slice())
        .unwrap_or(&[]);

    let staged_candidates = match validate_hunk_candidates(root, &file_specs, step_arena) {
        Ok(c) => c,
        Err(err) => return err,
    };

    let att = match sandbox.verify_confinement() {
        Ok(a) => a,
        Err(e) => {
            return (
                json_error(&format!("sandbox verify failed: {e:?}")),
                false,
                false,
            );
        }
    };
    let confined_proof = match attest_sandbox_confined(&att) {
        Ok(p) => p,
        Err(e) => {
            return (
                json_error(&format!("sandbox attestation failed: {e:?}")),
                false,
                false,
            );
        }
    };

    match run_staged_probe_once(
        root,
        alias,
        mode,
        target,
        &staged_candidates,
        masked_rel_paths,
        spill,
        sandbox,
        lease_proof,
        gate_proof,
        &confined_proof,
    ) {
        Ok((report, _receipt, _raw_summary)) => match serde_json::to_string(&report) {
            Ok(json) => (json, report.ok, false),
            Err(e) => (json_error(&format!("serialize failed: {e}")), false, false),
        },
        Err(err_json) => (err_json, false, false),
    }
}

/// Runs differential falsifiability (`unpatched pre-image` vs. `patched candidate`) using
/// the identical checker command inside `OsSandboxPort` (`O(B_staged + B_hunks)`).
///
/// Returns `Ok((warrant, pos_receipt, neg_receipt))` only when the unpatched pre-image fails
/// (`exit_code != 0`) and the patched candidate passes (`exit_code == 0`) inside confinement.
#[allow(clippy::too_many_arguments)]
pub fn run_differential_verify_probe<S, G>(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    hierarchy: Option<&ContextHierarchy>,
    step_arena: &StepArena,
    spill: &mut SessionSpillStore,
    sandbox: &mut S,
    lease_proof: &ActiveLeaseProof,
    obligation_id: Option<ObligationId>,
    mut mint_gate: G,
) -> Result<(OracleWarrantProof, TerminalReceipt, TerminalReceipt), DifferentialFailure>
where
    S: OsSandboxPort,
    G: FnMut(&str) -> Result<RuntimeGatedProof, String>,
{
    let oracle_kind = OracleKind::TestSuite;
    let make_err = |code: &str, msg: &str| {
        let witness = CounterexampleWitness::bounded(
            oracle_kind,
            String::from(code),
            None,
            None,
            msg,
            obligation_id,
            false,
        );
        let rej = GateRejection {
            stage: hexcore_ports::verification::GateStage::Challenger,
            reason: String::from(msg),
            failing_receipts: Vec::new(),
        };
        Box::new((rej, witness))
    };

    let parsed =
        Json::parse(args_json).map_err(|_| make_err("INVALID_ARGS", "invalid arguments JSON"))?;
    let (alias, root) =
        resolve_repo_entry(&parsed, repos).map_err(|(msg, _, _)| make_err("REPO_ERR", &msg))?;
    let mode = parsed.field("mode").and_then(Json::as_str).ok_or_else(|| {
        make_err(
            "MISSING_MODE",
            "missing `mode` (`compile`, `test`, or `kani`)",
        )
    })?;
    if !matches!(mode, "compile" | "test" | "kani") {
        return Err(make_err(
            "BAD_MODE",
            "`mode` must be `compile`, `test`, or `kani`",
        ));
    }
    let oracle_kind = match mode {
        "compile" => OracleKind::Compiler,
        "kani" => OracleKind::Kani,
        _ => OracleKind::TestSuite,
    };
    let target = parsed
        .field("target")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(t) = target
        && !is_safe_probe_target(t)
    {
        return Err(make_err(
            "UNSAFE_TARGET",
            "unsafe relative path in `target`",
        ));
    }
    let file_specs =
        parse_hunks_by_file(&parsed).map_err(|(msg, _, _)| make_err("BAD_HUNKS", &msg))?;
    let staged_candidates = validate_hunk_candidates(root, &file_specs, step_arena)
        .map_err(|(msg, _, _)| make_err("PATCH_INVALID", &msg))?;
    if staged_candidates.is_empty() {
        return Err(make_err(
            "EMPTY_CANDIDATE",
            "differential falsifiability requires at least one candidate hunk",
        ));
    }

    let masked_rel_paths: &[String] = hierarchy
        .map(|h| h.out_of_scope_prefixes.as_slice())
        .unwrap_or(&[]);
    let att = sandbox
        .verify_confinement()
        .map_err(|e| make_err("SANDBOX_ERR", &format!("sandbox verify failed: {e:?}")))?;
    let confined_proof = attest_sandbox_confined(&att).map_err(|e| {
        make_err(
            "SANDBOX_ATTEST_ERR",
            &format!("sandbox attestation failed: {e:?}"),
        )
    })?;

    let neg_gate =
        mint_gate("verify_probe_differential_negative").map_err(|e| make_err("GATE_DENIED", &e))?;
    let (_, neg_receipt, _) = run_staged_probe_once(
        root,
        alias,
        mode,
        target,
        &[],
        masked_rel_paths,
        spill,
        sandbox,
        lease_proof,
        neg_gate,
        &confined_proof,
    )
    .map_err(|e| make_err("NEG_PROBE_EXEC", &e))?;

    let pos_gate =
        mint_gate("verify_probe_differential_positive").map_err(|e| make_err("GATE_DENIED", &e))?;
    let (_, pos_receipt, pos_summary) = run_staged_probe_once(
        root,
        alias,
        mode,
        target,
        &staged_candidates,
        masked_rel_paths,
        spill,
        sandbox,
        lease_proof,
        pos_gate,
        &confined_proof,
    )
    .map_err(|e| make_err("POS_PROBE_EXEC", &e))?;

    match verify_differential_falsifiability(&pos_receipt, &neg_receipt) {
        Ok(warrant) => Ok((warrant, pos_receipt, neg_receipt)),
        Err(rej) => {
            let falsifiability_proven = neg_receipt.exit_code != 0;
            let witness = extract_counterexample_witness(
                oracle_kind,
                pos_summary.as_bytes(),
                rej.reason.as_bytes(),
                obligation_id,
                falsifiability_proven,
            );
            Err(Box::new((rej, witness)))
        }
    }
}

fn validate_hunk_candidates(
    root: &Path,
    file_specs: &[FilePatchSpec],
    step_arena: &StepArena,
) -> Result<StagedCandidates, ProbeArgError> {
    let tools = match LinuxConfinedFs::new(root) {
        Ok(fs_port) => WorkspaceTools::new(fs_port),
        Err(e) => {
            return Err((
                json_error(&format!("confined fs init failed: {e:?}")),
                false,
                false,
            ));
        }
    };
    let mut staged_candidates = Vec::with_capacity(file_specs.len());
    for spec in file_specs {
        match patch::validate(
            &tools,
            &spec.rel_path,
            &spec.hunks,
            spec.allow_create,
            step_arena,
        ) {
            Ok(v) => staged_candidates.push((spec.rel_path.clone(), v.candidate_bytes.to_vec())),
            Err(e) => return Err((json_error(&e.to_string()), false, false)),
        }
    }
    Ok(staged_candidates)
}

#[allow(clippy::too_many_arguments)]
fn run_staged_probe_once<S: OsSandboxPort>(
    root: &Path,
    alias: &str,
    mode: &str,
    target: Option<&str>,
    staged_candidates: &[(String, Vec<u8>)],
    masked_rel_paths: &[String],
    spill: &mut SessionSpillStore,
    sandbox: &mut S,
    lease_proof: &ActiveLeaseProof,
    gate_proof: RuntimeGatedProof,
    confined_proof: &SandboxConfinedProof,
) -> Result<(VerifyProbeReport, TerminalReceipt, String), String> {
    let (exec_root, staged_ephemerally, staged_file_count, guard_holder) =
        if staged_candidates.is_empty() {
            (root.to_path_buf(), false, 0usize, None)
        } else {
            let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
            let stage_dir = std::env::temp_dir()
                .join(format!("hexcore-verify-probe-{}-{seq}", std::process::id()));
            if stage_dir.exists() {
                let _ = fs::remove_dir_all(&stage_dir);
            }
            fs::create_dir_all(&stage_dir)
                .map_err(|e| json_error(&format!("failed to create staging dir: {e}")))?;
            let guard = DropGuard::new(stage_dir.clone(), cleanup_dir as fn(PathBuf));
            let file_count =
                copy_repo_subset(root, &stage_dir, masked_rel_paths).map_err(|e| json_error(&e))?;
            for (rel, bytes) in staged_candidates {
                let dst = stage_dir.join(rel);
                if let Some(parent) = dst.parent() {
                    fs::create_dir_all(parent).map_err(|e| {
                        json_error(&format!("failed to create parent dir for `{rel}`: {e}"))
                    })?;
                }
                fs::write(&dst, bytes)
                    .map_err(|e| json_error(&format!("failed to write staged `{rel}`: {e}")))?;
            }
            (stage_dir, true, file_count, Some(guard))
        };
    let _keep_stage_alive = guard_holder;

    let (program, cmd_args) =
        select_checker_command(&exec_root, mode, target).map_err(|e| json_error(&e))?;
    let cmd = ConfinedCommand {
        program: program.clone(),
        args: cmd_args.clone(),
        workspace_root: exec_root.to_string_lossy().into_owned(),
        is_mcp_server: false,
        masked_rel_paths: if staged_ephemerally {
            Vec::new()
        } else {
            masked_rel_paths.to_vec()
        },
    };
    let mut bridge = ArenaSpillBridge(spill);
    let outcome = exec::command(
        sandbox,
        &mut bridge,
        cmd,
        false,
        lease_proof,
        gate_proof,
        confined_proof,
    )
    .map_err(|err| json_error(&err.to_string()))?;

    let preview = clamp_preview(&outcome.summary, MAX_INLINE_SUMMARY_BYTES);
    let digest = sha256_bytes(outcome.summary.as_bytes());
    let receipt = TerminalReceipt {
        command: format!("{program} {}", cmd_args.join(" ")),
        exit_code: outcome.exit_code,
        stdout_digest: digest,
        stderr_digest: digest,
        sandbox_confined: true,
        status: if outcome.exit_code == 0 {
            CheckStatus::Passed
        } else {
            CheckStatus::Failed
        },
    };
    let report = VerifyProbeReport {
        ok: outcome.exit_code == 0,
        repo: alias.to_owned(),
        mode: mode.to_owned(),
        program,
        args: cmd_args,
        exit_code: outcome.exit_code,
        staged_ephemerally,
        staged_file_count,
        spilled_handle: outcome.spilled_handle.map(|h| h.0),
        truncated: outcome.truncated,
        diagnostics_preview: preview,
    };
    Ok((report, receipt, outcome.summary))
}

/// Executes `profile_probe` (`1..=7` iterations) inside `OsSandboxPort`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_profile_probe<S, G>(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    masked_rel_paths: &[String],
    spill: &mut SessionSpillStore,
    sandbox: &mut S,
    lease_proof: &ActiveLeaseProof,
    gate_proof: RuntimeGatedProof,
    mut mint_extra_gate: G,
) -> (String, bool, bool)
where
    S: OsSandboxPort,
    G: FnMut() -> Result<RuntimeGatedProof, String>,
{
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
    let cmd_args = parsed
        .field("args")
        .map(Json::as_str_array)
        .unwrap_or_default();
    let runs = parsed
        .field("runs")
        .and_then(Json::as_u64_lenient)
        .unwrap_or(3)
        .clamp(1, 7) as usize;

    let att = match sandbox.verify_confinement() {
        Ok(a) => a,
        Err(e) => {
            return (
                json_error(&format!("sandbox verify failed: {e:?}")),
                false,
                false,
            );
        }
    };
    let confined_proof = match attest_sandbox_confined(&att) {
        Ok(p) => p,
        Err(e) => {
            return (
                json_error(&format!("sandbox attestation failed: {e:?}")),
                false,
                false,
            );
        }
    };

    let mut timings_us = Vec::with_capacity(runs);
    let mut gate_opt = Some(gate_proof);
    let mut last_outcome = None;

    for idx in 0..runs {
        let iter_proof = if idx == 0 {
            match gate_opt.take() {
                Some(p) => p,
                None => {
                    return (
                        json_error("missing initial RuntimeGatedProof"),
                        false,
                        false,
                    );
                }
            }
        } else {
            match mint_extra_gate() {
                Ok(p) => p,
                Err(e) => return (json_error(&e), false, false),
            }
        };
        let cmd = ConfinedCommand {
            program: program.to_owned(),
            args: cmd_args.clone(),
            workspace_root: root.to_string_lossy().into_owned(),
            is_mcp_server: false,
            masked_rel_paths: masked_rel_paths.to_vec(),
        };
        let mut bridge = ArenaSpillBridge(spill);
        let t0 = Instant::now();
        let res = exec::command(
            sandbox,
            &mut bridge,
            cmd,
            false,
            lease_proof,
            iter_proof,
            &confined_proof,
        );
        let elapsed_us = t0.elapsed().as_micros();
        match res {
            Ok(o) => {
                timings_us.push(elapsed_us);
                last_outcome = Some((
                    o.exit_code,
                    o.total_bytes,
                    o.truncated,
                    o.spilled_handle.map(|h| h.0),
                    o.summary,
                ));
            }
            Err(err) => return (json_error(&err.to_string()), false, false),
        }
    }

    let Some((exit_code, total_bytes, truncated, spilled_handle, summary)) = last_outcome else {
        return (json_error("profile_probe executed zero runs"), false, false);
    };
    timings_us.sort_unstable();
    let min_us = timings_us[0];
    let median_us = timings_us[timings_us.len() / 2];
    let max_us = *timings_us.last().unwrap_or(&min_us);

    let report = ProfileProbeReport {
        ok: exit_code == 0,
        repo: alias.to_owned(),
        program: program.to_owned(),
        runs: timings_us.len(),
        min_us,
        median_us,
        max_us,
        last_exit_code: exit_code,
        total_bytes,
        spilled_handle,
        truncated,
        output_preview: clamp_preview(&summary, MAX_INLINE_SUMMARY_BYTES),
    };
    match serde_json::to_string(&report) {
        Ok(json) => (json, exit_code == 0, false),
        Err(e) => (json_error(&format!("serialize failed: {e}")), false, false),
    }
}

fn cleanup_dir(path: PathBuf) {
    let _ = fs::remove_dir_all(path);
}

fn clamp_preview(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let cut = text.floor_char_boundary(max_bytes);
    format!("{}...[truncated]", &text[..cut])
}

fn parse_hunks_by_file(parsed: &Json) -> Result<Vec<FilePatchSpec>, (String, bool, bool)> {
    let Some(arr_val) = parsed.field("hunks_by_file") else {
        return Ok(Vec::new());
    };
    let Some(items) = arr_val.as_array() else {
        return Err((json_error("`hunks_by_file` must be an array"), false, true));
    };
    let mut specs = Vec::with_capacity(items.len());
    for item in items {
        let Some(rel_path) = item.field("rel_path").and_then(Json::as_str) else {
            return Err((
                json_error("each `hunks_by_file` item requires `rel_path`"),
                false,
                true,
            ));
        };
        if !is_safe_rel_path(rel_path) {
            return Err((
                json_error(&format!(
                    "unsafe relative path `{rel_path}` in `hunks_by_file`"
                )),
                false,
                true,
            ));
        }
        let allow_create = item
            .field("allow_create")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let Some(raw_hunks) = item.field("hunks").and_then(Json::as_array) else {
            return Err((
                json_error("each `hunks_by_file` item requires `hunks` array"),
                false,
                true,
            ));
        };
        let mut hunks = Vec::with_capacity(raw_hunks.len());
        for h in raw_hunks {
            let Some(search) = h.field("search").and_then(Json::as_str) else {
                return Err((json_error("hunk missing `search`"), false, true));
            };
            let Some(replace) = h.field("replace").and_then(Json::as_str) else {
                return Err((json_error("hunk missing `replace`"), false, true));
            };
            hunks.push(PatchHunk {
                search: search.to_owned(),
                replace: replace.to_owned(),
            });
        }
        specs.push(FilePatchSpec {
            rel_path: rel_path.to_owned(),
            allow_create,
            hunks,
        });
    }
    Ok(specs)
}

fn copy_repo_subset(
    src_root: &Path,
    dst_root: &Path,
    masked_rel_paths: &[String],
) -> Result<usize, String> {
    let mut copied_files = 0usize;
    let mut copied_bytes = 0usize;
    let mut stack = vec![PathBuf::new()];

    while let Some(rel_dir) = stack.pop() {
        let src_dir = src_root.join(&rel_dir);
        let dst_dir = dst_root.join(&rel_dir);
        fs::create_dir_all(&dst_dir)
            .map_err(|e| format!("failed to create {}: {e}", dst_dir.display()))?;
        let entries = fs::read_dir(&src_dir)
            .map_err(|e| format!("failed to read {}: {e}", src_dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if matches!(
                name_str.as_ref(),
                ".git" | ".jj" | "target" | "node_modules"
            ) {
                continue;
            }
            let child_rel = if rel_dir.as_os_str().is_empty() {
                PathBuf::from(&name)
            } else {
                rel_dir.join(&name)
            };
            let child_rel_str = child_rel.to_string_lossy();
            if masked_rel_paths.iter().any(|prefix| {
                let p = prefix.trim().trim_start_matches("./").trim_end_matches('/');
                !p.is_empty() && (child_rel_str == p || child_rel_str.starts_with(&format!("{p}/")))
            }) {
                continue;
            }
            let ft = entry.file_type().map_err(|e| e.to_string())?;
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(child_rel);
            } else if ft.is_file() {
                copied_files += 1;
                if copied_files > MAX_STAGED_FILES {
                    return Err(format!(
                        "repository exceeds staging cap ({MAX_STAGED_FILES} files); narrow scope"
                    ));
                }
                let meta = entry.metadata().map_err(|e| e.to_string())?;
                copied_bytes = copied_bytes.saturating_add(meta.len() as usize);
                if copied_bytes > MAX_STAGED_BYTES {
                    return Err(format!(
                        "repository exceeds {MAX_STAGED_BYTES}-byte staging cap"
                    ));
                }
                fs::copy(entry.path(), dst_root.join(&child_rel))
                    .map_err(|e| format!("failed to copy `{child_rel_str}`: {e}"))?;
            }
        }
    }
    Ok(copied_files)
}

/// Validates `verify_probe` `target` paths/filters against traversal, leading `-`
/// flag injection, whitespace, and shell metacharacters (`O(|target|)`).
#[must_use]
pub(crate) fn is_safe_probe_target(target: &str) -> bool {
    if target.is_empty() || target.starts_with('-') || !is_safe_rel_path(target) {
        return false;
    }
    target
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b':'))
}

fn select_checker_command(
    workspace_root: &Path,
    mode: &str,
    target: Option<&str>,
) -> Result<(String, Vec<String>), String> {
    if let Some(t) = target {
        if !is_safe_probe_target(t) {
            return Err(format!("unsafe probe target `{t}`"));
        }
        if t.ends_with(".c") {
            if !workspace_root.join(t).is_file() {
                return Err(format!("C probe target `{t}` does not exist in workspace"));
            }
            return match mode {
                "compile" => Ok((
                    String::from("/usr/bin/cc"),
                    vec![
                        String::from("-std=c11"),
                        String::from("-Wall"),
                        String::from("-Wextra"),
                        String::from("-Werror"),
                        String::from("-fsyntax-only"),
                        String::from("-Iinclude"),
                        t.to_owned(),
                    ],
                )),
                "test" => Ok((
                    String::from("/usr/bin/sh"),
                    vec![
                        String::from("-c"),
                        String::from(
                            "/usr/bin/cc -std=c11 -Wall -Wextra -Werror -Iinclude \"$1\" -o /tmp/probe_bin && /tmp/probe_bin",
                        ),
                        String::from("--"),
                        t.to_owned(),
                    ],
                )),
                _ => Err(String::from(
                    "`kani` mode is supported only for Rust crates",
                )),
            };
        }
        if t.ends_with(".py") {
            if !workspace_root.join(t).is_file() {
                return Err(format!(
                    "Python probe target `{t}` does not exist in workspace"
                ));
            }
            return match mode {
                "compile" => Ok((
                    String::from("/usr/bin/python3"),
                    vec![
                        String::from("-m"),
                        String::from("py_compile"),
                        String::from("--"),
                        t.to_owned(),
                    ],
                )),
                "test" => Ok((
                    String::from("/usr/bin/python3"),
                    vec![String::from("--"), t.to_owned()],
                )),
                _ => Err(String::from(
                    "`kani` mode is supported only for Rust crates",
                )),
            };
        }
    }

    if workspace_root.join("Cargo.toml").is_file() {
        return match mode {
            "compile" => Ok((
                String::from("cargo"),
                vec![
                    String::from("check"),
                    String::from("--offline"),
                    String::from("--message-format=short"),
                    String::from("--target-dir"),
                    String::from("/tmp/probe-target"),
                ],
            )),
            "test" => {
                let mut args = vec![
                    String::from("test"),
                    String::from("--offline"),
                    String::from("--target-dir"),
                    String::from("/tmp/probe-target"),
                ];
                if let Some(t) = target {
                    args.push(t.to_owned());
                }
                Ok((String::from("cargo"), args))
            }
            "kani" => Ok((String::from("cargo"), vec![String::from("kani")])),
            _ => Err(format!("unsupported mode `{mode}`")),
        };
    }

    Err(String::from(
        "no supported checker target found (pass `target` ending in `.c`/`.py`, or target a Cargo workspace)",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_target_rejects_shell_metacharacters_and_flag_injection() {
        assert!(is_safe_probe_target("src/wal.c"));
        assert!(is_safe_probe_target("tests/verify.py"));
        assert!(is_safe_probe_target("lease::tests::epoch"));

        for bad in [
            "",
            "src/wal.c; id #.c",
            "src/wal.c && echo pwned #.c",
            "$(whoami).c",
            "`id`.c",
            "-cprint(1)#.py",
            "--manifest-path=/etc/passwd",
            "../escape.c",
            "/etc/passwd",
            "src/a b.c",
        ] {
            assert!(!is_safe_probe_target(bad), "should reject `{bad}`");
        }
    }
}
