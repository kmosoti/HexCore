#![forbid(unsafe_code)]

//! Four-Tier Deterministic Context Hierarchy (`.hexcore/`).
//!
//! Maps repository governance files into exact prompt-cache zones and verification gates:
//! - Tier 1 (`.hexcore/MISSION.md`, `<= 2 KiB`) -> Zone 1 `SessionPrefix` `rule_layers[0]` + `Out of Scope:` Tier 0 `Deny`.
//! - Tier 2 (`INITIATIVE.md`) -> Zone 1 `SessionPrefix` `rule_layers[1]` + `Allowed Paths:` `PolicyGate` & search scoping.
//! - Tier 3 (`MILESTONES.md`) -> Zone 3 `VolatileTail.active_checklist` (zero Zone 1/2 cache invalidation on `[ ] -> [x]`),
//!   checkable solely through host `verify_milestone` after `seal_verification` mints `CompletionProof`.
//! - Tier 4 (`state/session_handoff.md`, `<= 200` words) -> Turn 1 Zone 2 cold-boot context and mandatory teardown compression.
//!
//! Time complexity: `O(B_hierarchy)` to load/parse and `O(W_handoff)` to clamp handoff words.
//! Space complexity: `O(B_hierarchy)` bounded by explicit per-tier byte caps.

use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

use hexcore_kernel::json::{Json, push_json_escaped};
use hexcore_kernel::lease::ActiveLeaseProof;
use hexcore_ports::containment::{
    ConfinedCommand, ConfinedFsPort, EvaluatorTier, InterventionVerdict, OsSandboxPort,
    PolicyEvaluator, PreImageDigest, ResolvedArgs, RuntimeGatedProof, SandboxError, SwapMode,
    attest_sandbox_confined,
};
use hexcore_ports::model::ToolSpec;
use hexcore_ports::topology::IntegrityMode;
use hexcore_ports::verification::{
    CheckStatus, GateDecision, GateRejection, GateStage, HalvingBudget, TerminalReceipt,
    VerificationReport, seal_verification,
};
use hexcore_sandbox::LinuxConfinedFs;
use hexcore_verification::{
    CapturedOutput, audit_captured_output, verify_differential_falsifiability,
};
use hexcore_workspace::sha256;

use crate::session::SessionOutcome;
use crate::workspace_tools::is_safe_rel_path;

/// Hard Zone 1 byte ceiling for `.hexcore/MISSION.md` (`2 KiB`).
pub const MAX_MISSION_BYTES: usize = 2048;
/// Maximum word budget enforced on `.hexcore/state/session_handoff.md`.
pub const MAX_HANDOFF_WORDS: usize = 200;
const MAX_HIERARCHY_FILE_BYTES: usize = 64 * 1024;

const HANDOFF_SECTIONS: [&str; 4] = [
    "## Current Target",
    "## Completed Since Last Session",
    "## Current Blocker / Next Atomic Step",
    "## Dead Ends Tried",
];

/// Parsed checklist entry from `MILESTONES.md`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MilestoneItem {
    pub line_index: usize,
    pub id: String,
    pub description: String,
    pub command: String,
    pub completed: bool,
}

/// Loaded Four-Tier `.hexcore/` hierarchy bound to a session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextHierarchy {
    pub context_root: PathBuf,
    pub active_initiative: Option<String>,
    pub mission_text: String,
    pub out_of_scope_prefixes: Vec<String>,
    pub initiative_text: String,
    pub initiative_rel_path: Option<String>,
    pub allowed_paths: Vec<String>,
    pub milestones_rel_path: Option<String>,
    pub milestones_raw: String,
    pub milestones: Vec<MilestoneItem>,
    pub handoff_markdown: Option<String>,
    pub handoff_rel_path: String,
}

impl ContextHierarchy {
    /// Discovers `.hexcore/` from explicit `--context-dir`, single `--repo` root, or `cwd`.
    pub fn discover(
        explicit_dir: Option<&Path>,
        repos: &std::collections::BTreeMap<String, PathBuf>,
        cwd: &Path,
    ) -> Result<Option<Self>, String> {
        if let Some(dir) = explicit_dir {
            let loaded = Self::load_from_dir(dir)?;
            if loaded.is_none() {
                return Err(format!(
                    "--context-dir `{}` does not contain a `.hexcore/` directory",
                    dir.display()
                ));
            }
            return Ok(loaded);
        }
        if repos.len() == 1
            && let Some(repo_root) = repos.values().next()
            && let Some(loaded) = Self::load_from_dir(repo_root)?
        {
            return Ok(Some(loaded));
        }
        Self::load_from_dir(cwd)
    }

    /// Loads `.hexcore/` from `context_root` using `LinuxConfinedFs` (`openat2` on Linux).
    pub fn load_from_dir(context_root: &Path) -> Result<Option<Self>, String> {
        let canon = fs::canonicalize(context_root)
            .map_err(|e| format!("failed to canonicalize {}: {e}", context_root.display()))?;
        let fs_port = LinuxConfinedFs::new(&canon)
            .map_err(|e| format!("confined hierarchy open failed: {e:?}"))?;
        Self::load(&fs_port, canon)
    }

    /// Loads `.hexcore/` through any [`ConfinedFsPort`] implementation (`O(B_hierarchy)`).
    pub fn load<F: ConfinedFsPort>(
        fs: &F,
        context_root: impl Into<PathBuf>,
    ) -> Result<Option<Self>, String> {
        let context_root = context_root.into();
        match fs.open_dir_beneath(".hexcore") {
            Ok(_) => {}
            Err(SandboxError::NotFound(_)) => return Ok(None),
            Err(err) => return Err(format!("failed to open `.hexcore`: {err:?}")),
        }

        let mission_raw = read_optional_utf8(fs, ".hexcore/MISSION.md")?;
        let out_of_scope_prefixes = mission_raw
            .as_deref()
            .map(|s| parse_path_list(s, &["out of scope", "## out of scope"]))
            .unwrap_or_default();
        let mission_text = mission_raw
            .map(|s| clamp_utf8_bytes(&s, MAX_MISSION_BYTES))
            .unwrap_or_default();

        let active_initiative = read_optional_utf8(fs, ".hexcore/active_initiative")?
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());

        let (initiative_rel_path, milestones_rel_path) = if let Some(ref slug) = active_initiative {
            if !is_valid_slug(slug) {
                return Err(format!(
                    "invalid `.hexcore/active_initiative` slug `{slug}`"
                ));
            }
            (
                Some(format!(".hexcore/initiatives/{slug}/INITIATIVE.md")),
                Some(format!(".hexcore/initiatives/{slug}/MILESTONES.md")),
            )
        } else {
            (
                Some(String::from(".hexcore/INITIATIVE.md")),
                Some(String::from(".hexcore/MILESTONES.md")),
            )
        };

        let initiative_raw = match &initiative_rel_path {
            Some(rel) => read_optional_utf8(fs, rel)?,
            None => None,
        };
        if active_initiative.is_some() && initiative_raw.is_none() {
            return Err(format!(
                "active initiative `{}` is missing `{}`",
                active_initiative.as_deref().unwrap_or(""),
                initiative_rel_path.as_deref().unwrap_or("")
            ));
        }
        let allowed_paths = initiative_raw
            .as_deref()
            .map(|s| parse_path_list(s, &["allowed paths", "## allowed paths"]))
            .unwrap_or_default();
        let initiative_text = initiative_raw.unwrap_or_default();

        let (milestones_raw, resolved_milestones_rel) = match milestones_rel_path {
            Some(rel) => match read_optional_utf8(fs, &rel)? {
                Some(raw) => (raw, Some(rel)),
                None => (String::new(), None),
            },
            None => (String::new(), None),
        };
        let milestones = parse_milestones(&milestones_raw);

        let handoff_markdown = match read_optional_utf8(fs, ".hexcore/state/session_handoff.md")? {
            Some(h) => Some(h),
            None => read_optional_utf8(fs, ".hexcore/session_handoff.md")?,
        };

        Ok(Some(Self {
            context_root,
            active_initiative,
            mission_text,
            out_of_scope_prefixes,
            initiative_text,
            initiative_rel_path,
            allowed_paths,
            milestones_rel_path: resolved_milestones_rel,
            milestones_raw,
            milestones,
            handoff_markdown,
            handoff_rel_path: String::from(".hexcore/state/session_handoff.md"),
        }))
    }

    /// Returns Zone 1 `rule_layers` (`[MISSION.md, INITIATIVE.md]`).
    ///
    /// Notice `MILESTONES.md` and `session_handoff.md` are strictly excluded from Zone 1 so
    /// milestone checkoffs never invalidate Zone 1/2 KV caches.
    #[must_use]
    pub fn zone1_rule_layers(&self) -> [&str; 2] {
        [&self.mission_text, &self.initiative_text]
    }

    /// Returns the first unchecked [`MilestoneItem`] gate, if any.
    #[must_use]
    pub fn active_milestone(&self) -> Option<&MilestoneItem> {
        self.milestones.iter().find(|m| !m.completed)
    }

    /// Renders `MILESTONES.md` + active gate instruction for Zone 3 `VolatileTail.active_checklist`.
    #[must_use]
    pub fn render_active_checklist(&self) -> Option<String> {
        if self.milestones.is_empty() {
            return None;
        }
        let mut out = String::new();
        for m in &self.milestones {
            let box_ch = if m.completed { 'x' } else { ' ' };
            out.push_str(&format!(
                "- [{box_ch}] {}: {} (`{}`)\n",
                m.id, m.description, m.command
            ));
        }
        if let Some(next) = self.active_milestone() {
            out.push_str(&format!(
                "Next Active Gate: {} (`{}`) — run `verify_milestone` when ready; direct edits to MILESTONES.md are denied.",
                next.id, next.command
            ));
        } else {
            out.push_str("All initiative milestones verified [x].");
        }
        Some(out)
    }
}

/// Tier 0 `PolicyEvaluator` enforcing `MISSION.md` `Out of Scope:` and
/// `INITIATIVE.md` `Allowed Paths:` + `MILESTONES.md` write-protection.
pub(crate) struct HierarchyPolicyEvaluator {
    pub(crate) out_of_scope_prefixes: Vec<String>,
    pub(crate) allowed_paths: Vec<String>,
}

impl HierarchyPolicyEvaluator {
    fn deny(reason: impl Into<String>) -> InterventionVerdict {
        InterventionVerdict::Deny {
            rule_id: String::from("tier0-hierarchy-scope"),
            reason: reason.into(),
        }
    }

    fn check_out_of_scope(&self, rel: &str) -> Option<InterventionVerdict> {
        for prefix in &self.out_of_scope_prefixes {
            if prefix_matches(rel, prefix) {
                return Some(Self::deny(format!(
                    "path `{rel}` is Out of Scope per .hexcore/MISSION.md (`{prefix}`)"
                )));
            }
        }
        None
    }

    fn check_write_allowed(&self, rel: &str) -> Option<InterventionVerdict> {
        if is_milestones_file(rel) {
            return Some(Self::deny(
                "direct model `patch_apply` on MILESTONES.md is forbidden; invoke `verify_milestone` to verify and check off milestones",
            ));
        }
        if !self.allowed_paths.is_empty()
            && !self
                .allowed_paths
                .iter()
                .any(|allowed| prefix_matches(rel, allowed))
        {
            return Some(Self::deny(format!(
                "path `{rel}` is outside Allowed Paths in INITIATIVE.md; pause and update INITIATIVE.md before modifying"
            )));
        }
        None
    }
}

impl PolicyEvaluator for HierarchyPolicyEvaluator {
    fn evaluator_id(&self) -> &'static str {
        "tier0-hierarchy-scope"
    }

    fn tier(&self) -> EvaluatorTier {
        EvaluatorTier::Tier0FastPredicate
    }

    fn evaluate(&mut self, args: &ResolvedArgs) -> InterventionVerdict {
        let Ok(parsed) = Json::parse(&args.canonical_json) else {
            return InterventionVerdict::Proceed;
        };
        let is_write = args.tool_name == "patch_apply";

        if args.tool_name == "read_batch"
            && let Some(reqs) = parsed.field("requests").and_then(Json::as_array)
        {
            for req in reqs {
                if let Some(rel) = req.field("rel_path").and_then(Json::as_str)
                    && let Some(v) = self.check_out_of_scope(rel)
                {
                    return v;
                }
            }
            return InterventionVerdict::Proceed;
        }

        if args.tool_name == "verify_probe" {
            if let Some(target) = parsed.field("target").and_then(Json::as_str)
                && let Some(v) = self.check_out_of_scope(target)
            {
                return v;
            }
            if let Some(files) = parsed.field("hunks_by_file").and_then(Json::as_array) {
                for item in files {
                    if let Some(rel) = item.field("rel_path").and_then(Json::as_str) {
                        if let Some(v) = self.check_out_of_scope(rel) {
                            return v;
                        }
                        if let Some(v) = self.check_write_allowed(rel) {
                            return v;
                        }
                    }
                }
            }
            return InterventionVerdict::Proceed;
        }

        for key in ["rel_path", "subpath"] {
            if let Some(rel) = parsed.field(key).and_then(Json::as_str) {
                if let Some(v) = self.check_out_of_scope(rel) {
                    return v;
                }
                if is_write
                    && key == "rel_path"
                    && let Some(v) = self.check_write_allowed(rel)
                {
                    return v;
                }
            }
        }
        InterventionVerdict::Proceed
    }
}

/// Tool declaration for the host-verified milestone gate (`verify_milestone`).
#[must_use]
pub fn verify_milestone_tool_spec() -> ToolSpec {
    ToolSpec {
        name: String::from("verify_milestone"),
        description: String::from(
            "Runs the active MILESTONES.md verification gate inside OS kernel confinement (`OsSandboxPort`), optionally asserts a seeded `negative_probe` fails, audits stdout/stderr against empty or mocked tests, and atomically flips `[ ] -> [x]` only on `Accepted(CompletionProof)`.",
        ),
        parameters_json: String::from(
            "{\"type\":\"object\",\"properties\":{\"milestone_id\":{\"type\":\"string\",\"description\":\"Optional milestone ID (defaults to next unchecked milestone)\"},\"negative_probe\":{\"type\":\"object\",\"properties\":{\"program\":{\"type\":\"string\"},\"args\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}},\"required\":[\"program\"]}},\"required\":[]}",
        ),
    }
}

/// Runs `verify_milestone` through `OsSandboxPort`, `audit_captured_output`, `seal_verification`,
/// and `CompletionProof`-gated `ConfinedFsPort::atomic_swap_beneath`.
#[allow(clippy::too_many_arguments)]
pub fn execute_verify_milestone<F, S, G>(
    fs: &mut F,
    sandbox: &mut S,
    hierarchy: &mut ContextHierarchy,
    integrity_mode: IntegrityMode,
    args_json: &str,
    lease_proof: &ActiveLeaseProof,
    gate_spawn: RuntimeGatedProof,
    mut mint_gate: G,
) -> (String, bool)
where
    F: ConfinedFsPort,
    S: OsSandboxPort,
    G: FnMut(&str) -> Result<RuntimeGatedProof, String>,
{
    let parsed = Json::parse(args_json).ok();
    let requested_id = parsed
        .as_ref()
        .and_then(|j| j.field("milestone_id"))
        .and_then(Json::as_str);

    let Some(milestones_rel) = hierarchy.milestones_rel_path.clone() else {
        return (json_err("no MILESTONES.md configured in .hexcore/"), false);
    };

    let target = match requested_id {
        Some(id) => hierarchy
            .milestones
            .iter()
            .find(|m| m.id == id)
            .cloned()
            .ok_or_else(|| format!("milestone `{id}` not found in {milestones_rel}")),
        None => hierarchy
            .active_milestone()
            .cloned()
            .ok_or_else(|| String::from("no unchecked milestones remaining")),
    };
    let target = match target {
        Ok(t) => t,
        Err(msg) => return (json_err(&msg), false),
    };
    if target.completed {
        let mut out = String::from("{\"ok\":true,\"already_completed\":true,\"milestone_id\":");
        push_json_escaped(&mut out, &target.id);
        out.push('}');
        return (out, true);
    }

    let (program, cmd_args) = match parse_gate_command(&target.command) {
        Ok(parts) => parts,
        Err(err) => return (json_err(&err), false),
    };

    let att = match sandbox.verify_confinement() {
        Ok(a) => a,
        Err(e) => return (json_err(&format!("sandbox verify failed: {e:?}")), false),
    };
    let confined_proof = match attest_sandbox_confined(&att) {
        Ok(p) => p,
        Err(e) => {
            return (
                json_err(&format!("sandbox attestation failed: {e:?}")),
                false,
            );
        }
    };

    let cmd = ConfinedCommand {
        program,
        args: cmd_args,
        workspace_root: hierarchy.context_root.to_string_lossy().into_owned(),
        is_mcp_server: false,
        masked_rel_paths: hierarchy.out_of_scope_prefixes.clone(),
    };
    let spawn_out = match sandbox.spawn_confined(cmd, lease_proof, gate_spawn, &confined_proof) {
        Ok(o) => o,
        Err(e) => {
            return (
                json_err(&format!("confined execution failed: {e:?}")),
                false,
            );
        }
    };

    let receipt = TerminalReceipt {
        command: target.command.clone(),
        exit_code: spawn_out.exit_code,
        stdout_digest: sha256(spawn_out.stdout_preview.as_bytes()),
        stderr_digest: sha256(spawn_out.stderr_preview.as_bytes()),
        sandbox_confined: true,
        status: if spawn_out.exit_code == 0 {
            CheckStatus::Passed
        } else {
            CheckStatus::Failed
        },
    };
    let audit_res = audit_captured_output(
        integrity_mode,
        CapturedOutput {
            receipt: &receipt,
            stdout: spawn_out.stdout_preview.as_bytes(),
            stderr: spawn_out.stderr_preview.as_bytes(),
        },
    );
    let anti_mocking_ok = audit_res.is_ok()
        && !contains_mock_pass(&spawn_out.stdout_preview)
        && !contains_mock_pass(&spawn_out.stderr_preview);

    let mut negative_probe_rejection: Option<GateRejection> = None;
    let mut challenger_passed = spawn_out.exit_code == 0;
    if challenger_passed
        && let Some(neg) = parsed.as_ref().and_then(|j| j.field("negative_probe"))
        && let Some(neg_prog) = neg.field("program").and_then(Json::as_str)
    {
        let neg_args = neg
            .field("args")
            .map(Json::as_str_array)
            .unwrap_or_default();
        let neg_proof = match mint_gate("verify_milestone_negative_probe") {
            Ok(p) => p,
            Err(e) => return (json_err(&e), false),
        };
        let neg_cmd = ConfinedCommand {
            program: neg_prog.to_owned(),
            args: neg_args,
            workspace_root: hierarchy.context_root.to_string_lossy().into_owned(),
            is_mcp_server: false,
            masked_rel_paths: hierarchy.out_of_scope_prefixes.clone(),
        };
        match sandbox.spawn_confined(neg_cmd, lease_proof, neg_proof, &confined_proof) {
            Ok(neg_out) => {
                let neg_receipt = TerminalReceipt {
                    command: neg_prog.to_owned(),
                    exit_code: neg_out.exit_code,
                    stdout_digest: sha256(neg_out.stdout_preview.as_bytes()),
                    stderr_digest: sha256(neg_out.stderr_preview.as_bytes()),
                    sandbox_confined: true,
                    status: if neg_out.exit_code == 0 {
                        CheckStatus::Passed
                    } else {
                        CheckStatus::Failed
                    },
                };
                if let Err(rej) = verify_differential_falsifiability(&receipt, &neg_receipt) {
                    challenger_passed = false;
                    negative_probe_rejection = Some(GateRejection {
                        stage: rej.stage,
                        reason: format!("Gettier check failed (negative_probe): {}", rej.reason),
                        failing_receipts: rej.failing_receipts,
                    });
                }
            }
            Err(e) => {
                return (
                    json_err(&format!("negative_probe execution failed: {e:?}")),
                    false,
                );
            }
        }
    }

    let (audited_outputs, audit_err) = match audit_res {
        Ok(proof) => (vec![proof], None),
        Err(reason) => (Vec::new(), Some(reason)),
    };
    let rejection = negative_probe_rejection.or_else(|| {
        audit_err.map(|reason| GateRejection {
            stage: GateStage::AntiMockingAuditor,
            reason,
            failing_receipts: vec![receipt.clone()],
        })
    });
    let report = VerificationReport {
        critic_passed: spawn_out.exit_code == 0,
        challenger_passed,
        anti_mocking_passed: anti_mocking_ok,
        required_checks_passed: spawn_out.exit_code == 0 && anti_mocking_ok && challenger_passed,
        rejection,
        receipts: vec![receipt],
        audited_outputs,
    };

    let mut budget = HalvingBudget::new(1);
    match seal_verification(integrity_mode, report, &mut budget) {
        GateDecision::Accepted(completion_proof) => {
            let gate_commit = match mint_gate("verify_milestone_commit") {
                Ok(g) => g,
                Err(e) => return (json_err(&e), false),
            };
            match check_off_milestone(
                fs,
                &milestones_rel,
                &target.id,
                &completion_proof,
                lease_proof,
                gate_commit,
            ) {
                Ok(updated_raw) => {
                    hierarchy.milestones = parse_milestones(&updated_raw);
                    hierarchy.milestones_raw = updated_raw;
                    let mut out = String::from(
                        "{\"ok\":true,\"verified\":true,\"checked_off\":true,\"milestone_id\":",
                    );
                    push_json_escaped(&mut out, &target.id);
                    out.push_str(",\"command\":");
                    push_json_escaped(&mut out, &target.command);
                    out.push_str(&format!(",\"exit_code\":{}}}", spawn_out.exit_code));
                    (out, true)
                }
                Err(e) => (json_err(&e), false),
            }
        }
        GateDecision::Rejected { rejection, .. }
        | GateDecision::Exhausted {
            final_rejection: rejection,
        } => {
            let mut out = String::from(
                "{\"ok\":false,\"verified\":false,\"checked_off\":false,\"milestone_id\":",
            );
            push_json_escaped(&mut out, &target.id);
            out.push_str(&format!(
                ",\"exit_code\":{},\"reason\":",
                spawn_out.exit_code
            ));
            push_json_escaped(&mut out, &rejection.reason);
            out.push_str(",\"stderr_preview\":");
            push_json_escaped(&mut out, &spawn_out.stderr_preview);
            out.push('}');
            (out, false)
        }
    }
}

/// Atomically updates `- [ ] <ID>:` to `- [x] <ID>:` in `MILESTONES.md`, statically gated by
/// `&CompletionProof`, `&ActiveLeaseProof`, and `RuntimeGatedProof`.
pub fn check_off_milestone<F: ConfinedFsPort>(
    fs: &mut F,
    milestones_rel_path: &str,
    milestone_id: &str,
    _proof: &hexcore_ports::verification::CompletionProof,
    lease: &ActiveLeaseProof,
    gate: RuntimeGatedProof,
) -> Result<String, String> {
    let bytes = read_confined_vec(fs, milestones_rel_path)?;
    let pre_digest = sha256(&bytes);
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("`{milestones_rel_path}` is not valid UTF-8"))?;

    let mut updated = String::with_capacity(text.len());
    let mut flipped = false;
    for chunk in text.split_inclusive('\n') {
        if !flipped
            && let Some(parsed) = parse_single_milestone_line(chunk, 0)
            && parsed.id == milestone_id
            && !parsed.completed
            && let Some(rest) = chunk.strip_prefix("- [ ] ")
        {
            updated.push_str("- [x] ");
            updated.push_str(rest);
            flipped = true;
            continue;
        }
        updated.push_str(chunk);
    }

    if !flipped {
        return Err(format!(
            "unchecked milestone `{milestone_id}` not found in `{milestones_rel_path}`"
        ));
    }

    fs.atomic_swap_beneath(
        milestones_rel_path,
        updated.as_bytes(),
        PreImageDigest::Present(pre_digest),
        SwapMode::ReplaceExisting,
        lease,
        gate,
    )
    .map_err(|e| format!("atomic MILESTONES.md update failed: {e:?}"))?;

    Ok(updated)
}

/// Builds a deterministic `<= 200`-word `.hexcore/state/session_handoff.md` document
/// from the session trajectory and active hierarchy.
#[must_use]
pub fn build_deterministic_handoff(
    hierarchy: Option<&ContextHierarchy>,
    user_prompt: &str,
    outcome: &SessionOutcome,
    compressor_summary: Option<&str>,
) -> String {
    let target = if let Some(h) = hierarchy {
        if let Some(m) = h.active_milestone() {
            format!(
                "Initiative `{}` -> {} ({})",
                h.active_initiative.as_deref().unwrap_or("default"),
                m.id,
                m.description
            )
        } else {
            format!(
                "Initiative `{}` — all milestones checked [x].",
                h.active_initiative.as_deref().unwrap_or("default")
            )
        }
    } else {
        compact_snippet(user_prompt, 24)
    };

    let mut completed_parts = Vec::new();
    if let Some(h) = hierarchy {
        let done_ids: Vec<&str> = h
            .milestones
            .iter()
            .filter(|m| m.completed)
            .map(|m| m.id.as_str())
            .collect();
        if !done_ids.is_empty() {
            completed_parts.push(format!("Verified milestones: {}", done_ids.join(", ")));
        }
    }
    if !outcome.verified_read_paths.is_empty() {
        let reads: Vec<&str> = outcome
            .verified_read_paths
            .iter()
            .map(String::as_str)
            .take(8)
            .collect();
        completed_parts.push(format!("Verified reads: {}", reads.join(", ")));
    }
    let mut modified = BTreeSet::new();
    for turn in &outcome.trajectory {
        for ex in &turn.tool_executions {
            if ex.tool_name == "patch_apply"
                && ex.ok
                && let Ok(j) = Json::parse(&ex.arguments_json)
                && let Some(p) = j.field("rel_path").and_then(Json::as_str)
            {
                modified.insert(p.to_owned());
            }
        }
    }
    if !modified.is_empty() {
        let list: Vec<&str> = modified.iter().map(String::as_str).take(8).collect();
        completed_parts.push(format!("Patched files: {}", list.join(", ")));
    }
    if let Some(comp) = compressor_summary
        && !comp.trim().is_empty()
    {
        completed_parts.push(compact_snippet(comp, 30));
    }
    if completed_parts.is_empty() {
        completed_parts.push(format!(
            "Completed {} turn(s) ({} tool calls, status={}).",
            outcome.turns, outcome.tool_calls, outcome.status
        ));
    }

    let blocker = if let Some(err) = &outcome.error {
        format!("Session ended with error: {}", compact_snippet(err, 24))
    } else if outcome.status == "partial" {
        String::from("Partial completion (`max_turns` reached before final synthesis).")
    } else if let Some(h) = hierarchy
        && let Some(m) = h.active_milestone()
    {
        format!("Run `verify_milestone` for `{}` (`{}`).", m.id, m.command)
    } else {
        String::from("None; ready for next task.")
    };

    let mut dead_ends = Vec::new();
    for turn in &outcome.trajectory {
        for ex in &turn.tool_executions {
            if ex.policy_denied || !ex.ok {
                let snippet = compact_snippet(&ex.result_json, 14);
                dead_ends.push(format!("{} -> {}", ex.tool_name, snippet));
                if dead_ends.len() >= 4 {
                    break;
                }
            }
        }
        if dead_ends.len() >= 4 {
            break;
        }
    }
    if dead_ends.is_empty() {
        dead_ends.push(String::from("None observed."));
    }

    let raw = format!(
        "## Current Target\n{target}\n\n## Completed Since Last Session\n{}\n\n## Current Blocker / Next Atomic Step\n{blocker}\n\n## Dead Ends Tried\n{}\n",
        completed_parts.join("; "),
        dead_ends.join("; ")
    );
    enforce_handoff_word_limit(&raw, MAX_HANDOFF_WORDS)
}

/// Enforces `<= max_words` whitespace-delimited words while keeping all 4 required section headings.
#[must_use]
pub fn enforce_handoff_word_limit(markdown: &str, max_words: usize) -> String {
    let total_words = markdown.split_whitespace().count();
    if total_words <= max_words {
        return markdown.to_owned();
    }

    let mut bodies = [String::new(), String::new(), String::new(), String::new()];
    let mut current: Option<usize> = None;
    for line in markdown.lines() {
        let trimmed = line.trim();
        if let Some(idx) = HANDOFF_SECTIONS.iter().position(|h| *h == trimmed) {
            current = Some(idx);
            continue;
        }
        if let Some(idx) = current
            && !trimmed.is_empty()
        {
            if !bodies[idx].is_empty() {
                bodies[idx].push(' ');
            }
            bodies[idx].push_str(trimmed);
        }
    }

    let heading_words: usize = HANDOFF_SECTIONS
        .iter()
        .map(|h| h.split_whitespace().count())
        .sum();
    let body_budget = max_words.saturating_sub(heading_words);
    let per_section_cap = (body_budget / HANDOFF_SECTIONS.len()).max(1);

    let mut out = String::new();
    for (idx, heading) in HANDOFF_SECTIONS.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(heading);
        out.push('\n');
        let words: Vec<&str> = bodies[idx]
            .split_whitespace()
            .take(per_section_cap)
            .collect();
        if words.is_empty() {
            out.push_str("None.");
        } else {
            out.push_str(&words.join(" "));
        }
        out.push('\n');
    }
    out
}

/// Atomically writes `content` to `.hexcore/state/session_handoff.md` beneath `context_root`,
/// rejecting symlinks along the path (`O(B_handoff)`).
pub fn write_handoff_atomic(
    context_root: &Path,
    handoff_rel_path: &str,
    content: &str,
) -> Result<PathBuf, String> {
    if !is_safe_rel_path(handoff_rel_path) {
        return Err(format!("unsafe handoff path `{handoff_rel_path}`"));
    }
    let canon_root = fs::canonicalize(context_root)
        .map_err(|e| format!("failed to resolve context root: {e}"))?;
    let target = canon_root.join(handoff_rel_path);
    let Some(parent) = target.parent() else {
        return Err(String::from("handoff path has no parent directory"));
    };

    // Walk existing path components and reject any symlinks before creating `.hexcore/state`.
    let mut cursor = canon_root.clone();
    if let Some(rel_parent) = Path::new(handoff_rel_path).parent() {
        for comp in rel_parent.components() {
            let Component::Normal(seg) = comp else {
                continue;
            };
            cursor.push(seg);
            if let Ok(meta) = fs::symlink_metadata(&cursor) {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "refusing symlink component `{}` in handoff path",
                        cursor.display()
                    ));
                }
            } else {
                fs::create_dir(&cursor)
                    .map_err(|e| format!("failed to create {}: {e}", cursor.display()))?;
            }
        }
    }

    if let Ok(meta) = fs::symlink_metadata(&target)
        && meta.file_type().is_symlink()
    {
        return Err(format!(
            "refusing to overwrite symlink handoff `{}`",
            target.display()
        ));
    }

    let tmp_path = parent.join(format!(".session_handoff.tmp.{}", std::process::id()));
    let write_res = (|| -> Result<(), String> {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp_path)
            .map_err(|e| format!("failed to create {}: {e}", tmp_path.display()))?;
        file.write_all(content.as_bytes())
            .map_err(|e| format!("failed to write {}: {e}", tmp_path.display()))?;
        file.sync_all()
            .map_err(|e| format!("failed to sync {}: {e}", tmp_path.display()))?;
        fs::rename(&tmp_path, &target)
            .map_err(|e| format!("failed to rename into {}: {e}", target.display()))?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res?;
    Ok(target)
}

/// Scaffolds a starter `.hexcore/` four-tier hierarchy under `root` without overwriting
/// existing files (`hexcore context init`).
pub fn scaffold_context_dir(
    root: &Path,
    initiative_slug: Option<&str>,
) -> Result<Vec<PathBuf>, String> {
    let hex_dir = root.join(".hexcore");
    let state_dir = hex_dir.join("state");
    fs::create_dir_all(&state_dir)
        .map_err(|e| format!("failed to create {}: {e}", state_dir.display()))?;

    let mut created = Vec::new();
    let mission_path = hex_dir.join("MISSION.md");
    if !mission_path.exists() {
        fs::write(
            &mission_path,
            "# Mission\n\nKeep runtime architecture deterministic, bounded, and offline-verifiable.\n\nOut of Scope:\n- target/\n",
        )
        .map_err(|e| format!("failed to write {}: {e}", mission_path.display()))?;
        created.push(mission_path);
    }

    let (init_path, mile_path) = if let Some(slug) = initiative_slug {
        if !is_valid_slug(slug) {
            return Err(format!("invalid initiative slug `{slug}`"));
        }
        let active_path = hex_dir.join("active_initiative");
        fs::write(&active_path, format!("{slug}\n"))
            .map_err(|e| format!("failed to write {}: {e}", active_path.display()))?;
        created.push(active_path);
        let init_dir = hex_dir.join("initiatives").join(slug);
        fs::create_dir_all(&init_dir)
            .map_err(|e| format!("failed to create {}: {e}", init_dir.display()))?;
        (
            init_dir.join("INITIATIVE.md"),
            init_dir.join("MILESTONES.md"),
        )
    } else {
        (hex_dir.join("INITIATIVE.md"), hex_dir.join("MILESTONES.md"))
    };

    if !init_path.exists() {
        fs::write(
            &init_path,
            "# Initiative\n\nScoped engineering workstream.\n\nAllowed Paths:\n- crates/\n- adapters/\n",
        )
        .map_err(|e| format!("failed to write {}: {e}", init_path.display()))?;
        created.push(init_path);
    }
    if !mile_path.exists() {
        fs::write(
            &mile_path,
            "# Milestones\n\n- [ ] M1: Baseline workspace tests pass (`cargo test --workspace --offline`)\n",
        )
        .map_err(|e| format!("failed to write {}: {e}", mile_path.display()))?;
        created.push(mile_path);
    }

    Ok(created)
}

fn read_optional_utf8<F: ConfinedFsPort>(fs: &F, rel: &str) -> Result<Option<String>, String> {
    match read_confined_vec(fs, rel) {
        Ok(bytes) => {
            let s = String::from_utf8(bytes)
                .map_err(|_| format!("hierarchy file `{rel}` is not valid UTF-8"))?;
            Ok(Some(s))
        }
        Err(err) if err.starts_with("NOT_FOUND:") => Ok(None),
        Err(err) => Err(err),
    }
}

fn read_confined_vec<F: ConfinedFsPort>(fs: &F, rel: &str) -> Result<Vec<u8>, String> {
    let file = match fs.open_beneath_readonly(rel) {
        Ok(f) => f,
        Err(SandboxError::NotFound(_)) => return Err(format!("NOT_FOUND:{rel}")),
        Err(err) => return Err(format!("failed to open `{rel}`: {err:?}")),
    };
    if file.size_bytes > MAX_HIERARCHY_FILE_BYTES as u64 {
        return Err(format!(
            "hierarchy file `{rel}` ({} B) exceeds {MAX_HIERARCHY_FILE_BYTES}-byte cap",
            file.size_bytes
        ));
    }
    let mut buf = Vec::with_capacity(file.size_bytes as usize);
    file.reader
        .take(MAX_HIERARCHY_FILE_BYTES as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read `{rel}`: {e}"))?;
    if buf.len() > MAX_HIERARCHY_FILE_BYTES {
        return Err(format!(
            "hierarchy file `{rel}` exceeded {MAX_HIERARCHY_FILE_BYTES}-byte cap"
        ));
    }
    Ok(buf)
}

fn clamp_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let marker = "\n[truncated: <=2KiB MISSION.md cap]";
    let budget = max_bytes.saturating_sub(marker.len());
    let cut = s.floor_char_boundary(budget);
    let mut out = String::with_capacity(cut + marker.len());
    out.push_str(&s[..cut]);
    out.push_str(marker);
    out
}

fn is_valid_slug(slug: &str) -> bool {
    !slug.is_empty()
        && slug.len() <= 64
        && slug
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Parses inline (`Key: a, b`) or bulleted (`Key:\n- a\n- b`) path lists under `headings`.
#[must_use]
pub fn parse_path_list(doc: &str, headings: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_section = false;

    for raw_line in doc.lines() {
        let trimmed = raw_line.trim();
        let lower = trimmed.to_ascii_lowercase();

        if headings
            .iter()
            .any(|h| lower == *h || lower == format!("{h}:") || lower.starts_with(&format!("{h}:")))
        {
            in_section = true;
            if let Some((_, rest)) = trimmed.split_once(':') {
                for item in rest.split(',') {
                    if let Some(norm) = normalize_scope_prefix(item) {
                        out.push(norm);
                    }
                }
            }
            continue;
        }

        if in_section {
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('#')
                || (!trimmed.starts_with('-') && !trimmed.starts_with('*') && trimmed.contains(':'))
            {
                in_section = false;
                continue;
            }
            let item = trimmed
                .trim_start_matches('-')
                .trim_start_matches('*')
                .trim();
            if let Some(norm) = normalize_scope_prefix(item) {
                out.push(norm);
            }
        }
    }
    out
}

fn normalize_scope_prefix(raw: &str) -> Option<String> {
    let cleaned = raw
        .trim()
        .trim_matches('`')
        .trim_matches('"')
        .trim_matches('\'')
        .trim_start_matches("./")
        .trim_end_matches('/');
    if cleaned.is_empty() || !is_safe_rel_path(cleaned) {
        None
    } else {
        Some(cleaned.to_owned())
    }
}

pub(crate) fn prefix_matches(rel_path: &str, prefix: &str) -> bool {
    let clean_rel = rel_path
        .trim()
        .trim_start_matches("./")
        .trim_end_matches('/');
    let clean_pref = prefix.trim().trim_start_matches("./").trim_end_matches('/');
    if clean_pref.is_empty() || clean_pref == "." {
        return true;
    }
    clean_rel == clean_pref
        || (clean_rel.starts_with(clean_pref)
            && clean_rel.as_bytes().get(clean_pref.len()) == Some(&b'/'))
}

fn is_milestones_file(rel_path: &str) -> bool {
    let clean = rel_path.trim().trim_start_matches("./");
    clean == ".hexcore/MILESTONES.md"
        || (clean.starts_with(".hexcore/initiatives/") && clean.ends_with("/MILESTONES.md"))
}

/// Parses ``- [ ] <ID>: <desc> (`<cmd>`)`` and `- [x] ...` lines from `MILESTONES.md`.
#[must_use]
pub fn parse_milestones(doc: &str) -> Vec<MilestoneItem> {
    doc.lines()
        .enumerate()
        .filter_map(|(idx, line)| parse_single_milestone_line(line, idx))
        .collect()
}

fn parse_single_milestone_line(line: &str, line_index: usize) -> Option<MilestoneItem> {
    let trimmed = line.trim();
    let (completed, rest) = if let Some(r) = trimmed.strip_prefix("- [ ] ") {
        (false, r)
    } else {
        let r = trimmed
            .strip_prefix("- [x] ")
            .or_else(|| trimmed.strip_prefix("- [X] "))?;
        (true, r)
    };

    let (id_part, after_id) = rest.split_once(':')?;
    let id = id_part.trim();
    if id.is_empty() {
        return None;
    }
    let open_idx = after_id.rfind("(`")?;
    let close_rel = after_id[open_idx + 2..].find("`)")?;
    let command = after_id[open_idx + 2..open_idx + 2 + close_rel].trim();
    let description = after_id[..open_idx].trim();
    if command.is_empty() {
        return None;
    }
    Some(MilestoneItem {
        line_index,
        id: id.to_owned(),
        description: description.to_owned(),
        command: command.to_owned(),
        completed,
    })
}

fn parse_gate_command(raw: &str) -> Result<(String, Vec<String>), String> {
    for forbidden in ["&&", "||", ";", "|", "$(", "`"] {
        if raw.contains(forbidden) {
            return Err(format!(
                "milestone gate command contains forbidden shell operator `{forbidden}`"
            ));
        }
    }
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    for ch in raw.chars() {
        match (quote, ch) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => current.push(c),
            (None, '\'' | '"') => quote = Some(ch),
            (None, c) if c.is_whitespace() => {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            }
            (None, c) => current.push(c),
        }
    }
    if quote.is_some() {
        return Err(String::from("unclosed quote in milestone gate command"));
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    if tokens.is_empty() {
        return Err(String::from("milestone gate command is empty"));
    }
    let program = tokens.remove(0);
    Ok((program, tokens))
}

fn contains_mock_pass(stdout: &str) -> bool {
    stdout.contains("MOCK_PASS") || stdout.contains("FAKE_OK")
}

fn compact_snippet(raw: &str, max_words: usize) -> String {
    let words: Vec<&str> = raw.split_whitespace().take(max_words).collect();
    words.join(" ")
}

fn json_err(msg: &str) -> String {
    let mut out = String::from("{\"ok\":false,\"error\":");
    push_json_escaped(&mut out, msg);
    out.push('}');
    out
}

#[cfg(test)]
mod tests {
    use hexcore_kernel::lease::LeaseState;
    use hexcore_kernel::ledger::{WorkItemId, WorkerId};
    use hexcore_ports::containment::{
        ConfinedOutput, ConfinementAttestation, GateDecision as PortGateDecision, PolicyGate,
        SandboxConfinedProof, SandboxPlatform,
    };
    use hexcore_workspace::FakeConfinedFs;

    use super::*;

    struct StubGateSandbox {
        exit_code: i32,
        stdout: String,
    }

    impl OsSandboxPort for StubGateSandbox {
        fn verify_confinement(&self) -> Result<ConfinementAttestation, SandboxError> {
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

        fn spawn_confined(
            &mut self,
            _cmd: ConfinedCommand,
            _lease: &ActiveLeaseProof,
            _gate: RuntimeGatedProof,
            _confined: &SandboxConfinedProof,
        ) -> Result<ConfinedOutput, SandboxError> {
            Ok(ConfinedOutput {
                exit_code: self.exit_code,
                stdout_preview: self.stdout.clone(),
                stderr_preview: if self.exit_code == 0 {
                    String::new()
                } else {
                    String::from("test failure")
                },
                spilled_handle_id: None,
            })
        }
    }

    #[test]
    fn loads_multi_initiative_parses_scopes_and_enforces_tier0_gate() {
        let mut fake_fs = FakeConfinedFs::new();
        fake_fs.insert_file(
            ".hexcore/MISSION.md",
            b"# Mission\nKeep core deterministic.\n\nOut of Scope:\n- secrets/\n- legacy/\n"
                .to_vec(),
        );
        fake_fs.insert_file(".hexcore/active_initiative", b"slice5\n".to_vec());
        fake_fs.insert_file(
            ".hexcore/initiatives/slice5/INITIATIVE.md",
            b"# Slice 5\n\nAllowed Paths:\n- crates/hexcore-runtime/\n".to_vec(),
        );
        fake_fs.insert_file(
            ".hexcore/initiatives/slice5/MILESTONES.md",
            b"- [ ] M1: Runtime tests (`cargo test -p hexcore-runtime`)\n- [x] M0: Done (`true`)\n"
                .to_vec(),
        );

        let h = ContextHierarchy::load(&fake_fs, ".")
            .expect("load ok")
            .expect("present");
        assert_eq!(h.active_initiative.as_deref(), Some("slice5"));
        assert_eq!(h.out_of_scope_prefixes, vec!["secrets", "legacy"]);
        assert_eq!(h.allowed_paths, vec!["crates/hexcore-runtime"]);
        assert_eq!(h.milestones.len(), 2);
        assert_eq!(h.active_milestone().unwrap().id, "M1");

        let mut gate = PolicyGate::new();
        gate.register(Box::new(HierarchyPolicyEvaluator {
            out_of_scope_prefixes: h.out_of_scope_prefixes.clone(),
            allowed_paths: h.allowed_paths.clone(),
        }));

        // Out of Scope read denied.
        assert!(matches!(
            gate.evaluate(ResolvedArgs {
                tool_name: String::from("read_slice"),
                call_id: String::from("1"),
                canonical_json: String::from("{\"rel_path\":\"secrets/token.txt\"}"),
            }),
            PortGateDecision::Denied { .. }
        ));

        // Outside Allowed Paths write denied with pause/INITIATIVE.md instruction.
        let outside = gate.evaluate(ResolvedArgs {
            tool_name: String::from("patch_apply"),
            call_id: String::from("2"),
            canonical_json: String::from("{\"rel_path\":\"crates/hexcore-cli/src/main.rs\"}"),
        });
        assert!(matches!(
            outside,
            PortGateDecision::Denied { ref reason, .. } if reason.contains("INITIATIVE.md")
        ));

        // Direct model patch_apply on MILESTONES.md denied.
        assert!(matches!(
            gate.evaluate(ResolvedArgs {
                tool_name: String::from("patch_apply"),
                call_id: String::from("3"),
                canonical_json: String::from(
                    "{\"rel_path\":\".hexcore/initiatives/slice5/MILESTONES.md\"}"
                ),
            }),
            PortGateDecision::Denied { .. }
        ));

        // Inside Allowed Paths write allowed.
        assert!(matches!(
            gate.evaluate(ResolvedArgs {
                tool_name: String::from("patch_apply"),
                call_id: String::from("4"),
                canonical_json: String::from(
                    "{\"rel_path\":\"crates/hexcore-runtime/src/hierarchy.rs\"}"
                ),
            }),
            PortGateDecision::Cleared { .. }
        ));
    }

    #[test]
    fn verify_milestone_requires_completion_proof_exit_zero_to_flip_checkbox() {
        let mut fake_fs = FakeConfinedFs::new();
        fake_fs.insert_file(".hexcore/MISSION.md", b"# Mission\n".to_vec());
        fake_fs.insert_file(".hexcore/INITIATIVE.md", b"# Init\n".to_vec());
        fake_fs.insert_file(
            ".hexcore/MILESTONES.md",
            b"- [ ] M1: Unit check (`cargo test`)\n".to_vec(),
        );

        let mut h = ContextHierarchy::load(&fake_fs, ".")
            .expect("load")
            .expect("present");
        let mut lease_state = LeaseState::new(WorkItemId(1));
        let guard = lease_state.claim_lease(WorkerId(1), 0).expect("lease");
        let mut gate = PolicyGate::new();

        // Failing exit code 1 must NOT flip `[ ] -> [x]`.
        let PortGateDecision::Cleared { proof: p_fail, .. } = gate.evaluate(ResolvedArgs {
            tool_name: String::from("verify_milestone"),
            call_id: String::from("1"),
            canonical_json: String::from("{}"),
        }) else {
            panic!("expected cleared");
        };
        let mut fail_sbx = StubGateSandbox {
            exit_code: 1,
            stdout: String::new(),
        };
        let (fail_json, fail_ok) = execute_verify_milestone(
            &mut fake_fs,
            &mut fail_sbx,
            &mut h,
            IntegrityMode::Development,
            "{}",
            guard.proof(),
            p_fail,
            |_| panic!("must not mint commit gate on failed verification"),
        );
        assert!(!fail_ok);
        assert!(fail_json.contains("\"checked_off\":false"));
        assert!(!h.milestones[0].completed);

        // Passing exit code 0 mints CompletionProof and flips `- [ ]` -> `- [x]`.
        let PortGateDecision::Cleared { proof: p_pass, .. } = gate.evaluate(ResolvedArgs {
            tool_name: String::from("verify_milestone"),
            call_id: String::from("2"),
            canonical_json: String::from("{}"),
        }) else {
            panic!("expected cleared");
        };
        let mut ok_sbx = StubGateSandbox {
            exit_code: 0,
            stdout: String::from("test result: ok. 5 passed"),
        };
        let (ok_json, ok) = execute_verify_milestone(
            &mut fake_fs,
            &mut ok_sbx,
            &mut h,
            IntegrityMode::Development,
            "{}",
            guard.proof(),
            p_pass,
            |op| match gate.evaluate(ResolvedArgs {
                tool_name: String::from(op),
                call_id: String::from("commit"),
                canonical_json: String::from("{}"),
            }) {
                PortGateDecision::Cleared { proof, .. } => Ok(proof),
                other => Err(format!("denied: {other:?}")),
            },
        );
        assert!(ok, "verify_milestone failed: {ok_json}");
        assert!(ok_json.contains("\"checked_off\":true"));
        assert!(h.milestones[0].completed);
        let raw_on_disk =
            String::from_utf8(fake_fs.raw_file(".hexcore/MILESTONES.md").unwrap().to_vec())
                .unwrap();
        assert!(raw_on_disk.contains("- [x] M1:"));
    }

    #[test]
    fn verify_milestone_rejects_empty_suite_and_failing_negative_probe() {
        let mut fake_fs = FakeConfinedFs::new();
        fake_fs.insert_file(".hexcore/MISSION.md", b"# Mission\n".to_vec());
        fake_fs.insert_file(".hexcore/INITIATIVE.md", b"# Init\n".to_vec());
        fake_fs.insert_file(
            ".hexcore/MILESTONES.md",
            b"- [ ] M1: Unit check (`cargo test`)\n".to_vec(),
        );

        let mut h = ContextHierarchy::load(&fake_fs, ".")
            .expect("load")
            .expect("present");
        let mut lease_state = LeaseState::new(WorkItemId(2));
        let guard = lease_state.claim_lease(WorkerId(1), 0).expect("lease");
        let mut gate = PolicyGate::new();

        // 1. `"0 passed; 0 failed"` must fail `audit_captured_output` even on exit code 0.
        let PortGateDecision::Cleared { proof: p_zero, .. } = gate.evaluate(ResolvedArgs {
            tool_name: String::from("verify_milestone"),
            call_id: String::from("z1"),
            canonical_json: String::from("{}"),
        }) else {
            panic!("expected cleared");
        };
        let mut zero_sbx = StubGateSandbox {
            exit_code: 0,
            stdout: String::from("test result: ok. 0 passed; 0 failed; 0 ignored"),
        };
        let (zero_json, zero_ok) = execute_verify_milestone(
            &mut fake_fs,
            &mut zero_sbx,
            &mut h,
            IntegrityMode::Development,
            "{}",
            guard.proof(),
            p_zero,
            |_| panic!("must not mint commit gate on zero-test output"),
        );
        assert!(!zero_ok);
        assert!(zero_json.contains("zero tests"));
        assert!(!h.milestones[0].completed);

        // 2. Gettier negative_probe unexpectedly exiting 0 rejects completion.
        let PortGateDecision::Cleared { proof: p_neg, .. } = gate.evaluate(ResolvedArgs {
            tool_name: String::from("verify_milestone"),
            call_id: String::from("n1"),
            canonical_json: String::from("{\"negative_probe\":{\"program\":\"/usr/bin/false\"}}"),
        }) else {
            panic!("expected cleared");
        };
        let mut ok_sbx = StubGateSandbox {
            exit_code: 0,
            stdout: String::from("test result: ok. 3 passed"),
        };
        let (neg_json, neg_ok) = execute_verify_milestone(
            &mut fake_fs,
            &mut ok_sbx,
            &mut h,
            IntegrityMode::Development,
            "{\"negative_probe\":{\"program\":\"/usr/bin/false\"}}",
            guard.proof(),
            p_neg,
            |op| match gate.evaluate(ResolvedArgs {
                tool_name: String::from(op),
                call_id: String::from("n2"),
                canonical_json: String::from("{}"),
            }) {
                PortGateDecision::Cleared { proof, .. } => Ok(proof),
                other => Err(format!("denied: {other:?}")),
            },
        );
        assert!(!neg_ok);
        assert!(neg_json.contains("negative_probe"));
        assert!(!h.milestones[0].completed);
    }

    #[test]
    fn handoff_enforces_200_word_cap_and_atomic_write() {
        let long_body = "word ".repeat(350);
        let raw = format!(
            "## Current Target\n{long_body}\n\n## Completed Since Last Session\n{long_body}\n\n## Current Blocker / Next Atomic Step\n{long_body}\n\n## Dead Ends Tried\n{long_body}\n"
        );
        let clamped = enforce_handoff_word_limit(&raw, MAX_HANDOFF_WORDS);
        assert!(clamped.split_whitespace().count() <= MAX_HANDOFF_WORDS);
        for heading in HANDOFF_SECTIONS {
            assert!(clamped.contains(heading));
        }

        let dir = std::env::temp_dir().join(format!("hexcore-handoff-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let written = write_handoff_atomic(&dir, ".hexcore/state/session_handoff.md", &clamped)
            .expect("write");
        assert!(written.is_file());
        assert_eq!(fs::read_to_string(&written).unwrap(), clamped);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_probe_hunks_enforce_allowed_paths_and_out_of_scope() {
        let mut eval = HierarchyPolicyEvaluator {
            out_of_scope_prefixes: vec![String::from("secrets/")],
            allowed_paths: vec![String::from("src/"), String::from("include/")],
        };
        let allowed = eval.evaluate(&ResolvedArgs {
            tool_name: String::from("verify_probe"),
            call_id: String::from("vp1"),
            canonical_json: String::from(
                "{\"mode\":\"compile\",\"target\":\"src/wal.c\",\"hunks_by_file\":[{\"rel_path\":\"src/wal.c\",\"hunks\":[]}]}",
            ),
        });
        assert!(matches!(allowed, InterventionVerdict::Proceed));

        let outside_allowed = eval.evaluate(&ResolvedArgs {
            tool_name: String::from("verify_probe"),
            call_id: String::from("vp2"),
            canonical_json: String::from(
                "{\"mode\":\"test\",\"target\":\"tests/wal_test.c\",\"hunks_by_file\":[{\"rel_path\":\"tests/wal_test.c\",\"hunks\":[]}]}",
            ),
        });
        assert!(matches!(outside_allowed, InterventionVerdict::Deny { .. }));
    }
}
