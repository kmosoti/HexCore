//! Schema-constrained semantic transducer and deterministic output verifier for
//! [`NeurosymbolicArm::GROUNDED_TRANSDUCER`](crate::NeurosymbolicArm::GROUNDED_TRANSDUCER).
//!
//! Splits inference into three bounded passes:
//! 1. **Pass 1 (`QueryPlan`):** maps unstructured user intent to typed intent, file, and
//!    symbol targets via [`DynDecisionPort::decide_dyn`] under a strict JSON Schema.
//! 2. **Pass 2 (Symbolic Pre-Grounding):** resolves exact and suffix/substring symbol matches
//!    against `EpistemicBlackboard` through `PolicyGate`-confined workspace reads.
//! 3. **Pass 3 (`GroundedReport`):** synthesizes a typed claim graph enforced by strict JSON
//!    Schema, verifies every cited file and symbol against the blackboard in `O(C * log |I|)`
//!    time, and renders deterministic Markdown (or issues a minimal `[COUNTEREXAMPLE]` retry).
//!
//! Time complexity: `O(Q * |I|)` for suffix/substring symbol resolution over `Q` query tokens
//! and `|I|` observed identifiers; `O(C * (F + S) * log |I|)` for report verification across
//! `C` claims, `F` file citations, and `S` symbol citations.
//! Space complexity: `O(B_json + C)` bounded by the schema payload and output token budget.

use std::collections::BTreeSet;

use hexcore_kernel::context::ModelDialect;
use hexcore_kernel::json::Json;
use hexcore_kernel::telemetry::TokenBreakdown;
use hexcore_ports::model::{
    CanonicalJsonSchema, DynDecisionPort, ModelPortError, SamplingPolicy, StopReason,
    StratifiedPrompt,
};

/// Constant Zone 1 prefix shared across all [`DynDecisionPort::decide_dyn`] calls so
/// adapter prefix-immutability checks hold across sequential Pass 1 and Pass 3 invocations
/// while preserving KV-cache prefix reuse on `PinnedEngine` servers.
pub const DECIDER_ZONE1_PREFIX: &[u8] =
    b"You are HexCore's strict JSON-schema semantic transducer. \
Emit ONLY valid JSON conforming strictly to the requested schema. \
Never invent file paths, symbols, or behaviors absent from the provided grounded evidence; \
mark unverified claims with epistemic_status \"unknown\".";

/// High-level routing intent parsed by Pass 1 (`QueryPlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransducerIntent {
    Chat,
    Inspect,
    CodeEdit,
    Verify,
}

impl TransducerIntent {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "chat" => Some(Self::Chat),
            "inspect" => Some(Self::Inspect),
            "code_edit" => Some(Self::CodeEdit),
            "verify" => Some(Self::Verify),
            _ => None,
        }
    }
}

/// Typed Pass 1 output produced by constrained JSON-Schema transduction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryPlan {
    pub intent: TransducerIntent,
    pub target_files: Vec<String>,
    pub target_symbols: Vec<String>,
    pub questions: Vec<String>,
    pub needs_clarification: bool,
}

/// Explicit epistemic warrant tier on each Pass 3 claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaimEpistemicStatus {
    Verified,
    Observed,
    Unknown,
}

impl ClaimEpistemicStatus {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "verified" => Some(Self::Verified),
            "observed" => Some(Self::Observed),
            "unknown" => Some(Self::Unknown),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::Observed => "observed",
            Self::Unknown => "unknown",
        }
    }
}

/// Single claim node in a Pass 3 [`GroundedReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroundedClaim {
    pub topic: String,
    pub statement: String,
    pub cited_files: Vec<String>,
    pub cited_symbols: Vec<String>,
    pub epistemic_status: ClaimEpistemicStatus,
}

/// Typed Pass 3 synthesis artifact verified deterministically against the blackboard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroundedReport {
    pub claims: Vec<GroundedClaim>,
    pub gaps: Vec<String>,
    pub next_checks: Vec<String>,
}

const QUERY_PLAN_SCHEMA_JSON: &str = r#"{"type":"object","additionalProperties":false,"required":["intent","target_files","target_symbols","questions","needs_clarification"],"properties":{"intent":{"type":"string","enum":["chat","inspect","code_edit","verify"]},"target_files":{"type":"array","items":{"type":"string"}},"target_symbols":{"type":"array","items":{"type":"string"}},"questions":{"type":"array","items":{"type":"string"}},"needs_clarification":{"type":"boolean"}}}"#;

const GROUNDED_REPORT_SCHEMA_JSON: &str = r#"{"type":"object","additionalProperties":false,"required":["claims","gaps","next_checks"],"properties":{"claims":{"type":"array","items":{"type":"object","additionalProperties":false,"required":["topic","statement","cited_files","cited_symbols","epistemic_status"],"properties":{"topic":{"type":"string"},"statement":{"type":"string"},"cited_files":{"type":"array","items":{"type":"string"}},"cited_symbols":{"type":"array","items":{"type":"string"}},"epistemic_status":{"type":"string","enum":["verified","observed","unknown"]}}}},"gaps":{"type":"array","items":{"type":"string"}},"next_checks":{"type":"array","items":{"type":"string"}}}}"#;

/// Returns the strict [`CanonicalJsonSchema`] for Pass 1 (`QueryPlan`) (`O(1)`).
#[must_use]
pub fn query_plan_schema() -> CanonicalJsonSchema {
    CanonicalJsonSchema::new("hexcore_query_plan", QUERY_PLAN_SCHEMA_JSON, true)
        .expect("static QueryPlan JSON schema must be valid")
}

/// Returns the strict [`CanonicalJsonSchema`] for Pass 3 (`GroundedReport`) (`O(1)`).
#[must_use]
pub fn grounded_report_schema() -> CanonicalJsonSchema {
    CanonicalJsonSchema::new("hexcore_grounded_report", GROUNDED_REPORT_SCHEMA_JSON, true)
        .expect("static GroundedReport JSON schema must be valid")
}

fn parse_string_array(obj: &Json, field: &str) -> Result<Vec<String>, String> {
    let arr = obj
        .field(field)
        .and_then(Json::as_array)
        .ok_or_else(|| format!("missing or non-array field `{field}`"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| format!("non-string element in `{field}`"))?;
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_owned());
        }
    }
    Ok(out)
}

/// Parses a Pass 1 `QueryPlan` JSON object (`O(B)`).
pub fn parse_query_plan(raw_json: &str) -> Result<QueryPlan, String> {
    let root = Json::parse(raw_json)?;
    let intent_str = root
        .field("intent")
        .and_then(Json::as_str)
        .ok_or_else(|| String::from("missing `intent` string"))?;
    let intent = TransducerIntent::parse(intent_str)
        .ok_or_else(|| format!("invalid `intent` value `{intent_str}`"))?;
    let target_files = parse_string_array(&root, "target_files")?;
    let target_symbols = parse_string_array(&root, "target_symbols")?;
    let questions = parse_string_array(&root, "questions")?;
    let needs_clarification = root
        .field("needs_clarification")
        .and_then(Json::as_bool)
        .ok_or_else(|| String::from("missing `needs_clarification` boolean"))?;
    Ok(QueryPlan {
        intent,
        target_files,
        target_symbols,
        questions,
        needs_clarification,
    })
}

/// Parses a Pass 3 `GroundedReport` JSON object (`O(B)`).
pub fn parse_grounded_report(raw_json: &str) -> Result<GroundedReport, String> {
    let root = Json::parse(raw_json)?;
    let claims_arr = root
        .field("claims")
        .and_then(Json::as_array)
        .ok_or_else(|| String::from("missing `claims` array"))?;
    let mut claims = Vec::with_capacity(claims_arr.len());
    for (idx, item) in claims_arr.iter().enumerate() {
        let topic = item
            .field("topic")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("claim[{idx}] missing non-empty `topic`"))?
            .to_owned();
        let statement = item
            .field("statement")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("claim[{idx}] missing non-empty `statement`"))?
            .to_owned();
        let cited_files = parse_string_array(item, "cited_files")?;
        let cited_symbols = parse_string_array(item, "cited_symbols")?;
        let status_str = item
            .field("epistemic_status")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("claim[{idx}] missing `epistemic_status`"))?;
        let epistemic_status = ClaimEpistemicStatus::parse(status_str)
            .ok_or_else(|| format!("claim[{idx}] invalid `epistemic_status` `{status_str}`"))?;
        claims.push(GroundedClaim {
            topic,
            statement,
            cited_files,
            cited_symbols,
            epistemic_status,
        });
    }
    let gaps = parse_string_array(&root, "gaps")?;
    let next_checks = parse_string_array(&root, "next_checks")?;
    Ok(GroundedReport {
        claims,
        gaps,
        next_checks,
    })
}

/// Executes Pass 1 (`QueryPlan`) against `decider` under strict JSON Schema enforcement.
pub fn transduce_query_plan(
    decider: &mut dyn DynDecisionPort,
    user_text: &str,
    seed_paths: &[String],
    dialect: ModelDialect,
    attempt_id: u64,
) -> Result<(QueryPlan, TokenBreakdown), ModelPortError> {
    let mut tail = String::with_capacity(256 + user_text.len());
    tail.push_str("[Task: Extract QueryPlan]\n");
    if !seed_paths.is_empty() {
        tail.push_str("Known seed_paths: [");
        tail.push_str(&seed_paths.join(", "));
        tail.push_str("]\n");
    }
    tail.push_str("User request:\n");
    tail.push_str(user_text);

    let mut prompt = StratifiedPrompt::flat(
        DECIDER_ZONE1_PREFIX.to_vec(),
        Vec::new(),
        0,
        tail.into_bytes(),
        0,
        attempt_id,
    );
    prompt.dialect = dialect;
    let schema = query_plan_schema();
    let receipt = decider.decide_dyn(&prompt, &schema, SamplingPolicy::deterministic())?;
    let plan = parse_query_plan(&receipt.output.raw_json).map_err(ModelPortError::InvalidSchema)?;
    Ok((plan, receipt.usage))
}

/// Executes one Pass 3 (`GroundedReport`) call against `decider` under strict JSON Schema.
pub fn synthesize_grounded_report(
    decider: &mut dyn DynDecisionPort,
    grounded_evidence_prompt: &str,
    counterexample_note: Option<&str>,
    dialect: ModelDialect,
    max_output_tokens: u32,
    attempt_id: u64,
) -> Result<(GroundedReport, TokenBreakdown, String), ModelPortError> {
    let mut tail = String::with_capacity(grounded_evidence_prompt.len() + 512);
    tail.push_str("[Task: Synthesize GroundedReport JSON]\n");
    tail.push_str(
        "Emit concise claims backed ONLY by the verified files and symbols below. \
         For any requested symbol absent from the excerpts, emit a claim with \
         epistemic_status=\"unknown\" and empty cited_symbols for that missing symbol.\n\n",
    );
    tail.push_str(grounded_evidence_prompt);
    if let Some(cex) = counterexample_note {
        tail.push_str("\n\n[COUNTEREXAMPLE — FIX THESE VIOLATIONS]\n");
        tail.push_str(cex);
    }

    let mut prompt = StratifiedPrompt::flat(
        DECIDER_ZONE1_PREFIX.to_vec(),
        Vec::new(),
        0,
        tail.into_bytes(),
        if max_output_tokens == 0 {
            0
        } else {
            max_output_tokens.max(512)
        },
        attempt_id,
    );
    prompt.dialect = dialect;
    let schema = grounded_report_schema();
    let receipt = decider.decide_dyn(&prompt, &schema, SamplingPolicy::deterministic())?;
    let raw = receipt.output.raw_json.into_string();
    let report = parse_grounded_report(&raw).map_err(ModelPortError::InvalidSchema)?;
    Ok((report, receipt.usage, raw))
}

/// Resolves `requested` against `observed` identifiers using exact match first, then
/// deterministic suffix/prefix (`_<req>` / `<req>_`) and substring fallbacks (`O(|I|)`).
#[must_use]
pub fn resolve_observed_symbol_matches(
    requested: &str,
    observed: &BTreeSet<String>,
    max_matches: usize,
) -> Vec<String> {
    if max_matches == 0 || requested.len() < 4 {
        return Vec::new();
    }
    if observed.contains(requested) {
        return vec![requested.to_owned()];
    }
    let suffix_pat = format!("_{requested}");
    let prefix_pat = format!("{requested}_");
    let mut boundary_hits = Vec::new();
    let mut substring_hits = Vec::new();
    for obs in observed {
        if obs.len() < requested.len() {
            continue;
        }
        if obs.ends_with(&suffix_pat) || obs.starts_with(&prefix_pat) {
            boundary_hits.push(obs.clone());
        } else if obs.contains(requested) {
            substring_hits.push(obs.clone());
        }
    }
    let mut out = Vec::with_capacity(max_matches);
    for hit in boundary_hits.into_iter().chain(substring_hits) {
        if out.len() >= max_matches {
            break;
        }
        if !out.contains(&hit) {
            out.push(hit);
        }
    }
    out
}

fn normalize_file_citation(raw: &str, default_alias: &str) -> String {
    let trimmed = raw.trim().trim_matches('`');
    if trimmed.contains(':') {
        trimmed.to_owned()
    } else {
        format!("{default_alias}:{trimmed}")
    }
}

/// Verifies every claim in `report` against `verified_read_paths` and `observed_identifiers`
/// (`O(C * (F + S) * log |I|)`). Returns minimal deterministic counterexample messages.
#[must_use]
pub fn verify_grounded_report(
    report: &GroundedReport,
    verified_read_paths: &BTreeSet<String>,
    observed_identifiers: &BTreeSet<String>,
    default_alias: &str,
) -> Vec<String> {
    let mut violations = Vec::new();
    if report.claims.is_empty() {
        violations.push(String::from(
            "claims array is empty; provide at least one grounded claim",
        ));
        return violations;
    }
    for (idx, claim) in report.claims.iter().enumerate() {
        for raw_file in &claim.cited_files {
            let norm = normalize_file_citation(raw_file, default_alias);
            if !verified_read_paths.contains(&norm) {
                violations.push(format!(
                    "claim[{idx}] cites unverified file `{raw_file}` (allowed: {})",
                    verified_read_paths
                        .iter()
                        .take(8)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }
        for sym in &claim.cited_symbols {
            let cleaned = sym.trim().trim_matches('`');
            if cleaned.is_empty() {
                continue;
            }
            if !observed_identifiers.contains(cleaned) {
                violations.push(format!(
                    "claim[{idx}] cites ungrounded symbol `{cleaned}` not present in observed evidence"
                ));
            }
        }
        if claim.epistemic_status != ClaimEpistemicStatus::Unknown
            && claim.cited_files.is_empty()
            && claim.cited_symbols.is_empty()
        {
            violations.push(format!(
                "claim[{idx}] marked `{}` has zero file or symbol citations; cite evidence or set epistemic_status=\"unknown\"",
                claim.epistemic_status.as_str()
            ));
        }
    }
    violations
}

/// Deterministically renders a verified [`GroundedReport`] into structured Markdown (`O(C + G + N)`).
#[must_use]
pub fn render_grounded_report_markdown(report: &GroundedReport, default_alias: &str) -> String {
    let mut out = String::with_capacity(1024);
    out.push_str("### (a) Implemented Mechanisms Verified\n\n");
    for (idx, claim) in report.claims.iter().enumerate() {
        let tag = match claim.epistemic_status {
            ClaimEpistemicStatus::Verified => "verified",
            ClaimEpistemicStatus::Observed => "observed",
            ClaimEpistemicStatus::Unknown => "unknown — not observed in verified evidence",
        };
        out.push_str(&format!("{}. **{}** (`{tag}`)\n", idx + 1, claim.topic));
        out.push_str(&format!("   {}\n", claim.statement));
        if !claim.cited_files.is_empty() {
            let files: Vec<String> = claim
                .cited_files
                .iter()
                .map(|f| format!("`{}`", normalize_file_citation(f, default_alias)))
                .collect();
            out.push_str(&format!("   - Cited files: {}\n", files.join(", ")));
        }
        if !claim.cited_symbols.is_empty() {
            let syms: Vec<String> = claim
                .cited_symbols
                .iter()
                .map(|s| format!("`{}`", s.trim().trim_matches('`')))
                .collect();
            out.push_str(&format!("   - Grounded symbols: {}\n", syms.join(", ")));
        }
    }
    if !report.gaps.is_empty() {
        out.push_str("\n### (b) Spec-vs-Code Gaps / Failure Modes\n\n");
        for gap in &report.gaps {
            out.push_str(&format!("- {gap}\n"));
        }
    }
    if !report.next_checks.is_empty() {
        out.push_str("\n### (c) Falsifiable Next Checks\n\n");
        for check in &report.next_checks {
            out.push_str(&format!("- {check}\n"));
        }
    }
    out
}

/// Detects whether a zero-tool model output degenerated into prose tool-call role-play
/// (e.g. `` `read_batch` files = [...] ``) instead of synthesizing from grounded evidence (`O(B)`).
#[must_use]
pub fn is_prose_tool_roleplay(visible: &str) -> bool {
    let trimmed = visible.trim();
    if trimmed.is_empty() {
        return false;
    }
    let head = trimmed.trim_start_matches('`').trim_start();
    let starts_with_tool = [
        "read_batch",
        "read_slice",
        "read_symbol",
        "inspect_work_item",
        "search_files",
        "search_literals",
        "search_regex",
    ]
    .iter()
    .any(|name| {
        head.starts_with(name)
            && head
                .as_bytes()
                .get(name.len())
                .is_none_or(|b| matches!(b, b'`' | b' ' | b'\n' | b'\r' | b'(' | b':' | b'{'))
    });
    if starts_with_tool {
        return true;
    }
    trimmed.len() < 320
        && (trimmed.contains("files = [") || trimmed.contains("requests = ["))
        && (trimmed.contains("read_batch") || trimmed.contains("read_slice"))
}

/// Deterministic output-integrity guard closing the "green-status illusion" (`O(B)`).
///
/// Rejects leaked XML tool markup (`<tool_call>`, `<function=`), prose tool role-play in
/// zero-tool mode, and mid-sentence `StopReason::MaxTokens` truncation.
#[must_use]
pub fn detect_output_integrity_fault(
    visible: &str,
    stop_reason: &StopReason,
    zero_tool_mode: bool,
) -> Option<&'static str> {
    if visible.contains("<tool_call>")
        || visible.contains("</tool_call>")
        || visible.contains("<function=")
    {
        return Some("leaked_tool_call_markup");
    }
    if zero_tool_mode && is_prose_tool_roleplay(visible) {
        return Some("prose_tool_roleplay");
    }
    if matches!(stop_reason, StopReason::MaxTokens) {
        return Some("max_tokens_truncated");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_symbol_resolution_maps_verify_milestone_to_execute_verify_milestone() {
        let observed: BTreeSet<String> = [
            "OracleWarrantProof",
            "execute_verify_milestone",
            "verify_milestone_tool_spec",
            "mint_oracle_warrant",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let exact = resolve_observed_symbol_matches("OracleWarrantProof", &observed, 2);
        assert_eq!(exact, vec![String::from("OracleWarrantProof")]);

        let fuzzy = resolve_observed_symbol_matches("verify_milestone", &observed, 2);
        assert_eq!(
            fuzzy,
            vec![
                String::from("execute_verify_milestone"),
                String::from("verify_milestone_tool_spec"),
            ]
        );
    }

    #[test]
    fn output_integrity_guard_catches_xml_leaks_roleplay_and_truncation() {
        assert_eq!(
            detect_output_integrity_fault(
                "<tool_call><function=verify_probe></tool_call>",
                &StopReason::EndTurn,
                false
            ),
            Some("leaked_tool_call_markup")
        );
        assert_eq!(
            detect_output_integrity_fault(
                "`read_batch`\nfiles = [\"hexcore:crates/hexcore-kernel/src/agenda.rs\"]",
                &StopReason::EndTurn,
                true
            ),
            Some("prose_tool_roleplay")
        );
        assert_eq!(
            detect_output_integrity_fault(
                "A complete sentence that got cut off",
                &StopReason::MaxTokens,
                true
            ),
            Some("max_tokens_truncated")
        );
        assert_eq!(
            detect_output_integrity_fault(
                "### (a) Verified\n`OracleWarrantProof` requires `mint_oracle_warrant`.",
                &StopReason::EndTurn,
                true
            ),
            None
        );
    }

    #[test]
    fn grounded_report_schema_parse_verify_and_render_roundtrip() {
        let raw = r#"{
            "claims": [
                {
                    "topic": "Gettier warrant",
                    "statement": "OracleWarrantProof is zero-sized and minted only by mint_oracle_warrant.",
                    "cited_files": ["hexcore:crates/hexcore-kernel/src/epistemic.rs"],
                    "cited_symbols": ["OracleWarrantProof", "mint_oracle_warrant"],
                    "epistemic_status": "verified"
                },
                {
                    "topic": "Unobserved helper",
                    "statement": "Not present in the verified files.",
                    "cited_files": [],
                    "cited_symbols": [],
                    "epistemic_status": "unknown"
                }
            ],
            "gaps": ["None observed in read excerpts."],
            "next_checks": ["Run Kani harness on mint_oracle_warrant."]
        }"#;
        let report = parse_grounded_report(raw).expect("valid GroundedReport JSON");
        let reads: BTreeSet<String> = ["hexcore:crates/hexcore-kernel/src/epistemic.rs"]
            .into_iter()
            .map(String::from)
            .collect();
        let obs: BTreeSet<String> = ["OracleWarrantProof", "mint_oracle_warrant"]
            .into_iter()
            .map(String::from)
            .collect();
        assert!(verify_grounded_report(&report, &reads, &obs, "hexcore").is_empty());

        let md = render_grounded_report_markdown(&report, "hexcore");
        assert!(md.contains("`hexcore:crates/hexcore-kernel/src/epistemic.rs`"));
        assert!(md.contains("`OracleWarrantProof`"));
        assert!(md.contains("unknown — not observed in verified evidence"));
    }

    #[test]
    fn grounded_report_verifier_flags_ungrounded_symbols_and_uncited_verified_claims() {
        let raw = r#"{
            "claims": [
                {
                    "topic": "Fabrication",
                    "statement": "Calls fake_entropy_score.",
                    "cited_files": ["hexcore:crates/hexcore-kernel/src/epistemic.rs"],
                    "cited_symbols": ["fake_entropy_score"],
                    "epistemic_status": "verified"
                },
                {
                    "topic": "Uncited claim",
                    "statement": "Asserts without citations.",
                    "cited_files": [],
                    "cited_symbols": [],
                    "epistemic_status": "observed"
                }
            ],
            "gaps": [],
            "next_checks": []
        }"#;
        let report = parse_grounded_report(raw).expect("parse");
        let reads: BTreeSet<String> = ["hexcore:crates/hexcore-kernel/src/epistemic.rs"]
            .into_iter()
            .map(String::from)
            .collect();
        let obs: BTreeSet<String> = ["OracleWarrantProof"]
            .into_iter()
            .map(String::from)
            .collect();
        let violations = verify_grounded_report(&report, &reads, &obs, "hexcore");
        assert_eq!(violations.len(), 2);
        assert!(violations[0].contains("fake_entropy_score"));
        assert!(violations[1].contains("zero file or symbol citations"));
    }
}
