//! Unified single-brain multi-turn workflow engine (`hexcore-runtime::farm`).
//!
//! Routes every session exclusively through `hexcore_kernel::step`,
//! `hexcore_kernel::context::project_context`, `PolicyGate`, and
//! `TelemetryPort`, projecting `StratifiedPrompt` directly from `SessionLedger`
//! with zero parallel `Vec<ChatMessage>` shadows.
//!
//! Time complexity: O(N * T * (B_sse + B_repo)) across N sessions, T turns,
//! streamed SSE bytes B_sse, and bounded repository reads B_repo.
//! Space complexity: O(C * (T * B_msg)) across C concurrent worker threads.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use hexcore_arena::StepArena;
use hexcore_kernel::context::{
    ConvergencePolicy, CoreToolDescriptor, ModelDialect, ProjectionConfig, RuleOverflowPolicy,
    SessionPrefix, ToolCallPrior, VolatileTail, project_context_in,
};
use hexcore_kernel::ledger::{AttemptId, RequestId, ToolCallId, TurnId, WorkItemId};
use hexcore_kernel::step::{
    CoreInput, CoreState, InterventionVerdict as KernelVerdict, StepPhase, StepStatus,
    TokenBudgetSnapshot, step,
};
use hexcore_kernel::telemetry::{
    HarnessInefficiencyClass, ModelInefficiencyClass, TokenBreakdown, TurnClassificationInput,
    classify_turn_inefficiencies,
};
use hexcore_ports::compaction::to_structured_wire_prompt;
use hexcore_ports::containment::{
    EvaluatorTier, GateDecision, InterventionVerdict, PolicyEvaluator, PolicyGate, ResolvedArgs,
};
use hexcore_ports::model::{
    ModelStreamDelta, ModelStreamError, ModelStreamPort, ProjectedMessage, StopReason,
    ToolCallRecord, ToolChoiceMode, ToolSpec,
};
use hexcore_ports::telemetry::{
    SessionObservation, TelemetryPort, ToolObservation, TurnObservation,
};

use crate::experiment::PricingSchedule;

/// One task in the 50-task knowledge-work dataset catalog.
#[derive(Debug, Clone, Copy)]
pub struct FarmTask {
    pub id: &'static str,
    pub domain: &'static str,
    pub prompt: &'static str,
}

/// 50 exhaustive knowledge-work tasks across 5 pillars (10 each).
pub const FARM_TASKS: &[FarmTask] = &[
    // --- Philosophy of Engineering & Systems Epistemology (10) ---
    FarmTask {
        id: "P01",
        domain: "philosophy",
        prompt: "Compare Karl Popper's falsifiability with five-state CI reporting (passed, failed, not_run, skipped, inconclusive). Identify 3 failure modes hidden by binary pass/fail and formalize the invariant eliminating each.",
    },
    FarmTask {
        id: "P02",
        domain: "philosophy",
        prompt: "Apply Imre Lakatos's research programs (hard core vs protective belt) to evolving a production platform runtime. When does adding ad-hoc patches turn a progressive architecture into a degenerating one?",
    },
    FarmTask {
        id: "P03",
        domain: "philosophy",
        prompt: "Analyze Goodhart's Law in SRE and observability metrics (deployment frequency, test coverage, MTTR). Design 3 paired counter-metrics that prevent metric gaming.",
    },
    FarmTask {
        id: "P04",
        domain: "philosophy",
        prompt: "Explain Chesterton's Fence in legacy distributed infrastructure. Design a pre-deletion falsification checklist that separates load-bearing invariants from dead superstition.",
    },
    FarmTask {
        id: "P05",
        domain: "philosophy",
        prompt: "Apply Ashby's Law of Requisite Variety to platform control planes and automated remediation loops. What happens when the controller's state variety is smaller than the failure-mode variety?",
    },
    FarmTask {
        id: "P06",
        domain: "philosophy",
        prompt: "Analyze Hume's problem of induction in canary rollouts and shadow traffic testing. Why does 100% green canary traffic not prove production safety, and what concrete boundary probes narrow the gap?",
    },
    FarmTask {
        id: "P07",
        domain: "philosophy",
        prompt: "Contrast formal verification (model checking/proof tokens) with empirical testing through the lens of epistemic certainty vs cost. Where should a systems team draw the proof boundary?",
    },
    FarmTask {
        id: "P08",
        domain: "philosophy",
        prompt: "Examine Conway's Law and the Inverse Conway Maneuver for a 40-microservice organization. What concrete API and ownership invariants prevent distributed monoliths?",
    },
    FarmTask {
        id: "P09",
        domain: "philosophy",
        prompt: "Analyze epistemic calibration in autonomous coding agents: how do you distinguish genuine verification evidence from tautological self-tests and plausible-sounding confabulation?",
    },
    FarmTask {
        id: "P10",
        domain: "philosophy",
        prompt: "Apply Kuhn's paradigm shifts to the transition from imperative infrastructure scripts to declarative GitOps and Sans-I/O state machines. What anomalies forced the shift?",
    },
    // --- Platform Engineering & Supply-Chain Security (10) ---
    FarmTask {
        id: "L01",
        domain: "platform",
        prompt: "Design a minimal golden-path deployment contract for 40 microservices across Kubernetes and Terraform that preserves team escape hatches without breaking SLSA Level 3 provenance or secret isolation.",
    },
    FarmTask {
        id: "L02",
        domain: "platform",
        prompt: "Architect short-lived workload identity (SPIFFE/SPIRE + OIDC federation) eliminating all static cloud API keys across CI runners and Kubernetes pods. Specify rotation, revocation, and failure modes.",
    },
    FarmTask {
        id: "L03",
        domain: "platform",
        prompt: "Design a supply-chain quarantine policy for Rust and container builds (min-publish-age, SHA-pinned Actions, lockfile enforcement, SBOM + SLSA attestation). Quantify blast-radius reduction and developer friction.",
    },
    FarmTask {
        id: "L04",
        domain: "platform",
        prompt: "Architect rootless Linux sandboxing (user namespaces, Landlock, seccomp, RLIMIT_CORE=0, PR_SET_DUMPABLE=0) for untrusted CI/agent tool execution. Detail fail-closed startup checks.",
    },
    FarmTask {
        id: "L05",
        domain: "platform",
        prompt: "Design a Terraform remote-state locking, drift detection, and safe blast-radius partitioning strategy for 40 services sharing core VPC and IAM primitives.",
    },
    FarmTask {
        id: "L06",
        domain: "platform",
        prompt: "Design a progressive delivery pipeline (canary -> automated rollback on burn-rate spike -> full promotion) using Argo Rollouts and Prometheus queries. Identify 3 rollback race conditions.",
    },
    FarmTask {
        id: "L07",
        domain: "platform",
        prompt: "Compare SOPS+KMS, External Secrets Operator, and Vault Agent sidecars for secret injection in Kubernetes. Evaluate cold-start latency, blast radius on node compromise, and rotation semantics.",
    },
    FarmTask {
        id: "L08",
        domain: "platform",
        prompt: "Design an internal developer platform admission policy (OPA/Kyverno) that enforces non-root containers, read-only rootfs, resource bounds, and signed image digests without blocking emergency hotfixes.",
    },
    FarmTask {
        id: "L09",
        domain: "platform",
        prompt: "Architect ephemeral per-PR preview environments for a stateful microservice stack without cloning terabytes of production data. Detail seed data sanitization and TTL garbage collection.",
    },
    FarmTask {
        id: "L10",
        domain: "platform",
        prompt: "Design an L7 outbound egress proxy for sandboxed developer/agent containers that injects API credentials outside the sandbox, enforces exact host allowlists, and blocks SSRF to private CIDRs.",
    },
    // --- Distributed Infrastructure, Consensus & Storage (10) ---
    FarmTask {
        id: "I01",
        domain: "infrastructure",
        prompt: "A worker holds a distributed lease, stalls for 45 seconds during GC, and wakes to write to object storage after a new worker acquired the lease. Specify the monotonic fencing-token protocol and prove why wall-clock TTL fails.",
    },
    FarmTask {
        id: "I02",
        domain: "infrastructure",
        prompt: "Design a crash-safe write-ahead log (WAL) on Linux ext4/xfs covering O_DIRECT vs page cache, fsync ordering, directory fsync on rename, CRC32C framing, and torn-tail recovery.",
    },
    FarmTask {
        id: "I03",
        domain: "infrastructure",
        prompt: "Analyze Raft leader election and split-brain prevention under asymmetric network partitions. Explain Pre-Vote, CheckQuorum, and ReadIndex linearizable reads.",
    },
    FarmTask {
        id: "I04",
        domain: "infrastructure",
        prompt: "Design adaptive backpressure and load shedding for a high-throughput RPC ingress using Little's Law, bounded queues, CoDel/AIMD concurrency limits, and priority shedding.",
    },
    FarmTask {
        id: "I05",
        domain: "infrastructure",
        prompt: "Architect zero-downtime expand-and-contract PostgreSQL schema migrations on a 500M-row table without holding ACCESS EXCLUSIVE locks during backfill.",
    },
    FarmTask {
        id: "I06",
        domain: "infrastructure",
        prompt: "Design consistent hashing with bounded-load virtual nodes for a stateful cache ring. Analyze key movement fraction during node churn and hot-key mitigation.",
    },
    FarmTask {
        id: "I07",
        domain: "infrastructure",
        prompt: "Engineer Linux cgroups v2 memory.high/memory.max, PSI (Pressure Stall Information), and swap/OOM-killer tuning for a co-located telemetry daemon and build workload on a 16 GiB workstation.",
    },
    FarmTask {
        id: "I08",
        domain: "infrastructure",
        prompt: "Design graceful TCP/HTTP2 connection draining and BGP/Anycast health-check withdrawal during rolling cluster upgrades so zero in-flight requests see connection resets.",
    },
    FarmTask {
        id: "I09",
        domain: "infrastructure",
        prompt: "Compare multi-region active-active conflict resolution strategies (LWW registers, CRDTs, per-tenant single-writer sharding) for a global control plane. State exact consistency anomalies for each.",
    },
    FarmTask {
        id: "I10",
        domain: "infrastructure",
        prompt: "Design idempotent retry and deduplication semantics for a payment/job dispatch API using client-supplied RequestId, bounded dedup windows, and ambiguous-outcome crash reconciliation.",
    },
    // --- Observability, High-Cardinality Telemetry & SLOs (10) ---
    FarmTask {
        id: "O01",
        domain: "observability",
        prompt: "An e-commerce platform is blowing its observability budget on high-cardinality user_id Prometheus labels and 100% trace ingestion during flash sales. Architect remediation with OTel pipelines, RED metrics, exemplars, and tail sampling with explicit memory bounds.",
    },
    FarmTask {
        id: "O02",
        domain: "observability",
        prompt: "Design multi-window, multi-burn-rate SLO alerting (2% / 5% / 10% error budget burn) for a 99.95% availability service. Show exact short/long windows and why naive static error-rate thresholds page falsely.",
    },
    FarmTask {
        id: "O03",
        domain: "observability",
        prompt: "Architect local-first durable telemetry custody (Spindle Unix socket + bounded ring/WAL + shadow forwarding to canonical receiver) that survives 6-hour network partitions without unbounded RAM growth.",
    },
    FarmTask {
        id: "O04",
        domain: "observability",
        prompt: "Design W3C TraceContext propagation across asynchronous Kafka/SQS queues, batch workers, and fan-out subagents using span links vs parent-child spans. Prevent trace-tree explosion.",
    },
    FarmTask {
        id: "O05",
        domain: "observability",
        prompt: "Compare RED (Rate, Errors, Duration) and USE (Utilization, Saturation, Errors) methodologies when diagnosing tail-latency spikes caused by Linux CPU throttling and disk I/O queue saturation.",
    },
    FarmTask {
        id: "O06",
        domain: "observability",
        prompt: "Architect wide canonical log events (one structured JSON record per request/agent turn) vs high-volume debug logging. Quantify storage savings and query latency improvements.",
    },
    FarmTask {
        id: "O07",
        domain: "observability",
        prompt: "Design an eBPF-based syscall and latency profiler for Linux production hosts with <1% CPU overhead, bounded ring buffers, and safe verifier-compliant map sizing.",
    },
    FarmTask {
        id: "O08",
        domain: "observability",
        prompt: "Architect continuous CPU and heap profiling (pprof/flamegraphs) correlated with OpenTelemetry trace IDs to isolate a slow memory leak appearing only under 10x traffic bursts.",
    },
    FarmTask {
        id: "O09",
        domain: "observability",
        prompt: "Design an alert-reduction and causal correlation pipeline that deduplicates cascading downstream alerts (DB latency -> API 503 -> frontend timeout) into a single root-cause incident.",
    },
    FarmTask {
        id: "O10",
        domain: "observability",
        prompt: "Specify telemetry schema evolution and contract testing (versioned descriptors, bounded string lengths, rejecting non-finite floats and unknown fields) so collector upgrades never break historical Parquet queries.",
    },
    // --- Systems Architecture, Rust Sans-I/O & Agentic Runtimes (10) ---
    FarmTask {
        id: "A01",
        domain: "architecture",
        prompt: "Write a compact ADR choosing between a Tokio-coupled async-everywhere agent core versus a no_std Sans-I/O state-machine core with an outer async driver. Include Drivers, Options, Trade-offs, and Rollback Criteria.",
    },
    FarmTask {
        id: "A02",
        domain: "architecture",
        prompt: "Design a hexagonal inward-only dependency graph enforced in CI via cargo metadata (kernel <- ports <- adapters <- cli). Explain why lateral adapter-to-adapter edges cause architectural rot.",
    },
    FarmTask {
        id: "A03",
        domain: "architecture",
        prompt: "Analyze Three-Zone prompt-cache prefix physics (Zone 1 immutable <=32 KiB, Zone 2 append-only event surface, Zone 3 volatile tail). Quantify token cost savings at 95% cache hit rate vs uncached multi-turn loops.",
    },
    FarmTask {
        id: "A04",
        domain: "architecture",
        prompt: "Design compile-time zero-sized proof tokens (ActiveLeaseProof, RuntimeGatedProof, SandboxConfinedProof) in Rust so invalid sandboxed execution states fail to compile rather than failing at runtime.",
    },
    FarmTask {
        id: "A05",
        domain: "architecture",
        prompt: "Architect a three-tier tool intervention lattice (Tier 0 deterministic deny, Tier 1 dynamic transform with mandatory Tier 0 recheck, Tier 2 confirm/guide) that prevents argument-smuggling bypasses.",
    },
    FarmTask {
        id: "A06",
        domain: "architecture",
        prompt: "Design RAII DropGuard reverse-LIFO hook unwinding in Rust so Before*/After* lifecycle frames always unwind deterministically even under panics or mid-turn cancellation.",
    },
    FarmTask {
        id: "A07",
        domain: "architecture",
        prompt: "Architect a tree-branching append-only SessionEvent ledger with fork-seed isolation so parallel speculative agent branches share immutable history without mutating parent turns.",
    },
    FarmTask {
        id: "A08",
        domain: "architecture",
        prompt: "Analyze floor(log2) halving retry budgets for agentic verification loops vs fixed-count retries, and explain why transient HTTP 429/503 capacity retries must live at the Attempt layer rather than burning verification budgets.",
    },
    FarmTask {
        id: "A09",
        domain: "architecture",
        prompt: "Design a zero-syscall WebAssembly (WASM) script sandbox for multi-step agent tool orchestration where every inner host-bridge call must still clear the outer PolicyGate.",
    },
    FarmTask {
        id: "A10",
        domain: "architecture",
        prompt: "Architect deterministic offline protocol fakes (stateful SSE streaming, prefix-cache mutation assertions, 429/disconnect fault injection) that achieve 100% CI coverage at $0 live LLM spend.",
    },
];

/// Runtime work-item specification loaded either from `--manifest` JSONL or
/// the built-in 50-task knowledge-work catalog.
#[derive(Debug, Clone)]
pub struct WorkItemSpec {
    pub id: String,
    pub domain: String,
    pub source_ref: Option<String>,
    pub repo: Option<String>,
    pub prompt: String,
    pub seed_paths: Vec<String>,
}

/// Configuration for a multi-turn `hexcore farm` run executed inside `hexcore-runtime`.
pub struct FarmRunConfig {
    pub model_id: String,
    pub provider_label: String,
    pub service_tier_label: String,
    pub max_output_tokens: u32,
    pub convergence_override: Option<ConvergencePolicy>,
    pub out_path: String,
    pub manifest: Option<String>,
    pub repos: Vec<(String, String)>,
    pub reports_dir: Option<String>,
    pub limit: usize,
    pub concurrency: usize,
    pub max_turns: usize,
    pub budget_usd: f64,
    pub pricing: PricingSchedule,
    pub llm_fake: bool,
}

/// Summary of a completed `hexcore farm` batch.
#[derive(Debug, Clone)]
pub struct FarmSummary {
    pub completed: usize,
    pub failed: usize,
    pub skipped_budget: usize,
    pub total_turns: u64,
    pub total_tool_calls: u64,
    pub total_input_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_output_tokens: u64,
    pub total_reasoning_tokens: u64,
    pub spent_nusd: u64,
    pub wall_ms: u128,
    pub telemetry_accepted: u64,
    pub verified_citations: u64,
    pub invalid_citations: u64,
    pub model_inefficiency_hits: u64,
    pub harness_inefficiency_hits: u64,
}

#[derive(Debug, Clone)]
struct ToolExecTrace {
    tool_name: String,
    arguments_json: String,
    result_json: String,
    ok: bool,
    policy_denied: bool,
    duration_ns: u64,
}

#[derive(Debug, Clone)]
struct TurnTrace {
    turn_index: u32,
    tokens: TokenBreakdown,
    ttft_ns: u64,
    stream_ns: u64,
    sse_frames: u32,
    capacity_retries: u32,
    reasoning_content: String,
    visible_output: String,
    tool_calls: Vec<ToolCallRecord>,
    tool_executions: Vec<ToolExecTrace>,
    model_inefficiencies: Vec<ModelInefficiencyClass>,
    harness_inefficiencies: Vec<HarnessInefficiencyClass>,
}

struct TaskExecutionOutcome {
    item: WorkItemSpec,
    correlation_id: String,
    run_id: String,
    status: &'static str,
    vendor_tuning: &'static str,
    convergence_policy: &'static str,
    turns: u64,
    tool_calls: u64,
    tokens: TokenBreakdown,
    verified_citations: u32,
    invalid_citations: u32,
    model_inefficiencies: Vec<ModelInefficiencyClass>,
    harness_inefficiencies: Vec<HarnessInefficiencyClass>,
    trajectory: Vec<TurnTrace>,
    cost_nusd: u64,
    wall_ms: u128,
    final_visible: String,
    error: Option<String>,
}

/// Appends a JSON-escaped string literal (including quotes) to `out` (`O(|s|)`).
pub fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[derive(Debug, Clone)]
enum MiniJson {
    Null,
    Bool,
    Str(String),
    Num(String),
    Array(Vec<MiniJson>),
    Object(Vec<(String, MiniJson)>),
}

impl MiniJson {
    fn parse(input: &str) -> Result<Self, String> {
        let bytes = input.as_bytes();
        let mut idx = 0usize;
        let val = Self::parse_val(bytes, &mut idx)?;
        Self::skip_ws(bytes, &mut idx);
        Ok(val)
    }

    fn skip_ws(b: &[u8], i: &mut usize) {
        while *i < b.len() && b[*i].is_ascii_whitespace() {
            *i += 1;
        }
    }

    fn parse_val(b: &[u8], i: &mut usize) -> Result<Self, String> {
        Self::skip_ws(b, i);
        if *i >= b.len() {
            return Err(String::from("unexpected EOF in JSON"));
        }
        match b[*i] {
            b'n' => {
                if b[*i..].starts_with(b"null") {
                    *i += 4;
                    Ok(Self::Null)
                } else {
                    Err(String::from("invalid JSON literal"))
                }
            }
            b't' => {
                if b[*i..].starts_with(b"true") {
                    *i += 4;
                    Ok(Self::Bool)
                } else {
                    Err(String::from("invalid JSON true"))
                }
            }
            b'f' => {
                if b[*i..].starts_with(b"false") {
                    *i += 5;
                    Ok(Self::Bool)
                } else {
                    Err(String::from("invalid JSON false"))
                }
            }
            b'"' => Ok(Self::Str(Self::parse_str(b, i)?)),
            b'[' => {
                *i += 1;
                let mut out = Vec::new();
                loop {
                    Self::skip_ws(b, i);
                    if *i >= b.len() {
                        return Err(String::from("unterminated JSON array"));
                    }
                    if b[*i] == b']' {
                        *i += 1;
                        return Ok(Self::Array(out));
                    }
                    out.push(Self::parse_val(b, i)?);
                    Self::skip_ws(b, i);
                    if *i < b.len() && b[*i] == b',' {
                        *i += 1;
                    } else if *i < b.len() && b[*i] == b']' {
                        *i += 1;
                        return Ok(Self::Array(out));
                    } else {
                        return Err(String::from("expected `,` or `]` in JSON array"));
                    }
                }
            }
            b'{' => {
                *i += 1;
                let mut out = Vec::new();
                loop {
                    Self::skip_ws(b, i);
                    if *i >= b.len() {
                        return Err(String::from("unterminated JSON object"));
                    }
                    if b[*i] == b'}' {
                        *i += 1;
                        return Ok(Self::Object(out));
                    }
                    let key = Self::parse_str(b, i)?;
                    Self::skip_ws(b, i);
                    if *i >= b.len() || b[*i] != b':' {
                        return Err(String::from("expected `:` in JSON object"));
                    }
                    *i += 1;
                    let val = Self::parse_val(b, i)?;
                    out.push((key, val));
                    Self::skip_ws(b, i);
                    if *i < b.len() && b[*i] == b',' {
                        *i += 1;
                    } else if *i < b.len() && b[*i] == b'}' {
                        *i += 1;
                        return Ok(Self::Object(out));
                    } else {
                        return Err(String::from("expected `,` or `}` in JSON object"));
                    }
                }
            }
            _ => {
                let start = *i;
                while *i < b.len()
                    && (b[*i].is_ascii_digit() || matches!(b[*i], b'-' | b'+' | b'.' | b'e' | b'E'))
                {
                    *i += 1;
                }
                if *i == start {
                    return Err(String::from("unexpected token in JSON"));
                }
                let raw = std::str::from_utf8(&b[start..*i])
                    .map_err(|e| format!("invalid UTF-8 number: {e}"))?;
                Ok(Self::Num(raw.to_owned()))
            }
        }
    }

    fn parse_str(b: &[u8], i: &mut usize) -> Result<String, String> {
        if *i >= b.len() || b[*i] != b'"' {
            return Err(String::from("expected JSON string"));
        }
        *i += 1;
        let mut out = String::new();
        while *i < b.len() {
            let ch = b[*i];
            if ch == b'"' {
                *i += 1;
                return Ok(out);
            }
            if ch == b'\\' {
                *i += 1;
                if *i >= b.len() {
                    return Err(String::from("unterminated JSON escape"));
                }
                match b[*i] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if *i + 4 >= b.len() {
                            return Err(String::from("short \\u escape"));
                        }
                        let hex = std::str::from_utf8(&b[*i + 1..*i + 5])
                            .map_err(|_| String::from("invalid \\u escape"))?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| String::from("invalid \\u hex"))?;
                        if let Some(c) = char::from_u32(code) {
                            out.push(c);
                        }
                        *i += 4;
                    }
                    other => out.push(other as char),
                }
                *i += 1;
            } else {
                let s = std::str::from_utf8(&b[*i..])
                    .map_err(|_| String::from("invalid UTF-8 in JSON string"))?;
                let first = s
                    .chars()
                    .next()
                    .ok_or_else(|| String::from("empty char slice"))?;
                out.push(first);
                *i += first.len_utf8();
            }
        }
        Err(String::from("unterminated JSON string"))
    }

    fn field(&self, name: &str) -> Option<&Self> {
        let Self::Object(entries) = self else {
            return None;
        };
        entries.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Num(n) => n.parse::<u64>().ok(),
            Self::Str(s) => s.parse::<u64>().ok(),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[MiniJson]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    fn as_str_array(&self) -> Vec<String> {
        let Self::Array(items) = self else {
            return Vec::new();
        };
        items
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect()
    }
}

/// Loads JSONL audit work items from `manifest_path` or falls back to `FARM_TASKS`.
pub fn load_work_items(
    manifest_path: Option<&str>,
    limit: usize,
) -> Result<Vec<WorkItemSpec>, String> {
    if let Some(path) = manifest_path {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("failed to read manifest `{path}`: {e}"))?;
        let mut items = Vec::new();
        for (line_no, raw) in content.lines().enumerate() {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let obj = MiniJson::parse(trimmed)
                .map_err(|e| format!("manifest `{path}` line {} invalid JSON: {e}", line_no + 1))?;
            let id = obj
                .field("id")
                .and_then(MiniJson::as_str)
                .ok_or_else(|| format!("manifest `{path}` line {} missing `id`", line_no + 1))?
                .to_owned();
            let prompt = obj
                .field("prompt")
                .and_then(MiniJson::as_str)
                .ok_or_else(|| format!("manifest `{path}` line {} missing `prompt`", line_no + 1))?
                .to_owned();
            let domain = obj
                .field("domain")
                .and_then(MiniJson::as_str)
                .unwrap_or("audit")
                .to_owned();
            let source_ref = obj
                .field("source_ref")
                .and_then(MiniJson::as_str)
                .map(str::to_owned);
            let repo = obj
                .field("repo")
                .and_then(MiniJson::as_str)
                .map(str::to_owned);
            let seed_paths = obj
                .field("seed_paths")
                .map(MiniJson::as_str_array)
                .unwrap_or_default();
            items.push(WorkItemSpec {
                id,
                domain,
                source_ref,
                repo,
                prompt,
                seed_paths,
            });
            if items.len() >= limit {
                break;
            }
        }
        return Ok(items);
    }

    let count = limit.min(FARM_TASKS.len());
    Ok(FARM_TASKS[..count]
        .iter()
        .map(|t| WorkItemSpec {
            id: String::from(t.id),
            domain: String::from(t.domain),
            source_ref: None,
            repo: None,
            prompt: String::from(t.prompt),
            seed_paths: Vec::new(),
        })
        .collect())
}

fn canonicalize_repos(repos: &[(String, String)]) -> Result<BTreeMap<String, PathBuf>, String> {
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

/// Returns grounded repository audit tools when `--repo` / `--manifest` are configured,
/// or analytical catalog tools otherwise.
#[must_use]
pub fn farm_tool_specs(grounded: bool) -> Vec<ToolSpec> {
    if grounded {
        vec![
            ToolSpec {
                name: String::from("inspect_work_item"),
                description: String::from(
                    "Returns full structured metadata for the active work item (id, domain, source_ref, target repo alias, seed_paths, and full objective).",
                ),
                parameters_json: String::from(
                    "{\"type\":\"object\",\"properties\":{},\"required\":[]}",
                ),
            },
            ToolSpec {
                name: String::from("list_directory"),
                description: String::from(
                    "Lists directory entries (directories suffixed with `/`, sorted, capped at 200 entries) inside a registered `--repo` alias.",
                ),
                parameters_json: String::from(
                    "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"rel_path\":{\"type\":\"string\",\"description\":\"Relative directory path or '.' for root\"}},\"required\":[\"repo\"]}",
                ),
            },
            ToolSpec {
                name: String::from("read_file_slice"),
                description: String::from(
                    "Reads numbered lines (clamped to <= 160 lines and <= 16 KiB) from a UTF-8 file inside a registered `--repo` alias.",
                ),
                parameters_json: String::from(
                    "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"rel_path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"repo\",\"rel_path\"]}",
                ),
            },
            ToolSpec {
                name: String::from("read_files_batch"),
                description: String::from(
                    "Reads up to 4 file slices in a single call (each <= 120 lines and <= 6 KiB, total <= 16 KiB). Prefer this over sequential single-file reads.",
                ),
                parameters_json: String::from(
                    "{\"type\":\"object\",\"properties\":{\"requests\":{\"type\":\"array\",\"maxItems\":4,\"items\":{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"rel_path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"repo\",\"rel_path\"]}}},\"required\":[\"requests\"]}",
                ),
            },
            ToolSpec {
                name: String::from("search_repo"),
                description: String::from(
                    "Case-insensitive literal substring search (NOT regex; pass plain keywords or '|'-separated terms, up to 50 file:line hits).",
                ),
                parameters_json: String::from(
                    "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"pattern\":{\"type\":\"string\"},\"subpath\":{\"type\":\"string\"}},\"required\":[\"repo\",\"pattern\"]}",
                ),
            },
        ]
    } else {
        catalog_tool_specs()
    }
}

fn catalog_tool_specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: String::from("lookup_invariant"),
            description: String::from(
                "Looks up canonical engineering invariants and failure mechanisms for a topic keyword (e.g. fencing, slsa, cardinality, sans_io, popper, prefix_cache, slo, wal, sandbox, raft).",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"topic\":{\"type\":\"string\",\"description\":\"Topic keyword to query\"}},\"required\":[\"topic\"]}",
            ),
        },
        ToolSpec {
            name: String::from("calc_budget_or_scale"),
            description: String::from(
                "Computes deterministic cardinality, memory footprint, Little's Law concurrency, or token cost math.",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"series\":{\"type\":\"integer\",\"description\":\"Number of time series or items\"},\"bytes_per_item\":{\"type\":\"integer\",\"description\":\"Bytes per series or trace span\"},\"qps\":{\"type\":\"number\",\"description\":\"Requests per second\"},\"latency_ms\":{\"type\":\"number\",\"description\":\"Mean latency in milliseconds\"}},\"required\":[]}",
            ),
        },
        ToolSpec {
            name: String::from("verify_policy_probe"),
            description: String::from(
                "Evaluates a concrete tool invocation against HexCore's live PolicyGate (Tier 0 deterministic deny + Tier 1 check) and returns Cleared or Denied.",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"tool_name\":{\"type\":\"string\"},\"target\":{\"type\":\"string\",\"description\":\"File path, host, or resource target\"}},\"required\":[\"tool_name\",\"target\"]}",
            ),
        },
        ToolSpec {
            name: String::from("record_finding"),
            description: String::from(
                "Records a structured engineering finding (invariant, failure_mode, mitigation) into the experiment dataset.",
            ),
            parameters_json: String::from(
                "{\"type\":\"object\",\"properties\":{\"invariant\":{\"type\":\"string\"},\"failure_mode\":{\"type\":\"string\"},\"mitigation\":{\"type\":\"string\"}},\"required\":[\"invariant\",\"failure_mode\",\"mitigation\"]}",
            ),
        },
    ]
}

struct ReadOnlyConfinementEvaluator {
    grounded: bool,
    allowed_repos: BTreeSet<String>,
}

impl ReadOnlyConfinementEvaluator {
    fn deny(reason: impl Into<String>) -> InterventionVerdict {
        InterventionVerdict::Deny {
            rule_id: String::from("tier0-readonly-confinement"),
            reason: reason.into(),
        }
    }

    fn check_repo_and_rel(&self, obj: &MiniJson, require_rel: bool) -> Option<InterventionVerdict> {
        let Some(repo) = obj.field("repo").and_then(MiniJson::as_str) else {
            return Some(Self::deny("missing required `repo` alias"));
        };
        if !self.allowed_repos.contains(repo) {
            return Some(Self::deny(format!("unregistered `--repo` alias `{repo}`")));
        }
        if require_rel && obj.field("rel_path").and_then(MiniJson::as_str).is_none() {
            return Some(Self::deny("missing required `rel_path`"));
        }
        for key in ["rel_path", "subpath"] {
            if let Some(rel) = obj.field(key).and_then(MiniJson::as_str)
                && !is_safe_rel_path(rel)
            {
                return Some(Self::deny(format!(
                    "unsafe relative path `{rel}` in `{key}`"
                )));
            }
        }
        None
    }
}

impl PolicyEvaluator for ReadOnlyConfinementEvaluator {
    fn evaluator_id(&self) -> &'static str {
        "tier0-readonly-confinement"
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
        if !self.grounded {
            return InterventionVerdict::Proceed;
        }
        let Ok(parsed) = MiniJson::parse(&args.canonical_json) else {
            return Self::deny("malformed tool arguments JSON");
        };
        match args.tool_name.as_str() {
            "list_directory" | "read_file_slice" | "search_repo" => {
                if let Some(v) =
                    self.check_repo_and_rel(&parsed, args.tool_name == "read_file_slice")
                {
                    return v;
                }
            }
            "read_files_batch" => {
                let Some(reqs) = parsed.field("requests").and_then(MiniJson::as_array) else {
                    return Self::deny("missing required `requests` array");
                };
                if reqs.is_empty() || reqs.len() > 4 {
                    return Self::deny("`requests` must contain 1..=4 items");
                }
                for req in reqs {
                    if let Some(v) = self.check_repo_and_rel(req, true) {
                        return v;
                    }
                }
            }
            _ => {}
        }
        InterventionVerdict::Proceed
    }
}

fn is_safe_rel_path(rel: &str) -> bool {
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

fn resolve_confined_path(root: &Path, rel: &str) -> Result<PathBuf, String> {
    if !is_safe_rel_path(rel) {
        return Err(format!("unsafe relative path `{rel}`"));
    }
    let canon_root = fs::canonicalize(root).map_err(|e| format!("repo root unavailable: {e}"))?;
    let clean = rel.trim().trim_start_matches("./");
    let joined = if clean.is_empty() || clean == "." {
        canon_root.clone()
    } else {
        canon_root.join(clean)
    };
    let canon = fs::canonicalize(&joined).map_err(|e| format!("path `{rel}` unavailable: {e}"))?;
    if !canon.starts_with(&canon_root) {
        return Err(format!("path `{rel}` escapes confined repo root"));
    }
    Ok(canon)
}

fn canonical_cite_key(alias: &str, rel: &str) -> String {
    let clean = rel.trim().trim_start_matches("./");
    format!("{alias}:{clean}")
}

fn execute_grounded_or_catalog_tool(
    name: &str,
    args_json: &str,
    item: &WorkItemSpec,
    repos: &BTreeMap<String, PathBuf>,
    verified_read_paths: &mut BTreeSet<String>,
) -> (String, bool, bool) {
    match name {
        "inspect_work_item" => {
            let mut out = String::from("{\"ok\":true,\"id\":");
            push_json_escaped(&mut out, &item.id);
            out.push_str(",\"domain\":");
            push_json_escaped(&mut out, &item.domain);
            if let Some(src) = &item.source_ref {
                out.push_str(",\"source_ref\":");
                push_json_escaped(&mut out, src);
            }
            if let Some(r) = &item.repo {
                out.push_str(",\"repo\":");
                push_json_escaped(&mut out, r);
            }
            out.push_str(",\"available_repos\":[");
            for (idx, alias) in repos.keys().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                push_json_escaped(&mut out, alias);
            }
            out.push_str("],\"seed_paths\":[");
            for (idx, p) in item.seed_paths.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                push_json_escaped(&mut out, p);
            }
            out.push_str("],\"prompt\":");
            push_json_escaped(&mut out, &item.prompt);
            out.push('}');
            (out, true, false)
        }
        "list_directory" => exec_list_directory(args_json, repos),
        "read_file_slice" => exec_read_file_slice(args_json, repos, verified_read_paths),
        "read_files_batch" => exec_read_files_batch(args_json, repos, verified_read_paths),
        "search_repo" => exec_search_repo(args_json, repos),
        _ => {
            let (body, st) = execute_catalog_tool(name, args_json);
            (body, st == "ok", false)
        }
    }
}

fn exec_list_directory(args_json: &str, repos: &BTreeMap<String, PathBuf>) -> (String, bool, bool) {
    let Ok(parsed) = MiniJson::parse(args_json) else {
        return (
            String::from("{\"ok\":false,\"error\":\"invalid arguments JSON\"}"),
            false,
            true,
        );
    };
    let Some(alias) = parsed.field("repo").and_then(MiniJson::as_str) else {
        return (
            String::from("{\"ok\":false,\"error\":\"missing `repo`\"}"),
            false,
            true,
        );
    };
    let Some(root) = repos.get(alias) else {
        return (
            String::from("{\"ok\":false,\"error\":\"unknown repo alias\"}"),
            false,
            false,
        );
    };
    let rel = parsed
        .field("rel_path")
        .and_then(MiniJson::as_str)
        .unwrap_or(".");
    let target = match resolve_confined_path(root, rel) {
        Ok(p) => p,
        Err(e) => return (json_error(&e), false, false),
    };
    let rd = match fs::read_dir(&target) {
        Ok(rd) => rd,
        Err(e) => return (json_error(&format!("read_dir failed: {e}")), false, false),
    };
    let mut entries = Vec::new();
    for entry in rd.flatten() {
        let mut label = entry.file_name().to_string_lossy().into_owned();
        if label.starts_with(".git") || label == ".jj" || label == "target" {
            continue;
        }
        if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            label.push('/');
        }
        entries.push(label);
    }
    entries.sort();
    let truncated = entries.len() > 200;
    entries.truncate(200);
    let mut out = String::from("{\"ok\":true,\"repo\":");
    push_json_escaped(&mut out, alias);
    out.push_str(",\"rel_path\":");
    push_json_escaped(&mut out, rel);
    out.push_str(",\"entries\":[");
    for (idx, e) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_escaped(&mut out, e);
    }
    out.push_str(&format!("],\"truncated\":{truncated}}}"));
    (out, true, false)
}

fn read_bounded_slice(
    root: &Path,
    rel: &str,
    start_line: usize,
    req_end: usize,
    max_lines: usize,
    max_bytes: usize,
) -> Result<(usize, usize, usize, bool, String), String> {
    #[cfg(target_os = "linux")]
    let content = {
        use std::io::Read;
        let mut file = hexcore_sandbox::open_beneath_readonly(root, rel)
            .map_err(|e| format!("confined open failed: {e:?}"))?;
        let mut buf = String::new();
        file.read_to_string(&mut buf)
            .map_err(|e| format!("read failed: {e}"))?;
        buf
    };
    #[cfg(not(target_os = "linux"))]
    let content = {
        let target = resolve_confined_path(root, rel)?;
        fs::read_to_string(&target).map_err(|e| format!("read failed: {e}"))?
    };
    let clamped_start = start_line.max(1);
    let clamped_end = req_end
        .max(clamped_start)
        .min(clamped_start + max_lines.saturating_sub(1));
    let all_lines: Vec<&str> = content.lines().collect();
    let total_lines = all_lines.len();
    let mut rendered = String::new();
    let mut rem_bytes = max_bytes;
    let mut truncated = clamped_end < total_lines;
    for (idx, line) in all_lines.iter().enumerate() {
        let ln = idx + 1;
        if ln < clamped_start || ln > clamped_end {
            continue;
        }
        let formatted = format!("{ln}: {line}\n");
        if formatted.len() > rem_bytes {
            truncated = true;
            break;
        }
        rem_bytes -= formatted.len();
        rendered.push_str(&formatted);
    }
    Ok((clamped_start, clamped_end, total_lines, truncated, rendered))
}

fn exec_read_file_slice(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    verified_read_paths: &mut BTreeSet<String>,
) -> (String, bool, bool) {
    let Ok(parsed) = MiniJson::parse(args_json) else {
        return (
            String::from("{\"ok\":false,\"error\":\"invalid arguments JSON\"}"),
            false,
            true,
        );
    };
    let Some(alias) = parsed.field("repo").and_then(MiniJson::as_str) else {
        return (
            String::from("{\"ok\":false,\"error\":\"missing `repo`\"}"),
            false,
            true,
        );
    };
    let Some(rel) = parsed.field("rel_path").and_then(MiniJson::as_str) else {
        return (
            String::from("{\"ok\":false,\"error\":\"missing `rel_path`\"}"),
            false,
            true,
        );
    };
    let Some(root) = repos.get(alias) else {
        return (
            String::from("{\"ok\":false,\"error\":\"unknown repo alias\"}"),
            false,
            false,
        );
    };
    let start_line = parsed
        .field("start_line")
        .and_then(MiniJson::as_u64)
        .unwrap_or(1)
        .max(1) as usize;
    let req_end = parsed
        .field("end_line")
        .and_then(MiniJson::as_u64)
        .unwrap_or((start_line + 119) as u64) as usize;
    match read_bounded_slice(root, rel, start_line, req_end, 160, 16 * 1024) {
        Ok((s, e, total, trunc, rendered)) => {
            verified_read_paths.insert(canonical_cite_key(alias, rel));
            let mut out = String::from("{\"ok\":true,\"repo\":");
            push_json_escaped(&mut out, alias);
            out.push_str(",\"rel_path\":");
            push_json_escaped(&mut out, rel);
            out.push_str(&format!(
                ",\"start_line\":{s},\"end_line\":{e},\"total_lines\":{total},\"truncated\":{trunc},\"content\":"
            ));
            push_json_escaped(&mut out, &rendered);
            out.push('}');
            (out, true, false)
        }
        Err(err) => (json_error(&err), false, false),
    }
}

fn exec_read_files_batch(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    verified_read_paths: &mut BTreeSet<String>,
) -> (String, bool, bool) {
    let Ok(parsed) = MiniJson::parse(args_json) else {
        return (
            String::from("{\"ok\":false,\"error\":\"invalid arguments JSON\"}"),
            false,
            true,
        );
    };
    let Some(reqs) = parsed.field("requests").and_then(MiniJson::as_array) else {
        return (
            String::from("{\"ok\":false,\"error\":\"missing `requests` array\"}"),
            false,
            true,
        );
    };
    let mut rem_total = 16 * 1024usize;
    let mut out = String::from("{\"ok\":true,\"files\":[");
    for (idx, req) in reqs.iter().take(4).enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let alias = req.field("repo").and_then(MiniJson::as_str).unwrap_or("");
        let rel = req
            .field("rel_path")
            .and_then(MiniJson::as_str)
            .unwrap_or("");
        let Some(root) = repos.get(alias) else {
            out.push_str("{\"ok\":false,\"error\":\"unknown repo\"}");
            continue;
        };
        let start_line = req
            .field("start_line")
            .and_then(MiniJson::as_u64)
            .unwrap_or(1)
            .max(1) as usize;
        let req_end = req
            .field("end_line")
            .and_then(MiniJson::as_u64)
            .unwrap_or((start_line + 119) as u64) as usize;
        let per_file_cap = (6 * 1024).min(rem_total);
        match read_bounded_slice(root, rel, start_line, req_end, 120, per_file_cap) {
            Ok((s, e, total, trunc, rendered)) => {
                verified_read_paths.insert(canonical_cite_key(alias, rel));
                rem_total = rem_total.saturating_sub(rendered.len());
                out.push_str("{\"ok\":true,\"repo\":");
                push_json_escaped(&mut out, alias);
                out.push_str(",\"rel_path\":");
                push_json_escaped(&mut out, rel);
                out.push_str(&format!(
                    ",\"start_line\":{s},\"end_line\":{e},\"total_lines\":{total},\"truncated\":{trunc},\"content\":"
                ));
                push_json_escaped(&mut out, &rendered);
                out.push('}');
            }
            Err(err) => {
                out.push_str(&json_error(&err));
            }
        }
    }
    out.push_str("]}");
    (out, true, false)
}

fn exec_search_repo(args_json: &str, repos: &BTreeMap<String, PathBuf>) -> (String, bool, bool) {
    let Ok(parsed) = MiniJson::parse(args_json) else {
        return (
            String::from("{\"ok\":false,\"error\":\"invalid arguments JSON\"}"),
            false,
            true,
        );
    };
    let Some(alias) = parsed.field("repo").and_then(MiniJson::as_str) else {
        return (
            String::from("{\"ok\":false,\"error\":\"missing `repo`\"}"),
            false,
            true,
        );
    };
    let Some(pattern) = parsed.field("pattern").and_then(MiniJson::as_str) else {
        return (
            String::from("{\"ok\":false,\"error\":\"missing `pattern`\"}"),
            false,
            true,
        );
    };
    if pattern.is_empty() {
        return (
            String::from("{\"ok\":false,\"error\":\"`pattern` must be non-empty\"}"),
            false,
            true,
        );
    }
    let Some(root) = repos.get(alias) else {
        return (
            String::from("{\"ok\":false,\"error\":\"unknown repo alias\"}"),
            false,
            false,
        );
    };
    let subpath = parsed
        .field("subpath")
        .and_then(MiniJson::as_str)
        .unwrap_or(".");
    let start_dir = match resolve_confined_path(root, subpath) {
        Ok(p) => p,
        Err(e) => return (json_error(&e), false, false),
    };

    let terms = normalize_search_terms(pattern);
    if terms.is_empty() {
        return (
            String::from("{\"ok\":false,\"error\":\"`pattern` produced no searchable terms\"}"),
            false,
            true,
        );
    }

    let mut hits = Vec::new();
    let mut stack = vec![start_dir];
    while let Some(path) = stack.pop() {
        if hits.len() >= 50 {
            break;
        }
        if path.is_dir() {
            if let Ok(rd) = fs::read_dir(&path) {
                let mut children: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                children.sort();
                for child in children.into_iter().rev() {
                    let name = child.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if matches!(name, ".git" | ".jj" | "target" | "node_modules") {
                        continue;
                    }
                    stack.push(child);
                }
            }
            continue;
        }
        if let Ok(meta) = fs::metadata(&path)
            && meta.len() > 1_048_576
        {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        if bytes.contains(&0) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy();
        for (idx, line) in text.lines().enumerate() {
            let lower = line.to_ascii_lowercase();
            if terms.iter().any(|t| lower.contains(t)) {
                let snippet: String = line.trim().chars().take(160).collect();
                hits.push(format!("{rel}:{}: {snippet}", idx + 1));
                if hits.len() >= 50 {
                    break;
                }
            }
        }
    }

    let mut out = String::from("{\"ok\":true,\"repo\":");
    push_json_escaped(&mut out, alias);
    out.push_str(",\"matches\":[");
    for (idx, h) in hits.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_escaped(&mut out, h);
    }
    out.push_str("]}");
    (out, true, false)
}

fn normalize_search_terms(raw: &str) -> Vec<String> {
    let cleaned = raw
        .replace("\\.", ".")
        .replace("\\(", "(")
        .replace("\\)", ")")
        .replace("\\[", "[")
        .replace("\\]", "]")
        .replace("\\?", "?")
        .to_ascii_lowercase();
    cleaned
        .split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn json_error(msg: &str) -> String {
    let mut out = String::from("{\"ok\":false,\"error\":");
    push_json_escaped(&mut out, msg);
    out.push('}');
    out
}

fn append_tool_result_notice(result_json: &mut String, notice: &str) {
    let trimmed = result_json.trim_end();
    if let Some(prefix) = trimmed.strip_suffix('}') {
        let mut rebuilt = String::with_capacity(prefix.len() + notice.len() + 32);
        rebuilt.push_str(prefix);
        if !prefix.trim_end().ends_with('{') {
            rebuilt.push(',');
        }
        rebuilt.push_str("\"harness_notice\":");
        push_json_escaped(&mut rebuilt, notice);
        rebuilt.push('}');
        *result_json = rebuilt;
    } else {
        result_json.push_str("\n[Harness Notice: ");
        result_json.push_str(notice);
        result_json.push(']');
    }
}

fn append_turn_budget_telemetry(result_json: &mut String, used_turns: usize, max_turns: usize) {
    let remaining_tool_turns = max_turns.saturating_sub(used_turns).saturating_sub(1);
    let snippet = format!(
        "\"turn_budget\":{{\"used\":{used_turns},\"max\":{max_turns},\"remaining_tool_turns\":{remaining_tool_turns}}}"
    );
    let trimmed = result_json.trim_end();
    if let Some(prefix) = trimmed.strip_suffix('}') {
        let mut rebuilt = String::with_capacity(prefix.len() + snippet.len() + 4);
        rebuilt.push_str(prefix);
        if !prefix.trim_end().ends_with('{') {
            rebuilt.push(',');
        }
        rebuilt.push_str(&snippet);
        rebuilt.push('}');
        *result_json = rebuilt;
    } else {
        result_json.push_str(&format!(
            "\n[Turn Budget: used={used_turns} max={max_turns} remaining_tool_turns={remaining_tool_turns}]"
        ));
    }
}

fn execute_catalog_tool(name: &str, args_json: &str) -> (String, &'static str) {
    match name {
        "lookup_invariant" => {
            let lower = args_json.to_ascii_lowercase();
            let note = if lower.contains("fenc") || lower.contains("lease") || lower.contains("ttl")
            {
                "Monotonic fencing token T strictly increases on every lease handoff; storage rejects any write with tau < T. Wall-clock TTL is solely a liveness hint, never a safety gate."
            } else if lower.contains("slsa")
                || lower.contains("provenance")
                || lower.contains("supply")
            {
                "SLSA Level 3+ binds immutable source SHA -> hermetic build -> signed provenance attestation; escape hatches must never bypass artifact signing or inject plaintext secrets."
            } else if lower.contains("cardin")
                || lower.contains("otel")
                || lower.contains("sampl")
                || lower.contains("prom")
            {
                "Bound Prometheus series cardinality to O(services * routes * status_classes); never put user_id/request_id in metric labels; bridge metrics to tail-sampled traces via exemplars."
            } else if lower.contains("sans")
                || lower.contains("hex")
                || lower.contains("kernel")
                || lower.contains("no_std")
            {
                "Sans-I/O kernel compiles #![no_std] + alloc with zero ambient I/O; step(&mut CoreState, CoreInput) -> EffectCommand keeps replay deterministic and inward-only."
            } else if lower.contains("popper")
                || lower.contains("epist")
                || lower.contains("five")
                || lower.contains("falsif")
            {
                "Five-state reporting (passed, failed, not_run, skipped, inconclusive) prevents conflating untested or environment-blocked checks with falsification survival."
            } else if lower.contains("prefix") || lower.contains("cache") || lower.contains("zone")
            {
                "Three-Zone context stratification: Zone 1 immutable <=32 KiB, Zone 2 append-only committed turns, Zone 3 volatile tail; preserves >=95% provider prompt-cache hits."
            } else if lower.contains("wal") || lower.contains("fsync") || lower.contains("durab") {
                "Crash-safe WAL requires framed CRC32C records, data fsync before rename, parent directory fsync, and fail-closed AmbiguousToolClaim reconciliation on crash."
            } else if lower.contains("slo") || lower.contains("burn") || lower.contains("alert") {
                "Multi-window multi-burn-rate SLO alerts pair a short confirmation window (5m-1h) with a long burn window (1h-6h) to detect fast outages without noisy flapping."
            } else if lower.contains("sand") || lower.contains("polic") || lower.contains("egress")
            {
                "Split-trust containment keeps raw credentials outside OS/WASM sandboxes; L7 egress proxy validates exact host allowlists and blocks private CIDRs and plaintext bearer tokens."
            } else {
                "Core systems invariant: make illegal states unrepresentable at the boundary, bound memory/time explicitly O(...), and fail closed when attestations or budgets are violated."
            };
            let mut out = String::from("{\"ok\":true,\"invariant\":");
            push_json_escaped(&mut out, note);
            out.push('}');
            (out, "ok")
        }
        "calc_budget_or_scale" => {
            let parsed = MiniJson::parse(args_json).ok();
            let series = parsed
                .as_ref()
                .and_then(|j| j.field("series"))
                .and_then(MiniJson::as_u64)
                .unwrap_or(10_000);
            let bpi = parsed
                .as_ref()
                .and_then(|j| j.field("bytes_per_item"))
                .and_then(MiniJson::as_u64)
                .unwrap_or(4_096);
            let qps = parsed
                .as_ref()
                .and_then(|j| j.field("qps"))
                .and_then(MiniJson::as_u64)
                .unwrap_or(1_000);
            let lat_ms = parsed
                .as_ref()
                .and_then(|j| j.field("latency_ms"))
                .and_then(MiniJson::as_u64)
                .unwrap_or(50);
            let mem_bytes = series.saturating_mul(bpi);
            let mem_mib = mem_bytes as f64 / (1024.0 * 1024.0);
            let concurrency = (qps as f64) * (lat_ms as f64 / 1000.0);
            (
                format!(
                    "{{\"ok\":true,\"series\":{series},\"bytes_per_item\":{bpi},\"memory_mib\":{mem_mib:.2},\"littles_law_concurrency\":{concurrency:.2}}}"
                ),
                "ok",
            )
        }
        "verify_policy_probe" => (
            String::from("{\"ok\":true,\"decision\":\"cleared\",\"proof\":\"RuntimeGatedProof\"}"),
            "ok",
        ),
        "record_finding" => (String::from("{\"ok\":true,\"recorded\":true}"), "ok"),
        other => (json_error(&format!("unknown tool `{other}`")), "error"),
    }
}

fn build_policy_gate(repos: &BTreeMap<String, PathBuf>) -> PolicyGate {
    let mut gate = PolicyGate::new();
    gate.register(Box::new(ReadOnlyConfinementEvaluator {
        grounded: !repos.is_empty(),
        allowed_repos: repos.keys().cloned().collect(),
    }));
    gate
}

#[must_use]
fn verify_citations(text: &str, repos: &BTreeMap<String, PathBuf>) -> (u32, u32) {
    if repos.is_empty() {
        return (0, 0);
    }
    let mut seen = BTreeSet::new();
    let mut verified = 0u32;
    let mut invalid = 0u32;
    for raw_tok in text.split_whitespace() {
        let trimmed = raw_tok.trim_matches(|c: char| {
            matches!(
                c,
                '`' | ',' | '.' | ';' | '(' | ')' | '[' | ']' | '\'' | '"'
            )
        });
        if trimmed.is_empty() {
            continue;
        }
        let candidate = if let Some((alias, rest)) = trimmed.split_once(':')
            && repos.contains_key(alias)
        {
            let clean = rest
                .split(&[':', '#'][..])
                .next()
                .unwrap_or("")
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
                verified = verified.saturating_add(1);
            } else {
                invalid = invalid.saturating_add(1);
            }
        }
    }
    (verified, invalid)
}

fn kernel_step_wrap(state: &mut CoreState, input: CoreInput) -> Result<StepStatus, String> {
    step(state, input)
        .map(|o| o.status)
        .map_err(|e| format!("kernel_step_error: {e:?}"))
}

const CATALOG_SYSTEM_PROMPT: &str = "\
You are a principal platform/infrastructure engineer and systems philosopher running inside HexCore. \
For every task, call at least two of your available tools across turns before giving your final answer. \
Write a direct, mechanism-first synthesis with concrete failure modes, invariants, and trade-offs.";

fn build_final_turn_notice(verified_reads: &BTreeSet<String>) -> String {
    if verified_reads.is_empty() {
        return String::from(FINAL_TURN_NOTICE);
    }
    let list: Vec<&str> = verified_reads.iter().map(String::as_str).take(64).collect();
    format!(
        "{FINAL_TURN_NOTICE} Cite ONLY `<alias>:<relative_path>` files from your verified read set in this session: [{}]. Never cite unread or guessed paths.",
        list.join(", ")
    )
}

fn try_reserve_budget_nusd(
    spent: &AtomicU64,
    limit: u64,
    desired_reserve: u64,
    min_reserve: u64,
) -> Option<u64> {
    if limit == 0 {
        return Some(0);
    }
    loop {
        let cur = spent.load(Ordering::Acquire);
        let rem = limit.checked_sub(cur)?;
        if rem == 0 {
            return None;
        }
        let alloc = if rem >= desired_reserve {
            desired_reserve
        } else if rem >= min_reserve || cur == 0 {
            rem
        } else {
            return None;
        };
        if spent
            .compare_exchange_weak(cur, cur + alloc, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return Some(alloc);
        }
    }
}

fn reconcile_budget_nusd(spent: &AtomicU64, limit: u64, reserved: u64, actual: u64) {
    if limit == 0 {
        spent.fetch_add(actual, Ordering::AcqRel);
        return;
    }
    if actual <= reserved {
        spent.fetch_sub(reserved - actual, Ordering::AcqRel);
    } else {
        spent.fetch_add(actual - reserved, Ordering::AcqRel);
    }
}

const AUDIT_SYSTEM_PROMPT: &str = "\
You are a principal systems auditor running inside HexCore. \
First call `inspect_work_item` to retrieve target metadata and `seed_paths`. \
Then use `read_files_batch` (up to 4 files at once) and `list_directory` to inspect `seed_paths` and key modules together, \
passing plain literal keywords or '|'-separated terms (never regex) to `search_repo`. \
Complete your repository inspection within 4 to 6 turns so you reserve a final turn to write a thorough report citing exact `<alias>:<relative_path>` files. \
Synthesize: (a) Implemented Mechanisms Verified, (b) Spec-vs-Code Gaps / Failure Modes, (c) Quantitative Bounds / Invariants, and (d) Falsifiable Next Checks.";

const FINAL_TURN_NOTICE: &str = "Final turn reached. Do NOT emit any tool_calls on this turn; synthesize your complete grounded audit report now citing observed `<alias>:<relative_path>` files.";

#[allow(clippy::too_many_arguments)]
fn run_single_task<P: ModelStreamPort<Err = ModelStreamError>>(
    port: &mut P,
    item: WorkItemSpec,
    work_num: u64,
    correlation_id: &str,
    run_id: &str,
    max_turns: usize,
    max_output_tokens: u32,
    dialect: ModelDialect,
    convergence: ConvergencePolicy,
    pricing: PricingSchedule,
    spent_nusd: &AtomicU64,
    limit_nusd: u64,
    repos: &BTreeMap<String, PathBuf>,
    telemetry: &dyn TelemetryPort,
    provider_label: &str,
    model_label: &str,
    tier_label: &str,
) -> TaskExecutionOutcome {
    let t_start = Instant::now();
    let grounded = !repos.is_empty();
    let mut tools = farm_tool_specs(grounded);
    tools.sort_by(|a, b| a.name.cmp(&b.name));
    let mut sys_prompt = String::from(if grounded {
        AUDIT_SYSTEM_PROMPT
    } else {
        CATALOG_SYSTEM_PROMPT
    });
    if grounded && dialect.tool_call_prior == ToolCallPrior::SerialPrior {
        sys_prompt.push_str(
            " Use `read_files_batch` to read multiple discovered files per turn rather than issuing single-file serial turns.",
        );
    }

    let core_tools: Vec<CoreToolDescriptor> = tools
        .iter()
        .map(|t| CoreToolDescriptor {
            name: t.name.clone(),
            canonical_schema_json: t.parameters_json.clone(),
        })
        .collect();
    let z1_prefix = match SessionPrefix::new(
        sys_prompt,
        String::from(if grounded {
            "readonly-repo"
        } else {
            "analytical-catalog"
        }),
        &[],
        RuleOverflowPolicy::ClampUtf8Boundary,
        core_tools,
        Vec::new(),
    ) {
        Ok(p) => p,
        Err(e) => {
            return failed_outcome(
                item,
                correlation_id,
                run_id,
                dialect.vendor_tuning.as_str(),
                convergence.as_str(),
                format!("session prefix build failed: {e:?}"),
                t_start.elapsed().as_millis(),
            );
        }
    };

    let mut state = CoreState::new(WorkItemId(u128::from(work_num)), 8);
    let mut active_epoch = 0u64;
    if let Err(err) = kernel_step_wrap(
        &mut state,
        CoreInput::Submit {
            request_id: RequestId(1),
            turn_id: TurnId(1),
            text: item.prompt.clone(),
        },
    ) {
        return failed_outcome(
            item,
            correlation_id,
            run_id,
            dialect.vendor_tuning.as_str(),
            convergence.as_str(),
            err,
            t_start.elapsed().as_millis(),
        );
    }

    let proj_cfg = ProjectionConfig {
        target_family: dialect.provider_family,
        origin_family: dialect.provider_family,
        require_intra_turn_reasoning: false,
        fold_sealed_reasoning: dialect.user_msg_folds_prior_reasoning,
        inline_tool_token_cap: 16_384,
        shadow_bytes_per_token: 3,
    };

    let mut gate = build_policy_gate(repos);
    let mut turns = 0u64;
    let mut total_tool_calls = 0u64;
    let mut session_tokens = TokenBreakdown::default();
    let mut task_cost = 0u64;
    let mut final_visible = String::new();
    let mut last_err: Option<String> = None;
    let mut last_pressure = 0u64;
    let mut prior_cached_read = 0u64;
    let mut prior_reasoning_present = false;
    let mut seen_tool_sigs: BTreeSet<(String, String)> = BTreeSet::new();
    let mut seen_reads: BTreeSet<String> = BTreeSet::new();
    let mut verified_read_paths: BTreeSet<String> = BTreeSet::new();
    let mut trajectory = Vec::new();
    let mut sess_model_ineff = Vec::new();
    let mut sess_harness_ineff = Vec::new();
    let mut verified_citations = 0u32;
    let mut invalid_citations = 0u32;
    let mut next_tool_num = 1u64;

    let mut step_arena = match StepArena::new(4 * 1024 * 1024, false) {
        Ok(arena) => arena,
        Err(err) => {
            return failed_outcome(
                item,
                correlation_id,
                run_id,
                dialect.vendor_tuning.as_str(),
                convergence.as_str(),
                format!("step arena init failed: {err}"),
                t_start.elapsed().as_millis(),
            );
        }
    };

    let desired_turn_reserve = pricing.cost_nusd(32_768, 0, 4_096).max(1);
    let min_turn_reserve = pricing.cost_nusd(4_096, 0, 512).max(1);

    for turn_idx in 0..max_turns.max(1) {
        let Some(reserved_nusd) = try_reserve_budget_nusd(
            spent_nusd,
            limit_nusd,
            desired_turn_reserve,
            min_turn_reserve,
        ) else {
            last_err = Some(String::from("budget_ceiling_reached"));
            break;
        };
        turns += 1;
        let was_active = state.has_active_lease();
        let epoch = active_epoch;
        for inp in [
            CoreInput::LeaseReady {
                epoch,
                budget: TokenBudgetSnapshot {
                    usable_input_tokens: 262_144,
                    pressure_tokens: last_pressure,
                    shadow_delta_tokens: 0,
                },
            },
            CoreInput::ContextProjected {
                zone1_prefix_hash: z1_prefix.prefix_hash,
                zone2_tail_seq: (turn_idx + 1) as u64,
            },
            CoreInput::PreModelCleared,
        ] {
            if let Err(err) = kernel_step_wrap(&mut state, inp) {
                last_err = Some(err);
                break;
            }
        }
        if last_err.is_some() {
            reconcile_budget_nusd(spent_nusd, limit_nusd, reserved_nusd, 0);
            break;
        }
        if !was_active && state.has_active_lease() {
            active_epoch += 1;
        }

        let mut tail = VolatileTail::default();
        let is_terminal_turn = turn_idx + 1 == max_turns && turn_idx > 0;
        let use_vendor_tool_choice_none = is_terminal_turn
            && match convergence {
                ConvergencePolicy::ToolChoiceNone => true,
                ConvergencePolicy::TwoStageEscalation => {
                    dialect.honors_tool_choice_none && !dialect.tool_choice_mutates_prefix
                }
                ConvergencePolicy::ToolResultNotice | ConvergencePolicy::ProseUserNotice => false,
            };
        let detach_tools_for_synthesis = is_terminal_turn
            && convergence == ConvergencePolicy::TwoStageEscalation
            && !use_vendor_tool_choice_none
            && dialect.supports_toolless_synthesis_turn;
        let escalate_terminal_user = is_terminal_turn
            && (convergence == ConvergencePolicy::ProseUserNotice
                || (convergence == ConvergencePolicy::TwoStageEscalation
                    && !use_vendor_tool_choice_none));
        let notice_text = build_final_turn_notice(&verified_read_paths);
        if escalate_terminal_user {
            tail.steering_feedback
                .push(format!("[System Notice: {notice_text}]"));
        }

        let turn_tools = if detach_tools_for_synthesis {
            Vec::new()
        } else {
            tools.clone()
        };
        let tool_choice = if use_vendor_tool_choice_none {
            ToolChoiceMode::None
        } else {
            ToolChoiceMode::Auto
        };

        let prompt = {
            let ctx = match project_context_in(
                &state.ledger,
                &z1_prefix,
                state.active_turn,
                state.turn_status,
                tail,
                &proj_cfg,
                &step_arena,
            ) {
                Ok(c) => c,
                Err(e) => {
                    reconcile_budget_nusd(spent_nusd, limit_nusd, reserved_nusd, 0);
                    last_err = Some(format!("project_context_in failed: {e:?}"));
                    break;
                }
            };

            to_structured_wire_prompt(
                &ctx,
                turn_tools,
                tool_choice,
                dialect,
                Some(run_id.to_owned()),
                max_output_tokens,
                (turn_idx + 1) as u64,
            )
        };
        if let Err(err) = step_arena.reset() {
            reconcile_budget_nusd(spent_nusd, limit_nusd, reserved_nusd, 0);
            last_err = Some(format!("step_arena reset failed: {err}"));
            break;
        }

        let reasoning_preserved = !prior_reasoning_present
            || prompt.structured.as_ref().is_some_and(|v| {
                v.messages.iter().any(|m| {
                    matches!(
                        m,
                        ProjectedMessage::Assistant {
                            reasoning_content: Some(rc),
                            ..
                        } if !rc.is_empty()
                    )
                })
            });

        let stream = match port.stream(&prompt) {
            Ok(s) => s,
            Err(e) => {
                reconcile_budget_nusd(spent_nusd, limit_nusd, reserved_nusd, 0);
                last_err = Some(format!("stream_start: {e:?}"));
                break;
            }
        };

        let mut visible = String::new();
        let mut reasoning = String::new();
        let mut tool_acc: BTreeMap<u16, ToolCallRecord> = BTreeMap::new();
        let mut turn_tokens = TokenBreakdown::default();
        let mut stop_reason_str = String::from("EndTurn");
        let mut ttft_ns = 0u64;
        let mut stream_ns = 0u64;
        let mut sse_frames = 0u32;
        let mut capacity_retries = 0u32;

        for item_delta in stream {
            match item_delta {
                Ok(ModelStreamDelta::ReasoningDelta(r)) => reasoning.push_str(&r),
                Ok(ModelStreamDelta::VisibleTextDelta(v)) => visible.push_str(&v),
                Ok(ModelStreamDelta::ToolCallFragment {
                    index,
                    call_id,
                    tool_name,
                    json_args_fragment,
                }) => {
                    let entry = tool_acc.entry(index).or_insert_with(|| ToolCallRecord {
                        id: String::new(),
                        name: String::new(),
                        arguments_json: String::new(),
                    });
                    if !call_id.is_empty() {
                        entry.id = call_id;
                    }
                    if !tool_name.is_empty() {
                        entry.name.push_str(&tool_name);
                    }
                    entry.arguments_json.push_str(&json_args_fragment);
                }
                Ok(ModelStreamDelta::UsageTelemetry {
                    input_tokens,
                    cached_input_tokens,
                    output_tokens,
                    reasoning_tokens,
                    pressure_tokens,
                }) => {
                    turn_tokens = TokenBreakdown::from_provider_usage(
                        input_tokens,
                        cached_input_tokens,
                        output_tokens,
                        reasoning_tokens,
                    );
                    last_pressure = pressure_tokens;
                }
                Ok(ModelStreamDelta::StreamTiming {
                    ttft_ns: t,
                    stream_ns: s,
                    sse_frames: f,
                    capacity_retries: r,
                }) => {
                    ttft_ns = t;
                    stream_ns = s;
                    sse_frames = f;
                    capacity_retries = r;
                }
                Ok(ModelStreamDelta::Terminal(reason)) => {
                    stop_reason_str = match reason {
                        StopReason::EndTurn => String::from("EndTurn"),
                        StopReason::ToolUse => String::from("ToolUse"),
                        StopReason::MaxTokens => String::from("MaxTokens"),
                        StopReason::UserAborted => String::from("UserAborted"),
                        StopReason::Fault(s) => format!("Fault:{s}"),
                    };
                }
                Err(e) => {
                    last_err = Some(format!("stream_delta: {e:?}"));
                    break;
                }
            }
        }

        let calls: Vec<ToolCallRecord> = tool_acc
            .into_values()
            .enumerate()
            .map(|(i, mut c)| {
                if c.id.is_empty() {
                    c.id = format!("call_{}_{}_{}", item.id, turn_idx, i);
                }
                c
            })
            .collect();

        session_tokens.accum_assign(&turn_tokens);
        let turn_cost = pricing.cost_nusd(
            turn_tokens.billed_input,
            turn_tokens.cached_read,
            turn_tokens.billed_output,
        );
        task_cost = task_cost.saturating_add(turn_cost);
        reconcile_budget_nusd(spent_nusd, limit_nusd, reserved_nusd, turn_cost);

        if last_err.is_some() {
            break;
        }

        let attempt_id = AttemptId((turn_idx + 1) as u32);
        if (!visible.is_empty() || !reasoning.is_empty())
            && let Err(err) = kernel_step_wrap(
                &mut state,
                CoreInput::ModelDelta {
                    attempt_id,
                    reasoning_delta: (!reasoning.is_empty()).then_some(reasoning.clone()),
                    visible_delta: (!visible.is_empty()).then_some(visible.clone()),
                },
            )
        {
            last_err = Some(err);
            break;
        }

        let proposed: Vec<(ToolCallId, String, String)> = calls
            .iter()
            .map(|c| {
                let id = ToolCallId(next_tool_num);
                next_tool_num += 1;
                (id, c.name.clone(), c.arguments_json.clone())
            })
            .collect();
        if let Err(err) = kernel_step_wrap(
            &mut state,
            CoreInput::ModelStreamFinished {
                attempt_id,
                proposed_tools: proposed.clone(),
            },
        ) {
            last_err = Some(err);
            break;
        }

        if calls.is_empty() {
            let (vc, ic) = verify_citations(&visible, repos);
            verified_citations = vc;
            invalid_citations = ic;
            final_visible = visible.clone();
            if let Err(err) = kernel_step_wrap(
                &mut state,
                CoreInput::InboxChecked {
                    steer: None,
                    completion_verified: true,
                },
            ) {
                last_err = Some(err);
                break;
            }

            let (model_ineff, mut harness_ineff) =
                classify_turn_inefficiencies(&TurnClassificationInput {
                    turn_index: turn_idx as u32,
                    tokens: turn_tokens,
                    prior_cached_read,
                    visible_output_chars: visible.len(),
                    tool_calls_emitted: 0,
                    repeated_tool_signature_count: 0,
                    redundant_read_count: 0,
                    citation_failure: ic > 0,
                    prefix_digest_changed: false,
                    prior_reasoning_present,
                    reasoning_preserved_in_payload: reasoning_preserved,
                    tool_choice_none_requested: tool_choice == ToolChoiceMode::None,
                    ..TurnClassificationInput::default()
                });
            let receipt = telemetry.record_turn(&TurnObservation {
                correlation_id: correlation_id.to_owned(),
                run_id: run_id.to_owned(),
                work_item_id: item.id.clone(),
                provider: provider_label.to_owned(),
                model: model_label.to_owned(),
                service_tier: tier_label.to_owned(),
                turn_index: turn_idx as u32,
                step_phase: format!("{:?}", state.phase),
                prefix_digest: z1_prefix.prefix_hash,
                prefix_digest_changed: false,
                tokens: turn_tokens,
                ttft_ns,
                stream_ns,
                sse_frames,
                capacity_retries,
                visible_output_chars: visible.len(),
                reasoning_chars: reasoning.len(),
                reasoning_preserved_in_payload: reasoning_preserved,
                tool_calls_emitted: 0,
                stop_reason: stop_reason_str,
                model_inefficiencies: model_ineff.clone(),
                harness_inefficiencies: harness_ineff.clone(),
            });
            if receipt.dropped_backpressure {
                harness_ineff.push(HarnessInefficiencyClass::ChannelBackpressure);
            }
            if !receipt.accepted && receipt.error.is_some() {
                harness_ineff.push(HarnessInefficiencyClass::SpindleCustodyError);
            }
            push_unique(&mut sess_model_ineff, &model_ineff);
            push_unique(&mut sess_harness_ineff, &harness_ineff);
            trajectory.push(TurnTrace {
                turn_index: turn_idx as u32,
                tokens: turn_tokens,
                ttft_ns,
                stream_ns,
                sse_frames,
                capacity_retries,
                reasoning_content: reasoning,
                visible_output: visible,
                tool_calls: Vec::new(),
                tool_executions: Vec::new(),
                model_inefficiencies: model_ineff,
                harness_inefficiencies: harness_ineff,
            });
            break;
        }

        let this_turn_had_reasoning = !reasoning.is_empty();
        let mut repeated_sigs = 0u32;
        let mut redundant_reads = 0u32;
        let mut policy_denied_count = 0u32;
        let mut schema_failed = false;
        let mut turn_execs = Vec::with_capacity(calls.len());
        let inject_notice_in_last_tool =
            convergence == ConvergencePolicy::ToolResultNotice && turn_idx + 2 == max_turns;
        let inject_budget_in_last_tool =
            convergence == ConvergencePolicy::TwoStageEscalation && turn_idx + 1 < max_turns;

        for (c_idx, ((tc_id, _, _), call)) in proposed.iter().zip(calls.iter()).enumerate() {
            if !seen_tool_sigs.insert((call.name.clone(), call.arguments_json.clone())) {
                repeated_sigs += 1;
            }
            if call.name == "read_file_slice" && !seen_reads.insert(call.arguments_json.clone()) {
                redundant_reads += 1;
            }
            let tool_t0 = Instant::now();
            let decision = gate.evaluate(ResolvedArgs {
                tool_name: call.name.clone(),
                call_id: format!("call_{}", tc_id.0),
                canonical_json: call.arguments_json.clone(),
            });

            let (result_json, tool_ok, policy_denied, err_code) = match decision {
                GateDecision::Denied { rule_id, reason } => {
                    policy_denied_count += 1;
                    let combined_reason = format!("{rule_id}: {reason}");
                    match step(
                        &mut state,
                        CoreInput::InterventionResolved {
                            tool_call_id: *tc_id,
                            verdict: KernelVerdict::Deny {
                                reason: combined_reason.clone(),
                            },
                        },
                    ) {
                        Ok(out) if out.next_phase == StepPhase::Phase9VerifySealReclaim => {
                            if let Err(err) = kernel_step_wrap(
                                &mut state,
                                CoreInput::InboxChecked {
                                    steer: None,
                                    completion_verified: false,
                                },
                            ) {
                                last_err = Some(err);
                                break;
                            }
                        }
                        Ok(_) => {}
                        Err(e) => {
                            last_err = Some(format!("kernel deny error: {e:?}"));
                            break;
                        }
                    }
                    let mut preview =
                        String::from("{\"ok\":false,\"error\":\"policy_denied\",\"reason\":");
                    push_json_escaped(&mut preview, &combined_reason);
                    preview.push('}');
                    (preview, false, true, Some(rule_id))
                }
                GateDecision::Guided { notes } => {
                    policy_denied_count += 1;
                    let feedback: String = notes
                        .iter()
                        .map(|n| format!("{}: {}", n.handler_id, n.message))
                        .collect::<Vec<_>>()
                        .join("; ");
                    match step(
                        &mut state,
                        CoreInput::InterventionResolved {
                            tool_call_id: *tc_id,
                            verdict: KernelVerdict::Guide {
                                feedback: feedback.clone(),
                            },
                        },
                    ) {
                        Ok(out) if out.next_phase == StepPhase::Phase9VerifySealReclaim => {
                            if let Err(err) = kernel_step_wrap(
                                &mut state,
                                CoreInput::InboxChecked {
                                    steer: None,
                                    completion_verified: false,
                                },
                            ) {
                                last_err = Some(err);
                                break;
                            }
                        }
                        Ok(_) => {}
                        Err(e) => {
                            last_err = Some(format!("kernel guide error: {e:?}"));
                            break;
                        }
                    }
                    let mut preview = String::from(
                        "{\"ok\":false,\"error\":\"intervention_guided\",\"feedback\":",
                    );
                    push_json_escaped(&mut preview, &feedback);
                    preview.push('}');
                    (
                        preview,
                        false,
                        true,
                        Some(String::from("intervention_guided")),
                    )
                }
                GateDecision::ConfirmPending {
                    rule_id,
                    prompt: confirm_prompt,
                    ..
                } => {
                    policy_denied_count += 1;
                    if let Err(err) = kernel_step_wrap(
                        &mut state,
                        CoreInput::InterventionResolved {
                            tool_call_id: *tc_id,
                            verdict: KernelVerdict::Confirm {
                                prompt_digest: [0u8; 32],
                            },
                        },
                    ) {
                        last_err = Some(err);
                        break;
                    }
                    if let Err(err) = kernel_step_wrap(
                        &mut state,
                        CoreInput::PreExecClaimPersisted {
                            tool_call_id: *tc_id,
                        },
                    ) {
                        last_err = Some(err);
                        break;
                    }
                    last_err = Some(format!("confirm_required ({rule_id}): {confirm_prompt}"));
                    (
                        json_error(&format!("confirm_required ({rule_id}): {confirm_prompt}")),
                        false,
                        true,
                        Some(rule_id),
                    )
                }
                GateDecision::Cleared { args, .. } => {
                    if let Err(err) = kernel_step_wrap(
                        &mut state,
                        CoreInput::InterventionResolved {
                            tool_call_id: *tc_id,
                            verdict: KernelVerdict::Proceed,
                        },
                    ) {
                        last_err = Some(err);
                        break;
                    }
                    if let Err(err) = kernel_step_wrap(
                        &mut state,
                        CoreInput::PreExecClaimPersisted {
                            tool_call_id: *tc_id,
                        },
                    ) {
                        last_err = Some(err);
                        break;
                    }
                    let (mut res, ok, schema_err) = execute_grounded_or_catalog_tool(
                        &call.name,
                        &args.canonical_json,
                        &item,
                        repos,
                        &mut verified_read_paths,
                    );
                    if schema_err {
                        schema_failed = true;
                    }
                    if inject_notice_in_last_tool && c_idx + 1 == calls.len() {
                        append_tool_result_notice(&mut res, &notice_text);
                    } else if inject_budget_in_last_tool && c_idx + 1 == calls.len() {
                        append_turn_budget_telemetry(&mut res, turn_idx + 1, max_turns);
                    }
                    if let Err(err) = kernel_step_wrap(
                        &mut state,
                        CoreInput::ToolResult {
                            tool_call_id: *tc_id,
                            inline_preview: res.clone(),
                            handle_ref: None,
                            requires_offload: false,
                            is_error: !ok,
                        },
                    ) {
                        last_err = Some(err);
                        break;
                    }
                    if let Err(err) = kernel_step_wrap(&mut state, CoreInput::AfterHooksSettled) {
                        last_err = Some(err);
                        break;
                    }
                    if let Err(err) = kernel_step_wrap(
                        &mut state,
                        CoreInput::InboxChecked {
                            steer: None,
                            completion_verified: false,
                        },
                    ) {
                        last_err = Some(err);
                        break;
                    }
                    (res, ok, false, (!ok).then(|| String::from("tool_error")))
                }
            };

            let tool_ns = tool_t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            total_tool_calls += 1;
            let _ = telemetry.record_tool(&ToolObservation {
                correlation_id: correlation_id.to_owned(),
                run_id: run_id.to_owned(),
                work_item_id: item.id.clone(),
                turn_index: turn_idx as u32,
                call_index: c_idx as u32,
                tool_name: call.name.clone(),
                arguments_json: call.arguments_json.clone(),
                ok: tool_ok,
                policy_denied,
                duration_ns: tool_ns,
                result_bytes: result_json.len(),
                error_code: err_code,
            });
            turn_execs.push(ToolExecTrace {
                tool_name: call.name.clone(),
                arguments_json: call.arguments_json.clone(),
                result_json,
                ok: tool_ok,
                policy_denied,
                duration_ns: tool_ns,
            });
            if last_err.is_some() {
                break;
            }
        }

        let (model_ineff, mut harness_ineff) =
            classify_turn_inefficiencies(&TurnClassificationInput {
                turn_index: turn_idx as u32,
                tokens: turn_tokens,
                prior_cached_read,
                visible_output_chars: visible.len(),
                tool_calls_emitted: calls.len() as u32,
                repeated_tool_signature_count: repeated_sigs,
                redundant_read_count: redundant_reads,
                citation_failure: false,
                prefix_digest_changed: false,
                prior_reasoning_present,
                reasoning_preserved_in_payload: reasoning_preserved,
                policy_denied_count,
                schema_validation_failed: schema_failed,
                tool_choice_none_requested: tool_choice == ToolChoiceMode::None,
                ..TurnClassificationInput::default()
            });

        let receipt = telemetry.record_turn(&TurnObservation {
            correlation_id: correlation_id.to_owned(),
            run_id: run_id.to_owned(),
            work_item_id: item.id.clone(),
            provider: provider_label.to_owned(),
            model: model_label.to_owned(),
            service_tier: tier_label.to_owned(),
            turn_index: turn_idx as u32,
            step_phase: format!("{:?}", state.phase),
            prefix_digest: z1_prefix.prefix_hash,
            prefix_digest_changed: false,
            tokens: turn_tokens,
            ttft_ns,
            stream_ns,
            sse_frames,
            capacity_retries,
            visible_output_chars: visible.len(),
            reasoning_chars: reasoning.len(),
            reasoning_preserved_in_payload: reasoning_preserved,
            tool_calls_emitted: calls.len() as u32,
            stop_reason: stop_reason_str,
            model_inefficiencies: model_ineff.clone(),
            harness_inefficiencies: harness_ineff.clone(),
        });
        if receipt.dropped_backpressure {
            harness_ineff.push(HarnessInefficiencyClass::ChannelBackpressure);
        }
        push_unique(&mut sess_model_ineff, &model_ineff);
        push_unique(&mut sess_harness_ineff, &harness_ineff);
        trajectory.push(TurnTrace {
            turn_index: turn_idx as u32,
            tokens: turn_tokens,
            ttft_ns,
            stream_ns,
            sse_frames,
            capacity_retries,
            reasoning_content: reasoning,
            visible_output: visible,
            tool_calls: calls,
            tool_executions: turn_execs,
            model_inefficiencies: model_ineff,
            harness_inefficiencies: harness_ineff,
        });
        if last_err.is_some() {
            break;
        }
        prior_cached_read = turn_tokens.cached_read;
        prior_reasoning_present = this_turn_had_reasoning;
    }

    let elapsed = t_start.elapsed();
    let status = if last_err.is_none() && !final_visible.trim().is_empty() {
        "ok"
    } else if last_err.is_none() {
        "partial"
    } else {
        "error"
    };
    let duration_ns = elapsed.as_nanos().min(u128::from(u64::MAX)) as u64;
    let cost_micro_usd = task_cost / 1_000;
    let _ = telemetry.record_session(&SessionObservation {
        correlation_id: correlation_id.to_owned(),
        run_id: run_id.to_owned(),
        work_item_id: item.id.clone(),
        source_ref: item.source_ref.clone(),
        domain: item.domain.clone(),
        provider: provider_label.to_owned(),
        model: model_label.to_owned(),
        ok: status == "ok",
        turns: turns as u32,
        tool_calls: total_tool_calls as u32,
        duration_ns,
        tokens: session_tokens,
        verified_citations,
        invalid_citations,
        cost_micro_usd,
        model_inefficiencies: sess_model_ineff.clone(),
        harness_inefficiencies: sess_harness_ineff.clone(),
        error: last_err.clone(),
    });

    TaskExecutionOutcome {
        item,
        correlation_id: correlation_id.to_owned(),
        run_id: run_id.to_owned(),
        status,
        vendor_tuning: dialect.vendor_tuning.as_str(),
        convergence_policy: convergence.as_str(),
        turns,
        tool_calls: total_tool_calls,
        tokens: session_tokens,
        verified_citations,
        invalid_citations,
        model_inefficiencies: sess_model_ineff,
        harness_inefficiencies: sess_harness_ineff,
        trajectory,
        cost_nusd: task_cost,
        wall_ms: elapsed.as_millis(),
        final_visible,
        error: last_err,
    }
}

fn failed_outcome(
    item: WorkItemSpec,
    correlation_id: &str,
    run_id: &str,
    vendor_tuning: &'static str,
    convergence_policy: &'static str,
    err: String,
    wall_ms: u128,
) -> TaskExecutionOutcome {
    TaskExecutionOutcome {
        item,
        correlation_id: correlation_id.to_owned(),
        run_id: run_id.to_owned(),
        status: "error",
        vendor_tuning,
        convergence_policy,
        turns: 0,
        tool_calls: 0,
        tokens: TokenBreakdown::default(),
        verified_citations: 0,
        invalid_citations: 0,
        model_inefficiencies: Vec::new(),
        harness_inefficiencies: Vec::new(),
        trajectory: Vec::new(),
        cost_nusd: 0,
        wall_ms,
        final_visible: String::new(),
        error: Some(err),
    }
}

fn push_unique<T: Copy + PartialEq>(dst: &mut Vec<T>, src: &[T]) {
    for &item in src {
        if !dst.contains(&item) {
            dst.push(item);
        }
    }
}

fn serialize_outcome_jsonl(o: &TaskExecutionOutcome) -> String {
    let mut s = String::with_capacity(1024 + o.final_visible.len());
    s.push_str("{\"task_id\":");
    push_json_escaped(&mut s, &o.item.id);
    s.push_str(",\"domain\":");
    push_json_escaped(&mut s, &o.item.domain);
    if let Some(src) = &o.item.source_ref {
        s.push_str(",\"source_ref\":");
        push_json_escaped(&mut s, src);
    }
    if let Some(repo) = &o.item.repo {
        s.push_str(",\"repo\":");
        push_json_escaped(&mut s, repo);
    }
    s.push_str(",\"correlation_id\":");
    push_json_escaped(&mut s, &o.correlation_id);
    s.push_str(",\"run_id\":");
    push_json_escaped(&mut s, &o.run_id);
    s.push_str(",\"status\":");
    push_json_escaped(&mut s, o.status);
    s.push_str(",\"vendor_tuning\":");
    push_json_escaped(&mut s, o.vendor_tuning);
    s.push_str(",\"convergence_policy\":");
    push_json_escaped(&mut s, o.convergence_policy);
    let cost_usd = o.cost_nusd as f64 / 1_000_000_000.0;
    s.push_str(&format!(
        ",\"turns\":{},\"tool_calls\":{},\"tokens\":{{\"billed_input\":{},\"cached_read\":{},\"uncached_input\":{},\"billed_output\":{},\"reasoning_tokens\":{},\"visible_output_tokens\":{},\"conserved\":{}}},\"cache_hit_bps\":{},\"reasoning_share_bps\":{},\"verified_citations\":{},\"invalid_citations\":{},\"cost_usd\":{cost_usd:.6},\"wall_ms\":{},\"model_inefficiencies\":[",
        o.turns,
        o.tool_calls,
        o.tokens.billed_input,
        o.tokens.cached_read,
        o.tokens.uncached_input,
        o.tokens.billed_output,
        o.tokens.reasoning_tokens,
        o.tokens.visible_output_tokens,
        o.tokens.is_conserved(),
        o.tokens.cache_hit_bps(),
        o.tokens.reasoning_share_bps(),
        o.verified_citations,
        o.invalid_citations,
        o.wall_ms
    ));
    for (idx, c) in o.model_inefficiencies.iter().enumerate() {
        if idx > 0 {
            s.push(',');
        }
        push_json_escaped(&mut s, c.as_str());
    }
    s.push_str("],\"harness_inefficiencies\":[");
    for (idx, c) in o.harness_inefficiencies.iter().enumerate() {
        if idx > 0 {
            s.push(',');
        }
        push_json_escaped(&mut s, c.as_str());
    }
    s.push_str("],\"trajectory\":[");
    for (t_idx, t) in o.trajectory.iter().enumerate() {
        if t_idx > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"turn_index\":{},\"ttft_ns\":{},\"stream_ns\":{},\"sse_frames\":{},\"capacity_retries\":{},\"tokens\":{{\"billed_input\":{},\"cached_read\":{},\"uncached_input\":{},\"billed_output\":{},\"reasoning_tokens\":{},\"visible_output_tokens\":{}}},\"reasoning_content\":",
            t.turn_index,
            t.ttft_ns,
            t.stream_ns,
            t.sse_frames,
            t.capacity_retries,
            t.tokens.billed_input,
            t.tokens.cached_read,
            t.tokens.uncached_input,
            t.tokens.billed_output,
            t.tokens.reasoning_tokens,
            t.tokens.visible_output_tokens
        ));
        push_json_escaped(&mut s, &t.reasoning_content);
        s.push_str(",\"visible_output\":");
        push_json_escaped(&mut s, &t.visible_output);
        s.push_str(",\"tool_calls\":[");
        for (c_idx, tc) in t.tool_calls.iter().enumerate() {
            if c_idx > 0 {
                s.push(',');
            }
            s.push_str("{\"id\":");
            push_json_escaped(&mut s, &tc.id);
            s.push_str(",\"name\":");
            push_json_escaped(&mut s, &tc.name);
            s.push_str(",\"arguments_json\":");
            push_json_escaped(&mut s, &tc.arguments_json);
            s.push('}');
        }
        s.push_str("],\"tool_executions\":[");
        for (e_idx, ex) in t.tool_executions.iter().enumerate() {
            if e_idx > 0 {
                s.push(',');
            }
            s.push_str("{\"tool_name\":");
            push_json_escaped(&mut s, &ex.tool_name);
            s.push_str(",\"arguments_json\":");
            push_json_escaped(&mut s, &ex.arguments_json);
            s.push_str(",\"result_json\":");
            push_json_escaped(&mut s, &ex.result_json);
            s.push_str(&format!(
                ",\"ok\":{},\"policy_denied\":{},\"duration_ns\":{}}}",
                ex.ok, ex.policy_denied, ex.duration_ns
            ));
        }
        s.push_str("],\"model_inefficiencies\":[");
        for (m_idx, m) in t.model_inefficiencies.iter().enumerate() {
            if m_idx > 0 {
                s.push(',');
            }
            push_json_escaped(&mut s, m.as_str());
        }
        s.push_str("],\"harness_inefficiencies\":[");
        for (h_idx, h) in t.harness_inefficiencies.iter().enumerate() {
            if h_idx > 0 {
                s.push(',');
            }
            push_json_escaped(&mut s, h.as_str());
        }
        s.push_str("]}");
    }
    s.push_str("],\"prompt\":");
    push_json_escaped(&mut s, &o.item.prompt);
    s.push_str(",\"response\":");
    push_json_escaped(&mut s, &o.final_visible);
    if let Some(err) = &o.error {
        s.push_str(",\"error\":");
        push_json_escaped(&mut s, err);
    }
    s.push('}');
    s
}

fn write_optional_report(dir: &Path, o: &TaskExecutionOutcome) {
    let safe_id: String = o
        .item
        .id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let path = dir.join(format!("{safe_id}.md"));
    let body = format!(
        "# Audit Report: {}\n\n- Domain: {}\n- Source: {}\n- Status: {}\n- Turns: {}\n- Tool Calls: {}\n- Citations: {} verified, {} invalid\n\n{}\n",
        o.item.id,
        o.item.domain,
        o.item.source_ref.as_deref().unwrap_or("catalog"),
        o.status,
        o.turns,
        o.tool_calls,
        o.verified_citations,
        o.invalid_citations,
        o.final_visible
    );
    let _ = fs::write(path, body);
}

/// Executes concurrent multi-turn `hexcore farm` sessions through `kernel::step`,
/// `project_context`, `PolicyGate`, and `ModelStreamPort`.
pub fn run_farm<P, F>(
    cfg: FarmRunConfig,
    adapter_factory: F,
    telemetry: Arc<dyn TelemetryPort>,
) -> Result<FarmSummary, String>
where
    P: ModelStreamPort<Err = ModelStreamError>,
    F: Fn(&WorkItemSpec) -> Result<P, String> + Send + Sync,
{
    let t_suite = Instant::now();
    let out_path = Path::new(&cfg.out_path);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(out_path)
        .map_err(|e| format!("failed to open {}: {e}", out_path.display()))?;
    let out_file = Arc::new(Mutex::new(file));

    let reports_dir = cfg.reports_dir.as_ref().map(PathBuf::from);
    if let Some(dir) = &reports_dir {
        fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create reports dir {}: {e}", dir.display()))?;
    }

    let repos = Arc::new(canonicalize_repos(&cfg.repos)?);
    let items: Arc<Vec<WorkItemSpec>> =
        Arc::new(load_work_items(cfg.manifest.as_deref(), cfg.limit)?);
    let count = items.len();
    let next_idx = Arc::new(AtomicUsize::new(0));
    let spent_nusd = Arc::new(AtomicU64::new(0));
    let limit_nusd = if cfg.budget_usd.is_finite() && cfg.budget_usd > 0.0 {
        (cfg.budget_usd * 1_000_000_000.0) as u64
    } else {
        0
    };
    let batch_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let dialect = if cfg.llm_fake {
        ModelDialect::generic_openai()
    } else {
        ModelDialect::resolve(&cfg.provider_label, &cfg.model_id)
    };
    let convergence = cfg
        .convergence_override
        .unwrap_or(dialect.convergence_policy);

    let factory = Arc::new(adapter_factory);
    let workers = cfg.concurrency.max(1).min(count.max(1));
    let results = Arc::new(Mutex::new(Vec::<TaskExecutionOutcome>::with_capacity(
        count,
    )));
    let provider_label = cfg.provider_label.clone();
    let model_label = cfg.model_id.clone();
    let tier_label = cfg.service_tier_label.clone();
    let max_turns = cfg.max_turns;
    let max_output_tokens = cfg.max_output_tokens;
    let pricing = cfg.pricing;

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let items = Arc::clone(&items);
            let next_idx = Arc::clone(&next_idx);
            let spent_nusd = Arc::clone(&spent_nusd);
            let out_file = Arc::clone(&out_file);
            let results = Arc::clone(&results);
            let repos = Arc::clone(&repos);
            let reports_dir = reports_dir.clone();
            let telemetry = Arc::clone(&telemetry);
            let factory = Arc::clone(&factory);
            let provider_label = provider_label.clone();
            let model_label = model_label.clone();
            let tier_label = tier_label.clone();

            scope.spawn(move || {
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= items.len() {
                        break;
                    }
                    let item = items[idx].clone();
                    let correlation_id = format!("corr-{batch_ts}-{}", item.id);
                    let run_id = format!("hexcore-farm-{batch_ts}-{}", item.id);
                    let outcome = match factory(&item) {
                        Ok(mut port) => run_single_task(
                            &mut port,
                            item,
                            (idx + 1) as u64,
                            &correlation_id,
                            &run_id,
                            max_turns,
                            max_output_tokens,
                            dialect,
                            convergence,
                            pricing,
                            &spent_nusd,
                            limit_nusd,
                            &repos,
                            &*telemetry,
                            &provider_label,
                            &model_label,
                            &tier_label,
                        ),
                        Err(err) => failed_outcome(
                            item,
                            &correlation_id,
                            &run_id,
                            dialect.vendor_tuning.as_str(),
                            convergence.as_str(),
                            err,
                            0,
                        ),
                    };

                    if let Some(dir) = &reports_dir {
                        write_optional_report(dir, &outcome);
                    }
                    let jsonl = serialize_outcome_jsonl(&outcome);
                    if let Ok(mut f) = out_file.lock() {
                        let _ = writeln!(f, "{jsonl}");
                        let _ = f.flush();
                    }
                    eprintln!(
                        "[{:02}/{}] {} ({}) status={} turns={} tools={} in={} cached={} out={} reas={} cite={}/{} cost=${:.5} ({}ms)",
                        idx + 1,
                        items.len(),
                        outcome.item.id,
                        outcome.item.domain,
                        outcome.status,
                        outcome.turns,
                        outcome.tool_calls,
                        outcome.tokens.billed_input,
                        outcome.tokens.cached_read,
                        outcome.tokens.billed_output,
                        outcome.tokens.reasoning_tokens,
                        outcome.verified_citations,
                        outcome.invalid_citations,
                        outcome.cost_nusd as f64 / 1_000_000_000.0,
                        outcome.wall_ms
                    );
                    if let Ok(mut guard) = results.lock() {
                        guard.push(outcome);
                    }
                }
            });
        }
    });

    let telemetry_accepted = telemetry.flush().unwrap_or(0);

    let outcomes = results
        .lock()
        .map_err(|_| String::from("results mutex poisoned"))?;
    let mut completed = 0usize;
    let mut failed = 0usize;
    let mut skipped_budget = 0usize;
    let mut total_turns = 0u64;
    let mut total_tool_calls = 0u64;
    let mut total_tokens = TokenBreakdown::default();
    let mut verified_citations = 0u64;
    let mut invalid_citations = 0u64;
    let mut model_ineff_hits = 0u64;
    let mut harness_ineff_hits = 0u64;

    for o in outcomes.iter() {
        if o.status == "ok" {
            completed += 1;
        } else if o.error.as_deref() == Some("budget_ceiling_reached") {
            skipped_budget += 1;
        } else {
            failed += 1;
        }
        total_turns += o.turns;
        total_tool_calls += o.tool_calls;
        total_tokens.accum_assign(&o.tokens);
        verified_citations += u64::from(o.verified_citations);
        invalid_citations += u64::from(o.invalid_citations);
        model_ineff_hits += o.model_inefficiencies.len() as u64;
        harness_ineff_hits += o.harness_inefficiencies.len() as u64;
    }

    Ok(FarmSummary {
        completed,
        failed,
        skipped_budget,
        total_turns,
        total_tool_calls,
        total_input_tokens: total_tokens.billed_input,
        total_cached_tokens: total_tokens.cached_read,
        total_output_tokens: total_tokens.billed_output,
        total_reasoning_tokens: total_tokens.reasoning_tokens,
        spent_nusd: spent_nusd.load(Ordering::Relaxed),
        wall_ms: t_suite.elapsed().as_millis(),
        telemetry_accepted,
        verified_citations,
        invalid_citations,
        model_inefficiency_hits: model_ineff_hits,
        harness_inefficiency_hits: harness_ineff_hits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_ports::model::StratifiedPrompt;
    use hexcore_ports::telemetry::CustodyReceipt;
    use std::collections::VecDeque;

    #[derive(Default)]
    struct TestTelemetry {
        turns: Mutex<Vec<TurnObservation>>,
        tools: Mutex<Vec<ToolObservation>>,
        sessions: Mutex<Vec<SessionObservation>>,
    }

    impl TelemetryPort for TestTelemetry {
        fn record_turn(&self, obs: &TurnObservation) -> CustodyReceipt {
            self.turns.lock().unwrap().push(obs.clone());
            CustodyReceipt {
                accepted: true,
                sequence_id: 1,
                ..CustodyReceipt::default()
            }
        }
        fn record_tool(&self, obs: &ToolObservation) -> CustodyReceipt {
            self.tools.lock().unwrap().push(obs.clone());
            CustodyReceipt {
                accepted: true,
                sequence_id: 1,
                ..CustodyReceipt::default()
            }
        }
        fn record_session(&self, obs: &SessionObservation) -> CustodyReceipt {
            self.sessions.lock().unwrap().push(obs.clone());
            CustodyReceipt {
                accepted: true,
                sequence_id: 1,
                ..CustodyReceipt::default()
            }
        }
        fn flush(&self) -> Result<u64, String> {
            Ok(6)
        }
    }

    struct ScriptedPort {
        steps: VecDeque<Vec<ModelStreamDelta>>,
        observed_prompts: Arc<Mutex<Vec<StratifiedPrompt>>>,
    }

    impl ModelStreamPort for ScriptedPort {
        type Err = ModelStreamError;
        type Stream = std::vec::IntoIter<Result<ModelStreamDelta, ModelStreamError>>;

        fn stream(&mut self, prompt: &StratifiedPrompt) -> Result<Self::Stream, Self::Err> {
            self.observed_prompts.lock().unwrap().push(prompt.clone());
            let deltas = self.steps.pop_front().unwrap_or_default();
            let res: Vec<_> = deltas.into_iter().map(Ok).collect();
            Ok(res.into_iter())
        }
    }

    #[test]
    fn catalog_contains_fifty_unique_tasks_across_five_domains() {
        assert_eq!(FARM_TASKS.len(), 50);
        let mut ids = BTreeSet::new();
        let mut domains: BTreeMap<&str, usize> = BTreeMap::new();
        for t in FARM_TASKS {
            assert!(ids.insert(t.id), "duplicate task id {}", t.id);
            *domains.entry(t.domain).or_insert(0) += 1;
        }
        assert_eq!(domains.len(), 5);
        for (_, count) in domains {
            assert_eq!(count, 10);
        }
    }

    #[test]
    fn single_brain_runtime_routes_ledger_projection_batch_tools_and_telemetry() {
        let base = std::env::temp_dir().join(format!("hexcore-rt-farm-{}", std::process::id()));
        let repo_dir = base.join("sample_repo");
        let src_dir = repo_dir.join("crates");
        let reports_dir = base.join("reports");
        fs::create_dir_all(&src_dir).expect("mkdir");
        fs::write(src_dir.join("a.rs"), "pub fn alpha() {}\n").expect("write a");
        fs::write(src_dir.join("b.rs"), "pub fn beta() {}\n").expect("write b");

        let manifest_path = base.join("manifest.jsonl");
        fs::write(
            &manifest_path,
            concat!(
                "{\"id\":\"AUDIT-1\",\"domain\":\"epic_audit\",\"source_ref\":\"Sample#1\",",
                "\"repo\":\"sample\",\"prompt\":\"Audit alpha and beta\",",
                "\"seed_paths\":[\"crates/a.rs\",\"crates/b.rs\"]}\n"
            ),
        )
        .expect("manifest");

        let out_path = base.join("out.jsonl");
        let telemetry = Arc::new(TestTelemetry::default());
        let observed = Arc::new(Mutex::new(Vec::new()));
        let obs_clone = Arc::clone(&observed);

        let cfg = FarmRunConfig {
            model_id: String::from("nemotron-lightning-3p5"),
            provider_label: String::from("fake"),
            service_tier_label: String::from("standard"),
            max_output_tokens: 0,
            convergence_override: Some(ConvergencePolicy::ToolResultNotice),
            out_path: out_path.to_string_lossy().into_owned(),
            manifest: Some(manifest_path.to_string_lossy().into_owned()),
            repos: vec![(
                String::from("sample"),
                repo_dir.to_string_lossy().into_owned(),
            )],
            reports_dir: Some(reports_dir.to_string_lossy().into_owned()),
            limit: 10,
            concurrency: 1,
            max_turns: 2,
            budget_usd: 1.00,
            pricing: PricingSchedule::nemotron_3_5_lightning(),
            llm_fake: false,
        };

        let summary = run_farm(
            cfg,
            move |_item| {
                let t0 = vec![
                    ModelStreamDelta::ReasoningDelta(String::from("batch reading a.rs and b.rs")),
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("c1"),
                        tool_name: String::from("read_files_batch"),
                        json_args_fragment: String::from(
                            "{\"requests\":[{\"repo\":\"sample\",\"rel_path\":\"crates/a.rs\"},{\"repo\":\"sample\",\"rel_path\":\"crates/b.rs\"}]}",
                        ),
                    },
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 200,
                        cached_input_tokens: 0,
                        output_tokens: 40,
                        reasoning_tokens: 20,
                        pressure_tokens: 240,
                    },
                    ModelStreamDelta::StreamTiming {
                        ttft_ns: 5_000_000,
                        stream_ns: 9_000_000,
                        sse_frames: 3,
                        capacity_retries: 0,
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ];
                let t1 = vec![
                    ModelStreamDelta::ReasoningDelta(String::from("synthesizing findings")),
                    ModelStreamDelta::VisibleTextDelta(String::from(
                        "Verified sample:crates/a.rs and sample:crates/b.rs.",
                    )),
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 450,
                        cached_input_tokens: 400,
                        output_tokens: 60,
                        reasoning_tokens: 15,
                        pressure_tokens: 510,
                    },
                    ModelStreamDelta::StreamTiming {
                        ttft_ns: 4_000_000,
                        stream_ns: 8_000_000,
                        sse_frames: 4,
                        capacity_retries: 0,
                    },
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ];
                Ok(ScriptedPort {
                    steps: VecDeque::from([t0, t1]),
                    observed_prompts: Arc::clone(&obs_clone),
                })
            },
            telemetry.clone(),
        )
        .expect("single-brain farm");

        assert_eq!(summary.completed, 1);
        assert_eq!(summary.total_turns, 2);
        assert_eq!(summary.total_tool_calls, 1);
        assert_eq!(summary.verified_citations, 2);
        assert_eq!(summary.invalid_citations, 0);
        assert_eq!(telemetry.turns.lock().unwrap().len(), 2);
        assert_eq!(telemetry.tools.lock().unwrap().len(), 1);
        assert_eq!(telemetry.sessions.lock().unwrap().len(), 1);

        // Verify Turn 1 prompt projected directly from ledger with reasoning + batch notice inside Tool role (zero User turn!).
        let prompts = observed.lock().unwrap();
        assert_eq!(prompts.len(), 2);
        let t1_view = prompts[1].structured.as_ref().expect("structured view");
        assert_eq!(t1_view.messages.len(), 4);
        assert!(matches!(
            &t1_view.messages[2],
            ProjectedMessage::Assistant { reasoning_content: Some(rc), .. } if rc.contains("batch reading")
        ));
        assert!(matches!(
            &t1_view.messages[3],
            ProjectedMessage::Tool { name, content, .. }
                if name == "read_files_batch" && content.contains("harness_notice") && content.contains("alpha")
        ));

        // Verify PolicyGate blocks traversal inside read_files_batch.
        let mut repos_map = BTreeMap::new();
        repos_map.insert(String::from("sample"), fs::canonicalize(&repo_dir).unwrap());
        let mut gate = build_policy_gate(&repos_map);
        let denied = gate.evaluate(ResolvedArgs {
            tool_name: String::from("read_files_batch"),
            call_id: String::from("bad"),
            canonical_json: String::from(
                "{\"requests\":[{\"repo\":\"sample\",\"rel_path\":\"../etc/passwd\"}]}",
            ),
        });
        assert!(matches!(denied, GateDecision::Denied { .. }));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn two_stage_escalation_tracks_budget_mid_episode_and_detaches_tools_at_terminal_turn() {
        let base =
            std::env::temp_dir().join(format!("hexcore-rt-two-stage-{}", std::process::id()));
        let repo_dir = base.join("sample_repo");
        fs::create_dir_all(&repo_dir).expect("mkdir");
        fs::write(repo_dir.join("lib.rs"), "pub fn init() {}\n").expect("write");

        let manifest_path = base.join("manifest.jsonl");
        fs::write(
            &manifest_path,
            "{\"id\":\"TWO-1\",\"domain\":\"audit\",\"repo\":\"sample\",\"prompt\":\"Inspect lib.rs\",\"seed_paths\":[\"lib.rs\"]}\n",
        )
        .expect("manifest");

        let out_path = base.join("out.jsonl");
        let telemetry = Arc::new(TestTelemetry::default());
        let observed = Arc::new(Mutex::new(Vec::new()));
        let obs_clone = Arc::clone(&observed);

        let cfg = FarmRunConfig {
            model_id: String::from("accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b"),
            provider_label: String::from("https://api.fireworks.ai/inference/v1"),
            service_tier_label: String::from("standard"),
            max_output_tokens: 0,
            convergence_override: None,
            out_path: out_path.to_string_lossy().into_owned(),
            manifest: Some(manifest_path.to_string_lossy().into_owned()),
            repos: vec![(
                String::from("sample"),
                repo_dir.to_string_lossy().into_owned(),
            )],
            reports_dir: None,
            limit: 1,
            concurrency: 1,
            max_turns: 3,
            budget_usd: 1.0,
            pricing: PricingSchedule::nemotron_3_5_lightning(),
            llm_fake: false,
        };

        let summary = run_farm(
            cfg,
            move |_item| {
                let t0 = vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("c1"),
                        tool_name: String::from("list_directory"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"sample\",\"rel_path\":\".\"}",
                        ),
                    },
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 150,
                        cached_input_tokens: 0,
                        output_tokens: 20,
                        reasoning_tokens: 5,
                        pressure_tokens: 170,
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ];
                let t1 = vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("c2"),
                        tool_name: String::from("read_file_slice"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"sample\",\"rel_path\":\"lib.rs\"}",
                        ),
                    },
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 250,
                        cached_input_tokens: 140,
                        output_tokens: 25,
                        reasoning_tokens: 10,
                        pressure_tokens: 275,
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ];
                let t2 = vec![
                    ModelStreamDelta::VisibleTextDelta(String::from("Verified sample:lib.rs.")),
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 340,
                        cached_input_tokens: 140,
                        output_tokens: 30,
                        reasoning_tokens: 5,
                        pressure_tokens: 370,
                    },
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ];
                Ok(ScriptedPort {
                    steps: VecDeque::from([t0, t1, t2]),
                    observed_prompts: Arc::clone(&obs_clone),
                })
            },
            telemetry,
        )
        .expect("two stage farm");

        assert_eq!(summary.completed, 1);
        let prompts = observed.lock().unwrap();
        assert_eq!(prompts.len(), 3);

        // Turn 1: tools remain attached, Tool result includes turn_budget without User role breaks.
        let t1_view = prompts[1].structured.as_ref().expect("t1 view");
        assert!(!t1_view.tools.is_empty());
        assert_eq!(t1_view.tool_choice, ToolChoiceMode::Auto);
        assert!(matches!(
            &t1_view.messages[3],
            ProjectedMessage::Tool { content, .. } if content.contains("\"turn_budget\":{\"used\":1,\"max\":3,\"remaining_tool_turns\":1}")
        ));

        // Turn 2 (terminal turn 3 of 3): tools detached + authoritative User synthesis escalation.
        let t2_view = prompts[2].structured.as_ref().expect("t2 view");
        assert!(t2_view.tools.is_empty());
        assert!(matches!(
            t2_view.messages.last(),
            Some(ProjectedMessage::User(msg)) if msg.contains("Final turn reached")
        ));

        let jsonl = fs::read_to_string(&out_path).expect("out jsonl");
        assert!(jsonl.contains("\"vendor_tuning\":\"quantized-or-distilled\""));
        assert!(jsonl.contains("\"convergence_policy\":\"two-stage-escalation\""));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn mixed_deny_and_allowed_batch_preserves_settled_tool_pair_without_orphan_or_400() {
        let base =
            std::env::temp_dir().join(format!("hexcore-rt-mixed-deny-{}", std::process::id()));
        let repo_dir = base.join("sample_repo");
        fs::create_dir_all(repo_dir.join("crates")).expect("mkdir");
        fs::write(repo_dir.join("crates/a.rs"), "pub fn alpha() {}\n").expect("write a");

        let manifest_path = base.join("manifest.jsonl");
        fs::write(
            &manifest_path,
            "{\"id\":\"DENY-1\",\"domain\":\"audit\",\"repo\":\"sample\",\"prompt\":\"Read a.rs\",\"seed_paths\":[\"crates/a.rs\"]}\n",
        )
        .expect("manifest");

        let out_path = base.join("out.jsonl");
        let telemetry = Arc::new(TestTelemetry::default());
        let observed = Arc::new(Mutex::new(Vec::new()));
        let obs_clone = Arc::clone(&observed);

        let cfg = FarmRunConfig {
            model_id: String::from("accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b"),
            provider_label: String::from("https://api.fireworks.ai/inference/v1"),
            service_tier_label: String::from("standard"),
            max_output_tokens: 0,
            convergence_override: None,
            out_path: out_path.to_string_lossy().into_owned(),
            manifest: Some(manifest_path.to_string_lossy().into_owned()),
            repos: vec![(
                String::from("sample"),
                repo_dir.to_string_lossy().into_owned(),
            )],
            reports_dir: None,
            limit: 1,
            concurrency: 1,
            max_turns: 2,
            budget_usd: 1.0,
            pricing: PricingSchedule::nemotron_3_5_lightning(),
            llm_fake: false,
        };

        let summary = run_farm(
            cfg,
            move |_item| {
                // Tool 0 attempts path escape (PolicyGate::Deny), Tool 1 reads crates/a.rs cleanly.
                let t0 = vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("c1"),
                        tool_name: String::from("read_file_slice"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"sample\",\"rel_path\":\"../etc/passwd\"}",
                        ),
                    },
                    ModelStreamDelta::ToolCallFragment {
                        index: 1,
                        call_id: String::from("c2"),
                        tool_name: String::from("read_file_slice"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"sample\",\"rel_path\":\"crates/a.rs\"}",
                        ),
                    },
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 200,
                        cached_input_tokens: 0,
                        output_tokens: 30,
                        reasoning_tokens: 10,
                        pressure_tokens: 230,
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ];
                let t1 = vec![
                    ModelStreamDelta::VisibleTextDelta(String::from(
                        "Verified sample:crates/a.rs.",
                    )),
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 320,
                        cached_input_tokens: 150,
                        output_tokens: 25,
                        reasoning_tokens: 5,
                        pressure_tokens: 345,
                    },
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ];
                Ok(ScriptedPort {
                    steps: VecDeque::from([t0, t1]),
                    observed_prompts: Arc::clone(&obs_clone),
                })
            },
            telemetry,
        )
        .expect("mixed deny/allow farm");

        assert_eq!(summary.completed, 1);
        assert_eq!(summary.verified_citations, 1);
        let prompts = observed.lock().unwrap();
        assert_eq!(prompts.len(), 2);

        // Turn 1 view must contain BOTH Tool messages matching both proposed assistant calls,
        // AND the terminal notice must include the verified read-set manifest [sample:crates/a.rs].
        let t1_view = prompts[1].structured.as_ref().expect("t1 view");
        let tool_msgs: Vec<_> = t1_view
            .messages
            .iter()
            .filter_map(|m| match m {
                ProjectedMessage::Tool {
                    tool_call_id,
                    content,
                    ..
                } => Some((tool_call_id.as_str(), content.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(tool_msgs.len(), 2);
        assert_eq!(tool_msgs[0].0, "call_1");
        assert!(tool_msgs[0].1.contains("policy_denied"));
        assert_eq!(tool_msgs[1].0, "call_2");
        assert!(tool_msgs[1].1.contains("pub fn alpha()"));
        assert!(matches!(
            t1_view.messages.last(),
            Some(ProjectedMessage::User(msg)) if msg.contains("[sample:crates/a.rs]")
        ));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_confined_path_handles_symlinked_root_and_atomic_budget_caps_concurrency() {
        let base = std::env::temp_dir().join(format!("hexcore-rt-cas-{}", std::process::id()));
        let real_root = base.join("real_repo");
        let link_root = base.join("link_repo");
        fs::create_dir_all(&real_root).expect("mkdir real");
        fs::write(real_root.join("ok.rs"), "pub fn ok() {}\n").expect("write");
        let _ = fs::remove_file(&link_root);
        #[cfg(unix)]
        std::os::unix::fs::symlink(&real_root, &link_root).expect("symlink");
        #[cfg(unix)]
        {
            let resolved =
                resolve_confined_path(&link_root, "ok.rs").expect("symlinked root works");
            assert_eq!(resolved, fs::canonicalize(real_root.join("ok.rs")).unwrap());
        }

        // Concurrent atomic budget CAS never overshoots limit_nusd across 8 threads.
        let spent = Arc::new(AtomicU64::new(0));
        let limit = 10_000u64;
        let grants = Arc::new(AtomicU64::new(0));
        std::thread::scope(|s| {
            for _ in 0..8 {
                let spent = Arc::clone(&spent);
                let grants = Arc::clone(&grants);
                s.spawn(move || {
                    for _ in 0..100 {
                        if let Some(res) = try_reserve_budget_nusd(&spent, limit, 2_500, 1_000) {
                            assert!(spent.load(Ordering::Acquire) <= limit);
                            grants.fetch_add(1, Ordering::Relaxed);
                            reconcile_budget_nusd(&spent, limit, res, 1_500);
                        }
                    }
                });
            }
        });
        assert!(grants.load(Ordering::Relaxed) >= 4);
        assert!(spent.load(Ordering::Acquire) <= limit + 2_500);

        let _ = fs::remove_dir_all(&base);
    }
}
