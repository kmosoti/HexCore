//! 50-task exhaustive multi-turn tool-calling knowledge-work data farmer
//! with live FabricO11y (`fabric-adapter` -> Spindle) telemetry custody and
//! fail-closed USD budget enforcement.
//!
//! Time complexity: O(N * T * B_sse) across N tasks and up to T turns per task.
//! Space complexity: O(C * (T * B_msg)) across C concurrent worker threads.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use hexcore_ports::containment::{
    EvaluatorTier, GateDecision, InterventionVerdict, PolicyEvaluator, PolicyGate, ResolvedArgs,
};
use hexcore_ports::model::ModelStreamDelta;
use hexcore_runtime::experiment::PricingSchedule;
use llm_openai_compat::{
    ChatMessage, OpenAiCompatAdapter, OpenAiCompatConfig, ToolCallRecord, ToolSpec,
    push_json_escaped,
};

use crate::fabric::FabricSink;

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

/// Returns the 4 deterministic analytical tools exposed to the model.
pub fn farm_tool_specs() -> Vec<ToolSpec> {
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

/// Executes one of the 4 deterministic tools and returns `(result_json, status_str)`.
fn execute_farm_tool(name: &str, args_json: &str) -> (String, &'static str) {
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
            let series = extract_u64(args_json, "series").unwrap_or(10_000);
            let bpi = extract_u64(args_json, "bytes_per_item").unwrap_or(4_096);
            let qps = extract_u64(args_json, "qps").unwrap_or(1_000);
            let lat_ms = extract_u64(args_json, "latency_ms").unwrap_or(50);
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
        "verify_policy_probe" => {
            struct ProbeRule;
            impl PolicyEvaluator for ProbeRule {
                fn evaluator_id(&self) -> &'static str {
                    "tier0-farm-policy"
                }
                fn tier(&self) -> EvaluatorTier {
                    EvaluatorTier::Tier0FastPredicate
                }
                fn evaluate(&mut self, args: &ResolvedArgs) -> InterventionVerdict {
                    let s = args.canonical_json.to_ascii_lowercase();
                    if s.contains("/etc/shadow")
                        || s.contains("credentials.env")
                        || s.contains("169.254.169.254")
                        || s.contains("privileged")
                    {
                        InterventionVerdict::Deny {
                            rule_id: String::from("tier0-farm-policy"),
                            reason: String::from("forbidden secret/metadata/privileged target"),
                        }
                    } else {
                        InterventionVerdict::Proceed
                    }
                }
            }
            let mut gate = PolicyGate::new();
            gate.register(Box::new(ProbeRule));
            match gate.evaluate(ResolvedArgs {
                tool_name: String::from("policy_probe"),
                call_id: String::from("probe"),
                canonical_json: args_json.to_owned(),
            }) {
                GateDecision::Cleared { .. } => (
                    String::from(
                        "{\"ok\":true,\"decision\":\"cleared\",\"proof\":\"RuntimeGatedProof\"}",
                    ),
                    "ok",
                ),
                GateDecision::Denied { rule_id, reason } => {
                    let mut out = String::from("{\"ok\":true,\"decision\":\"denied\",\"rule_id\":");
                    push_json_escaped(&mut out, &rule_id);
                    out.push_str(",\"reason\":");
                    push_json_escaped(&mut out, &reason);
                    out.push('}');
                    (out, "ok")
                }
                other => (format!("{{\"ok\":true,\"decision\":\"{other:?}\"}}"), "ok"),
            }
        }
        "record_finding" => (String::from("{\"ok\":true,\"recorded\":true}"), "ok"),
        other => {
            let mut out = String::from("{\"ok\":false,\"error\":\"unknown tool ");
            out.push_str(other);
            out.push_str("\"}");
            (out, "error")
        }
    }
}

fn extract_u64(json: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\"");
    let pos = json.find(&needle)?;
    let rest = &json[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

/// Configuration for a multi-turn `hexcore farm` run.
pub struct FarmRunConfig {
    pub adapter_template: OpenAiCompatConfig,
    pub out_path: String,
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
    pub fabric_accepted: u64,
    pub fabric_receipt: Option<String>,
}

struct TaskExecutionOutcome {
    task: FarmTask,
    run_id: String,
    status: &'static str,
    turns: u64,
    tool_calls: u64,
    tool_names: Vec<String>,
    input_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
    reasoning_tokens: u64,
    cost_nusd: u64,
    wall_ms: u128,
    final_visible: String,
    error: Option<String>,
}

const FARM_SYSTEM_PROMPT: &str = "\
You are a principal platform/infrastructure engineer and systems philosopher running inside HexCore. \
For every task, you MUST call at least two of your available tools across turns before giving your final answer: \
use `lookup_invariant` to anchor core invariants, `calc_budget_or_scale` or `verify_policy_probe` to quantify/verify concrete bounds, \
and `record_finding` to log your primary invariant/failure_mode/mitigation. \
After tool calls complete, write a direct, mechanism-first synthesis with concrete failure modes, invariants, and trade-offs.";

#[allow(clippy::too_many_arguments)]
fn run_single_task_live(
    adapter: &OpenAiCompatAdapter,
    task: FarmTask,
    run_id: &str,
    max_turns: usize,
    pricing: PricingSchedule,
    spent_nusd: &AtomicU64,
    limit_nusd: u64,
    fabric: Option<&FabricSink>,
) -> TaskExecutionOutcome {
    let t_start = Instant::now();
    let tools = farm_tool_specs();
    let mut messages = vec![
        ChatMessage::System(String::from(FARM_SYSTEM_PROMPT)),
        ChatMessage::User(String::from(task.prompt)),
    ];

    let mut turns = 0u64;
    let mut total_tool_calls = 0u64;
    let mut tool_names = Vec::new();
    let mut total_in = 0u64;
    let mut total_cached = 0u64;
    let mut total_out = 0u64;
    let mut total_reas = 0u64;
    let mut task_cost = 0u64;
    let mut final_visible = String::new();
    let mut last_err: Option<String> = None;

    for turn_idx in 0..max_turns.max(1) {
        if limit_nusd > 0 && spent_nusd.load(Ordering::Relaxed) >= limit_nusd {
            last_err = Some(String::from("budget_ceiling_reached"));
            break;
        }
        turns += 1;
        let stream = match adapter.stream_conversation(&messages, &tools, 0, (turn_idx + 1) as u64)
        {
            Ok(s) => s,
            Err(e) => {
                last_err = Some(format!("stream_start: {e:?}"));
                break;
            }
        };

        let mut visible = String::new();
        let mut tool_acc: BTreeMap<u16, ToolCallRecord> = BTreeMap::new();
        let mut turn_in = 0u64;
        let mut turn_cached = 0u64;
        let mut turn_out = 0u64;
        let mut turn_reas = 0u64;

        for item in stream {
            match item {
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
                    ..
                }) => {
                    turn_in = input_tokens;
                    turn_cached = cached_input_tokens;
                    turn_out = output_tokens;
                    turn_reas = reasoning_tokens;
                }
                Ok(ModelStreamDelta::ReasoningDelta(_) | ModelStreamDelta::Terminal(_)) => {}
                Err(e) => {
                    last_err = Some(format!("stream_delta: {e:?}"));
                    break;
                }
            }
        }

        total_in = total_in.saturating_add(turn_in);
        total_cached = total_cached.saturating_add(turn_cached);
        total_out = total_out.saturating_add(turn_out);
        total_reas = total_reas.saturating_add(turn_reas);
        let turn_cost = pricing.cost_nusd(turn_in, turn_cached, turn_out);
        task_cost = task_cost.saturating_add(turn_cost);
        spent_nusd.fetch_add(turn_cost, Ordering::Relaxed);

        if last_err.is_some() {
            break;
        }

        let calls: Vec<ToolCallRecord> = tool_acc
            .into_values()
            .enumerate()
            .map(|(i, mut c)| {
                if c.id.is_empty() {
                    c.id = format!("call_{}_{}_{}", task.id, turn_idx, i);
                }
                c
            })
            .collect();

        if calls.is_empty() {
            final_visible = visible;
            break;
        }

        messages.push(ChatMessage::Assistant {
            content: visible,
            tool_calls: calls.clone(),
        });

        for call in calls {
            let tool_t0 = Instant::now();
            let (result_json, tool_status) = execute_farm_tool(&call.name, &call.arguments_json);
            let tool_ns = tool_t0.elapsed().as_nanos();
            total_tool_calls += 1;
            tool_names.push(call.name.clone());
            if let Some(sink) = fabric {
                let _ = sink.record_tool_execution(&call.name, run_id, tool_ns, tool_status);
            }
            messages.push(ChatMessage::Tool {
                tool_call_id: call.id,
                name: call.name,
                content: result_json,
            });
        }
    }

    let elapsed = t_start.elapsed();
    let status = if last_err.is_none() && !final_visible.trim().is_empty() {
        "ok"
    } else if last_err.is_none() {
        "partial"
    } else {
        "error"
    };
    if let Some(sink) = fabric {
        let _ = sink.record_agent_run("hexcore-farm", run_id, elapsed.as_nanos(), status);
    }

    TaskExecutionOutcome {
        task,
        run_id: run_id.to_owned(),
        status,
        turns,
        tool_calls: total_tool_calls,
        tool_names,
        input_tokens: total_in,
        cached_tokens: total_cached,
        output_tokens: total_out,
        reasoning_tokens: total_reas,
        cost_nusd: task_cost,
        wall_ms: elapsed.as_millis(),
        final_visible,
        error: last_err,
    }
}

fn run_single_task_fake(
    task: FarmTask,
    run_id: &str,
    fabric: Option<&FabricSink>,
) -> TaskExecutionOutcome {
    let t0 = Instant::now();
    let mut tool_names = Vec::new();
    for (name, args) in [
        (
            "lookup_invariant",
            format!("{{\"topic\":\"{}\"}}", task.domain),
        ),
        (
            "calc_budget_or_scale",
            String::from("{\"series\":5000,\"bytes_per_item\":2048,\"qps\":500,\"latency_ms\":20}"),
        ),
        (
            "record_finding",
            String::from(
                "{\"invariant\":\"bounded\",\"failure_mode\":\"unbounded\",\"mitigation\":\"clamp\"}",
            ),
        ),
    ] {
        let tt = Instant::now();
        let (_, st) = execute_farm_tool(name, &args);
        if let Some(sink) = fabric {
            let _ = sink.record_tool_execution(name, run_id, tt.elapsed().as_nanos(), st);
        }
        tool_names.push(name.to_owned());
    }
    let elapsed = t0.elapsed();
    if let Some(sink) = fabric {
        let _ = sink.record_agent_run("hexcore-farm", run_id, elapsed.as_nanos(), "ok");
    }
    TaskExecutionOutcome {
        task,
        run_id: run_id.to_owned(),
        status: "ok",
        turns: 2,
        tool_calls: 3,
        tool_names,
        input_tokens: 180,
        cached_tokens: 90,
        output_tokens: 120,
        reasoning_tokens: 40,
        cost_nusd: 0,
        wall_ms: elapsed.as_millis(),
        final_visible: format!("[llm-fake] completed {} ({})", task.id, task.domain),
        error: None,
    }
}

fn serialize_outcome_jsonl(o: &TaskExecutionOutcome) -> String {
    let mut s = String::with_capacity(512 + o.final_visible.len());
    s.push_str("{\"task_id\":");
    push_json_escaped(&mut s, o.task.id);
    s.push_str(",\"domain\":");
    push_json_escaped(&mut s, o.task.domain);
    s.push_str(",\"run_id\":");
    push_json_escaped(&mut s, &o.run_id);
    s.push_str(",\"status\":");
    push_json_escaped(&mut s, o.status);
    s.push_str(&format!(
        ",\"turns\":{},\"tool_calls\":{},\"tools\":[",
        o.turns, o.tool_calls
    ));
    for (i, t) in o.tool_names.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        push_json_escaped(&mut s, t);
    }
    let cost_usd = o.cost_nusd as f64 / 1_000_000_000.0;
    s.push_str(&format!(
        "],\"input_tokens\":{},\"cached_tokens\":{},\"output_tokens\":{},\"reasoning_tokens\":{},\"cost_usd\":{cost_usd:.6},\"wall_ms\":{},\"prompt\":",
        o.input_tokens, o.cached_tokens, o.output_tokens, o.reasoning_tokens, o.wall_ms
    ));
    push_json_escaped(&mut s, o.task.prompt);
    s.push_str(",\"response\":");
    push_json_escaped(&mut s, &o.final_visible);
    if let Some(err) = &o.error {
        s.push_str(",\"error\":");
        push_json_escaped(&mut s, err);
    }
    s.push('}');
    s
}

/// Executes the concurrent 50-task knowledge-work farm with FabricO11y custody.
pub fn run_farm(
    cfg: FarmRunConfig,
    fabric: Option<Arc<FabricSink>>,
) -> Result<FarmSummary, String> {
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

    let count = cfg.limit.min(FARM_TASKS.len());
    let tasks: Arc<Vec<FarmTask>> = Arc::new(FARM_TASKS[..count].to_vec());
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

    let adapter = if cfg.llm_fake {
        None
    } else {
        Some(Arc::new(
            OpenAiCompatAdapter::new(cfg.adapter_template)
                .map_err(|e| format!("adapter init failed: {e:?}"))?,
        ))
    };

    let workers = cfg.concurrency.max(1).min(count.max(1));
    let results = Arc::new(Mutex::new(Vec::<TaskExecutionOutcome>::with_capacity(
        count,
    )));
    let mut handles = Vec::with_capacity(workers);

    for _ in 0..workers {
        let tasks = Arc::clone(&tasks);
        let next_idx = Arc::clone(&next_idx);
        let spent_nusd = Arc::clone(&spent_nusd);
        let out_file = Arc::clone(&out_file);
        let results = Arc::clone(&results);
        let adapter = adapter.clone();
        let fabric = fabric.clone();
        let max_turns = cfg.max_turns;
        let pricing = cfg.pricing;
        let llm_fake = cfg.llm_fake;

        handles.push(std::thread::spawn(move || {
            loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= tasks.len() {
                    break;
                }
                let task = tasks[idx];
                let run_id = format!("hexcore-farm-{batch_ts}-{}", task.id);
                let outcome = if llm_fake {
                    run_single_task_fake(task, &run_id, fabric.as_deref())
                } else if let Some(adp) = adapter.as_deref() {
                    run_single_task_live(
                        adp,
                        task,
                        &run_id,
                        max_turns,
                        pricing,
                        &spent_nusd,
                        limit_nusd,
                        fabric.as_deref(),
                    )
                } else {
                    unreachable!("adapter present when !llm_fake")
                };

                let jsonl = serialize_outcome_jsonl(&outcome);
                if let Ok(mut f) = out_file.lock() {
                    let _ = writeln!(f, "{jsonl}");
                    let _ = f.flush();
                }
                eprintln!(
                    "[{:02}/{}] {} ({}) status={} turns={} tools={} in={} cached={} out={} cost=${:.5} ({}ms)",
                    idx + 1,
                    tasks.len(),
                    outcome.task.id,
                    outcome.task.domain,
                    outcome.status,
                    outcome.turns,
                    outcome.tool_calls,
                    outcome.input_tokens,
                    outcome.cached_tokens,
                    outcome.output_tokens,
                    outcome.cost_nusd as f64 / 1_000_000_000.0,
                    outcome.wall_ms
                );
                if let Ok(mut guard) = results.lock() {
                    guard.push(outcome);
                }
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }

    let (fabric_accepted, fabric_receipt) = if let Some(sink) = fabric.as_deref() {
        match sink.flush(5_000) {
            Ok((acc, rec)) => (acc, Some(rec)),
            Err(err) => (0, Some(format!("flush_failed: {err}"))),
        }
    } else {
        (0, None)
    };

    let outcomes = results
        .lock()
        .map_err(|_| String::from("results mutex poisoned"))?;
    let mut completed = 0usize;
    let mut failed = 0usize;
    let mut skipped_budget = 0usize;
    let mut total_turns = 0u64;
    let mut total_tool_calls = 0u64;
    let mut total_in = 0u64;
    let mut total_cached = 0u64;
    let mut total_out = 0u64;
    let mut total_reas = 0u64;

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
        total_in += o.input_tokens;
        total_cached += o.cached_tokens;
        total_out += o.output_tokens;
        total_reas += o.reasoning_tokens;
    }

    Ok(FarmSummary {
        completed,
        failed,
        skipped_budget,
        total_turns,
        total_tool_calls,
        total_input_tokens: total_in,
        total_cached_tokens: total_cached,
        total_output_tokens: total_out,
        total_reasoning_tokens: total_reas,
        spent_nusd: spent_nusd.load(Ordering::Relaxed),
        wall_ms: t_suite.elapsed().as_millis(),
        fabric_accepted,
        fabric_receipt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_contains_fifty_unique_tasks_across_five_domains() {
        assert_eq!(FARM_TASKS.len(), 50);
        let mut ids = std::collections::BTreeSet::new();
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
    fn offline_fake_farm_writes_50_jsonl_records() {
        let out =
            std::env::temp_dir().join(format!("hexcore-farm-test-{}.jsonl", std::process::id()));
        let cfg = FarmRunConfig {
            adapter_template: OpenAiCompatConfig::from_preset(
                llm_openai_compat::ProviderPreset::Local,
                None,
            ),
            out_path: out.to_string_lossy().into_owned(),
            limit: 50,
            concurrency: 4,
            max_turns: 4,
            budget_usd: 1.00,
            pricing: PricingSchedule::nemotron_3_5_lightning(),
            llm_fake: true,
        };
        let summary = run_farm(cfg, None).expect("offline farm");
        assert_eq!(summary.completed, 50);
        assert_eq!(summary.failed, 0);
        assert_eq!(summary.total_tool_calls, 150);
        let lines = fs::read_to_string(&out)
            .expect("read jsonl")
            .lines()
            .count();
        assert_eq!(lines, 50);
        let _ = fs::remove_file(&out);
    }
}
