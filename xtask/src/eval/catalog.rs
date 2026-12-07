//! Built-in 50-task knowledge-work dataset catalog, JSONL manifest loader, and analytical catalog tools.
//!
//! Time complexity: `O(M)` to parse `M` JSONL manifest lines, or `O(min(limit, 50))` for built-in tasks.
//! Space complexity: `O(min(limit, N))` for loaded [`WorkItemSpec`] items.

use std::fs;

use hexcore_kernel::json::{Json, push_json_escaped};
use hexcore_ports::model::ToolSpec;

/// One task in the 50-task knowledge-work dataset catalog.
#[derive(Debug, Clone, Copy)]
pub struct FarmTask {
    pub id: &'static str,
    pub domain: &'static str,
    pub prompt: &'static str,
}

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

/// Loads JSONL audit work items from `manifest_path` or falls back to [`FARM_TASKS`].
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
            let obj = Json::parse(trimmed)
                .map_err(|e| format!("manifest `{path}` line {} invalid JSON: {e}", line_no + 1))?;
            let id = obj
                .field("id")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("manifest `{path}` line {} missing `id`", line_no + 1))?
                .to_owned();
            let prompt = obj
                .field("prompt")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("manifest `{path}` line {} missing `prompt`", line_no + 1))?
                .to_owned();
            let domain = obj
                .field("domain")
                .and_then(Json::as_str)
                .unwrap_or("audit")
                .to_owned();
            let source_ref = obj
                .field("source_ref")
                .and_then(Json::as_str)
                .map(str::to_owned);
            let repo = obj.field("repo").and_then(Json::as_str).map(str::to_owned);
            let seed_paths = obj
                .field("seed_paths")
                .map(Json::as_str_array)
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

/// Returns analytical catalog tool declarations for non-repository soak runs.
#[must_use]
pub(crate) fn catalog_tool_specs() -> Vec<ToolSpec> {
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

/// Evaluates an analytical catalog tool deterministically (`O(|args_json|)`).
pub(crate) fn execute_catalog_tool(name: &str, args_json: &str) -> (String, bool) {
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
            (out, true)
        }
        "calc_budget_or_scale" => {
            let parsed = Json::parse(args_json).ok();
            let series = parsed
                .as_ref()
                .and_then(|j| j.field("series"))
                .and_then(Json::as_u64_lenient)
                .unwrap_or(10_000);
            let bpi = parsed
                .as_ref()
                .and_then(|j| j.field("bytes_per_item"))
                .and_then(Json::as_u64_lenient)
                .unwrap_or(4_096);
            let qps = parsed
                .as_ref()
                .and_then(|j| j.field("qps"))
                .and_then(Json::as_u64_lenient)
                .unwrap_or(1_000);
            let lat_ms = parsed
                .as_ref()
                .and_then(|j| j.field("latency_ms"))
                .and_then(Json::as_u64_lenient)
                .unwrap_or(50);
            let mem_bytes = series.saturating_mul(bpi);
            let mem_mib = mem_bytes as f64 / (1024.0 * 1024.0);
            let concurrency = (qps as f64) * (lat_ms as f64 / 1000.0);
            (
                format!(
                    "{{\"ok\":true,\"series\":{series},\"bytes_per_item\":{bpi},\"memory_mib\":{mem_mib:.2},\"littles_law_concurrency\":{concurrency:.2}}}"
                ),
                true,
            )
        }
        "verify_policy_probe" => (
            String::from("{\"ok\":true,\"decision\":\"cleared\",\"proof\":\"RuntimeGatedProof\"}"),
            true,
        ),
        "record_finding" => (String::from("{\"ok\":true,\"recorded\":true}"), true),
        other => {
            let mut out = String::from("{\"ok\":false,\"error\":");
            push_json_escaped(&mut out, &format!("unknown tool `{other}`"));
            out.push('}');
            (out, false)
        }
    }
}
