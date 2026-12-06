# Multi-Agent Topologies and Anti-Mocking Verification Gates

This specification defines the normative contracts, Rust `1.100.1` port interfaces, workspace isolation invariants, failure conditions, and asymptotic complexity bounds for HexCore Epic #23 (issues #24 and #25). It translates the progressive orchestration and adversarial verification requirements from [01-sans-io-hexagonal-architecture.md](../architecture/01-sans-io-hexagonal-architecture.md) into concrete boundaries across `hexcore-ports`, `adapters/topology`, and `adapters/verification`.

## Architectural Boundaries and Dependency Direction

Multi-agent orchestration and adversarial verification sit outside `hexcore-kernel` (named `hexcore-core` in M0 docs prior to issue #2). Keeping graphs, peer message boards, Version Control System (VCS) worktrees, and subprocess verification runners in outer adapters preserves `#![no_std]` plus `alloc` effect closure inside the kernel.

```text
hexcore-runtime (Composition Root)
  ├──► adapters/topology     ──► hexcore-ports ──► hexcore-kernel
  └──► adapters/verification ──► hexcore-ports ──► hexcore-kernel
```

Three dependency rules bind this boundary:

- **Zero lateral adapter edges.** `adapters/topology` and `adapters/verification` never import each other. Topology runners request verification exclusively through `VerificationGatePort` in `hexcore-ports`, and `hexcore-runtime` wires concrete adapters together at startup.
- **No direct kernel mutation by children.** Spawned subagents, Swarm workers, and Teamwork successors run inside separate `WorkItem` or `Turn` sessions and never mutate a parent session's `CoreState` or `SessionEvent` tree. Parents read immutable child artifacts and append explicit integration events under their own `ActiveLeaseProof`.
- **Safe Rust across ports.** `hexcore-ports` enforces `#![forbid(unsafe_code)]`, and outer adapters inherit workspace `unsafe_code = "deny"`. Neither `adapters/topology` nor `adapters/verification` requires `unsafe` blocks.

## Progressive Topology Escalation (Issue #24)

Single-turn file edits suffer pure latency and token overhead when routed through planner graphs and multi-agent message boards. HexCore therefore defaults to a single-thread loop and exposes higher coordination modes strictly as opt-in implementations of `OrchestrationTopologyPort`.

### Four Opt-In Tiers

| Tier | Context Layout | Concurrency and Workspace | Escalation / Rotation Trigger |
| :--- | :--- | :--- | :--- |
| **`SingleThread`** | Single session log; 4 primitives (`read`, `write`, `edit`, `shell` or WebAssembly script mode) | 1 active writer; `Inherit` workspace | Escalates to `PlannerExecutor` or higher only via explicit policy/caller selection |
| **`PlannerExecutor`** | Single shared conversation context; read-only Planner + fast Executor | 1 active writer; `Inherit` workspace | Escalates Executor to Planner on 2 consecutive verification failures, unexpected tool/API behavior, milestone arrival, or user `Steer` |
| **`Swarm`** | Non-coding Coordinator + clean isolated worker contexts | `N` parallel writers; `ExclusivePath` or `IsolatedWorktree`; read-only Verifiers | Zero-token idle sleep on unmentioned peers; Coordinator integrates verified branches/diffs |
| **`Teamwork`** | Phase 1 locked `PromptArtifact`; Phase 2 fresh per-milestone Orchestrator | Sentinel + Explorers (`Inherit`) + Workers (`ExclusivePath` or `IsolatedWorktree`) | Successor Orchestrator rotates between milestones from structured artifacts; gated by 4 auditors |

Upstream evaluations (for example, Google Terminal-Bench 4.0 figures citing 19% lower wall-clock completion latency and 24% lower token quota for dual-model `PlannerExecutor` splits) remain unverified external hypotheses until reproduced locally in `hexcore-runtime` against deterministic `adapters/llm-fake` baselines.

### Planner/Executor Dual-Model Escalation Contract

Inside `PlannerExecutor`, the Planner model performs read-only analysis and writes a structured `ExecutionPlan` containing explicit re-planning triggers. Routine edits and test runs execute on a lower-cost Executor model sharing the same Three-Zone prompt prefix so Zone 1 and committed Zone 2 KV-cache entries remain intact.

Control transfers back from Executor to Planner when any of four deterministic `EscalationTrigger` variants fires:

1. **`ConsecutiveVerificationFailures { count }`.** Fires when `count >= 2` within the active milestone, preventing blind edit loops by the lighter model.
2. **`UnexpectedBehavior { tool_name, reason }`.** Fires when a tool, schema, or external application programming interface (API) returns an error outside the active plan's expected failure modes.
3. **`MilestoneReached { milestone_id }`.** Fires when the Executor finishes the current milestone checklist and requires scope review or next-milestone planning.
4. **`UserSteer { request_id }`.** Fires when a live user `Steer` submission cancels queued sibling tools during Phase 9 inbox inspection.

**Failure condition.** If the Executor ignores an active trigger or re-prompts itself past `count >= 2`, the topology driver fails closed with `TopologyError::EscalationRequired` rather than allowing unbounded retry spend.

### Swarm Public Board and Zero-Token Idle Sleep

In `Swarm`, the main thread acts strictly as a non-coding Coordinator (`CoordinatorRole::ReadAndAssign`). It decomposes work into disjoint assignments and posts briefs onto an append-only public message board (`SwarmBoardPort`). Private agent-to-agent channels are forbidden so every claim, dependency question, and verification verdict stays auditable in one ordered log.

Each board entry carries a store-assigned monotonic `seq: u64`, `sender: String`, `kind: BoardMessageKind`, `mentions: Vec<String, A>` (or `broadcast: bool` for `@all`), `timestamp_ms: u64`, and bounded UTF-8 `body`. Callers submit `NewBoardMessage` without a sequence number; `SwarmBoardPort::post` acquires a short write lock on the board store, assigns `seq = len + 1`, persists `BoardMessage`, and calls `RwLockWriteGuard::downgrade` (stabilized prior to Rust `1.100.1`) so concurrent subscribers and verifiers read without blocking each other.

Idle workers must consume zero large language model (LLM) tokens and zero resident generation threads while waiting. A worker enters sleep by calling `wait_for_board(agent_id, since_seen_seq, mentions_only)`:

- **`since_seen_seq` cursor rule.** Workers pass the highest `seq` they have actually read, never the board head. Passing the head risks sleeping past a message posted while the worker was executing a turn.
- **`mentions_only` wake filter.** By default (`mentions_only = true`), the runtime parks the worker's task state externally (zero LLM calls) and wakes it only when a new entry with `seq > since_seen_seq` names `@worker_id`, `@group_prefix`, or `@all`. Workers hunting for unassigned tasks pass `mentions_only = false`.
- **Verifier ratio and stall monitor.** Dedicated read-only diff-and-test verifiers (default policy: 1 verifier per 2 to 4 active feature workers) audit commits and post findings before integration. An optional timer-driven stall monitor inspects board monotonicity and wakes only the single peer capable of unblocking a stalled dependency.

**Failure condition.** If a Swarm worker posts a status-only loop without advancing state or polls `read_board` in a tight loop instead of parking in `wait_for_board`, the Coordinator revokes its lease and terminates the worker.

### Teamwork Two-Phase Campaign and Successor Rotation

For multi-hour or multi-day scopes, `Teamwork` splits execution into two strict phases:

1. **Phase 1: Scoping Interview.** An interactive or structured scoping pass ("specify what, not how") locks acceptance checks, verification commands, workspace bounds, and an `IntegrityMode` into an immutable, content-hashed `PromptArtifact`. Phase 2 refuses to start without a valid `PromptArtifact`.
2. **Phase 2: Sentinel and Milestone Successor Rotation.** A minimal-state top-level Sentinel tracks milestone boundaries and dispatches a `ProjectOrchestrator` per milestone. Once milestone `m` clears all verification gates, the runtime terminates orchestrator `m`, snapshots only structured `PlanArtifact`, `ProgressArtifact`, and `EvidenceArtifact` records (excluding raw conversational chatter), and spawns a fresh successor orchestrator `m + 1` seeded strictly from those structured artifacts.

Rotating to a fresh successor eliminates progressive context saturation across long campaigns without mutating Zone 1 prefixes mid-milestone. Explorers run read-only (`Inherit`), while implementation Workers run under strict workspace isolation.

### Workspace Isolation and Collision Prevention

Shared mutable working trees cause silent overwrites when parallel workers edit overlapping files or run concurrent builds. Every concurrent writer spawned by `Swarm` or `Teamwork` must obtain an unforgeable `WorktreeIsolationProof` zero-sized type (ZST) token before executing mutating tools. Outer adapters implement `WorkspaceIsolatorPort` to perform version-control operations, while `hexcore-ports::topology::mint_isolation_proof` owns invariant verification and constructs `WorktreeIsolationProof` only after proving isolation:

- **`IsolationMode::Inherit { read_only }`.** Permitted only when `active_writers == 0` or when `read_only == true` (Explorers, Verifiers, Critics, Auditors).
- **`IsolationMode::ExclusivePathPartition { owned_prefixes }`.** Permitted for concurrent writers sharing one checkout only after canonicalizing every path prefix and proving pairwise disjointness across all active writers (no path `a` is a prefix of `b` and no `a == b`). Any write outside `owned_prefixes` fails inside Phase 6 runtime-value gating (`Deny`).
- **`IsolationMode::IsolatedWorktree(WorktreeSpec { backend, worktree_id, root_path, branch_or_bookmark })`.** Gives each writer an independent checkout directory and branch/bookmark. On plain Git repositories (`repo_has_jj == false`), the adapter manages `git worktree` (`VcsBackend::GitWorktree`). On colocated Jujutsu (`jj`) repositories (`repo_has_jj == true`), `mint_isolation_proof` rejects `VcsBackend::GitWorktree` with `TopologyError::ColocatedJujutsuViolation`, requiring `jj --no-pager workspace add` (`VcsBackend::JujutsuWorkspace`) to prevent index corruption.

Every active isolation lease is wrapped in Rust `1.100.1`'s `DropGuard`. On normal integration, the coordinator merges/rebases the clean worktree changes, invokes `WorkspaceIsolatorPort::teardown_worktree`, and calls `DropGuard::dismiss(guard)`. On cancellation, steering abort, or verification failure, `DropGuard` executes LIFO cleanup, forgetting the temporary workspace and removing the scratch checkout without leaving orphan branches or worktrees.

### Rust `1.100.1` Topology Port Contract (`crates/hexcore-ports/src/topology.rs`)

```rust
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use core::alloc::Allocator;
use crate::verification::CompletionProof;

/// Unforgeable ZST proving workspace writes are either single-writer,
/// path-partitioned without overlap, or isolated in a dedicated VCS worktree.
/// Constructible exclusively inside `hexcore_ports::topology::mint_isolation_proof`.
pub struct WorktreeIsolationProof {
    _private: (),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopologyTier {
    SingleThread,
    PlannerExecutor,
    Swarm,
    Teamwork,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityMode {
    Development,
    Demo,
    StrictFromScratchBenchmark,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EscalationTrigger {
    ConsecutiveVerificationFailures { count: u32 },
    UnexpectedBehavior { tool_name: String, reason: String },
    MilestoneReached { milestone_id: String },
    UserSteer { request_id: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VcsBackend {
    GitWorktree,
    JujutsuWorkspace,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeSpec {
    pub backend: VcsBackend,
    pub worktree_id: String,
    pub root_path: String,
    pub branch_or_bookmark: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedWorktree {
    pub backend: VcsBackend,
    pub worktree_id: String,
    pub root_path: String,
    pub repo_has_jj: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IsolationMode {
    Inherit { read_only: bool },
    ExclusivePathPartition { owned_prefixes: Vec<String> },
    IsolatedWorktree(WorktreeSpec),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoardMessageKind {
    Brief,
    Claim,
    Result,
    Question,
    Review,
    Done,
    Blocker,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewBoardMessage<A: Allocator = alloc::alloc::Global> {
    pub sender: String,
    pub kind: BoardMessageKind,
    pub broadcast: bool,
    pub mentions: Vec<String, A>,
    pub timestamp_ms: u64,
    pub body: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoardMessage<A: Allocator = alloc::alloc::Global> {
    pub seq: u64,
    pub sender: String,
    pub kind: BoardMessageKind,
    pub broadcast: bool,
    pub mentions: Vec<String, A>,
    pub timestamp_ms: u64,
    pub body: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MilestoneHandoffArtifact {
    pub campaign_id: String,
    pub milestone_index: u32,
    pub integrity_mode: IntegrityMode,
    pub prompt_digest: [u8; 32],
    pub plan_summary: String,
    pub progress_summary: String,
    pub evidence_digests: Vec<[u8; 32]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TopologyError {
    OverlappingPathPartition { worker_a: String, worker_b: String, conflict: String },
    EmptyPathPrefix,
    ConcurrentUnisolatedWriter,
    WorktreeCollision { worktree_id: String },
    ColocatedJujutsuViolation,
    EscalationRequired(EscalationTrigger),
    MissingPromptArtifact,
    BoardWakeCursorOutOfRange { since_seq: u64, head_seq: u64 },
    BudgetExhausted,
    BackendFailure(String),
}

pub trait WorkspaceIsolatorPort {
    type Err;

    fn prepare_worktree(&mut self, spec: &WorktreeSpec) -> Result<PreparedWorktree, Self::Err>;
    fn teardown_worktree(&mut self, worktree_id: &str) -> Result<(), Self::Err>;
}

/// Port-owned minting boundary: outer adapters cannot forge `WorktreeIsolationProof`.
pub fn mint_isolation_proof(
    mode: &IsolationMode,
    active_writers: usize,
    active_prefixes: &[String],
    active_worktrees: &[String],
    prepared: Option<&PreparedWorktree>,
) -> Result<WorktreeIsolationProof, TopologyError> {
    match mode {
        IsolationMode::Inherit { read_only: true } => Ok(WorktreeIsolationProof { _private: () }),
        IsolationMode::Inherit { read_only: false } => {
            if active_writers == 0 {
                Ok(WorktreeIsolationProof { _private: () })
            } else {
                Err(TopologyError::ConcurrentUnisolatedWriter)
            }
        }
        IsolationMode::ExclusivePathPartition { owned_prefixes } => {
            if owned_prefixes.is_empty() || owned_prefixes.iter().any(|p| p.trim().is_empty()) {
                return Err(TopologyError::EmptyPathPrefix);
            }
            let mut all: Vec<String> = active_prefixes
                .iter()
                .chain(owned_prefixes.iter())
                .map(|p| p.trim_end_matches('/').into())
                .collect();
            all.sort();
            for pair in all.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                if a == b || (b.starts_with(a.as_str()) && b.as_bytes().get(a.len()) == Some(&b'/')) {
                    return Err(TopologyError::OverlappingPathPartition {
                        worker_a: a.clone(),
                        worker_b: b.clone(),
                        conflict: b.clone(),
                    });
                }
            }
            Ok(WorktreeIsolationProof { _private: () })
        }
        IsolationMode::IsolatedWorktree(spec) => {
            if active_worktrees.iter().any(|id| id == &spec.worktree_id) {
                return Err(TopologyError::WorktreeCollision {
                    worktree_id: spec.worktree_id.clone(),
                });
            }
            let prep = prepared.ok_or_else(|| {
                TopologyError::BackendFailure(String::from("missing prepared worktree"))
            })?;
            if prep.repo_has_jj && prep.backend != VcsBackend::JujutsuWorkspace {
                return Err(TopologyError::ColocatedJujutsuViolation);
            }
            if prep.worktree_id != spec.worktree_id || prep.backend != spec.backend {
                return Err(TopologyError::BackendFailure(String::from("worktree spec mismatch")));
            }
            Ok(WorktreeIsolationProof { _private: () })
        }
    }
}

/// Core topology seam unified with Rust 1.100.1 `!` for infallible local adapters.
pub trait OrchestrationTopologyPort {
    type Err;

    fn tier(&self) -> TopologyTier;

    fn evaluate_escalation(
        &mut self,
        consecutive_failures: u32,
        trigger: Option<EscalationTrigger>,
    ) -> Result<Option<EscalationTrigger>, Self::Err>;

    fn handoff_milestone(
        &mut self,
        artifact: MilestoneHandoffArtifact,
        _completion: CompletionProof,
    ) -> Result<(), Self::Err>;
}

pub trait SwarmBoardPort {
    type Err;

    fn post(&mut self, msg: NewBoardMessage) -> Result<u64, Self::Err>;
    fn read_since(&self, since_seq: u64, limit: usize) -> Result<Vec<BoardMessage>, Self::Err>;
    fn wait_for_board(
        &self,
        agent_id: &str,
        since_seen_seq: u64,
        mentions_only: bool,
    ) -> Result<bool, Self::Err>;
}
```

## Adversarial Verification Gates and Budget Halving (Issue #25)

Multi-agent speed without independent verification amplifies hallucinated completions, mocked assertions, and silently skipped test suites. HexCore requires candidate deliverables in `Teamwork` (and opt-in verification loops in `SingleThread`, `PlannerExecutor`, and `Swarm`) to pass four sequential adversarial gates before a milestone or goal can seal.

### Four Sequential Gates

Every candidate deliverable passes sequentially through four independent evaluators running with read-only workspace access (`IsolationMode::Inherit { read_only: true }`) and fresh verification contexts:

1. **Critic (Design and Boundary Gate).** Inspects the `PromptArtifact` contract, architecture dependency direction, asymptotic complexity statement, and diff scope before or after code edits. Rejects architectural violations (such as lateral adapter imports or kernel ambient I/O) before spending test compute.
2. **Challenger (Adversarial Edge-Case Gate).** Probes the candidate with boundary inputs, concurrency races, crash-recovery replays, and seeded negative fixtures. In `hexcore-ports` and `adapters/verification`, Challenger probes verify that guardrails reject bad inputs rather than trusting happy-path unit tests.
3. **Anti-Mocking Auditor (Execution Proof Gate).** Verifies authentic execution evidence against the locked `IntegrityMode`. The auditor parses structured command receipts and raw terminal byte streams captured from anonymous OS pipes (`std::io::pipe`, Rust `1.87.0`) inside the confined OS sandbox, never trusting LLM narrative summaries.
4. **Success Auditor (End-to-End Acceptance Gate).** Reconciles every requirement in `PromptArtifact` against recorded receipts using HexCore's five-state epistemic vocabulary (`passed`, `failed`, `not_run`, `skipped`, `inconclusive`). Only when every required check records `passed` does the auditor mint `CompletionProof`.

### Integrity Mode Enforcement Rules

The Anti-Mocking Auditor distinguishes legitimate offline protocol fakes from fraudulent test evasion:

- **Protocol fakes vs. component mocks.** Using `adapters/llm-fake` to simulate upstream LLM HTTP/SSE endpoints offline at `$0` quota is permitted and required for routine tests. Mocking, stubbing, or bypassing the *system under test* (for example, faking a pass verdict on `cargo test`, substituting a no-op sandbox, or asserting `true` without exercising the target function) is rejected under every mode.
- **`IntegrityMode::Development`.** Requires real compiler, linter, and unit/integration test outputs captured from anonymous OS pipes. Rejects unexecuted `not_run` checks reported as `passed`, silent `#[ignore]` additions, weakened assertions, and hardcoded expected outputs in test helpers.
- **`IntegrityMode::Demo`.** Enforces all `Development` rules plus end-to-end execution of the demonstrated user flow with non-stubbed outputs and observable artifact captures.
- **`IntegrityMode::StrictFromScratchBenchmark`.** Enforces all `Demo` rules while rejecting cached answer tables, pre-seeded workspace patches, modified harness assertions, or leaked ground-truth fixtures. Execution must build and run cleanly from an isolated clean checkout.

### Goal-Mode Stop-Hook Interceptor and Stateless Retries

In single-agent Goal Mode (equivalent to Strands `GoalLoop` and Antigravity Goal Mode), Phase 9 of the `hexcore-kernel` step loop intercepts any `StepOutcome::ClaimComplete` before the step seals:

1. If no `CompletionProof` accompanies the completion claim, the stop-hook blocks exit and dispatches the candidate through the four verification gates (or the configured programmatic validators).
2. On rejection, the driver may trigger a **stateless retry**: it restores conversational working state to the pre-run checkpoint snapshot while preserving monotonic retry budgets, attempt sequence IDs, and cumulative cost counters in outer ledger state.
3. If the remaining retry budget reaches `0`, the loop terminates with `GateDecision::Exhausted` (`failed` or `inconclusive`), never `passed`.

### Mathematical Proof of `floor(log2(b))` Budget-Halving Termination

Unbounded verification-fix loops burn arbitrary quota on unsolvable tasks. HexCore enforces deterministic termination via a non-`Copy` `HalvingBudget` state machine that halves the remaining correction budget on every verification rejection.

**Definition.** Let $b \in \mathbb{Z}_{\ge 0}$ be the initial correction budget configured for a milestone or Goal-Mode run. Let $r_0 = b$ denote the budget entering initial verification (round $0$). Whenever verification fails at round $k \ge 0$, the budget transition updates:

$$r_{k+1} = \lfloor r_k / 2 \rfloor$$

A correction round $k \ge 1$ is granted if and only if $r_k \ge 1$. When $r_k = 0$, execution halts immediately with `TopologyError::BudgetExhausted`.

**Theorem (Worst-Case Round Bound).** For any initial budget $b \ge 1$, the verifier grants at most $\lfloor \log_2 b \rfloor$ correction rounds after the initial candidate fails, and at most $1 + \lfloor \log_2 b \rfloor$ total verification passes. For $b = 0$, zero correction rounds are granted.

**Proof.**
1. For $b = 0$, $r_1 = \lfloor 0 / 2 \rfloor = 0 < 1$, so zero correction rounds execute.
2. For $b \ge 1$, we prove by induction on $k \ge 0$ that $r_k = \lfloor b / 2^k \rfloor$:
   - *Base case ($k = 0$):* $r_0 = b = \lfloor b / 2^0 \rfloor$.
   - *Inductive step:* Assume $r_k = \lfloor b / 2^k \rfloor$. Express $b = q \cdot 2^k + m$ with $q = \lfloor b / 2^k \rfloor \ge 0$ and $0 \le m < 2^k$. Then $q = 2q' + s$ for $s \in \{0, 1\}$, so $r_{k+1} = \lfloor q / 2 \rfloor = q'$. Meanwhile $b = q' \cdot 2^{k+1} + (s \cdot 2^k + m)$ where $0 \le s \cdot 2^k + m < 2^k + 2^k = 2^{k+1}$, giving $\lfloor b / 2^{k+1} \rfloor = q' = r_{k+1}$.
3. Correction round $k \ge 1$ executes if and only if $r_k \ge 1$, which holds if and only if $\lfloor b / 2^k \rfloor \ge 1$, equivalently $2^k \le b$, equivalently $k \le \lfloor \log_2 b \rfloor$.
4. Thus the largest valid correction round index is $\lfloor \log_2 b \rfloor$. At $k = \lfloor \log_2 b \rfloor + 1$, $2^k > b$, so $r_k = 0$ and the loop terminates unconditionally. $\square$

**Corollary (Cumulative Retry Spend Ceiling).** If each correction round $k \ge 1$ is capped at spending at most $r_k$ units of budget (tokens, steps, or wall-clock units), total correction spend across all rejected rounds satisfies:

$$\sum_{k=1}^{\lfloor \log_2 b \rfloor} r_k \le \sum_{k=1}^{\infty} \frac{b}{2^k} = b$$

Even under worst-case repeated failures, total correction cost never exceeds $b$ and correction rounds grow logarithmically (`b = 1024` terminates in at most `10` correction rounds; `b = 64` in at most `6`).

**Implementation rule.** `HalvingBudget` computes `self.remaining >>= 1` via unsigned bit shift (`O(1)` time, zero floating-point rounding drift) inside a non-`Copy`, non-`Clone` struct owned exclusively by `adapters/verification`. Candidate workers can inspect `remaining()` read-only, never reset or increment it.

### Verification Gate Port Contract (`crates/hexcore-ports/src/verification.rs`)

Outer verification adapters (`adapters/verification`) execute stage probes and return raw `VerificationReport` values via `VerificationGatePort`, while `hexcore-ports::verification::seal_verification` owns deterministic receipt validation, budget halving, and `CompletionProof` minting. This boundary prevents an adapter bug from minting `CompletionProof` when receipts contain `NotRun` or unconfined executions.

```rust
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use crate::topology::IntegrityMode;

/// Unforgeable ZST proving all required verification gates passed under
/// the active `IntegrityMode` before sealing a milestone or Goal-Mode run.
/// Constructible exclusively inside `hexcore_ports::verification::seal_verification`.
pub struct CompletionProof {
    _private: (),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckStatus {
    Passed,
    Failed,
    NotRun,
    Skipped,
    Inconclusive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateStage {
    Critic,
    Challenger,
    AntiMockingAuditor,
    SuccessAuditor,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalReceipt {
    pub command: String,
    pub exit_code: i32,
    pub stdout_digest: [u8; 32],
    pub stderr_digest: [u8; 32],
    pub sandbox_confined: bool,
    pub status: CheckStatus,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateRejection {
    pub stage: GateStage,
    pub reason: String,
    pub failing_receipts: Vec<TerminalReceipt>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationReport {
    pub critic_passed: bool,
    pub challenger_passed: bool,
    pub anti_mocking_passed: bool,
    pub required_checks_passed: bool,
    pub rejection: Option<GateRejection>,
    pub receipts: Vec<TerminalReceipt>,
}

pub enum GateDecision {
    Accepted(CompletionProof),
    Rejected {
        rejection: GateRejection,
        remaining_budget: u64,
    },
    Exhausted {
        final_rejection: GateRejection,
    },
}

/// Non-Clone budget tracker enforcing r_{k+1} = floor(r_k / 2).
#[derive(Debug, PartialEq, Eq)]
pub struct HalvingBudget {
    initial: u64,
    remaining: u64,
    rounds_used: u32,
}

impl HalvingBudget {
    pub const fn new(initial: u64) -> Self {
        Self { initial, remaining: initial, rounds_used: 0 }
    }

    pub const fn initial(&self) -> u64 {
        self.initial
    }

    pub const fn remaining(&self) -> u64 {
        self.remaining
    }

    pub const fn rounds_used(&self) -> u32 {
        self.rounds_used
    }

    /// Halves remaining budget on rejection; returns None when exhausted.
    pub fn on_rejection(&mut self) -> Option<u64> {
        self.remaining >>= 1;
        if self.remaining == 0 {
            None
        } else {
            self.rounds_used += 1;
            Some(self.remaining)
        }
    }
}

pub trait VerificationGatePort {
    type Err;

    fn evaluate_stages(
        &mut self,
        integrity_mode: IntegrityMode,
        receipts: &[TerminalReceipt],
    ) -> Result<VerificationReport, Self::Err>;
}

/// Port-owned minting boundary: validates receipts + stage results and halves budget on failure.
pub fn seal_verification(
    integrity_mode: IntegrityMode,
    report: VerificationReport,
    budget: &mut HalvingBudget,
) -> GateDecision {
    let valid_receipts = !report.receipts.is_empty()
        && report.receipts.iter().all(|r| {
            let confined_ok = match integrity_mode {
                IntegrityMode::Development => true,
                IntegrityMode::Demo | IntegrityMode::StrictFromScratchBenchmark => {
                    r.sandbox_confined
                }
            };
            !r.command.trim().is_empty()
                && r.exit_code == 0
                && r.status == CheckStatus::Passed
                && confined_ok
        });

    let accepted = report.critic_passed
        && report.challenger_passed
        && report.anti_mocking_passed
        && report.required_checks_passed
        && report.rejection.is_none()
        && valid_receipts;

    if accepted {
        return GateDecision::Accepted(CompletionProof { _private: () });
    }

    let rejection = report.rejection.unwrap_or_else(|| GateRejection {
        stage: if !report.critic_passed {
            GateStage::Critic
        } else if !report.challenger_passed {
            GateStage::Challenger
        } else if !report.anti_mocking_passed || !valid_receipts {
            GateStage::AntiMockingAuditor
        } else {
            GateStage::SuccessAuditor
        },
        reason: String::from("verification stage or receipt invariant failed"),
        failing_receipts: report
            .receipts
            .into_iter()
            .filter(|r| r.status != CheckStatus::Passed || r.exit_code != 0)
            .collect(),
    });

    match budget.on_rejection() {
        Some(remaining_budget) => GateDecision::Rejected {
            rejection,
            remaining_budget,
        },
        None => GateDecision::Exhausted {
            final_rejection: rejection,
        },
    }
}
```

## Time and Space Complexity

Complexity bounds below use concrete dimensions. `P` is total owned path prefixes across workers; `N` is Swarm board messages (`B` bytes per message, `K` messages returned); `R` is terminal receipts (`L` total captured pipe bytes); `A` is bytes in structured handoff artifacts; and `b` is initial verification budget (`T_gate` per gate pass).

| Operation | Worst-Case Time | Amortized Time | Space Complexity | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Planner/Executor escalation check** | `O(1)` | `O(1)` | `O(1)` | Integer counter compare and exhaustive `match` on `EscalationTrigger`. |
| **Swarm board `post`** | `O(N + B)` (vector resize) | `O(B)` (copy message bytes) | `O(N * B_avg)` total log | Short write lock downgraded via `RwLockWriteGuard::downgrade` after push. |
| **Swarm board `read_since` / `wait_for_board`** | `O(log N + K)` | `O(1)` when `since_seq == head_seq` | `O(K * B_avg)` for `K` returned messages | Direct index slice from monotonic `seq`; zero token cost while parked. |
| **Exclusive path-partition check** | `O(P log P)` | `O(P log P)` | `O(P)` | Sort canonicalized prefixes and check adjacent `starts_with` pairs; avoids `O(P^2)` all-pairs scans. |
| **Isolated worktree setup / teardown** | `O(F_repo)` (VCS checkout tree) | `O(F_repo)` | `O(1)` host memory + disk tree | `DropGuard` guarantees LIFO cleanup; zero resident memory when idle. |
| **Teamwork successor rotation** | `O(A)` | `O(A)` | `O(A)` | Constant in raw prior chat length; depends only on bounded handoff artifact bytes `A`. |
| **Anti-Mocking receipt audit** | `O(R + L)` | `O(R + L)` | `O(R + max_line)` | Single linear scan over `R` receipts and `L` pipe bytes without regex backtracking. |
| **Budget-halving verification loop** | `O((1 + floor(log2 b)) * T_gate)` | `O(T_gate)` on first-pass accept | `O(1)` budget state | `HalvingBudget::on_rejection` is `O(1)` bit shift; guaranteed termination in `<= floor(log2 b)` retries. |

## Verification Strategy (Offline, `$0` Live LLM Spend)

Phase B implementations in `crates/hexcore-ports` and `adapters/verification` will verify every invariant offline using deterministic `adapters/llm-fake` scripts and property tests:

- **Escalation state tests.** Drive `PlannerExecutor` through two consecutive mocked tool/test failures, unexpected tool errors, milestone arrivals, and `Steer` interruptions; assert deterministic `EscalationTrigger` emission and fail-closed `EscalationRequired` on ignored triggers.
- **Swarm sleep and cursor tests.** Verify `wait_for_board` returns `false` (zero wakeups) for unmentioned posts under `mentions_only = true`, wakes on `@worker_id` and `@all`, and catches posts arriving while a worker executes when `since_seen_seq < head_seq`.
- **Worktree and path-partition negative probes.** Inject overlapping prefixes (`src/` vs. `src/ports/`) and simulated colocated `.jj` + `git worktree` calls; assert both fail closed without minting `WorktreeIsolationProof`.
- **Budget-halving property check.** Exhaustively test `HalvingBudget::new(b)` for `b` in `0..=65_536` and randomized `u64` values, confirming `rounds_used <= floor(log2(b))` and `rounds_used == 0` when `b <= 1`.
- **Anti-Mocking Auditor negative probes.** Feed receipts containing `NotRun` marked as completed, stubbed assertions, and unconfined (`sandbox_confined == false`) runs across `Development`, `Demo`, and `StrictFromScratchBenchmark` modes; confirm rejection prior to `CompletionProof`.
