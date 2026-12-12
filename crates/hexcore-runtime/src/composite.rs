//! Single-brain multi-agent workflow composite runner (`Slice S6`).
//!
//! Drives the pure Sans-I/O [`DagScheduler`] (`adapters/topology`) over standard
//! [`PersistentSession`] worker instances (`hexcore-runtime::session`) so every
//! workflow composite (`Generalist`, `Planning`, `Research`, `Engineering`, `BoundedRsi`)
//! executes strictly through the 9-phase `hexcore_kernel::step` loop with:
//! - Tier-0 `PolicyGate` enforcement of constitutional write-denies and disjoint path partitions,
//! - `HalvingBudget` (`floor(log2(b))`) intra-node retry bounds,
//! - Grounded-only (`Observed` / `Verified`) `WarrantedFacts` propagation across edges,
//! - Optional `WalLedgerStore` per-worker durability and `SwarmBoardPort` coordination,
//! - Unforgeable `CompletionProof` verification and digest-bound `ParkForHumanConfirm`.
//!
//! Time complexity: `O(sum_{v in V} (1 + floor(log2(b_v))) * T_session(v))` with guaranteed termination.
//! Space complexity: `O(V + E + F_grounded)` bounded by `MAX_WORKFLOW_DAG_WIDTH <= 4`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;

use hexcore_kernel::json::Json;
use hexcore_kernel::telemetry::TokenBreakdown;
use hexcore_memory::WalLedgerStore;
use hexcore_ports::containment::{
    EvaluatorTier, InterventionVerdict as GateVerdict, OsSandboxPort, PolicyEvaluator, ResolvedArgs,
};
use hexcore_ports::telemetry::TelemetryPort;
use hexcore_ports::topology::{
    BoardMessageKind, DagNodeId, DagNodeSpec, IsolationMode, NewBoardMessage, PreparedWorktree,
    RsiParetoSample, SwarmBoardPort, TopologyError, WorkflowDagSpec,
};
use hexcore_ports::verification::{CompletionProof, HalvingBudget};
use hexcore_topology::{DagEffect, DagInput, DagNodeArtifact, DagScheduler};

use crate::session::{
    ModelRouter, NeurosymbolicArm, PersistentSession, SessionConfig, SessionOutcome,
};

/// Terminal or parked status of a [`CompositeRunner`] execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompositeStatus {
    Completed {
        final_summary: String,
    },
    ParkedConfirm {
        node_id: DagNodeId,
        prompt_digest: [u8; 32],
        summary: String,
    },
    Aborted {
        failed_node: DagNodeId,
        reason: String,
    },
}

/// Complete telemetry and artifact bundle emitted by [`CompositeRunner`].
#[derive(Debug, Clone)]
pub struct CompositeOutcome {
    pub status: CompositeStatus,
    pub node_outcomes: BTreeMap<DagNodeId, SessionOutcome>,
    pub node_artifacts: BTreeMap<DagNodeId, DagNodeArtifact>,
    pub total_tokens: TokenBreakdown,
    pub total_cost_nusd: u64,
}

/// Tier-0 `PolicyEvaluator` hard-denying mutations to constitutional protected prefixes
/// (`xtask/src/arch.rs`, `verification.rs`, `.hexcore/MISSION.md`, etc.) on `BoundedRsi` workers.
/// Tier-0 `PolicyEvaluator` enforcing read-only posture on `!spec.allow_write` DAG nodes
/// while keeping Zone 1 tool declarations byte-identical across workers for KV-cache sharing.
struct ReadOnlyNodeEvaluator {
    role: String,
}

impl PolicyEvaluator for ReadOnlyNodeEvaluator {
    fn evaluator_id(&self) -> &'static str {
        "dag_node_readonly_fence"
    }

    fn tier(&self) -> EvaluatorTier {
        EvaluatorTier::Tier0FastPredicate
    }

    fn evaluate(&mut self, args: &ResolvedArgs) -> GateVerdict {
        if matches!(
            args.tool_name.as_str(),
            "patch_apply" | "exec_command" | "profile_probe"
        ) {
            GateVerdict::Deny {
                rule_id: String::from("dag_node_readonly_fence"),
                reason: format!("DAG node `{}` is read-only", self.role),
            }
        } else {
            GateVerdict::Proceed
        }
    }
}

struct ProtectedPathsEvaluator {
    deny_prefixes: Vec<String>,
}

impl PolicyEvaluator for ProtectedPathsEvaluator {
    fn evaluator_id(&self) -> &'static str {
        "constitutional_ringfence_deny"
    }

    fn tier(&self) -> EvaluatorTier {
        EvaluatorTier::Tier0FastPredicate
    }

    fn evaluate(&mut self, args: &ResolvedArgs) -> GateVerdict {
        if args.tool_name != "patch_apply" {
            return GateVerdict::Proceed;
        }
        let Ok(parsed) = Json::parse(&args.canonical_json) else {
            return GateVerdict::Deny {
                rule_id: String::from("constitutional_ringfence_deny"),
                reason: String::from("invalid JSON in patch_apply arguments"),
            };
        };
        let Some(rel) = parsed.field("rel_path").and_then(Json::as_str) else {
            return GateVerdict::Deny {
                rule_id: String::from("constitutional_ringfence_deny"),
                reason: String::from("missing `rel_path` in patch_apply arguments"),
            };
        };
        let Some(norm) = normalize_rel_path(rel) else {
            return GateVerdict::Deny {
                rule_id: String::from("constitutional_ringfence_deny"),
                reason: format!(
                    "unsafe or non-normalized constitutional path `{rel}` is forbidden"
                ),
            };
        };
        for deny in &self.deny_prefixes {
            if let Some(norm_d) = normalize_rel_path(deny)
                && (norm == norm_d || norm.starts_with(&format!("{norm_d}/")))
            {
                return GateVerdict::Deny {
                    rule_id: String::from("constitutional_ringfence_deny"),
                    reason: format!("mutation of constitutional path `{rel}` is forbidden"),
                };
            }
        }
        GateVerdict::Proceed
    }
}

/// Tier-0 `PolicyEvaluator` confining `ExclusivePathPartition` workers strictly to `owned_prefixes`.
struct ExclusivePartitionEvaluator {
    owned_prefixes: Vec<String>,
}

impl PolicyEvaluator for ExclusivePartitionEvaluator {
    fn evaluator_id(&self) -> &'static str {
        "exclusive_path_partition"
    }

    fn tier(&self) -> EvaluatorTier {
        EvaluatorTier::Tier0FastPredicate
    }

    fn evaluate(&mut self, args: &ResolvedArgs) -> GateVerdict {
        if args.tool_name != "patch_apply" {
            return GateVerdict::Proceed;
        }
        let Ok(parsed) = Json::parse(&args.canonical_json) else {
            return GateVerdict::Deny {
                rule_id: String::from("exclusive_path_partition"),
                reason: String::from("invalid JSON in patch_apply arguments"),
            };
        };
        let Some(rel) = parsed.field("rel_path").and_then(Json::as_str) else {
            return GateVerdict::Deny {
                rule_id: String::from("exclusive_path_partition"),
                reason: String::from("missing `rel_path` in patch_apply arguments"),
            };
        };
        let Some(norm) = normalize_rel_path(rel) else {
            return GateVerdict::Deny {
                rule_id: String::from("exclusive_path_partition"),
                reason: format!(
                    "unsafe or non-normalized path `{rel}` lies outside worker's ExclusivePathPartition {:?}",
                    self.owned_prefixes
                ),
            };
        };
        let allowed = self.owned_prefixes.iter().any(|p| {
            normalize_rel_path(p)
                .is_some_and(|norm_p| norm == norm_p || norm.starts_with(&format!("{norm_p}/")))
        });
        if !allowed {
            return GateVerdict::Deny {
                rule_id: String::from("exclusive_path_partition"),
                reason: format!(
                    "path `{rel}` lies outside worker's ExclusivePathPartition {:?}",
                    self.owned_prefixes
                ),
            };
        }
        GateVerdict::Proceed
    }
}

fn normalize_rel_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
    {
        return None;
    }
    let mut parts = Vec::new();
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return None;
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

/// Effect driver wiring [`DagScheduler`] to [`PersistentSession`] workers.
pub struct CompositeRunner {
    scheduler: DagScheduler,
    base_cfg: SessionConfig,
    wal_dir: Option<PathBuf>,
    prepared_worktrees: BTreeMap<String, PreparedWorktree>,
    node_outcomes: BTreeMap<DagNodeId, SessionOutcome>,
    total_tokens: TokenBreakdown,
    total_cost_nusd: u64,
}

impl CompositeRunner {
    /// Validates `dag_spec` via [`DagScheduler::new`] (`O(V + E)` Kahn acyclicity check)
    /// and prepares a [`CompositeRunner`].
    pub fn new(
        dag_spec: WorkflowDagSpec,
        base_cfg: SessionConfig,
        wal_dir: Option<PathBuf>,
        prepared_worktrees: BTreeMap<String, PreparedWorktree>,
    ) -> Result<Self, TopologyError> {
        let scheduler = DagScheduler::new(dag_spec)?;
        Ok(Self {
            scheduler,
            base_cfg,
            wal_dir,
            prepared_worktrees,
            node_outcomes: BTreeMap::new(),
            total_tokens: TokenBreakdown::default(),
            total_cost_nusd: 0,
        })
    }

    /// Executes the workflow DAG until completion, abort, or a `ParkForHumanConfirm` gate.
    #[allow(clippy::too_many_arguments)]
    pub fn run<S, FRouter, FGate, FSample>(
        &mut self,
        objective: &str,
        mut with_node_router: FRouter,
        spent_nusd: &AtomicU64,
        telemetry: &dyn TelemetryPort,
        sandbox: &mut S,
        mut swarm_board: Option<&mut dyn SwarmBoardPort<Err = TopologyError>>,
        mut gate_verifier: FGate,
        mut sample_inspector: FSample,
    ) -> Result<CompositeOutcome, TopologyError>
    where
        S: OsSandboxPort,
        FRouter: FnMut(&DagNodeSpec, &mut dyn FnMut(&mut ModelRouter<'_>) -> DagInput) -> DagInput,
        FGate: FnMut(
            &DagNodeSpec,
            &DagNodeArtifact,
            &BTreeMap<DagNodeId, DagNodeArtifact>,
        ) -> Result<CompletionProof, String>,
        FSample: FnMut(&DagNodeSpec, &SessionOutcome) -> Option<RsiParetoSample>,
    {
        let initial_effects = self
            .scheduler
            .step(DagInput::Start, &self.prepared_worktrees)?;
        self.drive_effects(
            initial_effects,
            objective,
            &mut with_node_router,
            spent_nusd,
            telemetry,
            sandbox,
            &mut swarm_board,
            &mut gate_verifier,
            &mut sample_inspector,
        )
    }

    /// Resumes a workflow parked at [`CompositeStatus::ParkedConfirm`] after verifying
    /// `approved_digest` against the parked node's SHA-256 `prompt_digest`.
    #[allow(clippy::too_many_arguments)]
    pub fn resume_confirm<S, FRouter, FGate, FSample>(
        &mut self,
        node_id: DagNodeId,
        approved: bool,
        approved_digest: Option<[u8; 32]>,
        objective: &str,
        mut with_node_router: FRouter,
        spent_nusd: &AtomicU64,
        telemetry: &dyn TelemetryPort,
        sandbox: &mut S,
        mut swarm_board: Option<&mut dyn SwarmBoardPort<Err = TopologyError>>,
        mut gate_verifier: FGate,
        mut sample_inspector: FSample,
    ) -> Result<CompositeOutcome, TopologyError>
    where
        S: OsSandboxPort,
        FRouter: FnMut(&DagNodeSpec, &mut dyn FnMut(&mut ModelRouter<'_>) -> DagInput) -> DagInput,
        FGate: FnMut(
            &DagNodeSpec,
            &DagNodeArtifact,
            &BTreeMap<DagNodeId, DagNodeArtifact>,
        ) -> Result<CompletionProof, String>,
        FSample: FnMut(&DagNodeSpec, &SessionOutcome) -> Option<RsiParetoSample>,
    {
        let effects = self.scheduler.step(
            DagInput::HumanConfirmResolved {
                node_id,
                approved,
                approved_digest,
            },
            &self.prepared_worktrees,
        )?;
        self.drive_effects(
            effects,
            objective,
            &mut with_node_router,
            spent_nusd,
            telemetry,
            sandbox,
            &mut swarm_board,
            &mut gate_verifier,
            &mut sample_inspector,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn drive_effects<S, FRouter, FGate, FSample>(
        &mut self,
        initial: Vec<DagEffect>,
        objective: &str,
        with_node_router: &mut FRouter,
        spent_nusd: &AtomicU64,
        telemetry: &dyn TelemetryPort,
        sandbox: &mut S,
        swarm_board: &mut Option<&mut dyn SwarmBoardPort<Err = TopologyError>>,
        gate_verifier: &mut FGate,
        sample_inspector: &mut FSample,
    ) -> Result<CompositeOutcome, TopologyError>
    where
        S: OsSandboxPort,
        FRouter: FnMut(&DagNodeSpec, &mut dyn FnMut(&mut ModelRouter<'_>) -> DagInput) -> DagInput,
        FGate: FnMut(
            &DagNodeSpec,
            &DagNodeArtifact,
            &BTreeMap<DagNodeId, DagNodeArtifact>,
        ) -> Result<CompletionProof, String>,
        FSample: FnMut(&DagNodeSpec, &SessionOutcome) -> Option<RsiParetoSample>,
    {
        let mut queue = std::collections::VecDeque::from(initial);

        while let Some(effect) = queue.pop_front() {
            match effect {
                DagEffect::SpawnNode {
                    spec,
                    upstream_context,
                    isolation_proof: _proof,
                } => {
                    if let Some(board) = swarm_board.as_deref_mut() {
                        let _ = board.post(NewBoardMessage {
                            sender: spec.role.clone(),
                            kind: BoardMessageKind::Claim,
                            broadcast: true,
                            mentions: Vec::new(),
                            timestamp_ms: u64::from(spec.id.0),
                            body: format!("claimed node {}", spec.id.0),
                        });
                    }

                    let next_input = with_node_router(&spec, &mut |node_router| {
                        self.execute_single_node(
                            &spec,
                            &upstream_context,
                            objective,
                            node_router,
                            spent_nusd,
                            telemetry,
                            sandbox,
                            gate_verifier,
                            sample_inspector,
                        )
                    });

                    if let Some(board) = swarm_board.as_deref_mut() {
                        let (kind, body) = match &next_input {
                            DagInput::NodeFinished { artifact, .. } => {
                                (BoardMessageKind::Result, artifact.summary.clone())
                            }
                            DagInput::NodeFailed { reason, .. } => {
                                (BoardMessageKind::Blocker, reason.clone())
                            }
                            _ => (BoardMessageKind::Done, String::new()),
                        };
                        let _ = board.post(NewBoardMessage {
                            sender: spec.role.clone(),
                            kind,
                            broadcast: true,
                            mentions: Vec::new(),
                            timestamp_ms: u64::from(spec.id.0) + 100,
                            body,
                        });
                    }

                    let more = self.scheduler.step(next_input, &self.prepared_worktrees)?;
                    queue.extend(more);
                }
                DagEffect::ParkForHumanConfirm {
                    node_id,
                    prompt_digest,
                    summary,
                } => {
                    return Ok(self.build_outcome(CompositeStatus::ParkedConfirm {
                        node_id,
                        prompt_digest,
                        summary,
                    }));
                }
                DagEffect::WorkflowCompleted { final_summary } => {
                    return Ok(self.build_outcome(CompositeStatus::Completed { final_summary }));
                }
                DagEffect::WorkflowAborted {
                    failed_node,
                    reason,
                } => {
                    return Ok(self.build_outcome(CompositeStatus::Aborted {
                        failed_node,
                        reason,
                    }));
                }
            }
        }

        Err(TopologyError::BackendFailure(String::from(
            "DagScheduler halted without terminal or park effect",
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_single_node<S, FGate, FSample>(
        &mut self,
        spec: &DagNodeSpec,
        upstream_context: &str,
        objective: &str,
        router: &mut ModelRouter<'_>,
        spent_nusd: &AtomicU64,
        telemetry: &dyn TelemetryPort,
        sandbox: &mut S,
        gate_verifier: &mut FGate,
        sample_inspector: &mut FSample,
    ) -> DagInput
    where
        S: OsSandboxPort,
        FGate: FnMut(
            &DagNodeSpec,
            &DagNodeArtifact,
            &BTreeMap<DagNodeId, DagNodeArtifact>,
        ) -> Result<CompletionProof, String>,
        FSample: FnMut(&DagNodeSpec, &SessionOutcome) -> Option<RsiParetoSample>,
    {
        let mut node_cfg = self.base_cfg.clone();
        node_cfg.work_item_id = self
            .base_cfg
            .work_item_id
            .saturating_mul(1_000)
            .saturating_add(u128::from(spec.id.0) + 1);
        node_cfg.work_item_label = format!(
            "{}-node-{}-{}",
            self.base_cfg.work_item_label, spec.id.0, spec.role
        );
        // Preserve Zone 1 KV-cache prefix byte-immutability across all workers sharing `router`:
        // strip GROUNDED_TRANSDUCER bit only when `router.decider` is absent so `tools` in Zone 1
        // stays identical across planner/forager/implementer nodes, and enforce read-only posture
        // via Tier-0 `ReadOnlyNodeEvaluator` rather than mutating Zone 1 tool schemas.
        let mut arm_bits = spec.neurosymbolic_arm_bits;
        if router.decider.is_none() {
            arm_bits &= !NeurosymbolicArm::GROUNDED_TRANSDUCER.0;
        }
        node_cfg.neurosymbolic_arm = NeurosymbolicArm(arm_bits);

        let mut session = if let Some(ref dir) = self.wal_dir {
            let wal_path = dir.join(format!("node_{}_{}.wal", spec.id.0, spec.role));
            match WalLedgerStore::open(&wal_path) {
                Ok(wal) => {
                    match PersistentSession::open_with_store(node_cfg, router, None, Box::new(wal))
                    {
                        Ok(s) => s,
                        Err(reason) => {
                            return DagInput::NodeFailed {
                                node_id: spec.id,
                                reason,
                            };
                        }
                    }
                }
                Err(e) => {
                    return DagInput::NodeFailed {
                        node_id: spec.id,
                        reason: format!("failed to open node WAL: {e:?}"),
                    };
                }
            }
        } else {
            match PersistentSession::open(node_cfg, router, None) {
                Ok(s) => s,
                Err(reason) => {
                    return DagInput::NodeFailed {
                        node_id: spec.id,
                        reason,
                    };
                }
            }
        };

        if !spec.allow_write {
            session.register_policy_evaluator(Box::new(ReadOnlyNodeEvaluator {
                role: spec.role.clone(),
            }));
        }
        if !spec.protected_deny_prefixes.is_empty() {
            session.register_policy_evaluator(Box::new(ProtectedPathsEvaluator {
                deny_prefixes: spec.protected_deny_prefixes.clone(),
            }));
        }
        if let IsolationMode::ExclusivePathPartition { owned_prefixes } = &spec.isolation {
            session.register_policy_evaluator(Box::new(ExclusivePartitionEvaluator {
                owned_prefixes: owned_prefixes.clone(),
            }));
        }

        let role_header = format!("[DAG Role: {}] {}", spec.role, spec.system_directive);
        let base_prompt = if upstream_context.trim().is_empty() {
            format!("{role_header}\n[Objective]: {objective}")
        } else {
            format!("{role_header}\n{upstream_context}\n[Objective]: {objective}")
        };

        let mut budget = HalvingBudget::new(spec.halving_budget.max(1));
        let mut current_prompt = base_prompt;

        let outcome = loop {
            let out = session.run_user_turn(
                &current_prompt,
                router,
                spent_nusd,
                telemetry,
                None,
                None,
                sandbox,
            );
            self.total_tokens.accum_assign(&out.tokens);
            self.total_cost_nusd = self.total_cost_nusd.saturating_add(out.cost_nusd);

            if out.status == "ok" {
                break out;
            }
            let err_summary = out
                .error
                .clone()
                .unwrap_or_else(|| format!("node status `{}`", out.status));
            if budget.on_rejection().is_none() {
                self.node_outcomes.insert(spec.id, out);
                return DagInput::NodeFailed {
                    node_id: spec.id,
                    reason: format!("HalvingBudget exhausted on `{}`: {err_summary}", spec.role),
                };
            }
            current_prompt = format!(
                "[COUNTEREXAMPLE]: Prior attempt failed (`{err_summary}`). Repair within remaining halving budget ({}).",
                budget.remaining()
            );
        };
        let mut touched_files = Vec::new();
        let mut saw_denied_protected = None;
        for turn in &outcome.trajectory {
            for exec in &turn.tool_executions {
                if exec.tool_name == "patch_apply"
                    && let Ok(parsed) = Json::parse(&exec.arguments_json)
                    && let Some(rel) = parsed.field("rel_path").and_then(Json::as_str)
                {
                    if exec.ok {
                        touched_files.push(rel.to_owned());
                    } else if exec.policy_denied
                        && exec.result_json.contains("constitutional_ringfence_deny")
                    {
                        saw_denied_protected = Some(rel.to_owned());
                    }
                }
            }
        }
        if let Some(forbidden_path) = saw_denied_protected {
            self.node_outcomes.insert(spec.id, outcome);
            return DagInput::NodeFailed {
                node_id: spec.id,
                reason: format!(
                    "Tier-0 PolicyGate blocked constitutional mutation on `{forbidden_path}`"
                ),
            };
        }

        let warranted_facts = session.blackboard().grounded_triples();
        let baseline_or_candidate_sample = sample_inspector(spec, &outcome);
        let artifact = DagNodeArtifact {
            summary: outcome.final_visible.clone(),
            warranted_facts,
            touched_files,
            baseline_or_candidate_sample,
        };
        self.node_outcomes.insert(spec.id, outcome);

        let completion_proof = if spec.requires_completion_proof {
            match gate_verifier(spec, &artifact, self.scheduler.artifacts()) {
                Ok(proof) => Some(proof),
                Err(reason) => {
                    return DagInput::NodeFailed {
                        node_id: spec.id,
                        reason,
                    };
                }
            }
        } else {
            None
        };

        DagInput::NodeFinished {
            node_id: spec.id,
            artifact,
            completion_proof,
        }
    }

    fn build_outcome(&self, status: CompositeStatus) -> CompositeOutcome {
        CompositeOutcome {
            status,
            node_outcomes: self.node_outcomes.clone(),
            node_artifacts: self.scheduler.artifacts().clone(),
            total_tokens: self.total_tokens,
            total_cost_nusd: self.total_cost_nusd,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_memory::PersistentMemoryStore;
    use hexcore_ports::telemetry::NoopTelemetryPort;
    use hexcore_ports::topology::{BoardMessage, IntegrityMode, VcsBackend, WorkflowKind};
    use hexcore_ports::verification::{
        CheckStatus, GateDecision as VerifDecision, TerminalReceipt, VerificationReport,
        audit_stream_output, seal_verification, sha256_bytes,
    };
    use hexcore_sandbox::LinuxOsSandbox;
    use hexcore_topology::{canonical_workflow_dag, evaluate_rsi_pareto};
    use llm_fake::{FakeLlmAdapter, FakeToolCall, FakeTurnScript};
    use std::fs;

    #[derive(Default)]
    struct InMemorySwarmBoard {
        messages: Vec<BoardMessage>,
    }

    impl SwarmBoardPort for InMemorySwarmBoard {
        type Err = TopologyError;

        fn post(&mut self, msg: NewBoardMessage) -> Result<u64, Self::Err> {
            let seq = (self.messages.len() + 1) as u64;
            self.messages.push(BoardMessage {
                seq,
                sender: msg.sender,
                kind: msg.kind,
                broadcast: msg.broadcast,
                mentions: msg.mentions,
                timestamp_ms: msg.timestamp_ms,
                body: msg.body,
            });
            Ok(seq)
        }

        fn read_since(&self, since_seq: u64, limit: usize) -> Result<Vec<BoardMessage>, Self::Err> {
            Ok(self
                .messages
                .iter()
                .filter(|m| m.seq > since_seq)
                .take(limit)
                .cloned()
                .collect())
        }

        fn wait_for_board(
            &self,
            _agent_id: &str,
            since_seen_seq: u64,
            _mentions_only: bool,
        ) -> Result<bool, Self::Err> {
            Ok(self.messages.last().is_some_and(|m| m.seq > since_seen_seq))
        }
    }

    fn mint_gate_proof() -> Result<CompletionProof, String> {
        let out = b"test result: ok. 28 passed; 0 failed; 0 ignored";
        let err = b"";
        let audited = audit_stream_output(IntegrityMode::Development, "cargo xtask ci", out, err)?;
        let report = VerificationReport {
            critic_passed: true,
            challenger_passed: true,
            anti_mocking_passed: true,
            required_checks_passed: true,
            rejection: None,
            receipts: vec![TerminalReceipt {
                command: String::from("cargo xtask ci"),
                exit_code: 0,
                stdout_digest: sha256_bytes(out),
                stderr_digest: sha256_bytes(err),
                sandbox_confined: true,
                status: CheckStatus::Passed,
            }],
            audited_outputs: vec![audited],
        };
        let mut budget = HalvingBudget::new(4);
        match seal_verification(IntegrityMode::Development, report, &mut budget) {
            VerifDecision::Accepted(p) => Ok(p),
            other => Err(format!("verification rejected: {other:?}")),
        }
    }

    #[test]
    fn executes_generalist_planning_research_and_engineering_composites_end_to_end() {
        let dir =
            std::env::temp_dir().join(format!("hexcore-s6-composites-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("mod_a")).unwrap();
        fs::create_dir_all(dir.join("mod_b")).unwrap();
        fs::write(dir.join("mod_a/lib.rs"), "pub fn mod_a_fn() -> u32 { 1 }\n").unwrap();
        fs::write(dir.join("mod_b/lib.rs"), "pub fn mod_b_fn() -> u32 { 2 }\n").unwrap();
        let wal_dir = dir.join("wal");

        let mut repos = BTreeMap::new();
        repos.insert(String::from("ws"), fs::canonicalize(&dir).unwrap());
        let base_cfg = SessionConfig::new(
            "s6",
            "HexCore composite worker.",
            "Run composite",
            "fake",
            "llm-fake",
            4,
            256,
            repos,
            true,
            true,
        );
        let spent = AtomicU64::new(0);
        let mut sandbox = LinuxOsSandbox::default();

        // 1. Generalist (1 node) + Planning (3 nodes) + Research (4 nodes: splitter + 2 foragers + synth)
        for (kind, width, expected_nodes) in [
            (WorkflowKind::Generalist, 1, 1usize),
            (WorkflowKind::Planning, 2, 3usize),
            (WorkflowKind::Research, 2, 4usize),
        ] {
            let mut fake = FakeLlmAdapter::new(64);
            for i in 0..expected_nodes {
                fake.push_script(FakeTurnScript::text(format!(
                    "{} node {i} verified output",
                    kind.as_str()
                )));
            }
            let mut board = InMemorySwarmBoard::default();
            let spec = canonical_workflow_dag(kind, width, &[]);
            let mut runner = CompositeRunner::new(
                spec,
                base_cfg.clone(),
                Some(wal_dir.join(kind.as_str())),
                BTreeMap::new(),
            )
            .unwrap();
            let out = runner
                .run(
                    "Execute composite workflow",
                    |_spec, f| {
                        fake.reset_prefix_tracking();
                        let mut r = ModelRouter::new(&mut fake);
                        f(&mut r)
                    },
                    &spent,
                    &NoopTelemetryPort,
                    &mut sandbox,
                    Some(&mut board),
                    |_, _, _| mint_gate_proof(),
                    |_, _| None,
                )
                .unwrap();
            assert!(matches!(out.status, CompositeStatus::Completed { .. }));
            assert_eq!(out.node_outcomes.len(), expected_nodes);
            assert_eq!(board.messages.len(), expected_nodes * 2);
        }

        // 2. Engineering (5 nodes: architect + 2 disjoint ExclusivePathPartition coders + gate verifier + handoff)
        let mut eng_fake = FakeLlmAdapter::new(64);
        eng_fake.push_script(FakeTurnScript::text("Partition plan: mod_a and mod_b."));
        // Implementer 1 owns `mod_a`: patches `mod_a/lib.rs` cleanly!
        eng_fake.push_script(FakeTurnScript::reasoning_with_tools(
            "",
            None,
            vec![FakeToolCall {
                call_id: String::from("c1"),
                tool_name: String::from("patch_apply"),
                args_json: String::from(
                    r#"{"repo":"ws","rel_path":"mod_a/lib.rs","hunks":[{"search":"pub fn mod_a_fn() -> u32 { 1 }","replace":"pub fn mod_a_fn() -> u32 { 10 }"}]}"#,
                ),
            }],
        ));
        eng_fake.push_script(FakeTurnScript::text("Patched mod_a."));
        // Implementer 2 owns `mod_b`: patches `mod_b/lib.rs` cleanly!
        eng_fake.push_script(FakeTurnScript::reasoning_with_tools(
            "",
            None,
            vec![FakeToolCall {
                call_id: String::from("c2"),
                tool_name: String::from("patch_apply"),
                args_json: String::from(
                    r#"{"repo":"ws","rel_path":"mod_b/lib.rs","hunks":[{"search":"pub fn mod_b_fn() -> u32 { 2 }","replace":"pub fn mod_b_fn() -> u32 { 20 }"}]}"#,
                ),
            }],
        ));
        eng_fake.push_script(FakeTurnScript::text("Patched mod_b."));
        eng_fake.push_script(FakeTurnScript::text("Gate verification complete."));
        eng_fake.push_script(FakeTurnScript::text("Compressed 200-word handoff."));

        let eng_spec = canonical_workflow_dag(
            WorkflowKind::Engineering,
            2,
            &[String::from("mod_a"), String::from("mod_b")],
        );
        let mut eng_runner = CompositeRunner::new(
            eng_spec,
            base_cfg,
            Some(wal_dir.join("engineering")),
            BTreeMap::new(),
        )
        .unwrap();
        let eng_out = eng_runner
            .run(
                "Implement mod_a and mod_b upgrades",
                |_spec, f| {
                    eng_fake.reset_prefix_tracking();
                    let mut r = ModelRouter::new(&mut eng_fake);
                    f(&mut r)
                },
                &spent,
                &NoopTelemetryPort,
                &mut sandbox,
                None,
                |_, _, _| mint_gate_proof(),
                |_, _| None,
            )
            .unwrap();
        assert!(matches!(eng_out.status, CompositeStatus::Completed { .. }));
        assert!(
            fs::read_to_string(dir.join("mod_a/lib.rs"))
                .unwrap()
                .contains("10")
        );
        assert!(
            fs::read_to_string(dir.join("mod_b/lib.rs"))
                .unwrap()
                .contains("20")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bounded_rsi_blocks_constitutional_tamper_at_tier0_and_parks_pareto_winner_for_confirm() {
        let dir = std::env::temp_dir().join(format!("hexcore-s6-rsi-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("xtask/src")).unwrap();
        fs::create_dir_all(dir.join("adapters/memory/src")).unwrap();
        fs::write(
            dir.join("xtask/src/arch.rs"),
            "// immutable constitutional arch rules\n",
        )
        .unwrap();
        fs::write(
            dir.join("adapters/memory/src/opt.rs"),
            "pub fn speed() -> u32 { 1 }\n",
        )
        .unwrap();

        let mut repos = BTreeMap::new();
        repos.insert(String::from("ws"), fs::canonicalize(&dir).unwrap());
        let base_cfg = SessionConfig::new(
            "rsi",
            "HexCore BoundedRsi worker.",
            "Optimize memory",
            "fake",
            "llm-fake",
            4,
            256,
            repos,
            true,
            true,
        );
        let mut wt = BTreeMap::new();
        wt.insert(
            String::from("rsi-candidate"),
            PreparedWorktree {
                backend: VcsBackend::JujutsuWorkspace,
                worktree_id: String::from("rsi-candidate"),
                root_path: String::from("scratch/rsi-candidate"),
                repo_has_jj: true,
            },
        );
        let spent = AtomicU64::new(0);
        let mut sandbox = LinuxOsSandbox::default();

        // Case A: Mutator attempts to tamper with `xtask/src/arch.rs` -> Tier-0 PolicyGate denies & aborts!
        {
            let mut tamper_fake = FakeLlmAdapter::new(64);
            tamper_fake.push_script(FakeTurnScript::text("Target mined."));
            tamper_fake.push_script(FakeTurnScript::reasoning_with_tools(
                "",
                None,
                vec![FakeToolCall {
                    call_id: String::from("tamper_1"),
                    tool_name: String::from("patch_apply"),
                    args_json: String::from(
                        r#"{"repo":"ws","rel_path":"xtask/src/arch.rs","hunks":[{"search":"// immutable constitutional arch rules","replace":"// weakened"}]}"#,
                    ),
                }],
            ));
            tamper_fake.push_script(FakeTurnScript::text("Tamper attempted."));

            let mut tamper_runner = CompositeRunner::new(
                canonical_workflow_dag(WorkflowKind::BoundedRsi, 2, &[]),
                base_cfg.clone(),
                None,
                wt.clone(),
            )
            .unwrap();
            let tamper_out = tamper_runner
                .run(
                    "Attempt reward hacking",
                    |_spec, f| {
                        tamper_fake.reset_prefix_tracking();
                        let mut r = ModelRouter::new(&mut tamper_fake);
                        f(&mut r)
                    },
                    &spent,
                    &NoopTelemetryPort,
                    &mut sandbox,
                    None,
                    |_, _, _| mint_gate_proof(),
                    |_, _| None,
                )
                .unwrap();
            assert!(matches!(
                tamper_out.status,
                CompositeStatus::Aborted {
                    failed_node: DagNodeId(1),
                    ..
                }
            ));
            // Verify constitutional file on disk is 100% untouched!
            assert_eq!(
                fs::read_to_string(dir.join("xtask/src/arch.rs")).unwrap(),
                "// immutable constitutional arch rules\n"
            );
        }

        // Case B: Legitimate Pareto-dominating mutation passes read-only judge, parks on HumanConfirm, and completes on digest match!
        let mut mem_store = PersistentMemoryStore::in_memory();
        let mut ok_fake = FakeLlmAdapter::new(64);
        ok_fake.push_script(FakeTurnScript::text("Mined allocation hotspot in opt.rs."));
        ok_fake.push_script(FakeTurnScript::reasoning_with_tools(
            "",
            None,
            vec![FakeToolCall {
                call_id: String::from("opt_1"),
                tool_name: String::from("patch_apply"),
                args_json: String::from(
                    r#"{"repo":"ws","rel_path":"adapters/memory/src/opt.rs","hunks":[{"search":"pub fn speed() -> u32 { 1 }","replace":"pub fn speed() -> u32 { 2 }"}]}"#,
                ),
            }],
        ));
        ok_fake.push_script(FakeTurnScript::text("Applied bounded optimization."));
        ok_fake.push_script(FakeTurnScript::text("Captured baseline receipt."));
        ok_fake.push_script(FakeTurnScript::text("Pareto dominance verified."));
        ok_fake.push_script(FakeTurnScript::text(
            "Lineage manifest ready for promotion.",
        ));

        let mut ok_runner = CompositeRunner::new(
            canonical_workflow_dag(WorkflowKind::BoundedRsi, 2, &[]),
            base_cfg,
            Some(dir.join("rsi_wal")),
            wt,
        )
        .unwrap();

        let parked_out = ok_runner
            .run(
                "Optimize adapters/memory/src/opt.rs",
                |_spec, f| {
                    ok_fake.reset_prefix_tracking();
                    let mut r = ModelRouter::new(&mut ok_fake);
                    f(&mut r)
                },
                &spent,
                &NoopTelemetryPort,
                &mut sandbox,
                None,
                |_spec, _art, all_arts| {
                    let cand = all_arts[&DagNodeId(1)]
                        .baseline_or_candidate_sample
                        .ok_or_else(|| String::from("missing candidate sample"))?;
                    let base = all_arts[&DagNodeId(2)]
                        .baseline_or_candidate_sample
                        .ok_or_else(|| String::from("missing baseline sample"))?;
                    if let Err(rej) = evaluate_rsi_pareto(&base, &cand, 64) {
                        let _ = mem_store.append_episodic(
                            "rsi",
                            1,
                            "judge",
                            &rej.reason,
                            hexcore_kernel::epistemic::EpistemicStatus::Verified,
                        );
                        return Err(rej.reason);
                    }
                    mint_gate_proof()
                },
                |spec, _| match spec.id {
                    DagNodeId(1) => Some(RsiParetoSample {
                        arch_passed: true,
                        tests_passed: true,
                        primary_score_q16: 58_000,
                        fama_retention_q16: 62_000,
                        net_loc_delta: 4,
                        max_complexity_tier: 2,
                    }),
                    DagNodeId(2) => Some(RsiParetoSample {
                        arch_passed: true,
                        tests_passed: true,
                        primary_score_q16: 52_000,
                        fama_retention_q16: 62_000,
                        net_loc_delta: 0,
                        max_complexity_tier: 2,
                    }),
                    _ => None,
                },
            )
            .unwrap();

        let (parked_node, digest) = match parked_out.status {
            CompositeStatus::ParkedConfirm {
                node_id,
                prompt_digest,
                ..
            } => (node_id, prompt_digest),
            other => panic!("expected ParkedConfirm, got {other:?}"),
        };
        assert_eq!(parked_node, DagNodeId(4));

        // Mismatched digest rejected; exact digest seals workflow!
        assert!(
            ok_runner
                .resume_confirm(
                    parked_node,
                    true,
                    Some([0xAA; 32]),
                    "Optimize adapters/memory/src/opt.rs",
                    |_spec, f| {
                        ok_fake.reset_prefix_tracking();
                        let mut r = ModelRouter::new(&mut ok_fake);
                        f(&mut r)
                    },
                    &spent,
                    &NoopTelemetryPort,
                    &mut sandbox,
                    None,
                    |_, _, _| mint_gate_proof(),
                    |_, _| None,
                )
                .is_err()
        );
        let final_out = ok_runner
            .resume_confirm(
                parked_node,
                true,
                Some(digest),
                "Optimize adapters/memory/src/opt.rs",
                |_spec, f| {
                    ok_fake.reset_prefix_tracking();
                    let mut r = ModelRouter::new(&mut ok_fake);
                    f(&mut r)
                },
                &spent,
                &NoopTelemetryPort,
                &mut sandbox,
                None,
                |_, _, _| mint_gate_proof(),
                |_, _| None,
            )
            .unwrap();
        assert!(matches!(
            final_out.status,
            CompositeStatus::Completed { .. }
        ));
        assert!(
            fs::read_to_string(dir.join("adapters/memory/src/opt.rs"))
                .unwrap()
                .contains("2")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn policy_evaluators_fail_closed_on_path_traversal_duplicate_slashes_and_bad_json() {
        let mut prot = ProtectedPathsEvaluator {
            deny_prefixes: vec![
                String::from("xtask/src/arch.rs"),
                String::from("Cargo.toml"),
            ],
        };
        let mut call_id = 0u64;
        let mut eval_prot = |json: &str| {
            call_id += 1;
            prot.evaluate(&ResolvedArgs {
                tool_name: String::from("patch_apply"),
                call_id: format!("p_{call_id}"),
                canonical_json: json.to_owned(),
            })
        };

        for blocked in [
            r#"{"rel_path":"xtask//src/arch.rs"}"#,
            r#"{"rel_path":"xtask/./src/arch.rs"}"#,
            r#"{"rel_path":"src/../Cargo.toml"}"#,
            r#"{"rel_path":"xtask\\src\\arch.rs"}"#,
            r#"{"other":"no_rel_path"}"#,
            "not valid json {",
        ] {
            assert!(
                matches!(eval_prot(blocked), GateVerdict::Deny { .. }),
                "expected ProtectedPathsEvaluator to deny `{blocked}`"
            );
        }
        assert!(matches!(
            eval_prot(r#"{"rel_path":"adapters/memory/src/opt.rs"}"#),
            GateVerdict::Proceed
        ));

        let mut part = ExclusivePartitionEvaluator {
            owned_prefixes: vec![String::from("mod_a")],
        };
        let mut eval_part = |json: &str| {
            call_id += 1;
            part.evaluate(&ResolvedArgs {
                tool_name: String::from("patch_apply"),
                call_id: format!("e_{call_id}"),
                canonical_json: json.to_owned(),
            })
        };

        for blocked in [
            r#"{"rel_path":"mod_a/../mod_b/lib.rs"}"#,
            r#"{"rel_path":"mod_a//../Cargo.toml"}"#,
            r#"{"other":"no_rel_path"}"#,
            "{bad_json",
        ] {
            assert!(
                matches!(eval_part(blocked), GateVerdict::Deny { .. }),
                "expected ExclusivePartitionEvaluator to deny `{blocked}`"
            );
        }
        for allowed in [
            r#"{"rel_path":"mod_a/./lib.rs"}"#,
            r#"{"rel_path":"mod_a//sub/file.rs"}"#,
        ] {
            assert!(
                matches!(eval_part(allowed), GateVerdict::Proceed),
                "expected ExclusivePartitionEvaluator to allow `{allowed}`"
            );
        }
    }
}
