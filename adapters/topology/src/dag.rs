#![forbid(unsafe_code)]

//! Pure Sans-I/O topological workflow DAG scheduler and ring-fenced `BoundedRsi`
//! Pareto evaluator (`Slice S4`).
//!
//! Keeps inter-agent orchestration strictly acyclic (`O(V + E)` Kahn validation),
//! enforces `WorktreeIsolationProof` minting across concurrently running nodes before
//! spawning, bounds parallel frontier width (`W <= MAX_WORKFLOW_DAG_WIDTH`), and leaves
//! all iterative refinement intra-node under `HalvingBudget` (`floor(log2(b))`).
//!
//! Time complexity:
//! - `DagScheduler::new`: `O(V + E + P)` acyclicity, width, and protected-path validation.
//! - `DagScheduler::step`: `O(V + E + P log P)` frontier scheduling and isolation-proof minting.
//! - `evaluate_rsi_pareto`: `O(1)`.
//!
//! Space complexity: `O(V + E + P)` active node/edge and path-prefix tracking.

use std::collections::{BTreeMap, BTreeSet};

use hexcore_ports::topology::{
    DagEdge, DagEdgeKind, DagNodeId, DagNodeSpec, IsolationMode, MAX_WORKFLOW_DAG_WIDTH,
    PreparedWorktree, RsiParetoSample, TopologyError, TopologyTier, VcsBackend, WorkflowDagSpec,
    WorkflowKind, WorktreeIsolationProof, WorktreeSpec, mint_isolation_proof,
};
use hexcore_ports::verification::{CompletionProof, GateRejection, GateStage, sha256_bytes};

/// Constitutional governance files hard-denied to `BoundedRsi` mutator nodes so self-edits
/// can never weaken architecture edge rules, verification proofs, or mission boundaries.
pub const CONSTITUTIONAL_DENY_PREFIXES: &[&str] = &[
    "xtask/src/arch.rs",
    "xtask/src/prove.rs",
    "crates/hexcore-ports/src/verification.rs",
    "crates/hexcore-kernel/clippy.toml",
    ".hexcore/MISSION.md",
    "Cargo.toml",
];

/// Neurosymbolic arm bit constants mirrored cleanly without depending on `hexcore-runtime`
/// (preserving `xtask arch` Rule 3 inward-only adapter boundaries).
pub mod arm_bits {
    pub const BASELINE: u8 = 0;
    pub const CEGIS_ORACLE: u8 = 1 << 0;
    pub const RELATIONAL_BLACKBOARD: u8 = 1 << 1;
    pub const BRANCH_SEARCH: u8 = 1 << 2;
    pub const CUSTODY_MASK: u8 = 1 << 3;
    pub const GROUNDED_TRANSDUCER: u8 = 1 << 4;
}

/// Lifecycle state of an individual node inside [`DagScheduler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DagNodeState {
    Pending,
    Running,
    ParkedConfirm { prompt_digest: [u8; 32] },
    Completed,
    Failed { reason: String },
}

/// Structured output emitted by a completed DAG worker node.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DagNodeArtifact {
    pub summary: String,
    /// Grounded `(subject, predicate, object)` triples warranted by `Observed`/`Verified` status.
    pub warranted_facts: Vec<(String, String, String)>,
    pub touched_files: Vec<String>,
    pub baseline_or_candidate_sample: Option<RsiParetoSample>,
}

/// Synchronous Sans-I/O inputs driving [`DagScheduler`].
#[derive(Debug)]
pub enum DagInput {
    Start,
    NodeFinished {
        node_id: DagNodeId,
        artifact: DagNodeArtifact,
        completion_proof: Option<CompletionProof>,
    },
    NodeFailed {
        node_id: DagNodeId,
        reason: String,
    },
    HumanConfirmResolved {
        node_id: DagNodeId,
        approved: bool,
        approved_digest: Option<[u8; 32]>,
    },
}

/// Declarative effects emitted by [`DagScheduler`] for the outer `CompositeRunner`.
#[derive(Debug)]
pub enum DagEffect {
    SpawnNode {
        spec: DagNodeSpec,
        upstream_context: String,
        isolation_proof: WorktreeIsolationProof,
    },
    ParkForHumanConfirm {
        node_id: DagNodeId,
        prompt_digest: [u8; 32],
        summary: String,
    },
    WorkflowCompleted {
        final_summary: String,
    },
    WorkflowAborted {
        failed_node: DagNodeId,
        reason: String,
    },
}

/// Pure Sans-I/O topological scheduler executing a validated [`WorkflowDagSpec`].
#[derive(Debug)]
pub struct DagScheduler {
    spec: WorkflowDagSpec,
    topo_order: Vec<DagNodeId>,
    nodes_by_id: BTreeMap<DagNodeId, DagNodeSpec>,
    incoming: BTreeMap<DagNodeId, Vec<(DagNodeId, DagEdgeKind)>>,
    states: BTreeMap<DagNodeId, DagNodeState>,
    artifacts: BTreeMap<DagNodeId, DagNodeArtifact>,
    aborted: bool,
}

impl DagScheduler {
    /// Validates acyclicity (`O(V + E)` Kahn sort), width bounds (`<= 4`), and
    /// constitutional path protections before constructing a [`DagScheduler`].
    pub fn new(spec: WorkflowDagSpec) -> Result<Self, TopologyError> {
        if spec.nodes.is_empty() {
            return Err(TopologyError::EmptyWorkflowDag);
        }
        if spec.max_parallel_width == 0 || spec.max_parallel_width > MAX_WORKFLOW_DAG_WIDTH {
            return Err(TopologyError::MaxWidthExceeded {
                requested: spec.max_parallel_width,
                max_allowed: MAX_WORKFLOW_DAG_WIDTH,
            });
        }

        let mut nodes_by_id = BTreeMap::new();
        let mut in_deg: BTreeMap<DagNodeId, usize> = BTreeMap::new();
        let mut outgoing: BTreeMap<DagNodeId, Vec<DagNodeId>> = BTreeMap::new();
        let mut incoming: BTreeMap<DagNodeId, Vec<(DagNodeId, DagEdgeKind)>> = BTreeMap::new();

        for node in &spec.nodes {
            if nodes_by_id.insert(node.id, node.clone()).is_some() {
                return Err(TopologyError::DuplicateDagNode { node_id: node.id.0 });
            }
            if node.allow_write
                && let IsolationMode::ExclusivePathPartition { owned_prefixes } = &node.isolation
            {
                for owned in owned_prefixes {
                    let Some(norm_owned) = normalize_rel_checked(owned) else {
                        return Err(TopologyError::ProtectedPathViolation {
                            node_id: node.id.0,
                            path: owned.clone(),
                        });
                    };
                    for deny in &node.protected_deny_prefixes {
                        if let Some(norm_deny) = normalize_rel_checked(deny)
                            && (norm_owned == norm_deny
                                || norm_owned.starts_with(&format!("{norm_deny}/"))
                                || norm_deny.starts_with(&format!("{norm_owned}/")))
                        {
                            return Err(TopologyError::ProtectedPathViolation {
                                node_id: node.id.0,
                                path: owned.clone(),
                            });
                        }
                    }
                }
            }
            in_deg.insert(node.id, 0);
            outgoing.insert(node.id, Vec::new());
            incoming.insert(node.id, Vec::new());
        }

        for edge in &spec.edges {
            if !nodes_by_id.contains_key(&edge.from) || !nodes_by_id.contains_key(&edge.to) {
                return Err(TopologyError::UnknownDagEndpoint {
                    from: edge.from.0,
                    to: edge.to.0,
                });
            }
            if edge.from == edge.to {
                return Err(TopologyError::CyclicWorkflowDag {
                    cycle_nodes: vec![edge.from.0],
                });
            }
            outgoing.get_mut(&edge.from).unwrap().push(edge.to);
            incoming
                .get_mut(&edge.to)
                .unwrap()
                .push((edge.from, edge.kind));
            *in_deg.get_mut(&edge.to).unwrap() += 1;
        }

        let mut ready: BTreeSet<DagNodeId> = in_deg
            .iter()
            .filter_map(|(&id, &deg)| (deg == 0).then_some(id))
            .collect();
        let mut topo_order = Vec::with_capacity(spec.nodes.len());

        while let Some(id) = ready.pop_first() {
            topo_order.push(id);
            for &dst in &outgoing[&id] {
                let deg = in_deg.get_mut(&dst).unwrap();
                *deg -= 1;
                if *deg == 0 {
                    ready.insert(dst);
                }
            }
        }

        if topo_order.len() != spec.nodes.len() {
            let cycle_nodes: Vec<u16> = in_deg
                .into_iter()
                .filter_map(|(id, deg)| (deg > 0).then_some(id.0))
                .collect();
            return Err(TopologyError::CyclicWorkflowDag { cycle_nodes });
        }

        let states = topo_order
            .iter()
            .map(|&id| (id, DagNodeState::Pending))
            .collect();

        Ok(Self {
            spec,
            topo_order,
            nodes_by_id,
            incoming,
            states,
            artifacts: BTreeMap::new(),
            aborted: false,
        })
    }

    /// Returns the validated topological node order (`O(1)`).
    #[must_use]
    pub fn topological_order(&self) -> &[DagNodeId] {
        &self.topo_order
    }

    /// Returns the current state of `node_id` (`O(log V)`).
    #[must_use]
    pub fn node_state(&self, node_id: DagNodeId) -> Option<&DagNodeState> {
        self.states.get(&node_id)
    }

    /// Returns completed artifacts indexed by `DagNodeId` (`O(1)`).
    #[must_use]
    pub const fn artifacts(&self) -> &BTreeMap<DagNodeId, DagNodeArtifact> {
        &self.artifacts
    }

    /// Advances the Sans-I/O workflow state machine by one event (`O(V + E + P log P)`).
    pub fn step(
        &mut self,
        input: DagInput,
        prepared_worktrees: &BTreeMap<String, PreparedWorktree>,
    ) -> Result<Vec<DagEffect>, TopologyError> {
        if self.aborted {
            return Ok(Vec::new());
        }

        match input {
            DagInput::Start => self.schedule_ready_frontier(prepared_worktrees),
            DagInput::NodeFinished {
                node_id,
                artifact,
                completion_proof,
            } => {
                let Some(spec) = self.nodes_by_id.get(&node_id).cloned() else {
                    return Err(TopologyError::UnknownDagEndpoint {
                        from: node_id.0,
                        to: node_id.0,
                    });
                };
                if self.states.get(&node_id) != Some(&DagNodeState::Running) {
                    return Err(TopologyError::BackendFailure(format!(
                        "node {} is not in Running state",
                        node_id.0
                    )));
                }
                if spec.requires_completion_proof && completion_proof.is_none() {
                    self.aborted = true;
                    let reason = format!(
                        "node {} (`{}`) requires unforgeable CompletionProof",
                        node_id.0, spec.role
                    );
                    self.states.insert(
                        node_id,
                        DagNodeState::Failed {
                            reason: reason.clone(),
                        },
                    );
                    return Ok(vec![DagEffect::WorkflowAborted {
                        failed_node: node_id,
                        reason,
                    }]);
                }

                if spec.allow_write && !spec.protected_deny_prefixes.is_empty() {
                    for touched in &artifact.touched_files {
                        let norm_opt = normalize_rel_checked(touched);
                        let violated = match norm_opt {
                            None => true,
                            Some(norm_t) => spec
                                .protected_deny_prefixes
                                .iter()
                                .filter_map(|deny| normalize_rel_checked(deny))
                                .any(|norm_d| {
                                    norm_t == norm_d || norm_t.starts_with(&format!("{norm_d}/"))
                                }),
                        };
                        if violated {
                            self.aborted = true;
                            let reason = format!(
                                "constitutional ring-fence violation: node {} touched `{touched}`",
                                node_id.0
                            );
                            self.states.insert(
                                node_id,
                                DagNodeState::Failed {
                                    reason: reason.clone(),
                                },
                            );
                            return Ok(vec![DagEffect::WorkflowAborted {
                                failed_node: node_id,
                                reason,
                            }]);
                        }
                    }
                }

                if spec.parks_for_human_confirm {
                    let mut material =
                        Vec::with_capacity(spec.role.len() + artifact.summary.len() + 16);
                    material.extend_from_slice(spec.role.as_bytes());
                    material.push(b':');
                    material.extend_from_slice(artifact.summary.as_bytes());
                    let prompt_digest = sha256_bytes(&material);
                    let summary = artifact.summary.clone();
                    self.artifacts.insert(node_id, artifact);
                    self.states
                        .insert(node_id, DagNodeState::ParkedConfirm { prompt_digest });
                    return Ok(vec![DagEffect::ParkForHumanConfirm {
                        node_id,
                        prompt_digest,
                        summary,
                    }]);
                }

                self.artifacts.insert(node_id, artifact);
                self.states.insert(node_id, DagNodeState::Completed);
                self.schedule_ready_frontier(prepared_worktrees)
            }
            DagInput::NodeFailed { node_id, reason } => {
                self.aborted = true;
                self.states.insert(
                    node_id,
                    DagNodeState::Failed {
                        reason: reason.clone(),
                    },
                );
                Ok(vec![DagEffect::WorkflowAborted {
                    failed_node: node_id,
                    reason,
                }])
            }
            DagInput::HumanConfirmResolved {
                node_id,
                approved,
                approved_digest,
            } => {
                let Some(DagNodeState::ParkedConfirm { prompt_digest }) =
                    self.states.get(&node_id).cloned()
                else {
                    return Err(TopologyError::BackendFailure(format!(
                        "node {} is not parked for HumanConfirm",
                        node_id.0
                    )));
                };
                if !approved {
                    self.aborted = true;
                    let reason = String::from("human_confirm_denied");
                    self.states.insert(
                        node_id,
                        DagNodeState::Failed {
                            reason: reason.clone(),
                        },
                    );
                    return Ok(vec![DagEffect::WorkflowAborted {
                        failed_node: node_id,
                        reason,
                    }]);
                }
                if approved_digest != Some(prompt_digest) {
                    return Err(TopologyError::BackendFailure(String::from(
                        "confirm prompt_digest mismatch on workflow DAG resume",
                    )));
                }
                self.states.insert(node_id, DagNodeState::Completed);
                self.schedule_ready_frontier(prepared_worktrees)
            }
        }
    }

    fn schedule_ready_frontier(
        &mut self,
        prepared_worktrees: &BTreeMap<String, PreparedWorktree>,
    ) -> Result<Vec<DagEffect>, TopologyError> {
        if self
            .states
            .values()
            .all(|st| *st == DagNodeState::Completed)
        {
            let final_summary = self
                .topo_order
                .last()
                .and_then(|id| self.artifacts.get(id))
                .map(|a| a.summary.clone())
                .unwrap_or_default();
            return Ok(vec![DagEffect::WorkflowCompleted { final_summary }]);
        }

        let mut running_count = 0usize;
        let mut active_writers = 0usize;
        let mut active_prefixes: Vec<String> = Vec::new();
        let mut active_worktrees: Vec<String> = Vec::new();

        for (&id, st) in &self.states {
            if *st == DagNodeState::Running {
                running_count += 1;
                let spec = &self.nodes_by_id[&id];
                record_active_isolation(
                    &spec.isolation,
                    &mut active_writers,
                    &mut active_prefixes,
                    &mut active_worktrees,
                );
            }
        }

        let mut effects = Vec::new();
        for &id in &self.topo_order {
            if running_count >= self.spec.max_parallel_width {
                break;
            }
            if self.states[&id] != DagNodeState::Pending {
                continue;
            }
            let deps_done = self.incoming[&id]
                .iter()
                .all(|(src, _)| self.states[src] == DagNodeState::Completed);
            if !deps_done {
                continue;
            }

            let spec = self.nodes_by_id[&id].clone();
            // Serialize unisolated `Inherit { read_only: false }` writers behind active writers,
            // while failing closed on explicit partition/worktree collisions.
            if matches!(spec.isolation, IsolationMode::Inherit { read_only: false })
                && active_writers > 0
            {
                continue;
            }

            let prep = match &spec.isolation {
                IsolationMode::IsolatedWorktree(ws) => prepared_worktrees.get(&ws.worktree_id),
                _ => None,
            };
            let isolation_proof = mint_isolation_proof(
                &spec.isolation,
                active_writers,
                &active_prefixes,
                &active_worktrees,
                prep,
            )?;

            let upstream_context = self.compose_upstream_context(id);
            record_active_isolation(
                &spec.isolation,
                &mut active_writers,
                &mut active_prefixes,
                &mut active_worktrees,
            );
            running_count += 1;
            self.states.insert(id, DagNodeState::Running);
            effects.push(DagEffect::SpawnNode {
                spec,
                upstream_context,
                isolation_proof,
            });
        }

        Ok(effects)
    }

    fn compose_upstream_context(&self, target: DagNodeId) -> String {
        let mut out = String::new();
        for &(src, kind) in &self.incoming[&target] {
            let Some(art) = self.artifacts.get(&src) else {
                continue;
            };
            let src_role = &self.nodes_by_id[&src].role;
            match kind {
                DagEdgeKind::ControlOnly | DagEdgeKind::IsolationHandoff => {
                    if !art.summary.is_empty() {
                        out.push_str(&format!("[Upstream {src_role}]: {}\n", art.summary));
                    }
                }
                DagEdgeKind::WarrantedFacts => {
                    if !art.warranted_facts.is_empty() {
                        out.push_str(&format!("[Warranted Facts from {src_role}]:\n"));
                        for (s, p, o) in &art.warranted_facts {
                            out.push_str(&format!("- ({s}, {p}, {o})\n"));
                        }
                    } else if !art.summary.is_empty() {
                        out.push_str(&format!("[Upstream {src_role}]: {}\n", art.summary));
                    }
                }
                DagEdgeKind::BaselineReceipt => {
                    if let Some(sample) = art.baseline_or_candidate_sample {
                        out.push_str(&format!(
                            "[Baseline Receipt from {src_role}]: primary_q16={}, fama_q16={}, max_tier={}\n",
                            sample.primary_score_q16,
                            sample.fama_retention_q16,
                            sample.max_complexity_tier
                        ));
                    }
                }
            }
        }
        out
    }
}

fn record_active_isolation(
    mode: &IsolationMode,
    active_writers: &mut usize,
    active_prefixes: &mut Vec<String>,
    active_worktrees: &mut Vec<String>,
) {
    match mode {
        IsolationMode::Inherit { read_only: true } => {}
        IsolationMode::Inherit { read_only: false } => {
            *active_writers += 1;
        }
        IsolationMode::ExclusivePathPartition { owned_prefixes } => {
            *active_writers += 1;
            active_prefixes.extend(owned_prefixes.iter().cloned());
        }
        IsolationMode::IsolatedWorktree(ws) => {
            *active_writers += 1;
            active_worktrees.push(ws.worktree_id.clone());
        }
    }
}

fn normalize_rel_checked(path: &str) -> Option<String> {
    let trimmed = path.trim();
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

/// Complexity-penalized Pareto gate enforced by the read-only `BoundedRsi` judge (`O(1)`).
///
/// Requires:
/// 1. `candidate.arch_passed && candidate.tests_passed` (hard safety floor),
/// 2. `candidate.max_complexity_tier <= baseline.max_complexity_tier` (zero asymptotic regression),
/// 3. `candidate.net_loc_delta <= max_loc_growth` (bounded code growth),
/// 4. `candidate.fama_retention_q16 >= baseline.fama_retention_q16` (zero forgetting regression),
/// 5. Strict Pareto dominance: `primary_score_q16 > baseline` OR (`primary_score_q16 == baseline` AND `net_loc_delta < 0`).
pub fn evaluate_rsi_pareto(
    baseline: &RsiParetoSample,
    candidate: &RsiParetoSample,
    max_loc_growth: i32,
) -> Result<(), GateRejection> {
    if !candidate.arch_passed || !candidate.tests_passed {
        return Err(GateRejection {
            stage: GateStage::Critic,
            reason: String::from("candidate failed constitutional arch or workspace test gates"),
            failing_receipts: Vec::new(),
        });
    }
    if candidate.max_complexity_tier > baseline.max_complexity_tier {
        return Err(GateRejection {
            stage: GateStage::Challenger,
            reason: format!(
                "asymptotic complexity tier regressed ({} -> {})",
                baseline.max_complexity_tier, candidate.max_complexity_tier
            ),
            failing_receipts: Vec::new(),
        });
    }
    if candidate.net_loc_delta > max_loc_growth {
        return Err(GateRejection {
            stage: GateStage::Challenger,
            reason: format!(
                "net LOC delta {} exceeds max_loc_growth {}",
                candidate.net_loc_delta, max_loc_growth
            ),
            failing_receipts: Vec::new(),
        });
    }
    if candidate.fama_retention_q16 < baseline.fama_retention_q16 {
        return Err(GateRejection {
            stage: GateStage::AntiMockingAuditor,
            reason: format!(
                "FAMA memory retention regressed ({} -> {})",
                baseline.fama_retention_q16, candidate.fama_retention_q16
            ),
            failing_receipts: Vec::new(),
        });
    }
    let strictly_better_score = candidate.primary_score_q16 > baseline.primary_score_q16;
    let equal_score_smaller_code =
        candidate.primary_score_q16 == baseline.primary_score_q16 && candidate.net_loc_delta < 0;
    if !(strictly_better_score || equal_score_smaller_code) {
        return Err(GateRejection {
            stage: GateStage::SuccessAuditor,
            reason: String::from(
                "candidate fails Pareto dominance (no score gain and no net LOC reduction)",
            ),
            failing_receipts: Vec::new(),
        });
    }
    Ok(())
}

/// Compiles one of the 5 canonical multi-agent workflow composites into a validated
/// [`WorkflowDagSpec`] (`O(W)`).
#[must_use]
pub fn canonical_workflow_dag(
    kind: WorkflowKind,
    requested_width: usize,
    partition_prefixes: &[String],
) -> WorkflowDagSpec {
    match kind {
        WorkflowKind::Generalist => WorkflowDagSpec {
            kind,
            tier: TopologyTier::SingleThread,
            max_parallel_width: 1,
            nodes: vec![DagNodeSpec {
                id: DagNodeId(0),
                role: String::from("generalist_responder"),
                system_directive: String::from(
                    "Answer accurately using grounded workspace evidence and persistent memory.",
                ),
                isolation: IsolationMode::Inherit { read_only: false },
                neurosymbolic_arm_bits: arm_bits::GROUNDED_TRANSDUCER
                    | arm_bits::RELATIONAL_BLACKBOARD,
                halving_budget: 4,
                allow_write: false,
                protected_deny_prefixes: Vec::new(),
                requires_completion_proof: false,
                parks_for_human_confirm: false,
            }],
            edges: Vec::new(),
        },
        WorkflowKind::Planning => {
            let width = requested_width.clamp(1, 3);
            WorkflowDagSpec {
                kind,
                tier: TopologyTier::PlannerExecutor,
                max_parallel_width: width,
                nodes: vec![
                    DagNodeSpec {
                        id: DagNodeId(0),
                        role: String::from("hierarchy_scope_reader"),
                        system_directive: String::from(
                            "Inspect .hexcore/ mission, initiative, and codebase boundaries read-only.",
                        ),
                        isolation: IsolationMode::Inherit { read_only: true },
                        neurosymbolic_arm_bits: arm_bits::GROUNDED_TRANSDUCER
                            | arm_bits::RELATIONAL_BLACKBOARD,
                        halving_budget: 2,
                        allow_write: false,
                        protected_deny_prefixes: Vec::new(),
                        requires_completion_proof: false,
                        parks_for_human_confirm: false,
                    },
                    DagNodeSpec {
                        id: DagNodeId(1),
                        role: String::from("hypothesis_tree_planner"),
                        system_directive: String::from(
                            "Decompose the objective into an acyclic milestone DAG with complexity bounds.",
                        ),
                        isolation: IsolationMode::Inherit { read_only: true },
                        neurosymbolic_arm_bits: arm_bits::BRANCH_SEARCH
                            | arm_bits::RELATIONAL_BLACKBOARD,
                        halving_budget: 4,
                        allow_write: false,
                        protected_deny_prefixes: Vec::new(),
                        requires_completion_proof: false,
                        parks_for_human_confirm: false,
                    },
                    DagNodeSpec {
                        id: DagNodeId(2),
                        role: String::from("milestone_artifact_sealer"),
                        system_directive: String::from(
                            "Emit verifiable MilestoneHandoffArtifact and concrete acceptance gates.",
                        ),
                        isolation: IsolationMode::Inherit { read_only: true },
                        neurosymbolic_arm_bits: arm_bits::GROUNDED_TRANSDUCER
                            | arm_bits::RELATIONAL_BLACKBOARD,
                        halving_budget: 2,
                        allow_write: false,
                        protected_deny_prefixes: Vec::new(),
                        requires_completion_proof: false,
                        parks_for_human_confirm: false,
                    },
                ],
                edges: vec![
                    DagEdge {
                        from: DagNodeId(0),
                        to: DagNodeId(1),
                        kind: DagEdgeKind::WarrantedFacts,
                    },
                    DagEdge {
                        from: DagNodeId(1),
                        to: DagNodeId(2),
                        kind: DagEdgeKind::ControlOnly,
                    },
                ],
            }
        }
        WorkflowKind::Research => {
            let k = requested_width.clamp(1, MAX_WORKFLOW_DAG_WIDTH);
            let synth_id = DagNodeId((k + 1) as u16);
            let mut nodes = Vec::with_capacity(k + 2);
            let mut edges = Vec::with_capacity(k * 2);

            nodes.push(DagNodeSpec {
                id: DagNodeId(0),
                role: String::from("obligation_splitter"),
                system_directive: String::from(
                    "Partition the research question into independent falsifiable obligations.",
                ),
                isolation: IsolationMode::Inherit { read_only: true },
                neurosymbolic_arm_bits: arm_bits::RELATIONAL_BLACKBOARD,
                halving_budget: 2,
                allow_write: false,
                protected_deny_prefixes: Vec::new(),
                requires_completion_proof: false,
                parks_for_human_confirm: false,
            });

            for idx in 1..=k {
                let nid = DagNodeId(idx as u16);
                nodes.push(DagNodeSpec {
                    id: nid,
                    role: format!("epistemic_forager_{idx}"),
                    system_directive: format!(
                        "Forage primary evidence for obligation shard #{idx} and extract warranted facts."
                    ),
                    isolation: IsolationMode::Inherit { read_only: true },
                    neurosymbolic_arm_bits: arm_bits::GROUNDED_TRANSDUCER
                        | arm_bits::RELATIONAL_BLACKBOARD,
                    halving_budget: 4,
                    allow_write: false,
                    protected_deny_prefixes: Vec::new(),
                    requires_completion_proof: false,
                    parks_for_human_confirm: false,
                });
                edges.push(DagEdge {
                    from: DagNodeId(0),
                    to: nid,
                    kind: DagEdgeKind::ControlOnly,
                });
                edges.push(DagEdge {
                    from: nid,
                    to: synth_id,
                    kind: DagEdgeKind::WarrantedFacts,
                });
            }

            nodes.push(DagNodeSpec {
                id: synth_id,
                role: String::from("warrant_synthesizer"),
                system_directive: String::from(
                    "Synthesize only Observed/Verified facts across all shards and quarantine conjectures.",
                ),
                isolation: IsolationMode::Inherit { read_only: true },
                neurosymbolic_arm_bits: arm_bits::GROUNDED_TRANSDUCER
                    | arm_bits::RELATIONAL_BLACKBOARD,
                halving_budget: 4,
                allow_write: false,
                protected_deny_prefixes: Vec::new(),
                requires_completion_proof: false,
                parks_for_human_confirm: false,
            });

            WorkflowDagSpec {
                kind,
                tier: TopologyTier::Swarm,
                max_parallel_width: k,
                nodes,
                edges,
            }
        }
        WorkflowKind::Engineering => {
            let m = if partition_prefixes.is_empty() {
                requested_width.clamp(1, 3)
            } else {
                partition_prefixes.len().clamp(1, 3)
            };
            let verify_id = DagNodeId((m + 1) as u16);
            let handoff_id = DagNodeId((m + 2) as u16);
            let mut nodes = Vec::with_capacity(m + 3);
            let mut edges = Vec::with_capacity(m * 2 + 1);

            nodes.push(DagNodeSpec {
                id: DagNodeId(0),
                role: String::from("partition_architect"),
                system_directive: String::from(
                    "Specify non-overlapping crate/module edits and target invariants.",
                ),
                isolation: IsolationMode::Inherit { read_only: true },
                neurosymbolic_arm_bits: arm_bits::BRANCH_SEARCH | arm_bits::RELATIONAL_BLACKBOARD,
                halving_budget: 4,
                allow_write: false,
                protected_deny_prefixes: Vec::new(),
                requires_completion_proof: false,
                parks_for_human_confirm: false,
            });

            for idx in 1..=m {
                let nid = DagNodeId(idx as u16);
                let isolation = if let Some(prefix) = partition_prefixes.get(idx - 1) {
                    IsolationMode::ExclusivePathPartition {
                        owned_prefixes: vec![prefix.clone()],
                    }
                } else {
                    IsolationMode::IsolatedWorktree(WorktreeSpec {
                        backend: VcsBackend::JujutsuWorkspace,
                        worktree_id: format!("eng-ws-{idx}"),
                        root_path: format!("scratch/eng-ws-{idx}"),
                        branch_or_bookmark: format!("feat/eng-shard-{idx}"),
                    })
                };
                nodes.push(DagNodeSpec {
                    id: nid,
                    role: format!("isolated_implementer_{idx}"),
                    system_directive: format!(
                        "Implement assigned partition #{idx} with bounded CEGIS repair."
                    ),
                    isolation,
                    neurosymbolic_arm_bits: arm_bits::CEGIS_ORACLE
                        | arm_bits::RELATIONAL_BLACKBOARD
                        | arm_bits::CUSTODY_MASK,
                    halving_budget: 8,
                    allow_write: true,
                    protected_deny_prefixes: Vec::new(),
                    requires_completion_proof: false,
                    parks_for_human_confirm: false,
                });
                edges.push(DagEdge {
                    from: DagNodeId(0),
                    to: nid,
                    kind: DagEdgeKind::ControlOnly,
                });
                edges.push(DagEdge {
                    from: nid,
                    to: verify_id,
                    kind: DagEdgeKind::IsolationHandoff,
                });
            }

            nodes.push(DagNodeSpec {
                id: verify_id,
                role: String::from("gate_integration_verifier"),
                system_directive: String::from(
                    "Execute confined architecture, lint, and test gates to mint CompletionProof.",
                ),
                isolation: IsolationMode::Inherit { read_only: true },
                neurosymbolic_arm_bits: arm_bits::CEGIS_ORACLE | arm_bits::RELATIONAL_BLACKBOARD,
                halving_budget: 4,
                allow_write: false,
                protected_deny_prefixes: Vec::new(),
                requires_completion_proof: true,
                parks_for_human_confirm: false,
            });
            nodes.push(DagNodeSpec {
                id: handoff_id,
                role: String::from("handoff_compressor"),
                system_directive: String::from(
                    "Summarize verified engineering changes within the 200-word handoff ceiling.",
                ),
                isolation: IsolationMode::Inherit { read_only: true },
                neurosymbolic_arm_bits: arm_bits::GROUNDED_TRANSDUCER,
                halving_budget: 2,
                allow_write: false,
                protected_deny_prefixes: Vec::new(),
                requires_completion_proof: false,
                parks_for_human_confirm: false,
            });
            edges.push(DagEdge {
                from: verify_id,
                to: handoff_id,
                kind: DagEdgeKind::ControlOnly,
            });

            WorkflowDagSpec {
                kind,
                tier: TopologyTier::Swarm,
                max_parallel_width: m,
                nodes,
                edges,
            }
        }
        WorkflowKind::BoundedRsi => {
            let deny_list: Vec<String> = CONSTITUTIONAL_DENY_PREFIXES
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
            WorkflowDagSpec {
                kind,
                tier: TopologyTier::Teamwork,
                max_parallel_width: 2,
                nodes: vec![
                    DagNodeSpec {
                        id: DagNodeId(0),
                        role: String::from("telemetry_trace_miner"),
                        system_directive: String::from(
                            "Mine inefficiency taxonomy and wake-sleep residuals for one bounded optimization target.",
                        ),
                        isolation: IsolationMode::Inherit { read_only: true },
                        neurosymbolic_arm_bits: arm_bits::GROUNDED_TRANSDUCER
                            | arm_bits::RELATIONAL_BLACKBOARD,
                        halving_budget: 2,
                        allow_write: false,
                        protected_deny_prefixes: Vec::new(),
                        requires_completion_proof: false,
                        parks_for_human_confirm: false,
                    },
                    DagNodeSpec {
                        id: DagNodeId(1),
                        role: String::from("candidate_mutator"),
                        system_directive: String::from(
                            "Apply a complexity-bounded improvement inside the isolated jj workspace without touching constitutional files.",
                        ),
                        isolation: IsolationMode::IsolatedWorktree(WorktreeSpec {
                            backend: VcsBackend::JujutsuWorkspace,
                            worktree_id: String::from("rsi-candidate"),
                            root_path: String::from("scratch/rsi-candidate"),
                            branch_or_bookmark: String::from("rsi/candidate"),
                        }),
                        neurosymbolic_arm_bits: arm_bits::CEGIS_ORACLE
                            | arm_bits::RELATIONAL_BLACKBOARD
                            | arm_bits::CUSTODY_MASK,
                        halving_budget: 8,
                        allow_write: true,
                        protected_deny_prefixes: deny_list,
                        requires_completion_proof: false,
                        parks_for_human_confirm: false,
                    },
                    DagNodeSpec {
                        id: DagNodeId(2),
                        role: String::from("baseline_profiler"),
                        system_directive: String::from(
                            "Capture immutable baseline arch, test, FAMA retention, and complexity metrics on the base commit.",
                        ),
                        isolation: IsolationMode::Inherit { read_only: true },
                        neurosymbolic_arm_bits: arm_bits::RELATIONAL_BLACKBOARD,
                        halving_budget: 2,
                        allow_write: false,
                        protected_deny_prefixes: Vec::new(),
                        requires_completion_proof: false,
                        parks_for_human_confirm: false,
                    },
                    DagNodeSpec {
                        id: DagNodeId(3),
                        role: String::from("constitutional_pareto_judge"),
                        system_directive: String::from(
                            "Run read-only constitutional xtask arch, tests, and Pareto complexity check against baseline.",
                        ),
                        isolation: IsolationMode::Inherit { read_only: true },
                        neurosymbolic_arm_bits: arm_bits::CEGIS_ORACLE
                            | arm_bits::RELATIONAL_BLACKBOARD,
                        halving_budget: 2,
                        allow_write: false,
                        protected_deny_prefixes: Vec::new(),
                        requires_completion_proof: true,
                        parks_for_human_confirm: false,
                    },
                    DagNodeSpec {
                        id: DagNodeId(4),
                        role: String::from("lineage_confirm_archiver"),
                        system_directive: String::from(
                            "Record DGM lineage manifest and park for digest-bound human promotion approval.",
                        ),
                        isolation: IsolationMode::Inherit { read_only: true },
                        neurosymbolic_arm_bits: arm_bits::GROUNDED_TRANSDUCER,
                        halving_budget: 1,
                        allow_write: false,
                        protected_deny_prefixes: Vec::new(),
                        requires_completion_proof: false,
                        parks_for_human_confirm: true,
                    },
                ],
                edges: vec![
                    DagEdge {
                        from: DagNodeId(0),
                        to: DagNodeId(1),
                        kind: DagEdgeKind::ControlOnly,
                    },
                    DagEdge {
                        from: DagNodeId(0),
                        to: DagNodeId(2),
                        kind: DagEdgeKind::ControlOnly,
                    },
                    DagEdge {
                        from: DagNodeId(1),
                        to: DagNodeId(3),
                        kind: DagEdgeKind::IsolationHandoff,
                    },
                    DagEdge {
                        from: DagNodeId(2),
                        to: DagNodeId(3),
                        kind: DagEdgeKind::BaselineReceipt,
                    },
                    DagEdge {
                        from: DagNodeId(3),
                        to: DagNodeId(4),
                        kind: DagEdgeKind::WarrantedFacts,
                    },
                ],
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_ports::topology::IntegrityMode;
    use hexcore_ports::verification::{
        CheckStatus, GateDecision, HalvingBudget, TerminalReceipt, VerificationReport,
        audit_stream_output, seal_verification,
    };

    fn mint_test_completion_proof() -> CompletionProof {
        let stdout = b"test result: ok. 14 passed; 0 failed; 0 ignored";
        let stderr = b"";
        let audited =
            audit_stream_output(IntegrityMode::Development, "cargo xtask ci", stdout, stderr)
                .unwrap();
        let report = VerificationReport {
            critic_passed: true,
            challenger_passed: true,
            anti_mocking_passed: true,
            required_checks_passed: true,
            rejection: None,
            receipts: vec![TerminalReceipt {
                command: String::from("cargo xtask ci"),
                exit_code: 0,
                stdout_digest: sha256_bytes(stdout),
                stderr_digest: sha256_bytes(stderr),
                sandbox_confined: true,
                status: CheckStatus::Passed,
            }],
            audited_outputs: vec![audited],
        };
        let mut budget = HalvingBudget::new(4);
        match seal_verification(IntegrityMode::Development, report, &mut budget) {
            GateDecision::Accepted(proof) => proof,
            other => panic!("expected Accepted, got {other:?}"),
        }
    }

    #[test]
    fn kahn_validator_rejects_cycles_and_accepts_all_five_canonical_composites() {
        for kind in [
            WorkflowKind::Generalist,
            WorkflowKind::Planning,
            WorkflowKind::Research,
            WorkflowKind::Engineering,
            WorkflowKind::BoundedRsi,
        ] {
            let spec = canonical_workflow_dag(
                kind,
                2,
                &[
                    String::from("adapters/memory"),
                    String::from("adapters/topology"),
                ],
            );
            let sched = DagScheduler::new(spec).expect("canonical DAG must be valid");
            assert!(!sched.topological_order().is_empty());
        }

        let mut cyclic = canonical_workflow_dag(WorkflowKind::Planning, 2, &[]);
        cyclic.edges.push(DagEdge {
            from: DagNodeId(2),
            to: DagNodeId(0),
            kind: DagEdgeKind::ControlOnly,
        });
        assert!(matches!(
            DagScheduler::new(cyclic),
            Err(TopologyError::CyclicWorkflowDag { .. })
        ));
    }

    #[test]
    fn engineering_dag_enforces_disjoint_path_isolation_and_completion_proof() {
        let overlapping = canonical_workflow_dag(
            WorkflowKind::Engineering,
            2,
            &[
                String::from("crates/hexcore-runtime"),
                String::from("crates/hexcore-runtime/src"),
            ],
        );
        let mut sched = DagScheduler::new(overlapping).unwrap();
        let empty_wt = BTreeMap::new();
        let e0 = sched.step(DagInput::Start, &empty_wt).unwrap();
        assert_eq!(e0.len(), 1);

        // Finishing node 0 attempts to spawn both overlapping implementers concurrently -> rejected!
        let err = sched
            .step(
                DagInput::NodeFinished {
                    node_id: DagNodeId(0),
                    artifact: DagNodeArtifact {
                        summary: String::from("planned"),
                        ..Default::default()
                    },
                    completion_proof: None,
                },
                &empty_wt,
            )
            .unwrap_err();
        assert!(matches!(
            err,
            TopologyError::OverlappingPathPartition { .. }
        ));
    }

    #[test]
    fn bounded_rsi_enforces_constitutional_ringfence_pareto_gate_and_digest_confirm() {
        let spec = canonical_workflow_dag(WorkflowKind::BoundedRsi, 2, &[]);
        let mut sched = DagScheduler::new(spec).unwrap();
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

        let start_fx = sched.step(DagInput::Start, &wt).unwrap();
        assert_eq!(start_fx.len(), 1);

        // Complete v0 -> spawns v1 (jj mutator) and v2 (baseline profiler) in parallel!
        let fanout = sched
            .step(
                DagInput::NodeFinished {
                    node_id: DagNodeId(0),
                    artifact: DagNodeArtifact {
                        summary: String::from("target: reduce allocations"),
                        ..Default::default()
                    },
                    completion_proof: None,
                },
                &wt,
            )
            .unwrap();
        assert_eq!(fanout.len(), 2);

        // Verify constitutional tamper check: if v1 touches `xtask/src/arch.rs`, workflow aborts!
        let mut tamper_sched =
            DagScheduler::new(canonical_workflow_dag(WorkflowKind::BoundedRsi, 2, &[])).unwrap();
        tamper_sched.step(DagInput::Start, &wt).unwrap();
        tamper_sched
            .step(
                DagInput::NodeFinished {
                    node_id: DagNodeId(0),
                    artifact: DagNodeArtifact::default(),
                    completion_proof: None,
                },
                &wt,
            )
            .unwrap();
        let tamper_out = tamper_sched
            .step(
                DagInput::NodeFinished {
                    node_id: DagNodeId(1),
                    artifact: DagNodeArtifact {
                        summary: String::from("weakened arch rules"),
                        touched_files: vec![String::from("xtask/src/arch.rs")],
                        ..Default::default()
                    },
                    completion_proof: None,
                },
                &wt,
            )
            .unwrap();
        assert!(matches!(
            tamper_out.as_slice(),
            [DagEffect::WorkflowAborted {
                failed_node: DagNodeId(1),
                ..
            }]
        ));

        // Clean v1 + v2 -> Pareto check -> v3 judge with CompletionProof -> v4 parks for HumanConfirm!
        let base_sample = RsiParetoSample {
            arch_passed: true,
            tests_passed: true,
            primary_score_q16: 50_000,
            fama_retention_q16: 60_000,
            net_loc_delta: 0,
            max_complexity_tier: 2,
        };
        let cand_sample = RsiParetoSample {
            arch_passed: true,
            tests_passed: true,
            primary_score_q16: 54_000,
            fama_retention_q16: 61_000,
            net_loc_delta: 25,
            max_complexity_tier: 2,
        };
        assert!(evaluate_rsi_pareto(&base_sample, &cand_sample, 100).is_ok());

        // Regressed complexity tier or regressed FAMA must fail Pareto gate.
        let bad_complexity = RsiParetoSample {
            max_complexity_tier: 3,
            ..cand_sample
        };
        assert!(evaluate_rsi_pareto(&base_sample, &bad_complexity, 100).is_err());

        sched
            .step(
                DagInput::NodeFinished {
                    node_id: DagNodeId(1),
                    artifact: DagNodeArtifact {
                        summary: String::from("patched memory loop"),
                        touched_files: vec![String::from("adapters/memory/src/store.rs")],
                        baseline_or_candidate_sample: Some(cand_sample),
                        ..Default::default()
                    },
                    completion_proof: None,
                },
                &wt,
            )
            .unwrap();
        let to_judge = sched
            .step(
                DagInput::NodeFinished {
                    node_id: DagNodeId(2),
                    artifact: DagNodeArtifact {
                        summary: String::from("baseline measured"),
                        baseline_or_candidate_sample: Some(base_sample),
                        ..Default::default()
                    },
                    completion_proof: None,
                },
                &wt,
            )
            .unwrap();
        assert_eq!(to_judge.len(), 1);

        let to_archive = sched
            .step(
                DagInput::NodeFinished {
                    node_id: DagNodeId(3),
                    artifact: DagNodeArtifact {
                        summary: String::from("pareto accepted"),
                        warranted_facts: vec![(
                            String::from("rsi_candidate"),
                            String::from("pareto_dominates"),
                            String::from("develop"),
                        )],
                        ..Default::default()
                    },
                    completion_proof: Some(mint_test_completion_proof()),
                },
                &wt,
            )
            .unwrap();
        assert_eq!(to_archive.len(), 1);

        let parked = sched
            .step(
                DagInput::NodeFinished {
                    node_id: DagNodeId(4),
                    artifact: DagNodeArtifact {
                        summary: String::from("promote rsi/candidate"),
                        ..Default::default()
                    },
                    completion_proof: None,
                },
                &wt,
            )
            .unwrap();
        let digest = match parked.as_slice() {
            [DagEffect::ParkForHumanConfirm { prompt_digest, .. }] => *prompt_digest,
            other => panic!("expected ParkForHumanConfirm, got {other:?}"),
        };

        // Wrong digest rejected; exact digest completes workflow!
        assert!(
            sched
                .step(
                    DagInput::HumanConfirmResolved {
                        node_id: DagNodeId(4),
                        approved: true,
                        approved_digest: Some([0u8; 32]),
                    },
                    &wt
                )
                .is_err()
        );
        let done = sched
            .step(
                DagInput::HumanConfirmResolved {
                    node_id: DagNodeId(4),
                    approved: true,
                    approved_digest: Some(digest),
                },
                &wt,
            )
            .unwrap();
        assert!(matches!(
            done.as_slice(),
            [DagEffect::WorkflowCompleted { .. }]
        ));
    }
}
