#![forbid(unsafe_code)]

//! Progressive multi-agent orchestration topology ports, Swarm board contracts,
//! Teamwork handoff artifacts, and port-minted [`WorktreeIsolationProof`].

use alloc::string::String;
use alloc::vec::Vec;
use core::alloc::Allocator;

use crate::verification::CompletionProof;

/// Unforgeable ZST proving workspace writes are single-writer, pairwise
/// path-partitioned without overlap, or isolated in a dedicated VCS worktree.
///
/// Constructible exclusively inside [`mint_isolation_proof`].
#[derive(Debug)]
pub struct WorktreeIsolationProof {
    _private: (),
}

/// Progressive opt-in orchestration tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopologyTier {
    SingleThread,
    PlannerExecutor,
    Swarm,
    Teamwork,
}

/// Verification rigor locked by Phase 1 Teamwork scoping or Goal Mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityMode {
    Development,
    Demo,
    StrictFromScratchBenchmark,
}

/// Deterministic escalation triggers transferring control from Executor to Planner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EscalationTrigger {
    ConsecutiveVerificationFailures { count: u32 },
    UnexpectedBehavior { tool_name: String, reason: String },
    MilestoneReached { milestone_id: String },
    UserSteer { request_id: String },
}

/// Supported version-control worktree backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VcsBackend {
    GitWorktree,
    JujutsuWorkspace,
}

/// Specification for spawning an isolated per-worker checkout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeSpec {
    pub backend: VcsBackend,
    pub worktree_id: String,
    pub root_path: String,
    pub branch_or_bookmark: String,
}

/// Adapter-reported checkout state checked before minting [`WorktreeIsolationProof`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedWorktree {
    pub backend: VcsBackend,
    pub worktree_id: String,
    pub root_path: String,
    pub repo_has_jj: bool,
}

/// Physical or path-level write isolation mode for spawned agents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IsolationMode {
    Inherit { read_only: bool },
    ExclusivePathPartition { owned_prefixes: Vec<String> },
    IsolatedWorktree(WorktreeSpec),
}

/// Classification of append-only Swarm public board messages.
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

/// Unsequenced Swarm board submission; [`SwarmBoardPort::post`] assigns `seq`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewBoardMessage<A: Allocator = alloc::alloc::Global> {
    pub sender: String,
    pub kind: BoardMessageKind,
    pub broadcast: bool,
    pub mentions: Vec<String, A>,
    pub timestamp_ms: u64,
    pub body: String,
}

/// Sequenced append-only Swarm public board record.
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

/// Structured handoff payload seeding a fresh Teamwork successor orchestrator.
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

/// Topology and workspace-isolation error variants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TopologyError {
    OverlappingPathPartition {
        worker_a: String,
        worker_b: String,
        conflict: String,
    },
    InvalidPathPrefix {
        prefix: String,
    },
    ConcurrentUnisolatedWriter,
    WorktreeCollision {
        worktree_id: String,
    },
    ColocatedJujutsuViolation,
    EscalationRequired(EscalationTrigger),
    MissingPromptArtifact,
    BoardWakeCursorOutOfRange {
        since_seq: u64,
        head_seq: u64,
    },
    BudgetExhausted,
    EmptyWorkflowDag,
    DuplicateDagNode {
        node_id: u16,
    },
    UnknownDagEndpoint {
        from: u16,
        to: u16,
    },
    CyclicWorkflowDag {
        cycle_nodes: Vec<u16>,
    },
    MaxWidthExceeded {
        requested: usize,
        max_allowed: usize,
    },
    ProtectedPathViolation {
        node_id: u16,
        path: String,
    },
    BackendFailure(String),
}

/// Driven port implemented by outer VCS worktree adapters (`git worktree` or `jj workspace`).
pub trait WorkspaceIsolatorPort {
    type Err;

    fn prepare_worktree(&mut self, spec: &WorktreeSpec) -> Result<PreparedWorktree, Self::Err>;
    fn teardown_worktree(&mut self, worktree_id: &str) -> Result<(), Self::Err>;
}

/// Normalizes a relative repository path prefix with a trailing `'/'`, rejecting
/// root, empty, backslash, NUL, or parent-traversal (`..`) inputs.
///
/// Appending `'/'` ensures every descendant `a/<child>/` sorts contiguously
/// immediately after `a/` regardless of characters below `'/'` (`'-'`, `'.'`).
fn normalize_prefix(raw: &str) -> Result<String, TopologyError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
    {
        return Err(TopologyError::InvalidPathPrefix {
            prefix: String::from(raw),
        });
    }
    let mut parts = Vec::new();
    for seg in trimmed.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                return Err(TopologyError::InvalidPathPrefix {
                    prefix: String::from(raw),
                });
            }
            s => parts.push(s),
        }
    }
    if parts.is_empty() {
        return Err(TopologyError::InvalidPathPrefix {
            prefix: String::from(raw),
        });
    }
    let mut out = parts.join("/");
    out.push('/');
    Ok(out)
}

/// Port-owned minting boundary: validates isolation invariants before constructing
/// [`WorktreeIsolationProof`].
///
/// Time complexity: `O(P log P)` for `ExclusivePathPartition` (`P` total prefixes);
/// `O(W)` for `IsolatedWorktree` (`W` active worktrees); `O(1)` for `Inherit`.
/// Space complexity: `O(P)` for sorted prefix verification.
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
            if owned_prefixes.is_empty() {
                return Err(TopologyError::InvalidPathPrefix {
                    prefix: String::new(),
                });
            }
            let mut all = Vec::with_capacity(active_prefixes.len() + owned_prefixes.len());
            for prefix in active_prefixes.iter().chain(owned_prefixes.iter()) {
                all.push(normalize_prefix(prefix)?);
            }
            all.sort();
            for pair in all.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                if b.starts_with(a.as_str()) {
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
                return Err(TopologyError::BackendFailure(String::from(
                    "worktree spec mismatch",
                )));
            }
            Ok(WorktreeIsolationProof { _private: () })
        }
    }
}

/// Core orchestration topology seam unified with Rust `1.100.1` `!` for infallible adapters.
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

/// Hard architectural fan-out ceiling across concurrent workflow DAG nodes.
pub const MAX_WORKFLOW_DAG_WIDTH: usize = 4;

/// Canonical multi-agent workflow composite archetype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WorkflowKind {
    Generalist,
    Planning,
    Research,
    Engineering,
    BoundedRsi,
}

impl WorkflowKind {
    /// Stable lowercase identifier for telemetry and CLI flags (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Generalist => "generalist",
            Self::Planning => "planning",
            Self::Research => "research",
            Self::Engineering => "engineering",
            Self::BoundedRsi => "bounded_rsi",
        }
    }

    /// Parses a workflow composite name (`O(|raw|)`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "generalist" => Some(Self::Generalist),
            "planning" => Some(Self::Planning),
            "research" => Some(Self::Research),
            "engineering" => Some(Self::Engineering),
            "bounded_rsi" | "rsi" => Some(Self::BoundedRsi),
            _ => None,
        }
    }
}

/// Compact topological node identifier within a [`WorkflowDagSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DagNodeId(pub u16);

/// Proof-carrying dependency contract along a directed edge `from -> to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DagEdgeKind {
    /// Pure sequencing barrier with summary handoff.
    ControlOnly,
    /// Propagates only grounded (`Observed` / `Verified`) blackboard facts; drops `Conjectured`.
    WarrantedFacts,
    /// Transfers isolated partition/worktree outputs to a downstream integration verifier.
    IsolationHandoff,
    /// Supplies immutable baseline benchmark and architecture metrics to a Pareto judge.
    BaselineReceipt,
}

/// Directed dependency edge inside an acyclic [`WorkflowDagSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DagEdge {
    pub from: DagNodeId,
    pub to: DagNodeId,
    pub kind: DagEdgeKind,
}

/// Declarative specification of a single node in a [`WorkflowDagSpec`].
///
/// Iterative refinement is strictly intra-node via `halving_budget` (`floor(log2(b))`),
/// keeping the outer inter-agent graph strictly acyclic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DagNodeSpec {
    pub id: DagNodeId,
    pub role: String,
    pub system_directive: String,
    pub isolation: IsolationMode,
    pub neurosymbolic_arm_bits: u8,
    pub halving_budget: u64,
    pub allow_write: bool,
    pub protected_deny_prefixes: Vec<String>,
    pub requires_completion_proof: bool,
    pub parks_for_human_confirm: bool,
}

/// Acyclic multi-agent workflow composite specification lowered onto `PersistentSession` workers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkflowDagSpec {
    pub kind: WorkflowKind,
    pub tier: TopologyTier,
    pub max_parallel_width: usize,
    pub nodes: Vec<DagNodeSpec>,
    pub edges: Vec<DagEdge>,
}

/// Complexity-aware evaluation vector compared by the ring-fenced `BoundedRsi` Pareto gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RsiParetoSample {
    pub arch_passed: bool,
    pub tests_passed: bool,
    pub primary_score_q16: u16,
    pub fama_retention_q16: u16,
    pub net_loc_delta: i32,
    pub max_complexity_tier: u8,
}

/// Append-only public Swarm board with zero-token sleep cursor checks.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inherit_blocks_concurrent_writer() {
        assert!(
            mint_isolation_proof(
                &IsolationMode::Inherit { read_only: true },
                3,
                &[],
                &[],
                None
            )
            .is_ok()
        );
        assert!(
            mint_isolation_proof(
                &IsolationMode::Inherit { read_only: false },
                0,
                &[],
                &[],
                None
            )
            .is_ok()
        );
        assert_eq!(
            mint_isolation_proof(
                &IsolationMode::Inherit { read_only: false },
                1,
                &[],
                &[],
                None
            )
            .unwrap_err(),
            TopologyError::ConcurrentUnisolatedWriter
        );
    }

    #[test]
    fn path_partition_detects_overlaps_and_allows_sibling_prefixes() {
        let active = alloc::vec![String::from("./crates/hexcore-ports/")];
        let disjoint = IsolationMode::ExclusivePathPartition {
            owned_prefixes: alloc::vec![String::from("crates/hexcore-ports2/src")],
        };
        assert!(mint_isolation_proof(&disjoint, 1, &active, &[], None).is_ok());

        let overlap = IsolationMode::ExclusivePathPartition {
            owned_prefixes: alloc::vec![String::from("crates/hexcore-ports/src/topology.rs")],
        };
        assert!(matches!(
            mint_isolation_proof(&overlap, 1, &active, &[], None),
            Err(TopologyError::OverlappingPathPartition { .. })
        ));

        let traversal = IsolationMode::ExclusivePathPartition {
            owned_prefixes: alloc::vec![String::from("crates/../secrets")],
        };
        assert!(matches!(
            mint_isolation_proof(&traversal, 1, &[], &[], None),
            Err(TopologyError::InvalidPathPrefix { .. })
        ));

        // Regression: '-' (45) and '.' (46) sort before '/' (47) on bare strings,
        // so trailing '/' is required to keep crates/hexcore/src/ contiguous after crates/hexcore/.
        let hyphen_sibling = alloc::vec![
            String::from("crates/hexcore"),
            String::from("crates/hexcore-ports"),
            String::from("crates/hexcore.rs"),
        ];
        let nested_child = IsolationMode::ExclusivePathPartition {
            owned_prefixes: alloc::vec![String::from("crates/hexcore/src")],
        };
        assert!(matches!(
            mint_isolation_proof(&nested_child, 1, &hyphen_sibling, &[], None),
            Err(TopologyError::OverlappingPathPartition { .. })
        ));

        for bad in ["crates\\hexcore", "crates/hexcore\0"] {
            let mode = IsolationMode::ExclusivePathPartition {
                owned_prefixes: alloc::vec![String::from(bad)],
            };
            assert!(matches!(
                mint_isolation_proof(&mode, 1, &[], &[], None),
                Err(TopologyError::InvalidPathPrefix { .. })
            ));
        }
    }

    #[test]
    fn colocated_jj_rejects_git_worktree_and_allows_jj_workspace() {
        let git_spec = WorktreeSpec {
            backend: VcsBackend::GitWorktree,
            worktree_id: String::from("ws-1"),
            root_path: String::from("scratch/ws-1"),
            branch_or_bookmark: String::from("feat/ws-1"),
        };
        let bad_prep = PreparedWorktree {
            backend: VcsBackend::GitWorktree,
            worktree_id: String::from("ws-1"),
            root_path: String::from("scratch/ws-1"),
            repo_has_jj: true,
        };
        assert_eq!(
            mint_isolation_proof(
                &IsolationMode::IsolatedWorktree(git_spec),
                1,
                &[],
                &[],
                Some(&bad_prep),
            )
            .unwrap_err(),
            TopologyError::ColocatedJujutsuViolation
        );

        let jj_spec = WorktreeSpec {
            backend: VcsBackend::JujutsuWorkspace,
            worktree_id: String::from("ws-2"),
            root_path: String::from("scratch/ws-2"),
            branch_or_bookmark: String::from("feat/ws-2"),
        };
        let ok_prep = PreparedWorktree {
            backend: VcsBackend::JujutsuWorkspace,
            worktree_id: String::from("ws-2"),
            root_path: String::from("scratch/ws-2"),
            repo_has_jj: true,
        };
        assert!(
            mint_isolation_proof(
                &IsolationMode::IsolatedWorktree(jj_spec.clone()),
                1,
                &[],
                &[],
                Some(&ok_prep),
            )
            .is_ok()
        );
        assert_eq!(
            mint_isolation_proof(
                &IsolationMode::IsolatedWorktree(jj_spec),
                1,
                &[],
                &[String::from("ws-2")],
                Some(&ok_prep),
            )
            .unwrap_err(),
            TopologyError::WorktreeCollision {
                worktree_id: String::from("ws-2")
            }
        );
    }
}
