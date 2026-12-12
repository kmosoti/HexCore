#![forbid(unsafe_code)]

//! Neuro-guided proof-tree search controller and dual-custody symbolic constraint
//! enforcement (`#24`, Track C).
//!
//! Coordinates [`KernelAgenda`] branch selection with [`SessionLedger::checkout_branch`]
//! so dead-end hypothesis prose rewinds cleanly to `fork_seed` while structured
//! [`CounterexampleWitness`] records persist across branches in Zone 3. Also provides
//! `O(|args_json|)` post-sample symbolic constraint checking for hosted endpoints and
//! schema masking for `PinnedEngine` checkpoints.
//!
//! Time complexity: `O(D)` branch switch (`D <= N` ledger depth), `O(|args_json|)`
//! post-sample constraint validation.
//! Space complexity: `O(B_open)` capped at `max_width <= 3`.

pub mod dag;
pub use dag::{
    CONSTITUTIONAL_DENY_PREFIXES, DagEffect, DagInput, DagNodeArtifact, DagNodeState, DagScheduler,
    arm_bits, canonical_workflow_dag, evaluate_rsi_pareto,
};

use std::collections::BTreeMap;

use hexcore_kernel::agenda::{AgendaEffect, AgendaError, BranchPolicy, KernelAgenda, KernelEvent};
use hexcore_kernel::context::ServingCustody;
use hexcore_kernel::epistemic::ObligationId;
use hexcore_kernel::json::{Json, push_json_escaped};
use hexcore_kernel::lease::ActiveLeaseProof;
use hexcore_kernel::ledger::{EventId, SessionLedger};
use hexcore_ports::blackboard::{CounterexampleWitness, OracleKind, SymbolicConstraintSpec};

/// Maximum parallel hypothesis width permitted by [`NeurosymbolicSearchController`].
pub const MAX_SEARCH_WIDTH: usize = 3;

/// Bounded best-first / DFS search controller driving `KernelAgenda` and `SessionLedger`.
#[derive(Debug, Clone)]
pub struct NeurosymbolicSearchController {
    agenda: KernelAgenda,
    fork_seed: EventId,
    max_width: usize,
    active_branches: BTreeMap<ObligationId, EventId>,
    pruned_witnesses: Vec<CounterexampleWitness>,
}

impl NeurosymbolicSearchController {
    /// Creates a search controller anchored at `fork_seed` using custody-weighted
    /// branch stickiness (`O(1)`).
    #[must_use]
    pub fn new(fork_seed: EventId, custody: ServingCustody, max_width: usize) -> Self {
        let clamped_width = max_width.clamp(1, MAX_SEARCH_WIDTH);
        let policy = BranchPolicy::for_custody(custody, clamped_width);
        Self {
            agenda: KernelAgenda::new(policy, Some(fork_seed)),
            fork_seed,
            max_width: clamped_width,
            active_branches: BTreeMap::new(),
            pruned_witnesses: Vec::new(),
        }
    }

    /// Returns the immutable fork seed preserved across dead-end branch rollbacks (`O(1)`).
    #[must_use]
    pub const fn fork_seed(&self) -> EventId {
        self.fork_seed
    }

    /// Returns a read-only view of pruned counterexample witnesses retained across branches (`O(1)`).
    #[must_use]
    pub fn pruned_witnesses(&self) -> &[CounterexampleWitness] {
        &self.pruned_witnesses
    }

    /// Returns the underlying [`KernelAgenda`] (`O(1)`).
    #[must_use]
    pub const fn agenda(&self) -> &KernelAgenda {
        &self.agenda
    }

    /// Registers a new hypothesis branch up to `max_width` (`O(log W)`).
    pub fn register_branch(
        &mut self,
        obligation_id: ObligationId,
        branch_head: EventId,
        initial_budget: u64,
    ) -> Result<Vec<AgendaEffect>, AgendaError> {
        if self.active_branches.len() >= self.max_width
            && !self.active_branches.contains_key(&obligation_id)
        {
            return Ok(Vec::new());
        }
        self.active_branches.insert(obligation_id, branch_head);
        self.agenda.ingest(KernelEvent::ObligationOpened {
            id: obligation_id,
            branch_head,
            initial_budget,
        })
    }

    /// Rewinds `ledger` cleanly to `fork_seed` when a hypothesis branch fails, retaining
    /// `witness` for cross-branch Zone 3 projection while preserving `[Zone 1 + Seed Zone 2]`
    /// prefix bytes (`O(D)`).
    pub fn rollback_failed_branch(
        &mut self,
        ledger: &mut SessionLedger,
        lease: &ActiveLeaseProof,
        failed_obligation: ObligationId,
        witness: CounterexampleWitness,
    ) -> Result<Vec<AgendaEffect>, String> {
        self.pruned_witnesses.push(witness);
        ledger
            .checkout_branch(self.fork_seed, lease)
            .map_err(|e| format!("failed to checkout fork seed: {e:?}"))?;
        self.agenda.set_active_branch(self.fork_seed);
        self.agenda
            .ingest(KernelEvent::OracleSettled {
                obligation_id: failed_obligation,
                exit_code: 1,
                negative_exit_code: 1,
                sandbox_confined: true,
                witness_hash: None,
            })
            .map_err(|e| format!("agenda settle failed: {e:?}"))
    }

    /// Synchronizes any `CheckoutLedgerBranch` effect emitted by `agenda` onto `ledger` (`O(D)`).
    pub fn apply_agenda_effects(
        &self,
        ledger: &mut SessionLedger,
        lease: &ActiveLeaseProof,
        effects: &[AgendaEffect],
    ) -> Result<(), String> {
        for eff in effects {
            if let AgendaEffect::CheckoutLedgerBranch { target_head } = eff {
                ledger
                    .checkout_branch(*target_head, lease)
                    .map_err(|e| format!("checkout branch failed: {e:?}"))?;
            }
        }
        Ok(())
    }
}

/// Post-sample `O(|args_json|)` validator verifying concrete tool arguments against
/// [`SymbolicConstraintSpec`] on `OpaqueVendorApi` / `ManagedOpenWeights` endpoints
/// (or as a defense-in-depth check after `PinnedEngine` sampling).
pub fn validate_symbolic_constraints(
    spec: &SymbolicConstraintSpec,
    args_json: &str,
) -> Result<(), CounterexampleWitness> {
    if spec.is_empty() {
        return Ok(());
    }
    let parsed = Json::parse(args_json).map_err(|err| {
        CounterexampleWitness::bounded(
            OracleKind::SymbolicConstraint,
            String::from("BAD_JSON_ARGS"),
            None,
            None,
            &err,
            None,
            true,
        )
    })?;

    if !spec.allowed_rel_paths.is_empty() {
        let check_path = |p: &str| -> Result<(), CounterexampleWitness> {
            if !spec
                .allowed_rel_paths
                .iter()
                .any(|allowed| p == allowed || p.starts_with(allowed))
            {
                return Err(CounterexampleWitness::bounded(
                    OracleKind::SymbolicConstraint,
                    String::from("DISALLOWED_PATH"),
                    Some(p.to_owned()),
                    None,
                    &format!("path `{p}` violates SymbolicConstraintSpec allowed_rel_paths"),
                    None,
                    true,
                ));
            }
            Ok(())
        };
        for key in ["rel_path", "path"] {
            if let Some(p) = parsed.field(key).and_then(Json::as_str) {
                check_path(p)?;
            }
        }
        if let Some(reqs) = parsed.field("requests").and_then(Json::as_array) {
            for item in reqs {
                for key in ["rel_path", "path"] {
                    if let Some(p) = item.field(key).and_then(Json::as_str) {
                        check_path(p)?;
                    }
                }
            }
        }
    }

    if !spec.allowed_symbols.is_empty()
        && let Some(sym) = parsed.field("symbol").and_then(Json::as_str)
        && !spec.allowed_symbols.iter().any(|allowed| allowed == sym)
    {
        return Err(CounterexampleWitness::bounded(
            OracleKind::SymbolicConstraint,
            String::from("UNKNOWN_SYMBOL"),
            None,
            None,
            &format!("symbol `{sym}` is absent from SymbolicConstraintSpec allowed_symbols"),
            None,
            true,
        ));
    }

    Ok(())
}

/// Builds a JSON Schema constraint fragment (`enum` lists) suitable for `PinnedEngine`
/// structured/grammar masking (`O(P + S)`).
#[must_use]
pub fn build_pinned_constraint_schema(spec: &SymbolicConstraintSpec) -> String {
    let mut out = String::from("{\"type\":\"object\",\"properties\":{");
    let mut need_comma = false;
    if !spec.allowed_rel_paths.is_empty() {
        out.push_str("\"rel_path\":{\"type\":\"string\",\"enum\":[");
        for (idx, path) in spec.allowed_rel_paths.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            push_json_escaped(&mut out, path);
        }
        out.push_str("]}");
        need_comma = true;
    }
    if !spec.allowed_symbols.is_empty() {
        if need_comma {
            out.push(',');
        }
        out.push_str("\"symbol\":{\"type\":\"string\",\"enum\":[");
        for (idx, sym) in spec.allowed_symbols.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            push_json_escaped(&mut out, sym);
        }
        out.push_str("]}");
    }
    out.push_str("}}");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_kernel::context::{
        ProjectionConfig, RuleOverflowPolicy, SessionPrefix, VolatileTail, project_context_in,
    };
    use hexcore_kernel::lease::LeaseState;
    use hexcore_kernel::ledger::{
        EventVisibility, SessionEvent, SessionEventRecord, TurnId, TurnStatus, WorkItemId, WorkerId,
    };
    use std::alloc::Global;

    #[test]
    fn branch_rollback_restores_fork_seed_and_preserves_prefix_bytes() {
        let mut lease = LeaseState::new(WorkItemId(1));
        let guard = lease.claim_lease(WorkerId(1), 0).unwrap();
        let mut ledger = SessionLedger::new(WorkItemId(1));
        let e1 = EventId(1);
        ledger
            .append_with_proof(
                SessionEventRecord {
                    id: e1,
                    parent_id: None,
                    seq: 0,
                    turn_id: None,
                    step_id: None,
                    composite_id: None,
                    visibility: EventVisibility::AuditOnly,
                    kind: SessionEvent::SessionHeader {
                        work_item_id: WorkItemId(1),
                        schema_version: 1,
                    },
                },
                guard.proof(),
            )
            .unwrap();
        let seed_id = EventId(2);
        ledger
            .append_with_proof(
                SessionEventRecord {
                    id: seed_id,
                    parent_id: Some(e1),
                    seq: 1,
                    turn_id: Some(TurnId(1)),
                    step_id: None,
                    composite_id: None,
                    visibility: EventVisibility::Surface,
                    kind: SessionEvent::UserMessage {
                        content: String::from("fix bug"),
                    },
                },
                guard.proof(),
            )
            .unwrap();

        let prefix = SessionPrefix::new(
            String::from("sys"),
            String::new(),
            &[],
            RuleOverflowPolicy::Reject,
            vec![],
            vec![],
        )
        .unwrap();
        let baseline_ctx = project_context_in(
            &ledger,
            &prefix,
            Some(TurnId(1)),
            TurnStatus::Active,
            VolatileTail::default(),
            &ProjectionConfig::default(),
            Global,
        )
        .unwrap();
        let baseline_hash = baseline_ctx.cache_breakpoint.zone12_prefix_hash;

        // Explore failing branch H_1 under seed_id.
        ledger
            .append_with_proof(
                SessionEventRecord {
                    id: EventId(3),
                    parent_id: Some(seed_id),
                    seq: 2,
                    turn_id: Some(TurnId(1)),
                    step_id: None,
                    composite_id: None,
                    visibility: EventVisibility::Surface,
                    kind: SessionEvent::AssistantMessage {
                        visible_text: String::from("dead-end repair attempt"),
                        reasoning_content: None,
                        interrupted: false,
                    },
                },
                guard.proof(),
            )
            .unwrap();

        let mut controller = NeurosymbolicSearchController::new(
            seed_id,
            ServingCustody::PinnedEngine {
                non_folding_template: true,
            },
            3,
        );
        controller
            .register_branch(ObligationId(1), seed_id, 4)
            .unwrap();

        let witness = CounterexampleWitness::bounded(
            OracleKind::Compiler,
            String::from("E0425"),
            Some(String::from("src/lib.rs")),
            Some((12, 12)),
            "cannot find value `missing`",
            Some(ObligationId(1)),
            true,
        );
        controller
            .rollback_failed_branch(&mut ledger, guard.proof(), ObligationId(1), witness)
            .unwrap();

        assert_eq!(ledger.active_head, Some(seed_id));
        assert_eq!(controller.pruned_witnesses().len(), 1);

        let rolled_back_ctx = project_context_in(
            &ledger,
            &prefix,
            Some(TurnId(1)),
            TurnStatus::Active,
            VolatileTail::default(),
            &ProjectionConfig::default(),
            Global,
        )
        .unwrap();
        assert_eq!(
            rolled_back_ctx.cache_breakpoint.zone12_prefix_hash,
            baseline_hash
        );
    }

    #[test]
    fn symbolic_constraints_reject_disallowed_paths_and_symbols_and_emit_pinned_schema() {
        let spec = SymbolicConstraintSpec {
            allowed_rel_paths: vec![String::from("src/lib.rs")],
            allowed_symbols: vec![String::from("verify_step")],
        };

        assert!(
            validate_symbolic_constraints(
                &spec,
                "{\"rel_path\":\"src/lib.rs\",\"symbol\":\"verify_step\"}"
            )
            .is_ok()
        );

        let path_err = validate_symbolic_constraints(&spec, "{\"rel_path\":\"secrets/token.txt\"}")
            .unwrap_err();
        assert_eq!(path_err.error_code, "DISALLOWED_PATH");

        let sym_err =
            validate_symbolic_constraints(&spec, "{\"symbol\":\"hallucinated_fn\"}").unwrap_err();
        assert_eq!(sym_err.error_code, "UNKNOWN_SYMBOL");

        let schema = build_pinned_constraint_schema(&spec);
        assert!(schema.contains("\"enum\":[\"src/lib.rs\"]"));
        assert!(schema.contains("\"enum\":[\"verify_step\"]"));
    }
}
