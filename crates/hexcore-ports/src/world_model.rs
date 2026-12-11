#![forbid(unsafe_code)]

//! Substrate-agnostic causal world-model port and 3-tier epistemic containment (`M-Epistemic-Stitch`).
//!
//! Binds replaceable plastic world models (Substrate A executable/relational rule stores,
//! Substrate B fast-weight latent predictors, or Substrate C wake-sleep LoRA hybrids) behind
//! unforgeable kernel proofs (`SealedPredictionProof`, `EpistemicGainWarrant`) and
//! `PolicyGate` 3-tier experiment containment without leaking neural types into `hexcore-kernel`.
//!
//! Time complexity: `O(1)` for `NoopWorldModel` and `CuriosityContainmentEvaluator`.
//! Space complexity: `O(1)` auxiliary space.

use alloc::string::String;

pub use hexcore_kernel::epistemic::{
    EpistemicGainWarrant, EpistemicOutcome, EpistemicStatus, HypothesisId, LocusClass,
    LocusEpistemicState, LocusId, PredictionEnvelope, ProbeId, SealedPredictionProof,
    WorldModelDigest,
};
pub use hexcore_kernel::lease::CuriosityLease;

use crate::intervention::gate::{
    EvaluatorTier, InterventionVerdict, PolicyEvaluator, ResolvedArgs,
};

/// Containment tier classifying an epistemic foraging action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExperimentTier {
    /// Read-only inspection or counterfactual micro-experiment inside network-isolated OS sandbox.
    Tier0SandboxReadOnly,
    /// Clarifying or exploratory question directed to the human, metered by interruption budget.
    Tier1ConversationalQuery,
    /// Any non-ephemeral workspace, system, or network mutation requiring explicit human/policy warrant.
    Tier2ExternalMutation,
}

/// Proposed interventional probe emitted by a [`WorldModelPort`] under a [`CuriosityLease`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeIntent {
    pub locus_id: LocusId,
    pub tier: ExperimentTier,
    pub action_name: String,
    pub args_json: String,
    pub state_action_digest: [u8; 32],
    pub est_tokens: u64,
}

/// Ground observation returned after an interventional probe settles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservationRef {
    pub locus_id: LocusId,
    pub state_action_digest: [u8; 32],
    pub observation_digest: [u8; 32],
    pub summary: String,
    pub status: EpistemicStatus,
}

/// Held-out grounded canary probe used to detect plasticity regression or forgetting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroundedCanary {
    pub locus_id: LocusId,
    pub state_action_digest: [u8; 32],
    pub expected_observation_digest: [u8; 32],
}

/// Aggregate result of evaluating held-out [`GroundedCanary`] checks after consolidation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CanaryVerdict {
    pub passed: usize,
    pub failed: usize,
}

impl CanaryVerdict {
    /// Returns `true` when zero canary checks regressed (`O(1)`).
    #[must_use]
    pub const fn is_ok(self) -> bool {
        self.failed == 0
    }
}

/// Driven port implemented by replaceable plastic world-model substrates.
///
/// Consolidating plastic state requires an unforgeable [`EpistemicGainWarrant`] minted by
/// `hexcore-kernel` strictly after commit-before-peek sealing and grounded observation:
///
/// ```compile_fail,E0061
/// use hexcore_ports::world_model::{ObservationRef, WorldModelPort};
/// fn bypass<W: WorldModelPort>(wm: &mut W, obs: &ObservationRef) {
///     let _ = wm.consolidate(obs);
/// }
/// ```
pub trait WorldModelPort {
    type Err;

    /// Proposes the highest-information-gain probe under `lease` together with its pre-action
    /// [`PredictionEnvelope`] (which must be sealed into `SessionLedger` before dispatch).
    fn next_epistemic_probe(
        &self,
        lease: CuriosityLease,
    ) -> Option<(ProbeIntent, PredictionEnvelope)>;

    /// Compares a sealed pre-action [`PredictionEnvelope`] against ground reality `obs`.
    fn evaluate_observation(
        &self,
        pred: &PredictionEnvelope,
        obs: &ObservationRef,
    ) -> EpistemicOutcome;

    /// Applies a bounded plastic update ONLY when authorized by a kernel [`EpistemicGainWarrant`].
    fn consolidate(
        &mut self,
        warrant: EpistemicGainWarrant,
        obs: &ObservationRef,
    ) -> Result<WorldModelDigest, Self::Err>;

    /// Runs held-out grounded canary probes to verify no forgetting or regression occurred.
    fn evaluate_canaries(&self, canaries: &[GroundedCanary]) -> CanaryVerdict;

    /// Atomically reverts plastic state to a prior [`WorldModelDigest`] on canary failure.
    fn rollback(&mut self, target: WorldModelDigest) -> Result<(), Self::Err>;
}

/// Zero-overhead infallible no-op world model for reactive baselines (`Err = !`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopWorldModel;

impl WorldModelPort for NoopWorldModel {
    type Err = !;

    fn next_epistemic_probe(
        &self,
        _lease: CuriosityLease,
    ) -> Option<(ProbeIntent, PredictionEnvelope)> {
        None
    }

    fn evaluate_observation(
        &self,
        pred: &PredictionEnvelope,
        obs: &ObservationRef,
    ) -> EpistemicOutcome {
        let matched = pred.expected_invariants_digest == obs.observation_digest;
        EpistemicOutcome {
            prediction_error_q16: if matched { 0 } else { u16::MAX },
            posterior_uncertainty_q16: pred.prior_uncertainty_q16,
            observation_digest: obs.observation_digest,
            falsified: !matched,
        }
    }

    fn consolidate(
        &mut self,
        _warrant: EpistemicGainWarrant,
        _obs: &ObservationRef,
    ) -> Result<WorldModelDigest, !> {
        Ok(WorldModelDigest([0u8; 32]))
    }

    fn evaluate_canaries(&self, canaries: &[GroundedCanary]) -> CanaryVerdict {
        CanaryVerdict {
            passed: canaries.len(),
            failed: 0,
        }
    }

    fn rollback(&mut self, _target: WorldModelDigest) -> Result<(), !> {
        Ok(())
    }
}

/// `PolicyGate` Tier 0 fast predicate enforcing 3-tier containment on `P3: EpistemicFrontier` probes.
///
/// - **Tier 0 (`epistemic_probe` / read-only sandbox):** Auto-clears strictly when `sandbox_confined`
///   and `lease.remaining_probes > 0`.
/// - **Tier 1 (`epistemic_ask_user`):** Clears strictly while `lease.interruption_credits > 0`.
/// - **Tier 2 (any mutating or egress tool during idle foraging):** Never auto-clears — emits
///   `Confirm` (zero-thread park) or `Deny` when `deny_tier2_autonomously` is enabled.
#[derive(Debug, Clone)]
pub struct CuriosityContainmentEvaluator {
    pub lease: CuriosityLease,
    pub sandbox_confined: bool,
    pub deny_tier2_autonomously: bool,
}

impl CuriosityContainmentEvaluator {
    /// Creates a 3-tier epistemic containment evaluator (`O(1)`).
    #[must_use]
    pub const fn new(
        lease: CuriosityLease,
        sandbox_confined: bool,
        deny_tier2_autonomously: bool,
    ) -> Self {
        Self {
            lease,
            sandbox_confined,
            deny_tier2_autonomously,
        }
    }
}

impl PolicyEvaluator for CuriosityContainmentEvaluator {
    fn evaluator_id(&self) -> &'static str {
        "curiosity-3tier-containment"
    }

    fn tier(&self) -> EvaluatorTier {
        EvaluatorTier::Tier0FastPredicate
    }

    fn evaluate(&mut self, args: &ResolvedArgs) -> InterventionVerdict {
        match args.tool_name.as_str() {
            "epistemic_probe" | "read_slice" | "read_symbol" | "list_dir" => {
                if !self.sandbox_confined {
                    return InterventionVerdict::Deny {
                        rule_id: String::from("tier0-unconfined-probe"),
                        reason: String::from(
                            "Tier 0 epistemic probe requires active OS sandbox confinement",
                        ),
                    };
                }
                if self.lease.remaining_probes == 0 {
                    return InterventionVerdict::Deny {
                        rule_id: String::from("tier0-lease-exhausted"),
                        reason: String::from("CuriosityLease probe budget exhausted"),
                    };
                }
                InterventionVerdict::Proceed
            }
            "epistemic_ask_user" => {
                if self.lease.consume_interruption() {
                    InterventionVerdict::Proceed
                } else {
                    InterventionVerdict::Deny {
                        rule_id: String::from("tier1-interruption-budget-exhausted"),
                        reason: String::from("Tier 1 conversational curiosity budget exhausted"),
                    }
                }
            }
            _ => {
                if self.deny_tier2_autonomously {
                    InterventionVerdict::Deny {
                        rule_id: String::from("tier2-autonomous-mutation-denied"),
                        reason: String::from(
                            "Tier 2 external mutation forbidden during autonomous epistemic foraging",
                        ),
                    }
                } else {
                    InterventionVerdict::Confirm {
                        rule_id: String::from("tier2-mutation-requires-warrant"),
                        prompt: String::from(
                            "Approve Tier 2 external mutation proposed by epistemic foraging?",
                        ),
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intervention::gate::{GateDecision, PolicyGate};

    fn args(tool: &str) -> ResolvedArgs {
        ResolvedArgs {
            tool_name: String::from(tool),
            call_id: String::from("c1"),
            canonical_json: String::from("{}"),
        }
    }

    #[test]
    fn curiosity_containment_enforces_three_tier_boundaries() {
        let mut gate = PolicyGate::new();
        gate.register(Box::new(CuriosityContainmentEvaluator::new(
            CuriosityLease::new(2, 500, 1),
            true,
            false,
        )));

        // Tier 0 clears under confinement + remaining probe budget.
        assert!(matches!(
            gate.evaluate(args("epistemic_probe")),
            GateDecision::Cleared { .. }
        ));

        // Tier 1 clears once, then denies when interruption_credits reaches 0.
        assert!(matches!(
            gate.evaluate(args("epistemic_ask_user")),
            GateDecision::Cleared { .. }
        ));
        assert!(matches!(
            gate.evaluate(args("epistemic_ask_user")),
            GateDecision::Denied { rule_id, .. } if rule_id == "tier1-interruption-budget-exhausted"
        ));

        // Tier 2 external mutation requires explicit confirmation.
        assert!(matches!(
            gate.evaluate(args("apply_patch")),
            GateDecision::ConfirmPending { rule_id, .. } if rule_id == "tier2-mutation-requires-warrant"
        ));
    }
}
