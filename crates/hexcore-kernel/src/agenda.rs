//! Three-band quiescent Sans-I/O event-loop agenda (`KernelAgenda`).
//!
//! Drains Priority 0 (`SymbolicImmediate`) and Priority 1 (`OracleVerify`) internal
//! ticks to quiescence under a hard [`MAX_INTERNAL_TICKS_PER_INGEST`] fuel bound before
//! emitting Priority 2 (`NeuralAbduce`) dispatch requests.
//!
//! Time complexity: `O(F_fuel * log Q)` worst-case per `ingest` call (`F_fuel <= 1_024`).
//! Space complexity: `O(Q + O)` for queued ticks `Q` and tracked obligations `O`.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::vec::Vec;

use crate::context::ServingCustody;
use crate::epistemic::{
    DigestAnchor, EpistemicError, FactId, ObligationId, ObligationRecord, ObligationState,
    mint_oracle_warrant,
};
use crate::ledger::{EventId, RequestId};

/// Hard per-wakeup tick cap preventing infinite internal loops in `#![no_std]` kernel code.
pub const MAX_INTERNAL_TICKS_PER_INGEST: u32 = 1_024;

/// Strict scheduling priority bands (`0` drains completely before `1` or `2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AgendaPriority {
    SymbolicImmediate = 0,
    OracleVerify = 1,
    NeuralAbduce = 2,
}

/// Branch selection policy weighted by [`ServingCustody`] KV-cache economics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchPolicy {
    LinearDfs,
    BestFirst {
        max_width: usize,
        switch_penalty: u32,
    },
}

impl BranchPolicy {
    /// Derives branch stickiness from endpoint [`ServingCustody`] (`O(1)`):
    /// `PinnedEngine` radix caches switch cheaply (`0`), `ManagedOpenWeights`
    /// applies moderate stickiness (`8`), and `OpaqueVendorApi` avoids uncached
    /// prefix thrashing (`32`).
    #[must_use]
    pub const fn for_custody(custody: ServingCustody, max_width: usize) -> Self {
        let switch_penalty = match custody {
            ServingCustody::PinnedEngine { .. } => 0,
            ServingCustody::ManagedOpenWeights => 8,
            ServingCustody::OpaqueVendorApi => 32,
        };
        Self::BestFirst {
            max_width,
            switch_penalty,
        }
    }
}

/// External event ingested into [`KernelAgenda`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelEvent {
    FactObserved {
        fact_id: FactId,
        anchor: DigestAnchor,
    },
    DigestMutated {
        repo_hash: u64,
        path_hash: [u8; 32],
        new_digest: [u8; 32],
    },
    ObligationOpened {
        id: ObligationId,
        branch_head: EventId,
        initial_budget: u64,
    },
    CandidateProposed {
        obligation_id: ObligationId,
        branch_head: EventId,
    },
    OracleSettled {
        obligation_id: ObligationId,
        exit_code: i32,
        negative_exit_code: i32,
        sandbox_confined: bool,
        witness_hash: Option<[u8; 32]>,
    },
    ExternalSteer {
        request_id: RequestId,
        text: String,
    },
}

/// Declarative side-effect emitted by [`KernelAgenda::ingest`] for outer runtime execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AgendaEffect {
    InvalidateBlackboardDigest {
        repo_hash: u64,
        path_hash: [u8; 32],
        new_digest: [u8; 32],
    },
    DeriveBlackboardFixpoint,
    RunOracleProbe {
        obligation_id: ObligationId,
        differential_falsify: bool,
    },
    CheckoutLedgerBranch {
        target_head: EventId,
    },
    DispatchNeuralStep {
        obligation_id: ObligationId,
        branch_head: EventId,
    },
    SealTurnWithWarrant,
    HaltBudgetExhausted {
        obligation_id: ObligationId,
    },
}

/// Deterministic error returned by [`KernelAgenda`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgendaError {
    QuiescenceFuelExhausted { limit: u32 },
    UnknownObligation(ObligationId),
    DuplicateObligation(ObligationId),
    Epistemic(EpistemicError),
}

impl From<EpistemicError> for AgendaError {
    fn from(value: EpistemicError) -> Self {
        Self::Epistemic(value)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum InternalTick {
    // Priority 0: SymbolicImmediate
    ProcessFactObserved {
        _fact_id: FactId,
        _anchor: DigestAnchor,
    },
    ProcessDigestMutated {
        repo_hash: u64,
        path_hash: [u8; 32],
        new_digest: [u8; 32],
    },
    RegisterObligation {
        id: ObligationId,
        branch_head: EventId,
        initial_budget: u64,
    },
    ProcessExternalSteer {
        _request_id: RequestId,
        _text: String,
    },
    TriggerDeriveFixpoint,
    // Priority 1: OracleVerify
    DispatchOracleForCandidate {
        obligation_id: ObligationId,
        branch_head: EventId,
    },
    SettleOracle {
        obligation_id: ObligationId,
        exit_code: i32,
        negative_exit_code: i32,
        sandbox_confined: bool,
        witness_hash: Option<[u8; 32]>,
    },
}

/// Quiescent 3-band deterministic event-loop agenda inside `hexcore-kernel`.
#[derive(Clone, Debug)]
pub struct KernelAgenda {
    policy: BranchPolicy,
    active_branch: Option<EventId>,
    obligations: BTreeMap<ObligationId, ObligationRecord>,
    p0_queue: VecDeque<InternalTick>,
    p1_queue: VecDeque<InternalTick>,
    fuel_limit: u32,
}

impl KernelAgenda {
    /// Creates a new [`KernelAgenda`] with [`MAX_INTERNAL_TICKS_PER_INGEST`] fuel (`O(1)`).
    #[must_use]
    pub fn new(policy: BranchPolicy, active_branch: Option<EventId>) -> Self {
        Self {
            policy,
            active_branch,
            obligations: BTreeMap::new(),
            p0_queue: VecDeque::new(),
            p1_queue: VecDeque::new(),
            fuel_limit: MAX_INTERNAL_TICKS_PER_INGEST,
        }
    }

    /// Overrides the per-ingest quiescence fuel limit (useful for deterministic fuel tests).
    #[must_use]
    pub const fn with_fuel_limit(mut self, fuel_limit: u32) -> Self {
        self.fuel_limit = fuel_limit;
        self
    }

    /// Enqueues a Priority 0 `DigestMutated` tick directly without draining (for queue tests).
    pub fn push_p0_digest_mutation(
        &mut self,
        repo_hash: u64,
        path_hash: [u8; 32],
        new_digest: [u8; 32],
    ) {
        self.p0_queue.push_back(InternalTick::ProcessDigestMutated {
            repo_hash,
            path_hash,
            new_digest,
        });
    }

    /// Returns the currently focused ledger branch head (`O(1)`).
    #[must_use]
    pub const fn active_branch(&self) -> Option<EventId> {
        self.active_branch
    }

    /// Returns an obligation record by ID (`O(log O)`).
    #[must_use]
    pub fn obligation(&self, id: ObligationId) -> Option<&ObligationRecord> {
        self.obligations.get(&id)
    }

    /// Returns a read-only view of all tracked obligations (`O(1)`).
    #[must_use]
    pub const fn obligations(&self) -> &BTreeMap<ObligationId, ObligationRecord> {
        &self.obligations
    }

    /// Updates active branch focus without emitting an external effect (`O(1)`).
    pub fn set_active_branch(&mut self, head: EventId) {
        self.active_branch = Some(head);
    }

    /// Ingests an external event, drains Priority 0 and Priority 1 ticks to quiescence
    /// within `fuel_limit`, and emits Priority 2 neural dispatch only on quiescence.
    pub fn ingest(&mut self, event: KernelEvent) -> Result<Vec<AgendaEffect>, AgendaError> {
        self.ingest_batch([event])
    }

    /// Ingests a batch of external events before draining to quiescence, enforcing strict
    /// Priority 0 -> Priority 1 -> Priority 2 ordering across the batch.
    pub fn ingest_batch<I>(&mut self, events: I) -> Result<Vec<AgendaEffect>, AgendaError>
    where
        I: IntoIterator<Item = KernelEvent>,
    {
        for event in events {
            match event {
                KernelEvent::FactObserved { fact_id, anchor } => {
                    self.p0_queue.push_back(InternalTick::ProcessFactObserved {
                        _fact_id: fact_id,
                        _anchor: anchor,
                    });
                }
                KernelEvent::DigestMutated {
                    repo_hash,
                    path_hash,
                    new_digest,
                } => {
                    self.p0_queue.push_back(InternalTick::ProcessDigestMutated {
                        repo_hash,
                        path_hash,
                        new_digest,
                    });
                }
                KernelEvent::ObligationOpened {
                    id,
                    branch_head,
                    initial_budget,
                } => {
                    self.p0_queue.push_back(InternalTick::RegisterObligation {
                        id,
                        branch_head,
                        initial_budget,
                    });
                }
                KernelEvent::CandidateProposed {
                    obligation_id,
                    branch_head,
                } => {
                    self.p1_queue
                        .push_back(InternalTick::DispatchOracleForCandidate {
                            obligation_id,
                            branch_head,
                        });
                }
                KernelEvent::OracleSettled {
                    obligation_id,
                    exit_code,
                    negative_exit_code,
                    sandbox_confined,
                    witness_hash,
                } => {
                    self.p1_queue.push_back(InternalTick::SettleOracle {
                        obligation_id,
                        exit_code,
                        negative_exit_code,
                        sandbox_confined,
                        witness_hash,
                    });
                }
                KernelEvent::ExternalSteer { request_id, text } => {
                    self.p0_queue.push_back(InternalTick::ProcessExternalSteer {
                        _request_id: request_id,
                        _text: text,
                    });
                }
            }
        }

        let mut effects = Vec::new();
        let mut fuel = self.fuel_limit;
        let mut needs_derive = false;

        loop {
            let next_tick = if let Some(tick) = self.p0_queue.pop_front() {
                Some(tick)
            } else {
                self.p1_queue.pop_front()
            };

            let Some(tick) = next_tick else {
                break;
            };

            if fuel == 0 {
                return Err(AgendaError::QuiescenceFuelExhausted {
                    limit: self.fuel_limit,
                });
            }
            fuel -= 1;

            match tick {
                InternalTick::ProcessFactObserved { .. } => {
                    if !needs_derive {
                        needs_derive = true;
                        self.p0_queue.push_back(InternalTick::TriggerDeriveFixpoint);
                    }
                }
                InternalTick::ProcessDigestMutated {
                    repo_hash,
                    path_hash,
                    new_digest,
                } => {
                    effects.push(AgendaEffect::InvalidateBlackboardDigest {
                        repo_hash,
                        path_hash,
                        new_digest,
                    });
                    if !needs_derive {
                        needs_derive = true;
                        self.p0_queue.push_back(InternalTick::TriggerDeriveFixpoint);
                    }
                }
                InternalTick::TriggerDeriveFixpoint => {
                    needs_derive = false;
                    effects.push(AgendaEffect::DeriveBlackboardFixpoint);
                }
                InternalTick::RegisterObligation {
                    id,
                    branch_head,
                    initial_budget,
                } => {
                    if self.obligations.contains_key(&id) {
                        return Err(AgendaError::DuplicateObligation(id));
                    }
                    if self.active_branch.is_none() {
                        self.active_branch = Some(branch_head);
                    }
                    self.obligations
                        .insert(id, ObligationRecord::new(id, branch_head, initial_budget));
                }
                InternalTick::ProcessExternalSteer { .. } => {
                    // Steering cancels pending oracle checks and reopens non-discharged obligations.
                    self.p1_queue.clear();
                    for rec in self.obligations.values_mut() {
                        if rec.state == ObligationState::PendingOracle {
                            rec.state = ObligationState::Open;
                        }
                    }
                }
                InternalTick::DispatchOracleForCandidate {
                    obligation_id,
                    branch_head,
                } => {
                    let rec = self
                        .obligations
                        .get_mut(&obligation_id)
                        .ok_or(AgendaError::UnknownObligation(obligation_id))?;
                    rec.branch_head = branch_head;
                    rec.state = ObligationState::PendingOracle;
                    effects.push(AgendaEffect::RunOracleProbe {
                        obligation_id,
                        differential_falsify: true,
                    });
                }
                InternalTick::SettleOracle {
                    obligation_id,
                    exit_code,
                    negative_exit_code,
                    sandbox_confined,
                    witness_hash,
                } => {
                    let rec = self
                        .obligations
                        .get_mut(&obligation_id)
                        .ok_or(AgendaError::UnknownObligation(obligation_id))?;
                    if settle_obligation(
                        rec,
                        exit_code,
                        negative_exit_code,
                        sandbox_confined,
                        witness_hash,
                    ) {
                        effects.push(AgendaEffect::HaltBudgetExhausted { obligation_id });
                    }
                }
            }
        }

        // Priority 2 (NeuralAbduce): only evaluated once P0 + P1 are completely quiescent.
        if self.obligations.is_empty() {
            return Ok(effects);
        }

        let any_pending_oracle = self
            .obligations
            .values()
            .any(|r| r.state == ObligationState::PendingOracle);
        if any_pending_oracle {
            return Ok(effects);
        }

        let all_discharged = self
            .obligations
            .values()
            .all(|r| r.state == ObligationState::Discharged);
        if all_discharged {
            effects.push(AgendaEffect::SealTurnWithWarrant);
            return Ok(effects);
        }

        if let Some((next_id, next_branch)) = self.select_next_open_obligation() {
            if self.active_branch != Some(next_branch) {
                self.active_branch = Some(next_branch);
                effects.push(AgendaEffect::CheckoutLedgerBranch {
                    target_head: next_branch,
                });
            }
            effects.push(AgendaEffect::DispatchNeuralStep {
                obligation_id: next_id,
                branch_head: next_branch,
            });
        }

        Ok(effects)
    }

    /// Selects the highest-priority open obligation using [`BranchPolicy`] (`O(O)`).
    fn select_next_open_obligation(&self) -> Option<(ObligationId, EventId)> {
        let mut best: Option<(u64, ObligationId, EventId)> = None;
        for rec in self.obligations.values() {
            if rec.state != ObligationState::Open {
                continue;
            }
            let score = match self.policy {
                BranchPolicy::LinearDfs => {
                    // Prefer continuing the active branch, otherwise lowest ObligationId.
                    if self.active_branch == Some(rec.branch_head) {
                        0
                    } else {
                        10_000
                    }
                }
                BranchPolicy::BestFirst {
                    max_width: _,
                    switch_penalty,
                } => {
                    let switch_cost = if self.active_branch == Some(rec.branch_head) {
                        0
                    } else {
                        u64::from(switch_penalty)
                    };
                    // Higher remaining_budget and fewer prior attempts score better (lower cost).
                    let attempt_cost = u64::from(rec.attempts) * 4;
                    switch_cost.saturating_add(attempt_cost)
                }
            };
            let candidate = (score, rec.id, rec.branch_head);
            if best.is_none_or(|cur| candidate < cur) {
                best = Some(candidate);
            }
        }
        best.map(|(_, id, head)| (id, head))
    }
}

/// Settles one oracle outcome against `rec`, returning `true` when halving exhausts
/// refinement budget and `HaltBudgetExhausted` must be emitted (`O(1)`).
fn settle_obligation(
    rec: &mut ObligationRecord,
    exit_code: i32,
    negative_exit_code: i32,
    sandbox_confined: bool,
    witness_hash: Option<[u8; 32]>,
) -> bool {
    match mint_oracle_warrant(exit_code, negative_exit_code, sandbox_confined) {
        Ok(warrant) => {
            rec.last_witness_hash = None;
            rec.discharge(warrant);
            false
        }
        Err(_) => {
            rec.last_witness_hash = witness_hash;
            !rec.halve_budget()
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn kani_settle_obligation_rejects_vacuous_negative_probe() {
        let exit_code: i32 = kani::any();
        let initial_budget: u64 = kani::any();
        kani::assume(initial_budget <= 1_024);
        let mut rec = ObligationRecord::new(ObligationId(1), EventId(1), initial_budget);
        let exhausted = settle_obligation(&mut rec, exit_code, 0, true, None);
        assert!(rec.state != ObligationState::Discharged);
        assert!(rec.remaining_budget <= initial_budget / 2);
        assert_eq!(exhausted, rec.remaining_budget == 0);
    }

    #[kani::proof]
    fn kani_branch_policy_custody_penalty_monotonic() {
        let non_folding: bool = kani::any();
        let max_width: usize = kani::any();
        let BranchPolicy::BestFirst {
            switch_penalty: p_pinned,
            ..
        } = BranchPolicy::for_custody(
            ServingCustody::PinnedEngine {
                non_folding_template: non_folding,
            },
            max_width,
        )
        else {
            unreachable!();
        };
        let BranchPolicy::BestFirst {
            switch_penalty: p_managed,
            ..
        } = BranchPolicy::for_custody(ServingCustody::ManagedOpenWeights, max_width)
        else {
            unreachable!();
        };
        let BranchPolicy::BestFirst {
            switch_penalty: p_opaque,
            ..
        } = BranchPolicy::for_custody(ServingCustody::OpaqueVendorApi, max_width)
        else {
            unreachable!();
        };
        assert!(p_pinned < p_managed && p_managed < p_opaque);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p0_drains_before_p1_and_p2_fires_only_on_quiescence() {
        let mut agenda = KernelAgenda::new(BranchPolicy::LinearDfs, None);
        let effects = agenda
            .ingest_batch([
                KernelEvent::CandidateProposed {
                    obligation_id: ObligationId(1),
                    branch_head: EventId(10),
                },
                KernelEvent::ObligationOpened {
                    id: ObligationId(1),
                    branch_head: EventId(10),
                    initial_budget: 8,
                },
                KernelEvent::DigestMutated {
                    repo_hash: 1,
                    path_hash: [0xAA; 32],
                    new_digest: [0xBB; 32],
                },
            ])
            .expect("batch drains cleanly");

        // ObligationOpened and DigestMutated (P0) execute before CandidateProposed (P1).
        // Because CandidateProposed moves obligation to PendingOracle, P2 does NOT emit.
        assert_eq!(
            effects,
            alloc::vec![
                AgendaEffect::InvalidateBlackboardDigest {
                    repo_hash: 1,
                    path_hash: [0xAA; 32],
                    new_digest: [0xBB; 32],
                },
                AgendaEffect::DeriveBlackboardFixpoint,
                AgendaEffect::RunOracleProbe {
                    obligation_id: ObligationId(1),
                    differential_falsify: true,
                },
            ]
        );
    }

    #[test]
    fn quiescence_fuel_exhaustion_fails_closed() {
        let mut agenda = KernelAgenda::new(BranchPolicy::LinearDfs, None).with_fuel_limit(2);
        agenda.push_p0_digest_mutation(1, [1; 32], [2; 32]);
        agenda.push_p0_digest_mutation(1, [3; 32], [4; 32]);
        let err = agenda
            .ingest(KernelEvent::DigestMutated {
                repo_hash: 1,
                path_hash: [5; 32],
                new_digest: [6; 32],
            })
            .unwrap_err();
        assert_eq!(err, AgendaError::QuiescenceFuelExhausted { limit: 2 });
    }

    #[test]
    fn vacuous_negative_probe_never_discharges_or_seals() {
        let mut agenda = KernelAgenda::new(BranchPolicy::LinearDfs, Some(EventId(1)));
        let init_effects = agenda
            .ingest(KernelEvent::ObligationOpened {
                id: ObligationId(1),
                branch_head: EventId(1),
                initial_budget: 4,
            })
            .unwrap();
        assert_eq!(
            init_effects,
            alloc::vec![AgendaEffect::DispatchNeuralStep {
                obligation_id: ObligationId(1),
                branch_head: EventId(1),
            }]
        );

        let settle_effects = agenda
            .ingest(KernelEvent::OracleSettled {
                obligation_id: ObligationId(1),
                exit_code: 0,
                negative_exit_code: 0,
                sandbox_confined: true,
                witness_hash: Some([0x11; 32]),
            })
            .unwrap();

        // Rejected as vacuous -> budget halved (4 -> 2), reopened for refinement, NOT sealed.
        assert_eq!(
            settle_effects,
            alloc::vec![AgendaEffect::DispatchNeuralStep {
                obligation_id: ObligationId(1),
                branch_head: EventId(1),
            }]
        );
        assert_eq!(
            agenda.obligation(ObligationId(1)).unwrap().state,
            ObligationState::Open
        );

        // Genuine passing positive + failing negative probe discharges and emits SealTurnWithWarrant.
        let sealed = agenda
            .ingest(KernelEvent::OracleSettled {
                obligation_id: ObligationId(1),
                exit_code: 0,
                negative_exit_code: 1,
                sandbox_confined: true,
                witness_hash: None,
            })
            .unwrap();
        assert_eq!(sealed, alloc::vec![AgendaEffect::SealTurnWithWarrant]);
    }

    #[test]
    fn custody_branch_stickiness_prefers_warm_prefix_on_opaque_vendor() {
        let opaque_policy = BranchPolicy::for_custody(ServingCustody::OpaqueVendorApi, 3);
        let pinned_policy = BranchPolicy::for_custody(
            ServingCustody::PinnedEngine {
                non_folding_template: true,
            },
            3,
        );

        // On OpaqueVendorApi (switch_penalty=32), even after 2 failed attempts on active branch (cost 8),
        // it sticks to the active warm prefix instead of switching to branch 20 (cost 32).
        let mut opaque = KernelAgenda::new(opaque_policy, Some(EventId(10)));
        opaque
            .ingest_batch([
                KernelEvent::ObligationOpened {
                    id: ObligationId(1),
                    branch_head: EventId(10),
                    initial_budget: 8,
                },
                KernelEvent::ObligationOpened {
                    id: ObligationId(2),
                    branch_head: EventId(20),
                    initial_budget: 8,
                },
                KernelEvent::OracleSettled {
                    obligation_id: ObligationId(1),
                    exit_code: 1,
                    negative_exit_code: 1,
                    sandbox_confined: true,
                    witness_hash: None,
                },
            ])
            .unwrap();
        let next = opaque
            .ingest(KernelEvent::OracleSettled {
                obligation_id: ObligationId(1),
                exit_code: 1,
                negative_exit_code: 1,
                sandbox_confined: true,
                witness_hash: None,
            })
            .unwrap();
        assert_eq!(
            next,
            alloc::vec![AgendaEffect::DispatchNeuralStep {
                obligation_id: ObligationId(1),
                branch_head: EventId(10),
            }]
        );

        // On PinnedEngine (switch_penalty=0), once branch 10 has 1 failed attempt (cost 4),
        // it switches to fresh branch 20 (cost 0).
        let mut pinned = KernelAgenda::new(pinned_policy, Some(EventId(10)));
        pinned
            .ingest_batch([
                KernelEvent::ObligationOpened {
                    id: ObligationId(1),
                    branch_head: EventId(10),
                    initial_budget: 8,
                },
                KernelEvent::ObligationOpened {
                    id: ObligationId(2),
                    branch_head: EventId(20),
                    initial_budget: 8,
                },
            ])
            .unwrap();
        let pinned_next = pinned
            .ingest(KernelEvent::OracleSettled {
                obligation_id: ObligationId(1),
                exit_code: 1,
                negative_exit_code: 1,
                sandbox_confined: true,
                witness_hash: None,
            })
            .unwrap();
        assert_eq!(
            pinned_next,
            alloc::vec![
                AgendaEffect::CheckoutLedgerBranch {
                    target_head: EventId(20),
                },
                AgendaEffect::DispatchNeuralStep {
                    obligation_id: ObligationId(2),
                    branch_head: EventId(20),
                },
            ]
        );
    }
}
