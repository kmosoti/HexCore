//! Idempotency deduplication, single-writer lease fencing, parked-turn
//! checkpoints, and the unforgeable `ActiveLeaseProof` ZST (`#8`).
//!
//! Time complexity:
//! - `claim_lease` / `verify_active`: `O(1)`.
//! - `DedupIndex::lookup` / `record`: `O(log W)` where `W` is bounded window capacity.
//!   Space complexity: `O(W)` for `DedupIndex`, `0 B` for `ActiveLeaseProof`.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::vec::Vec;
use core::mem::DropGuard;

use crate::ledger::{StepId, ToolCallId, TurnId, WorkItemId, WorkerId};
use crate::step::StepPhase;

/// Unconstructible outside `hexcore-kernel::lease`.
///
/// Epoch- and work-item-bound compile-time witness certifying single-writer lease ownership.
#[derive(Debug, PartialEq, Eq)]
pub struct ActiveLeaseProof {
    work_item_id: WorkItemId,
    epoch: u64,
    _private: (),
}

impl ActiveLeaseProof {
    /// Returns the `WorkItemId` bound to this lease proof (`O(1)`).
    #[must_use]
    pub const fn work_item_id(&self) -> WorkItemId {
        self.work_item_id
    }

    /// Returns the monotonic lease epoch bound to this proof (`O(1)`).
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }
}

/// Lifecycle state of a `WorkItem`'s single-writer lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseStatus {
    Unclaimed,
    Active { holder: WorkerId, epoch: u64 },
    Parked { epoch: u64 },
    Fenced { epoch: u64 },
}

/// Monotonic epoch-fenced writer lease state for one `WorkItem`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaseState {
    pub work_item_id: WorkItemId,
    pub epoch: u64,
    pub status: LeaseStatus,
}

/// Lease acquisition and fencing errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseError {
    AlreadyHeld { holder: WorkerId, epoch: u64 },
    StaleFenceEpoch { expected: u64, actual: u64 },
    LeaseFenced { epoch: u64 },
    NotActive,
}

/// Claim metadata held inside `LeaseGuard`.
#[derive(Debug, PartialEq, Eq)]
pub struct LeaseClaim {
    pub work_item_id: WorkItemId,
    pub holder: WorkerId,
    pub epoch: u64,
    proof: ActiveLeaseProof,
}

/// LIFO `DropGuard`-backed writer lease handle.
///
/// Dropping without calling `commit` or `park` invokes the rollback handler.
pub struct LeaseGuard<F: FnOnce(LeaseClaim)> {
    inner: DropGuard<LeaseClaim, F>,
}

fn noop_rollback(_claim: LeaseClaim) {}

impl LeaseState {
    /// Initializes an unclaimed lease at epoch `0`.
    #[must_use]
    pub const fn new(work_item_id: WorkItemId) -> Self {
        Self {
            work_item_id,
            epoch: 0,
            status: LeaseStatus::Unclaimed,
        }
    }

    /// Claims a fresh monotonic writer lease when `expected_epoch == self.epoch`.
    pub fn claim_lease(
        &mut self,
        holder: WorkerId,
        expected_epoch: u64,
    ) -> Result<LeaseGuard<fn(LeaseClaim)>, LeaseError> {
        self.claim_lease_with(holder, expected_epoch, noop_rollback)
    }

    /// Claims a fresh monotonic writer lease paired with a custom LIFO rollback closure.
    pub fn claim_lease_with<F: FnOnce(LeaseClaim)>(
        &mut self,
        holder: WorkerId,
        expected_epoch: u64,
        on_rollback: F,
    ) -> Result<LeaseGuard<F>, LeaseError> {
        match self.status {
            LeaseStatus::Active {
                holder: active_holder,
                epoch,
            } => {
                return Err(LeaseError::AlreadyHeld {
                    holder: active_holder,
                    epoch,
                });
            }
            LeaseStatus::Fenced { epoch } => {
                if expected_epoch < epoch {
                    return Err(LeaseError::StaleFenceEpoch {
                        expected: epoch,
                        actual: expected_epoch,
                    });
                }
            }
            LeaseStatus::Unclaimed | LeaseStatus::Parked { .. } => {}
        }

        if expected_epoch != self.epoch {
            return Err(LeaseError::StaleFenceEpoch {
                expected: self.epoch,
                actual: expected_epoch,
            });
        }

        let next_epoch = self.epoch.saturating_add(1);
        self.epoch = next_epoch;
        self.status = LeaseStatus::Active {
            holder,
            epoch: next_epoch,
        };

        let claim = LeaseClaim {
            work_item_id: self.work_item_id,
            holder,
            epoch: next_epoch,
            proof: ActiveLeaseProof {
                work_item_id: self.work_item_id,
                epoch: next_epoch,
                _private: (),
            },
        };
        Ok(LeaseGuard {
            inner: DropGuard::new(claim, on_rollback),
        })
    }

    /// Validates an already-active writer epoch and mints an `ActiveLeaseProof` handle.
    pub fn validate_active_epoch(&self, epoch: u64) -> Result<ActiveLeaseProof, LeaseError> {
        match self.status {
            LeaseStatus::Active {
                epoch: active_epoch,
                ..
            } => {
                if epoch == active_epoch {
                    Ok(ActiveLeaseProof {
                        work_item_id: self.work_item_id,
                        epoch: active_epoch,
                        _private: (),
                    })
                } else {
                    Err(LeaseError::StaleFenceEpoch {
                        expected: active_epoch,
                        actual: epoch,
                    })
                }
            }
            LeaseStatus::Fenced {
                epoch: fenced_epoch,
            } => Err(LeaseError::LeaseFenced {
                epoch: fenced_epoch,
            }),
            LeaseStatus::Unclaimed | LeaseStatus::Parked { .. } => Err(LeaseError::NotActive),
        }
    }

    /// Transitions an active lease to `Fenced` during abort or hook-denial rollback.
    pub fn fence(&mut self) {
        self.status = LeaseStatus::Fenced { epoch: self.epoch };
    }

    /// Transitions an active lease to `Parked` with zero resident workers.
    pub fn mark_parked(&mut self) {
        self.status = LeaseStatus::Parked { epoch: self.epoch };
    }

    /// Releases an active lease back to `Unclaimed` on clean turn seal.
    pub fn release(&mut self) {
        self.status = LeaseStatus::Unclaimed;
    }
}

impl<F: FnOnce(LeaseClaim)> LeaseGuard<F> {
    /// Returns a borrow of the compile-time `ActiveLeaseProof`.
    #[must_use]
    pub fn proof(&self) -> &ActiveLeaseProof {
        &self.inner.proof
    }

    /// Returns the fenced monotonic epoch of this lease claim.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.inner.epoch
    }

    /// Returns the worker ID holding this lease claim.
    #[must_use]
    pub fn holder(&self) -> WorkerId {
        self.inner.holder
    }

    /// Dismisses rollback and releases `state` cleanly on atomic step commit.
    pub fn commit(self, state: &mut LeaseState) -> Result<(), LeaseError> {
        let claim = DropGuard::dismiss(self.inner);
        match state.status {
            LeaseStatus::Active {
                holder,
                epoch: active_epoch,
            } if holder == claim.holder && active_epoch == claim.epoch => {
                state.status = LeaseStatus::Unclaimed;
                Ok(())
            }
            LeaseStatus::Fenced { epoch } => Err(LeaseError::LeaseFenced { epoch }),
            _ => Err(LeaseError::StaleFenceEpoch {
                expected: state.epoch,
                actual: claim.epoch,
            }),
        }
    }

    /// Dismisses rollback and transitions `state` to `Parked` with zero resident threads.
    pub fn park(self, state: &mut LeaseState) -> Result<(), LeaseError> {
        let claim = DropGuard::dismiss(self.inner);
        match state.status {
            LeaseStatus::Active {
                holder,
                epoch: active_epoch,
            } if holder == claim.holder && active_epoch == claim.epoch => {
                state.status = LeaseStatus::Parked { epoch: claim.epoch };
                Ok(())
            }
            LeaseStatus::Fenced { epoch } => Err(LeaseError::LeaseFenced { epoch }),
            _ => Err(LeaseError::StaleFenceEpoch {
                expected: state.epoch,
                actual: claim.epoch,
            }),
        }
    }
}

/// Kernel-owned idempotency receipt stored in `DedupIndex`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DedupReceipt {
    pub accepted_seq: u64,
    pub turn_id: Option<TurnId>,
}

/// Bounded `O(W)` FIFO idempotency index preventing duplicate submission execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DedupIndex {
    capacity: usize,
    order: VecDeque<crate::ledger::RequestId>,
    entries: BTreeMap<crate::ledger::RequestId, DedupReceipt>,
    pub committed_seq: u64,
}

impl DedupIndex {
    /// Creates a bounded deduplication window holding up to `capacity` entries.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            order: VecDeque::with_capacity(capacity),
            entries: BTreeMap::new(),
            committed_seq: 0,
        }
    }

    /// Looks up a previously committed or accepted `RequestId` in `O(log W)`.
    #[must_use]
    pub fn lookup(&self, request_id: crate::ledger::RequestId) -> Option<DedupReceipt> {
        self.entries.get(&request_id).copied()
    }

    /// Records `(request_id, receipt)`, evicting the oldest key if at capacity `W`.
    pub fn record(&mut self, request_id: crate::ledger::RequestId, receipt: DedupReceipt) {
        if self.capacity == 0 {
            self.committed_seq = self.committed_seq.max(receipt.accepted_seq);
            return;
        }
        if let Some(existing) = self.entries.get_mut(&request_id) {
            *existing = receipt;
            self.committed_seq = self.committed_seq.max(receipt.accepted_seq);
            return;
        }
        if self.order.len() == self.capacity
            && let Some(evicted) = self.order.pop_front()
        {
            self.entries.remove(&evicted);
        }
        self.order.push_back(request_id);
        self.entries.insert(request_id, receipt);
        self.committed_seq = self.committed_seq.max(receipt.accepted_seq);
    }

    /// Returns the number of tracked request IDs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no request IDs are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// External dependency reason that parked an active turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParkReason {
    HumanConfirm {
        tool_call_id: ToolCallId,
        prompt_digest: [u8; 32],
    },
    ChildAgent {
        child_work_item: WorkItemId,
    },
    ExternalSignal {
        signal_key: String,
    },
}

/// Resolved tool specification preserved across a zero-thread turn park.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParkedToolSpec {
    pub tool_call_id: ToolCallId,
    pub tool_name: String,
    pub args_json: String,
}

/// Duty-cycle lease governing opportunistic `P3: EpistemicFrontier` probing (`O(1)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CuriosityLease {
    pub remaining_probes: u32,
    pub remaining_tokens: u64,
    pub interruption_credits: u8,
}

impl CuriosityLease {
    /// Creates a bounded [`CuriosityLease`] (`O(1)`).
    #[must_use]
    pub const fn new(
        remaining_probes: u32,
        remaining_tokens: u64,
        interruption_credits: u8,
    ) -> Self {
        Self {
            remaining_probes,
            remaining_tokens,
            interruption_credits,
        }
    }

    /// Returns `true` when at least one probe slot and `est_tokens` remain (`O(1)`).
    #[must_use]
    pub const fn can_probe(&self, est_tokens: u64) -> bool {
        self.remaining_probes > 0 && self.remaining_tokens >= est_tokens
    }

    /// Consumes one probe slot and `actual_tokens` (saturating), returning `true` if authorized (`O(1)`).
    pub fn consume_probe(&mut self, actual_tokens: u64) -> bool {
        if self.remaining_probes == 0 || self.remaining_tokens < actual_tokens {
            return false;
        }
        self.remaining_probes -= 1;
        self.remaining_tokens -= actual_tokens;
        true
    }

    /// Consumes one Tier 1 conversational curiosity credit (`O(1)`).
    pub fn consume_interruption(&mut self) -> bool {
        if self.interruption_credits == 0 {
            return false;
        }
        self.interruption_credits -= 1;
        true
    }
}

/// Zero-thread durable checkpoint serialized when a turn parks at Phase 7.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParkedTurnCheckpoint {
    pub work_item_id: WorkItemId,
    pub turn_id: TurnId,
    pub step_id: StepId,
    pub step_seq: u32,
    pub resume_phase: StepPhase,
    pub reason: ParkReason,
    pub pending_tool: Option<ParkedToolSpec>,
    pub queued_sibling_tools: Vec<ParkedToolSpec>,
    pub checkpoint_epoch: u64,
    pub expires_at_ms: Option<u64>,
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;
    use crate::ledger::RequestId;

    #[test]
    fn active_lease_proof_binds_work_item_and_epoch() {
        let mut lease = LeaseState::new(WorkItemId(7));
        let g = lease.claim_lease(WorkerId(1), 0).unwrap();
        assert_eq!(g.proof().work_item_id(), WorkItemId(7));
        assert_eq!(g.proof().epoch(), 1);
        g.commit(&mut lease).unwrap();
    }

    #[test]
    fn monotonic_epoch_fences_stale_workers() {
        let mut lease = LeaseState::new(WorkItemId(1));
        let g1 = lease.claim_lease(WorkerId(1), 0).unwrap();
        assert_eq!(g1.epoch(), 1);
        assert_eq!(
            lease.claim_lease(WorkerId(2), 0).err(),
            Some(LeaseError::AlreadyHeld {
                holder: WorkerId(1),
                epoch: 1
            })
        );
        assert_eq!(
            lease.validate_active_epoch(0),
            Err(LeaseError::StaleFenceEpoch {
                expected: 1,
                actual: 0
            })
        );
        assert!(lease.validate_active_epoch(1).is_ok());
        g1.commit(&mut lease).unwrap();

        // Stale epoch 0 rejected even after release.
        assert_eq!(
            lease.claim_lease(WorkerId(2), 0).err(),
            Some(LeaseError::StaleFenceEpoch {
                expected: 1,
                actual: 0
            })
        );
        let g2 = lease.claim_lease(WorkerId(2), 1).unwrap();
        assert_eq!(g2.epoch(), 2);
        g2.commit(&mut lease).unwrap();
    }

    #[test]
    fn drop_guard_runs_rollback_unless_dismissed() {
        let rollbacks = Cell::new(0usize);
        let mut lease = LeaseState::new(WorkItemId(2));

        {
            let _guard = lease
                .claim_lease_with(WorkerId(1), 0, |_claim| {
                    rollbacks.set(rollbacks.get() + 1);
                })
                .unwrap();
        }
        assert_eq!(rollbacks.get(), 1);

        lease.fence();
        let guard2 = lease
            .claim_lease_with(WorkerId(1), 1, |_claim| {
                rollbacks.set(rollbacks.get() + 1);
            })
            .unwrap();
        guard2.commit(&mut lease).unwrap();
        assert_eq!(rollbacks.get(), 1);
    }

    #[test]
    fn dedup_index_evicts_oldest_at_capacity_w() {
        let mut dedup = DedupIndex::new(2);
        dedup.record(
            RequestId(1),
            DedupReceipt {
                accepted_seq: 1,
                turn_id: Some(TurnId(1)),
            },
        );
        dedup.record(
            RequestId(2),
            DedupReceipt {
                accepted_seq: 2,
                turn_id: Some(TurnId(2)),
            },
        );
        dedup.record(
            RequestId(3),
            DedupReceipt {
                accepted_seq: 3,
                turn_id: Some(TurnId(3)),
            },
        );
        assert_eq!(dedup.len(), 2);
        assert!(dedup.lookup(RequestId(1)).is_none());
        assert_eq!(dedup.lookup(RequestId(2)).unwrap().accepted_seq, 2);
        assert_eq!(dedup.lookup(RequestId(3)).unwrap().accepted_seq, 3);
        assert_eq!(dedup.committed_seq, 3);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn kani_single_writer_exclusivity_and_monotonic_epoch() {
        let initial_epoch: u64 = kani::any();
        kani::assume(initial_epoch < u64::MAX);
        let w1 = WorkerId(kani::any());
        let w2 = WorkerId(kani::any());
        let queried: u64 = kani::any();

        let mut lease = LeaseState::new(WorkItemId(1));
        lease.epoch = initial_epoch;
        let guard = lease
            .claim_lease(w1, initial_epoch)
            .expect("matching epoch claim succeeds");
        assert_eq!(lease.epoch, initial_epoch + 1);
        assert!(matches!(
            lease.claim_lease(w2, lease.epoch),
            Err(LeaseError::AlreadyHeld { .. })
        ));
        let val = lease.validate_active_epoch(queried);
        if queried == initial_epoch + 1 {
            assert!(val.is_ok());
        } else {
            assert!(matches!(val, Err(LeaseError::StaleFenceEpoch { .. })));
        }
        guard.commit(&mut lease).expect("commit releases lease");
    }

    #[kani::proof]
    fn kani_fenced_lease_rejects_stale_epochs() {
        let cur_epoch: u64 = kani::any();
        kani::assume(cur_epoch > 0 && cur_epoch < u64::MAX);
        let stale: u64 = kani::any();
        kani::assume(stale < cur_epoch);

        let mut lease = LeaseState::new(WorkItemId(2));
        lease.epoch = cur_epoch;
        lease.status = LeaseStatus::Active {
            holder: WorkerId(1),
            epoch: cur_epoch,
        };
        lease.fence();
        assert!(matches!(
            lease.claim_lease(WorkerId(2), stale),
            Err(LeaseError::StaleFenceEpoch { .. })
        ));
        assert!(matches!(
            lease.validate_active_epoch(cur_epoch),
            Err(LeaseError::LeaseFenced { .. })
        ));
    }
}
