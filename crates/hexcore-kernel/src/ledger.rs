//! Branchable, append-only `SessionEvent` tree ledger (`#6`).
//!
//! Models execution as `WorkItem -> Turn -> Step -> Attempt` over a single
//! append-only tree of `SessionEventRecord` entries connected via `parent_id`.
//!
//! Time complexity:
//! - `append_with_proof`: `O(log N)` for duplicate-ID and parent-index checks.
//! - `active_branch` / `surface_branch`: `O(D)` where `D <= N` is branch depth.
//! - `fork_from_parent`: `O(D)` to inherit `[root ..= end_seed_event_id]`.
//!   Space complexity: `O(N + B_total)` across all records and payloads.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;

use crate::epistemic::{PredictionEnvelope, SealedPredictionProof};
use crate::lease::ActiveLeaseProof;

/// Durable work item and session tree identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkItemId(pub u128);

/// Turn milestone identifier within a work item.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TurnId(pub u64);

/// Discrete nine-phase step identifier within a turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StepId(pub u64);

/// Single lease-guarded execution attempt identifier within a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AttemptId(pub u32);

/// Monotonic per-ledger event identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EventId(pub u64);

/// Tool invocation identifier within a turn/step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ToolCallId(pub u64);

/// Client-supplied idempotency key for a submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(pub u128);

/// Worker lease holder identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerId(pub u64);

/// Deterministic composite key binding a ledger record to its exact execution slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompositeEntryId {
    pub turn_seq: u32,
    pub step_seq: u32,
    pub attempt_seq: u16,
    pub slot: u16,
}

/// Partition between model-visible conversation history and audit-only records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventVisibility {
    /// Projected onto the Zone 2 conversation surface when on the active branch.
    Surface,
    /// Retained in plaintext for replay, recovery, and audits; never sent to the model.
    AuditOnly,
}

/// Lifecycle status of a conversation turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnStatus {
    Idle,
    Active,
    Parked,
    Sealed,
    Interrupted,
}

/// Hook traversal direction recorded in `HookAudit` events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookDirection {
    BeforeModel,
    AfterTool,
}

/// Immutable, append-only session event payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionEvent {
    // --- AuditOnly records ---
    SessionHeader {
        work_item_id: WorkItemId,
        schema_version: u16,
    },
    ForkSeedBoundary {
        parent_work_item: WorkItemId,
        end_seed_event_id: EventId,
    },
    LeaseFenced {
        epoch: u64,
        holder: WorkerId,
    },
    SubmissionAccepted {
        request_id: RequestId,
        turn_id: TurnId,
    },
    AttemptFailed {
        attempt_id: AttemptId,
        reason_code: u16,
        detail: String,
    },
    HookAudit {
        hook_name: String,
        direction: HookDirection,
        verdict_code: u8,
    },
    ToolCallClaimed {
        tool_call_id: ToolCallId,
        tool_name: String,
        args_hash: [u8; 32],
        idempotent_hint: bool,
    },
    ToolCancelledBySteer {
        tool_call_id: ToolCallId,
        steer_request_id: RequestId,
    },
    TurnParked {
        turn_id: TurnId,
        step_id: StepId,
        pending_call_id: Option<ToolCallId>,
    },
    TurnResumed {
        turn_id: TurnId,
        epoch: u64,
    },
    CompactionCommitted {
        covered_through_event: EventId,
        summary_event_id: EventId,
        pressure_tokens: u64,
    },
    StepSealed {
        step_id: StepId,
        attempt_id: AttemptId,
    },
    TurnSealed {
        turn_id: TurnId,
    },
    FactCommitted {
        fact_id: u64,
        status_code: u8,
    },
    FactsInvalidatedByDigest {
        repo_hash: u64,
        path_hash: [u8; 32],
        count: u32,
    },
    SearchBranchSwitched {
        from_head: EventId,
        to_head: EventId,
        obligation_id: u64,
    },
    PredictionSealed {
        probe_id: u64,
        locus_id: u32,
        hypothesis_id: u64,
        expected_invariants_digest: [u8; 32],
        prior_uncertainty_q16: u16,
    },
    PredictionSettled {
        probe_id: u64,
        locus_id: u32,
        prediction_error_q16: u16,
        posterior_uncertainty_q16: u16,
        compression_gain_q16: u16,
        falsified: bool,
    },

    // --- Surface records ---
    UserMessage {
        content: String,
    },
    SteerInjected {
        request_id: RequestId,
        content: String,
    },
    AssistantMessage {
        visible_text: String,
        /// Retained verbatim during active intra-turn steps; folded once `TurnSealed` lands.
        reasoning_content: Option<String>,
        /// True when a mid-stream abort or disconnect ended output prematurely.
        interrupted: bool,
    },
    ToolCallProposed {
        tool_call_id: ToolCallId,
        tool_name: String,
        concrete_args_json: String,
    },
    ToolCallSettled {
        tool_call_id: ToolCallId,
        inline_preview: String,
        handle_ref: Option<String>,
        is_error: bool,
    },
    CompactionSummary {
        summary_text: String,
        covered_through_event: EventId,
    },
}

impl SessionEvent {
    /// Returns the normative visibility class for this event variant.
    #[must_use]
    pub const fn expected_visibility(&self) -> EventVisibility {
        match self {
            Self::SessionHeader { .. }
            | Self::ForkSeedBoundary { .. }
            | Self::LeaseFenced { .. }
            | Self::SubmissionAccepted { .. }
            | Self::AttemptFailed { .. }
            | Self::HookAudit { .. }
            | Self::ToolCallClaimed { .. }
            | Self::ToolCancelledBySteer { .. }
            | Self::TurnParked { .. }
            | Self::TurnResumed { .. }
            | Self::CompactionCommitted { .. }
            | Self::StepSealed { .. }
            | Self::TurnSealed { .. }
            | Self::FactCommitted { .. }
            | Self::FactsInvalidatedByDigest { .. }
            | Self::SearchBranchSwitched { .. }
            | Self::PredictionSealed { .. }
            | Self::PredictionSettled { .. } => EventVisibility::AuditOnly,
            Self::UserMessage { .. }
            | Self::SteerInjected { .. }
            | Self::AssistantMessage { .. }
            | Self::ToolCallProposed { .. }
            | Self::ToolCallSettled { .. }
            | Self::CompactionSummary { .. } => EventVisibility::Surface,
        }
    }
}

/// Complete record stored in the append-only `SessionLedger`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionEventRecord {
    pub id: EventId,
    pub parent_id: Option<EventId>,
    pub seq: u64,
    pub turn_id: Option<TurnId>,
    pub step_id: Option<StepId>,
    pub composite_id: Option<CompositeEntryId>,
    pub visibility: EventVisibility,
    pub kind: SessionEvent,
}

/// Failure conditions enforced by `SessionLedger`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LedgerError {
    UnauthorizedWriteWithoutLease,
    MissingParent(EventId),
    CycleOrOrderViolation {
        parent_seq: u64,
        new_seq: u64,
    },
    NonMonotonicSequence {
        expected: u64,
        actual: u64,
    },
    RootMustBeSessionHeader,
    DuplicateEventId(EventId),
    ForkBoundaryViolation {
        end_seed_event_id: EventId,
        attempted: EventId,
    },
    VisibilityMismatch {
        expected: EventVisibility,
        actual: EventVisibility,
    },
    StaleLeaseEpoch {
        expected_min: u64,
        actual: u64,
    },
}

/// Append-only tree ledger indexed for `O(log N)` lookup and `O(D)` branch walks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionLedger {
    pub work_item_id: WorkItemId,
    pub active_head: Option<EventId>,
    pub end_seed_event_id: Option<EventId>,
    records: Vec<SessionEventRecord>,
    index_by_id: BTreeMap<EventId, usize>,
    inherited_seed_ids: BTreeSet<EventId>,
    max_event_id: u64,
    last_lease_epoch: u64,
}

impl SessionLedger {
    /// Creates an empty ledger for `work_item_id`.
    #[must_use]
    pub fn new(work_item_id: WorkItemId) -> Self {
        Self {
            work_item_id,
            active_head: None,
            end_seed_event_id: None,
            records: Vec::new(),
            index_by_id: BTreeMap::new(),
            inherited_seed_ids: BTreeSet::new(),
            max_event_id: 0,
            last_lease_epoch: 0,
        }
    }

    /// Forks a new child `SessionLedger` inheriting `[root ..= end_seed_event_id]`.
    ///
    /// Appends an `AuditOnly` `ForkSeedBoundary` record pointing to `end_seed_event_id`.
    pub fn fork_from_parent(
        child_work_item_id: WorkItemId,
        parent: &Self,
        end_seed_event_id: EventId,
        lease: &ActiveLeaseProof,
    ) -> Result<Self, LedgerError> {
        let seed_idx = *parent
            .index_by_id
            .get(&end_seed_event_id)
            .ok_or(LedgerError::MissingParent(end_seed_event_id))?;

        let mut slice = Vec::new();
        let mut cursor = Some(end_seed_event_id);
        while let Some(id) = cursor {
            let idx = *parent
                .index_by_id
                .get(&id)
                .ok_or(LedgerError::MissingParent(id))?;
            if idx > seed_idx {
                return Err(LedgerError::ForkBoundaryViolation {
                    end_seed_event_id,
                    attempted: id,
                });
            }
            let rec = &parent.records[idx];
            slice.push(rec.clone());
            cursor = rec.parent_id;
        }
        slice.reverse();

        let mut child = Self::new(child_work_item_id);
        let mut max_id = 0u64;
        for (new_seq, mut rec) in slice.into_iter().enumerate() {
            rec.seq = new_seq as u64;
            max_id = max_id.max(rec.id.0);
            child.inherited_seed_ids.insert(rec.id);
            child.append_internal(rec)?;
        }

        let boundary_id = EventId(max_id.saturating_add(1));
        let boundary = SessionEventRecord {
            id: boundary_id,
            parent_id: Some(end_seed_event_id),
            seq: child.records.len() as u64,
            turn_id: None,
            step_id: None,
            composite_id: None,
            visibility: EventVisibility::AuditOnly,
            kind: SessionEvent::ForkSeedBoundary {
                parent_work_item: parent.work_item_id,
                end_seed_event_id,
            },
        };
        child.append_with_proof(boundary, lease)?;
        child.end_seed_event_id = Some(end_seed_event_id);
        Ok(child)
    }

    /// Appends an `AuditOnly` `PredictionSealed` record under an active writer lease and mints
    /// an unforgeable [`SealedPredictionProof`] certifying commit-before-peek ordering (`O(log N)`).
    pub fn seal_prediction(
        &mut self,
        turn_id: Option<TurnId>,
        step_id: Option<StepId>,
        envelope: &PredictionEnvelope,
        lease: &ActiveLeaseProof,
    ) -> Result<(EventId, SealedPredictionProof), LedgerError> {
        let id = self.next_event_id();
        let record = SessionEventRecord {
            id,
            parent_id: self.active_head,
            seq: self.records.len() as u64,
            turn_id,
            step_id,
            composite_id: None,
            visibility: EventVisibility::AuditOnly,
            kind: SessionEvent::PredictionSealed {
                probe_id: envelope.probe_id.0,
                locus_id: envelope.locus_id.0,
                hypothesis_id: envelope.hypothesis_id.0,
                expected_invariants_digest: envelope.expected_invariants_digest,
                prior_uncertainty_q16: envelope.prior_uncertainty_q16,
            },
        };
        self.append_with_proof(record, lease)?;
        Ok((
            id,
            SealedPredictionProof::mint(
                envelope.probe_id,
                envelope.locus_id,
                envelope.state_action_digest,
            ),
        ))
    }

    /// Appends a record while holding a compile-time epoch-bound `ActiveLeaseProof`.
    pub fn append_with_proof(
        &mut self,
        record: SessionEventRecord,
        lease: &ActiveLeaseProof,
    ) -> Result<(), LedgerError> {
        if lease.epoch() < self.last_lease_epoch {
            return Err(LedgerError::StaleLeaseEpoch {
                expected_min: self.last_lease_epoch,
                actual: lease.epoch(),
            });
        }
        if let Some(boundary_id) = self.end_seed_event_id
            && let Some(parent_id) = record.parent_id
            && self.inherited_seed_ids.contains(&parent_id)
            && parent_id != boundary_id
        {
            return Err(LedgerError::ForkBoundaryViolation {
                end_seed_event_id: boundary_id,
                attempted: parent_id,
            });
        }
        self.append_internal(record)?;
        self.last_lease_epoch = lease.epoch();
        Ok(())
    }

    fn append_internal(&mut self, record: SessionEventRecord) -> Result<(), LedgerError> {
        let expected_vis = record.kind.expected_visibility();
        if record.visibility != expected_vis {
            return Err(LedgerError::VisibilityMismatch {
                expected: expected_vis,
                actual: record.visibility,
            });
        }

        let expected_seq = self.records.len() as u64;
        if record.seq != expected_seq {
            return Err(LedgerError::NonMonotonicSequence {
                expected: expected_seq,
                actual: record.seq,
            });
        }

        if self.index_by_id.contains_key(&record.id) {
            return Err(LedgerError::DuplicateEventId(record.id));
        }

        if record.seq == 0 {
            if record.parent_id.is_some()
                || !matches!(record.kind, SessionEvent::SessionHeader { .. })
            {
                return Err(LedgerError::RootMustBeSessionHeader);
            }
        } else {
            let Some(pid) = record.parent_id else {
                return Err(LedgerError::CycleOrOrderViolation {
                    parent_seq: 0,
                    new_seq: record.seq,
                });
            };
            let &parent_idx = self
                .index_by_id
                .get(&pid)
                .ok_or(LedgerError::MissingParent(pid))?;
            let parent_seq = self.records[parent_idx].seq;
            if parent_seq >= record.seq {
                return Err(LedgerError::CycleOrOrderViolation {
                    parent_seq,
                    new_seq: record.seq,
                });
            }
        }

        let idx = self.records.len();
        let id = record.id;
        self.records.push(record);
        self.index_by_id.insert(id, idx);
        self.max_event_id = self.max_event_id.max(id.0);
        self.active_head = Some(id);
        Ok(())
    }

    /// Moves `active_head` to any committed `EventId` on an existing branch.
    pub fn checkout_branch(
        &mut self,
        target_head: EventId,
        _lease: &ActiveLeaseProof,
    ) -> Result<(), LedgerError> {
        if !self.index_by_id.contains_key(&target_head) {
            return Err(LedgerError::MissingParent(target_head));
        }
        if let Some(boundary_id) = self.end_seed_event_id
            && self.inherited_seed_ids.contains(&target_head)
            && target_head != boundary_id
        {
            return Err(LedgerError::ForkBoundaryViolation {
                end_seed_event_id: boundary_id,
                attempted: target_head,
            });
        }
        self.active_head = Some(target_head);
        Ok(())
    }

    /// Reconstructs the chronological ancestor path from root to `active_head` in `O(D)`.
    #[must_use]
    pub fn active_branch(&self) -> Vec<&SessionEventRecord> {
        let mut path = Vec::new();
        let mut cursor = self.active_head;
        while let Some(id) = cursor {
            let Some(&idx) = self.index_by_id.get(&id) else {
                break;
            };
            let rec = &self.records[idx];
            path.push(rec);
            cursor = rec.parent_id;
        }
        path.reverse();
        path
    }

    /// Returns only `EventVisibility::Surface` records along the active branch in `O(D)`.
    #[must_use]
    pub fn surface_branch(&self) -> Vec<&SessionEventRecord> {
        self.active_branch()
            .into_iter()
            .filter(|rec| rec.visibility == EventVisibility::Surface)
            .collect()
    }

    /// Returns any `ToolCallClaimed` on the active branch lacking `ToolCallSettled` or
    /// `ToolCancelledBySteer`.
    #[must_use]
    pub fn unsettled_tool_claims(&self) -> Vec<ToolCallId> {
        let mut claimed = BTreeSet::new();
        for rec in self.active_branch() {
            match &rec.kind {
                SessionEvent::ToolCallClaimed { tool_call_id, .. } => {
                    claimed.insert(*tool_call_id);
                }
                SessionEvent::ToolCallSettled { tool_call_id, .. }
                | SessionEvent::ToolCancelledBySteer { tool_call_id, .. } => {
                    claimed.remove(tool_call_id);
                }
                _ => {}
            }
        }
        claimed.into_iter().collect()
    }

    /// Looks up an event record by `EventId` in `O(log N)`.
    #[must_use]
    pub fn get(&self, id: EventId) -> Option<&SessionEventRecord> {
        self.index_by_id.get(&id).map(|&idx| &self.records[idx])
    }

    /// Returns all raw records in append order.
    #[must_use]
    pub fn records(&self) -> &[SessionEventRecord] {
        &self.records
    }

    /// Returns the total number of persisted records.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns `true` if the ledger contains no records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Allocates the next monotonic `EventId` (`max_event_id + 1`, or `1` if empty) in `O(1)`.
    #[must_use]
    pub const fn next_event_id(&self) -> EventId {
        EventId(self.max_event_id.saturating_add(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lease::LeaseState;

    fn make_rec(
        id: u64,
        parent_id: Option<u64>,
        seq: u64,
        kind: SessionEvent,
    ) -> SessionEventRecord {
        let visibility = kind.expected_visibility();
        SessionEventRecord {
            id: EventId(id),
            parent_id: parent_id.map(EventId),
            seq,
            turn_id: Some(TurnId(1)),
            step_id: Some(StepId(1)),
            composite_id: None,
            visibility,
            kind,
        }
    }

    #[test]
    fn tree_branching_and_surface_filtering() {
        let mut lease = LeaseState::new(WorkItemId(1));
        let guard = lease.claim_lease(WorkerId(1), 0).unwrap();
        let mut ledger = SessionLedger::new(WorkItemId(1));

        ledger
            .append_with_proof(
                make_rec(
                    1,
                    None,
                    0,
                    SessionEvent::SessionHeader {
                        work_item_id: WorkItemId(1),
                        schema_version: 1,
                    },
                ),
                guard.proof(),
            )
            .unwrap();
        ledger
            .append_with_proof(
                make_rec(
                    2,
                    Some(1),
                    1,
                    SessionEvent::UserMessage {
                        content: String::from("root prompt"),
                    },
                ),
                guard.proof(),
            )
            .unwrap();
        // Branch A off event 2
        ledger
            .append_with_proof(
                make_rec(
                    3,
                    Some(2),
                    2,
                    SessionEvent::AttemptFailed {
                        attempt_id: AttemptId(1),
                        reason_code: 503,
                        detail: String::from("transient"),
                    },
                ),
                guard.proof(),
            )
            .unwrap();
        ledger
            .append_with_proof(
                make_rec(
                    4,
                    Some(3),
                    3,
                    SessionEvent::AssistantMessage {
                        visible_text: String::from("branch A reply"),
                        reasoning_content: Some(String::from("thought A")),
                        interrupted: false,
                    },
                ),
                guard.proof(),
            )
            .unwrap();

        // Branch B off event 2
        ledger.checkout_branch(EventId(2), guard.proof()).unwrap();
        ledger
            .append_with_proof(
                make_rec(
                    5,
                    Some(2),
                    4,
                    SessionEvent::AssistantMessage {
                        visible_text: String::from("branch B reply"),
                        reasoning_content: None,
                        interrupted: true,
                    },
                ),
                guard.proof(),
            )
            .unwrap();

        let branch_b_surface: Vec<&SessionEvent> = ledger
            .surface_branch()
            .into_iter()
            .map(|r| &r.kind)
            .collect();
        assert_eq!(branch_b_surface.len(), 2);
        assert!(matches!(
            branch_b_surface[1],
            SessionEvent::AssistantMessage {
                interrupted: true,
                ..
            }
        ));

        // Switch back to Branch A and verify Branch B is excluded.
        ledger.checkout_branch(EventId(4), guard.proof()).unwrap();
        let branch_a_all = ledger.active_branch();
        assert_eq!(branch_a_all.len(), 4);
        assert_eq!(ledger.surface_branch().len(), 2);
        guard.commit(&mut lease).unwrap();
    }

    #[test]
    fn fork_seed_boundary_isolates_child_from_post_fork_parent() {
        let mut lease = LeaseState::new(WorkItemId(10));
        let guard = lease.claim_lease(WorkerId(1), 0).unwrap();
        let mut parent = SessionLedger::new(WorkItemId(10));

        parent
            .append_with_proof(
                make_rec(
                    1,
                    None,
                    0,
                    SessionEvent::SessionHeader {
                        work_item_id: WorkItemId(10),
                        schema_version: 1,
                    },
                ),
                guard.proof(),
            )
            .unwrap();
        parent
            .append_with_proof(
                make_rec(
                    2,
                    Some(1),
                    1,
                    SessionEvent::UserMessage {
                        content: String::from("seed"),
                    },
                ),
                guard.proof(),
            )
            .unwrap();

        let mut child =
            SessionLedger::fork_from_parent(WorkItemId(11), &parent, EventId(2), guard.proof())
                .unwrap();

        // Parent advances after fork; child must not see event 30 and cannot append off inherited event 1.
        parent
            .append_with_proof(
                make_rec(
                    30,
                    Some(2),
                    2,
                    SessionEvent::UserMessage {
                        content: String::from("post-fork parent"),
                    },
                ),
                guard.proof(),
            )
            .unwrap();
        assert!(child.get(EventId(30)).is_none());

        let err = child
            .append_with_proof(
                make_rec(
                    10,
                    Some(1),
                    child.len() as u64,
                    SessionEvent::UserMessage {
                        content: String::from("illegal bypass"),
                    },
                ),
                guard.proof(),
            )
            .unwrap_err();
        assert!(matches!(err, LedgerError::ForkBoundaryViolation { .. }));

        // Child can append after its ForkSeedBoundary (or end_seed_event_id).
        let boundary_id = child.active_head.unwrap();
        child
            .append_with_proof(
                make_rec(
                    11,
                    Some(boundary_id.0),
                    child.len() as u64,
                    SessionEvent::UserMessage {
                        content: String::from("child step"),
                    },
                ),
                guard.proof(),
            )
            .unwrap();
        assert_eq!(child.surface_branch().len(), 2);
        guard.commit(&mut lease).unwrap();
    }

    #[test]
    fn rejects_missing_parent_and_visibility_mismatch() {
        let mut lease = LeaseState::new(WorkItemId(20));
        let guard = lease.claim_lease(WorkerId(1), 0).unwrap();
        let mut ledger = SessionLedger::new(WorkItemId(20));

        let bad_root = SessionEventRecord {
            id: EventId(1),
            parent_id: None,
            seq: 0,
            turn_id: None,
            step_id: None,
            composite_id: None,
            visibility: EventVisibility::Surface,
            kind: SessionEvent::SessionHeader {
                work_item_id: WorkItemId(20),
                schema_version: 1,
            },
        };
        assert!(matches!(
            ledger.append_with_proof(bad_root, guard.proof()),
            Err(LedgerError::VisibilityMismatch { .. })
        ));

        ledger
            .append_with_proof(
                make_rec(
                    1,
                    None,
                    0,
                    SessionEvent::SessionHeader {
                        work_item_id: WorkItemId(20),
                        schema_version: 1,
                    },
                ),
                guard.proof(),
            )
            .unwrap();

        let missing_parent = make_rec(
            2,
            Some(999),
            1,
            SessionEvent::UserMessage {
                content: String::from("orphan"),
            },
        );
        assert_eq!(
            ledger.append_with_proof(missing_parent, guard.proof()),
            Err(LedgerError::MissingParent(EventId(999)))
        );
        guard.commit(&mut lease).unwrap();
    }
}
