//! Bounded driving surface ports (`SubmissionPort` and `EventStreamPort`),
//! Steering vs. Follow-up inbox rules, and snapshot-delta resync (`#9`).
//!
//! Time complexity:
//! - `SubmissionPort::submit`: `O(1)` bounded ring push.
//! - `EventStreamPort::poll_deltas`: `O(min(max_batch, Q_evt))`.
//! - `EventStreamPort::snapshot`: `O(D)` active branch walk.
//!   Space complexity: `O(Q_sub + Q_evt)` bounded queue/ring buffers.

use std::collections::{BTreeMap, VecDeque};

pub use hexcore_kernel::ledger::{
    EventId, RequestId, SessionEventRecord, SessionLedger, ToolCallId, TurnId, TurnStatus,
    WorkItemId,
};

/// Client request classified for turn inbox routing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmissionKind {
    NewTurn {
        text: String,
    },
    Steer {
        text: String,
    },
    FollowUp {
        text: String,
    },
    ResolvePark {
        turn_id: TurnId,
        approved: bool,
        note: Option<String>,
    },
    AbortTurn {
        turn_id: TurnId,
    },
    ForkSession {
        from_event: EventId,
    },
}

/// Envelope passed across `SubmissionPort`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Submission {
    pub request_id: RequestId,
    pub work_item_id: WorkItemId,
    pub kind: SubmissionKind,
}

/// Acknowledgment returned when a submission enters a bounded inbox lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubmissionReceipt {
    pub request_id: RequestId,
    pub accepted_seq: u64,
    pub lane: InboxLane,
}

/// Logical inbox lane assigned by submission classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InboxLane {
    ImmediateTurn,
    Steer,
    FollowUp,
    Control,
}

/// Current occupancy of a bounded queue lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueDepth {
    pub len: usize,
    pub capacity: usize,
}

/// Synchronous backpressure and state-validation errors on `SubmissionPort`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmissionError {
    QueueFull { lane: InboxLane, capacity: usize },
    TurnInProgress { active_turn: TurnId },
    NoActiveTurnForSteer,
    InvalidParkResolution { turn_id: TurnId },
    EmptyPayload,
}

/// Driving port decoupling UI, JSON-RPC, MCP, Swarm, and CI surfaces from `hexcore-kernel`.
pub trait SubmissionPort {
    fn submit(&mut self, submission: Submission) -> Result<SubmissionReceipt, SubmissionError>;
    fn queue_depth(&self, lane: InboxLane) -> QueueDepth;
}

/// Monotonically sequenced surface event emitted for consumers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequencedEvent {
    pub seq: u64,
    pub work_item_id: WorkItemId,
    pub payload: SurfaceEvent,
}

/// Surface-safe projection delta emitted without exposing raw secrets or internal audit bloat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SurfaceEvent {
    TurnStarted {
        turn_id: TurnId,
    },
    ReasoningDelta {
        turn_id: TurnId,
        delta: String,
    },
    TextDelta {
        turn_id: TurnId,
        delta: String,
    },
    ToolProgress {
        tool_call_id: ToolCallId,
        preview: String,
    },
    TurnParked {
        turn_id: TurnId,
        reason_summary: String,
    },
    TurnFinished {
        turn_id: TurnId,
        status: TurnStatus,
    },
    BackpressureNotice {
        dropped_or_lagged: u64,
    },
}

/// Point-in-time visible snapshot used for stateless consumer resynchronization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfaceSnapshot {
    pub snapshot_seq: u64,
    pub work_item_id: WorkItemId,
    pub turn_status: TurnStatus,
    pub active_head: Option<EventId>,
    pub visible_records: Vec<SessionEventRecord>,
}

/// Result of polling monotonic event deltas from `EventStreamPort`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeltaBatch {
    Events {
        events: Vec<SequencedEvent>,
        head_seq: u64,
    },
    SnapshotRequired {
        earliest_retained_seq: u64,
        head_seq: u64,
    },
}

/// Errors returned while reading `EventStreamPort`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamError {
    UnknownWorkItem(WorkItemId),
    InvalidCursor { requested_seq: u64, head_seq: u64 },
}

/// Driving event stream port supporting bounded delta rings and stateless snapshot resync.
pub trait EventStreamPort {
    fn snapshot(&self, work_item_id: WorkItemId) -> Result<SurfaceSnapshot, StreamError>;
    fn poll_deltas(
        &mut self,
        work_item_id: WorkItemId,
        since_seq: u64,
        max_batch: usize,
    ) -> Result<DeltaBatch, StreamError>;
}

/// Classifies a `SubmissionKind` against the current `TurnStatus` and active `TurnId`.
pub fn classify_submission(
    turn_status: TurnStatus,
    active_turn: Option<TurnId>,
    kind: &SubmissionKind,
) -> Result<InboxLane, SubmissionError> {
    match kind {
        SubmissionKind::NewTurn { text } => {
            if text.trim().is_empty() {
                return Err(SubmissionError::EmptyPayload);
            }
            match turn_status {
                TurnStatus::Idle | TurnStatus::Sealed | TurnStatus::Interrupted => {
                    Ok(InboxLane::ImmediateTurn)
                }
                TurnStatus::Active | TurnStatus::Parked => Err(SubmissionError::TurnInProgress {
                    active_turn: active_turn.unwrap_or(TurnId(0)),
                }),
            }
        }
        SubmissionKind::Steer { text } => {
            if text.trim().is_empty() {
                return Err(SubmissionError::EmptyPayload);
            }
            match turn_status {
                TurnStatus::Active | TurnStatus::Parked => Ok(InboxLane::Steer),
                TurnStatus::Idle | TurnStatus::Sealed | TurnStatus::Interrupted => {
                    Err(SubmissionError::NoActiveTurnForSteer)
                }
            }
        }
        SubmissionKind::FollowUp { text } => {
            if text.trim().is_empty() {
                return Err(SubmissionError::EmptyPayload);
            }
            match turn_status {
                TurnStatus::Idle | TurnStatus::Sealed | TurnStatus::Interrupted => {
                    Ok(InboxLane::ImmediateTurn)
                }
                TurnStatus::Active | TurnStatus::Parked => Ok(InboxLane::FollowUp),
            }
        }
        SubmissionKind::ResolvePark { turn_id, .. } => {
            if turn_status == TurnStatus::Parked && active_turn == Some(*turn_id) {
                Ok(InboxLane::Control)
            } else {
                Err(SubmissionError::InvalidParkResolution { turn_id: *turn_id })
            }
        }
        SubmissionKind::AbortTurn { .. } | SubmissionKind::ForkSession { .. } => {
            Ok(InboxLane::Control)
        }
    }
}

/// Bounded in-memory queue and delta ring implementing `SubmissionPort` and `EventStreamPort`.
#[derive(Debug)]
pub struct BoundedSurfaceQueue {
    work_item_id: WorkItemId,
    sub_capacity: usize,
    evt_capacity: usize,
    turn_status: TurnStatus,
    active_turn: Option<TurnId>,
    next_sub_seq: u64,
    immediate_lane: VecDeque<Submission>,
    steer_lane: VecDeque<Submission>,
    followup_lane: VecDeque<Submission>,
    control_lane: VecDeque<Submission>,
    head_seq: u64,
    deltas: VecDeque<SequencedEvent>,
    visible_records: Vec<SessionEventRecord>,
    active_head: Option<EventId>,
    dedup_capacity: usize,
    dedup_order: VecDeque<RequestId>,
    dedup: BTreeMap<RequestId, SubmissionReceipt>,
}

impl BoundedSurfaceQueue {
    /// Creates a bounded queue/stream channel with capacities `sub_capacity` (`Q_sub`)
    /// and `evt_capacity` (`Q_evt`), bounding dedup entries to `max(Q_sub, Q_evt)`.
    #[must_use]
    pub fn new(work_item_id: WorkItemId, sub_capacity: usize, evt_capacity: usize) -> Self {
        Self::with_dedup_capacity(
            work_item_id,
            sub_capacity,
            evt_capacity,
            sub_capacity.max(evt_capacity),
        )
    }

    /// Creates a bounded queue/stream channel with explicit dedup window `dedup_capacity`.
    #[must_use]
    pub fn with_dedup_capacity(
        work_item_id: WorkItemId,
        sub_capacity: usize,
        evt_capacity: usize,
        dedup_capacity: usize,
    ) -> Self {
        Self {
            work_item_id,
            sub_capacity,
            evt_capacity,
            turn_status: TurnStatus::Idle,
            active_turn: None,
            next_sub_seq: 1,
            immediate_lane: VecDeque::new(),
            steer_lane: VecDeque::new(),
            followup_lane: VecDeque::new(),
            control_lane: VecDeque::new(),
            head_seq: 0,
            deltas: VecDeque::new(),
            visible_records: Vec::new(),
            active_head: None,
            dedup_capacity,
            dedup_order: VecDeque::new(),
            dedup: BTreeMap::new(),
        }
    }

    /// Updates observed turn state and visible snapshot records from a kernel ledger.
    pub fn sync_from_ledger(
        &mut self,
        turn_status: TurnStatus,
        active_turn: Option<TurnId>,
        ledger: &SessionLedger,
    ) {
        self.turn_status = turn_status;
        self.active_turn = active_turn;
        self.active_head = ledger.active_head;
        self.visible_records = ledger.surface_branch().into_iter().cloned().collect();
    }

    /// Pops the next preemptive `Steer` submission if one is pending.
    #[must_use]
    pub fn pop_steer(&mut self) -> Option<Submission> {
        self.steer_lane.pop_front()
    }

    /// Pops the next queued `FollowUp` submission after turn completion.
    #[must_use]
    pub fn pop_followup(&mut self) -> Option<Submission> {
        self.followup_lane.pop_front()
    }

    /// Pops the next `ImmediateTurn` or `Control` submission.
    #[must_use]
    pub fn pop_immediate_or_control(&mut self) -> Option<Submission> {
        self.control_lane
            .pop_front()
            .or_else(|| self.immediate_lane.pop_front())
    }

    /// Appends a surface delta with monotonic `seq`, evicting oldest events past `evt_capacity`.
    pub fn push_event(&mut self, payload: SurfaceEvent) -> u64 {
        self.head_seq = self.head_seq.saturating_add(1);
        let seq = self.head_seq;
        if self.evt_capacity > 0 {
            if self.deltas.len() == self.evt_capacity {
                self.deltas.pop_front();
            }
            self.deltas.push_back(SequencedEvent {
                seq,
                work_item_id: self.work_item_id,
                payload,
            });
        }
        seq
    }

    fn lane_mut(&mut self, lane: InboxLane) -> &mut VecDeque<Submission> {
        match lane {
            InboxLane::ImmediateTurn => &mut self.immediate_lane,
            InboxLane::Steer => &mut self.steer_lane,
            InboxLane::FollowUp => &mut self.followup_lane,
            InboxLane::Control => &mut self.control_lane,
        }
    }

    fn lane_ref(&self, lane: InboxLane) -> &VecDeque<Submission> {
        match lane {
            InboxLane::ImmediateTurn => &self.immediate_lane,
            InboxLane::Steer => &self.steer_lane,
            InboxLane::FollowUp => &self.followup_lane,
            InboxLane::Control => &self.control_lane,
        }
    }
}

impl SubmissionPort for BoundedSurfaceQueue {
    fn submit(&mut self, submission: Submission) -> Result<SubmissionReceipt, SubmissionError> {
        if let Some(existing) = self.dedup.get(&submission.request_id).copied() {
            return Ok(existing);
        }

        let lane = classify_submission(self.turn_status, self.active_turn, &submission.kind)?;
        let cap = self.sub_capacity;
        if self.lane_ref(lane).len() >= cap {
            return Err(SubmissionError::QueueFull {
                lane,
                capacity: cap,
            });
        }

        let accepted_seq = self.next_sub_seq;
        self.next_sub_seq = self.next_sub_seq.saturating_add(1);
        let req_id = submission.request_id;
        self.lane_mut(lane).push_back(submission);

        let receipt = SubmissionReceipt {
            request_id: req_id,
            accepted_seq,
            lane,
        };
        if self.dedup_capacity > 0 {
            if self.dedup_order.len() == self.dedup_capacity
                && let Some(evicted) = self.dedup_order.pop_front()
            {
                self.dedup.remove(&evicted);
            }
            self.dedup_order.push_back(req_id);
            self.dedup.insert(req_id, receipt);
        }
        Ok(receipt)
    }

    fn queue_depth(&self, lane: InboxLane) -> QueueDepth {
        QueueDepth {
            len: self.lane_ref(lane).len(),
            capacity: self.sub_capacity,
        }
    }
}

impl EventStreamPort for BoundedSurfaceQueue {
    fn snapshot(&self, work_item_id: WorkItemId) -> Result<SurfaceSnapshot, StreamError> {
        if work_item_id != self.work_item_id {
            return Err(StreamError::UnknownWorkItem(work_item_id));
        }
        Ok(SurfaceSnapshot {
            snapshot_seq: self.head_seq,
            work_item_id,
            turn_status: self.turn_status,
            active_head: self.active_head,
            visible_records: self.visible_records.clone(),
        })
    }

    fn poll_deltas(
        &mut self,
        work_item_id: WorkItemId,
        since_seq: u64,
        max_batch: usize,
    ) -> Result<DeltaBatch, StreamError> {
        if work_item_id != self.work_item_id {
            return Err(StreamError::UnknownWorkItem(work_item_id));
        }
        if since_seq > self.head_seq {
            return Err(StreamError::InvalidCursor {
                requested_seq: since_seq,
                head_seq: self.head_seq,
            });
        }
        if since_seq == self.head_seq {
            return Ok(DeltaBatch::Events {
                events: Vec::new(),
                head_seq: self.head_seq,
            });
        }

        let Some(earliest) = self.deltas.front().map(|e| e.seq) else {
            return Ok(DeltaBatch::SnapshotRequired {
                earliest_retained_seq: self.head_seq.saturating_add(1),
                head_seq: self.head_seq,
            });
        };

        if since_seq.saturating_add(1) < earliest {
            return Ok(DeltaBatch::SnapshotRequired {
                earliest_retained_seq: earliest,
                head_seq: self.head_seq,
            });
        }

        let events: Vec<SequencedEvent> = self
            .deltas
            .iter()
            .filter(|e| e.seq > since_seq)
            .take(max_batch)
            .cloned()
            .collect();

        Ok(DeltaBatch::Events {
            events,
            head_seq: self.head_seq,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_kernel::lease::LeaseState;
    use hexcore_kernel::ledger::{EventVisibility, SessionEvent, WorkerId};

    #[test]
    fn submission_backpressure_and_steer_vs_followup_lanes() {
        let wid = WorkItemId(1);
        let mut q = BoundedSurfaceQueue::new(wid, 2, 4);

        // Idle rejects Steer.
        assert_eq!(
            q.submit(Submission {
                request_id: RequestId(1),
                work_item_id: wid,
                kind: SubmissionKind::Steer {
                    text: String::from("steer")
                },
            }),
            Err(SubmissionError::NoActiveTurnForSteer)
        );

        // Idle accepts NewTurn into ImmediateTurn lane.
        let r1 = q
            .submit(Submission {
                request_id: RequestId(2),
                work_item_id: wid,
                kind: SubmissionKind::NewTurn {
                    text: String::from("start"),
                },
            })
            .unwrap();
        assert_eq!(r1.lane, InboxLane::ImmediateTurn);

        // Duplicate request_id returns cached receipt idempotently.
        assert_eq!(
            q.submit(Submission {
                request_id: RequestId(2),
                work_item_id: wid,
                kind: SubmissionKind::NewTurn {
                    text: String::from("start")
                },
            })
            .unwrap(),
            r1
        );

        // Active turn rejects NewTurn, accepts Steer and FollowUp in separate bounded lanes.
        let mut lease = LeaseState::new(wid);
        let guard = lease.claim_lease(WorkerId(1), 0).unwrap();
        let mut ledger = SessionLedger::new(wid);
        ledger
            .append_with_proof(
                SessionEventRecord {
                    id: EventId(1),
                    parent_id: None,
                    seq: 0,
                    turn_id: None,
                    step_id: None,
                    composite_id: None,
                    visibility: EventVisibility::AuditOnly,
                    kind: SessionEvent::SessionHeader {
                        work_item_id: wid,
                        schema_version: 1,
                    },
                },
                guard.proof(),
            )
            .unwrap();
        q.sync_from_ledger(TurnStatus::Active, Some(TurnId(1)), &ledger);

        assert_eq!(
            q.submit(Submission {
                request_id: RequestId(3),
                work_item_id: wid,
                kind: SubmissionKind::NewTurn {
                    text: String::from("conflict")
                },
            }),
            Err(SubmissionError::TurnInProgress {
                active_turn: TurnId(1)
            })
        );

        let r_steer = q
            .submit(Submission {
                request_id: RequestId(4),
                work_item_id: wid,
                kind: SubmissionKind::Steer {
                    text: String::from("abort sibling"),
                },
            })
            .unwrap();
        assert_eq!(r_steer.lane, InboxLane::Steer);

        assert!(
            q.submit(Submission {
                request_id: RequestId(5),
                work_item_id: wid,
                kind: SubmissionKind::FollowUp {
                    text: String::from("f1")
                },
            })
            .is_ok()
        );
        assert!(
            q.submit(Submission {
                request_id: RequestId(6),
                work_item_id: wid,
                kind: SubmissionKind::FollowUp {
                    text: String::from("f2")
                },
            })
            .is_ok()
        );
        assert_eq!(
            q.submit(Submission {
                request_id: RequestId(7),
                work_item_id: wid,
                kind: SubmissionKind::FollowUp {
                    text: String::from("f3")
                },
            }),
            Err(SubmissionError::QueueFull {
                lane: InboxLane::FollowUp,
                capacity: 2
            })
        );
        assert_eq!(q.queue_depth(InboxLane::FollowUp).len, 2);
        assert!(q.pop_steer().is_some());
        assert!(q.pop_followup().is_some());
        guard.commit(&mut lease).unwrap();
    }

    #[test]
    fn event_stream_monotonic_deltas_and_stateless_snapshot_resync() {
        let wid = WorkItemId(99);
        let mut q = BoundedSurfaceQueue::new(wid, 4, 3);

        for i in 1..=5 {
            let seq = q.push_event(SurfaceEvent::TextDelta {
                turn_id: TurnId(1),
                delta: format!("tok-{i}"),
            });
            assert_eq!(seq, i);
        }

        // Cursor 1 fell behind retained ring [3, 4, 5] -> SnapshotRequired.
        assert_eq!(
            q.poll_deltas(wid, 1, 10).unwrap(),
            DeltaBatch::SnapshotRequired {
                earliest_retained_seq: 3,
                head_seq: 5
            }
        );

        // Cursor 2 can still resume seamlessly (next expected is 3 == earliest).
        let batch = q.poll_deltas(wid, 2, 2).unwrap();
        assert_eq!(
            batch,
            DeltaBatch::Events {
                events: vec![
                    SequencedEvent {
                        seq: 3,
                        work_item_id: wid,
                        payload: SurfaceEvent::TextDelta {
                            turn_id: TurnId(1),
                            delta: String::from("tok-3"),
                        },
                    },
                    SequencedEvent {
                        seq: 4,
                        work_item_id: wid,
                        payload: SurfaceEvent::TextDelta {
                            turn_id: TurnId(1),
                            delta: String::from("tok-4"),
                        },
                    },
                ],
                head_seq: 5,
            }
        );

        let snap = q.snapshot(wid).unwrap();
        assert_eq!(snap.snapshot_seq, 5);
        assert_eq!(
            q.poll_deltas(wid, snap.snapshot_seq, 10).unwrap(),
            DeltaBatch::Events {
                events: Vec::new(),
                head_seq: 5
            }
        );
    }

    #[test]
    fn dedup_window_evicts_oldest_to_stay_bounded() {
        let wid = WorkItemId(101);
        let mut q = BoundedSurfaceQueue::with_dedup_capacity(wid, 4, 4, 2);
        q.sync_from_ledger(
            TurnStatus::Active,
            Some(TurnId(1)),
            &SessionLedger::new(wid),
        );

        for i in 1u64..=3 {
            let r = q
                .submit(Submission {
                    request_id: RequestId(u128::from(i)),
                    work_item_id: wid,
                    kind: SubmissionKind::FollowUp {
                        text: format!("msg-{i}"),
                    },
                })
                .unwrap();
            assert_eq!(r.accepted_seq, i);
        }
        assert_eq!(q.dedup.len(), 2);

        // RequestId(1) was evicted; submitting it again creates a new accepted_seq (4).
        let replayed_evicted = q
            .submit(Submission {
                request_id: RequestId(1),
                work_item_id: wid,
                kind: SubmissionKind::FollowUp {
                    text: String::from("msg-1"),
                },
            })
            .unwrap();
        assert_eq!(replayed_evicted.accepted_seq, 4);
        assert_eq!(q.dedup.len(), 2);

        // RequestId(3) is still cached in dedup and returns accepted_seq == 3.
        let cached = q
            .submit(Submission {
                request_id: RequestId(3),
                work_item_id: wid,
                kind: SubmissionKind::FollowUp {
                    text: String::from("msg-3"),
                },
            })
            .unwrap();
        assert_eq!(cached.accepted_seq, 3);
    }
}
