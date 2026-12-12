//! Bounded driving surface ports (`SubmissionPort` and `EventStreamPort`),
//! Steering vs. Follow-up inbox rules, snapshot-delta resync (`#9`), and
//! zero-dependency canonical JSON/SSE wire framing (`surface::wire`).
//!
//! Time complexity:
//! - `SubmissionPort::submit`: `O(1)` bounded ring push.
//! - `EventStreamPort::poll_deltas`: `O(min(max_batch, Q_evt))`.
//! - `EventStreamPort::snapshot`: `O(D)` active branch walk.
//! - `wire::encode_*` / `wire::decode_*`: `O(B)` in serialized byte length.
//!   Space complexity: `O(Q_sub + Q_evt)` bounded queue/ring buffers.

use std::collections::{BTreeMap, VecDeque};

pub use crate::topology::WorkflowKind;
pub use hexcore_kernel::ledger::{
    EventId, RequestId, SessionEventRecord, SessionLedger, ToolCallId, TurnId, TurnStatus,
    WorkItemId,
};

/// Visual and semantic execution status of a workflow DAG stage chip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkflowStepState {
    Done,
    Active,
    Queued,
}

impl WorkflowStepState {
    /// Canonical lowercase wire label (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Done => "done",
            Self::Active => "active",
            Self::Queued => "queued",
        }
    }

    /// Parses a wire step state string (`O(1)`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "done" => Ok(Self::Done),
            "active" => Ok(Self::Active),
            "queued" => Ok(Self::Queued),
            other => Err(format!("unknown WorkflowStepState `{other}`")),
        }
    }
}

/// Snapshot of a single stage inside a multi-agent workflow stepper or DAG inspector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkflowStepSnapshot {
    pub label: String,
    pub state: WorkflowStepState,
}

/// Client request classified for turn inbox routing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmissionKind {
    NewTurn {
        text: String,
        workflow: Option<WorkflowKind>,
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
        approved_digest: Option<[u8; 32]>,
        note: Option<String>,
    },
    AbortTurn {
        turn_id: TurnId,
    },
    ForkSession {
        from_event: EventId,
    },
}

impl SubmissionKind {
    /// Constructs a standard single-turn or default-workflow `NewTurn` (`O(1)`).
    #[must_use]
    pub fn new_turn(text: impl Into<String>) -> Self {
        Self::NewTurn {
            text: text.into(),
            workflow: None,
        }
    }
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

impl InboxLane {
    /// Canonical wire string (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ImmediateTurn => "immediate",
            Self::Steer => "steer",
            Self::FollowUp => "followup",
            Self::Control => "control",
        }
    }

    /// Parses a wire inbox lane identifier (`O(1)`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "immediate" => Ok(Self::ImmediateTurn),
            "steer" => Ok(Self::Steer),
            "followup" => Ok(Self::FollowUp),
            "control" => Ok(Self::Control),
            other => Err(format!("unknown InboxLane `{other}`")),
        }
    }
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
    Transport(String),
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
    WorkflowProgress {
        turn_id: TurnId,
        workflow: WorkflowKind,
        label: String,
        completed_steps: u8,
        total_steps: u8,
        steps: Vec<WorkflowStepSnapshot>,
    },
    EvidencePublished {
        turn_id: TurnId,
        title: String,
        summary: String,
        artifact_ref: Option<String>,
    },
    RuntimeTelemetry {
        turn_id: TurnId,
        total_tokens: u64,
        tokens_per_sec: u32,
        kv_z1_pct: u8,
        kv_z2_pct: u8,
        kv_z3_pct: u8,
        kv_total_pct: u8,
    },
    TurnParked {
        turn_id: TurnId,
        reason_summary: String,
        prompt_digest: Option<[u8; 32]>,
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
    Transport(String),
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
        SubmissionKind::NewTurn { text, .. } => {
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

    /// Updates observed turn status and active turn without clobbering `visible_records` (`O(1)`).
    pub fn set_status(&mut self, turn_status: TurnStatus, active_turn: Option<TurnId>) {
        self.turn_status = turn_status;
        self.active_turn = active_turn;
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

/// Zero-dependency canonical JSON and SSE wire codec decoupling remote surfaces
/// (Unix Domain Socket, HTTP/1.1 + SSE, WASM PWA) from `hexcore-runtime`.
pub mod wire {
    use core::fmt::Write as _;
    use hexcore_kernel::json::{Json, push_json_escaped};
    use hexcore_kernel::ledger::{CompositeEntryId, EventVisibility, SessionEvent};

    use super::*;

    /// Encodes a 32-byte digest into lowercase hexadecimal (`O(1)`).
    #[must_use]
    pub fn encode_hex_32(bytes: &[u8; 32]) -> String {
        let mut out = String::with_capacity(64);
        for b in bytes {
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    /// Decodes a 64-character hexadecimal string into `[u8; 32]` (`O(1)`).
    pub fn decode_hex_32(raw: &str) -> Result<[u8; 32], String> {
        let trimmed = raw.trim();
        if trimmed.len() != 64 {
            return Err(format!(
                "expected 64-char hex digest, got {}",
                trimmed.len()
            ));
        }
        let mut out = [0u8; 32];
        let bytes = trimmed.as_bytes();
        for (i, slot) in out.iter_mut().enumerate() {
            let hi = hex_nibble(bytes[i * 2])?;
            let lo = hex_nibble(bytes[i * 2 + 1])?;
            *slot = (hi << 4) | lo;
        }
        Ok(out)
    }

    fn hex_nibble(b: u8) -> Result<u8, String> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(format!("invalid hex byte 0x{b:02x}")),
        }
    }

    fn encode_u128_str(out: &mut String, val: u128) {
        let _ = write!(out, "\"{val}\"");
    }

    fn decode_u128_field(obj: &Json, key: &str) -> Result<u128, String> {
        let field = obj
            .field(key)
            .ok_or_else(|| format!("missing `{key}` field"))?;
        if let Some(s) = field.as_str() {
            s.parse::<u128>()
                .map_err(|_| format!("invalid u128 string in `{key}`"))
        } else if let Some(n) = field.as_u64() {
            Ok(u128::from(n))
        } else {
            Err(format!("expected string or uint for `{key}`"))
        }
    }

    #[must_use]
    pub const fn turn_status_str(status: TurnStatus) -> &'static str {
        match status {
            TurnStatus::Idle => "idle",
            TurnStatus::Active => "active",
            TurnStatus::Parked => "parked",
            TurnStatus::Sealed => "sealed",
            TurnStatus::Interrupted => "interrupted",
        }
    }

    pub fn parse_turn_status(raw: &str) -> Result<TurnStatus, String> {
        match raw {
            "idle" => Ok(TurnStatus::Idle),
            "active" => Ok(TurnStatus::Active),
            "parked" => Ok(TurnStatus::Parked),
            "sealed" => Ok(TurnStatus::Sealed),
            "interrupted" => Ok(TurnStatus::Interrupted),
            other => Err(format!("unknown TurnStatus `{other}`")),
        }
    }

    /// Serializes a [`Submission`] to canonical JSON (`O(|B|)`).
    #[must_use]
    pub fn encode_submission(sub: &Submission) -> String {
        let mut out = String::with_capacity(192);
        out.push_str("{\"request_id\":");
        encode_u128_str(&mut out, sub.request_id.0);
        out.push_str(",\"work_item_id\":");
        encode_u128_str(&mut out, sub.work_item_id.0);
        match &sub.kind {
            SubmissionKind::NewTurn { text, workflow } => {
                out.push_str(",\"kind\":\"new_turn\",\"text\":");
                push_json_escaped(&mut out, text);
                if let Some(wf) = workflow {
                    out.push_str(",\"workflow\":");
                    push_json_escaped(&mut out, wf.as_str());
                }
            }
            SubmissionKind::Steer { text } => {
                out.push_str(",\"kind\":\"steer\",\"text\":");
                push_json_escaped(&mut out, text);
            }
            SubmissionKind::FollowUp { text } => {
                out.push_str(",\"kind\":\"followup\",\"text\":");
                push_json_escaped(&mut out, text);
            }
            SubmissionKind::ResolvePark {
                turn_id,
                approved,
                approved_digest,
                note,
            } => {
                let _ = write!(
                    out,
                    ",\"kind\":\"resolve_park\",\"turn_id\":{},\"approved\":{}",
                    turn_id.0, approved
                );
                if let Some(d) = approved_digest {
                    out.push_str(",\"approved_digest\":");
                    push_json_escaped(&mut out, &encode_hex_32(d));
                }
                if let Some(n) = note {
                    out.push_str(",\"note\":");
                    push_json_escaped(&mut out, n);
                }
            }
            SubmissionKind::AbortTurn { turn_id } => {
                let _ = write!(out, ",\"kind\":\"abort_turn\",\"turn_id\":{}", turn_id.0);
            }
            SubmissionKind::ForkSession { from_event } => {
                let _ = write!(
                    out,
                    ",\"kind\":\"fork_session\",\"from_event\":{}",
                    from_event.0
                );
            }
        }
        out.push('}');
        out
    }

    /// Parses a [`Submission`] from canonical JSON (`O(|B|)`).
    pub fn decode_submission(raw: &str) -> Result<Submission, String> {
        let doc = Json::parse(raw)?;
        let request_id = RequestId(decode_u128_field(&doc, "request_id")?);
        let work_item_id = WorkItemId(decode_u128_field(&doc, "work_item_id")?);
        let kind_tag = doc
            .field("kind")
            .and_then(Json::as_str)
            .ok_or_else(|| String::from("missing `kind` in Submission"))?;
        let kind = match kind_tag {
            "new_turn" => {
                let text = doc
                    .field("text")
                    .and_then(Json::as_str)
                    .ok_or_else(|| String::from("missing `text` in new_turn"))?
                    .to_owned();
                let workflow = match doc.field("workflow").and_then(Json::as_str) {
                    Some(w) if !w.is_empty() => Some(
                        WorkflowKind::parse(w).ok_or_else(|| format!("unknown workflow `{w}`"))?,
                    ),
                    _ => None,
                };
                SubmissionKind::NewTurn { text, workflow }
            }
            "steer" => SubmissionKind::Steer {
                text: doc
                    .field("text")
                    .and_then(Json::as_str)
                    .ok_or_else(|| String::from("missing `text` in steer"))?
                    .to_owned(),
            },
            "followup" => SubmissionKind::FollowUp {
                text: doc
                    .field("text")
                    .and_then(Json::as_str)
                    .ok_or_else(|| String::from("missing `text` in followup"))?
                    .to_owned(),
            },
            "resolve_park" => {
                let turn_id = TurnId(
                    doc.field("turn_id")
                        .and_then(Json::as_u64_lenient)
                        .ok_or_else(|| String::from("missing `turn_id` in resolve_park"))?,
                );
                let approved = doc
                    .field("approved")
                    .and_then(Json::as_bool)
                    .ok_or_else(|| String::from("missing `approved` in resolve_park"))?;
                let approved_digest = match doc.field("approved_digest").and_then(Json::as_str) {
                    Some(h) if !h.is_empty() => Some(decode_hex_32(h)?),
                    _ => None,
                };
                let note = doc.field("note").and_then(Json::as_str).map(str::to_owned);
                SubmissionKind::ResolvePark {
                    turn_id,
                    approved,
                    approved_digest,
                    note,
                }
            }
            "abort_turn" => SubmissionKind::AbortTurn {
                turn_id: TurnId(
                    doc.field("turn_id")
                        .and_then(Json::as_u64_lenient)
                        .ok_or_else(|| String::from("missing `turn_id` in abort_turn"))?,
                ),
            },
            "fork_session" => SubmissionKind::ForkSession {
                from_event: EventId(
                    doc.field("from_event")
                        .and_then(Json::as_u64_lenient)
                        .ok_or_else(|| String::from("missing `from_event` in fork_session"))?,
                ),
            },
            other => return Err(format!("unknown Submission kind `{other}`")),
        };
        Ok(Submission {
            request_id,
            work_item_id,
            kind,
        })
    }

    /// Encodes a [`SubmissionReceipt`] as canonical JSON (`O(1)`).
    #[must_use]
    pub fn encode_receipt(r: &SubmissionReceipt) -> String {
        let mut out = String::with_capacity(96);
        out.push_str("{\"ok\":true,\"request_id\":");
        encode_u128_str(&mut out, r.request_id.0);
        let _ = write!(
            out,
            ",\"accepted_seq\":{},\"lane\":\"{}\"}}",
            r.accepted_seq,
            r.lane.as_str()
        );
        out
    }

    /// Decodes a [`SubmissionReceipt`] from JSON (`O(1)`).
    pub fn decode_receipt(raw: &str) -> Result<SubmissionReceipt, String> {
        let doc = Json::parse(raw)?;
        let request_id = RequestId(decode_u128_field(&doc, "request_id")?);
        let accepted_seq = doc
            .field("accepted_seq")
            .and_then(Json::as_u64_lenient)
            .ok_or_else(|| String::from("missing `accepted_seq`"))?;
        let lane = InboxLane::parse(
            doc.field("lane")
                .and_then(Json::as_str)
                .ok_or_else(|| String::from("missing `lane`"))?,
        )?;
        Ok(SubmissionReceipt {
            request_id,
            accepted_seq,
            lane,
        })
    }

    /// Encodes a [`SubmissionError`] as JSON (`O(|B|)`).
    #[must_use]
    pub fn encode_submission_error(err: &SubmissionError) -> String {
        let mut out = String::with_capacity(128);
        out.push_str("{\"ok\":false,\"error\":");
        match err {
            SubmissionError::QueueFull { lane, capacity } => {
                let _ = write!(
                    out,
                    "\"queue_full\",\"lane\":\"{}\",\"capacity\":{}}}",
                    lane.as_str(),
                    capacity
                );
            }
            SubmissionError::TurnInProgress { active_turn } => {
                let _ = write!(
                    out,
                    "\"turn_in_progress\",\"active_turn\":{}}}",
                    active_turn.0
                );
            }
            SubmissionError::NoActiveTurnForSteer => {
                out.push_str("\"no_active_turn_for_steer\"}");
            }
            SubmissionError::InvalidParkResolution { turn_id } => {
                let _ = write!(
                    out,
                    "\"invalid_park_resolution\",\"turn_id\":{}}}",
                    turn_id.0
                );
            }
            SubmissionError::EmptyPayload => {
                out.push_str("\"empty_payload\"}");
            }
            SubmissionError::Transport(msg) => {
                out.push_str("\"transport\",\"detail\":");
                push_json_escaped(&mut out, msg);
                out.push('}');
            }
        }
        out
    }

    /// Decodes a [`SubmissionError`] from JSON (`O(|B|)`).
    pub fn decode_submission_error(raw: &str) -> Result<SubmissionError, String> {
        let doc = Json::parse(raw)?;
        let code = doc
            .field("error")
            .and_then(Json::as_str)
            .unwrap_or("transport");
        match code {
            "queue_full" => Ok(SubmissionError::QueueFull {
                lane: InboxLane::parse(
                    doc.field("lane")
                        .and_then(Json::as_str)
                        .unwrap_or("immediate"),
                )?,
                capacity: doc
                    .field("capacity")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(0) as usize,
            }),
            "turn_in_progress" => Ok(SubmissionError::TurnInProgress {
                active_turn: TurnId(
                    doc.field("active_turn")
                        .and_then(Json::as_u64_lenient)
                        .unwrap_or(0),
                ),
            }),
            "no_active_turn_for_steer" => Ok(SubmissionError::NoActiveTurnForSteer),
            "invalid_park_resolution" => Ok(SubmissionError::InvalidParkResolution {
                turn_id: TurnId(
                    doc.field("turn_id")
                        .and_then(Json::as_u64_lenient)
                        .unwrap_or(0),
                ),
            }),
            "empty_payload" => Ok(SubmissionError::EmptyPayload),
            _ => Ok(SubmissionError::Transport(
                doc.field("detail")
                    .and_then(Json::as_str)
                    .unwrap_or(code)
                    .to_owned(),
            )),
        }
    }

    /// Encodes a [`SequencedEvent`] as canonical single-line JSON (`O(|B|)`).
    #[must_use]
    pub fn encode_sequenced_event(ev: &SequencedEvent) -> String {
        let mut out = String::with_capacity(256);
        let _ = write!(out, "{{\"seq\":{},\"work_item_id\":", ev.seq);
        encode_u128_str(&mut out, ev.work_item_id.0);
        match &ev.payload {
            SurfaceEvent::TurnStarted { turn_id } => {
                let _ = write!(out, ",\"type\":\"turn_started\",\"turn_id\":{}", turn_id.0);
            }
            SurfaceEvent::ReasoningDelta { turn_id, delta } => {
                let _ = write!(
                    out,
                    ",\"type\":\"reasoning_delta\",\"turn_id\":{},\"delta\":",
                    turn_id.0
                );
                push_json_escaped(&mut out, delta);
            }
            SurfaceEvent::TextDelta { turn_id, delta } => {
                let _ = write!(
                    out,
                    ",\"type\":\"text_delta\",\"turn_id\":{},\"delta\":",
                    turn_id.0
                );
                push_json_escaped(&mut out, delta);
            }
            SurfaceEvent::ToolProgress {
                tool_call_id,
                preview,
            } => {
                let _ = write!(
                    out,
                    ",\"type\":\"tool_progress\",\"tool_call_id\":{},\"preview\":",
                    tool_call_id.0
                );
                push_json_escaped(&mut out, preview);
            }
            SurfaceEvent::WorkflowProgress {
                turn_id,
                workflow,
                label,
                completed_steps,
                total_steps,
                steps,
            } => {
                let _ = write!(
                    out,
                    ",\"type\":\"workflow_progress\",\"turn_id\":{},\"workflow\":\"{}\",\"label\":",
                    turn_id.0,
                    workflow.as_str()
                );
                push_json_escaped(&mut out, label);
                let _ = write!(
                    out,
                    ",\"completed_steps\":{},\"total_steps\":{},\"steps\":[",
                    completed_steps, total_steps
                );
                for (i, s) in steps.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str("{\"label\":");
                    push_json_escaped(&mut out, &s.label);
                    let _ = write!(out, ",\"state\":\"{}\"}}", s.state.as_str());
                }
                out.push(']');
            }
            SurfaceEvent::EvidencePublished {
                turn_id,
                title,
                summary,
                artifact_ref,
            } => {
                let _ = write!(
                    out,
                    ",\"type\":\"evidence_published\",\"turn_id\":{},\"title\":",
                    turn_id.0
                );
                push_json_escaped(&mut out, title);
                out.push_str(",\"summary\":");
                push_json_escaped(&mut out, summary);
                if let Some(a) = artifact_ref {
                    out.push_str(",\"artifact_ref\":");
                    push_json_escaped(&mut out, a);
                }
            }
            SurfaceEvent::RuntimeTelemetry {
                turn_id,
                total_tokens,
                tokens_per_sec,
                kv_z1_pct,
                kv_z2_pct,
                kv_z3_pct,
                kv_total_pct,
            } => {
                let _ = write!(
                    out,
                    ",\"type\":\"runtime_telemetry\",\"turn_id\":{},\"total_tokens\":{},\"tokens_per_sec\":{},\"kv_z1_pct\":{},\"kv_z2_pct\":{},\"kv_z3_pct\":{},\"kv_total_pct\":{}",
                    turn_id.0,
                    total_tokens,
                    tokens_per_sec,
                    kv_z1_pct,
                    kv_z2_pct,
                    kv_z3_pct,
                    kv_total_pct
                );
            }
            SurfaceEvent::TurnParked {
                turn_id,
                reason_summary,
                prompt_digest,
            } => {
                let _ = write!(
                    out,
                    ",\"type\":\"turn_parked\",\"turn_id\":{},\"reason_summary\":",
                    turn_id.0
                );
                push_json_escaped(&mut out, reason_summary);
                if let Some(d) = prompt_digest {
                    out.push_str(",\"prompt_digest\":");
                    push_json_escaped(&mut out, &encode_hex_32(d));
                }
            }
            SurfaceEvent::TurnFinished { turn_id, status } => {
                let _ = write!(
                    out,
                    ",\"type\":\"turn_finished\",\"turn_id\":{},\"status\":\"{}\"",
                    turn_id.0,
                    turn_status_str(*status)
                );
            }
            SurfaceEvent::BackpressureNotice { dropped_or_lagged } => {
                let _ = write!(
                    out,
                    ",\"type\":\"backpressure_notice\",\"dropped_or_lagged\":{}",
                    dropped_or_lagged
                );
            }
        }
        out.push('}');
        out
    }

    /// Decodes a [`SequencedEvent`] from canonical JSON (`O(|B|)`).
    pub fn decode_sequenced_event(raw: &str) -> Result<SequencedEvent, String> {
        let doc = Json::parse(raw)?;
        decode_sequenced_event_obj(&doc)
    }

    fn decode_sequenced_event_obj(doc: &Json) -> Result<SequencedEvent, String> {
        let seq = doc
            .field("seq")
            .and_then(Json::as_u64_lenient)
            .ok_or_else(|| String::from("missing `seq`"))?;
        let work_item_id = WorkItemId(decode_u128_field(doc, "work_item_id")?);
        let ty = doc
            .field("type")
            .and_then(Json::as_str)
            .ok_or_else(|| String::from("missing `type`"))?;
        let turn_id = || {
            doc.field("turn_id")
                .and_then(Json::as_u64_lenient)
                .map(TurnId)
                .ok_or_else(|| format!("missing `turn_id` on `{ty}`"))
        };
        let payload = match ty {
            "turn_started" => SurfaceEvent::TurnStarted {
                turn_id: turn_id()?,
            },
            "reasoning_delta" => SurfaceEvent::ReasoningDelta {
                turn_id: turn_id()?,
                delta: doc
                    .field("delta")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
            },
            "text_delta" => SurfaceEvent::TextDelta {
                turn_id: turn_id()?,
                delta: doc
                    .field("delta")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
            },
            "tool_progress" => SurfaceEvent::ToolProgress {
                tool_call_id: ToolCallId(
                    doc.field("tool_call_id")
                        .and_then(Json::as_u64_lenient)
                        .unwrap_or(0),
                ),
                preview: doc
                    .field("preview")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
            },
            "workflow_progress" => {
                let wf_raw = doc
                    .field("workflow")
                    .and_then(Json::as_str)
                    .unwrap_or("generalist");
                let wf = WorkflowKind::parse(wf_raw)
                    .ok_or_else(|| format!("unknown workflow `{wf_raw}`"))?;
                let steps = doc
                    .field("steps")
                    .and_then(Json::as_array)
                    .map(|arr| {
                        let mut out = Vec::with_capacity(arr.len());
                        for item in arr {
                            let label = item
                                .field("label")
                                .and_then(Json::as_str)
                                .unwrap_or("")
                                .to_owned();
                            let state = WorkflowStepState::parse(
                                item.field("state")
                                    .and_then(Json::as_str)
                                    .unwrap_or("queued"),
                            )?;
                            out.push(WorkflowStepSnapshot { label, state });
                        }
                        Ok::<Vec<WorkflowStepSnapshot>, String>(out)
                    })
                    .transpose()?
                    .unwrap_or_default();
                SurfaceEvent::WorkflowProgress {
                    turn_id: turn_id()?,
                    workflow: wf,
                    label: doc
                        .field("label")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    completed_steps: doc
                        .field("completed_steps")
                        .and_then(Json::as_u64_lenient)
                        .unwrap_or(0) as u8,
                    total_steps: doc
                        .field("total_steps")
                        .and_then(Json::as_u64_lenient)
                        .unwrap_or(0) as u8,
                    steps,
                }
            }
            "evidence_published" => SurfaceEvent::EvidencePublished {
                turn_id: turn_id()?,
                title: doc
                    .field("title")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
                summary: doc
                    .field("summary")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
                artifact_ref: doc
                    .field("artifact_ref")
                    .and_then(Json::as_str)
                    .map(str::to_owned),
            },
            "runtime_telemetry" => SurfaceEvent::RuntimeTelemetry {
                turn_id: turn_id()?,
                total_tokens: doc
                    .field("total_tokens")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(0),
                tokens_per_sec: doc
                    .field("tokens_per_sec")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(0) as u32,
                kv_z1_pct: doc
                    .field("kv_z1_pct")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(0) as u8,
                kv_z2_pct: doc
                    .field("kv_z2_pct")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(0) as u8,
                kv_z3_pct: doc
                    .field("kv_z3_pct")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(0) as u8,
                kv_total_pct: doc
                    .field("kv_total_pct")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(0) as u8,
            },
            "turn_parked" => {
                let prompt_digest = match doc.field("prompt_digest").and_then(Json::as_str) {
                    Some(h) if !h.is_empty() => Some(decode_hex_32(h)?),
                    _ => None,
                };
                SurfaceEvent::TurnParked {
                    turn_id: turn_id()?,
                    reason_summary: doc
                        .field("reason_summary")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    prompt_digest,
                }
            }
            "turn_finished" => SurfaceEvent::TurnFinished {
                turn_id: turn_id()?,
                status: parse_turn_status(
                    doc.field("status")
                        .and_then(Json::as_str)
                        .unwrap_or("sealed"),
                )?,
            },
            "backpressure_notice" => SurfaceEvent::BackpressureNotice {
                dropped_or_lagged: doc
                    .field("dropped_or_lagged")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(0),
            },
            other => return Err(format!("unknown SurfaceEvent type `{other}`")),
        };
        Ok(SequencedEvent {
            seq,
            work_item_id,
            payload,
        })
    }

    /// Formats a [`SequencedEvent`] as an RFC 8895 Server-Sent Events frame (`O(|B|)`).
    #[must_use]
    pub fn encode_sse_frame(ev: &SequencedEvent) -> String {
        let json = encode_sequenced_event(ev);
        let mut out = String::with_capacity(json.len() + 40);
        let _ = writeln!(out, "id: {}", ev.seq);
        out.push_str("event: surface\ndata: ");
        out.push_str(&json);
        out.push_str("\n\n");
        out
    }

    /// Encodes a [`DeltaBatch`] as canonical JSON (`O(|B|)`).
    #[must_use]
    pub fn encode_delta_batch(batch: &DeltaBatch) -> String {
        let mut out = String::with_capacity(256);
        match batch {
            DeltaBatch::Events { events, head_seq } => {
                let _ = write!(
                    out,
                    "{{\"mode\":\"events\",\"head_seq\":{head_seq},\"events\":["
                );
                for (i, ev) in events.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&encode_sequenced_event(ev));
                }
                out.push_str("]}");
            }
            DeltaBatch::SnapshotRequired {
                earliest_retained_seq,
                head_seq,
            } => {
                let _ = write!(
                    out,
                    "{{\"mode\":\"snapshot_required\",\"earliest_retained_seq\":{earliest_retained_seq},\"head_seq\":{head_seq}}}"
                );
            }
        }
        out
    }

    /// Decodes a [`DeltaBatch`] from canonical JSON (`O(|B|)`).
    pub fn decode_delta_batch(raw: &str) -> Result<DeltaBatch, String> {
        let doc = Json::parse(raw)?;
        let mode = doc
            .field("mode")
            .and_then(Json::as_str)
            .ok_or_else(|| String::from("missing `mode` in DeltaBatch"))?;
        let head_seq = doc
            .field("head_seq")
            .and_then(Json::as_u64_lenient)
            .unwrap_or(0);
        match mode {
            "events" => {
                let arr = doc
                    .field("events")
                    .and_then(Json::as_array)
                    .ok_or_else(|| String::from("missing `events` array"))?;
                let mut events = Vec::with_capacity(arr.len());
                for item in arr {
                    events.push(decode_sequenced_event_obj(item)?);
                }
                Ok(DeltaBatch::Events { events, head_seq })
            }
            "snapshot_required" => Ok(DeltaBatch::SnapshotRequired {
                earliest_retained_seq: doc
                    .field("earliest_retained_seq")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(0),
                head_seq,
            }),
            other => Err(format!("unknown DeltaBatch mode `{other}`")),
        }
    }

    /// Encodes a [`SurfaceSnapshot`] (visible `Surface` branch records) to JSON (`O(|B|)`).
    #[must_use]
    pub fn encode_snapshot(snap: &SurfaceSnapshot) -> String {
        let mut out = String::with_capacity(256 + snap.visible_records.len() * 128);
        let _ = write!(
            out,
            "{{\"snapshot_seq\":{},\"work_item_id\":",
            snap.snapshot_seq
        );
        encode_u128_str(&mut out, snap.work_item_id.0);
        let _ = write!(
            out,
            ",\"turn_status\":\"{}\",\"active_head\":",
            turn_status_str(snap.turn_status)
        );
        match snap.active_head {
            Some(id) => {
                let _ = write!(out, "{}", id.0);
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"visible_records\":[");
        let mut first = true;
        for rec in &snap.visible_records {
            if let Some(encoded) = encode_surface_record(rec) {
                if !first {
                    out.push(',');
                }
                first = false;
                out.push_str(&encoded);
            }
        }
        out.push_str("]}");
        out
    }

    fn encode_surface_record(rec: &SessionEventRecord) -> Option<String> {
        let mut out = String::with_capacity(160);
        let _ = write!(out, "{{\"id\":{},\"seq\":{}", rec.id.0, rec.seq);
        if let Some(p) = rec.parent_id {
            let _ = write!(out, ",\"parent_id\":{}", p.0);
        }
        if let Some(t) = rec.turn_id {
            let _ = write!(out, ",\"turn_id\":{}", t.0);
        }
        match &rec.kind {
            SessionEvent::UserMessage { content } => {
                out.push_str(",\"kind\":\"user_message\",\"content\":");
                push_json_escaped(&mut out, content);
            }
            SessionEvent::SteerInjected {
                request_id,
                content,
            } => {
                out.push_str(",\"kind\":\"steer_injected\",\"request_id\":");
                encode_u128_str(&mut out, request_id.0);
                out.push_str(",\"content\":");
                push_json_escaped(&mut out, content);
            }
            SessionEvent::AssistantMessage {
                visible_text,
                reasoning_content,
                interrupted,
            } => {
                out.push_str(",\"kind\":\"assistant_message\",\"visible_text\":");
                push_json_escaped(&mut out, visible_text);
                if let Some(r) = reasoning_content {
                    out.push_str(",\"reasoning_content\":");
                    push_json_escaped(&mut out, r);
                }
                let _ = write!(out, ",\"interrupted\":{interrupted}");
            }
            SessionEvent::ToolCallProposed {
                tool_call_id,
                tool_name,
                concrete_args_json,
            } => {
                let _ = write!(
                    out,
                    ",\"kind\":\"tool_call_proposed\",\"tool_call_id\":{},\"tool_name\":",
                    tool_call_id.0
                );
                push_json_escaped(&mut out, tool_name);
                out.push_str(",\"concrete_args_json\":");
                push_json_escaped(&mut out, concrete_args_json);
            }
            SessionEvent::ToolCallSettled {
                tool_call_id,
                inline_preview,
                handle_ref,
                is_error,
            } => {
                let _ = write!(
                    out,
                    ",\"kind\":\"tool_call_settled\",\"tool_call_id\":{},\"inline_preview\":",
                    tool_call_id.0
                );
                push_json_escaped(&mut out, inline_preview);
                if let Some(h) = handle_ref {
                    out.push_str(",\"handle_ref\":");
                    push_json_escaped(&mut out, h);
                }
                let _ = write!(out, ",\"is_error\":{is_error}");
            }
            SessionEvent::CompactionSummary {
                summary_text,
                covered_through_event,
            } => {
                out.push_str(",\"kind\":\"compaction_summary\",\"summary_text\":");
                push_json_escaped(&mut out, summary_text);
                let _ = write!(
                    out,
                    ",\"covered_through_event\":{}",
                    covered_through_event.0
                );
            }
            _ => return None,
        }
        out.push('}');
        Some(out)
    }

    /// Decodes a [`SurfaceSnapshot`] from canonical JSON (`O(|B|)`).
    pub fn decode_snapshot(raw: &str) -> Result<SurfaceSnapshot, String> {
        let doc = Json::parse(raw)?;
        let snapshot_seq = doc
            .field("snapshot_seq")
            .and_then(Json::as_u64_lenient)
            .unwrap_or(0);
        let work_item_id = WorkItemId(decode_u128_field(&doc, "work_item_id")?);
        let turn_status = parse_turn_status(
            doc.field("turn_status")
                .and_then(Json::as_str)
                .unwrap_or("idle"),
        )?;
        let active_head = doc
            .field("active_head")
            .and_then(Json::as_u64_lenient)
            .map(EventId);
        let mut visible_records = Vec::new();
        if let Some(arr) = doc.field("visible_records").and_then(Json::as_array) {
            for item in arr {
                visible_records.push(decode_surface_record(item)?);
            }
        }
        Ok(SurfaceSnapshot {
            snapshot_seq,
            work_item_id,
            turn_status,
            active_head,
            visible_records,
        })
    }

    fn decode_surface_record(item: &Json) -> Result<SessionEventRecord, String> {
        let id = EventId(
            item.field("id")
                .and_then(Json::as_u64_lenient)
                .ok_or_else(|| String::from("missing `id` in surface record"))?,
        );
        let seq = item
            .field("seq")
            .and_then(Json::as_u64_lenient)
            .unwrap_or(0);
        let parent_id = item
            .field("parent_id")
            .and_then(Json::as_u64_lenient)
            .map(EventId);
        let turn_id = item
            .field("turn_id")
            .and_then(Json::as_u64_lenient)
            .map(TurnId);
        let kind_tag = item
            .field("kind")
            .and_then(Json::as_str)
            .ok_or_else(|| String::from("missing `kind` in surface record"))?;
        let kind = match kind_tag {
            "user_message" => SessionEvent::UserMessage {
                content: item
                    .field("content")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
            },
            "steer_injected" => SessionEvent::SteerInjected {
                request_id: RequestId(decode_u128_field(item, "request_id")?),
                content: item
                    .field("content")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
            },
            "assistant_message" => SessionEvent::AssistantMessage {
                visible_text: item
                    .field("visible_text")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
                reasoning_content: item
                    .field("reasoning_content")
                    .and_then(Json::as_str)
                    .map(str::to_owned),
                interrupted: item
                    .field("interrupted")
                    .and_then(Json::as_bool)
                    .unwrap_or(false),
            },
            "tool_call_proposed" => SessionEvent::ToolCallProposed {
                tool_call_id: ToolCallId(
                    item.field("tool_call_id")
                        .and_then(Json::as_u64_lenient)
                        .unwrap_or(0),
                ),
                tool_name: item
                    .field("tool_name")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
                concrete_args_json: item
                    .field("concrete_args_json")
                    .and_then(Json::as_str)
                    .unwrap_or("{}")
                    .to_owned(),
            },
            "tool_call_settled" => SessionEvent::ToolCallSettled {
                tool_call_id: ToolCallId(
                    item.field("tool_call_id")
                        .and_then(Json::as_u64_lenient)
                        .unwrap_or(0),
                ),
                inline_preview: item
                    .field("inline_preview")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
                handle_ref: item
                    .field("handle_ref")
                    .and_then(Json::as_str)
                    .map(str::to_owned),
                is_error: item
                    .field("is_error")
                    .and_then(Json::as_bool)
                    .unwrap_or(false),
            },
            "compaction_summary" => SessionEvent::CompactionSummary {
                summary_text: item
                    .field("summary_text")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
                covered_through_event: EventId(
                    item.field("covered_through_event")
                        .and_then(Json::as_u64_lenient)
                        .unwrap_or(0),
                ),
            },
            other => return Err(format!("unknown surface record kind `{other}`")),
        };
        let _ = CompositeEntryId {
            turn_seq: 0,
            step_seq: 0,
            attempt_seq: 0,
            slot: 0,
        };
        Ok(SessionEventRecord {
            id,
            parent_id,
            seq,
            turn_id,
            step_id: None,
            composite_id: None,
            visibility: EventVisibility::Surface,
            kind,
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
                kind: SubmissionKind::new_turn("start"),
            })
            .unwrap();
        assert_eq!(r1.lane, InboxLane::ImmediateTurn);

        // Duplicate request_id returns cached receipt idempotently.
        assert_eq!(
            q.submit(Submission {
                request_id: RequestId(2),
                work_item_id: wid,
                kind: SubmissionKind::new_turn("start"),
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
                kind: SubmissionKind::new_turn("conflict"),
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

    #[test]
    fn wire_codec_round_trips_submissions_events_batches_and_snapshots() {
        let digest = [0x5au8; 32];
        let sub = Submission {
            request_id: RequestId(9001),
            work_item_id: WorkItemId(42),
            kind: SubmissionKind::ResolvePark {
                turn_id: TurnId(7),
                approved: true,
                approved_digest: Some(digest),
                note: Some(String::from("verified diff")),
            },
        };
        let sub_json = wire::encode_submission(&sub);
        assert_eq!(wire::decode_submission(&sub_json).unwrap(), sub);

        let wf_sub = Submission {
            request_id: RequestId(9002),
            work_item_id: WorkItemId(42),
            kind: SubmissionKind::NewTurn {
                text: String::from("audit scheduler"),
                workflow: Some(WorkflowKind::Engineering),
            },
        };
        assert_eq!(
            wire::decode_submission(&wire::encode_submission(&wf_sub)).unwrap(),
            wf_sub
        );

        let ev = SequencedEvent {
            seq: 12,
            work_item_id: WorkItemId(42),
            payload: SurfaceEvent::WorkflowProgress {
                turn_id: TurnId(3),
                workflow: WorkflowKind::Research,
                label: String::from("analyze_scheduler_path"),
                completed_steps: 2,
                total_steps: 4,
                steps: vec![
                    WorkflowStepSnapshot {
                        label: String::from("Plan"),
                        state: WorkflowStepState::Done,
                    },
                    WorkflowStepSnapshot {
                        label: String::from("Analyze"),
                        state: WorkflowStepState::Done,
                    },
                    WorkflowStepSnapshot {
                        label: String::from("Optimize"),
                        state: WorkflowStepState::Active,
                    },
                    WorkflowStepSnapshot {
                        label: String::from("Validate"),
                        state: WorkflowStepState::Queued,
                    },
                ],
            },
        };
        let batch = DeltaBatch::Events {
            events: vec![ev.clone()],
            head_seq: 12,
        };
        assert_eq!(
            wire::decode_delta_batch(&wire::encode_delta_batch(&batch)).unwrap(),
            batch
        );
        let sse = wire::encode_sse_frame(&ev);
        assert!(sse.starts_with("id: 12\nevent: surface\ndata: "));

        let snap = SurfaceSnapshot {
            snapshot_seq: 12,
            work_item_id: WorkItemId(42),
            turn_status: TurnStatus::Parked,
            active_head: Some(EventId(2)),
            visible_records: vec![SessionEventRecord {
                id: EventId(2),
                parent_id: Some(EventId(1)),
                seq: 1,
                turn_id: Some(TurnId(3)),
                step_id: None,
                composite_id: None,
                visibility: EventVisibility::Surface,
                kind: SessionEvent::UserMessage {
                    content: String::from("investigate scheduler"),
                },
            }],
        };
        assert_eq!(
            wire::decode_snapshot(&wire::encode_snapshot(&snap)).unwrap(),
            snap
        );
    }
}
