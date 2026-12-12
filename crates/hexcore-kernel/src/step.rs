//! Canonical nine-phase Sans-I/O Step state machine and deterministic replay (`#7`).
//!
//! `step(&mut CoreState, CoreInput) -> Result<StepOutcome, StepError>` is a pure,
//! synchronous transition function with zero ambient I/O.
//!
//! Time complexity: `O(H + K + B)` per complete Step, `O(1)` amortized per delta.
//! Space complexity: `O(D + W + B)` active state; step buffers clear on Phase 9 seal.

use alloc::collections::{BTreeSet, VecDeque};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::json::json_quote;
use crate::lease::{
    ActiveLeaseProof, DedupIndex, DedupReceipt, LeaseClaim, LeaseError, LeaseGuard, LeaseState,
    ParkReason, ParkedToolSpec, ParkedTurnCheckpoint,
};
use crate::ledger::{
    AttemptId, CompositeEntryId, EventId, HookDirection, LedgerError, RequestId, SessionEvent,
    SessionEventRecord, SessionLedger, StepId, ToolCallId, TurnId, TurnStatus, WorkItemId,
    WorkerId,
};

/// Ordered phases of a single discrete `Step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepPhase {
    Phase1DeduplicateFence,
    Phase2AuditTokenPressure,
    Phase3DeriveStratifiedContext,
    Phase4ForwardPreModelHooks,
    Phase5StreamDualChannelInference,
    Phase6GateConcreteArgs,
    Phase7ParkOrDispatchSandboxed,
    Phase8SplitOutputAndAfterHooks,
    Phase9VerifySealReclaim,
}

/// High-level execution outcome returned from `step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepStatus {
    AwaitingEffect,
    StepCompletedContinueTurn,
    TurnParked,
    TurnCompleted,
    Aborted,
}

/// Provider-anchored token usage and shadow-priced unmeasured deltas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenBudgetSnapshot {
    pub usable_input_tokens: u64,
    pub pressure_tokens: u64,
    pub shadow_delta_tokens: u64,
}

/// Resolved concrete runtime-value intervention verdict (`Deny > Confirm > Guide > Transform > Proceed`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InterventionVerdict {
    Proceed,
    Transform { patched_args_json: String },
    Guide { feedback: String },
    Confirm { prompt_digest: [u8; 32] },
    Deny { reason: String },
}

/// Synchronous external inputs driving `CoreState` through the nine phases.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreInput {
    Submit {
        request_id: RequestId,
        turn_id: TurnId,
        text: String,
    },
    ResumeParked {
        turn_id: TurnId,
        approved: bool,
        note: Option<String>,
        epoch: u64,
        approved_digest: Option<[u8; 32]>,
        now_ms: u64,
    },
    LeaseReady {
        epoch: u64,
        budget: TokenBudgetSnapshot,
    },
    CompactionSettled {
        compacted_summary_event: Option<EventId>,
    },
    ContextProjected {
        zone1_prefix_hash: u64,
        zone2_tail_seq: u64,
    },
    PreModelCleared,
    PreModelDenied {
        hook_name: String,
        reason: String,
    },
    ModelDelta {
        attempt_id: AttemptId,
        reasoning_delta: Option<String>,
        visible_delta: Option<String>,
    },
    ModelStreamFinished {
        attempt_id: AttemptId,
        proposed_tools: Vec<(ToolCallId, String, String)>,
    },
    ModelStreamFault {
        attempt_id: AttemptId,
        reason_code: u16,
        detail: String,
    },
    UserAbort,
    InterventionResolved {
        tool_call_id: ToolCallId,
        verdict: InterventionVerdict,
    },
    PreExecClaimPersisted {
        tool_call_id: ToolCallId,
    },
    ToolResult {
        tool_call_id: ToolCallId,
        inline_preview: String,
        handle_ref: Option<String>,
        requires_offload: bool,
        is_error: bool,
    },
    AfterHooksSettled,
    InboxChecked {
        steer: Option<(RequestId, String)>,
        completion_verified: bool,
    },
}

/// Declarative effects emitted by `hexcore-kernel` for the outer runtime driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EffectCommand {
    VerifyLeaseAndDedup {
        request_id: RequestId,
    },
    ScheduleAsyncCompaction,
    RunSyncCompactionOrRollover,
    ProjectStratifiedContext,
    RunBeforeModelHooks,
    StreamModel,
    EmitSurfaceDelta {
        visible: String,
        reasoning: Option<String>,
    },
    EvaluateIntervention {
        tool_call_id: ToolCallId,
        concrete_args_json: String,
    },
    PersistPreExecClaim {
        tool_call_id: ToolCallId,
    },
    PersistParkedAndReleaseWorker {
        turn_id: TurnId,
    },
    DispatchSandboxedTool {
        tool_call_id: ToolCallId,
        args_json: String,
    },
    OffloadToArenaOrSpill {
        tool_call_id: ToolCallId,
    },
    RunAfterToolHooksReverse {
        tool_call_id: ToolCallId,
    },
    RecordToolSettled {
        tool_call_id: ToolCallId,
    },
    CommitSeal {
        step_id: StepId,
        seal_turn: bool,
    },
    ResetStepArena,
    ReleaseOrDowngradeLease,
}

/// Result returned by a single `step` transition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepOutcome {
    pub next_phase: StepPhase,
    pub status: StepStatus,
    pub effects: Vec<EffectCommand>,
    pub duplicate_receipt: Option<DedupReceipt>,
}

/// Deterministic kernel transition errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepError {
    InvalidPhaseInput {
        expected: StepPhase,
        received: &'static str,
    },
    TurnNotAcceptingSubmission(TurnStatus),
    BudgetHardClampExceeded,
    Zone1PrefixMutated {
        expected: u64,
        actual: u64,
    },
    PrefixRegression {
        expected_min_seq: u64,
        actual_seq: u64,
    },
    PreModelHookDenied {
        hook_name: String,
    },
    AmbiguousToolClaim(ToolCallId),
    MissingActiveLease,
    ToolIdMismatch {
        expected: ToolCallId,
        actual: ToolCallId,
    },
    ConfirmDigestMismatch {
        turn_id: TurnId,
    },
    ParkedCheckpointExpired {
        turn_id: TurnId,
        expires_at_ms: u64,
        now_ms: u64,
    },
    Lease(LeaseError),
    Ledger(LedgerError),
}

impl From<LeaseError> for StepError {
    fn from(err: LeaseError) -> Self {
        Self::Lease(err)
    }
}

impl From<LedgerError> for StepError {
    fn from(err: LedgerError) -> Self {
        Self::Ledger(err)
    }
}

/// Replay failure wrapping ledger validation or step errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplayError {
    Ledger(LedgerError),
    Step(StepError),
}

impl From<LedgerError> for ReplayError {
    fn from(err: LedgerError) -> Self {
        Self::Ledger(err)
    }
}

impl From<StepError> for ReplayError {
    fn from(err: StepError) -> Self {
        Self::Step(err)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PendingSubmission {
    NewTurn {
        request_id: RequestId,
        turn_id: TurnId,
        text: String,
    },
    ResumeParked {
        turn_id: TurnId,
        approved: bool,
        note: Option<String>,
        expected_epoch: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct QueuedToolCall {
    tool_call_id: ToolCallId,
    tool_name: String,
    args_json: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingToolDispatch {
    tool_call_id: ToolCallId,
    tool_name: String,
    args_json: String,
    park_reason: Option<ParkReason>,
}

/// Complete Sans-I/O kernel state for one `WorkItem`.
pub struct CoreState {
    pub work_item_id: WorkItemId,
    pub phase: StepPhase,
    pub turn_status: TurnStatus,
    pub active_turn: Option<TurnId>,
    pub active_step: Option<StepId>,
    pub current_turn_seq: u32,
    pub current_step_seq: u32,
    pub current_attempt_seq: u16,
    pub ledger: SessionLedger,
    pub dedup: DedupIndex,
    pub lease: LeaseState,
    pub parked_checkpoint: Option<ParkedTurnCheckpoint>,
    pub next_park_expires_at_ms: Option<u64>,
    pub zone1_prefix_hash: Option<u64>,
    pub last_zone2_tail_seq: Option<u64>,
    lease_guard: Option<LeaseGuard<fn(LeaseClaim)>>,
    pending_submission: Option<PendingSubmission>,
    hard_clamp_pending: bool,
    attempt_reasoning: String,
    attempt_visible: String,
    queued_tools: VecDeque<QueuedToolCall>,
    active_tool: Option<PendingToolDispatch>,
    guide_feedback: Vec<String>,
    next_step_id: u64,
    replay_settled_tools: BTreeSet<ToolCallId>,
    replay_settled_attempts: BTreeSet<AttemptId>,
    replay_active: bool,
}

impl CoreState {
    /// Initializes a fresh `CoreState` at `Phase1DeduplicateFence`.
    #[must_use]
    pub fn new(work_item_id: WorkItemId, dedup_capacity: usize) -> Self {
        Self {
            work_item_id,
            phase: StepPhase::Phase1DeduplicateFence,
            turn_status: TurnStatus::Idle,
            active_turn: None,
            active_step: None,
            current_turn_seq: 0,
            current_step_seq: 0,
            current_attempt_seq: 0,
            ledger: SessionLedger::new(work_item_id),
            dedup: DedupIndex::new(dedup_capacity),
            lease: LeaseState::new(work_item_id),
            parked_checkpoint: None,
            next_park_expires_at_ms: None,
            zone1_prefix_hash: None,
            last_zone2_tail_seq: None,
            lease_guard: None,
            pending_submission: None,
            hard_clamp_pending: false,
            attempt_reasoning: String::new(),
            attempt_visible: String::new(),
            queued_tools: VecDeque::new(),
            active_tool: None,
            guide_feedback: Vec::new(),
            next_step_id: 1,
            replay_settled_tools: BTreeSet::new(),
            replay_settled_attempts: BTreeSet::new(),
            replay_active: false,
        }
    }

    /// Returns `true` when an active `LeaseGuard` holding `ActiveLeaseProof` is bound.
    #[must_use]
    pub fn has_active_lease(&self) -> bool {
        self.lease_guard.is_some()
    }

    /// Appends a lease-fenced `CompactionSummary` and `CompactionCommitted` pair onto the active branch
    /// when `EffectCommand::RunSyncCompactionOrRollover` or async compaction fires (`O(1)`).
    pub fn append_compaction_rollover(
        &mut self,
        covered_through_event: EventId,
        summary_text: String,
        pressure_tokens: u64,
    ) -> Result<EventId, StepError> {
        let active_turn = self.active_turn;
        let active_step = self.active_step;
        let summary_event_id = self.append_event(
            active_turn,
            active_step,
            None,
            SessionEvent::CompactionSummary {
                summary_text,
                covered_through_event,
            },
        )?;
        self.append_event(
            active_turn,
            active_step,
            None,
            SessionEvent::CompactionCommitted {
                covered_through_event,
                summary_event_id,
                pressure_tokens,
            },
        )?;
        Ok(summary_event_id)
    }

    fn require_proof(&self) -> Result<&ActiveLeaseProof, StepError> {
        self.lease_guard
            .as_ref()
            .map(LeaseGuard::proof)
            .ok_or(StepError::MissingActiveLease)
    }

    fn append_event(
        &mut self,
        turn_id: Option<TurnId>,
        step_id: Option<StepId>,
        composite_id: Option<CompositeEntryId>,
        kind: SessionEvent,
    ) -> Result<EventId, StepError> {
        let visibility = kind.expected_visibility();
        let id = self.ledger.next_event_id();
        let parent_id = self.ledger.active_head;
        let seq = self.ledger.len() as u64;
        let record = SessionEventRecord {
            id,
            parent_id,
            seq,
            turn_id,
            step_id,
            composite_id,
            visibility,
            kind,
        };
        let guard = self
            .lease_guard
            .as_ref()
            .ok_or(StepError::MissingActiveLease)?;
        self.ledger.append_with_proof(record, guard.proof())?;
        Ok(id)
    }

    fn ensure_root_header(&mut self) -> Result<(), StepError> {
        if self.ledger.is_empty() {
            let work_item_id = self.work_item_id;
            self.append_event(
                None,
                None,
                None,
                SessionEvent::SessionHeader {
                    work_item_id,
                    schema_version: 1,
                },
            )?;
        }
        Ok(())
    }

    fn clear_step_ephemeral_buffers(&mut self) {
        self.attempt_reasoning.clear();
        self.attempt_visible.clear();
        self.queued_tools.clear();
        self.active_tool = None;
        self.guide_feedback.clear();
        self.hard_clamp_pending = false;
    }

    fn alloc_step_id(&mut self) -> StepId {
        let id = StepId(self.next_step_id);
        self.next_step_id = self.next_step_id.saturating_add(1);
        id
    }
}

/// Executes one deterministic Sans-I/O state transition across the nine Step phases.
pub fn step(state: &mut CoreState, input: CoreInput) -> Result<StepOutcome, StepError> {
    if matches!(input, CoreInput::UserAbort) && state.phase != StepPhase::Phase1DeduplicateFence {
        return handle_user_abort(state);
    }

    match (state.phase, input) {
        (
            StepPhase::Phase1DeduplicateFence,
            CoreInput::Submit {
                request_id,
                turn_id,
                text,
            },
        ) => handle_phase1_submit(state, request_id, turn_id, text),
        (
            StepPhase::Phase1DeduplicateFence,
            CoreInput::ResumeParked {
                turn_id,
                approved,
                note,
                epoch,
                approved_digest,
                now_ms,
            },
        ) => handle_phase1_resume(
            state,
            turn_id,
            approved,
            note,
            epoch,
            approved_digest,
            now_ms,
        ),
        (StepPhase::Phase2AuditTokenPressure, CoreInput::LeaseReady { epoch, budget }) => {
            handle_phase2_lease_and_budget(state, epoch, budget)
        }
        (
            StepPhase::Phase3DeriveStratifiedContext,
            CoreInput::CompactionSettled {
                compacted_summary_event,
            },
        ) => handle_phase3_compaction_settled(state, compacted_summary_event),
        (
            StepPhase::Phase3DeriveStratifiedContext,
            CoreInput::ContextProjected {
                zone1_prefix_hash,
                zone2_tail_seq,
            },
        ) => handle_phase3_context_projected(state, zone1_prefix_hash, zone2_tail_seq),
        (StepPhase::Phase4ForwardPreModelHooks, CoreInput::PreModelCleared) => {
            handle_phase4_cleared(state)
        }
        (
            StepPhase::Phase4ForwardPreModelHooks,
            CoreInput::PreModelDenied { hook_name, reason },
        ) => handle_phase4_denied(state, hook_name, reason),
        (
            StepPhase::Phase5StreamDualChannelInference,
            CoreInput::ModelDelta {
                attempt_id: _,
                reasoning_delta,
                visible_delta,
            },
        ) => handle_phase5_delta(state, reasoning_delta, visible_delta),
        (
            StepPhase::Phase5StreamDualChannelInference,
            CoreInput::ModelStreamFault {
                attempt_id,
                reason_code,
                detail,
            },
        ) => handle_phase5_fault(state, attempt_id, reason_code, detail),
        (
            StepPhase::Phase5StreamDualChannelInference,
            CoreInput::ModelStreamFinished {
                attempt_id,
                proposed_tools,
            },
        ) => handle_phase5_finished(state, attempt_id, proposed_tools),
        (
            StepPhase::Phase6GateConcreteArgs,
            CoreInput::InterventionResolved {
                tool_call_id,
                verdict,
            },
        ) => handle_phase6_intervention(state, tool_call_id, verdict),
        (
            StepPhase::Phase7ParkOrDispatchSandboxed,
            CoreInput::PreExecClaimPersisted { tool_call_id },
        ) => handle_phase7_claim_persisted(state, tool_call_id),
        (
            StepPhase::Phase8SplitOutputAndAfterHooks,
            CoreInput::ToolResult {
                tool_call_id,
                inline_preview,
                handle_ref,
                requires_offload,
                is_error,
            },
        ) => handle_phase8_tool_result(
            state,
            tool_call_id,
            inline_preview,
            handle_ref,
            requires_offload,
            is_error,
        ),
        (StepPhase::Phase9VerifySealReclaim, CoreInput::AfterHooksSettled) => Ok(StepOutcome {
            next_phase: StepPhase::Phase9VerifySealReclaim,
            status: StepStatus::AwaitingEffect,
            effects: Vec::new(),
            duplicate_receipt: None,
        }),
        (
            StepPhase::Phase9VerifySealReclaim,
            CoreInput::InboxChecked {
                steer,
                completion_verified,
            },
        ) => handle_phase9_inbox_checked(state, steer, completion_verified),
        (expected, other) => Err(StepError::InvalidPhaseInput {
            expected,
            received: input_variant_name(&other),
        }),
    }
}

fn handle_phase1_submit(
    state: &mut CoreState,
    request_id: RequestId,
    turn_id: TurnId,
    text: String,
) -> Result<StepOutcome, StepError> {
    if let Some(receipt) = state.dedup.lookup(request_id) {
        return Ok(StepOutcome {
            next_phase: state.phase,
            status: StepStatus::TurnCompleted,
            effects: Vec::new(),
            duplicate_receipt: Some(receipt),
        });
    }

    if !matches!(
        state.turn_status,
        TurnStatus::Idle | TurnStatus::Sealed | TurnStatus::Interrupted
    ) {
        return Err(StepError::TurnNotAcceptingSubmission(state.turn_status));
    }

    state.clear_step_ephemeral_buffers();
    state.turn_status = TurnStatus::Active;
    state.active_turn = Some(turn_id);
    state.current_turn_seq = state.current_turn_seq.saturating_add(1);
    state.current_step_seq = 1;
    state.current_attempt_seq = 1;
    state.active_step = Some(state.alloc_step_id());
    state.pending_submission = Some(PendingSubmission::NewTurn {
        request_id,
        turn_id,
        text,
    });
    state.phase = StepPhase::Phase2AuditTokenPressure;

    Ok(StepOutcome {
        next_phase: state.phase,
        status: StepStatus::AwaitingEffect,
        effects: vec![EffectCommand::VerifyLeaseAndDedup { request_id }],
        duplicate_receipt: None,
    })
}

fn handle_phase1_resume(
    state: &mut CoreState,
    turn_id: TurnId,
    approved: bool,
    note: Option<String>,
    epoch: u64,
    approved_digest: Option<[u8; 32]>,
    now_ms: u64,
) -> Result<StepOutcome, StepError> {
    if state.turn_status != TurnStatus::Parked {
        return Err(StepError::TurnNotAcceptingSubmission(state.turn_status));
    }
    let Some(cp) = state.parked_checkpoint.as_ref() else {
        return Err(StepError::TurnNotAcceptingSubmission(state.turn_status));
    };
    if cp.turn_id != turn_id || cp.checkpoint_epoch != epoch {
        return Err(StepError::Lease(LeaseError::StaleFenceEpoch {
            expected: cp.checkpoint_epoch,
            actual: epoch,
        }));
    }
    if approved {
        if let Some(expires_at_ms) = cp.expires_at_ms
            && now_ms > expires_at_ms
        {
            return Err(StepError::ParkedCheckpointExpired {
                turn_id,
                expires_at_ms,
                now_ms,
            });
        }
        if let ParkReason::HumanConfirm { prompt_digest, .. } = &cp.reason
            && approved_digest != Some(*prompt_digest)
        {
            return Err(StepError::ConfirmDigestMismatch { turn_id });
        }
    }

    state.pending_submission = Some(PendingSubmission::ResumeParked {
        turn_id,
        approved,
        note,
        expected_epoch: epoch,
    });
    state.phase = StepPhase::Phase2AuditTokenPressure;
    let request_id = RequestId(u128::from(turn_id.0));

    Ok(StepOutcome {
        next_phase: state.phase,
        status: StepStatus::AwaitingEffect,
        effects: vec![EffectCommand::VerifyLeaseAndDedup { request_id }],
        duplicate_receipt: None,
    })
}

fn handle_phase2_lease_and_budget(
    state: &mut CoreState,
    epoch: u64,
    budget: TokenBudgetSnapshot,
) -> Result<StepOutcome, StepError> {
    if state.lease_guard.is_none() {
        let guard = state.lease.claim_lease(WorkerId(1), epoch)?;
        state.lease_guard = Some(guard);
    } else {
        let _ = state.lease.validate_active_epoch(epoch)?;
    }

    state.ensure_root_header()?;
    let active_epoch = state
        .lease_guard
        .as_ref()
        .map(LeaseGuard::epoch)
        .ok_or(StepError::MissingActiveLease)?;
    let active_turn = state.active_turn;
    let active_step = state.active_step;

    state.append_event(
        active_turn,
        active_step,
        None,
        SessionEvent::LeaseFenced {
            epoch: active_epoch,
            holder: WorkerId(1),
        },
    )?;

    match state.pending_submission.take() {
        Some(PendingSubmission::NewTurn {
            request_id,
            turn_id,
            text,
        }) => {
            state.append_event(
                Some(turn_id),
                active_step,
                None,
                SessionEvent::SubmissionAccepted {
                    request_id,
                    turn_id,
                },
            )?;
            state.append_event(
                Some(turn_id),
                active_step,
                None,
                SessionEvent::UserMessage { content: text },
            )?;
        }
        Some(PendingSubmission::ResumeParked {
            turn_id,
            approved,
            note,
            expected_epoch: _,
        }) => {
            state.append_event(
                Some(turn_id),
                active_step,
                None,
                SessionEvent::TurnResumed {
                    turn_id,
                    epoch: active_epoch,
                },
            )?;
            let cp = state
                .parked_checkpoint
                .take()
                .ok_or(StepError::TurnNotAcceptingSubmission(state.turn_status))?;
            state.turn_status = TurnStatus::Active;
            state.active_turn = Some(cp.turn_id);
            state.active_step = Some(cp.step_id);
            state.current_step_seq = cp.step_seq;
            for sibling in &cp.queued_sibling_tools {
                if approved {
                    state.queued_tools.push_back(QueuedToolCall {
                        tool_call_id: sibling.tool_call_id,
                        tool_name: sibling.tool_name.clone(),
                        args_json: sibling.args_json.clone(),
                    });
                }
            }
            if let Some(pending) = cp.pending_tool {
                if approved {
                    if let Some(note_text) = note {
                        state.guide_feedback.push(note_text);
                    }
                    let pending_id = pending.tool_call_id;
                    let args_hash = canonical_args_digest(&pending.tool_name, &pending.args_json);
                    state.append_event(
                        Some(turn_id),
                        Some(cp.step_id),
                        None,
                        SessionEvent::ToolCallClaimed {
                            tool_call_id: pending_id,
                            tool_name: pending.tool_name.clone(),
                            args_hash,
                            idempotent_hint: false,
                        },
                    )?;
                    if state.replay_active && state.replay_settled_tools.contains(&pending_id) {
                        state.phase = StepPhase::Phase8SplitOutputAndAfterHooks;
                        return Ok(StepOutcome {
                            next_phase: state.phase,
                            status: StepStatus::AwaitingEffect,
                            effects: Vec::new(),
                            duplicate_receipt: None,
                        });
                    }
                    let dispatch_args = pending.args_json.clone();
                    state.active_tool = Some(PendingToolDispatch {
                        tool_call_id: pending_id,
                        tool_name: pending.tool_name,
                        args_json: pending.args_json,
                        park_reason: None,
                    });
                    state.phase = StepPhase::Phase8SplitOutputAndAfterHooks;
                    return Ok(StepOutcome {
                        next_phase: state.phase,
                        status: StepStatus::AwaitingEffect,
                        effects: vec![EffectCommand::DispatchSandboxedTool {
                            tool_call_id: pending_id,
                            args_json: dispatch_args,
                        }],
                        duplicate_receipt: None,
                    });
                }
                state.append_event(
                    Some(turn_id),
                    Some(cp.step_id),
                    None,
                    SessionEvent::HookAudit {
                        hook_name: String::from("human_confirm"),
                        direction: HookDirection::BeforeModel,
                        verdict_code: 0,
                    },
                )?;
                append_synthetic_tool_settled(
                    state,
                    Some(turn_id),
                    Some(cp.step_id),
                    pending.tool_call_id,
                    String::from("{\"ok\":false,\"error\":\"human_confirm_denied\"}"),
                )?;
                for sibling in &cp.queued_sibling_tools {
                    append_synthetic_tool_settled(
                        state,
                        Some(turn_id),
                        Some(cp.step_id),
                        sibling.tool_call_id,
                        String::from("{\"ok\":false,\"error\":\"cancelled_after_confirm_denied\"}"),
                    )?;
                }
                if let Some(note_text) = note {
                    state.append_event(
                        Some(turn_id),
                        Some(cp.step_id),
                        None,
                        SessionEvent::SteerInjected {
                            request_id: RequestId(u128::from(turn_id.0)),
                            content: note_text,
                        },
                    )?;
                }
            } else if !approved {
                for sibling in &cp.queued_sibling_tools {
                    append_synthetic_tool_settled(
                        state,
                        Some(turn_id),
                        Some(cp.step_id),
                        sibling.tool_call_id,
                        String::from("{\"ok\":false,\"error\":\"cancelled_after_confirm_denied\"}"),
                    )?;
                }
            }
        }
        None => {}
    }

    if budget.usable_input_tokens == 0 {
        return Err(StepError::BudgetHardClampExceeded);
    }
    let effective = budget
        .pressure_tokens
        .saturating_add(budget.shadow_delta_tokens);
    let soft_threshold = budget.usable_input_tokens.saturating_mul(80) / 100;
    let hard_threshold = budget.usable_input_tokens.saturating_mul(90) / 100;

    let mut effects = Vec::new();
    if effective >= hard_threshold {
        state.hard_clamp_pending = true;
        effects.push(EffectCommand::RunSyncCompactionOrRollover);
    } else {
        if effective >= soft_threshold {
            effects.push(EffectCommand::ScheduleAsyncCompaction);
        }
        effects.push(EffectCommand::ProjectStratifiedContext);
    }

    state.phase = StepPhase::Phase3DeriveStratifiedContext;
    Ok(StepOutcome {
        next_phase: state.phase,
        status: StepStatus::AwaitingEffect,
        effects,
        duplicate_receipt: None,
    })
}

fn handle_phase3_compaction_settled(
    state: &mut CoreState,
    compacted_summary_event: Option<EventId>,
) -> Result<StepOutcome, StepError> {
    if state.hard_clamp_pending && compacted_summary_event.is_none() {
        return Err(StepError::BudgetHardClampExceeded);
    }
    state.hard_clamp_pending = false;
    state.last_zone2_tail_seq = None;
    Ok(StepOutcome {
        next_phase: StepPhase::Phase3DeriveStratifiedContext,
        status: StepStatus::AwaitingEffect,
        effects: vec![EffectCommand::ProjectStratifiedContext],
        duplicate_receipt: None,
    })
}

fn handle_phase3_context_projected(
    state: &mut CoreState,
    zone1_prefix_hash: u64,
    zone2_tail_seq: u64,
) -> Result<StepOutcome, StepError> {
    if state.hard_clamp_pending {
        return Err(StepError::BudgetHardClampExceeded);
    }
    if let Some(expected) = state.zone1_prefix_hash {
        if expected != zone1_prefix_hash {
            return Err(StepError::Zone1PrefixMutated {
                expected,
                actual: zone1_prefix_hash,
            });
        }
    } else {
        state.zone1_prefix_hash = Some(zone1_prefix_hash);
    }
    if let Some(expected_min_seq) = state.last_zone2_tail_seq
        && zone2_tail_seq < expected_min_seq
    {
        return Err(StepError::PrefixRegression {
            expected_min_seq,
            actual_seq: zone2_tail_seq,
        });
    }
    state.last_zone2_tail_seq = Some(zone2_tail_seq);

    state.phase = StepPhase::Phase4ForwardPreModelHooks;
    Ok(StepOutcome {
        next_phase: state.phase,
        status: StepStatus::AwaitingEffect,
        effects: vec![EffectCommand::RunBeforeModelHooks],
        duplicate_receipt: None,
    })
}

fn handle_phase4_cleared(state: &mut CoreState) -> Result<StepOutcome, StepError> {
    let _proof = state.require_proof()?;
    state.phase = StepPhase::Phase5StreamDualChannelInference;
    let effects = if state.replay_active
        && state
            .replay_settled_attempts
            .contains(&AttemptId(u32::from(state.current_attempt_seq)))
    {
        Vec::new()
    } else {
        vec![EffectCommand::StreamModel]
    };
    Ok(StepOutcome {
        next_phase: state.phase,
        status: StepStatus::AwaitingEffect,
        effects,
        duplicate_receipt: None,
    })
}

fn handle_phase4_denied(
    state: &mut CoreState,
    hook_name: String,
    _reason: String,
) -> Result<StepOutcome, StepError> {
    let active_turn = state.active_turn;
    let active_step = state.active_step;
    state.append_event(
        active_turn,
        active_step,
        None,
        SessionEvent::HookAudit {
            hook_name: hook_name.clone(),
            direction: HookDirection::BeforeModel,
            verdict_code: 0,
        },
    )?;

    // Drop LeaseGuard without commit/park so DropGuard executes rollback, then fence.
    let _ = state.lease_guard.take();
    state.lease.fence();
    state.turn_status = TurnStatus::Interrupted;
    state.clear_step_ephemeral_buffers();
    state.phase = StepPhase::Phase1DeduplicateFence;
    Err(StepError::PreModelHookDenied { hook_name })
}

fn handle_phase5_delta(
    state: &mut CoreState,
    reasoning_delta: Option<String>,
    visible_delta: Option<String>,
) -> Result<StepOutcome, StepError> {
    if let Some(ref r) = reasoning_delta {
        state.attempt_reasoning.push_str(r);
    }
    if let Some(ref v) = visible_delta {
        state.attempt_visible.push_str(v);
    }
    Ok(StepOutcome {
        next_phase: StepPhase::Phase5StreamDualChannelInference,
        status: StepStatus::AwaitingEffect,
        effects: vec![EffectCommand::EmitSurfaceDelta {
            visible: visible_delta.unwrap_or_default(),
            reasoning: reasoning_delta,
        }],
        duplicate_receipt: None,
    })
}

fn handle_phase5_fault(
    state: &mut CoreState,
    attempt_id: AttemptId,
    reason_code: u16,
    detail: String,
) -> Result<StepOutcome, StepError> {
    let active_turn = state.active_turn;
    let active_step = state.active_step;
    let cid = CompositeEntryId {
        turn_seq: state.current_turn_seq,
        step_seq: state.current_step_seq,
        attempt_seq: state.current_attempt_seq,
        slot: 0,
    };
    state.append_event(
        active_turn,
        active_step,
        Some(cid),
        SessionEvent::AttemptFailed {
            attempt_id,
            reason_code,
            detail,
        },
    )?;
    state.attempt_reasoning.clear();
    state.attempt_visible.clear();
    state.current_attempt_seq = state.current_attempt_seq.saturating_add(1);

    let effects = if state.replay_active {
        Vec::new()
    } else {
        vec![EffectCommand::StreamModel]
    };

    Ok(StepOutcome {
        next_phase: StepPhase::Phase5StreamDualChannelInference,
        status: StepStatus::AwaitingEffect,
        effects,
        duplicate_receipt: None,
    })
}

fn handle_phase5_finished(
    state: &mut CoreState,
    _attempt_id: AttemptId,
    proposed_tools: Vec<(ToolCallId, String, String)>,
) -> Result<StepOutcome, StepError> {
    let active_turn = state.active_turn;
    let active_step = state.active_step;
    let visible_text = core::mem::take(&mut state.attempt_visible);
    let reasoning_content = if state.attempt_reasoning.is_empty() {
        None
    } else {
        Some(core::mem::take(&mut state.attempt_reasoning))
    };
    let cid = CompositeEntryId {
        turn_seq: state.current_turn_seq,
        step_seq: state.current_step_seq,
        attempt_seq: state.current_attempt_seq,
        slot: 0,
    };
    state.append_event(
        active_turn,
        active_step,
        Some(cid),
        SessionEvent::AssistantMessage {
            visible_text,
            reasoning_content,
            interrupted: false,
        },
    )?;

    for (idx, (tool_call_id, tool_name, args_json)) in proposed_tools.into_iter().enumerate() {
        let tool_cid = CompositeEntryId {
            turn_seq: state.current_turn_seq,
            step_seq: state.current_step_seq,
            attempt_seq: state.current_attempt_seq,
            slot: (idx as u16).saturating_add(1),
        };
        state.append_event(
            active_turn,
            active_step,
            Some(tool_cid),
            SessionEvent::ToolCallProposed {
                tool_call_id,
                tool_name: tool_name.clone(),
                concrete_args_json: args_json.clone(),
            },
        )?;
        state.queued_tools.push_back(QueuedToolCall {
            tool_call_id,
            tool_name,
            args_json,
        });
    }

    advance_after_tool_or_queue(state)
}

fn advance_after_tool_or_queue(state: &mut CoreState) -> Result<StepOutcome, StepError> {
    if let Some(next_tool) = state.queued_tools.pop_front() {
        let tool_call_id = next_tool.tool_call_id;
        let concrete_args_json = next_tool.args_json.clone();
        state.active_tool = Some(PendingToolDispatch {
            tool_call_id,
            tool_name: next_tool.tool_name,
            args_json: next_tool.args_json,
            park_reason: None,
        });
        state.phase = StepPhase::Phase6GateConcreteArgs;
        Ok(StepOutcome {
            next_phase: state.phase,
            status: StepStatus::AwaitingEffect,
            effects: vec![EffectCommand::EvaluateIntervention {
                tool_call_id,
                concrete_args_json,
            }],
            duplicate_receipt: None,
        })
    } else {
        state.phase = StepPhase::Phase9VerifySealReclaim;
        Ok(StepOutcome {
            next_phase: state.phase,
            status: StepStatus::AwaitingEffect,
            effects: Vec::new(),
            duplicate_receipt: None,
        })
    }
}

fn handle_phase6_intervention(
    state: &mut CoreState,
    tool_call_id: ToolCallId,
    verdict: InterventionVerdict,
) -> Result<StepOutcome, StepError> {
    let mut dispatch = state.active_tool.take().ok_or(StepError::ToolIdMismatch {
        expected: tool_call_id,
        actual: ToolCallId(0),
    })?;
    if dispatch.tool_call_id != tool_call_id {
        let expected = dispatch.tool_call_id;
        state.active_tool = Some(dispatch);
        return Err(StepError::ToolIdMismatch {
            expected,
            actual: tool_call_id,
        });
    }

    match verdict {
        InterventionVerdict::Proceed => {
            state.active_tool = Some(dispatch);
            state.phase = StepPhase::Phase7ParkOrDispatchSandboxed;
            Ok(StepOutcome {
                next_phase: state.phase,
                status: StepStatus::AwaitingEffect,
                effects: vec![EffectCommand::PersistPreExecClaim { tool_call_id }],
                duplicate_receipt: None,
            })
        }
        InterventionVerdict::Transform { patched_args_json } => {
            dispatch.args_json = patched_args_json;
            state.active_tool = Some(dispatch);
            state.phase = StepPhase::Phase7ParkOrDispatchSandboxed;
            Ok(StepOutcome {
                next_phase: state.phase,
                status: StepStatus::AwaitingEffect,
                effects: vec![EffectCommand::PersistPreExecClaim { tool_call_id }],
                duplicate_receipt: None,
            })
        }
        InterventionVerdict::Confirm { prompt_digest } => {
            dispatch.park_reason = Some(ParkReason::HumanConfirm {
                tool_call_id,
                prompt_digest,
            });
            state.active_tool = Some(dispatch);
            state.phase = StepPhase::Phase7ParkOrDispatchSandboxed;
            Ok(StepOutcome {
                next_phase: state.phase,
                status: StepStatus::AwaitingEffect,
                effects: vec![EffectCommand::PersistPreExecClaim { tool_call_id }],
                duplicate_receipt: None,
            })
        }
        InterventionVerdict::Guide { feedback } => {
            let active_turn = state.active_turn;
            let active_step = state.active_step;
            let preview = format!(
                "{{\"ok\":false,\"error\":\"intervention_guided\",\"feedback\":{}}}",
                json_quote(&feedback)
            );
            state.guide_feedback.push(feedback);
            append_synthetic_tool_settled(state, active_turn, active_step, tool_call_id, preview)?;
            advance_after_tool_or_queue(state)
        }
        InterventionVerdict::Deny { reason } => {
            let active_turn = state.active_turn;
            let active_step = state.active_step;
            state.append_event(
                active_turn,
                active_step,
                None,
                SessionEvent::HookAudit {
                    hook_name: format!("intervention_deny:{reason}"),
                    direction: HookDirection::BeforeModel,
                    verdict_code: 0,
                },
            )?;
            let preview = format!(
                "{{\"ok\":false,\"error\":\"policy_denied\",\"reason\":{}}}",
                json_quote(&reason)
            );
            append_synthetic_tool_settled(state, active_turn, active_step, tool_call_id, preview)?;
            advance_after_tool_or_queue(state)
        }
    }
}

fn handle_phase7_claim_persisted(
    state: &mut CoreState,
    tool_call_id: ToolCallId,
) -> Result<StepOutcome, StepError> {
    let dispatch = state.active_tool.take().ok_or(StepError::ToolIdMismatch {
        expected: tool_call_id,
        actual: ToolCallId(0),
    })?;
    if dispatch.tool_call_id != tool_call_id {
        let expected = dispatch.tool_call_id;
        state.active_tool = Some(dispatch);
        return Err(StepError::ToolIdMismatch {
            expected,
            actual: tool_call_id,
        });
    }

    let active_turn = state.active_turn;
    let active_step = state.active_step;

    if let Some(reason) = dispatch.park_reason {
        let turn_id =
            active_turn.ok_or(StepError::TurnNotAcceptingSubmission(state.turn_status))?;
        let step_id = active_step.unwrap_or(StepId(1));
        state.append_event(
            Some(turn_id),
            Some(step_id),
            None,
            SessionEvent::TurnParked {
                turn_id,
                step_id,
                pending_call_id: Some(tool_call_id),
            },
        )?;

        let queued_sibling_tools: Vec<ParkedToolSpec> = state
            .queued_tools
            .drain(..)
            .map(|t| ParkedToolSpec {
                tool_call_id: t.tool_call_id,
                tool_name: t.tool_name,
                args_json: t.args_json,
            })
            .collect();

        let guard = state
            .lease_guard
            .take()
            .ok_or(StepError::MissingActiveLease)?;
        let checkpoint_epoch = guard.epoch();
        guard.park(&mut state.lease)?;
        state.turn_status = TurnStatus::Parked;
        state.parked_checkpoint = Some(ParkedTurnCheckpoint {
            work_item_id: state.work_item_id,
            turn_id,
            step_id,
            step_seq: state.current_step_seq,
            resume_phase: StepPhase::Phase7ParkOrDispatchSandboxed,
            reason,
            pending_tool: Some(ParkedToolSpec {
                tool_call_id,
                tool_name: dispatch.tool_name,
                args_json: dispatch.args_json,
            }),
            queued_sibling_tools,
            checkpoint_epoch,
            expires_at_ms: state.next_park_expires_at_ms.take(),
        });
        state.phase = StepPhase::Phase1DeduplicateFence;
        return Ok(StepOutcome {
            next_phase: state.phase,
            status: StepStatus::TurnParked,
            effects: vec![
                EffectCommand::PersistParkedAndReleaseWorker { turn_id },
                EffectCommand::ResetStepArena,
            ],
            duplicate_receipt: None,
        });
    }

    let args_hash = canonical_args_digest(&dispatch.tool_name, &dispatch.args_json);
    state.append_event(
        active_turn,
        active_step,
        None,
        SessionEvent::ToolCallClaimed {
            tool_call_id,
            tool_name: dispatch.tool_name.clone(),
            args_hash,
            idempotent_hint: false,
        },
    )?;

    state.phase = StepPhase::Phase8SplitOutputAndAfterHooks;
    if state.replay_active && state.replay_settled_tools.contains(&tool_call_id) {
        return Ok(StepOutcome {
            next_phase: state.phase,
            status: StepStatus::AwaitingEffect,
            effects: Vec::new(),
            duplicate_receipt: None,
        });
    }

    Ok(StepOutcome {
        next_phase: state.phase,
        status: StepStatus::AwaitingEffect,
        effects: vec![EffectCommand::DispatchSandboxedTool {
            tool_call_id,
            args_json: dispatch.args_json,
        }],
        duplicate_receipt: None,
    })
}

fn handle_phase8_tool_result(
    state: &mut CoreState,
    tool_call_id: ToolCallId,
    inline_preview: String,
    handle_ref: Option<String>,
    requires_offload: bool,
    is_error: bool,
) -> Result<StepOutcome, StepError> {
    let active_turn = state.active_turn;
    let active_step = state.active_step;
    state.append_event(
        active_turn,
        active_step,
        None,
        SessionEvent::ToolCallSettled {
            tool_call_id,
            inline_preview,
            handle_ref,
            is_error,
        },
    )?;

    let mut effects = Vec::new();
    if requires_offload {
        effects.push(EffectCommand::OffloadToArenaOrSpill { tool_call_id });
    }
    effects.push(EffectCommand::RunAfterToolHooksReverse { tool_call_id });
    effects.push(EffectCommand::RecordToolSettled { tool_call_id });

    state.phase = StepPhase::Phase9VerifySealReclaim;
    Ok(StepOutcome {
        next_phase: state.phase,
        status: StepStatus::AwaitingEffect,
        effects,
        duplicate_receipt: None,
    })
}

fn handle_phase9_inbox_checked(
    state: &mut CoreState,
    steer: Option<(RequestId, String)>,
    completion_verified: bool,
) -> Result<StepOutcome, StepError> {
    let active_turn = state.active_turn;
    let active_step = state.active_step.unwrap_or(StepId(1));

    if let Some((steer_req_id, steer_text)) = steer {
        let siblings: Vec<ToolCallId> = state
            .queued_tools
            .drain(..)
            .map(|t| t.tool_call_id)
            .collect();
        for sibling_id in siblings {
            state.append_event(
                active_turn,
                Some(active_step),
                None,
                SessionEvent::ToolCancelledBySteer {
                    tool_call_id: sibling_id,
                    steer_request_id: steer_req_id,
                },
            )?;
            append_synthetic_tool_settled(
                state,
                active_turn,
                Some(active_step),
                sibling_id,
                String::from("{\"ok\":false,\"error\":\"cancelled_by_steer\"}"),
            )?;
        }
        state.append_event(
            active_turn,
            Some(active_step),
            None,
            SessionEvent::SteerInjected {
                request_id: steer_req_id,
                content: steer_text,
            },
        )?;
        return seal_step_and_continue(state, active_turn, active_step);
    }

    if !state.queued_tools.is_empty() {
        return advance_after_tool_or_queue(state);
    }

    if !completion_verified {
        return seal_step_and_continue(state, active_turn, active_step);
    }

    let attempt_id = AttemptId(u32::from(state.current_attempt_seq));
    state.append_event(
        active_turn,
        Some(active_step),
        None,
        SessionEvent::StepSealed {
            step_id: active_step,
            attempt_id,
        },
    )?;

    if let Some(turn_id) = active_turn {
        state.append_event(
            Some(turn_id),
            Some(active_step),
            None,
            SessionEvent::TurnSealed { turn_id },
        )?;
        let accepted_seq = state.ledger.len() as u64;
        for rec in state.ledger.active_branch().iter().rev() {
            if let SessionEvent::SubmissionAccepted { request_id, .. } = rec.kind {
                state.dedup.record(
                    request_id,
                    DedupReceipt {
                        accepted_seq,
                        turn_id: Some(turn_id),
                    },
                );
                break;
            }
        }
    }

    if let Some(guard) = state.lease_guard.take() {
        guard.commit(&mut state.lease)?;
    }
    state.turn_status = TurnStatus::Sealed;
    state.clear_step_ephemeral_buffers();
    state.phase = StepPhase::Phase1DeduplicateFence;

    Ok(StepOutcome {
        next_phase: state.phase,
        status: StepStatus::TurnCompleted,
        effects: vec![
            EffectCommand::CommitSeal {
                step_id: active_step,
                seal_turn: true,
            },
            EffectCommand::ResetStepArena,
            EffectCommand::ReleaseOrDowngradeLease,
        ],
        duplicate_receipt: None,
    })
}

fn seal_step_and_continue(
    state: &mut CoreState,
    active_turn: Option<TurnId>,
    active_step: StepId,
) -> Result<StepOutcome, StepError> {
    let attempt_id = AttemptId(u32::from(state.current_attempt_seq));
    state.append_event(
        active_turn,
        Some(active_step),
        None,
        SessionEvent::StepSealed {
            step_id: active_step,
            attempt_id,
        },
    )?;
    state.clear_step_ephemeral_buffers();
    state.current_step_seq = state.current_step_seq.saturating_add(1);
    state.current_attempt_seq = 1;
    state.active_step = Some(state.alloc_step_id());
    state.phase = StepPhase::Phase2AuditTokenPressure;

    Ok(StepOutcome {
        next_phase: state.phase,
        status: StepStatus::StepCompletedContinueTurn,
        effects: vec![
            EffectCommand::CommitSeal {
                step_id: active_step,
                seal_turn: false,
            },
            EffectCommand::ResetStepArena,
        ],
        duplicate_receipt: None,
    })
}

fn handle_user_abort(state: &mut CoreState) -> Result<StepOutcome, StepError> {
    let active_turn = state.active_turn;
    let active_step = state.active_step;
    if state.lease_guard.is_some()
        && (!state.attempt_visible.is_empty() || !state.attempt_reasoning.is_empty())
    {
        let visible_text = core::mem::take(&mut state.attempt_visible);
        let reasoning_content = if state.attempt_reasoning.is_empty() {
            None
        } else {
            Some(core::mem::take(&mut state.attempt_reasoning))
        };
        state.append_event(
            active_turn,
            active_step,
            None,
            SessionEvent::AssistantMessage {
                visible_text,
                reasoning_content,
                interrupted: true,
            },
        )?;
    }

    let _ = state.lease_guard.take();
    state.lease.fence();
    state.turn_status = TurnStatus::Interrupted;
    state.clear_step_ephemeral_buffers();
    state.phase = StepPhase::Phase1DeduplicateFence;

    Ok(StepOutcome {
        next_phase: state.phase,
        status: StepStatus::Aborted,
        effects: vec![
            EffectCommand::ResetStepArena,
            EffectCommand::ReleaseOrDowngradeLease,
        ],
        duplicate_receipt: None,
    })
}

/// Replays a persisted `SessionEventRecord` slice and `CoreInput` sequence deterministically.
///
/// Refuses blind re-execution if any `ToolCallClaimed` lacks a matching settlement or cancellation.
pub fn replay_from_log(
    work_item_id: WorkItemId,
    records: &[SessionEventRecord],
    inputs: &[CoreInput],
    dedup_capacity: usize,
) -> Result<CoreState, ReplayError> {
    let mut bootstrap = CoreState::new(work_item_id, dedup_capacity);
    let mut temp_lease = LeaseState::new(work_item_id);
    let guard = temp_lease
        .claim_lease(WorkerId(0), 0)
        .map_err(StepError::from)?;
    let mut ledger = SessionLedger::new(work_item_id);

    for rec in records {
        ledger.append_with_proof(rec.clone(), guard.proof())?;
        if let SessionEvent::ToolCallSettled { tool_call_id, .. } = &rec.kind {
            bootstrap.replay_settled_tools.insert(*tool_call_id);
        }
        if let SessionEvent::StepSealed { attempt_id, .. } = &rec.kind {
            bootstrap.replay_settled_attempts.insert(*attempt_id);
        }
    }
    guard.commit(&mut temp_lease).map_err(StepError::from)?;

    if let Some(ambiguous) = ledger.unsettled_tool_claims().first().copied() {
        return Err(ReplayError::Step(StepError::AmbiguousToolClaim(ambiguous)));
    }

    bootstrap.replay_active = !records.is_empty();
    for input in inputs {
        let outcome = step(&mut bootstrap, input.clone())?;
        for cmd in &outcome.effects {
            if let EffectCommand::DispatchSandboxedTool { tool_call_id, .. } = cmd
                && bootstrap.replay_settled_tools.contains(tool_call_id)
            {
                return Err(ReplayError::Step(StepError::AmbiguousToolClaim(
                    *tool_call_id,
                )));
            }
        }
    }
    bootstrap.replay_active = false;
    Ok(bootstrap)
}

/// Rehydrates a live [`CoreState`] directly from persisted [`SessionEventRecord`] frames and an
/// optional [`ParkedTurnCheckpoint`] without requiring the transient `CoreInput` stream (`O(N_wal)`).
///
/// Validates all ledger invariants and refuses recovery with [`StepError::AmbiguousToolClaim`]
/// if any mutating `ToolCallClaimed` lacks a matching settlement or steer cancellation.
pub fn recover_from_persisted(
    work_item_id: WorkItemId,
    records: &[SessionEventRecord],
    parked_checkpoint: Option<ParkedTurnCheckpoint>,
    dedup_capacity: usize,
) -> Result<CoreState, ReplayError> {
    let mut state = CoreState::new(work_item_id, dedup_capacity);
    if records.is_empty() && parked_checkpoint.is_none() {
        return Ok(state);
    }

    let mut temp_lease = LeaseState::new(work_item_id);
    let guard = temp_lease
        .claim_lease(WorkerId(0), 0)
        .map_err(StepError::from)?;
    let mut ledger = SessionLedger::new(work_item_id);
    let mut max_epoch = 0u64;
    let mut max_step_id = 0u64;
    let mut max_turn_seq = 0u32;

    for rec in records {
        ledger.append_with_proof(rec.clone(), guard.proof())?;
        if let Some(sid) = rec.step_id {
            max_step_id = max_step_id.max(sid.0);
        }
        if let Some(cid) = rec.composite_id {
            max_turn_seq = max_turn_seq.max(cid.turn_seq);
        }
        match &rec.kind {
            SessionEvent::LeaseFenced { epoch, .. } | SessionEvent::TurnResumed { epoch, .. } => {
                max_epoch = max_epoch.max(*epoch);
            }
            SessionEvent::SubmissionAccepted {
                request_id,
                turn_id,
            } => {
                state.dedup.record(
                    *request_id,
                    DedupReceipt {
                        accepted_seq: rec.seq,
                        turn_id: Some(*turn_id),
                    },
                );
            }
            _ => {}
        }
    }
    guard.commit(&mut temp_lease).map_err(StepError::from)?;

    if let Some(ambiguous) = ledger.unsettled_tool_claims().first().copied() {
        return Err(ReplayError::Step(StepError::AmbiguousToolClaim(ambiguous)));
    }

    state.ledger = ledger;
    state.next_step_id = max_step_id.saturating_add(1).max(1);
    state.current_turn_seq = max_turn_seq;

    if let Some(cp) = parked_checkpoint {
        max_epoch = max_epoch.max(cp.checkpoint_epoch);
        state.lease.epoch = max_epoch;
        state.lease.mark_parked();
        state.turn_status = TurnStatus::Parked;
        state.current_step_seq = cp.step_seq;
        state.parked_checkpoint = Some(cp);
    } else {
        state.lease.epoch = max_epoch;
        state.lease.release();
        state.turn_status = if state.ledger.is_empty() {
            TurnStatus::Idle
        } else {
            TurnStatus::Sealed
        };
    }

    Ok(state)
}

fn canonical_args_digest(tool_name: &str, args_json: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (lane, out_chunk) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let mut h: u64 =
            0xcbf2_9ce4_8422_2325 ^ ((lane as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        for &b in tool_name
            .as_bytes()
            .iter()
            .chain(b"\0")
            .chain(args_json.as_bytes())
        {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        *out_chunk = h.to_le_bytes();
    }
    out
}

const fn input_variant_name(input: &CoreInput) -> &'static str {
    match input {
        CoreInput::Submit { .. } => "Submit",
        CoreInput::ResumeParked { .. } => "ResumeParked",
        CoreInput::LeaseReady { .. } => "LeaseReady",
        CoreInput::CompactionSettled { .. } => "CompactionSettled",
        CoreInput::ContextProjected { .. } => "ContextProjected",
        CoreInput::PreModelCleared => "PreModelCleared",
        CoreInput::PreModelDenied { .. } => "PreModelDenied",
        CoreInput::ModelDelta { .. } => "ModelDelta",
        CoreInput::ModelStreamFinished { .. } => "ModelStreamFinished",
        CoreInput::ModelStreamFault { .. } => "ModelStreamFault",
        CoreInput::UserAbort => "UserAbort",
        CoreInput::InterventionResolved { .. } => "InterventionResolved",
        CoreInput::PreExecClaimPersisted { .. } => "PreExecClaimPersisted",
        CoreInput::ToolResult { .. } => "ToolResult",
        CoreInput::AfterHooksSettled => "AfterHooksSettled",
        CoreInput::InboxChecked { .. } => "InboxChecked",
    }
}

fn append_synthetic_tool_settled(
    state: &mut CoreState,
    turn_id: Option<TurnId>,
    step_id: Option<StepId>,
    tool_call_id: ToolCallId,
    inline_preview: String,
) -> Result<(), StepError> {
    state.append_event(
        turn_id,
        step_id,
        None,
        SessionEvent::ToolCallSettled {
            tool_call_id,
            inline_preview,
            handle_ref: None,
            is_error: true,
        },
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_budget() -> TokenBudgetSnapshot {
        TokenBudgetSnapshot {
            usable_input_tokens: 100_000,
            pressure_tokens: 10_000,
            shadow_delta_tokens: 500,
        }
    }

    fn standard_turn_inputs() -> Vec<CoreInput> {
        vec![
            CoreInput::Submit {
                request_id: RequestId(42),
                turn_id: TurnId(1),
                text: String::from("read Cargo.toml"),
            },
            CoreInput::LeaseReady {
                epoch: 0,
                budget: ok_budget(),
            },
            CoreInput::ContextProjected {
                zone1_prefix_hash: 0xDEAD_BEEF,
                zone2_tail_seq: 2,
            },
            CoreInput::PreModelCleared,
            CoreInput::ModelDelta {
                attempt_id: AttemptId(1),
                reasoning_delta: Some(String::from("inspect manifest")),
                visible_delta: Some(String::from("Reading...")),
            },
            CoreInput::ModelStreamFinished {
                attempt_id: AttemptId(1),
                proposed_tools: vec![(
                    ToolCallId(7),
                    String::from("read_file"),
                    String::from("{\"path\":\"Cargo.toml\"}"),
                )],
            },
            CoreInput::InterventionResolved {
                tool_call_id: ToolCallId(7),
                verdict: InterventionVerdict::Transform {
                    patched_args_json: String::from("{\"path\":\"./Cargo.toml\"}"),
                },
            },
            CoreInput::PreExecClaimPersisted {
                tool_call_id: ToolCallId(7),
            },
            CoreInput::ToolResult {
                tool_call_id: ToolCallId(7),
                inline_preview: String::from("[workspace]"),
                handle_ref: Some(String::from("handle:1")),
                requires_offload: true,
                is_error: false,
            },
            CoreInput::AfterHooksSettled,
            CoreInput::InboxChecked {
                steer: None,
                completion_verified: true,
            },
        ]
    }

    #[test]
    fn nine_phase_happy_path_and_idempotent_redelivery() {
        let mut state = CoreState::new(WorkItemId(100), 8);
        let inputs = standard_turn_inputs();
        let mut outcomes = Vec::new();
        for input in inputs {
            outcomes.push(step(&mut state, input).unwrap());
        }

        assert_eq!(outcomes.last().unwrap().status, StepStatus::TurnCompleted);
        assert_eq!(state.turn_status, TurnStatus::Sealed);
        assert!(!state.has_active_lease());
        assert!(
            outcomes[7]
                .effects
                .contains(&EffectCommand::DispatchSandboxedTool {
                    tool_call_id: ToolCallId(7),
                    args_json: String::from("{\"path\":\"./Cargo.toml\"}"),
                })
        );
        assert!(
            outcomes[8]
                .effects
                .contains(&EffectCommand::OffloadToArenaOrSpill {
                    tool_call_id: ToolCallId(7),
                })
        );

        // Redelivering identical RequestId returns cached receipt with zero effects.
        let dup = step(
            &mut state,
            CoreInput::Submit {
                request_id: RequestId(42),
                turn_id: TurnId(2),
                text: String::from("duplicate"),
            },
        )
        .unwrap();
        assert!(dup.effects.is_empty());
        assert!(dup.duplicate_receipt.is_some());
    }

    #[test]
    fn deterministic_replay_and_ambiguous_crash_guard() {
        let inputs = standard_turn_inputs();
        let mut s1 = CoreState::new(WorkItemId(200), 8);
        let mut s2 = CoreState::new(WorkItemId(200), 8);
        for input in &inputs {
            let o1 = step(&mut s1, input.clone()).unwrap();
            let o2 = step(&mut s2, input.clone()).unwrap();
            assert_eq!(o1, o2);
        }
        assert_eq!(s1.ledger.records(), s2.ledger.records());

        // Replay against persisted log must never emit DispatchSandboxedTool for settled tools.
        let replayed = replay_from_log(WorkItemId(200), s1.ledger.records(), &inputs, 8).unwrap();
        assert_eq!(replayed.ledger.records(), s1.ledger.records());

        // Crash after ToolCallClaimed before ToolCallSettled refuses blind re-execution.
        let truncated: Vec<SessionEventRecord> = s1
            .ledger
            .records()
            .iter()
            .take_while(|r| !matches!(r.kind, SessionEvent::ToolCallSettled { .. }))
            .cloned()
            .collect();
        let err = replay_from_log(WorkItemId(200), &truncated, &inputs, 8)
            .err()
            .unwrap();
        assert_eq!(
            err,
            ReplayError::Step(StepError::AmbiguousToolClaim(ToolCallId(7)))
        );
    }

    #[test]
    fn confirm_parks_turn_and_resumes_under_next_epoch() {
        let mut state = CoreState::new(WorkItemId(300), 8);
        for input in [
            CoreInput::Submit {
                request_id: RequestId(1),
                turn_id: TurnId(1),
                text: String::from("delete temp"),
            },
            CoreInput::LeaseReady {
                epoch: 0,
                budget: ok_budget(),
            },
            CoreInput::ContextProjected {
                zone1_prefix_hash: 11,
                zone2_tail_seq: 1,
            },
            CoreInput::PreModelCleared,
            CoreInput::ModelStreamFinished {
                attempt_id: AttemptId(1),
                proposed_tools: vec![
                    (
                        ToolCallId(1),
                        String::from("rm"),
                        String::from("{\"path\":\"/tmp/target.txt\"}"),
                    ),
                    (
                        ToolCallId(2),
                        String::from("ls"),
                        String::from("{\"dir\":\"/tmp\"}"),
                    ),
                ],
            },
            CoreInput::InterventionResolved {
                tool_call_id: ToolCallId(1),
                verdict: InterventionVerdict::Confirm {
                    prompt_digest: [9u8; 32],
                },
            },
        ] {
            step(&mut state, input).unwrap();
        }

        let parked = step(
            &mut state,
            CoreInput::PreExecClaimPersisted {
                tool_call_id: ToolCallId(1),
            },
        )
        .unwrap();
        assert_eq!(parked.status, StepStatus::TurnParked);
        assert_eq!(state.turn_status, TurnStatus::Parked);
        assert!(!state.has_active_lease());
        assert_eq!(
            state.parked_checkpoint.as_ref().unwrap().checkpoint_epoch,
            1
        );
        // Crash on a parked turn must NOT trigger a false AmbiguousToolClaim.
        assert!(state.ledger.unsettled_tool_claims().is_empty());
        assert!(replay_from_log(WorkItemId(300), state.ledger.records(), &[], 8).is_ok());

        // Stale epoch resume rejected.
        assert!(
            step(
                &mut state,
                CoreInput::ResumeParked {
                    turn_id: TurnId(1),
                    approved: true,
                    note: None,
                    epoch: 0,
                    approved_digest: Some([9u8; 32]),
                    now_ms: 0,
                }
            )
            .is_err()
        );

        step(
            &mut state,
            CoreInput::ResumeParked {
                turn_id: TurnId(1),
                approved: true,
                note: Some(String::from("approved")),
                epoch: 1,
                approved_digest: Some([9u8; 32]),
                now_ms: 0,
            },
        )
        .unwrap();
        let resumed = step(
            &mut state,
            CoreInput::LeaseReady {
                epoch: 1,
                budget: ok_budget(),
            },
        )
        .unwrap();
        assert_eq!(
            resumed.next_phase,
            StepPhase::Phase8SplitOutputAndAfterHooks
        );
        assert!(
            resumed
                .effects
                .contains(&EffectCommand::DispatchSandboxedTool {
                    tool_call_id: ToolCallId(1),
                    args_json: String::from("{\"path\":\"/tmp/target.txt\"}"),
                })
        );

        // Settle tool 1 and verify sibling tool 2 keeps its real args_json.
        step(
            &mut state,
            CoreInput::ToolResult {
                tool_call_id: ToolCallId(1),
                inline_preview: String::from("removed"),
                handle_ref: None,
                requires_offload: false,
                is_error: false,
            },
        )
        .unwrap();
        let next_sibling = step(
            &mut state,
            CoreInput::InboxChecked {
                steer: None,
                completion_verified: false,
            },
        )
        .unwrap();
        assert_eq!(
            next_sibling.effects,
            vec![EffectCommand::EvaluateIntervention {
                tool_call_id: ToolCallId(2),
                concrete_args_json: String::from("{\"dir\":\"/tmp\"}"),
            }]
        );
    }

    #[test]
    fn steer_cancels_queued_siblings_and_loops_to_next_step() {
        let mut state = CoreState::new(WorkItemId(400), 8);
        for input in [
            CoreInput::Submit {
                request_id: RequestId(2),
                turn_id: TurnId(1),
                text: String::from("two tools"),
            },
            CoreInput::LeaseReady {
                epoch: 0,
                budget: ok_budget(),
            },
            CoreInput::ContextProjected {
                zone1_prefix_hash: 99,
                zone2_tail_seq: 1,
            },
            CoreInput::PreModelCleared,
            CoreInput::ModelStreamFinished {
                attempt_id: AttemptId(1),
                proposed_tools: vec![
                    (ToolCallId(10), String::from("t1"), String::from("{}")),
                    (ToolCallId(11), String::from("t2"), String::from("{}")),
                ],
            },
            CoreInput::InterventionResolved {
                tool_call_id: ToolCallId(10),
                verdict: InterventionVerdict::Proceed,
            },
            CoreInput::PreExecClaimPersisted {
                tool_call_id: ToolCallId(10),
            },
            CoreInput::ToolResult {
                tool_call_id: ToolCallId(10),
                inline_preview: String::from("ok"),
                handle_ref: None,
                requires_offload: false,
                is_error: false,
            },
        ] {
            step(&mut state, input).unwrap();
        }

        let steered = step(
            &mut state,
            CoreInput::InboxChecked {
                steer: Some((RequestId(3), String::from("stop and check tests"))),
                completion_verified: false,
            },
        )
        .unwrap();
        assert_eq!(steered.status, StepStatus::StepCompletedContinueTurn);
        assert_eq!(steered.next_phase, StepPhase::Phase2AuditTokenPressure);
        assert!(state.ledger.records().iter().any(|r| {
            matches!(
                r.kind,
                SessionEvent::ToolCancelledBySteer {
                    tool_call_id: ToolCallId(11),
                    ..
                }
            )
        }));
    }

    #[test]
    fn hard_clamp_pre_model_deny_zone1_mutation_and_abort_fail_closed() {
        // 1. Hard budget clamp >= 90% with failed compaction
        let mut s_clamp = CoreState::new(WorkItemId(500), 4);
        step(
            &mut s_clamp,
            CoreInput::Submit {
                request_id: RequestId(1),
                turn_id: TurnId(1),
                text: String::from("hi"),
            },
        )
        .unwrap();
        let out = step(
            &mut s_clamp,
            CoreInput::LeaseReady {
                epoch: 0,
                budget: TokenBudgetSnapshot {
                    usable_input_tokens: 1000,
                    pressure_tokens: 900,
                    shadow_delta_tokens: 0,
                },
            },
        )
        .unwrap();
        assert_eq!(
            out.effects,
            vec![EffectCommand::RunSyncCompactionOrRollover]
        );
        assert_eq!(
            step(
                &mut s_clamp,
                CoreInput::CompactionSettled {
                    compacted_summary_event: None,
                }
            ),
            Err(StepError::BudgetHardClampExceeded)
        );

        // 2. PreModelDenied unwinds lease and interrupts turn
        let mut s_deny = CoreState::new(WorkItemId(501), 4);
        for input in [
            CoreInput::Submit {
                request_id: RequestId(1),
                turn_id: TurnId(1),
                text: String::from("hi"),
            },
            CoreInput::LeaseReady {
                epoch: 0,
                budget: ok_budget(),
            },
            CoreInput::ContextProjected {
                zone1_prefix_hash: 7,
                zone2_tail_seq: 1,
            },
        ] {
            step(&mut s_deny, input).unwrap();
        }
        assert_eq!(
            step(
                &mut s_deny,
                CoreInput::PreModelDenied {
                    hook_name: String::from("policy"),
                    reason: String::from("blocked"),
                }
            ),
            Err(StepError::PreModelHookDenied {
                hook_name: String::from("policy"),
            })
        );
        assert!(!s_deny.has_active_lease());
        assert_eq!(s_deny.turn_status, TurnStatus::Interrupted);

        // 3. UserAbort mid-stream sets interrupted = true
        let mut s_abort = CoreState::new(WorkItemId(502), 4);
        for input in [
            CoreInput::Submit {
                request_id: RequestId(1),
                turn_id: TurnId(1),
                text: String::from("hi"),
            },
            CoreInput::LeaseReady {
                epoch: 0,
                budget: ok_budget(),
            },
            CoreInput::ContextProjected {
                zone1_prefix_hash: 7,
                zone2_tail_seq: 1,
            },
            CoreInput::PreModelCleared,
            CoreInput::ModelDelta {
                attempt_id: AttemptId(1),
                reasoning_delta: None,
                visible_delta: Some(String::from("partial")),
            },
        ] {
            step(&mut s_abort, input).unwrap();
        }
        let aborted = step(&mut s_abort, CoreInput::UserAbort).unwrap();
        assert_eq!(aborted.status, StepStatus::Aborted);
        assert!(s_abort.ledger.records().iter().any(|r| {
            matches!(
                &r.kind,
                SessionEvent::AssistantMessage {
                    visible_text,
                    interrupted: true,
                    ..
                } if visible_text == "partial"
            )
        }));

        // 4. Zone 1 prefix mutation fails closed
        let mut s_z1 = CoreState::new(WorkItemId(503), 4);
        s_z1.zone1_prefix_hash = Some(0x1111);
        for input in [
            CoreInput::Submit {
                request_id: RequestId(1),
                turn_id: TurnId(1),
                text: String::from("hi"),
            },
            CoreInput::LeaseReady {
                epoch: 0,
                budget: ok_budget(),
            },
        ] {
            step(&mut s_z1, input).unwrap();
        }
        assert_eq!(
            step(
                &mut s_z1,
                CoreInput::ContextProjected {
                    zone1_prefix_hash: 0x2222,
                    zone2_tail_seq: 1,
                }
            ),
            Err(StepError::Zone1PrefixMutated {
                expected: 0x1111,
                actual: 0x2222,
            })
        );
    }

    #[test]
    fn non_executing_tool_paths_emit_synthetic_settled_results_with_zero_orphans() {
        use crate::context::{
            DerivedTurnEntry, ProjectionConfig, RuleOverflowPolicy, SessionPrefix, VolatileTail,
            project_context,
        };

        let z1 = SessionPrefix::new(
            String::from("sys"),
            String::from("readonly"),
            &[],
            RuleOverflowPolicy::Reject,
            Vec::new(),
            Vec::new(),
        )
        .expect("zone1");
        let cfg = ProjectionConfig {
            require_intra_turn_reasoning: false,
            ..ProjectionConfig::default()
        };

        let assert_zero_orphans = |state: &CoreState, expected_settled: &[ToolCallId]| {
            let ctx = project_context(
                &state.ledger,
                &z1,
                state.active_turn,
                state.turn_status,
                VolatileTail::default(),
                &cfg,
            )
            .expect("project");
            let mut proposed_ids = BTreeSet::new();
            let mut settled_ids = BTreeSet::new();
            for entry in &ctx.zone2_entries {
                match entry {
                    DerivedTurnEntry::AssistantStep { tool_call_ids, .. } => {
                        proposed_ids.extend(tool_call_ids.iter().copied());
                    }
                    DerivedTurnEntry::ToolResult { call_id, .. } => {
                        settled_ids.insert(*call_id);
                    }
                    _ => {}
                }
            }
            assert_eq!(proposed_ids, settled_ids);
            for id in expected_settled {
                assert!(settled_ids.contains(id), "missing settled tool {id:?}");
            }
        };

        // 1. Deny on tool 1 + Guide on tool 2
        let mut s_dg = CoreState::new(WorkItemId(601), 8);
        for inp in [
            CoreInput::Submit {
                request_id: RequestId(1),
                turn_id: TurnId(1),
                text: String::from("batch"),
            },
            CoreInput::LeaseReady {
                epoch: 0,
                budget: ok_budget(),
            },
            CoreInput::ContextProjected {
                zone1_prefix_hash: 1,
                zone2_tail_seq: 1,
            },
            CoreInput::PreModelCleared,
            CoreInput::ModelStreamFinished {
                attempt_id: AttemptId(1),
                proposed_tools: vec![
                    (ToolCallId(1), String::from("read"), String::from("{}")),
                    (ToolCallId(2), String::from("write"), String::from("{}")),
                ],
            },
            CoreInput::InterventionResolved {
                tool_call_id: ToolCallId(1),
                verdict: InterventionVerdict::Deny {
                    reason: String::from("path \"/etc/shadow\" forbidden"),
                },
            },
            CoreInput::InterventionResolved {
                tool_call_id: ToolCallId(2),
                verdict: InterventionVerdict::Guide {
                    feedback: String::from("use read_only tool"),
                },
            },
            CoreInput::InboxChecked {
                steer: None,
                completion_verified: false,
            },
        ] {
            step(&mut s_dg, inp).unwrap();
        }
        assert_zero_orphans(&s_dg, &[ToolCallId(1), ToolCallId(2)]);

        // 2. Steer cancelling sibling tool 11 settles tool 11 cleanly
        let mut s_steer = CoreState::new(WorkItemId(602), 8);
        for inp in [
            CoreInput::Submit {
                request_id: RequestId(1),
                turn_id: TurnId(1),
                text: String::from("steer"),
            },
            CoreInput::LeaseReady {
                epoch: 0,
                budget: ok_budget(),
            },
            CoreInput::ContextProjected {
                zone1_prefix_hash: 1,
                zone2_tail_seq: 1,
            },
            CoreInput::PreModelCleared,
            CoreInput::ModelStreamFinished {
                attempt_id: AttemptId(1),
                proposed_tools: vec![
                    (ToolCallId(10), String::from("t1"), String::from("{}")),
                    (ToolCallId(11), String::from("t2"), String::from("{}")),
                ],
            },
            CoreInput::InterventionResolved {
                tool_call_id: ToolCallId(10),
                verdict: InterventionVerdict::Proceed,
            },
            CoreInput::PreExecClaimPersisted {
                tool_call_id: ToolCallId(10),
            },
            CoreInput::ToolResult {
                tool_call_id: ToolCallId(10),
                inline_preview: String::from("ok"),
                handle_ref: None,
                requires_offload: false,
                is_error: false,
            },
            CoreInput::InboxChecked {
                steer: Some((RequestId(2), String::from("stop now"))),
                completion_verified: false,
            },
        ] {
            step(&mut s_steer, inp).unwrap();
        }
        assert_zero_orphans(&s_steer, &[ToolCallId(10), ToolCallId(11)]);

        // 3. ResumeParked with approved: false settles both pending tool 1 and sibling tool 2
        let mut s_park = CoreState::new(WorkItemId(603), 8);
        for inp in [
            CoreInput::Submit {
                request_id: RequestId(1),
                turn_id: TurnId(1),
                text: String::from("confirm reject"),
            },
            CoreInput::LeaseReady {
                epoch: 0,
                budget: ok_budget(),
            },
            CoreInput::ContextProjected {
                zone1_prefix_hash: 1,
                zone2_tail_seq: 1,
            },
            CoreInput::PreModelCleared,
            CoreInput::ModelStreamFinished {
                attempt_id: AttemptId(1),
                proposed_tools: vec![
                    (ToolCallId(1), String::from("rm"), String::from("{}")),
                    (ToolCallId(2), String::from("ls"), String::from("{}")),
                ],
            },
            CoreInput::InterventionResolved {
                tool_call_id: ToolCallId(1),
                verdict: InterventionVerdict::Confirm {
                    prompt_digest: [3u8; 32],
                },
            },
            CoreInput::PreExecClaimPersisted {
                tool_call_id: ToolCallId(1),
            },
            CoreInput::ResumeParked {
                turn_id: TurnId(1),
                approved: false,
                note: None,
                epoch: 1,
                approved_digest: None,
                now_ms: 0,
            },
            CoreInput::LeaseReady {
                epoch: 1,
                budget: ok_budget(),
            },
        ] {
            step(&mut s_park, inp).unwrap();
        }
        assert_zero_orphans(&s_park, &[ToolCallId(1), ToolCallId(2)]);
    }

    #[test]
    fn resume_parked_enforces_confirm_digest_and_expiry_on_approval() {
        let mut state = CoreState::new(WorkItemId(901), 8);
        state.next_park_expires_at_ms = Some(5_000);
        for input in [
            CoreInput::Submit {
                request_id: RequestId(1),
                turn_id: TurnId(1),
                text: String::from("guarded deploy"),
            },
            CoreInput::LeaseReady {
                epoch: 0,
                budget: ok_budget(),
            },
            CoreInput::ContextProjected {
                zone1_prefix_hash: 77,
                zone2_tail_seq: 1,
            },
            CoreInput::PreModelCleared,
            CoreInput::ModelStreamFinished {
                attempt_id: AttemptId(1),
                proposed_tools: vec![(
                    ToolCallId(1),
                    String::from("deploy"),
                    String::from("{\"env\":\"prod\"}"),
                )],
            },
            CoreInput::InterventionResolved {
                tool_call_id: ToolCallId(1),
                verdict: InterventionVerdict::Confirm {
                    prompt_digest: [0xAB; 32],
                },
            },
            CoreInput::PreExecClaimPersisted {
                tool_call_id: ToolCallId(1),
            },
        ] {
            step(&mut state, input).unwrap();
        }
        assert_eq!(state.turn_status, TurnStatus::Parked);

        // Wrong digest rejected on approval.
        assert_eq!(
            step(
                &mut state,
                CoreInput::ResumeParked {
                    turn_id: TurnId(1),
                    approved: true,
                    note: None,
                    epoch: 1,
                    approved_digest: Some([0xCD; 32]),
                    now_ms: 1_000,
                }
            )
            .unwrap_err(),
            StepError::ConfirmDigestMismatch { turn_id: TurnId(1) }
        );

        // Expired checkpoint rejected on approval.
        assert_eq!(
            step(
                &mut state,
                CoreInput::ResumeParked {
                    turn_id: TurnId(1),
                    approved: true,
                    note: None,
                    epoch: 1,
                    approved_digest: Some([0xAB; 32]),
                    now_ms: 5_001,
                }
            )
            .unwrap_err(),
            StepError::ParkedCheckpointExpired {
                turn_id: TurnId(1),
                expires_at_ms: 5_000,
                now_ms: 5_001,
            }
        );

        // Operator denial after expiry is still permitted so parked turns never wedge.
        step(
            &mut state,
            CoreInput::ResumeParked {
                turn_id: TurnId(1),
                approved: false,
                note: Some(String::from("timed out")),
                epoch: 1,
                approved_digest: None,
                now_ms: 9_999,
            },
        )
        .unwrap();
    }
}
