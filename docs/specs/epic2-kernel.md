# Epic 2 Specification: Pure Sans-I/O Kernel and Bounded Driving Ports

This specification defines the normative Rust `1.100.1` (edition 2024) domain types, invariants, state transitions, failure conditions, and asymptotic complexity bounds for [Epic #5](https://github.com/kmosoti/HexCore/issues/5) (issues `#6`, `#7`, `#8`, and `#9`). It governs `crates/hexcore-kernel` (referred to as `hexcore-core` in pre-`#2` architecture documents) and the driving surface traits in `crates/hexcore-ports`.

- **Crate isolation and effect closure.** `crates/hexcore-kernel` compiles with `#![no_std]`, `extern crate alloc;`, `#![forbid(unsafe_code)]`, and zero workspace or external crate dependencies. All state transitions are synchronous value transformations free of clocks, filesystems, network sockets, processes, environment reads, randomness, and asynchronous executors.
- **Boundary ownership.** `crates/hexcore-ports` enforces `#![forbid(unsafe_code)]` and depends solely on `hexcore-kernel`. Context projection modules (`crates/hexcore-kernel/src/context/`, owned by Epic `#10`) and capability seam traits (`crates/hexcore-ports/src/{seam,intervention,model}.rs`, owned by Epic `#14`) consume the ledger, step, and lease contracts defined here.

## 1. Execution Hierarchy and Branchable SessionEvent Tree Ledger (`#6`)

Target module: `crates/hexcore-kernel/src/ledger.rs`.

HexCore replaces mutable chat transcripts with an append-only tree of `SessionEventRecord` entries structured over four execution tiers:

```text
WorkItem (durable objective & session tree root)
  └── Turn (user-initiated milestone; seals reasoning traces upon completion)
        └── Step (single 9-phase Sans-I/O transition cycle; owns an ephemeral arena)
              └── Attempt (one lease-guarded inference/execution try; audit-only on failure)
```

### Domain Identifiers and Composite Keys

All identifiers are `Copy`, `Eq`, `Ord`, and `Hash` fixed-width integer newtypes requiring zero heap allocation:

```rust
#![no_std]
extern crate alloc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkItemId(pub u128);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TurnId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StepId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AttemptId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EventId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ToolCallId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(pub u128);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerId(pub u64);

/// Deterministic composite key binding a ledger entry to its exact execution slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompositeEntryId {
    pub turn_seq: u32,
    pub step_seq: u32,
    pub attempt_seq: u16,
    pub slot: u16,
}
```

Deterministic composite IDs ensure that crash-redelivered attempts target the exact same logical slot rather than appending duplicate transcript entries.

### Surface vs. Non-Surface Event Partitioning

Every record in the append-only log carries an explicit `EventVisibility` tag separating conversation-surface data from administrative audit telemetry:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventVisibility {
    /// Enters the derived Zone 2 prompt surface when on the active ancestor path.
    Surface,
    /// Persisted in plaintext for replay, audits, and recovery; never projected to the model.
    AuditOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnStatus {
    Idle,
    Active,
    Parked,
    Sealed,
    Interrupted,
}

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
```

All records remain unencrypted plaintext without raw credentials so local audits and deterministic replay never stall on opaque blobs.

```rust
use alloc::string::String;
use alloc::vec::Vec;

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
        pending_call_id: ToolCallId,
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
        /// Retained verbatim during active intra-turn steps; folded once TurnSealed lands.
        reasoning_content: Option<String>,
        /// Set true on mid-stream user abort or fatal disconnect after partial output.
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookDirection {
    BeforeModel,
    AfterTool,
}
```

### Branching, Seed Boundaries, and Failure Conditions

- **Parent-pointer tree invariant.** Every event with `seq > 0` must specify `parent_id: Some(pid)` where `pid` already exists in the ledger at an index strictly preceding the appended event (`parent.seq < child.seq`). Only the sole root `SessionHeader` at `seq == 0` has `parent_id: None`.
- **Single-file branch isolation.** Switching branches moves the active head pointer (`active_head: Option<EventId>`) to any committed `EventId` without deleting or rewriting sibling branches. Active history projection walks `parent_id` pointers from `active_head` back to the root (or stops at a `CompactionCommitted` anchor when projecting Zone 2).
- **Session fork seed boundaries.** Forking a parent session creates a new `WorkItem` whose root inherits the parent ancestor slice `[root ..= end_seed_event_id]` and immediately appends an `AuditOnly` `ForkSeedBoundary { parent_work_item, end_seed_event_id }` record. Subsequent appends on the fork cannot reference parent events created after `end_seed_event_id`, and parent appends never mutate the forked child branch.
- **Visibility enforcement.** `SessionLedger::append_with_proof` validates that `visibility` matches the variant class (`Surface` vs. `AuditOnly`), rejecting mismatched records before mutation.

Failure conditions and `SessionLedger` surface:

```rust
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LedgerError {
    UnauthorizedWriteWithoutLease,
    MissingParent(EventId),
    CycleOrOrderViolation { parent_seq: u64, new_seq: u64 },
    DuplicateEventId(EventId),
    ForkBoundaryViolation { end_seed_event_id: EventId, attempted: EventId },
    VisibilityMismatch { expected: EventVisibility, actual: EventVisibility },
}

pub struct SessionLedger {
    pub work_item_id: WorkItemId,
    pub active_head: Option<EventId>,
    pub end_seed_event_id: Option<EventId>,
    records: Vec<SessionEventRecord>,
    index_by_id: alloc::collections::BTreeMap<EventId, usize>,
}

impl SessionLedger {
    pub fn append_with_proof(
        &mut self,
        record: SessionEventRecord,
        _lease: &ActiveLeaseProof,
    ) -> Result<(), LedgerError> { /* ... */ }

    pub fn active_branch(&self) -> Vec<&SessionEventRecord> { /* ... */ }
}
```

## 2. Canonical Nine-Phase Sans-I/O Step State Machine and Replay (`#7`)

Target module: `crates/hexcore-kernel/src/step.rs`.

Every discrete `Step` executes through nine ordered `StepPhase` states driven by a single synchronous transition function:

```rust
pub fn step(
    state: &mut CoreState,
    input: CoreInput,
) -> Result<StepOutcome, StepError>
```

The kernel maintains the current `StepPhase` cursor inside `CoreState`, validates every `CoreInput` against the expected phase, and returns `StepOutcome { next_phase, status, effects }`.

```rust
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepStatus {
    AwaitingEffect,
    StepCompletedContinueTurn,
    TurnParked,
    TurnCompleted,
    Aborted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenBudgetSnapshot {
    pub usable_input_tokens: u64,
    pub pressure_tokens: u64,
    pub shadow_delta_tokens: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InterventionVerdict {
    Proceed,
    Transform { patched_args_json: String },
    Guide { feedback: String },
    Confirm { prompt_digest: [u8; 32] },
    Deny { reason: String },
}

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EffectCommand {
    VerifyLeaseAndDedup { request_id: RequestId },
    ScheduleAsyncCompaction,
    RunSyncCompactionOrRollover,
    ProjectStratifiedContext,
    RunBeforeModelHooks,
    StreamModel,
    EmitSurfaceDelta { visible: String, reasoning: Option<String> },
    EvaluateIntervention { tool_call_id: ToolCallId, concrete_args_json: String },
    PersistPreExecClaim { tool_call_id: ToolCallId },
    PersistParkedAndReleaseWorker { turn_id: TurnId },
    DispatchSandboxedTool { tool_call_id: ToolCallId, args_json: String },
    OffloadToArenaOrSpill { tool_call_id: ToolCallId },
    RunAfterToolHooksReverse { tool_call_id: ToolCallId },
    RecordToolSettled { tool_call_id: ToolCallId },
    CommitSeal { step_id: StepId, seal_turn: bool },
    ResetStepArena,
    ReleaseOrDowngradeLease,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepOutcome {
    pub next_phase: StepPhase,
    pub status: StepStatus,
    pub effects: Vec<EffectCommand>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepError {
    InvalidPhaseInput { expected: StepPhase, received: &'static str },
    BudgetHardClampExceeded,
    PreModelHookDenied { hook_name: String },
    AmbiguousToolClaim(ToolCallId),
    MissingActiveLease,
    Ledger(LedgerError),
}

pub struct CoreState {
    pub work_item_id: WorkItemId,
    pub phase: StepPhase,
    pub turn_status: TurnStatus,
    pub active_turn: Option<TurnId>,
    pub active_step: Option<StepId>,
    pub current_attempt_seq: u16,
    pub ledger: SessionLedger,
    pub dedup: DedupIndex,
    pub lease: LeaseState,
}
```

### Nine-Phase State Transition Table

| Phase | Valid `CoreInput` | State Transition and Invariant | Emitted `EffectCommand` / Next Phase |
| :--- | :--- | :--- | :--- |
| **1. Deduplicate and Fence** | `Submit` or `ResumeParked` | Checks `RequestId` against `DedupIndex` and `committed_seq`. On duplicate, returns cached receipt with zero side effects. Validates active `TurnStatus` and advances to lease acquisition. | `VerifyLeaseAndDedup`; transitions to `Phase2AuditTokenPressure` once `LeaseReady` arrives. |
| **2. Audit Token Pressure** | `LeaseReady { epoch, budget }` | Binds `ActiveLeaseProof` and evaluates `pressure_tokens + shadow_delta_tokens` against soft (`80%`–`85%`) and hard (`90%`) thresholds. | Soft threshold emits `ScheduleAsyncCompaction` and proceeds; `>= 90%` emits `RunSyncCompactionOrRollover` and refuses unbudgeted dispatch. Transitions to `Phase3DeriveStratifiedContext`. |
| **3. Derive Stratified Context** | `CompactionSettled` | Projects immutable Zone 1, append-only Zone 2 (preserving intra-turn `reasoning_content`), cache breakpoint, and volatile Zone 3 from the `SessionEvent` ancestor path. | `ProjectStratifiedContext`; transitions to `Phase4ForwardPreModelHooks`. |
| **4. Forward Pre-Model Hooks** | `ContextProjected` or `PreModelCleared` / `PreModelDenied` | Steps `BeforeModelCall` hooks in forward registration order (`0..H_before`). `PreModelDenied` short-circuits immediately before model invocation and triggers LIFO `DropGuard` unwind. | `RunBeforeModelHooks`; on `PreModelCleared`, emits `StreamModel` and transitions to `Phase5StreamDualChannelInference`. |
| **5. Stream Dual-Channel Inference** | `ModelDelta`, `ModelStreamFinished`, `ModelStreamFault`, or `UserAbort` | Accumulates `reasoning_content` and `visible_text` in separate attempt buffers. Faults append `AuditOnly` `AttemptFailed` and increment `attempt_seq`; user abort sets `interrupted = true` on partial surface prefix. | Emits `EmitSurfaceDelta`. If tool intents exist on finish, transitions to `Phase6GateConcreteArgs`; if terminal assistant reply with zero tools, skips to `Phase9VerifySealReclaim`. |
| **6. Gate Concrete Arguments** | `InterventionResolved` | Evaluates concrete resolved JSON tool arguments (never static AST guesses) under `Deny > Confirm > Guide > Transform > Proceed`. | `EvaluateIntervention`. `Deny` records refusal and advances toward Phase 9/next step; `Guide` merges contextual feedback; `Confirm`, `Proceed`, or `Transform` transitions to `Phase7ParkOrDispatchSandboxed`. |
| **7. Park or Dispatch Sandboxed** | `PreExecClaimPersisted` | Records `ToolCallClaimed` in the ledger **before** external execution starts. When Phase 6 yielded `Confirm` or a child-agent wait, checkpoints `ParkedTurnCheckpoint` and drops resident buffers. | On park: `PersistParkedAndReleaseWorker` (`StepStatus::TurnParked`). On dispatch: `PersistPreExecClaim` then `DispatchSandboxedTool`; transitions to `Phase8SplitOutputAndAfterHooks`. |
| **8. Split Output and After Hooks** | `ToolResult` | Routes rich visuals to surface events; payloads above the inline threshold (`~1,500` tokens) emit `OffloadToArenaOrSpill` leaving bounded head/tail previews and opaque handle IDs. Unwinds `AfterToolCall` hooks in reverse order (`H_after - 1 ..= 0`), including on timeout or cancel. | `OffloadToArenaOrSpill`, `RunAfterToolHooksReverse`, `RecordToolSettled`; transitions to `Phase9VerifySealReclaim`. |
| **9. Verify, Seal, and Reclaim** | `AfterHooksSettled` and `InboxChecked` | Checks `TurnInbox`: a pending `Steer` cancels remaining queued sibling tool calls (`ToolCancelledBySteer`), injects steering, and loops to `Phase2AuditTokenPressure` for the next Step. If claiming completion, checks stop/verification gate. On acceptance, commits `StepSealed`/`TurnSealed`, dismisses lease `DropGuard`, folds intra-turn `reasoning_content` out of cross-turn views, and resets ephemeral Step arena. | `CommitSeal`, `ResetStepArena`, `ReleaseOrDowngradeLease`; sets `StepCompletedContinueTurn` or `TurnCompleted`. |

### Deterministic Replay and Failure Conditions

- **Pure replay contract.** `replay_from_log(records: &[SessionEventRecord], inputs: &[CoreInput]) -> Result<CoreState, ReplayError>` reconstructs `CoreState` identically across runs by consuming recorded `SessionEventRecord` entries and replaying `CoreInput` messages with simulated clock/budget values supplied as inputs.
- **No re-billing or duplicate execution.** During replay, any `Attempt` or `ToolCallId` already paired with `ToolCallSettled` (or `AssistantMessage` / `StepSealed`) is satisfied directly from the recorded ledger result; `step` must never emit a live `StreamModel` or `DispatchSandboxedTool` command for a settled ID.
- **Ambiguous crash guard.** If replay encounters `ToolCallClaimed` without a matching `ToolCallSettled` or `ToolCancelledBySteer`, the kernel halts automatic tool dispatch and surfaces `StepError::AmbiguousToolClaim(ToolCallId)` so recovery enters reconciliation or human confirmation instead of blindly re-running a mutating tool.

Failure conditions for `step`:

- `StepError::InvalidPhaseInput { expected: StepPhase, received: &'static str }`: `CoreInput` does not match the current `StepPhase`.
- `StepError::BudgetHardClampExceeded`: Phase 2 pressure exceeds `90%` and compaction failed to reclaim headroom.
- `StepError::PreModelHookDenied { hook_name }`: Phase 4 hook blocked inference; triggers LIFO unwind.
- `StepError::AmbiguousToolClaim(ToolCallId)`: crash recovery detected an unsettled pre-execution claim.
- `StepError::MissingActiveLease`: state transition requiring ledger write lacked a valid `ActiveLeaseProof`.

## 3. Idempotency Keys, Lease Fencing, Parked Checkpoints, and `ActiveLeaseProof` (`#8`)

Target module: `crates/hexcore-kernel/src/lease.rs`.

### Idempotency and Bounded Deduplication

Every client request carries `request_id: RequestId`. `CoreState` maintains a bounded `DedupIndex` storing `(RequestId, DedupReceipt)` pairs up to capacity `W` (`VecDeque` eviction order paired with a `BTreeMap<RequestId, DedupReceipt>` index) alongside a monotonic `committed_seq: u64` watermark:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DedupReceipt {
    pub accepted_seq: u64,
    pub turn_id: Option<TurnId>,
}

pub struct DedupIndex {
    capacity: usize,
    order: alloc::collections::VecDeque<RequestId>,
    entries: alloc::collections::BTreeMap<RequestId, DedupReceipt>,
    pub committed_seq: u64,
}
```

- Submissions matching an entry in `DedupIndex` or falling below `committed_seq` return the stored `DedupReceipt` (mapped by `hexcore-ports::surface` to `SubmissionReceipt`) immediately in Phase 1 without creating a `Turn`, `Step`, or `Attempt`.
- Evicting the oldest `RequestId` when `len == W` bounds resident deduplication memory strictly to `O(W)`.

### Single-Writer Lease Fencing and `ActiveLeaseProof` Zero-Sized Type

Only one worker may hold write authority over a `WorkItem` at any epoch:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseStatus {
    Unclaimed,
    Active { holder: WorkerId, epoch: u64 },
    Parked { epoch: u64 },
    Fenced { epoch: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaseState {
    pub work_item_id: WorkItemId,
    pub epoch: u64,
    pub status: LeaseStatus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseError {
    AlreadyHeld { holder: WorkerId, epoch: u64 },
    StaleFenceEpoch { expected: u64, actual: u64 },
    LeaseFenced { epoch: u64 },
}

/// Unconstructible outside `hexcore-kernel::lease`.
/// Zero-byte compile-time witness proving single-writer lease validity.
pub struct ActiveLeaseProof {
    _private: (),
}
```

- **Epoch monotonicity.** `claim_lease(&mut self, holder: WorkerId, expected_epoch: u64)` succeeds only when the lease is `Unclaimed` or `Parked` and `expected_epoch == self.epoch`, incrementing `self.epoch` to `self.epoch + 1`, emitting `SessionEvent::LeaseFenced`, and returning a `LeaseGuard` holding `ActiveLeaseProof`.
- **Stale-worker rejection.** Any worker holding a prior `epoch < current_epoch` fails validation with `LeaseError::StaleFenceEpoch { expected, actual }` and cannot mint `ActiveLeaseProof` or call `SessionLedger::append_with_proof(..., _proof: &ActiveLeaseProof)`.
- **Rust `1.100.1` `DropGuard` binding.** `LeaseGuard` wraps `(LeaseHandle, ActiveLeaseProof)` inside `core::mem::DropGuard`. If a `Step` unwinds due to panic, `UserAbort`, `BeforeModelCall` denial, or cancellation, `DropGuard` executes LIFO rollback and transitions the lease to `Fenced` or `Parked` automatically. Only atomic commit in Phase 9 calls `core::mem::DropGuard::dismiss` after writing `StepSealed` and downgrading or releasing the writer lock.

### Pre-Execution Claims and Crash-Recovery Fault Matrix

| Crash Point in Execution | Ledger State on Restart | Required Kernel Recovery Action | Re-Execution Policy |
| :--- | :--- | :--- | :--- |
| **Before `ToolCallClaimed`** | `UserMessage` / `AssistantMessage` only | Restart `Step` under `epoch + 1` or resume from Phase 6 | Safe to re-evaluate arguments and mint new claim. |
| **After `ToolCallClaimed`, before `ToolCallSettled`** | `ToolCallClaimed` present; no `ToolCallSettled` | Surface `AmbiguousToolClaim(ToolCallId)` | **Refuses blind re-execution** unless explicit reconcile or idempotency confirmation resolves it. |
| **After `ToolCallSettled`, before `StepSealed`** | `ToolCallClaimed` + `ToolCallSettled` present | Replay recorded `ToolExecutionResult` into Phase 8/9 | **Never re-runs tool**; completes hooks and seals step. |
| **After `StepSealed`** | `StepSealed` committed; `DedupIndex` updated | Return cached `SubmissionReceipt` on redelivery | Fully idempotent no-op. |

### Zero-Thread Parked-Turn Checkpoints

When Phase 7 encounters `InterventionVerdict::Confirm` or a child-agent wait, the kernel transitions the turn to `TurnStatus::Parked` with zero resident worker threads:

```rust
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParkReason {
    HumanConfirm { tool_call_id: ToolCallId, prompt_digest: [u8; 32] },
    ChildAgent { child_work_item: WorkItemId },
    ExternalSignal { signal_key: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParkedTurnCheckpoint {
    pub work_item_id: WorkItemId,
    pub turn_id: TurnId,
    pub step_id: StepId,
    pub step_seq: u32,
    pub resume_phase: StepPhase,
    pub reason: ParkReason,
    pub pending_tool_call: Option<ToolCallId>,
    pub queued_sibling_tools: Vec<ToolCallId>,
    pub checkpoint_epoch: u64,
}
```

Parking persists `TurnParked` + `ParkedTurnCheckpoint`, releases the active `LeaseGuard` (freeing the ephemeral Step arena and OS thread), and resumes only when a matching `CoreInput::ResumeParked(ParkResolution)` claims a fresh `epoch + 1` `ActiveLeaseProof`.

## 4. Driving Queue Ports, Inbox Rules, and Snapshot-Delta Resync (`#9`)

Target module: `crates/hexcore-ports/src/surface.rs`.

All external surfaces (terminal UI, IDE JSON-RPC, MCP server, Swarm inbox, headless CI) drive the runtime exclusively through bounded `SubmissionPort` and `EventStreamPort` traits without importing `CoreState` internals.

### `SubmissionPort` and Bounded Backpressure

```rust
use hexcore_kernel::ledger::{EventId, RequestId, TurnId, WorkItemId};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmissionKind {
    NewTurn { text: String },
    Steer { text: String },
    FollowUp { text: String },
    ResolvePark { turn_id: TurnId, approved: bool, note: Option<String> },
    AbortTurn { turn_id: TurnId },
    ForkSession { from_event: EventId },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Submission {
    pub request_id: RequestId,
    pub work_item_id: WorkItemId,
    pub kind: SubmissionKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubmissionReceipt {
    pub request_id: RequestId,
    pub accepted_seq: u64,
    pub lane: InboxLane,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InboxLane {
    ImmediateTurn,
    Steer,
    FollowUp,
    Control,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueDepth {
    pub len: usize,
    pub capacity: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmissionError {
    QueueFull { lane: InboxLane, capacity: usize },
    TurnInProgress { active_turn: TurnId },
    NoActiveTurnForSteer,
    InvalidParkResolution { turn_id: TurnId },
    EmptyPayload,
}

pub trait SubmissionPort {
    fn submit(&mut self, submission: Submission) -> Result<SubmissionReceipt, SubmissionError>;
    fn queue_depth(&self, lane: InboxLane) -> QueueDepth;
}
```

Bounded capacity `Q_sub` prevents unbounded queue growth under bursty clients: when `len == capacity`, `submit` returns `Err(SubmissionError::QueueFull)` synchronously without allocating or blocking.

### Steering vs. Follow-Up Inbox State Rules

| `TurnStatus` | `NewTurn` | `Steer` | `FollowUp` | `ResolvePark` | `AbortTurn` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Idle` / `Sealed` / `Interrupted`** | Starts new `Turn` immediately. | `Err(NoActiveTurnForSteer)` | Starts new `Turn` immediately (or queues if starting). | `Err(InvalidParkResolution)` | No-op / `Err`. |
| **`Active`** | `Err(TurnInProgress)` | Enqueued in `Steer` lane; claimed immediately after active tool settles in Phase 8->9, cancelling queued sibling tools (`ToolCancelledBySteer`) and entering next `Step`. | Enqueued in FIFO `FollowUp` lane; held until current `Turn` reaches `TurnSealed`, then starts next `Turn`. | `Err(InvalidParkResolution)` | Sets `interrupted = true` on partial surface stream; aborts Step and unwinds hooks LIFO. |
| **`Parked`** | `Err(TurnInProgress)` | Enqueued in `Steer` lane; delivered upon resume before queued siblings. | Enqueued in FIFO `FollowUp` lane; waits for resumed `Turn` to seal. | Resumes parked Turn under fresh `epoch + 1` lease. | Cancels parked checkpoint and marks Turn `Interrupted`. |

### `EventStreamPort` and Stateless Snapshot-Delta Resync

```rust
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequencedEvent {
    pub seq: u64,
    pub work_item_id: WorkItemId,
    pub payload: SurfaceEvent,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SurfaceEvent {
    TurnStarted { turn_id: TurnId },
    ReasoningDelta { turn_id: TurnId, delta: String },
    TextDelta { turn_id: TurnId, delta: String },
    ToolProgress { tool_call_id: hexcore_kernel::ledger::ToolCallId, preview: String },
    TurnParked { turn_id: TurnId, reason_summary: String },
    TurnFinished { turn_id: TurnId, status: hexcore_kernel::ledger::TurnStatus },
    BackpressureNotice { dropped_or_lagged: u64 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfaceSnapshot {
    pub snapshot_seq: u64,
    pub work_item_id: WorkItemId,
    pub turn_status: hexcore_kernel::ledger::TurnStatus,
    pub active_head: Option<EventId>,
    pub visible_records: Vec<hexcore_kernel::ledger::SessionEventRecord>,
}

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamError {
    UnknownWorkItem(WorkItemId),
    InvalidCursor { requested_seq: u64, head_seq: u64 },
}

pub trait EventStreamPort {
    fn snapshot(&self, work_item_id: WorkItemId) -> Result<SurfaceSnapshot, StreamError>;
    fn poll_deltas(
        &mut self,
        work_item_id: WorkItemId,
        since_seq: u64,
        max_batch: usize,
    ) -> Result<DeltaBatch, StreamError>;
}
```

- **Monotonic sequence numbers.** Each emitted `SequencedEvent` carries a strictly increasing `seq` (`1, 2, 3, ...`) per `WorkItem`.
- **Stateless resync under bounded buffer eviction.** The stream buffer retains at most `Q_evt` recent deltas. If a disconnected or lagging surface requests `since_seq < earliest_retained_seq - 1`, `poll_deltas` returns `DeltaBatch::SnapshotRequired` instead of silently dropping events or allocating unbounded history. The client calls `snapshot()` to obtain `(snapshot_seq, visible_records)` and resumes polling with `since_seq = snapshot_seq`.

## 5. Rust `1.100.1` Compile-Time Safety and Cross-Epic Alignment

- **Private-field ZST proof (`ActiveLeaseProof`).** Constructing `ActiveLeaseProof` only inside `hexcore-kernel::lease` makes un-leased ledger writes a compile-time error across `hexcore-kernel`, `hexcore-ports`, and all adapters.
- **Standard `core::mem::DropGuard` with `dismiss`.** Binds single-writer lease revocation and staged step-claim rollback to lexical and unwind lifetimes without external scope-guard crates.
- **Universal Never type (`!`).** Enables infallible kernel projection views and diverging abort/park exits (`Result<T, !>`) to share unified seam signatures in `hexcore-ports` without dead error branches.
- **Epic `#10` (`context/`) Phase B alignment.** `CoreInput::ContextProjected::zone1_prefix_hash: u64` matches `SessionPrefix::prefix_hash: u64` (FNV-1a 64-bit). In Phase B, `SessionEvent::AssistantMessage` either stores `PortableThinking` from `hexcore-kernel::context::reasoning` directly or exposes `(reasoning_content, origin_family, opaque_signature, redacted)` for lossless `PortableThinking` projection; compaction commits route through `SessionLedger::append_with_proof` using `SessionEvent::CompactionCommitted` and `SessionEvent::CompactionSummary`.

## 6. Time and Space Complexity

Let:
- `N` = total `SessionEventRecord` entries in a `WorkItem` ledger.
- `D` = active ancestor branch depth (`D <= N`).
- `K` = tool calls proposed in a single `Step`.
- `H` = registered `BeforeModelCall` or `AfterToolCall` hooks (`H = H_before + H_after`).
- `W` = bounded `DedupIndex` window capacity.
- `Q_sub`, `Q_evt` = bounded capacities of `SubmissionPort` and `EventStreamPort` rings.
- `B` = byte size of a streamed model delta or tool result payload.

| Operation | Worst-Case Time | Amortized Time | Space / Allocation Behavior |
| :--- | :--- | :--- | :--- |
| **Ledger append (`append_with_proof`)** | `O(1)` (with contiguous `EventId` slot index) or `O(log N)` | `O(1)` | `O(B)` for the single new event payload; zero mutation or cloning of prior records. |
| **Active branch walk (`active_branch`)** | `O(D)` | `O(D)` | `O(D)` references/IDs; unbranched sibling subtrees are never traversed or cloned. |
| **Session fork (`ForkSeedBoundary`)** | `O(1)` | `O(1)` | `O(1)` header + boundary record referencing `end_seed_event_id` without copying parent history. |
| **Idempotency check (`DedupIndex`)** | `O(log W)` | `O(log W)` (or `O(1)` with hash index) | Strictly bounded `O(W)` resident entries via FIFO eviction on capacity `W`. |
| **Lease claim / fence (`claim_lease`)** | `O(1)` | `O(1)` | `O(1)`; `ActiveLeaseProof` is a zero-byte (`0 B`) ZST. |
| **Single `step(&mut CoreState, CoreInput)`** | `O(H + K + B)` | `O(1)` per delta; `O(H + K + B)` per full Step | `O(B)` intra-step attempt/tool buffers, reclaimed in `O(1)` when Phase 9 seals and resets the Step arena. |
| **Deterministic log replay (`replay_from_log`)** | `O(N + sum(H + K) + total_B)` | `O(N)` events | `O(D + W)` active state; zero external allocations or LLM/tool invocations. |
| **Submission enqueue (`SubmissionPort::submit`)** | `O(1)` | `O(1)` | Bounded `O(Q_sub)`; rejects synchronously with `QueueFull` at capacity. |
| **Delta poll (`EventStreamPort::poll_deltas`)** | `O(min(max_batch, Q_evt))` | `O(batch)` | Bounded `O(Q_evt)` retained ring; triggers `SnapshotRequired` (`O(D)` snapshot) if cursor falls behind `earliest_retained_seq`. |
