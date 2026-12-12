#![forbid(unsafe_code)]

//! Driven durability port for append-only `SessionEventRecord` frames, Phase 7
//! pre-execution tool claims, and zero-thread `ParkedTurnCheckpoint` recovery.
//!
//! Keeps `hexcore-kernel` pure Sans-I/O while binding `EffectCommand::PersistPreExecClaim`
//! and `EffectCommand::PersistParkedAndReleaseWorker` to an object-safe storage seam
//! compatible with `hexcore_kernel::step::replay_from_log`.
//!
//! Time complexity: defined per implementation (`O(B_frame)` append, `O(log C_open)` claim check).
//! Space complexity: `O(C_open)` in-memory unsettled claim index.

use alloc::string::String;
use alloc::vec::Vec;

use hexcore_kernel::lease::ParkedTurnCheckpoint;
use hexcore_kernel::ledger::{
    CompositeEntryId, EventId, SessionEventRecord, ToolCallId, WorkItemId,
};

/// Durable Phase 7 pre-execution claim keyed on `(work_item_id, slot)` to prevent
/// blind re-execution of non-idempotent side effects across crashes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreExecClaimRecord {
    pub work_item_id: WorkItemId,
    pub slot: CompositeEntryId,
    pub tool_call_id: ToolCallId,
    pub tool_name: String,
    pub args_hash: [u8; 32],
    pub settled: bool,
}

/// Complete crash-recovery state loaded for a `WorkItemId` prior to `replay_from_log`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LedgerRecoveryBundle {
    pub events: Vec<SessionEventRecord>,
    pub open_claims: Vec<PreExecClaimRecord>,
    pub parked_checkpoint: Option<ParkedTurnCheckpoint>,
}

/// Errors returned by [`LedgerStorePort`] adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LedgerStoreError {
    Io(String),
    CorruptRecord {
        seq: u64,
        detail: String,
    },
    DuplicateConflictingClaim {
        work_item_id: WorkItemId,
        slot: CompositeEntryId,
    },
}

/// Object-safe driven port persisting `SessionLedger` events, pre-exec tool claims,
/// and zero-thread parked turn checkpoints.
pub trait LedgerStorePort: Send + Sync {
    /// Appends committed `SessionEventRecord` entries not yet persisted for `work_item_id`.
    fn append_events(
        &mut self,
        work_item_id: WorkItemId,
        records: &[SessionEventRecord],
    ) -> Result<Option<EventId>, LedgerStoreError>;

    /// Persists a Phase 7 pre-execution tool claim before dispatching into the sandbox.
    ///
    /// Returns `Ok(true)` if newly written, `Ok(false)` if an identical `(work_item_id, slot, args_hash)`
    /// claim already exists, or `Err(DuplicateConflictingClaim)` if a conflicting `args_hash`
    /// was already claimed for the same slot.
    fn persist_pre_exec_claim(
        &mut self,
        claim: PreExecClaimRecord,
    ) -> Result<bool, LedgerStoreError>;

    /// Marks an open pre-exec claim settled once Phase 8 records `ToolCallSettled`.
    fn mark_claim_settled(
        &mut self,
        work_item_id: WorkItemId,
        tool_call_id: ToolCallId,
    ) -> Result<(), LedgerStoreError>;

    /// Saves or clears (`None`) the active `ParkedTurnCheckpoint` for `work_item_id`.
    fn save_parked_checkpoint(
        &mut self,
        work_item_id: WorkItemId,
        checkpoint: Option<&ParkedTurnCheckpoint>,
    ) -> Result<(), LedgerStoreError>;

    /// Loads persisted events, unsettled pre-exec claims, and any parked checkpoint.
    fn load_recovery_bundle(
        &self,
        work_item_id: WorkItemId,
    ) -> Result<LedgerRecoveryBundle, LedgerStoreError>;
}
