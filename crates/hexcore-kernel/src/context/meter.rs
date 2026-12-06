//! Provider-anchored Token Meter, dual-watermark compaction (`80%–85%` async,
//! `90%` hard clamp), and fail-closed world-state rollover (`#13`).
//!
//! Time complexity: `O(1)` per delta update, provider anchor, and watermark check.
//! Space complexity: `O(1)` for meter state (`AtomicU64` mirror).

use alloc::string::String;
use alloc::vec::Vec;
use core::mem::DropGuard;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::context::zones::ContextError;
use crate::lease::ActiveLeaseProof;
use crate::ledger::{EventId, EventVisibility, SessionEvent, SessionEventRecord, SessionLedger};
use crate::step::TokenBudgetSnapshot;

/// Configuration governing usable context headroom and compaction watermarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenBudgetConfig {
    pub context_window_tokens: u64,
    pub output_reserve_tokens: u64,
    pub safety_margin_tokens: u64,
    /// Soft watermark percentage in `[80, 85]` (default `80`).
    pub soft_watermark_pct: u8,
    /// Hard clamp percentage (default `90`).
    pub hard_clamp_pct: u8,
    /// Conservative UTF-8 bytes-per-token divisor for `O(1)` shadow-pricing (default `3`).
    pub shadow_bytes_per_token: u32,
}

impl Default for TokenBudgetConfig {
    fn default() -> Self {
        Self {
            context_window_tokens: 200_000,
            output_reserve_tokens: 16_384,
            safety_margin_tokens: 4_096,
            soft_watermark_pct: 80,
            hard_clamp_pct: 90,
            shadow_bytes_per_token: 3,
        }
    }
}

impl TokenBudgetConfig {
    /// Computes usable input budget in tokens.
    #[must_use]
    pub const fn usable_input_tokens(&self) -> u64 {
        self.context_window_tokens
            .saturating_sub(self.output_reserve_tokens)
            .saturating_sub(self.safety_margin_tokens)
    }

    /// Validates watermark invariants (`80 <= soft <= 85`, `soft < hard <= 100`, non-zero budget).
    pub const fn validate(&self) -> Result<(), ContextError> {
        if self.usable_input_tokens() == 0
            || self.soft_watermark_pct < 80
            || self.soft_watermark_pct > 85
            || self.hard_clamp_pct <= self.soft_watermark_pct
            || self.hard_clamp_pct > 100
            || self.shadow_bytes_per_token == 0
        {
            return Err(ContextError::InvalidBudgetConfig);
        }
        Ok(())
    }
}

/// Pure Sans-I/O meter state held inside the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct TokenMeterState {
    pub compaction_epoch: u64,
    pub anchor_seq: u64,
    pub anchored_pressure_tokens: u64,
    pub pending_delta_bytes: u64,
}

impl TokenMeterState {
    /// Constant-time `O(1)` shadow-priced token delta over unmeasured bytes.
    #[must_use]
    pub const fn shadow_delta_tokens(&self, shadow_bytes_per_token: u32) -> u64 {
        let divisor = if shadow_bytes_per_token == 0 {
            1
        } else {
            shadow_bytes_per_token as u64
        };
        self.pending_delta_bytes.div_ceil(divisor)
    }

    /// Constant-time `O(1)` effective token estimate from anchored pressure plus shadow deltas.
    #[must_use]
    pub const fn effective_tokens(&self, shadow_bytes_per_token: u32) -> u64 {
        self.anchored_pressure_tokens
            .saturating_add(self.shadow_delta_tokens(shadow_bytes_per_token))
    }

    /// Projects [`TokenBudgetSnapshot`] for `CoreInput::LeaseReady`.
    #[must_use]
    pub const fn to_budget_snapshot(&self, config: &TokenBudgetConfig) -> TokenBudgetSnapshot {
        TokenBudgetSnapshot {
            usable_input_tokens: config.usable_input_tokens(),
            pressure_tokens: self.anchored_pressure_tokens,
            shadow_delta_tokens: self.shadow_delta_tokens(config.shadow_bytes_per_token),
        }
    }

    /// Anchors on provider-reported `pressure_tokens` at `response_seq`.
    pub fn record_provider_anchor(
        &mut self,
        response_seq: u64,
        pressure_tokens: u64,
        uncovered_delta_bytes: u64,
    ) {
        if response_seq >= self.anchor_seq {
            self.anchor_seq = response_seq;
            self.anchored_pressure_tokens = pressure_tokens;
            self.pending_delta_bytes = uncovered_delta_bytes;
        }
    }

    /// Accumulates unmeasured delta bytes in `O(1)` time.
    pub const fn add_delta_bytes(&mut self, delta_bytes: u64) {
        self.pending_delta_bytes = self.pending_delta_bytes.saturating_add(delta_bytes);
    }
}

/// Lock-free atomic snapshot mirror for surface telemetry and soft-watermark polling.
pub struct AtomicTokenMeter {
    packed: AtomicU64,
}

impl Default for AtomicTokenMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicTokenMeter {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            packed: AtomicU64::new(0),
        }
    }

    /// Publishes `(epoch, anchored_pressure, shadow_delta)` in one release store.
    pub fn publish(&self, epoch: u64, anchored: u64, shadow_delta: u64) {
        let e = (epoch & 0xFFFF) << 48;
        let a = (anchored.min(0xFF_FFFF) & 0xFF_FFFF) << 24;
        let s = shadow_delta.min(0xFF_FFFF) & 0xFF_FFFF;
        self.packed.store(e | a | s, Ordering::Release);
    }

    /// Loads `(epoch_low16, anchored_pressure, shadow_delta)` atomically.
    #[must_use]
    pub fn load(&self) -> (u16, u32, u32) {
        let v = self.packed.load(Ordering::Acquire);
        let epoch = ((v >> 48) & 0xFFFF) as u16;
        let anchored = ((v >> 24) & 0xFF_FFFF) as u32;
        let shadow = (v & 0xFF_FFFF) as u32;
        (epoch, anchored, shadow)
    }
}

/// Phase 2 dual-watermark decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatermarkDecision {
    Proceed {
        effective_tokens: u64,
        headroom_tokens: u64,
    },
    ScheduleAsyncCompaction {
        anchor_seq: u64,
        epoch: u64,
        effective_tokens: u64,
        headroom_tokens: u64,
    },
    EnforceHardClamp {
        effective_tokens: u64,
        hard_threshold: u64,
    },
}

/// Evaluates `meter` against `config` watermarks (`80%–85%` soft, `90%` hard).
pub fn evaluate_watermark(
    config: &TokenBudgetConfig,
    meter: &TokenMeterState,
) -> Result<WatermarkDecision, ContextError> {
    config.validate()?;
    let usable = config.usable_input_tokens();
    let soft_threshold = usable.saturating_mul(u64::from(config.soft_watermark_pct)) / 100;
    let hard_threshold = usable.saturating_mul(u64::from(config.hard_clamp_pct)) / 100;
    let effective_tokens = meter.effective_tokens(config.shadow_bytes_per_token);
    let headroom_tokens = usable.saturating_sub(effective_tokens);

    if effective_tokens >= hard_threshold {
        Ok(WatermarkDecision::EnforceHardClamp {
            effective_tokens,
            hard_threshold,
        })
    } else if effective_tokens >= soft_threshold {
        Ok(WatermarkDecision::ScheduleAsyncCompaction {
            anchor_seq: meter.anchor_seq,
            epoch: meter.compaction_epoch,
            effective_tokens,
            headroom_tokens,
        })
    } else {
        Ok(WatermarkDecision::Proceed {
            effective_tokens,
            headroom_tokens,
        })
    }
}

/// Lease-locked compaction artifact persisted as `CompactionSummary` + `CompactionCommitted`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactionNode {
    pub epoch: u64,
    pub covered_through_event: EventId,
    pub covered_through_seq: u64,
    pub summary_utf8: String,
    pub summary_tokens_estimate: u64,
}

/// Structured handoff seed emitted when `90%` hard clamp triggers a clean world-state rollover.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RolloverSeed {
    pub parent_branch_tip_seq: u64,
    pub active_objective: String,
    pub modified_paths: Vec<String>,
    pub open_handle_ids: Vec<u64>,
    pub pending_checks: Vec<String>,
}

/// Recovery outcome when `evaluate_watermark` hits the `90%` hard clamp.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HardClampOutcome {
    SpliceSummary {
        node: CompactionNode,
        projected_tokens: u64,
    },
    RolloverWorldState {
        seed: RolloverSeed,
        projected_tokens: u64,
    },
}

/// Enforces fail-closed `90%` budget clamping: tries mid-turn summary splicing first, then clean
/// world-state rollover, failing closed with `ContextError::BudgetExhausted` if over budget.
pub fn resolve_hard_clamp(
    config: &TokenBudgetConfig,
    candidate_splice: Option<(CompactionNode, u64)>,
    candidate_rollover: Option<(RolloverSeed, u64)>,
    current_effective_tokens: u64,
) -> Result<HardClampOutcome, ContextError> {
    config.validate()?;
    let usable = config.usable_input_tokens();
    let hard_threshold = usable.saturating_mul(u64::from(config.hard_clamp_pct)) / 100;

    if let Some((_, projected_tokens)) = candidate_splice.as_ref()
        && *projected_tokens < hard_threshold
        && *projected_tokens <= usable
        && let Some((node, projected_tokens)) = candidate_splice
    {
        return Ok(HardClampOutcome::SpliceSummary {
            node,
            projected_tokens,
        });
    }

    if let Some((_, projected_tokens)) = candidate_rollover.as_ref()
        && *projected_tokens < hard_threshold
        && *projected_tokens <= usable
        && let Some((seed, projected_tokens)) = candidate_rollover
    {
        return Ok(HardClampOutcome::RolloverWorldState {
            seed,
            projected_tokens,
        });
    }

    let worst_tokens = candidate_rollover
        .map(|(_, t)| t)
        .or_else(|| candidate_splice.map(|(_, t)| t))
        .unwrap_or(current_effective_tokens);
    Err(ContextError::BudgetExhausted {
        effective_tokens: worst_tokens,
        usable_budget: usable,
    })
}

/// Commits a monotonic lease-locked `CompactionNode` into `SessionLedger` and updates `meter`
/// transactionally via `DropGuard`.
pub fn commit_compaction(
    ledger: &mut SessionLedger,
    meter: &mut TokenMeterState,
    node: CompactionNode,
    current_covered_seq: u64,
    lease: &ActiveLeaseProof,
) -> Result<EventId, ContextError> {
    if node.epoch != meter.compaction_epoch || node.covered_through_seq <= current_covered_seq {
        return Err(ContextError::StaleCompactionRejected {
            epoch: node.epoch,
            covered_through_seq: node.covered_through_seq,
        });
    }

    let prev_meter = *meter;
    let mut staged = DropGuard::new((meter, prev_meter), |(m, prev)| {
        *m = prev;
    });
    staged.0.compaction_epoch = node.epoch.saturating_add(1);
    staged.0.anchor_seq = node.covered_through_seq;
    staged.0.anchored_pressure_tokens = node.summary_tokens_estimate;
    staged.0.pending_delta_bytes = 0;

    let summary_id = ledger.next_event_id();
    let summary_rec = SessionEventRecord {
        id: summary_id,
        parent_id: ledger.active_head,
        seq: ledger.len() as u64,
        turn_id: None,
        step_id: None,
        composite_id: None,
        visibility: EventVisibility::Surface,
        kind: SessionEvent::CompactionSummary {
            summary_text: node.summary_utf8,
            covered_through_event: node.covered_through_event,
        },
    };
    if ledger.append_with_proof(summary_rec, lease).is_err() {
        return Err(ContextError::LedgerAppendFailed);
    }

    let commit_id = ledger.next_event_id();
    let commit_rec = SessionEventRecord {
        id: commit_id,
        parent_id: ledger.active_head,
        seq: ledger.len() as u64,
        turn_id: None,
        step_id: None,
        composite_id: None,
        visibility: EventVisibility::AuditOnly,
        kind: SessionEvent::CompactionCommitted {
            covered_through_event: node.covered_through_event,
            summary_event_id: summary_id,
            pressure_tokens: node.summary_tokens_estimate,
        },
    };
    if ledger.append_with_proof(commit_rec, lease).is_err() {
        return Err(ContextError::LedgerAppendFailed);
    }

    let _ = DropGuard::dismiss(staged);
    Ok(commit_id)
}
