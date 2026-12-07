//! Token pricing schedule and lock-free CAS nano-USD budget reservation helpers.
//!
//! Time complexity: `O(1)` per cost computation and expected `O(1)` CAS loop per reservation.
//! Space complexity: `O(1)`.

use std::sync::atomic::{AtomicU64, Ordering};

/// Token pricing schedule in nano-USD per token (1 USD / 1M tokens = 1,000 nUSD/token).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PricingSchedule {
    pub input_nusd_per_token: u64,
    pub cached_input_nusd_per_token: u64,
    pub output_nusd_per_token: u64,
}

impl PricingSchedule {
    /// NVIDIA Nemotron 3.5 Lightning 30B A3B (`$0.05` in / `$0.01` cached / `$0.20` out per 1M).
    #[must_use]
    pub const fn nemotron_3_5_lightning() -> Self {
        Self {
            input_nusd_per_token: 50,
            cached_input_nusd_per_token: 10,
            output_nusd_per_token: 200,
        }
    }

    /// Computes exact nano-USD cost for a token usage telemetry record (`O(1)`).
    #[must_use]
    pub const fn cost_nusd(
        self,
        input_tokens: u64,
        cached_input_tokens: u64,
        output_tokens: u64,
    ) -> u64 {
        let uncached = input_tokens.saturating_sub(cached_input_tokens);
        uncached
            .saturating_mul(self.input_nusd_per_token)
            .saturating_add(cached_input_tokens.saturating_mul(self.cached_input_nusd_per_token))
            .saturating_add(output_tokens.saturating_mul(self.output_nusd_per_token))
    }
}

/// Atomically reserves up to `desired_reserve` nano-USD against `limit` using a lock-free CAS loop.
///
/// Returns `Some(0)` when `limit == 0` (unlimited budget), or `None` when remaining budget is
/// exhausted below `min_reserve` (after at least one turn has been charged).
pub fn try_reserve_budget_nusd(
    spent: &AtomicU64,
    limit: u64,
    desired_reserve: u64,
    min_reserve: u64,
) -> Option<u64> {
    if limit == 0 {
        return Some(0);
    }
    loop {
        let cur = spent.load(Ordering::Acquire);
        let rem = limit.checked_sub(cur)?;
        if rem == 0 {
            return None;
        }
        let alloc = if rem >= desired_reserve {
            desired_reserve
        } else if rem >= min_reserve || cur == 0 {
            rem
        } else {
            return None;
        };
        if spent
            .compare_exchange_weak(cur, cur + alloc, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return Some(alloc);
        }
    }
}

/// Reconciles an earlier `reserved` nano-USD grant with the `actual` turn cost.
pub fn reconcile_budget_nusd(spent: &AtomicU64, limit: u64, reserved: u64, actual: u64) {
    if limit == 0 {
        spent.fetch_add(actual, Ordering::AcqRel);
        return;
    }
    if actual <= reserved {
        spent.fetch_sub(reserved - actual, Ordering::AcqRel);
    } else {
        spent.fetch_add(actual - reserved, Ordering::AcqRel);
    }
}
