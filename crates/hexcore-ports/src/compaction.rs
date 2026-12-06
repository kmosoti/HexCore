#![forbid(unsafe_code)]

//! Driven compaction port and kernel-to-wire stratified prompt bridge (`#13`).
//!
//! Time complexity: `O(B)` for `to_wire_prompt` conversion, `O(N_e)` per compaction span.
//! Space complexity: `O(B)` for serialized prompt buffers.

use core::alloc::Allocator;

use hexcore_kernel::context::{
    CompactionNode, DerivedTurnEntry, StratifiedContext, TokenBudgetConfig, TokenMeterState,
    WatermarkDecision, evaluate_watermark,
};

use crate::model::{ModelStreamDelta, StratifiedPrompt};

/// Driven port implemented by cache-preserving or auxiliary-model compaction adapters.
pub trait CompactionPort {
    type Err;

    /// Summarizes `events_to_fold` (optionally extending `prior_summary` in place)
    /// into a lease-locked [`CompactionNode`] bounded by `target_max_tokens`.
    fn summarize_span(
        &mut self,
        prior_summary: Option<&str>,
        events_to_fold: &[DerivedTurnEntry],
        target_max_tokens: u64,
    ) -> Result<CompactionNode, Self::Err>;
}

/// Converts a kernel [`StratifiedContext`] into a [`StratifiedPrompt`] ready for
/// [`crate::model::ModelStreamPort`].
#[must_use]
pub fn to_wire_prompt<A: Allocator>(
    ctx: &StratifiedContext<A>,
    max_output_tokens: u32,
    attempt_id: u64,
) -> StratifiedPrompt {
    let parts = ctx.encode_wire_parts(max_output_tokens, attempt_id);
    StratifiedPrompt {
        zone1_immutable_prefix: parts.zone1_immutable_prefix,
        zone2_event_surface: parts.zone2_event_surface,
        cache_breakpoint_id: parts.cache_breakpoint_id,
        zone3_volatile_tail: parts.zone3_volatile_tail,
        max_output_tokens: parts.max_output_tokens,
        attempt_id: parts.attempt_id,
    }
}

/// Anchors [`TokenMeterState`] directly from [`ModelStreamDelta::UsageTelemetry`]
/// and returns the resulting [`WatermarkDecision`].
pub fn anchor_usage_and_check_watermark(
    config: &TokenBudgetConfig,
    meter: &mut TokenMeterState,
    response_seq: u64,
    telemetry: &ModelStreamDelta,
    uncovered_delta_bytes: u64,
) -> Result<Option<WatermarkDecision>, hexcore_kernel::context::ContextError> {
    let ModelStreamDelta::UsageTelemetry {
        pressure_tokens, ..
    } = telemetry
    else {
        return Ok(None);
    };
    meter.record_provider_anchor(response_seq, *pressure_tokens, uncovered_delta_bytes);
    evaluate_watermark(config, meter).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_kernel::context::{
        CoreToolDescriptor, McpNamespaceDigest, ProjectionConfig, RuleOverflowPolicy,
        SessionPrefix, VolatileTail, project_context,
    };
    use hexcore_kernel::lease::LeaseState;
    use hexcore_kernel::ledger::{
        EventId, EventVisibility, SessionEvent, SessionEventRecord, SessionLedger, TurnId,
        TurnStatus, WorkItemId, WorkerId,
    };

    struct StubCompactor;
    impl CompactionPort for StubCompactor {
        type Err = core::convert::Infallible;

        fn summarize_span(
            &mut self,
            prior_summary: Option<&str>,
            events_to_fold: &[DerivedTurnEntry],
            _target_max_tokens: u64,
        ) -> Result<CompactionNode, Self::Err> {
            let prefix = prior_summary.unwrap_or("seed");
            Ok(CompactionNode {
                epoch: 0,
                covered_through_event: EventId(1),
                covered_through_seq: events_to_fold.len() as u64,
                summary_utf8: format!("{prefix}:folded({})", events_to_fold.len()),
                summary_tokens_estimate: 120,
            })
        }
    }

    #[test]
    fn wire_bridge_and_usage_anchor_integrate_kernel_and_ports() {
        let work_item = WorkItemId(9);
        let mut ledger = SessionLedger::new(work_item);
        let mut lease = LeaseState::new(work_item);
        let guard = lease.claim_lease(WorkerId(1), 0).expect("lease");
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
                        work_item_id: work_item,
                        schema_version: 1,
                    },
                },
                guard.proof(),
            )
            .expect("header");
        ledger
            .append_with_proof(
                SessionEventRecord {
                    id: EventId(2),
                    parent_id: Some(EventId(1)),
                    seq: 1,
                    turn_id: Some(TurnId(1)),
                    step_id: None,
                    composite_id: None,
                    visibility: EventVisibility::Surface,
                    kind: SessionEvent::UserMessage {
                        content: "Check status".into(),
                    },
                },
                guard.proof(),
            )
            .expect("user");

        let zone1 = SessionPrefix::new(
            "id".into(),
            "posture".into(),
            &["rules"],
            RuleOverflowPolicy::Reject,
            vec![CoreToolDescriptor {
                name: "read".into(),
                canonical_schema_json: "{}".into(),
            }],
            vec![McpNamespaceDigest {
                namespace: "fs".into(),
                tool_count: 1,
                schema_sha256: [1u8; 32],
                summary: "filesystem".into(),
            }],
        )
        .expect("zone1");

        let ctx = project_context(
            &ledger,
            &zone1,
            Some(TurnId(1)),
            TurnStatus::Active,
            VolatileTail::default(),
            &ProjectionConfig::default(),
        )
        .expect("project");
        let wire = to_wire_prompt(&ctx, 1024, 1);
        assert!(wire.total_bytes() > 0);

        let cfg = TokenBudgetConfig {
            context_window_tokens: 1_000,
            output_reserve_tokens: 100,
            safety_margin_tokens: 100,
            ..Default::default()
        };
        let mut meter = TokenMeterState::default();
        let telemetry = ModelStreamDelta::UsageTelemetry {
            input_tokens: 500,
            cached_input_tokens: 160,
            output_tokens: 40,
            reasoning_tokens: 10,
            pressure_tokens: 660,
        };
        let decision = anchor_usage_and_check_watermark(&cfg, &mut meter, 1, &telemetry, 0)
            .expect("watermark")
            .expect("usage event");
        assert!(matches!(
            decision,
            WatermarkDecision::ScheduleAsyncCompaction {
                effective_tokens: 660,
                ..
            }
        ));

        let mut compactor = StubCompactor;
        let node = compactor
            .summarize_span(Some("prev"), &ctx.zone2_entries, 200)
            .expect("infallible");
        assert_eq!(node.summary_utf8, "prev:folded(1)");

        guard.commit(&mut lease).expect("commit lease");
    }
}
