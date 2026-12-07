#![forbid(unsafe_code)]

//! Driven compaction port and kernel-to-wire stratified prompt bridge (`#13`).
//!
//! Time complexity: `O(B)` for `to_wire_prompt` conversion, `O(N_e)` per compaction span.
//! Space complexity: `O(B)` for serialized prompt buffers.

use core::alloc::Allocator;

pub use hexcore_kernel::context::{CompactionNode, DerivedTurnEntry};
use hexcore_kernel::context::{
    ModelDialect, ProjectedReasoning, StratifiedContext, TokenBudgetConfig, TokenMeterState,
    ToolOutputView, WatermarkDecision, evaluate_watermark,
};
pub use hexcore_kernel::ledger::{EventId, TurnId};

use crate::model::{
    ModelPortError, ModelStreamDelta, ProjectedMessage, SamplingPolicy, StochasticModelPort,
    StochasticReceipt, StratifiedPrompt, StructuredPromptView, ToolCallRecord, ToolChoiceMode,
    ToolSpec,
};

/// Input payload for [`SpanCompressionPort::compress_span`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionRequest<'a> {
    pub epoch: u64,
    pub covered_through_event: EventId,
    pub covered_through_seq: u64,
    pub prior_summary: Option<&'a str>,
    pub events_to_fold: &'a [DerivedTurnEntry],
    pub target_max_tokens: u64,
    pub sampling: SamplingPolicy,
}

/// Driven port implemented by cache-preserving or auxiliary-model span compression adapters.
pub trait SpanCompressionPort: StochasticModelPort {
    type Err;

    /// Compresses `req.events_to_fold` (optionally extending `req.prior_summary`) into
    /// a lease-locked [`CompactionNode`] wrapped in an audited [`StochasticReceipt`].
    fn compress_span(
        &mut self,
        req: CompactionRequest<'_>,
    ) -> Result<StochasticReceipt<CompactionNode>, Self::Err>;
}

/// Object-safe view over [`SpanCompressionPort`] normalized to [`ModelPortError`].
pub trait DynCompressionPort: StochasticModelPort {
    /// Compresses a ledger span normalized to [`ModelPortError`].
    fn compress_span_dyn(
        &mut self,
        req: CompactionRequest<'_>,
    ) -> Result<StochasticReceipt<CompactionNode>, ModelPortError>;
}

impl<T> DynCompressionPort for T
where
    T: SpanCompressionPort,
    T::Err: Into<ModelPortError>,
{
    fn compress_span_dyn(
        &mut self,
        req: CompactionRequest<'_>,
    ) -> Result<StochasticReceipt<CompactionNode>, ModelPortError> {
        self.compress_span(req).map_err(Into::into)
    }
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
    let mut prompt = StratifiedPrompt::flat(
        parts.zone1_immutable_prefix,
        parts.zone2_event_surface,
        parts.cache_breakpoint_id,
        parts.zone3_volatile_tail,
        parts.max_output_tokens,
        parts.attempt_id,
    );
    prompt.active_turn_id = parts.active_turn_id;
    prompt.sealed_zone2_bytes_len = parts.sealed_zone2_bytes_len;
    prompt
}

/// Projects a kernel [`StratifiedContext`] into a full multi-turn structured
/// [`StratifiedPrompt`] while honoring dialect constraints on mid-turn user messages (`O(B + T log T)`).
#[must_use]
pub fn to_structured_wire_prompt<A: Allocator>(
    ctx: &StratifiedContext<A>,
    mut tools: Vec<ToolSpec>,
    tool_choice: ToolChoiceMode,
    dialect: ModelDialect,
    session_affinity_key: Option<String>,
    max_output_tokens: u32,
    attempt_id: u64,
) -> StratifiedPrompt {
    let mut base = to_wire_prompt(ctx, max_output_tokens, attempt_id);
    tools.sort_by(|a, b| a.name.cmp(&b.name));

    let mut messages = Vec::with_capacity(ctx.zone2_entries.len() + 2);
    let mut sys = ctx.zone1.system_identity.clone();
    if !ctx.zone1.cascaded_rules_utf8.is_empty() {
        if !sys.is_empty() {
            sys.push_str("\n\n");
        }
        sys.push_str(&ctx.zone1.cascaded_rules_utf8);
    }
    if !sys.is_empty() {
        messages.push(ProjectedMessage::System(sys));
    }

    for entry in &ctx.zone2_entries {
        match entry {
            DerivedTurnEntry::CompactionSummary {
                epoch,
                covered_through_seq,
                summary_utf8,
                ..
            } => {
                messages.push(ProjectedMessage::System(format!(
                    "[Compaction Summary epoch={epoch} seq<={covered_through_seq}]\n{summary_utf8}"
                )));
            }
            DerivedTurnEntry::UserMessage { text, .. } => {
                messages.push(ProjectedMessage::User(text.clone()));
            }
            DerivedTurnEntry::AssistantStep {
                reasoning,
                visible_text,
                tool_calls,
                ..
            } => {
                let reasoning_content = match reasoning {
                    ProjectedReasoning::Verbatim { text, .. } if !text.is_empty() => {
                        Some(text.clone())
                    }
                    _ => None,
                };
                let mapped_calls = tool_calls
                    .iter()
                    .map(|tc| ToolCallRecord {
                        id: format!("call_{}", tc.id.0),
                        name: tc.name.clone(),
                        arguments_json: tc.arguments_json.clone(),
                    })
                    .collect();
                messages.push(ProjectedMessage::Assistant {
                    content: visible_text.clone(),
                    reasoning_content,
                    tool_calls: mapped_calls,
                });
            }
            DerivedTurnEntry::ToolResult {
                call_id,
                tool_name,
                view,
                ..
            } => {
                let content = match view {
                    ToolOutputView::Inline { utf8 } => utf8.clone(),
                    ToolOutputView::HandlePreview {
                        handle_id,
                        head_utf8,
                        total_bytes,
                        ..
                    } => format!("[handle:{handle_id} total_bytes={total_bytes}]\n{head_utf8}"),
                    ToolOutputView::SpillPreview {
                        spill_key,
                        head_utf8,
                        total_bytes,
                        ..
                    } => format!("[{spill_key} total_bytes={total_bytes}]\n{head_utf8}"),
                };
                messages.push(ProjectedMessage::Tool {
                    tool_call_id: format!("call_{}", call_id.0),
                    name: tool_name.clone(),
                    content,
                });
            }
        }
    }

    let mut zone3_segments = Vec::new();
    if !ctx.zone3.graph_memory_edges.is_empty() {
        zone3_segments.push(format!(
            "[Graph Memory]\n{}",
            ctx.zone3.graph_memory_edges.join("\n")
        ));
    }
    if let Some(cwd) = &ctx.zone3.cwd_delta
        && !cwd.is_empty()
    {
        zone3_segments.push(format!("[CWD Delta]\n{cwd}"));
    }
    if let Some(perm) = &ctx.zone3.permission_delta
        && !perm.is_empty()
    {
        zone3_segments.push(format!("[Permission Delta]\n{perm}"));
    }
    if let Some(checklist) = &ctx.zone3.active_checklist
        && !checklist.is_empty()
    {
        zone3_segments.push(format!("[Checklist]\n{checklist}"));
    }
    if ctx.zone3.remaining_headroom_tokens > 0 {
        zone3_segments.push(format!(
            "[Token Headroom: {} tokens]",
            ctx.zone3.remaining_headroom_tokens
        ));
    }
    if !ctx.zone3.steering_feedback.is_empty() {
        zone3_segments.push(ctx.zone3.steering_feedback.join("\n"));
    }

    if !zone3_segments.is_empty() {
        let joined = zone3_segments.join("\n");
        if dialect.is_mid_turn_user_injection_safe() || tools.is_empty() {
            messages.push(ProjectedMessage::User(joined));
        } else if let Some(ProjectedMessage::Tool { content, .. }) = messages.last_mut() {
            if !content.is_empty() {
                content.push('\n');
            }
            content.push_str(&joined);
        } else {
            messages.push(ProjectedMessage::User(joined));
        }
    }

    base.dialect = dialect;
    base.session_affinity_key = session_affinity_key;
    base.structured = Some(StructuredPromptView {
        tools,
        tool_choice,
        messages,
    });
    base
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

    struct StubCompactor {
        desc: hexcore_kernel::context::ModelDescriptor,
    }
    impl StochasticModelPort for StubCompactor {
        fn descriptor(&self) -> &hexcore_kernel::context::ModelDescriptor {
            &self.desc
        }

        fn model_fingerprint(&self) -> &str {
            "stub-compactor"
        }
    }
    impl SpanCompressionPort for StubCompactor {
        type Err = core::convert::Infallible;

        fn compress_span(
            &mut self,
            req: CompactionRequest<'_>,
        ) -> Result<StochasticReceipt<CompactionNode>, Self::Err> {
            let prefix = req.prior_summary.unwrap_or("seed");
            Ok(StochasticReceipt {
                output: CompactionNode {
                    epoch: req.epoch,
                    covered_through_event: req.covered_through_event,
                    covered_through_seq: req.covered_through_seq,
                    summary_utf8: format!("{prefix}:folded({})", req.events_to_fold.len()),
                    summary_tokens_estimate: 120,
                },
                usage: hexcore_kernel::telemetry::TokenBreakdown::default(),
                timing: crate::model::DispatchTiming::default(),
                cache_hit_bytes: 0,
                model_fingerprint: String::from("stub-compactor").into(),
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

        let mut compactor = StubCompactor {
            desc: hexcore_kernel::context::ModelDescriptor::default(),
        };
        let receipt = compactor
            .compress_span(CompactionRequest {
                epoch: 0,
                covered_through_event: EventId(1),
                covered_through_seq: ctx.zone2_entries.len() as u64,
                prior_summary: Some("prev"),
                events_to_fold: &ctx.zone2_entries,
                target_max_tokens: 200,
                sampling: SamplingPolicy::default(),
            })
            .expect("infallible");
        assert_eq!(receipt.output.summary_utf8, "prev:folded(1)");

        guard.commit(&mut lease).expect("commit lease");
    }

    #[test]
    fn structured_projection_preserves_reasoning_and_routes_folding_steering_into_tool() {
        let work_item = WorkItemId(10);
        let mut ledger = SessionLedger::new(work_item);
        let mut lease = LeaseState::new(work_item);
        let guard = lease.claim_lease(WorkerId(1), 0).expect("lease");

        for (seq, turn_id, kind) in [
            (
                0,
                None,
                SessionEvent::SessionHeader {
                    work_item_id: work_item,
                    schema_version: 1,
                },
            ),
            (
                1,
                Some(TurnId(1)),
                SessionEvent::UserMessage {
                    content: "Inspect repo".into(),
                },
            ),
            (
                2,
                Some(TurnId(1)),
                SessionEvent::AssistantMessage {
                    visible_text: String::new(),
                    reasoning_content: Some("Need to list root first".into()),
                    interrupted: false,
                },
            ),
            (
                3,
                Some(TurnId(1)),
                SessionEvent::ToolCallProposed {
                    tool_call_id: hexcore_kernel::ledger::ToolCallId(7),
                    tool_name: "list_directory".into(),
                    concrete_args_json: "{\"repo\":\"hexcore\"}".into(),
                },
            ),
            (
                4,
                Some(TurnId(1)),
                SessionEvent::ToolCallSettled {
                    tool_call_id: hexcore_kernel::ledger::ToolCallId(7),
                    inline_preview: "{\"ok\":true}".into(),
                    handle_ref: None,
                    is_error: false,
                },
            ),
        ] {
            ledger
                .append_with_proof(
                    SessionEventRecord {
                        id: EventId(seq + 1),
                        parent_id: if seq == 0 { None } else { Some(EventId(seq)) },
                        seq,
                        turn_id,
                        step_id: Some(hexcore_kernel::ledger::StepId(1)),
                        composite_id: None,
                        visibility: if seq == 0 {
                            EventVisibility::AuditOnly
                        } else {
                            EventVisibility::Surface
                        },
                        kind,
                    },
                    guard.proof(),
                )
                .expect("append");
        }

        let zone1 = SessionPrefix::new(
            "auditor".into(),
            "readonly".into(),
            &[],
            RuleOverflowPolicy::Reject,
            vec![],
            vec![],
        )
        .expect("zone1");
        let tail = VolatileTail {
            steering_feedback: vec![String::from("[Final turn: synthesize report]")],
            ..VolatileTail::default()
        };
        let ctx = project_context(
            &ledger,
            &zone1,
            Some(TurnId(1)),
            TurnStatus::Active,
            tail,
            &ProjectionConfig::default(),
        )
        .expect("project");

        // Folding dialect must attach steering to the Tool result rather than emitting User.
        let mut folding = ModelDialect::generic();
        folding.user_msg_folds_prior_reasoning = true;
        let wire_nem = to_structured_wire_prompt(
            &ctx,
            vec![
                ToolSpec {
                    name: "zeta".into(),
                    description: String::new(),
                    parameters_json: "{}".into(),
                },
                ToolSpec {
                    name: "alpha".into(),
                    description: String::new(),
                    parameters_json: "{}".into(),
                },
            ],
            ToolChoiceMode::Auto,
            folding,
            Some("run-1".into()),
            0,
            1,
        );
        let view_nem = wire_nem.structured.as_ref().expect("structured");
        assert_eq!(view_nem.tools[0].name, "alpha");
        assert_eq!(view_nem.messages.len(), 4);
        assert!(matches!(
            &view_nem.messages[2],
            ProjectedMessage::Assistant {
                reasoning_content: Some(r),
                tool_calls,
                ..
            } if r == "Need to list root first" && tool_calls.len() == 1 && tool_calls[0].id == "call_7"
        ));
        assert!(matches!(
            &view_nem.messages[3],
            ProjectedMessage::Tool {
                tool_call_id,
                name,
                content,
            } if tool_call_id == "call_7" && name == "list_directory" && content.contains("[Final turn: synthesize report]")
        ));

        // Non-folding dialect emits steering as trailing User role cleanly.
        let mut non_folding = ModelDialect::generic();
        non_folding.user_msg_folds_prior_reasoning = false;
        let wire_claude =
            to_structured_wire_prompt(&ctx, vec![], ToolChoiceMode::None, non_folding, None, 0, 1);
        let view_claude = wire_claude.structured.as_ref().expect("structured");
        assert_eq!(view_claude.messages.len(), 5);
        assert!(matches!(
            &view_claude.messages[4],
            ProjectedMessage::User(_)
        ));

        // All six VolatileTail fields forward cleanly when populated.
        let mut full_tail = VolatileTail {
            graph_memory_edges: vec![String::from("crate:kernel -> crate:ports")],
            cwd_delta: Some(String::from("crates/hexcore-kernel")),
            permission_delta: Some(String::from("readonly")),
            active_checklist: Some(String::from("- [x] verify ledger")),
            steering_feedback: vec![String::from("[Continue safely]")],
            remaining_headroom_tokens: 12_345,
        };
        let full_ctx = project_context(
            &ledger,
            &zone1,
            Some(TurnId(1)),
            TurnStatus::Active,
            core::mem::take(&mut full_tail),
            &ProjectionConfig::default(),
        )
        .expect("project full tail");
        let full_wire = to_structured_wire_prompt(
            &full_ctx,
            vec![],
            ToolChoiceMode::None,
            non_folding,
            None,
            0,
            1,
        );
        let tail_msg = full_wire
            .structured
            .as_ref()
            .and_then(|v| v.messages.last())
            .expect("tail msg");
        assert!(matches!(
            tail_msg,
            ProjectedMessage::User(text)
                if text.contains("crate:kernel -> crate:ports")
                    && text.contains("crates/hexcore-kernel")
                    && text.contains("readonly")
                    && text.contains("- [x] verify ledger")
                    && text.contains("12345")
                    && text.contains("[Continue safely]")
        ));

        guard.commit(&mut lease).expect("commit lease");
    }
}
