//! Stratified Context Physics, Dual-Horizon Reasoning Hygiene, and Token Metering (`#10`).
//!
//! Pure `#![no_std]` + `alloc` projection and metering over `SessionLedger` slices
//! (`#11`, `#12`, `#13`) with `#![forbid(unsafe_code)]`.

pub mod dialect;
pub mod meter;
pub mod reasoning;
pub mod zones;

use alloc::alloc::Global;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;
use core::alloc::Allocator;

use crate::ledger::{SessionEvent, SessionLedger, StepId, ToolCallId, TurnId, TurnStatus};

pub use dialect::{
    CapabilityMask, ConvergencePolicy, ModelDescriptor, ModelDialect, ReasoningWireMode,
    ServingCustody, ToolCallPrior, WeightFidelity,
};
pub use meter::{
    AtomicTokenMeter, CompactionNode, HardClampOutcome, RolloverSeed, TokenBudgetConfig,
    TokenMeterState, WatermarkDecision, commit_compaction, evaluate_watermark, resolve_hard_clamp,
};
pub use reasoning::{
    PortableThinking, ProjectedReasoning, SignatureDomain, normalize_inline_think_tags,
    project_reasoning,
};
pub use zones::{
    CacheBreakpoint, ContextError, CoreToolDescriptor, DEFAULT_INLINE_TOOL_TOKEN_CAP,
    DerivedTurnEntry, MAX_MCP_SUMMARY_BYTES, MAX_RULE_BYTES, McpNamespaceDigest,
    PrefixStabilityTracker, ProjectedToolCall, RULE_TRUNCATION_MARKER, RuleOverflowPolicy,
    SessionPrefix, StratifiedContext, StratifiedWireParts, ToolOutputView, VolatileTail,
    clamp_cascaded_rules, encode_zone1_bytes, encode_zone2_bytes, encode_zone3_bytes, fnv1a_64,
    verify_zone1_immutable,
};

/// Projection parameters controlling Dual-Horizon Reasoning Hygiene and inline tool caps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectionConfig {
    pub target_domain: SignatureDomain,
    pub origin_domain: SignatureDomain,
    pub require_intra_turn_reasoning: bool,
    pub fold_sealed_reasoning: bool,
    pub inline_tool_token_cap: u32,
    pub shadow_bytes_per_token: u32,
}

impl Default for ProjectionConfig {
    fn default() -> Self {
        Self {
            target_domain: SignatureDomain::None,
            origin_domain: SignatureDomain::None,
            require_intra_turn_reasoning: true,
            fold_sealed_reasoning: true,
            inline_tool_token_cap: DEFAULT_INLINE_TOOL_TOKEN_CAP,
            shadow_bytes_per_token: 3,
        }
    }
}

fn push_zone2<A: Allocator>(
    entries: &mut Vec<DerivedTurnEntry, A>,
    entry: DerivedTurnEntry,
) -> Result<(), ContextError> {
    entries
        .try_reserve(1)
        .map_err(|_| ContextError::ArenaExhausted)?;
    entries.push(entry);
    Ok(())
}

/// Projects `ledger.active_branch()` into a Three-Zone [`StratifiedContext`] inside allocator `A`.
///
/// Time complexity: `O(D + N_e + U_active + G + B)` where `D` is active branch depth,
/// `N_e` is post-compaction events, and `B` is output bytes.
pub fn project_context_in<A: Allocator>(
    ledger: &SessionLedger,
    zone1: &SessionPrefix,
    active_turn_id: Option<TurnId>,
    active_turn_status: TurnStatus,
    tail: VolatileTail,
    cfg: &ProjectionConfig,
    alloc: A,
) -> Result<StratifiedContext<A>, ContextError> {
    let branch = ledger.active_branch();
    let mut sealed_turns = BTreeSet::new();
    let mut last_compaction: Option<(usize, u64)> = None;
    let mut compaction_epoch: u64 = 0;

    for (idx, rec) in branch.iter().enumerate() {
        match &rec.kind {
            SessionEvent::TurnSealed { turn_id } => {
                sealed_turns.insert(*turn_id);
            }
            SessionEvent::CompactionSummary {
                covered_through_event,
                ..
            } => {
                let covered_seq = ledger
                    .get(*covered_through_event)
                    .map_or(rec.seq, |e| e.seq);
                last_compaction = Some((idx, covered_seq));
            }
            SessionEvent::CompactionCommitted { .. } => {
                compaction_epoch = compaction_epoch.saturating_add(1);
            }
            _ => {}
        }
    }

    let mut zone2_entries = Vec::new_in(alloc);
    let mut anchored_event_seq: u64 = 0;
    let mut proposed_names: BTreeMap<ToolCallId, String> = BTreeMap::new();

    let min_surface_seq = if let Some((comp_idx, covered_seq)) = last_compaction {
        let comp_rec = branch[comp_idx];
        if let SessionEvent::CompactionSummary {
            summary_text,
            covered_through_event,
        } = &comp_rec.kind
        {
            anchored_event_seq = comp_rec.seq;
            push_zone2(
                &mut zone2_entries,
                DerivedTurnEntry::CompactionSummary {
                    epoch: compaction_epoch,
                    covered_through_event: *covered_through_event,
                    covered_through_seq: covered_seq,
                    summary_utf8: summary_text.clone(),
                },
            )?;
        }
        Some(covered_seq)
    } else {
        None
    };

    for rec in &branch {
        if let Some(covered_seq) = min_surface_seq
            && rec.seq <= covered_seq
        {
            continue;
        }
        if matches!(rec.kind, SessionEvent::CompactionSummary { .. }) {
            continue;
        }
        anchored_event_seq = anchored_event_seq.max(rec.seq);
        let rec_turn_id = rec.turn_id.unwrap_or(TurnId(0));
        let is_open_turn = !sealed_turns.contains(&rec_turn_id)
            && active_turn_id == Some(rec_turn_id)
            && matches!(active_turn_status, TurnStatus::Active | TurnStatus::Parked);

        match &rec.kind {
            SessionEvent::UserMessage { content } => {
                push_zone2(
                    &mut zone2_entries,
                    DerivedTurnEntry::UserMessage {
                        turn_id: rec_turn_id,
                        text: content.clone(),
                    },
                )?;
            }
            SessionEvent::SteerInjected { content, .. } => {
                push_zone2(
                    &mut zone2_entries,
                    DerivedTurnEntry::UserMessage {
                        turn_id: rec_turn_id,
                        text: content.clone(),
                    },
                )?;
            }
            SessionEvent::AssistantMessage {
                visible_text,
                reasoning_content,
                ..
            } => {
                let step_id = rec.step_id.unwrap_or(StepId(0));
                let portable = reasoning_content.as_ref().map(|raw| PortableThinking {
                    origin_domain: cfg.origin_domain,
                    text: raw.clone(),
                    opaque_signature: None,
                    redacted: false,
                });
                let reasoning = project_reasoning(
                    portable.as_ref(),
                    is_open_turn,
                    cfg.fold_sealed_reasoning,
                    cfg.target_domain,
                    cfg.require_intra_turn_reasoning,
                    rec_turn_id,
                    step_id,
                )?;
                push_zone2(
                    &mut zone2_entries,
                    DerivedTurnEntry::AssistantStep {
                        turn_id: rec_turn_id,
                        step_id,
                        reasoning,
                        visible_text: visible_text.clone(),
                        tool_call_ids: Vec::new(),
                        tool_calls: Vec::new(),
                    },
                )?;
            }
            SessionEvent::ToolCallProposed {
                tool_call_id,
                tool_name,
                concrete_args_json,
            } => {
                proposed_names.insert(*tool_call_id, tool_name.clone());
                if let Some(DerivedTurnEntry::AssistantStep {
                    tool_call_ids,
                    tool_calls,
                    ..
                }) = zone2_entries.last_mut()
                {
                    tool_call_ids.push(*tool_call_id);
                    tool_calls.push(ProjectedToolCall {
                        id: *tool_call_id,
                        name: tool_name.clone(),
                        arguments_json: concrete_args_json.clone(),
                    });
                }
            }
            SessionEvent::ToolCallSettled {
                tool_call_id,
                inline_preview,
                handle_ref,
                ..
            } => {
                let view = match handle_ref {
                    Some(locator) if locator.starts_with("spill:") => {
                        ToolOutputView::SpillPreview {
                            spill_key: locator.clone(),
                            head_utf8: inline_preview.clone(),
                            tail_utf8: String::new(),
                            total_bytes: inline_preview.len() as u64,
                        }
                    }
                    Some(locator) => {
                        let handle_id = locator
                            .strip_prefix("handle:")
                            .and_then(|s| s.parse::<u64>().ok())
                            .unwrap_or(0);
                        ToolOutputView::HandlePreview {
                            handle_id,
                            head_utf8: inline_preview.clone(),
                            tail_utf8: String::new(),
                            total_bytes: inline_preview.len() as u64,
                        }
                    }
                    None => {
                        let est_tokens = (inline_preview.len() as u64)
                            .div_ceil(u64::from(cfg.shadow_bytes_per_token.max(1)));
                        if est_tokens > u64::from(cfg.inline_tool_token_cap) {
                            let max_bytes = usize::try_from(
                                u64::from(cfg.inline_tool_token_cap)
                                    .saturating_mul(u64::from(cfg.shadow_bytes_per_token.max(1))),
                            )
                            .unwrap_or(usize::MAX);
                            let cut = inline_preview.floor_char_boundary(max_bytes);
                            ToolOutputView::HandlePreview {
                                handle_id: 0,
                                head_utf8: inline_preview[..cut].into(),
                                tail_utf8: String::new(),
                                total_bytes: inline_preview.len() as u64,
                            }
                        } else {
                            ToolOutputView::Inline {
                                utf8: inline_preview.clone(),
                            }
                        }
                    }
                };
                push_zone2(
                    &mut zone2_entries,
                    DerivedTurnEntry::ToolResult {
                        turn_id: rec_turn_id,
                        call_id: *tool_call_id,
                        tool_name: proposed_names
                            .get(tool_call_id)
                            .cloned()
                            .unwrap_or_default(),
                        view,
                    },
                )?;
            }
            _ => {}
        }
    }

    let z1_bytes = encode_zone1_bytes(zone1);
    let z2_bytes = encode_zone2_bytes(&zone2_entries);
    let mut combined = Vec::with_capacity(z1_bytes.len() + z2_bytes.len());
    combined.extend_from_slice(&z1_bytes);
    combined.extend_from_slice(&z2_bytes);
    let zone12_prefix_hash = fnv1a_64(&combined);

    let active_open_turn = active_turn_id
        .filter(|_| matches!(active_turn_status, TurnStatus::Active | TurnStatus::Parked));

    Ok(StratifiedContext {
        zone1: zone1.clone(),
        zone2_entries,
        cache_breakpoint: CacheBreakpoint {
            compaction_epoch,
            anchored_event_seq,
            zone12_prefix_hash,
        },
        zone3: tail,
        active_open_turn,
    })
}

/// Convenience projection using [`Global`] allocator.
pub fn project_context(
    ledger: &SessionLedger,
    zone1: &SessionPrefix,
    active_turn_id: Option<TurnId>,
    active_turn_status: TurnStatus,
    tail: VolatileTail,
    cfg: &ProjectionConfig,
) -> Result<StratifiedContext<Global>, ContextError> {
    project_context_in(
        ledger,
        zone1,
        active_turn_id,
        active_turn_status,
        tail,
        cfg,
        Global,
    )
}

/// Verifies no `Folded` invariant was violated on sealed turns.
pub fn assert_no_sealed_reasoning_leak(
    entries: &[DerivedTurnEntry],
    sealed_turn_id: TurnId,
) -> Result<(), ContextError> {
    for entry in entries {
        if let DerivedTurnEntry::AssistantStep {
            turn_id,
            reasoning: ProjectedReasoning::Verbatim { text, .. },
            ..
        } = entry
            && *turn_id == sealed_turn_id
            && !text.is_empty()
        {
            return Err(ContextError::SealedReasoningLeak {
                turn_id: sealed_turn_id,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lease::LeaseState;
    use crate::ledger::{
        CompositeEntryId, EventId, EventVisibility, SessionEventRecord, ToolCallId, WorkItemId,
        WorkerId,
    };

    fn make_zone1(
        rules: &[&str],
        policy: RuleOverflowPolicy,
    ) -> Result<SessionPrefix, ContextError> {
        let tools = alloc::vec![
            CoreToolDescriptor {
                name: "write".into(),
                canonical_schema_json: "{\"type\":\"object\"}".into(),
            },
            CoreToolDescriptor {
                name: "read".into(),
                canonical_schema_json: "{\"type\":\"object\"}".into(),
            },
        ];
        let digests = alloc::vec![McpNamespaceDigest {
            namespace: "browser".into(),
            tool_count: 12,
            schema_sha256: [7u8; 32],
            summary: "DOM navigation and screenshots".into(),
        }];
        SessionPrefix::new(
            "hexcore-agent-v1".into(),
            "sandbox:strict".into(),
            rules,
            policy,
            tools,
            digests,
        )
    }

    type TestLeaseGuard = crate::lease::LeaseGuard<fn(crate::lease::LeaseClaim)>;

    fn seed_ledger() -> (SessionLedger, LeaseState, TestLeaseGuard) {
        let work_item = WorkItemId(1);
        let mut ledger = SessionLedger::new(work_item);
        let mut lease = LeaseState::new(work_item);
        let guard = lease.claim_lease(WorkerId(1), 0).expect("claim lease");
        let root = SessionEventRecord {
            id: ledger.next_event_id(),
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
        };
        ledger
            .append_with_proof(root, guard.proof())
            .expect("append root");
        (ledger, lease, guard)
    }

    fn append_surface(
        ledger: &mut SessionLedger,
        turn_id: TurnId,
        step_id: Option<StepId>,
        kind: SessionEvent,
        lease: &crate::lease::ActiveLeaseProof,
    ) -> EventId {
        let id = ledger.next_event_id();
        let rec = SessionEventRecord {
            id,
            parent_id: ledger.active_head,
            seq: ledger.len() as u64,
            turn_id: Some(turn_id),
            step_id,
            composite_id: Some(CompositeEntryId {
                turn_seq: turn_id.0 as u32,
                step_seq: step_id.map_or(0, |s| s.0 as u32),
                attempt_seq: 1,
                slot: 0,
            }),
            visibility: kind.expected_visibility(),
            kind,
        };
        ledger.append_with_proof(rec, lease).expect("append event");
        id
    }

    #[test]
    fn zone1_rule_cap_enforces_32kib_boundary_and_deterministic_order() {
        let exact = "a".repeat(MAX_RULE_BYTES);
        let z1_exact = make_zone1(&[&exact], RuleOverflowPolicy::Reject).expect("exact 32 KiB");
        assert!(!z1_exact.rules_truncated);
        assert_eq!(z1_exact.cascaded_rules_utf8.len(), MAX_RULE_BYTES);

        let over = "é".repeat(MAX_RULE_BYTES); // 64 KiB multi-byte UTF-8
        assert!(matches!(
            make_zone1(&[&over], RuleOverflowPolicy::Reject),
            Err(ContextError::RuleCapExceeded { .. })
        ));

        let clamped = make_zone1(&[&over], RuleOverflowPolicy::ClampUtf8Boundary).expect("clamped");
        assert!(clamped.rules_truncated);
        assert!(clamped.cascaded_rules_utf8.len() <= MAX_RULE_BYTES);
        assert!(
            clamped
                .cascaded_rules_utf8
                .ends_with(RULE_TRUNCATION_MARKER)
        );

        // Tool ordering is deterministic regardless of input Vec order.
        let z1_a = make_zone1(&["rule"], RuleOverflowPolicy::Reject).expect("z1_a");
        let z1_b = SessionPrefix::new(
            "hexcore-agent-v1".into(),
            "sandbox:strict".into(),
            &["rule"],
            RuleOverflowPolicy::Reject,
            alloc::vec![
                CoreToolDescriptor {
                    name: "read".into(),
                    canonical_schema_json: "{\"type\":\"object\"}".into(),
                },
                CoreToolDescriptor {
                    name: "write".into(),
                    canonical_schema_json: "{\"type\":\"object\"}".into(),
                },
            ],
            alloc::vec![McpNamespaceDigest {
                namespace: "browser".into(),
                tool_count: 12,
                schema_sha256: [7u8; 32],
                summary: "DOM navigation and screenshots".into(),
            }],
        )
        .expect("z1_b");
        assert_eq!(z1_a.prefix_hash, z1_b.prefix_hash);
        assert_eq!(encode_zone1_bytes(&z1_a), encode_zone1_bytes(&z1_b));
    }

    #[test]
    fn byte_prefix_stability_across_intra_turn_steps_and_turn_seal() {
        let (mut ledger, mut lease, guard) = seed_ledger();
        let z1 = make_zone1(&["Stay concise."], RuleOverflowPolicy::Reject).expect("zone1");
        let mut tracker = PrefixStabilityTracker::new(&z1);
        let cfg = ProjectionConfig::default();

        // Turn 1 Step 1: user + assistant reasoning + tool proposal + tool result.
        append_surface(
            &mut ledger,
            TurnId(1),
            None,
            SessionEvent::UserMessage {
                content: "Inspect Cargo.toml".into(),
            },
            guard.proof(),
        );
        append_surface(
            &mut ledger,
            TurnId(1),
            Some(StepId(1)),
            SessionEvent::AssistantMessage {
                visible_text: "Reading manifest".into(),
                reasoning_content: Some("Need to inspect dependencies first".into()),
                interrupted: false,
            },
            guard.proof(),
        );
        append_surface(
            &mut ledger,
            TurnId(1),
            Some(StepId(1)),
            SessionEvent::ToolCallProposed {
                tool_call_id: ToolCallId(1),
                tool_name: "read".into(),
                concrete_args_json: "{\"path\":\"Cargo.toml\"}".into(),
            },
            guard.proof(),
        );
        append_surface(
            &mut ledger,
            TurnId(1),
            Some(StepId(1)),
            SessionEvent::ToolCallSettled {
                tool_call_id: ToolCallId(1),
                inline_preview: "[workspace]".into(),
                handle_ref: None,
                is_error: false,
            },
            guard.proof(),
        );

        let tail1 = VolatileTail {
            graph_memory_edges: alloc::vec!["fact:workspace".into()],
            remaining_headroom_tokens: 150_000,
            ..Default::default()
        };
        let p1 = project_context(
            &ledger,
            &z1,
            Some(TurnId(1)),
            TurnStatus::Active,
            tail1,
            &cfg,
        )
        .expect("project step 1");
        let w1 = p1.encode_wire_parts(4096, 1);
        tracker
            .observe_and_verify(&w1, z1.prefix_hash, 0, ledger.len() as u64, None)
            .expect("step 1 prefix valid");

        // Turn 1 Step 2: append another reasoning step and change Zone 3 completely.
        append_surface(
            &mut ledger,
            TurnId(1),
            Some(StepId(2)),
            SessionEvent::AssistantMessage {
                visible_text: "Done reading".into(),
                reasoning_content: Some("Confirmed workspace members".into()),
                interrupted: false,
            },
            guard.proof(),
        );
        let tail2 = VolatileTail {
            cwd_delta: Some("/repo/crates".into()),
            steering_feedback: alloc::vec!["focus on kernel".into()],
            remaining_headroom_tokens: 148_000,
            ..Default::default()
        };
        let p2 = project_context(
            &ledger,
            &z1,
            Some(TurnId(1)),
            TurnStatus::Active,
            tail2,
            &cfg,
        )
        .expect("project step 2");
        let w2 = p2.encode_wire_parts(4096, 2);

        // Intra-turn monotonicity: Zone 1 || Zone 2 of step 1 is a byte prefix of step 2.
        assert_eq!(w1.zone1_immutable_prefix, w2.zone1_immutable_prefix);
        assert!(w2.zone2_event_surface.starts_with(&w1.zone2_event_surface));
        assert_ne!(w1.zone3_volatile_tail, w2.zone3_volatile_tail);
        tracker
            .observe_and_verify(&w2, z1.prefix_hash, 0, ledger.len() as u64, None)
            .expect("step 2 prefix valid");

        // Seal Turn 1: reasoning folds out of Zone 2 once and freezes for Turn 2+.
        append_surface(
            &mut ledger,
            TurnId(1),
            None,
            SessionEvent::TurnSealed { turn_id: TurnId(1) },
            guard.proof(),
        );
        let sealed_p1 = project_context(
            &ledger,
            &z1,
            Some(TurnId(2)),
            TurnStatus::Active,
            VolatileTail::default(),
            &cfg,
        )
        .expect("project after seal");
        assert_no_sealed_reasoning_leak(&sealed_p1.zone2_entries, TurnId(1))
            .expect("no sealed reasoning leak");
        let sealed_w1 = sealed_p1.encode_wire_parts(4096, 3);
        // Reset tracker baseline at Turn 1 seal (user message + folded steps), then Turn 2 appends.
        tracker.reset_for_compaction_epoch(0, &z1);
        tracker
            .observe_and_verify(
                &sealed_w1,
                z1.prefix_hash,
                0,
                ledger.len() as u64,
                Some(sealed_w1.zone2_event_surface.len()),
            )
            .expect("sealed baseline recorded");

        append_surface(
            &mut ledger,
            TurnId(2),
            None,
            SessionEvent::UserMessage {
                content: "Now check ports".into(),
            },
            guard.proof(),
        );
        let p_turn2 = project_context(
            &ledger,
            &z1,
            Some(TurnId(2)),
            TurnStatus::Active,
            VolatileTail::default(),
            &cfg,
        )
        .expect("project turn 2");
        let w_turn2 = p_turn2.encode_wire_parts(4096, 4);
        assert!(
            w_turn2
                .zone2_event_surface
                .starts_with(&sealed_w1.zone2_event_surface)
        );
        tracker
            .observe_and_verify(&w_turn2, z1.prefix_hash, 0, ledger.len() as u64, None)
            .expect("turn 2 extends sealed prefix byte-for-byte");

        // Negative check: mutating Zone 1 mid-session fails closed.
        let mut mutated_w = w_turn2.clone();
        mutated_w.zone1_immutable_prefix[0] ^= 0xFF;
        assert!(matches!(
            tracker.observe_and_verify(&mutated_w, z1.prefix_hash, 0, 99, None),
            Err(ContextError::PrefixInvariantViolation { .. })
        ));
        assert!(matches!(
            verify_zone1_immutable(z1.prefix_hash ^ 1, &z1, 99),
            Err(ContextError::Zone1MutationAttempt { event_seq: 99 })
        ));

        guard.commit(&mut lease).expect("commit lease");
    }

    #[test]
    fn dual_horizon_reasoning_and_cross_domain_switching() {
        let thinking = PortableThinking {
            origin_domain: SignatureDomain::OpaqueDomain(1),
            text: "step-by-step check".into(),
            opaque_signature: Some("sig_abc123".into()),
            redacted: false,
        };

        // Same signature domain open turn: verbatim + signature preserved.
        let same = project_reasoning(
            Some(&thinking),
            true,
            true,
            SignatureDomain::OpaqueDomain(1),
            true,
            TurnId(1),
            StepId(1),
        )
        .expect("same domain");
        assert_eq!(
            same,
            ProjectedReasoning::Verbatim {
                text: "step-by-step check".into(),
                opaque_signature: Some("sig_abc123".into()),
            }
        );

        // Cross-domain open turn: signature stripped, portable tags applied.
        let switched = project_reasoning(
            Some(&thinking),
            true,
            true,
            SignatureDomain::None,
            true,
            TurnId(1),
            StepId(1),
        )
        .expect("cross domain");
        assert_eq!(
            switched,
            ProjectedReasoning::Verbatim {
                text: "<thinking>\nstep-by-step check\n</thinking>".into(),
                opaque_signature: None,
            }
        );

        // Sealed turn: folded out of active window when fold_sealed_reasoning=true.
        let folded = project_reasoning(
            Some(&thinking),
            false,
            true,
            SignatureDomain::OpaqueDomain(1),
            true,
            TurnId(1),
            StepId(1),
        )
        .expect("sealed");
        assert_eq!(
            folded,
            ProjectedReasoning::Folded {
                folded_char_count: "step-by-step check".chars().count()
            }
        );

        // Sealed turn when fold_sealed_reasoning=false preserves verbatim reasoning.
        let retained = project_reasoning(
            Some(&thinking),
            false,
            false,
            SignatureDomain::OpaqueDomain(1),
            true,
            TurnId(1),
            StepId(1),
        )
        .expect("retained");
        assert!(matches!(retained, ProjectedReasoning::Verbatim { .. }));

        // Missing intra-turn reasoning fails closed when required.
        assert!(matches!(
            project_reasoning(
                None,
                true,
                true,
                SignatureDomain::None,
                true,
                TurnId(1),
                StepId(2),
            ),
            Err(ContextError::MissingIntraTurnReasoning {
                turn_id: TurnId(1),
                step_id: StepId(2),
            })
        ));

        // Inline `<think>` normalization.
        let (parsed, visible) = normalize_inline_think_tags(
            "<think>check bounds</think>\nResult is 42.",
            SignatureDomain::None,
        );
        assert_eq!(parsed.expect("thinking").text, "check bounds");
        assert_eq!(visible, "Result is 42.");
    }

    #[test]
    fn token_meter_shadow_pricing_watermarks_and_fail_closed_clamp() {
        let cfg = TokenBudgetConfig {
            context_window_tokens: 1_000,
            output_reserve_tokens: 100,
            safety_margin_tokens: 100,
            soft_watermark_pct: 80,
            hard_clamp_pct: 90,
            shadow_bytes_per_token: 4,
        };
        assert_eq!(cfg.usable_input_tokens(), 800);

        let mut meter = TokenMeterState::default();
        meter.record_provider_anchor(5, 600, 0);
        meter.add_delta_bytes(16); // ceil(16/4) = 4 -> effective 604 (< 640 soft)
        assert!(matches!(
            evaluate_watermark(&cfg, &meter).expect("below soft"),
            WatermarkDecision::Proceed {
                effective_tokens: 604,
                headroom_tokens: 196
            }
        ));

        // Cross 80% soft watermark (640 tokens).
        meter.add_delta_bytes(160); // +40 => 644 tokens
        assert!(matches!(
            evaluate_watermark(&cfg, &meter).expect("soft"),
            WatermarkDecision::ScheduleAsyncCompaction {
                anchor_seq: 5,
                epoch: 0,
                effective_tokens: 644,
                ..
            }
        ));

        // Atomic mirror roundtrip.
        let atomic = AtomicTokenMeter::new();
        atomic.publish(
            meter.compaction_epoch,
            meter.anchored_pressure_tokens,
            meter.shadow_delta_tokens(cfg.shadow_bytes_per_token),
        );
        assert_eq!(atomic.load(), (0, 600, 44));

        // Cross 90% hard clamp (720 tokens).
        meter.add_delta_bytes(320); // +80 => 724 tokens
        assert!(matches!(
            evaluate_watermark(&cfg, &meter).expect("hard"),
            WatermarkDecision::EnforceHardClamp {
                effective_tokens: 724,
                hard_threshold: 720
            }
        ));

        // Splice succeeds when projected tokens drop below 720.
        let (mut ledger, mut lease, guard) = seed_ledger();
        let node = CompactionNode {
            epoch: 0,
            covered_through_event: EventId(1),
            covered_through_seq: 6,
            summary_utf8: "Compacted history".into(),
            summary_tokens_estimate: 250,
        };
        let outcome = resolve_hard_clamp(&cfg, Some((node.clone(), 250)), None, 724)
            .expect("splice under hard clamp");
        assert!(matches!(
            outcome,
            HardClampOutcome::SpliceSummary {
                projected_tokens: 250,
                ..
            }
        ));
        commit_compaction(&mut ledger, &mut meter, node.clone(), 5, guard.proof())
            .expect("commit compaction");
        assert_eq!(meter.compaction_epoch, 1);
        assert_eq!(meter.anchored_pressure_tokens, 250);

        // Stale compaction rejected.
        assert!(matches!(
            commit_compaction(&mut ledger, &mut meter, node, 6, guard.proof()),
            Err(ContextError::StaleCompactionRejected { .. })
        ));

        // Irreducible over-budget prompt fails closed with BudgetExhausted.
        assert!(matches!(
            resolve_hard_clamp(&cfg, None, None, 780),
            Err(ContextError::BudgetExhausted {
                effective_tokens: 780,
                usable_budget: 800
            })
        ));

        // Clean world-state rollover succeeds when splice cannot reduce below 90%.
        let seed = RolloverSeed {
            parent_branch_tip_seq: 6,
            active_objective: "Finish Epic #10".into(),
            modified_paths: alloc::vec!["crates/hexcore-kernel/src/context/mod.rs".into()],
            open_handle_ids: alloc::vec![42],
            pending_checks: alloc::vec!["xtask ci".into()],
        };
        assert!(matches!(
            resolve_hard_clamp(
                &cfg,
                Some((
                    CompactionNode {
                        epoch: 1,
                        covered_through_event: EventId(1),
                        covered_through_seq: 7,
                        summary_utf8: "too big".into(),
                        summary_tokens_estimate: 750,
                    },
                    750
                )),
                Some((seed, 180)),
                750,
            )
            .expect("rollover"),
            HardClampOutcome::RolloverWorldState {
                projected_tokens: 180,
                ..
            }
        ));

        // DropGuard rollback restores meter state if ledger append fails.
        let mut empty_ledger = SessionLedger::new(WorkItemId(77));
        let mut rollback_meter = TokenMeterState {
            compaction_epoch: 0,
            anchor_seq: 2,
            anchored_pressure_tokens: 500,
            pending_delta_bytes: 64,
        };
        let bad_node = CompactionNode {
            epoch: 0,
            covered_through_event: EventId(1),
            covered_through_seq: 5,
            summary_utf8: "fails on empty ledger".into(),
            summary_tokens_estimate: 100,
        };
        assert!(matches!(
            commit_compaction(
                &mut empty_ledger,
                &mut rollback_meter,
                bad_node,
                2,
                guard.proof()
            ),
            Err(ContextError::LedgerAppendFailed)
        ));
        assert_eq!(rollback_meter.compaction_epoch, 0);
        assert_eq!(rollback_meter.anchor_seq, 2);
        assert_eq!(rollback_meter.anchored_pressure_tokens, 500);
        assert_eq!(rollback_meter.pending_delta_bytes, 64);

        guard.commit(&mut lease).expect("commit lease");
    }

    #[test]
    fn oversized_tool_output_routes_to_bounded_preview_and_skips_pre_compaction_events() {
        let (mut ledger, mut lease, guard) = seed_ledger();
        let z1 = make_zone1(&["rules"], RuleOverflowPolicy::Reject).expect("zone1");
        let cfg = ProjectionConfig::default();

        append_surface(
            &mut ledger,
            TurnId(1),
            None,
            SessionEvent::UserMessage {
                content: "Old turn".into(),
            },
            guard.proof(),
        );
        let old_tip = append_surface(
            &mut ledger,
            TurnId(1),
            Some(StepId(1)),
            SessionEvent::AssistantMessage {
                visible_text: "Old reply".into(),
                reasoning_content: Some("old chain".into()),
                interrupted: false,
            },
            guard.proof(),
        );
        append_surface(
            &mut ledger,
            TurnId(1),
            None,
            SessionEvent::TurnSealed { turn_id: TurnId(1) },
            guard.proof(),
        );

        let mut meter = TokenMeterState::default();
        commit_compaction(
            &mut ledger,
            &mut meter,
            CompactionNode {
                epoch: 0,
                covered_through_event: old_tip,
                covered_through_seq: 3,
                summary_utf8: "Turn 1 folded summary".into(),
                summary_tokens_estimate: 120,
            },
            0,
            guard.proof(),
        )
        .expect("compaction commit");

        let huge_output = "x".repeat(6_000); // > 1,500 tokens at 3 bytes/token
        append_surface(
            &mut ledger,
            TurnId(2),
            Some(StepId(1)),
            SessionEvent::ToolCallSettled {
                tool_call_id: ToolCallId(9),
                inline_preview: huge_output,
                handle_ref: None,
                is_error: false,
            },
            guard.proof(),
        );

        let ctx = project_context(
            &ledger,
            &z1,
            Some(TurnId(2)),
            TurnStatus::Active,
            VolatileTail::default(),
            &cfg,
        )
        .expect("project compacted");
        assert_eq!(ctx.cache_breakpoint.compaction_epoch, 1);
        assert!(matches!(
            &ctx.zone2_entries[0],
            DerivedTurnEntry::CompactionSummary { epoch: 1, .. }
        ));
        assert!(matches!(
            &ctx.zone2_entries[1],
            DerivedTurnEntry::ToolResult {
                view: ToolOutputView::HandlePreview {
                    total_bytes: 6_000,
                    ..
                },
                ..
            }
        ));

        // Async compaction behind tip preserves intermediate post-`covered_through_event` events.
        let (mut async_ledger, mut async_lease, async_guard) = seed_ledger();
        let covered_id = append_surface(
            &mut async_ledger,
            TurnId(1),
            None,
            SessionEvent::UserMessage {
                content: "Covered message".into(),
            },
            async_guard.proof(),
        );
        append_surface(
            &mut async_ledger,
            TurnId(1),
            None,
            SessionEvent::TurnSealed { turn_id: TurnId(1) },
            async_guard.proof(),
        );
        append_surface(
            &mut async_ledger,
            TurnId(2),
            None,
            SessionEvent::UserMessage {
                content: "In-flight message after compaction anchor".into(),
            },
            async_guard.proof(),
        );
        let mut async_meter = TokenMeterState::default();
        commit_compaction(
            &mut async_ledger,
            &mut async_meter,
            CompactionNode {
                epoch: 0,
                covered_through_event: covered_id,
                covered_through_seq: 1,
                summary_utf8: "Covered turn 1".into(),
                summary_tokens_estimate: 50,
            },
            0,
            async_guard.proof(),
        )
        .expect("async compaction commit");
        let async_ctx = project_context(
            &async_ledger,
            &z1,
            Some(TurnId(2)),
            TurnStatus::Active,
            VolatileTail::default(),
            &cfg,
        )
        .expect("project async compacted");
        assert!(matches!(
            &async_ctx.zone2_entries[0],
            DerivedTurnEntry::CompactionSummary { .. }
        ));
        assert!(matches!(
            &async_ctx.zone2_entries[1],
            DerivedTurnEntry::UserMessage { text, .. } if text == "In-flight message after compaction anchor"
        ));
        async_guard
            .commit(&mut async_lease)
            .expect("commit async lease");

        guard.commit(&mut lease).expect("commit lease");
    }

    #[test]
    fn fold_sealed_reasoning_gating_preserves_bytes_when_disabled() {
        let (mut ledger, mut lease, guard) = seed_ledger();
        let z1 = make_zone1(&[], RuleOverflowPolicy::Reject).expect("zone1");
        append_surface(
            &mut ledger,
            TurnId(1),
            None,
            SessionEvent::UserMessage {
                content: "Turn 1 task".into(),
            },
            guard.proof(),
        );
        append_surface(
            &mut ledger,
            TurnId(1),
            Some(StepId(1)),
            SessionEvent::AssistantMessage {
                visible_text: "Done".into(),
                reasoning_content: Some("deep trace turn 1".into()),
                interrupted: false,
            },
            guard.proof(),
        );
        append_surface(
            &mut ledger,
            TurnId(1),
            None,
            SessionEvent::TurnSealed { turn_id: TurnId(1) },
            guard.proof(),
        );
        append_surface(
            &mut ledger,
            TurnId(2),
            None,
            SessionEvent::UserMessage {
                content: "Turn 2 follow-up".into(),
            },
            guard.proof(),
        );

        let keep_cfg = ProjectionConfig {
            fold_sealed_reasoning: false,
            require_intra_turn_reasoning: false,
            ..ProjectionConfig::default()
        };
        let keep_ctx = project_context(
            &ledger,
            &z1,
            Some(TurnId(2)),
            TurnStatus::Active,
            VolatileTail::default(),
            &keep_cfg,
        )
        .expect("keep verbatim");
        assert!(matches!(
            &keep_ctx.zone2_entries[1],
            DerivedTurnEntry::AssistantStep {
                reasoning: ProjectedReasoning::Verbatim { text, .. },
                ..
            } if text == "deep trace turn 1"
        ));

        let fold_cfg = ProjectionConfig {
            fold_sealed_reasoning: true,
            require_intra_turn_reasoning: false,
            ..ProjectionConfig::default()
        };
        let fold_ctx = project_context(
            &ledger,
            &z1,
            Some(TurnId(2)),
            TurnStatus::Active,
            VolatileTail::default(),
            &fold_cfg,
        )
        .expect("fold sealed");
        assert!(matches!(
            &fold_ctx.zone2_entries[1],
            DerivedTurnEntry::AssistantStep {
                reasoning: ProjectedReasoning::Folded { .. },
                ..
            }
        ));
        let fold_parts = fold_ctx.encode_wire_parts(256, 1);
        assert_eq!(fold_parts.active_turn_id, Some(2));
        assert_eq!(
            fold_parts.sealed_zone2_bytes_len,
            fold_parts.zone2_event_surface.len()
        );

        guard.commit(&mut lease).expect("commit");
    }
}
