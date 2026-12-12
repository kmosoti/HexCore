//! Pre-inference kernel phase driver, compaction rollover, and `LedgerStorePort` effect flushing.

use std::collections::BTreeSet;
use std::sync::atomic::AtomicU64;

use hexcore_arena::StepArena;
use hexcore_kernel::context::{
    DerivedTurnEntry, ProjectionConfig, SessionPrefix, VolatileTail, project_context_in,
};
use hexcore_kernel::json::push_json_escaped;
use hexcore_kernel::ledger::{CompositeEntryId, SessionEvent, ToolCallId};
use hexcore_kernel::step::{
    CoreInput, CoreState, EffectCommand, StepOutcome, TokenBudgetSnapshot, step,
};
use hexcore_kernel::telemetry::TokenBreakdown;
use hexcore_memory::{EpistemicBlackboard, filter_entries_for_compaction};
use hexcore_ports::blackboard::FactBlackboardPort;
use hexcore_ports::compaction::CompactionRequest;
use hexcore_ports::ledger_store::{LedgerStorePort, PreExecClaimRecord};
use hexcore_ports::model::StopReason;
use hexcore_ports::verification::sha256_bytes;

use crate::pricing::reconcile_budget_nusd;

use super::epistemic::BLACKBOARD_ROLLOVER_HEADER;
use super::types::{ModelRouter, SessionConfig};

/// Flushes newly appended `SessionEventRecord` entries to an attached [`LedgerStorePort`] (`O(Delta)`).
pub(crate) fn flush_ledger_events(
    store: Option<&mut Box<dyn LedgerStorePort>>,
    state: &CoreState,
) -> Result<(), String> {
    if let Some(s) = store {
        s.append_events(state.work_item_id, state.ledger.records())
            .map_err(|e| format!("ledger store append_events failed: {e:?}"))?;
    }
    Ok(())
}

/// Persists a Phase 7 pre-execution tool claim before dispatching to the sandbox (`O(log C_open)`).
pub(crate) fn persist_pre_exec_claim(
    store: Option<&mut Box<dyn LedgerStorePort>>,
    state: &CoreState,
    slot_index: u16,
    tool_call_id: ToolCallId,
    tool_name: &str,
    canonical_args_json: &str,
) -> Result<(), String> {
    if let Some(s) = store {
        let mut material = Vec::with_capacity(tool_name.len() + canonical_args_json.len() + 1);
        material.extend_from_slice(tool_name.as_bytes());
        material.push(b':');
        material.extend_from_slice(canonical_args_json.as_bytes());
        let args_hash = sha256_bytes(&material);
        let claim = PreExecClaimRecord {
            work_item_id: state.work_item_id,
            slot: CompositeEntryId {
                turn_seq: state.current_turn_seq,
                step_seq: state.current_step_seq,
                attempt_seq: state.current_attempt_seq,
                slot: slot_index,
            },
            tool_call_id,
            tool_name: tool_name.to_owned(),
            args_hash,
            settled: false,
        };
        s.persist_pre_exec_claim(claim)
            .map_err(|e| format!("ledger store persist_pre_exec_claim failed: {e:?}"))?;
        s.append_events(state.work_item_id, state.ledger.records())
            .map_err(|e| format!("ledger store append_events failed: {e:?}"))?;
    }
    Ok(())
}

/// Marks a pre-exec tool claim settled and flushes Phase 8 events (`O(log C_open)`).
pub(crate) fn settle_pre_exec_claim(
    store: Option<&mut Box<dyn LedgerStorePort>>,
    state: &CoreState,
    tool_call_id: ToolCallId,
) -> Result<(), String> {
    if let Some(s) = store {
        s.mark_claim_settled(state.work_item_id, tool_call_id)
            .map_err(|e| format!("ledger store mark_claim_settled failed: {e:?}"))?;
        s.append_events(state.work_item_id, state.ledger.records())
            .map_err(|e| format!("ledger store append_events failed: {e:?}"))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compress_handoff_summary(
    router: &mut ModelRouter<'_>,
    state: &CoreState,
    step_arena: &mut StepArena,
    proj_cfg: &ProjectionConfig,
    z1_prefix: &SessionPrefix,
    cfg: &SessionConfig,
    session_tokens: &mut TokenBreakdown,
    task_cost: &mut u64,
    spent_nusd: &AtomicU64,
) -> Option<String> {
    let compressor = router.compressor.as_deref_mut()?;
    let branch = state.ledger.active_branch();
    let last_rec = branch.last()?;
    let (epoch, prior_summary, events_to_fold) = {
        let ctx = project_context_in(
            &state.ledger,
            z1_prefix,
            state.active_turn,
            state.turn_status,
            VolatileTail::default(),
            proj_cfg,
            &*step_arena,
        )
        .ok()?;
        let mut prior = None;
        let mut fold = Vec::new();
        for entry in ctx.zone2_entries {
            match entry {
                DerivedTurnEntry::CompactionSummary { summary_utf8, .. } => {
                    prior = Some(summary_utf8);
                }
                other => fold.push(other),
            }
        }
        (ctx.cache_breakpoint.compaction_epoch, prior, fold)
    };
    let _ = step_arena.reset();
    let req = CompactionRequest {
        epoch,
        covered_through_event: last_rec.id,
        covered_through_seq: last_rec.seq,
        prior_summary: prior_summary.as_deref(),
        events_to_fold: &events_to_fold,
        target_max_tokens: 200,
        sampling: cfg.sampling,
    };
    let receipt = compressor.compress_span_dyn(req).ok()?;
    session_tokens.accum_assign(&receipt.usage);
    let comp_cost = cfg.pricing.cost_nusd(
        receipt.usage.billed_input,
        receipt.usage.cached_read,
        receipt.usage.billed_output,
    );
    *task_cost = task_cost.saturating_add(comp_cost);
    reconcile_budget_nusd(spent_nusd, cfg.limit_nusd, 0, comp_cost);
    Some(receipt.output.summary_utf8)
}

pub(crate) fn format_stop_reason(reason: &StopReason) -> String {
    match reason {
        StopReason::EndTurn => String::from("EndTurn"),
        StopReason::ToolUse => String::from("ToolUse"),
        StopReason::MaxTokens => String::from("MaxTokens"),
        StopReason::UserAborted => String::from("UserAborted"),
        StopReason::Fault(s) => format!("Fault:{s}"),
    }
}

pub(crate) fn kernel_step(state: &mut CoreState, input: CoreInput) -> Result<StepOutcome, String> {
    step(state, input).map_err(|e| format!("kernel_step_error: {e:?}"))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_pre_inference_phases(
    state: &mut CoreState,
    router: &mut ModelRouter<'_>,
    step_arena: &mut StepArena,
    proj_cfg: &ProjectionConfig,
    z1_prefix: &SessionPrefix,
    epoch: u64,
    usable_input_tokens: u64,
    last_pressure: &mut u64,
    shadow_delta_bytes: &mut usize,
    turn_seq: u64,
    verified_reads: &BTreeSet<String>,
    cfg: &SessionConfig,
    blackboard: Option<&EpistemicBlackboard>,
    pinned_work_item: Option<&str>,
    session_tokens: &mut TokenBreakdown,
    task_cost: &mut u64,
    spent_nusd: &AtomicU64,
) -> Result<(), String> {
    let mut lease_out = kernel_step(
        state,
        CoreInput::LeaseReady {
            epoch,
            budget: TokenBudgetSnapshot {
                usable_input_tokens,
                pressure_tokens: *last_pressure,
                shadow_delta_tokens: (*shadow_delta_bytes as u64).div_ceil(3),
            },
        },
    )?;

    if lease_out
        .effects
        .contains(&EffectCommand::RunSyncCompactionOrRollover)
    {
        let summary_event = perform_sync_compaction_rollover(
            state,
            router,
            step_arena,
            proj_cfg,
            z1_prefix,
            *last_pressure,
            verified_reads,
            cfg,
            blackboard,
            pinned_work_item,
            session_tokens,
            task_cost,
            spent_nusd,
        )?;
        lease_out = kernel_step(
            state,
            CoreInput::CompactionSettled {
                compacted_summary_event: Some(summary_event),
            },
        )?;
        *last_pressure = (*last_pressure / 4).max(1);
        *shadow_delta_bytes = 0;
    }

    if !lease_out
        .effects
        .contains(&EffectCommand::ProjectStratifiedContext)
    {
        return Err(String::from(
            "kernel omitted ProjectStratifiedContext effect in Phase 2/3",
        ));
    }

    let monotonic_tail_seq = (state.ledger.len() as u64).max(turn_seq);
    let proj_out = kernel_step(
        state,
        CoreInput::ContextProjected {
            zone1_prefix_hash: z1_prefix.prefix_hash,
            zone2_tail_seq: monotonic_tail_seq,
        },
    )?;
    if !proj_out
        .effects
        .contains(&EffectCommand::RunBeforeModelHooks)
    {
        return Err(String::from(
            "kernel omitted RunBeforeModelHooks effect in Phase 3",
        ));
    }

    let pre_out = kernel_step(state, CoreInput::PreModelCleared)?;
    if !pre_out.effects.contains(&EffectCommand::StreamModel) {
        return Err(String::from("kernel omitted StreamModel effect in Phase 4"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn perform_sync_compaction_rollover(
    state: &mut CoreState,
    router: &mut ModelRouter<'_>,
    step_arena: &mut StepArena,
    proj_cfg: &ProjectionConfig,
    z1_prefix: &SessionPrefix,
    pressure_tokens: u64,
    verified_reads: &BTreeSet<String>,
    cfg: &SessionConfig,
    blackboard: Option<&EpistemicBlackboard>,
    pinned_work_item: Option<&str>,
    session_tokens: &mut TokenBreakdown,
    task_cost: &mut u64,
    spent_nusd: &AtomicU64,
) -> Result<hexcore_kernel::ledger::EventId, String> {
    let branch = state.ledger.active_branch();
    let Some(last_rec) = branch.last() else {
        return Err(String::from("cannot compact empty ledger branch"));
    };
    let covered_id = last_rec.id;
    let covered_seq = last_rec.seq;
    let bb_cap = ((cfg.usable_input_tokens as usize) / 2).clamp(1_024, 3_072);
    let bb_slice = blackboard
        .map(|bb| bb.project_zone3_slice(bb_cap))
        .filter(|s| !s.is_empty());

    if let Some(compressor) = router.compressor.as_deref_mut() {
        let (comp_epoch, prior_summary, events_to_fold) = {
            let ctx = project_context_in(
                &state.ledger,
                z1_prefix,
                state.active_turn,
                state.turn_status,
                VolatileTail::default(),
                proj_cfg,
                &*step_arena,
            )
            .map_err(|e| format!("compaction projection failed: {e:?}"))?;

            let mut prior = None;
            let mut fold = Vec::new();
            for entry in ctx.zone2_entries {
                match entry {
                    DerivedTurnEntry::CompactionSummary { summary_utf8, .. } => {
                        prior = Some(summary_utf8);
                    }
                    other => fold.push(other),
                }
            }
            (
                ctx.cache_breakpoint.compaction_epoch.saturating_add(1),
                prior,
                fold,
            )
        };
        step_arena
            .reset()
            .map_err(|e| format!("step_arena reset failed during compaction: {e}"))?;

        let filtered_fold = if blackboard.is_some() {
            Some(filter_entries_for_compaction(&events_to_fold, true))
        } else {
            None
        };
        let req = CompactionRequest {
            epoch: comp_epoch,
            covered_through_event: covered_id,
            covered_through_seq: covered_seq,
            prior_summary: prior_summary.as_deref(),
            events_to_fold: filtered_fold.as_deref().unwrap_or(&events_to_fold),
            target_max_tokens: 2_048,
            sampling: cfg.sampling,
        };
        if let Ok(receipt) = compressor.compress_span_dyn(req) {
            session_tokens.accum_assign(&receipt.usage);
            let comp_cost = cfg.pricing.cost_nusd(
                receipt.usage.billed_input,
                receipt.usage.cached_read,
                receipt.usage.billed_output,
            );
            *task_cost = task_cost.saturating_add(comp_cost);
            reconcile_budget_nusd(spent_nusd, cfg.limit_nusd, 0, comp_cost);
            let mut summary = receipt.output.summary_utf8;
            if let Some(meta) = pinned_work_item {
                summary.push_str(&format!(
                    "\nPinned work-item metadata (already retrieved via inspect_work_item — do NOT call inspect_work_item again): {meta}"
                ));
            }
            if let Some(ref slice) = bb_slice {
                summary.push_str(BLACKBOARD_ROLLOVER_HEADER);
                summary.push_str(slice);
            }
            return state
                .append_compaction_rollover(
                    receipt.output.covered_through_event,
                    summary,
                    pressure_tokens,
                )
                .map_err(|e| format!("compaction rollover failed: {e:?}"));
        }
    }

    let mut objective = String::new();
    let mut settled_count = 0usize;
    for rec in &branch {
        match &rec.kind {
            SessionEvent::UserMessage { content } if objective.is_empty() => {
                objective = content.chars().take(512).collect();
            }
            SessionEvent::ToolCallSettled { .. } => {
                settled_count += 1;
            }
            _ => {}
        }
    }
    let reads: Vec<&str> = verified_reads.iter().map(String::as_str).take(64).collect();
    let mut summary_text = format!(
        "Objective: {objective}\nFolded tool settlements: {settled_count}\nVerified read paths: [{}]",
        reads.join(", ")
    );
    if let Some(meta) = pinned_work_item {
        summary_text.push_str(&format!(
            "\nPinned work-item metadata (already retrieved via inspect_work_item — do NOT call inspect_work_item again): {meta}"
        ));
    }
    if let Some(slice) = bb_slice {
        summary_text.push_str(BLACKBOARD_ROLLOVER_HEADER);
        summary_text.push_str(&slice);
    }
    state
        .append_compaction_rollover(covered_id, summary_text, pressure_tokens)
        .map_err(|e| format!("compaction rollover failed: {e:?}"))
}

pub(crate) fn append_tool_result_notice(result_json: &mut String, notice: &str) {
    let trimmed = result_json.trim_end();
    if let Some(prefix) = trimmed.strip_suffix('}') {
        let mut rebuilt = String::with_capacity(prefix.len() + notice.len() + 32);
        rebuilt.push_str(prefix);
        if !prefix.trim_end().ends_with('{') {
            rebuilt.push(',');
        }
        rebuilt.push_str("\"harness_notice\":");
        push_json_escaped(&mut rebuilt, notice);
        rebuilt.push('}');
        *result_json = rebuilt;
    } else {
        result_json.push_str("\n[Harness Notice: ");
        result_json.push_str(notice);
        result_json.push(']');
    }
}

pub(crate) fn append_turn_budget_telemetry(
    result_json: &mut String,
    used_turns: usize,
    max_turns: usize,
) {
    let remaining_tool_turns = max_turns.saturating_sub(used_turns).saturating_sub(1);
    let snippet = format!(
        "\"turn_budget\":{{\"used\":{used_turns},\"max\":{max_turns},\"remaining_tool_turns\":{remaining_tool_turns}}}"
    );
    let trimmed = result_json.trim_end();
    if let Some(prefix) = trimmed.strip_suffix('}') {
        let mut rebuilt = String::with_capacity(prefix.len() + snippet.len() + 4);
        rebuilt.push_str(prefix);
        if !prefix.trim_end().ends_with('{') {
            rebuilt.push(',');
        }
        rebuilt.push_str(&snippet);
        rebuilt.push('}');
        *result_json = rebuilt;
    } else {
        result_json.push_str(&format!(
            "\n[Turn Budget: used={used_turns} max={max_turns} remaining_tool_turns={remaining_tool_turns}]"
        ));
    }
}

const FINAL_TURN_NOTICE: &str = "Final turn reached. Do NOT emit any tool_calls on this turn; synthesize your complete grounded report now citing observed `<alias>:<relative_path>` files.";

pub(crate) fn build_final_turn_notice(verified_reads: &BTreeSet<String>) -> String {
    if verified_reads.is_empty() {
        return String::from(FINAL_TURN_NOTICE);
    }
    let list: Vec<&str> = verified_reads.iter().map(String::as_str).take(64).collect();
    format!(
        "{FINAL_TURN_NOTICE} Cite ONLY `<alias>:<relative_path>` files from your verified read set in this session: [{}]. Never cite unread or guessed paths.",
        list.join(", ")
    )
}

pub(crate) fn push_unique<T: Copy + PartialEq>(dst: &mut Vec<T>, src: &[T]) {
    for &item in src {
        if !dst.contains(&item) {
            dst.push(item);
        }
    }
}
