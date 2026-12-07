//! Unified single-brain multi-turn workflow engine (`hexcore-runtime::farm`).
//!
//! Routes every session exclusively through `hexcore_kernel::step` (dispatching on
//! emitted `EffectCommand` values rather than discarding them),
//! `hexcore_kernel::context::project_context_in`, `PolicyGate`, and
//! `TelemetryPort`, projecting `StratifiedPrompt` directly from `SessionLedger`
//! with zero parallel `Vec<ChatMessage>` shadows.
//!
//! Time complexity: `O(N * T * (B_sse + B_slice))` across `N` sessions, `T` turns,
//! streamed SSE bytes `B_sse`, and bounded repository slice reads `B_slice`.
//! Space complexity: `O(C * (Q_arena + T * B_msg))` across `C` concurrent workers.

mod catalog;
mod repo_tools;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use hexcore_arena::StepArena;
use hexcore_kernel::context::{
    ConvergencePolicy, CoreToolDescriptor, ModelDialect, ProjectionConfig, RuleOverflowPolicy,
    SessionPrefix, ToolCallPrior, VolatileTail, project_context_in,
};
pub use hexcore_kernel::json::push_json_escaped;
use hexcore_kernel::ledger::{AttemptId, RequestId, SessionEvent, ToolCallId, TurnId, WorkItemId};
use hexcore_kernel::step::{
    CoreInput, CoreState, EffectCommand, InterventionVerdict as KernelVerdict, StepOutcome,
    StepPhase, TokenBudgetSnapshot, step,
};
use hexcore_kernel::telemetry::{
    HarnessInefficiencyClass, ModelInefficiencyClass, TokenBreakdown, TurnClassificationInput,
    classify_turn_inefficiencies,
};
use hexcore_ports::compaction::to_structured_wire_prompt;
use hexcore_ports::containment::{GateDecision, ResolvedArgs};
use hexcore_ports::model::{
    ModelStreamDelta, ModelStreamError, ModelStreamPort, ProjectedMessage, StopReason,
    ToolCallRecord, ToolChoiceMode,
};
use hexcore_ports::telemetry::{
    SessionObservation, TelemetryPort, ToolObservation, TurnObservation,
};

use crate::experiment::PricingSchedule;

pub use catalog::{FARM_TASKS, FarmTask, WorkItemSpec, load_work_items};
pub use repo_tools::farm_tool_specs;
use repo_tools::{
    build_policy_gate, canonicalize_repos, execute_grounded_or_catalog_tool, json_error,
    verify_citations,
};

/// Configuration for a multi-turn `hexcore farm` run executed inside `hexcore-runtime`.
pub struct FarmRunConfig {
    pub model_id: String,
    pub provider_label: String,
    pub service_tier_label: String,
    pub max_output_tokens: u32,
    pub convergence_override: Option<ConvergencePolicy>,
    pub out_path: String,
    pub manifest: Option<String>,
    pub repos: Vec<(String, String)>,
    pub reports_dir: Option<String>,
    pub limit: usize,
    pub concurrency: usize,
    pub max_turns: usize,
    pub budget_usd: f64,
    pub pricing: PricingSchedule,
    pub llm_fake: bool,
}

/// Summary of a completed `hexcore farm` batch.
#[derive(Debug, Clone)]
pub struct FarmSummary {
    pub completed: usize,
    pub failed: usize,
    pub skipped_budget: usize,
    pub total_turns: u64,
    pub total_tool_calls: u64,
    pub total_input_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_output_tokens: u64,
    pub total_reasoning_tokens: u64,
    pub spent_nusd: u64,
    pub wall_ms: u128,
    pub telemetry_accepted: u64,
    pub verified_citations: u64,
    pub invalid_citations: u64,
    pub model_inefficiency_hits: u64,
    pub harness_inefficiency_hits: u64,
}

#[derive(Debug, Clone)]
struct ToolExecTrace {
    tool_name: String,
    arguments_json: String,
    result_json: String,
    ok: bool,
    policy_denied: bool,
    duration_ns: u64,
}

#[derive(Debug, Clone)]
struct TurnTrace {
    turn_index: u32,
    tokens: TokenBreakdown,
    ttft_ns: u64,
    stream_ns: u64,
    sse_frames: u32,
    capacity_retries: u32,
    reasoning_content: String,
    visible_output: String,
    tool_calls: Vec<ToolCallRecord>,
    tool_executions: Vec<ToolExecTrace>,
    model_inefficiencies: Vec<ModelInefficiencyClass>,
    harness_inefficiencies: Vec<HarnessInefficiencyClass>,
}

struct TaskExecutionOutcome {
    item: WorkItemSpec,
    correlation_id: String,
    run_id: String,
    status: &'static str,
    vendor_tuning: &'static str,
    convergence_policy: &'static str,
    turns: u64,
    tool_calls: u64,
    tokens: TokenBreakdown,
    verified_citations: u32,
    invalid_citations: u32,
    model_inefficiencies: Vec<ModelInefficiencyClass>,
    harness_inefficiencies: Vec<HarnessInefficiencyClass>,
    trajectory: Vec<TurnTrace>,
    cost_nusd: u64,
    wall_ms: u128,
    final_visible: String,
    error: Option<String>,
}

fn kernel_step(state: &mut CoreState, input: CoreInput) -> Result<StepOutcome, String> {
    step(state, input).map_err(|e| format!("kernel_step_error: {e:?}"))
}

/// Drives Phases 2 -> 4 by honoring `StepOutcome.effects` (`RunSyncCompactionOrRollover`,
/// `ProjectStratifiedContext`, `RunBeforeModelHooks`) rather than discarding kernel effects.
fn drive_pre_inference_phases(
    state: &mut CoreState,
    epoch: u64,
    usable_input_tokens: u64,
    last_pressure: &mut u64,
    z1_prefix_hash: u64,
    turn_seq: u64,
    verified_reads: &BTreeSet<String>,
) -> Result<(), String> {
    let mut lease_out = kernel_step(
        state,
        CoreInput::LeaseReady {
            epoch,
            budget: TokenBudgetSnapshot {
                usable_input_tokens,
                pressure_tokens: *last_pressure,
                shadow_delta_tokens: 0,
            },
        },
    )?;

    if lease_out
        .effects
        .contains(&EffectCommand::RunSyncCompactionOrRollover)
    {
        let summary_event =
            perform_sync_compaction_rollover(state, *last_pressure, verified_reads)?;
        lease_out = kernel_step(
            state,
            CoreInput::CompactionSettled {
                compacted_summary_event: Some(summary_event),
            },
        )?;
        *last_pressure = (*last_pressure / 4).max(1);
    }

    if !lease_out
        .effects
        .contains(&EffectCommand::ProjectStratifiedContext)
    {
        return Err(String::from(
            "kernel omitted ProjectStratifiedContext effect in Phase 2/3",
        ));
    }

    let proj_out = kernel_step(
        state,
        CoreInput::ContextProjected {
            zone1_prefix_hash: z1_prefix_hash,
            zone2_tail_seq: turn_seq,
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

/// Folds earlier tool-heavy events into a bounded deterministic `CompactionSummary`
/// while keeping the initial `UserMessage` objective and verified read-set intact.
fn perform_sync_compaction_rollover(
    state: &mut CoreState,
    pressure_tokens: u64,
    verified_reads: &BTreeSet<String>,
) -> Result<hexcore_kernel::ledger::EventId, String> {
    let branch = state.ledger.active_branch();
    let Some(last_rec) = branch.last() else {
        return Err(String::from("cannot compact empty ledger branch"));
    };
    let covered_id = last_rec.id;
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
    let summary_text = format!(
        "Objective: {objective}\nFolded tool settlements: {settled_count}\nVerified read paths: [{}]",
        reads.join(", ")
    );
    state
        .append_compaction_rollover(covered_id, summary_text, pressure_tokens)
        .map_err(|e| format!("compaction rollover failed: {e:?}"))
}

fn append_tool_result_notice(result_json: &mut String, notice: &str) {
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

fn append_turn_budget_telemetry(result_json: &mut String, used_turns: usize, max_turns: usize) {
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

const CATALOG_SYSTEM_PROMPT: &str = "\
You are a principal platform/infrastructure engineer and systems philosopher running inside HexCore. \
For every task, call at least two of your available tools across turns before giving your final answer. \
Write a direct, mechanism-first synthesis with concrete failure modes, invariants, and trade-offs.";

const AUDIT_SYSTEM_PROMPT: &str = "\
You are a principal systems auditor running inside HexCore. \
First call `inspect_work_item` to retrieve target metadata and `seed_paths`. \
Then use `read_files_batch` (up to 4 files at once) and `list_directory` to inspect `seed_paths` and key modules together, \
passing plain literal keywords or '|'-separated terms (never regex) to `search_repo`. \
Complete your repository inspection within 4 to 6 turns so you reserve a final turn to write a thorough report citing exact `<alias>:<relative_path>` files. \
Synthesize: (a) Implemented Mechanisms Verified, (b) Spec-vs-Code Gaps / Failure Modes, (c) Quantitative Bounds / Invariants, and (d) Falsifiable Next Checks.";

const FINAL_TURN_NOTICE: &str = "Final turn reached. Do NOT emit any tool_calls on this turn; synthesize your complete grounded audit report now citing observed `<alias>:<relative_path>` files.";

fn build_final_turn_notice(verified_reads: &BTreeSet<String>) -> String {
    if verified_reads.is_empty() {
        return String::from(FINAL_TURN_NOTICE);
    }
    let list: Vec<&str> = verified_reads.iter().map(String::as_str).take(64).collect();
    format!(
        "{FINAL_TURN_NOTICE} Cite ONLY `<alias>:<relative_path>` files from your verified read set in this session: [{}]. Never cite unread or guessed paths.",
        list.join(", ")
    )
}

pub(crate) fn try_reserve_budget_nusd(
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

pub(crate) fn reconcile_budget_nusd(spent: &AtomicU64, limit: u64, reserved: u64, actual: u64) {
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

#[allow(clippy::too_many_arguments)]
fn run_single_task<P: ModelStreamPort<Err = ModelStreamError>>(
    port: &mut P,
    item: WorkItemSpec,
    work_num: u64,
    correlation_id: &str,
    run_id: &str,
    max_turns: usize,
    max_output_tokens: u32,
    dialect: ModelDialect,
    convergence: ConvergencePolicy,
    pricing: PricingSchedule,
    spent_nusd: &AtomicU64,
    limit_nusd: u64,
    repos: &BTreeMap<String, PathBuf>,
    telemetry: &dyn TelemetryPort,
    provider_label: &str,
    model_label: &str,
    tier_label: &str,
) -> TaskExecutionOutcome {
    let t_start = Instant::now();
    let grounded = !repos.is_empty();
    let mut tools = farm_tool_specs(grounded);
    tools.sort_by(|a, b| a.name.cmp(&b.name));
    let mut sys_prompt = String::from(if grounded {
        AUDIT_SYSTEM_PROMPT
    } else {
        CATALOG_SYSTEM_PROMPT
    });
    if grounded && dialect.tool_call_prior == ToolCallPrior::SerialPrior {
        sys_prompt.push_str(
            " Use `read_files_batch` to read multiple discovered files per turn rather than issuing single-file serial turns.",
        );
    }

    let core_tools: Vec<CoreToolDescriptor> = tools
        .iter()
        .map(|t| CoreToolDescriptor {
            name: t.name.clone(),
            canonical_schema_json: t.parameters_json.clone(),
        })
        .collect();
    let z1_prefix = match SessionPrefix::new(
        sys_prompt,
        String::from(if grounded {
            "readonly-repo"
        } else {
            "analytical-catalog"
        }),
        &[],
        RuleOverflowPolicy::ClampUtf8Boundary,
        core_tools,
        Vec::new(),
    ) {
        Ok(p) => p,
        Err(e) => {
            return failed_outcome(
                item,
                correlation_id,
                run_id,
                dialect.vendor_tuning.as_str(),
                convergence.as_str(),
                format!("session prefix build failed: {e:?}"),
                t_start.elapsed().as_millis(),
            );
        }
    };

    let mut state = CoreState::new(WorkItemId(u128::from(work_num)), 8);
    let mut active_epoch = 0u64;
    if let Err(err) = kernel_step(
        &mut state,
        CoreInput::Submit {
            request_id: RequestId(1),
            turn_id: TurnId(1),
            text: item.prompt.clone(),
        },
    ) {
        return failed_outcome(
            item,
            correlation_id,
            run_id,
            dialect.vendor_tuning.as_str(),
            convergence.as_str(),
            err,
            t_start.elapsed().as_millis(),
        );
    }

    let proj_cfg = ProjectionConfig {
        target_family: dialect.provider_family,
        origin_family: dialect.provider_family,
        require_intra_turn_reasoning: false,
        fold_sealed_reasoning: dialect.user_msg_folds_prior_reasoning,
        inline_tool_token_cap: 16_384,
        shadow_bytes_per_token: 3,
    };

    let mut gate = build_policy_gate(repos);
    let mut turns = 0u64;
    let mut total_tool_calls = 0u64;
    let mut session_tokens = TokenBreakdown::default();
    let mut task_cost = 0u64;
    let mut final_visible = String::new();
    let mut last_err: Option<String> = None;
    let mut last_pressure = 0u64;
    let mut prior_cached_read = 0u64;
    let mut prior_reasoning_present = false;
    let mut seen_tool_sigs: BTreeSet<(String, String)> = BTreeSet::new();
    let mut seen_reads: BTreeSet<String> = BTreeSet::new();
    let mut verified_read_paths: BTreeSet<String> = BTreeSet::new();
    let mut trajectory = Vec::new();
    let mut sess_model_ineff = Vec::new();
    let mut sess_harness_ineff = Vec::new();
    let mut verified_citations = 0u32;
    let mut invalid_citations = 0u32;
    let mut next_tool_num = 1u64;

    let mut step_arena = match StepArena::new(4 * 1024 * 1024, false) {
        Ok(arena) => arena,
        Err(err) => {
            return failed_outcome(
                item,
                correlation_id,
                run_id,
                dialect.vendor_tuning.as_str(),
                convergence.as_str(),
                format!("step arena init failed: {err}"),
                t_start.elapsed().as_millis(),
            );
        }
    };

    let desired_turn_reserve = pricing.cost_nusd(32_768, 0, 4_096).max(1);
    let min_turn_reserve = pricing.cost_nusd(4_096, 0, 512).max(1);

    for turn_idx in 0..max_turns.max(1) {
        let Some(reserved_nusd) = try_reserve_budget_nusd(
            spent_nusd,
            limit_nusd,
            desired_turn_reserve,
            min_turn_reserve,
        ) else {
            last_err = Some(String::from("budget_ceiling_reached"));
            break;
        };
        turns += 1;
        let was_active = state.has_active_lease();
        let epoch = active_epoch;
        if let Err(err) = drive_pre_inference_phases(
            &mut state,
            epoch,
            262_144,
            &mut last_pressure,
            z1_prefix.prefix_hash,
            (turn_idx + 1) as u64,
            &verified_read_paths,
        ) {
            reconcile_budget_nusd(spent_nusd, limit_nusd, reserved_nusd, 0);
            last_err = Some(err);
            break;
        }
        if !was_active && state.has_active_lease() {
            active_epoch += 1;
        }

        let mut tail = VolatileTail::default();
        let is_terminal_turn = turn_idx + 1 == max_turns && turn_idx > 0;
        let use_vendor_tool_choice_none = is_terminal_turn
            && match convergence {
                ConvergencePolicy::ToolChoiceNone => true,
                ConvergencePolicy::TwoStageEscalation => {
                    dialect.honors_tool_choice_none && !dialect.tool_choice_mutates_prefix
                }
                ConvergencePolicy::ToolResultNotice | ConvergencePolicy::ProseUserNotice => false,
            };
        let detach_tools_for_synthesis = is_terminal_turn
            && convergence == ConvergencePolicy::TwoStageEscalation
            && !use_vendor_tool_choice_none
            && dialect.supports_toolless_synthesis_turn;
        let escalate_terminal_user = is_terminal_turn
            && (convergence == ConvergencePolicy::ProseUserNotice
                || (convergence == ConvergencePolicy::TwoStageEscalation
                    && !use_vendor_tool_choice_none));
        let notice_text = build_final_turn_notice(&verified_read_paths);
        if escalate_terminal_user {
            tail.steering_feedback
                .push(format!("[System Notice: {notice_text}]"));
        }

        let turn_tools = if detach_tools_for_synthesis {
            Vec::new()
        } else {
            tools.clone()
        };
        let tool_choice = if use_vendor_tool_choice_none {
            ToolChoiceMode::None
        } else {
            ToolChoiceMode::Auto
        };

        let prompt = {
            let ctx = match project_context_in(
                &state.ledger,
                &z1_prefix,
                state.active_turn,
                state.turn_status,
                tail,
                &proj_cfg,
                &step_arena,
            ) {
                Ok(c) => c,
                Err(e) => {
                    reconcile_budget_nusd(spent_nusd, limit_nusd, reserved_nusd, 0);
                    last_err = Some(format!("project_context_in failed: {e:?}"));
                    break;
                }
            };

            to_structured_wire_prompt(
                &ctx,
                turn_tools,
                tool_choice,
                dialect,
                Some(run_id.to_owned()),
                max_output_tokens,
                (turn_idx + 1) as u64,
            )
        };
        if let Err(err) = step_arena.reset() {
            reconcile_budget_nusd(spent_nusd, limit_nusd, reserved_nusd, 0);
            last_err = Some(format!("step_arena reset failed: {err}"));
            break;
        }

        let reasoning_preserved = !prior_reasoning_present
            || prompt.structured.as_ref().is_some_and(|v| {
                v.messages.iter().any(|m| {
                    matches!(
                        m,
                        ProjectedMessage::Assistant {
                            reasoning_content: Some(rc),
                            ..
                        } if !rc.is_empty()
                    )
                })
            });

        let stream = match port.stream(&prompt) {
            Ok(s) => s,
            Err(e) => {
                reconcile_budget_nusd(spent_nusd, limit_nusd, reserved_nusd, 0);
                last_err = Some(format!("stream_start: {e:?}"));
                break;
            }
        };

        let mut visible = String::new();
        let mut reasoning = String::new();
        let mut tool_acc: BTreeMap<u16, ToolCallRecord> = BTreeMap::new();
        let mut turn_tokens = TokenBreakdown::default();
        let mut stop_reason_str = String::from("EndTurn");
        let mut ttft_ns = 0u64;
        let mut stream_ns = 0u64;
        let mut sse_frames = 0u32;
        let mut capacity_retries = 0u32;

        for item_delta in stream {
            match item_delta {
                Ok(ModelStreamDelta::ReasoningDelta(r)) => reasoning.push_str(&r),
                Ok(ModelStreamDelta::VisibleTextDelta(v)) => visible.push_str(&v),
                Ok(ModelStreamDelta::ToolCallFragment {
                    index,
                    call_id,
                    tool_name,
                    json_args_fragment,
                }) => {
                    let entry = tool_acc.entry(index).or_insert_with(|| ToolCallRecord {
                        id: String::new(),
                        name: String::new(),
                        arguments_json: String::new(),
                    });
                    if !call_id.is_empty() {
                        entry.id = call_id;
                    }
                    if !tool_name.is_empty() {
                        entry.name.push_str(&tool_name);
                    }
                    entry.arguments_json.push_str(&json_args_fragment);
                }
                Ok(ModelStreamDelta::UsageTelemetry {
                    input_tokens,
                    cached_input_tokens,
                    output_tokens,
                    reasoning_tokens,
                    pressure_tokens,
                }) => {
                    turn_tokens = TokenBreakdown::from_provider_usage(
                        input_tokens,
                        cached_input_tokens,
                        output_tokens,
                        reasoning_tokens,
                    );
                    last_pressure = pressure_tokens;
                }
                Ok(ModelStreamDelta::StreamTiming {
                    ttft_ns: t,
                    stream_ns: s,
                    sse_frames: f,
                    capacity_retries: r,
                }) => {
                    ttft_ns = t;
                    stream_ns = s;
                    sse_frames = f;
                    capacity_retries = r;
                }
                Ok(ModelStreamDelta::Terminal(reason)) => {
                    stop_reason_str = match reason {
                        StopReason::EndTurn => String::from("EndTurn"),
                        StopReason::ToolUse => String::from("ToolUse"),
                        StopReason::MaxTokens => String::from("MaxTokens"),
                        StopReason::UserAborted => String::from("UserAborted"),
                        StopReason::Fault(s) => format!("Fault:{s}"),
                    };
                }
                Err(e) => {
                    last_err = Some(format!("stream_delta: {e:?}"));
                    break;
                }
            }
        }

        let mut calls: Vec<ToolCallRecord> = tool_acc
            .into_values()
            .enumerate()
            .map(|(i, mut c)| {
                if c.id.is_empty() {
                    c.id = format!("call_{}_{}_{}", item.id, turn_idx, i);
                }
                c
            })
            .collect();

        // Terminal synthesis guard: if tools were detached (`tools: []`) and the hosted parser
        // still emitted spurious tool calls alongside visible report text, drop the unrequested
        // tool calls so the synthesized report seals cleanly rather than degrading to `partial`.
        let mut spurious_detached_tool_call = false;
        if detach_tools_for_synthesis && !calls.is_empty() {
            spurious_detached_tool_call = true;
            if !visible.trim().is_empty() {
                calls.clear();
            }
        }

        session_tokens.accum_assign(&turn_tokens);
        let turn_cost = pricing.cost_nusd(
            turn_tokens.billed_input,
            turn_tokens.cached_read,
            turn_tokens.billed_output,
        );
        task_cost = task_cost.saturating_add(turn_cost);
        reconcile_budget_nusd(spent_nusd, limit_nusd, reserved_nusd, turn_cost);

        if last_err.is_some() {
            break;
        }

        let attempt_id = AttemptId((turn_idx + 1) as u32);
        if (!visible.is_empty() || !reasoning.is_empty())
            && let Err(err) = kernel_step(
                &mut state,
                CoreInput::ModelDelta {
                    attempt_id,
                    reasoning_delta: (!reasoning.is_empty()).then_some(reasoning.clone()),
                    visible_delta: (!visible.is_empty()).then_some(visible.clone()),
                },
            )
        {
            last_err = Some(err);
            break;
        }

        let proposed: Vec<(ToolCallId, String, String)> = calls
            .iter()
            .map(|c| {
                let id = ToolCallId(next_tool_num);
                next_tool_num += 1;
                (id, c.name.clone(), c.arguments_json.clone())
            })
            .collect();
        if let Err(err) = kernel_step(
            &mut state,
            CoreInput::ModelStreamFinished {
                attempt_id,
                proposed_tools: proposed.clone(),
            },
        ) {
            last_err = Some(err);
            break;
        }

        if calls.is_empty() {
            let (vc, ic) = verify_citations(&visible, repos);
            verified_citations = vc;
            invalid_citations = ic;
            final_visible = visible.clone();
            if let Err(err) = kernel_step(
                &mut state,
                CoreInput::InboxChecked {
                    steer: None,
                    completion_verified: true,
                },
            ) {
                last_err = Some(err);
                break;
            }

            let (model_ineff, mut harness_ineff) =
                classify_turn_inefficiencies(&TurnClassificationInput {
                    turn_index: turn_idx as u32,
                    tokens: turn_tokens,
                    prior_cached_read,
                    visible_output_chars: visible.len(),
                    tool_calls_emitted: u32::from(spurious_detached_tool_call),
                    repeated_tool_signature_count: 0,
                    redundant_read_count: 0,
                    citation_failure: ic > 0,
                    prefix_digest_changed: false,
                    prior_reasoning_present,
                    reasoning_preserved_in_payload: reasoning_preserved,
                    tool_choice_none_requested: tool_choice == ToolChoiceMode::None
                        || spurious_detached_tool_call,
                    ..TurnClassificationInput::default()
                });
            let receipt = telemetry.record_turn(&TurnObservation {
                correlation_id: correlation_id.to_owned(),
                run_id: run_id.to_owned(),
                work_item_id: item.id.clone(),
                provider: provider_label.to_owned(),
                model: model_label.to_owned(),
                service_tier: tier_label.to_owned(),
                turn_index: turn_idx as u32,
                step_phase: format!("{:?}", state.phase),
                prefix_digest: z1_prefix.prefix_hash,
                prefix_digest_changed: false,
                tokens: turn_tokens,
                ttft_ns,
                stream_ns,
                sse_frames,
                capacity_retries,
                visible_output_chars: visible.len(),
                reasoning_chars: reasoning.len(),
                reasoning_preserved_in_payload: reasoning_preserved,
                tool_calls_emitted: 0,
                stop_reason: stop_reason_str,
                model_inefficiencies: model_ineff.clone(),
                harness_inefficiencies: harness_ineff.clone(),
            });
            if receipt.dropped_backpressure {
                harness_ineff.push(HarnessInefficiencyClass::ChannelBackpressure);
            }
            if !receipt.accepted && receipt.error.is_some() {
                harness_ineff.push(HarnessInefficiencyClass::SpindleCustodyError);
            }
            push_unique(&mut sess_model_ineff, &model_ineff);
            push_unique(&mut sess_harness_ineff, &harness_ineff);
            trajectory.push(TurnTrace {
                turn_index: turn_idx as u32,
                tokens: turn_tokens,
                ttft_ns,
                stream_ns,
                sse_frames,
                capacity_retries,
                reasoning_content: reasoning,
                visible_output: visible,
                tool_calls: Vec::new(),
                tool_executions: Vec::new(),
                model_inefficiencies: model_ineff,
                harness_inefficiencies: harness_ineff,
            });
            break;
        }

        let this_turn_had_reasoning = !reasoning.is_empty();
        let mut repeated_sigs = 0u32;
        let mut redundant_reads = 0u32;
        let mut policy_denied_count = 0u32;
        let mut schema_failed = false;
        let mut turn_execs = Vec::with_capacity(calls.len());
        let inject_notice_in_last_tool =
            convergence == ConvergencePolicy::ToolResultNotice && turn_idx + 2 == max_turns;
        let inject_budget_in_last_tool =
            convergence == ConvergencePolicy::TwoStageEscalation && turn_idx + 1 < max_turns;

        for (c_idx, ((tc_id, _, _), call)) in proposed.iter().zip(calls.iter()).enumerate() {
            if !seen_tool_sigs.insert((call.name.clone(), call.arguments_json.clone())) {
                repeated_sigs += 1;
            }
            if call.name == "read_file_slice" && !seen_reads.insert(call.arguments_json.clone()) {
                redundant_reads += 1;
            }
            let tool_t0 = Instant::now();
            let decision = gate.evaluate(ResolvedArgs {
                tool_name: call.name.clone(),
                call_id: format!("call_{}", tc_id.0),
                canonical_json: call.arguments_json.clone(),
            });

            let (result_json, tool_ok, policy_denied, err_code) = match decision {
                GateDecision::Denied { rule_id, reason } => {
                    policy_denied_count += 1;
                    let combined_reason = format!("{rule_id}: {reason}");
                    match kernel_step(
                        &mut state,
                        CoreInput::InterventionResolved {
                            tool_call_id: *tc_id,
                            verdict: KernelVerdict::Deny {
                                reason: combined_reason.clone(),
                            },
                        },
                    ) {
                        Ok(out) if out.next_phase == StepPhase::Phase9VerifySealReclaim => {
                            if let Err(err) = kernel_step(
                                &mut state,
                                CoreInput::InboxChecked {
                                    steer: None,
                                    completion_verified: false,
                                },
                            ) {
                                last_err = Some(err);
                                break;
                            }
                        }
                        Ok(_) => {}
                        Err(err) => {
                            last_err = Some(err);
                            break;
                        }
                    }
                    let mut preview =
                        String::from("{\"ok\":false,\"error\":\"policy_denied\",\"reason\":");
                    push_json_escaped(&mut preview, &combined_reason);
                    preview.push('}');
                    (preview, false, true, Some(rule_id))
                }
                GateDecision::Guided { notes } => {
                    policy_denied_count += 1;
                    let feedback: String = notes
                        .iter()
                        .map(|n| format!("{}: {}", n.handler_id, n.message))
                        .collect::<Vec<_>>()
                        .join("; ");
                    match kernel_step(
                        &mut state,
                        CoreInput::InterventionResolved {
                            tool_call_id: *tc_id,
                            verdict: KernelVerdict::Guide {
                                feedback: feedback.clone(),
                            },
                        },
                    ) {
                        Ok(out) if out.next_phase == StepPhase::Phase9VerifySealReclaim => {
                            if let Err(err) = kernel_step(
                                &mut state,
                                CoreInput::InboxChecked {
                                    steer: None,
                                    completion_verified: false,
                                },
                            ) {
                                last_err = Some(err);
                                break;
                            }
                        }
                        Ok(_) => {}
                        Err(err) => {
                            last_err = Some(err);
                            break;
                        }
                    }
                    let mut preview = String::from(
                        "{\"ok\":false,\"error\":\"intervention_guided\",\"feedback\":",
                    );
                    push_json_escaped(&mut preview, &feedback);
                    preview.push('}');
                    (
                        preview,
                        false,
                        true,
                        Some(String::from("intervention_guided")),
                    )
                }
                GateDecision::ConfirmPending {
                    rule_id,
                    prompt: confirm_prompt,
                    ..
                } => {
                    policy_denied_count += 1;
                    if let Err(err) = kernel_step(
                        &mut state,
                        CoreInput::InterventionResolved {
                            tool_call_id: *tc_id,
                            verdict: KernelVerdict::Confirm {
                                prompt_digest: [0u8; 32],
                            },
                        },
                    ) {
                        last_err = Some(err);
                        break;
                    }
                    if let Err(err) = kernel_step(
                        &mut state,
                        CoreInput::PreExecClaimPersisted {
                            tool_call_id: *tc_id,
                        },
                    ) {
                        last_err = Some(err);
                        break;
                    }
                    last_err = Some(format!("confirm_required ({rule_id}): {confirm_prompt}"));
                    (
                        json_error(&format!("confirm_required ({rule_id}): {confirm_prompt}")),
                        false,
                        true,
                        Some(rule_id),
                    )
                }
                GateDecision::Cleared { args, .. } => {
                    if let Err(err) = kernel_step(
                        &mut state,
                        CoreInput::InterventionResolved {
                            tool_call_id: *tc_id,
                            verdict: KernelVerdict::Proceed,
                        },
                    ) {
                        last_err = Some(err);
                        break;
                    }
                    let claim_out = match kernel_step(
                        &mut state,
                        CoreInput::PreExecClaimPersisted {
                            tool_call_id: *tc_id,
                        },
                    ) {
                        Ok(o) => o,
                        Err(err) => {
                            last_err = Some(err);
                            break;
                        }
                    };
                    debug_assert!(
                        claim_out
                            .effects
                            .iter()
                            .any(|e| matches!(e, EffectCommand::DispatchSandboxedTool { .. }))
                    );
                    let (mut res, ok, schema_err) = execute_grounded_or_catalog_tool(
                        &call.name,
                        &args.canonical_json,
                        &item,
                        repos,
                        &mut verified_read_paths,
                    );
                    if schema_err {
                        schema_failed = true;
                    }
                    if inject_notice_in_last_tool && c_idx + 1 == calls.len() {
                        append_tool_result_notice(&mut res, &notice_text);
                    } else if inject_budget_in_last_tool && c_idx + 1 == calls.len() {
                        append_turn_budget_telemetry(&mut res, turn_idx + 1, max_turns);
                    }
                    if let Err(err) = kernel_step(
                        &mut state,
                        CoreInput::ToolResult {
                            tool_call_id: *tc_id,
                            inline_preview: res.clone(),
                            handle_ref: None,
                            requires_offload: false,
                            is_error: !ok,
                        },
                    ) {
                        last_err = Some(err);
                        break;
                    }
                    if let Err(err) = kernel_step(&mut state, CoreInput::AfterHooksSettled) {
                        last_err = Some(err);
                        break;
                    }
                    if let Err(err) = kernel_step(
                        &mut state,
                        CoreInput::InboxChecked {
                            steer: None,
                            completion_verified: false,
                        },
                    ) {
                        last_err = Some(err);
                        break;
                    }
                    (res, ok, false, (!ok).then(|| String::from("tool_error")))
                }
            };

            let tool_ns = tool_t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            total_tool_calls += 1;
            let _ = telemetry.record_tool(&ToolObservation {
                correlation_id: correlation_id.to_owned(),
                run_id: run_id.to_owned(),
                work_item_id: item.id.clone(),
                turn_index: turn_idx as u32,
                call_index: c_idx as u32,
                tool_name: call.name.clone(),
                arguments_json: call.arguments_json.clone(),
                ok: tool_ok,
                policy_denied,
                duration_ns: tool_ns,
                result_bytes: result_json.len(),
                error_code: err_code,
            });
            turn_execs.push(ToolExecTrace {
                tool_name: call.name.clone(),
                arguments_json: call.arguments_json.clone(),
                result_json,
                ok: tool_ok,
                policy_denied,
                duration_ns: tool_ns,
            });
            if last_err.is_some() {
                break;
            }
        }

        let (model_ineff, mut harness_ineff) =
            classify_turn_inefficiencies(&TurnClassificationInput {
                turn_index: turn_idx as u32,
                tokens: turn_tokens,
                prior_cached_read,
                visible_output_chars: visible.len(),
                tool_calls_emitted: calls.len() as u32,
                repeated_tool_signature_count: repeated_sigs,
                redundant_read_count: redundant_reads,
                citation_failure: false,
                prefix_digest_changed: false,
                prior_reasoning_present,
                reasoning_preserved_in_payload: reasoning_preserved,
                policy_denied_count,
                schema_validation_failed: schema_failed,
                tool_choice_none_requested: tool_choice == ToolChoiceMode::None
                    || spurious_detached_tool_call,
                ..TurnClassificationInput::default()
            });

        let receipt = telemetry.record_turn(&TurnObservation {
            correlation_id: correlation_id.to_owned(),
            run_id: run_id.to_owned(),
            work_item_id: item.id.clone(),
            provider: provider_label.to_owned(),
            model: model_label.to_owned(),
            service_tier: tier_label.to_owned(),
            turn_index: turn_idx as u32,
            step_phase: format!("{:?}", state.phase),
            prefix_digest: z1_prefix.prefix_hash,
            prefix_digest_changed: false,
            tokens: turn_tokens,
            ttft_ns,
            stream_ns,
            sse_frames,
            capacity_retries,
            visible_output_chars: visible.len(),
            reasoning_chars: reasoning.len(),
            reasoning_preserved_in_payload: reasoning_preserved,
            tool_calls_emitted: calls.len() as u32,
            stop_reason: stop_reason_str,
            model_inefficiencies: model_ineff.clone(),
            harness_inefficiencies: harness_ineff.clone(),
        });
        if receipt.dropped_backpressure {
            harness_ineff.push(HarnessInefficiencyClass::ChannelBackpressure);
        }
        push_unique(&mut sess_model_ineff, &model_ineff);
        push_unique(&mut sess_harness_ineff, &harness_ineff);
        trajectory.push(TurnTrace {
            turn_index: turn_idx as u32,
            tokens: turn_tokens,
            ttft_ns,
            stream_ns,
            sse_frames,
            capacity_retries,
            reasoning_content: reasoning,
            visible_output: visible,
            tool_calls: calls,
            tool_executions: turn_execs,
            model_inefficiencies: model_ineff,
            harness_inefficiencies: harness_ineff,
        });
        if last_err.is_some() {
            break;
        }
        prior_cached_read = turn_tokens.cached_read;
        prior_reasoning_present = this_turn_had_reasoning;
    }

    let elapsed = t_start.elapsed();
    let status = if last_err.is_none() && !final_visible.trim().is_empty() {
        "ok"
    } else if last_err.is_none() {
        "partial"
    } else {
        "error"
    };
    let duration_ns = elapsed.as_nanos().min(u128::from(u64::MAX)) as u64;
    let cost_micro_usd = task_cost / 1_000;
    let _ = telemetry.record_session(&SessionObservation {
        correlation_id: correlation_id.to_owned(),
        run_id: run_id.to_owned(),
        work_item_id: item.id.clone(),
        source_ref: item.source_ref.clone(),
        domain: item.domain.clone(),
        provider: provider_label.to_owned(),
        model: model_label.to_owned(),
        ok: status == "ok",
        turns: turns as u32,
        tool_calls: total_tool_calls as u32,
        duration_ns,
        tokens: session_tokens,
        verified_citations,
        invalid_citations,
        cost_micro_usd,
        model_inefficiencies: sess_model_ineff.clone(),
        harness_inefficiencies: sess_harness_ineff.clone(),
        error: last_err.clone(),
    });

    TaskExecutionOutcome {
        item,
        correlation_id: correlation_id.to_owned(),
        run_id: run_id.to_owned(),
        status,
        vendor_tuning: dialect.vendor_tuning.as_str(),
        convergence_policy: convergence.as_str(),
        turns,
        tool_calls: total_tool_calls,
        tokens: session_tokens,
        verified_citations,
        invalid_citations,
        model_inefficiencies: sess_model_ineff,
        harness_inefficiencies: sess_harness_ineff,
        trajectory,
        cost_nusd: task_cost,
        wall_ms: elapsed.as_millis(),
        final_visible,
        error: last_err,
    }
}

fn failed_outcome(
    item: WorkItemSpec,
    correlation_id: &str,
    run_id: &str,
    vendor_tuning: &'static str,
    convergence_policy: &'static str,
    err: String,
    wall_ms: u128,
) -> TaskExecutionOutcome {
    TaskExecutionOutcome {
        item,
        correlation_id: correlation_id.to_owned(),
        run_id: run_id.to_owned(),
        status: "error",
        vendor_tuning,
        convergence_policy,
        turns: 0,
        tool_calls: 0,
        tokens: TokenBreakdown::default(),
        verified_citations: 0,
        invalid_citations: 0,
        model_inefficiencies: Vec::new(),
        harness_inefficiencies: Vec::new(),
        trajectory: Vec::new(),
        cost_nusd: 0,
        wall_ms,
        final_visible: String::new(),
        error: Some(err),
    }
}

fn push_unique<T: Copy + PartialEq>(dst: &mut Vec<T>, src: &[T]) {
    for &item in src {
        if !dst.contains(&item) {
            dst.push(item);
        }
    }
}

fn push_json_str_list<'a, I>(out: &mut String, items: I)
where
    I: IntoIterator<Item = &'a str>,
{
    out.push('[');
    for (idx, item) in items.into_iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_escaped(out, item);
    }
    out.push(']');
}

fn serialize_outcome_jsonl(o: &TaskExecutionOutcome) -> String {
    let mut s = String::with_capacity(1024 + o.final_visible.len());
    s.push_str("{\"task_id\":");
    push_json_escaped(&mut s, &o.item.id);
    s.push_str(",\"domain\":");
    push_json_escaped(&mut s, &o.item.domain);
    if let Some(src) = &o.item.source_ref {
        s.push_str(",\"source_ref\":");
        push_json_escaped(&mut s, src);
    }
    if let Some(repo) = &o.item.repo {
        s.push_str(",\"repo\":");
        push_json_escaped(&mut s, repo);
    }
    s.push_str(",\"correlation_id\":");
    push_json_escaped(&mut s, &o.correlation_id);
    s.push_str(",\"run_id\":");
    push_json_escaped(&mut s, &o.run_id);
    s.push_str(",\"status\":");
    push_json_escaped(&mut s, o.status);
    s.push_str(",\"vendor_tuning\":");
    push_json_escaped(&mut s, o.vendor_tuning);
    s.push_str(",\"convergence_policy\":");
    push_json_escaped(&mut s, o.convergence_policy);
    let cost_usd = o.cost_nusd as f64 / 1_000_000_000.0;
    s.push_str(&format!(
        ",\"turns\":{},\"tool_calls\":{},\"tokens\":{{\"billed_input\":{},\"cached_read\":{},\"uncached_input\":{},\"billed_output\":{},\"reasoning_tokens\":{},\"visible_output_tokens\":{},\"conserved\":{}}},\"cache_hit_bps\":{},\"reasoning_share_bps\":{},\"verified_citations\":{},\"invalid_citations\":{},\"cost_usd\":{cost_usd:.6},\"wall_ms\":{},\"model_inefficiencies\":",
        o.turns,
        o.tool_calls,
        o.tokens.billed_input,
        o.tokens.cached_read,
        o.tokens.uncached_input,
        o.tokens.billed_output,
        o.tokens.reasoning_tokens,
        o.tokens.visible_output_tokens,
        o.tokens.is_conserved(),
        o.tokens.cache_hit_bps(),
        o.tokens.reasoning_share_bps(),
        o.verified_citations,
        o.invalid_citations,
        o.wall_ms
    ));
    push_json_str_list(&mut s, o.model_inefficiencies.iter().map(|c| c.as_str()));
    s.push_str(",\"harness_inefficiencies\":");
    push_json_str_list(&mut s, o.harness_inefficiencies.iter().map(|c| c.as_str()));
    s.push_str(",\"trajectory\":[");
    for (t_idx, t) in o.trajectory.iter().enumerate() {
        if t_idx > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"turn_index\":{},\"ttft_ns\":{},\"stream_ns\":{},\"sse_frames\":{},\"capacity_retries\":{},\"tokens\":{{\"billed_input\":{},\"cached_read\":{},\"uncached_input\":{},\"billed_output\":{},\"reasoning_tokens\":{},\"visible_output_tokens\":{}}},\"reasoning_content\":",
            t.turn_index,
            t.ttft_ns,
            t.stream_ns,
            t.sse_frames,
            t.capacity_retries,
            t.tokens.billed_input,
            t.tokens.cached_read,
            t.tokens.uncached_input,
            t.tokens.billed_output,
            t.tokens.reasoning_tokens,
            t.tokens.visible_output_tokens
        ));
        push_json_escaped(&mut s, &t.reasoning_content);
        s.push_str(",\"visible_output\":");
        push_json_escaped(&mut s, &t.visible_output);
        s.push_str(",\"tool_calls\":[");
        for (c_idx, tc) in t.tool_calls.iter().enumerate() {
            if c_idx > 0 {
                s.push(',');
            }
            s.push_str("{\"id\":");
            push_json_escaped(&mut s, &tc.id);
            s.push_str(",\"name\":");
            push_json_escaped(&mut s, &tc.name);
            s.push_str(",\"arguments_json\":");
            push_json_escaped(&mut s, &tc.arguments_json);
            s.push('}');
        }
        s.push_str("],\"tool_executions\":[");
        for (e_idx, ex) in t.tool_executions.iter().enumerate() {
            if e_idx > 0 {
                s.push(',');
            }
            s.push_str("{\"tool_name\":");
            push_json_escaped(&mut s, &ex.tool_name);
            s.push_str(",\"arguments_json\":");
            push_json_escaped(&mut s, &ex.arguments_json);
            s.push_str(",\"result_json\":");
            push_json_escaped(&mut s, &ex.result_json);
            s.push_str(&format!(
                ",\"ok\":{},\"policy_denied\":{},\"duration_ns\":{}}}",
                ex.ok, ex.policy_denied, ex.duration_ns
            ));
        }
        s.push_str("],\"model_inefficiencies\":");
        push_json_str_list(&mut s, t.model_inefficiencies.iter().map(|m| m.as_str()));
        s.push_str(",\"harness_inefficiencies\":");
        push_json_str_list(&mut s, t.harness_inefficiencies.iter().map(|h| h.as_str()));
        s.push('}');
    }
    s.push_str("],\"prompt\":");
    push_json_escaped(&mut s, &o.item.prompt);
    s.push_str(",\"response\":");
    push_json_escaped(&mut s, &o.final_visible);
    if let Some(err) = &o.error {
        s.push_str(",\"error\":");
        push_json_escaped(&mut s, err);
    }
    s.push('}');
    s
}

fn write_optional_report(dir: &Path, o: &TaskExecutionOutcome) {
    let safe_id: String = o
        .item
        .id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let path = dir.join(format!("{safe_id}.md"));
    let body = format!(
        "# Audit Report: {}\n\n- Domain: {}\n- Source: {}\n- Status: {}\n- Turns: {}\n- Tool Calls: {}\n- Citations: {} verified, {} invalid\n\n{}\n",
        o.item.id,
        o.item.domain,
        o.item.source_ref.as_deref().unwrap_or("catalog"),
        o.status,
        o.turns,
        o.tool_calls,
        o.verified_citations,
        o.invalid_citations,
        o.final_visible
    );
    let _ = fs::write(path, body);
}

/// Executes concurrent multi-turn `hexcore farm` sessions through `kernel::step`,
/// `project_context_in`, `PolicyGate`, and `ModelStreamPort`.
pub fn run_farm<P, F>(
    cfg: FarmRunConfig,
    adapter_factory: F,
    telemetry: Arc<dyn TelemetryPort>,
) -> Result<FarmSummary, String>
where
    P: ModelStreamPort<Err = ModelStreamError>,
    F: Fn(&WorkItemSpec) -> Result<P, String> + Send + Sync,
{
    let t_suite = Instant::now();
    let out_path = Path::new(&cfg.out_path);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(out_path)
        .map_err(|e| format!("failed to open {}: {e}", out_path.display()))?;
    let out_file = Arc::new(Mutex::new(file));

    let reports_dir = cfg.reports_dir.as_ref().map(PathBuf::from);
    if let Some(dir) = &reports_dir {
        fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create reports dir {}: {e}", dir.display()))?;
    }

    let repos = Arc::new(canonicalize_repos(&cfg.repos)?);
    let items: Arc<Vec<WorkItemSpec>> =
        Arc::new(load_work_items(cfg.manifest.as_deref(), cfg.limit)?);
    let count = items.len();
    let next_idx = Arc::new(AtomicUsize::new(0));
    let spent_nusd = Arc::new(AtomicU64::new(0));
    let limit_nusd = if cfg.budget_usd.is_finite() && cfg.budget_usd > 0.0 {
        (cfg.budget_usd * 1_000_000_000.0) as u64
    } else {
        0
    };
    let batch_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let dialect = if cfg.llm_fake {
        ModelDialect::generic_openai()
    } else {
        ModelDialect::resolve(&cfg.provider_label, &cfg.model_id)
    };
    let convergence = cfg
        .convergence_override
        .unwrap_or(dialect.convergence_policy);

    let factory = Arc::new(adapter_factory);
    let workers = cfg.concurrency.max(1).min(count.max(1));
    let results = Arc::new(Mutex::new(Vec::<TaskExecutionOutcome>::with_capacity(
        count,
    )));
    let provider_label = cfg.provider_label.clone();
    let model_label = cfg.model_id.clone();
    let tier_label = cfg.service_tier_label.clone();
    let max_turns = cfg.max_turns;
    let max_output_tokens = cfg.max_output_tokens;
    let pricing = cfg.pricing;

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let items = Arc::clone(&items);
            let next_idx = Arc::clone(&next_idx);
            let spent_nusd = Arc::clone(&spent_nusd);
            let out_file = Arc::clone(&out_file);
            let results = Arc::clone(&results);
            let repos = Arc::clone(&repos);
            let reports_dir = reports_dir.clone();
            let telemetry = Arc::clone(&telemetry);
            let factory = Arc::clone(&factory);
            let provider_label = provider_label.clone();
            let model_label = model_label.clone();
            let tier_label = tier_label.clone();

            scope.spawn(move || {
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= items.len() {
                        break;
                    }
                    let item = items[idx].clone();
                    let correlation_id = format!("corr-{batch_ts}-{}", item.id);
                    let run_id = format!("hexcore-farm-{batch_ts}-{}", item.id);
                    let outcome = match factory(&item) {
                        Ok(mut port) => run_single_task(
                            &mut port,
                            item,
                            (idx + 1) as u64,
                            &correlation_id,
                            &run_id,
                            max_turns,
                            max_output_tokens,
                            dialect,
                            convergence,
                            pricing,
                            &spent_nusd,
                            limit_nusd,
                            &repos,
                            &*telemetry,
                            &provider_label,
                            &model_label,
                            &tier_label,
                        ),
                        Err(err) => failed_outcome(
                            item,
                            &correlation_id,
                            &run_id,
                            dialect.vendor_tuning.as_str(),
                            convergence.as_str(),
                            err,
                            0,
                        ),
                    };

                    if let Some(dir) = &reports_dir {
                        write_optional_report(dir, &outcome);
                    }
                    let jsonl = serialize_outcome_jsonl(&outcome);
                    if let Ok(mut f) = out_file.lock() {
                        let _ = writeln!(f, "{jsonl}");
                        let _ = f.flush();
                    }
                    eprintln!(
                        "[{:02}/{}] {} ({}) status={} turns={} tools={} in={} cached={} out={} reas={} cite={}/{} cost=${:.5} ({}ms)",
                        idx + 1,
                        items.len(),
                        outcome.item.id,
                        outcome.item.domain,
                        outcome.status,
                        outcome.turns,
                        outcome.tool_calls,
                        outcome.tokens.billed_input,
                        outcome.tokens.cached_read,
                        outcome.tokens.billed_output,
                        outcome.tokens.reasoning_tokens,
                        outcome.verified_citations,
                        outcome.invalid_citations,
                        outcome.cost_nusd as f64 / 1_000_000_000.0,
                        outcome.wall_ms
                    );
                    if let Ok(mut guard) = results.lock() {
                        guard.push(outcome);
                    }
                }
            });
        }
    });

    let telemetry_accepted = telemetry.flush().unwrap_or(0);

    let outcomes = results
        .lock()
        .map_err(|_| String::from("results mutex poisoned"))?;
    let mut completed = 0usize;
    let mut failed = 0usize;
    let mut skipped_budget = 0usize;
    let mut total_turns = 0u64;
    let mut total_tool_calls = 0u64;
    let mut total_tokens = TokenBreakdown::default();
    let mut verified_citations = 0u64;
    let mut invalid_citations = 0u64;
    let mut model_ineff_hits = 0u64;
    let mut harness_ineff_hits = 0u64;

    for o in outcomes.iter() {
        if o.status == "ok" {
            completed += 1;
        } else if o.error.as_deref() == Some("budget_ceiling_reached") {
            skipped_budget += 1;
        } else {
            failed += 1;
        }
        total_turns += o.turns;
        total_tool_calls += o.tool_calls;
        total_tokens.accum_assign(&o.tokens);
        verified_citations += u64::from(o.verified_citations);
        invalid_citations += u64::from(o.invalid_citations);
        model_ineff_hits += o.model_inefficiencies.len() as u64;
        harness_ineff_hits += o.harness_inefficiencies.len() as u64;
    }

    Ok(FarmSummary {
        completed,
        failed,
        skipped_budget,
        total_turns,
        total_tool_calls,
        total_input_tokens: total_tokens.billed_input,
        total_cached_tokens: total_tokens.cached_read,
        total_output_tokens: total_tokens.billed_output,
        total_reasoning_tokens: total_tokens.reasoning_tokens,
        spent_nusd: spent_nusd.load(Ordering::Relaxed),
        wall_ms: t_suite.elapsed().as_millis(),
        telemetry_accepted,
        verified_citations,
        invalid_citations,
        model_inefficiency_hits: model_ineff_hits,
        harness_inefficiency_hits: harness_ineff_hits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_ports::model::StratifiedPrompt;
    use hexcore_ports::telemetry::CustodyReceipt;
    use repo_tools::resolve_confined_path;
    use std::collections::VecDeque;

    #[derive(Default)]
    struct TestTelemetry {
        turns: Mutex<Vec<TurnObservation>>,
        tools: Mutex<Vec<ToolObservation>>,
        sessions: Mutex<Vec<SessionObservation>>,
    }

    impl TelemetryPort for TestTelemetry {
        fn record_turn(&self, obs: &TurnObservation) -> CustodyReceipt {
            self.turns.lock().unwrap().push(obs.clone());
            CustodyReceipt {
                accepted: true,
                sequence_id: 1,
                ..CustodyReceipt::default()
            }
        }
        fn record_tool(&self, obs: &ToolObservation) -> CustodyReceipt {
            self.tools.lock().unwrap().push(obs.clone());
            CustodyReceipt {
                accepted: true,
                sequence_id: 1,
                ..CustodyReceipt::default()
            }
        }
        fn record_session(&self, obs: &SessionObservation) -> CustodyReceipt {
            self.sessions.lock().unwrap().push(obs.clone());
            CustodyReceipt {
                accepted: true,
                sequence_id: 1,
                ..CustodyReceipt::default()
            }
        }
        fn flush(&self) -> Result<u64, String> {
            Ok(6)
        }
    }

    struct ScriptedPort {
        steps: VecDeque<Vec<ModelStreamDelta>>,
        observed_prompts: Arc<Mutex<Vec<StratifiedPrompt>>>,
    }

    impl ModelStreamPort for ScriptedPort {
        type Err = ModelStreamError;
        type Stream = std::vec::IntoIter<Result<ModelStreamDelta, ModelStreamError>>;

        fn stream(&mut self, prompt: &StratifiedPrompt) -> Result<Self::Stream, Self::Err> {
            self.observed_prompts.lock().unwrap().push(prompt.clone());
            let deltas = self.steps.pop_front().unwrap_or_default();
            let res: Vec<_> = deltas.into_iter().map(Ok).collect();
            Ok(res.into_iter())
        }
    }

    #[test]
    fn catalog_contains_fifty_unique_tasks_across_five_domains() {
        assert_eq!(FARM_TASKS.len(), 50);
        let mut ids = BTreeSet::new();
        let mut domains: BTreeMap<&str, usize> = BTreeMap::new();
        for t in FARM_TASKS {
            assert!(ids.insert(t.id), "duplicate task id {}", t.id);
            *domains.entry(t.domain).or_insert(0) += 1;
        }
        assert_eq!(domains.len(), 5);
        for (_, count) in domains {
            assert_eq!(count, 10);
        }
    }

    #[test]
    fn single_brain_runtime_routes_ledger_projection_batch_tools_and_telemetry() {
        let base = std::env::temp_dir().join(format!("hexcore-rt-farm-{}", std::process::id()));
        let repo_dir = base.join("sample_repo");
        let src_dir = repo_dir.join("crates");
        let reports_dir = base.join("reports");
        fs::create_dir_all(&src_dir).expect("mkdir");
        fs::write(src_dir.join("a.rs"), "pub fn alpha() {}\n").expect("write a");
        fs::write(src_dir.join("b.rs"), "pub fn beta() {}\n").expect("write b");

        let manifest_path = base.join("manifest.jsonl");
        fs::write(
            &manifest_path,
            concat!(
                "{\"id\":\"AUDIT-1\",\"domain\":\"epic_audit\",\"source_ref\":\"Sample#1\",",
                "\"repo\":\"sample\",\"prompt\":\"Audit alpha and beta\",",
                "\"seed_paths\":[\"crates/a.rs\",\"crates/b.rs\"]}\n"
            ),
        )
        .expect("manifest");

        let out_path = base.join("out.jsonl");
        let telemetry = Arc::new(TestTelemetry::default());
        let observed = Arc::new(Mutex::new(Vec::new()));
        let obs_clone = Arc::clone(&observed);

        let cfg = FarmRunConfig {
            model_id: String::from("nemotron-lightning-3p5"),
            provider_label: String::from("fake"),
            service_tier_label: String::from("standard"),
            max_output_tokens: 0,
            convergence_override: Some(ConvergencePolicy::ToolResultNotice),
            out_path: out_path.to_string_lossy().into_owned(),
            manifest: Some(manifest_path.to_string_lossy().into_owned()),
            repos: vec![(
                String::from("sample"),
                repo_dir.to_string_lossy().into_owned(),
            )],
            reports_dir: Some(reports_dir.to_string_lossy().into_owned()),
            limit: 10,
            concurrency: 1,
            max_turns: 2,
            budget_usd: 1.00,
            pricing: PricingSchedule::nemotron_3_5_lightning(),
            llm_fake: false,
        };

        let summary = run_farm(
            cfg,
            move |_item| {
                let t0 = vec![
                    ModelStreamDelta::ReasoningDelta(String::from("batch reading a.rs and b.rs")),
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("c1"),
                        tool_name: String::from("read_files_batch"),
                        json_args_fragment: String::from(
                            "{\"requests\":[{\"repo\":\"sample\",\"rel_path\":\"crates/a.rs\"},{\"repo\":\"sample\",\"rel_path\":\"crates/b.rs\"}]}",
                        ),
                    },
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 200,
                        cached_input_tokens: 0,
                        output_tokens: 40,
                        reasoning_tokens: 20,
                        pressure_tokens: 240,
                    },
                    ModelStreamDelta::StreamTiming {
                        ttft_ns: 5_000_000,
                        stream_ns: 9_000_000,
                        sse_frames: 3,
                        capacity_retries: 0,
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ];
                let t1 = vec![
                    ModelStreamDelta::ReasoningDelta(String::from("synthesizing findings")),
                    ModelStreamDelta::VisibleTextDelta(String::from(
                        "Verified [a.rs](sample:crates/a.rs#L1) and sample:crates/b.rs.",
                    )),
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 450,
                        cached_input_tokens: 400,
                        output_tokens: 60,
                        reasoning_tokens: 15,
                        pressure_tokens: 510,
                    },
                    ModelStreamDelta::StreamTiming {
                        ttft_ns: 4_000_000,
                        stream_ns: 8_000_000,
                        sse_frames: 4,
                        capacity_retries: 0,
                    },
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ];
                Ok(ScriptedPort {
                    steps: VecDeque::from([t0, t1]),
                    observed_prompts: Arc::clone(&obs_clone),
                })
            },
            telemetry.clone(),
        )
        .expect("single-brain farm");

        assert_eq!(summary.completed, 1);
        assert_eq!(summary.total_turns, 2);
        assert_eq!(summary.total_tool_calls, 1);
        assert_eq!(summary.verified_citations, 2);
        assert_eq!(summary.invalid_citations, 0);
        assert_eq!(telemetry.turns.lock().unwrap().len(), 2);
        assert_eq!(telemetry.tools.lock().unwrap().len(), 1);
        assert_eq!(telemetry.sessions.lock().unwrap().len(), 1);

        let prompts = observed.lock().unwrap();
        assert_eq!(prompts.len(), 2);
        let t1_view = prompts[1].structured.as_ref().expect("structured view");
        assert_eq!(t1_view.messages.len(), 4);
        assert!(matches!(
            &t1_view.messages[2],
            ProjectedMessage::Assistant { reasoning_content: Some(rc), .. } if rc.contains("batch reading")
        ));
        assert!(matches!(
            &t1_view.messages[3],
            ProjectedMessage::Tool { name, content, .. }
                if name == "read_files_batch" && content.contains("harness_notice") && content.contains("alpha")
        ));

        let mut repos_map = BTreeMap::new();
        repos_map.insert(String::from("sample"), fs::canonicalize(&repo_dir).unwrap());
        let mut gate = build_policy_gate(&repos_map);
        let denied = gate.evaluate(ResolvedArgs {
            tool_name: String::from("read_files_batch"),
            call_id: String::from("bad"),
            canonical_json: String::from(
                "{\"requests\":[{\"repo\":\"sample\",\"rel_path\":\"../etc/passwd\"}]}",
            ),
        });
        assert!(matches!(denied, GateDecision::Denied { .. }));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn two_stage_escalation_recovers_compaction_hard_clamp_and_terminal_spurious_tool_calls() {
        let base =
            std::env::temp_dir().join(format!("hexcore-rt-two-stage-{}", std::process::id()));
        let repo_dir = base.join("sample_repo");
        fs::create_dir_all(&repo_dir).expect("mkdir");
        fs::write(repo_dir.join("lib.rs"), "pub fn init() {}\n").expect("write");

        let manifest_path = base.join("manifest.jsonl");
        fs::write(
            &manifest_path,
            "{\"id\":\"TWO-1\",\"domain\":\"audit\",\"repo\":\"sample\",\"prompt\":\"Inspect lib.rs\",\"seed_paths\":[\"lib.rs\"]}\n",
        )
        .expect("manifest");

        let out_path = base.join("out.jsonl");
        let telemetry = Arc::new(TestTelemetry::default());
        let observed = Arc::new(Mutex::new(Vec::new()));
        let obs_clone = Arc::clone(&observed);

        let cfg = FarmRunConfig {
            model_id: String::from("accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b"),
            provider_label: String::from("https://api.fireworks.ai/inference/v1"),
            service_tier_label: String::from("standard"),
            max_output_tokens: 0,
            convergence_override: None,
            out_path: out_path.to_string_lossy().into_owned(),
            manifest: Some(manifest_path.to_string_lossy().into_owned()),
            repos: vec![(
                String::from("sample"),
                repo_dir.to_string_lossy().into_owned(),
            )],
            reports_dir: None,
            limit: 1,
            concurrency: 1,
            max_turns: 3,
            budget_usd: 1.0,
            pricing: PricingSchedule::nemotron_3_5_lightning(),
            llm_fake: false,
        };

        let summary = run_farm(
            cfg,
            move |_item| {
                let t0 = vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("c1"),
                        tool_name: String::from("list_directory"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"sample\",\"rel_path\":\".\"}",
                        ),
                    },
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 150,
                        cached_input_tokens: 0,
                        output_tokens: 20,
                        reasoning_tokens: 5,
                        pressure_tokens: 170,
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ];
                // Turn 1 emits >90% pressure_tokens (250_000 / 262_144) to trigger EffectCommand::RunSyncCompactionOrRollover.
                let t1 = vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("c2"),
                        tool_name: String::from("read_file_slice"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"sample\",\"rel_path\":\"lib.rs\"}",
                        ),
                    },
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 245_000,
                        cached_input_tokens: 140,
                        output_tokens: 5_000,
                        reasoning_tokens: 10,
                        pressure_tokens: 250_000,
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ];
                // Turn 2 (terminal turn, tools detached) emits visible synthesis PLUS a spurious tool call.
                let t2 = vec![
                    ModelStreamDelta::VisibleTextDelta(String::from("Verified sample:lib.rs.")),
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("spurious"),
                        tool_name: String::from("list_directory"),
                        json_args_fragment: String::from("{\"repo\":\"sample\"}"),
                    },
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 340,
                        cached_input_tokens: 140,
                        output_tokens: 30,
                        reasoning_tokens: 5,
                        pressure_tokens: 370,
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ];
                Ok(ScriptedPort {
                    steps: VecDeque::from([t0, t1, t2]),
                    observed_prompts: Arc::clone(&obs_clone),
                })
            },
            telemetry,
        )
        .expect("two stage farm");

        assert_eq!(
            summary.completed, 1,
            "compaction rollover and terminal synthesis guard must complete cleanly"
        );
        assert_eq!(summary.verified_citations, 1);
        let prompts = observed.lock().unwrap();
        assert_eq!(prompts.len(), 3);

        let t1_view = prompts[1].structured.as_ref().expect("t1 view");
        assert!(!t1_view.tools.is_empty());
        assert_eq!(t1_view.tool_choice, ToolChoiceMode::Auto);
        assert!(matches!(
            &t1_view.messages[3],
            ProjectedMessage::Tool { content, .. } if content.contains("\"turn_budget\":{\"used\":1,\"max\":3,\"remaining_tool_turns\":1}")
        ));

        // Turn 2 (after 90% hard watermark): compaction epoch advanced to 1 and tools detached.
        assert_eq!(prompts[2].cache_breakpoint_id, 1);
        let t2_view = prompts[2].structured.as_ref().expect("t2 view");
        assert!(t2_view.tools.is_empty());
        assert!(matches!(
            t2_view.messages.last(),
            Some(ProjectedMessage::User(msg)) if msg.contains("Final turn reached")
        ));

        let jsonl = fs::read_to_string(&out_path).expect("out jsonl");
        assert!(jsonl.contains("\"vendor_tuning\":\"quantized-or-distilled\""));
        assert!(jsonl.contains("\"convergence_policy\":\"two-stage-escalation\""));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn mixed_deny_and_allowed_batch_preserves_settled_tool_pair_without_orphan_or_400() {
        let base =
            std::env::temp_dir().join(format!("hexcore-rt-mixed-deny-{}", std::process::id()));
        let repo_dir = base.join("sample_repo");
        fs::create_dir_all(repo_dir.join("crates")).expect("mkdir");
        fs::write(repo_dir.join("crates/a.rs"), "pub fn alpha() {}\n").expect("write a");

        let manifest_path = base.join("manifest.jsonl");
        fs::write(
            &manifest_path,
            "{\"id\":\"DENY-1\",\"domain\":\"audit\",\"repo\":\"sample\",\"prompt\":\"Read a.rs\",\"seed_paths\":[\"crates/a.rs\"]}\n",
        )
        .expect("manifest");

        let out_path = base.join("out.jsonl");
        let telemetry = Arc::new(TestTelemetry::default());
        let observed = Arc::new(Mutex::new(Vec::new()));
        let obs_clone = Arc::clone(&observed);

        let cfg = FarmRunConfig {
            model_id: String::from("accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b"),
            provider_label: String::from("https://api.fireworks.ai/inference/v1"),
            service_tier_label: String::from("standard"),
            max_output_tokens: 0,
            convergence_override: None,
            out_path: out_path.to_string_lossy().into_owned(),
            manifest: Some(manifest_path.to_string_lossy().into_owned()),
            repos: vec![(
                String::from("sample"),
                repo_dir.to_string_lossy().into_owned(),
            )],
            reports_dir: None,
            limit: 1,
            concurrency: 1,
            max_turns: 2,
            budget_usd: 1.0,
            pricing: PricingSchedule::nemotron_3_5_lightning(),
            llm_fake: false,
        };

        let summary = run_farm(
            cfg,
            move |_item| {
                let t0 = vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("c1"),
                        tool_name: String::from("read_file_slice"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"sample\",\"rel_path\":\"../etc/passwd\"}",
                        ),
                    },
                    ModelStreamDelta::ToolCallFragment {
                        index: 1,
                        call_id: String::from("c2"),
                        tool_name: String::from("read_file_slice"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"sample\",\"rel_path\":\"crates/a.rs\"}",
                        ),
                    },
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 200,
                        cached_input_tokens: 0,
                        output_tokens: 30,
                        reasoning_tokens: 10,
                        pressure_tokens: 230,
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ];
                let t1 = vec![
                    ModelStreamDelta::VisibleTextDelta(String::from(
                        "Verified sample:crates/a.rs.",
                    )),
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 320,
                        cached_input_tokens: 150,
                        output_tokens: 25,
                        reasoning_tokens: 5,
                        pressure_tokens: 345,
                    },
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ];
                Ok(ScriptedPort {
                    steps: VecDeque::from([t0, t1]),
                    observed_prompts: Arc::clone(&obs_clone),
                })
            },
            telemetry,
        )
        .expect("mixed deny/allow farm");

        assert_eq!(summary.completed, 1);
        assert_eq!(summary.verified_citations, 1);
        let prompts = observed.lock().unwrap();
        assert_eq!(prompts.len(), 2);

        let t1_view = prompts[1].structured.as_ref().expect("t1 view");
        let tool_msgs: Vec<_> = t1_view
            .messages
            .iter()
            .filter_map(|m| match m {
                ProjectedMessage::Tool {
                    tool_call_id,
                    content,
                    ..
                } => Some((tool_call_id.as_str(), content.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(tool_msgs.len(), 2);
        assert_eq!(tool_msgs[0].0, "call_1");
        assert!(tool_msgs[0].1.contains("policy_denied"));
        assert_eq!(tool_msgs[1].0, "call_2");
        assert!(tool_msgs[1].1.contains("pub fn alpha()"));
        assert!(matches!(
            t1_view.messages.last(),
            Some(ProjectedMessage::User(msg)) if msg.contains("[sample:crates/a.rs]")
        ));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn search_repo_refuses_symlink_escapes_and_atomic_budget_caps_concurrency() {
        let base = std::env::temp_dir().join(format!("hexcore-rt-cas-{}", std::process::id()));
        let real_root = base.join("real_repo");
        let link_root = base.join("link_repo");
        let outside_secret = base.join("outside_secret.txt");
        fs::create_dir_all(&real_root).expect("mkdir real");
        fs::write(real_root.join("ok.rs"), "pub fn ok() {}\n").expect("write");
        fs::write(&outside_secret, "TOP_SECRET_NEEDLE=leaked\n").expect("write secret");
        let _ = fs::remove_file(&link_root);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&real_root, &link_root).expect("symlink root");
            std::os::unix::fs::symlink(&outside_secret, real_root.join("escape.txt"))
                .expect("symlink escape");

            let resolved =
                resolve_confined_path(&link_root, "ok.rs").expect("symlinked root works");
            assert_eq!(resolved, fs::canonicalize(real_root.join("ok.rs")).unwrap());
            assert!(
                resolve_confined_path(&real_root, "escape.txt").is_err(),
                "in-tree symlink escape must be rejected"
            );

            let mut repos = BTreeMap::new();
            repos.insert(
                String::from("sample"),
                fs::canonicalize(&real_root).unwrap(),
            );
            let mut reads = BTreeSet::new();
            let item = WorkItemSpec {
                id: String::from("SEC-1"),
                domain: String::from("security"),
                source_ref: None,
                repo: Some(String::from("sample")),
                prompt: String::from("search"),
                seed_paths: Vec::new(),
            };
            let (search_res, ok, _) = execute_grounded_or_catalog_tool(
                "search_repo",
                "{\"repo\":\"sample\",\"pattern\":\"TOP_SECRET_NEEDLE\"}",
                &item,
                &repos,
                &mut reads,
            );
            assert!(ok);
            assert!(
                !search_res.contains("leaked"),
                "search_repo must never follow symlinks outside repo root: {search_res}"
            );
        }

        let spent = Arc::new(AtomicU64::new(0));
        let limit = 10_000u64;
        let grants = Arc::new(AtomicU64::new(0));
        std::thread::scope(|s| {
            for _ in 0..8 {
                let spent = Arc::clone(&spent);
                let grants = Arc::clone(&grants);
                s.spawn(move || {
                    for _ in 0..100 {
                        if let Some(res) = try_reserve_budget_nusd(&spent, limit, 2_500, 1_000) {
                            assert!(spent.load(Ordering::Acquire) <= limit);
                            grants.fetch_add(1, Ordering::Relaxed);
                            reconcile_budget_nusd(&spent, limit, res, 1_500);
                        }
                    }
                });
            }
        });
        assert!(grants.load(Ordering::Relaxed) >= 4);
        assert!(spent.load(Ordering::Acquire) <= limit + 2_500);

        let _ = fs::remove_dir_all(&base);
    }
}
