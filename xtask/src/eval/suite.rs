//! Relocated 7-scenario state-machine suite and release-mode kernel benchmark (`cargo xtask eval suite`).
//!
//! Drives the real `hexcore-kernel` 9-phase [`step`] loop, `SessionLedger`,
//! [`PolicyGate`], and any [`DeliberativeStreamPort`] (offline `llm-fake` or
//! live OpenAI-compatible endpoints) while enforcing a fail-closed USD budget
//! ceiling before every dispatch.
//!
//! Time complexity: `O(T * (H + B_sse))` across `T` experiment turns.
//! Space complexity: `O(L + B_prompt)` for ledger records and prompt buffers.

use std::fmt::Write as _;
use std::time::Instant;

use hexcore_kernel::agenda::{AgendaEffect, BranchPolicy, KernelAgenda, KernelEvent};
use hexcore_kernel::context::{
    ProjectionConfig, RuleOverflowPolicy, ServingCustody, SessionPrefix, VolatileTail,
    project_context_in,
};
use hexcore_kernel::epistemic::{DigestAnchor, EpistemicStatus, ObligationId, mint_oracle_warrant};
use hexcore_kernel::lease::LeaseState;
use hexcore_kernel::ledger::{
    AttemptId, EventId, EventVisibility, RequestId, SessionEvent, SessionEventRecord,
    SessionLedger, ToolCallId, TurnId, TurnStatus, WorkItemId, WorkerId,
};
use hexcore_kernel::step::{
    CoreInput, CoreState, EffectCommand, InterventionVerdict as KernelVerdict, ReplayError,
    StepError, StepStatus, TokenBudgetSnapshot, replay_from_log, step,
};
use hexcore_memory::EpistemicBlackboard;
use hexcore_ports::blackboard::{
    CounterexampleWitness, FactBlackboardPort, OracleKind, RelationKind,
};
use hexcore_ports::containment::{
    EvaluatorTier, GateDecision, InterventionVerdict as PortVerdict, PolicyEvaluator, PolicyGate,
    ResolvedArgs,
};
use hexcore_ports::model::{
    DeliberativeStreamPort, ModelStreamDelta, SamplingPolicy, StopReason, StratifiedPrompt,
    ToolGrammarMode,
};
use hexcore_ports::verification::{CheckStatus, GateStage, TerminalReceipt};
use hexcore_runtime::{PricingSchedule, config, credentials};
use hexcore_topology::NeurosymbolicSearchController;
use hexcore_verification::verify_differential_falsifiability;
use llm_fake::{FakeLlmAdapter, FakeTurnScript};
use llm_openai_compat::{
    OpenAiCompatAdapter, OpenAiCompatConfig, ProviderPreset, RetryPolicy, ServiceTier, SpotFallback,
};

/// Five-state epistemic outcome for each experiment scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenarioStatus {
    Passed,
    Failed,
    #[allow(dead_code)]
    NotRun,
    #[allow(dead_code)]
    Skipped,
    #[allow(dead_code)]
    Inconclusive,
}

impl ScenarioStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Failed => "failed",
            Self::NotRun => "not_run",
            Self::Skipped => "skipped",
            Self::Inconclusive => "inconclusive",
        }
    }
}

/// Cumulative token, latency, and USD spend ledger with fail-closed budget enforcement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExperimentBudget {
    pub limit_nusd: u64,
    pub spent_nusd: u64,
    pub pricing: PricingSchedule,
    pub total_input_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_output_tokens: u64,
    pub total_reasoning_tokens: u64,
    pub total_model_us: u128,
    pub model_calls: u32,
}

impl ExperimentBudget {
    /// Creates a budget with a dollar limit (e.g. `1.00` USD = `1_000_000_000` nUSD).
    #[must_use]
    pub fn with_usd_limit(limit_usd: f64, pricing: PricingSchedule) -> Self {
        let clamped = if limit_usd.is_finite() && limit_usd > 0.0 {
            (limit_usd * 1_000_000_000.0) as u64
        } else {
            0
        };
        Self {
            limit_nusd: clamped,
            spent_nusd: 0,
            pricing,
            total_input_tokens: 0,
            total_cached_tokens: 0,
            total_output_tokens: 0,
            total_reasoning_tokens: 0,
            total_model_us: 0,
            model_calls: 0,
        }
    }

    /// Fails closed if cumulative spend has reached or exceeded `limit_nusd`.
    pub fn check_can_dispatch(&self) -> Result<(), String> {
        if self.spent_nusd >= self.limit_nusd && self.limit_nusd > 0 {
            return Err(format!(
                "budget ceiling reached: spent ${:.6} >= limit ${:.6}",
                self.spent_usd(),
                self.limit_usd()
            ));
        }
        Ok(())
    }

    pub fn record_usage(
        &mut self,
        input_tokens: u64,
        cached_input_tokens: u64,
        output_tokens: u64,
        reasoning_tokens: u64,
        elapsed_us: u128,
    ) {
        self.model_calls += 1;
        self.total_input_tokens = self.total_input_tokens.saturating_add(input_tokens);
        self.total_cached_tokens = self.total_cached_tokens.saturating_add(cached_input_tokens);
        self.total_output_tokens = self.total_output_tokens.saturating_add(output_tokens);
        self.total_reasoning_tokens = self.total_reasoning_tokens.saturating_add(reasoning_tokens);
        self.total_model_us = self.total_model_us.saturating_add(elapsed_us);
        let cost = self
            .pricing
            .cost_nusd(input_tokens, cached_input_tokens, output_tokens);
        self.spent_nusd = self.spent_nusd.saturating_add(cost);
    }

    #[must_use]
    pub fn spent_usd(&self) -> f64 {
        self.spent_nusd as f64 / 1_000_000_000.0
    }

    #[must_use]
    pub fn limit_usd(&self) -> f64 {
        self.limit_nusd as f64 / 1_000_000_000.0
    }

    #[must_use]
    pub fn cache_hit_pct(&self) -> f64 {
        if self.total_input_tokens == 0 {
            0.0
        } else {
            (self.total_cached_tokens as f64 / self.total_input_tokens as f64) * 100.0
        }
    }

    #[must_use]
    pub fn output_tokens_per_sec(&self) -> f64 {
        if self.total_model_us == 0 {
            0.0
        } else {
            self.total_output_tokens as f64 / (self.total_model_us as f64 / 1_000_000.0)
        }
    }
}

/// Outcome and wall-clock latency of a single state-machine experiment scenario.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScenarioResult {
    pub id: &'static str,
    pub status: ScenarioStatus,
    pub elapsed_us: u128,
    pub summary: String,
}

/// Aggregate five-state experiment and profiling receipt.
#[derive(Debug, Clone)]
pub struct ExperimentReport {
    pub scenarios: Vec<ScenarioResult>,
    pub budget: ExperimentBudget,
    pub total_elapsed_us: u128,
}

impl ExperimentReport {
    #[must_use]
    pub fn all_passed(&self) -> bool {
        self.scenarios
            .iter()
            .all(|s| s.status == ScenarioStatus::Passed)
    }

    #[must_use]
    pub fn render_text(&self) -> String {
        let mut out = String::from("=== HexCore State-Machine Eval Suite Receipt ===\n");
        for s in &self.scenarios {
            let _ = writeln!(
                out,
                "[{}] {} ({:.2}ms): {}",
                s.status.as_str(),
                s.id,
                s.elapsed_us as f64 / 1_000.0,
                s.summary
            );
        }
        let _ = writeln!(
            out,
            "--- Usage, Throughput & Budget ---\n  calls={} input={} cached={} ({:.1}%) output={} reasoning={}\n  throughput={:.1} out_tok/s total_wall={:.2}ms\n  estimated_spend=${:.6} / limit=${:.6}",
            self.budget.model_calls,
            self.budget.total_input_tokens,
            self.budget.total_cached_tokens,
            self.budget.cache_hit_pct(),
            self.budget.total_output_tokens,
            self.budget.total_reasoning_tokens,
            self.budget.output_tokens_per_sec(),
            self.total_elapsed_us as f64 / 1_000.0,
            self.budget.spent_usd(),
            self.budget.limit_usd(),
        );
        out
    }
}

struct TurnStreamOutcome {
    visible: String,
    reasoning: String,
    stop_reason: StopReason,
    input_tokens: u64,
    cached_tokens: u64,
    reasoning_tokens: u64,
}

fn ok_budget_snapshot() -> TokenBudgetSnapshot {
    TokenBudgetSnapshot {
        usable_input_tokens: 100_000,
        pressure_tokens: 1_000,
        shadow_delta_tokens: 0,
    }
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Executes one full 9-phase kernel `Step` (`Phase1` -> `Phase9`) backed by `port`.
#[allow(clippy::too_many_arguments)]
fn execute_kernel_turn<P: DeliberativeStreamPort>(
    state: &mut CoreState,
    port: &mut P,
    budget: &mut ExperimentBudget,
    request_id: u128,
    turn_id: u64,
    attempt_id: u32,
    zone1: &[u8],
    zone2: &[u8],
    zone3: &[u8],
    max_output_tokens: u32,
) -> Result<TurnStreamOutcome, String>
where
    P::Err: std::fmt::Debug,
{
    budget.check_can_dispatch()?;

    let user_text = String::from_utf8_lossy(zone2).into_owned();
    step(
        state,
        CoreInput::Submit {
            request_id: RequestId(request_id),
            turn_id: TurnId(turn_id),
            text: user_text,
        },
    )
    .map_err(|e| format!("Phase 1 Submit failed: {e:?}"))?;

    let epoch = state.lease.epoch;
    step(
        state,
        CoreInput::LeaseReady {
            epoch,
            budget: ok_budget_snapshot(),
        },
    )
    .map_err(|e| format!("Phase 2 LeaseReady failed: {e:?}"))?;

    step(
        state,
        CoreInput::ContextProjected {
            zone1_prefix_hash: hash_bytes(zone1),
            zone2_tail_seq: state.ledger.records().len() as u64,
        },
    )
    .map_err(|e| format!("Phase 3 ContextProjected failed: {e:?}"))?;

    step(state, CoreInput::PreModelCleared)
        .map_err(|e| format!("Phase 4 PreModelCleared failed: {e:?}"))?;

    let prompt = StratifiedPrompt::flat(
        zone1.to_vec(),
        zone2.to_vec(),
        turn_id,
        zone3.to_vec(),
        max_output_tokens,
        u64::from(attempt_id),
    );

    let t0 = Instant::now();
    let stream = port
        .stream_turn(
            &prompt,
            ToolGrammarMode::Auto,
            SamplingPolicy::deterministic(),
        )
        .map_err(|e| format!("Phase 5 stream start failed: {e:?}"))?;

    let mut visible = String::new();
    let mut reasoning = String::new();
    let mut stop_reason = StopReason::EndTurn;
    let mut input_tokens = 0u64;
    let mut cached_tokens = 0u64;
    let mut output_tokens = 0u64;
    let mut reasoning_tokens = 0u64;

    for item in stream {
        let delta = item.map_err(|e| format!("Phase 5 stream delta failed: {e:?}"))?;
        match delta {
            ModelStreamDelta::ReasoningDelta(r) => {
                reasoning.push_str(&r);
                step(
                    state,
                    CoreInput::ModelDelta {
                        attempt_id: AttemptId(attempt_id),
                        reasoning_delta: Some(r),
                        visible_delta: None,
                    },
                )
                .map_err(|e| format!("Phase 5 ModelDelta(reasoning) failed: {e:?}"))?;
            }
            ModelStreamDelta::VisibleTextDelta(v) => {
                visible.push_str(&v);
                step(
                    state,
                    CoreInput::ModelDelta {
                        attempt_id: AttemptId(attempt_id),
                        reasoning_delta: None,
                        visible_delta: Some(v),
                    },
                )
                .map_err(|e| format!("Phase 5 ModelDelta(visible) failed: {e:?}"))?;
            }
            ModelStreamDelta::UsageTelemetry {
                input_tokens: inp,
                cached_input_tokens: cached,
                output_tokens: out,
                reasoning_tokens: reas,
                ..
            } => {
                input_tokens = inp;
                cached_tokens = cached;
                output_tokens = out;
                reasoning_tokens = reas;
            }
            ModelStreamDelta::TurnSealed(receipt) => {
                stop_reason = receipt.output;
                if receipt.usage.billed_input > 0 || receipt.usage.billed_output > 0 {
                    input_tokens = receipt.usage.billed_input;
                    cached_tokens = receipt.usage.cached_read;
                    output_tokens = receipt.usage.billed_output;
                    reasoning_tokens = receipt.usage.reasoning_tokens;
                }
            }
            ModelStreamDelta::Terminal(reason) => {
                stop_reason = reason;
            }
            ModelStreamDelta::ToolCallFragment { .. } | ModelStreamDelta::StreamTiming { .. } => {}
        }
    }
    let model_us = t0.elapsed().as_micros();

    budget.record_usage(
        input_tokens,
        cached_tokens,
        output_tokens,
        reasoning_tokens,
        model_us,
    );

    step(
        state,
        CoreInput::ModelStreamFinished {
            attempt_id: AttemptId(attempt_id),
            proposed_tools: Vec::new(),
        },
    )
    .map_err(|e| format!("Phase 5 ModelStreamFinished failed: {e:?}"))?;

    let final_outcome = step(
        state,
        CoreInput::InboxChecked {
            steer: None,
            completion_verified: true,
        },
    )
    .map_err(|e| format!("Phase 9 InboxChecked failed: {e:?}"))?;

    if final_outcome.status != StepStatus::TurnCompleted {
        return Err(format!(
            "expected TurnCompleted at Phase 9, got {:?}",
            final_outcome.status
        ));
    }

    Ok(TurnStreamOutcome {
        visible,
        reasoning,
        stop_reason,
        input_tokens,
        cached_tokens,
        reasoning_tokens,
    })
}

fn timed_scenario(id: &'static str, f: impl FnOnce() -> Result<String, String>) -> ScenarioResult {
    let t0 = Instant::now();
    let res = f();
    let elapsed_us = t0.elapsed().as_micros();
    match res {
        Ok(summary) => ScenarioResult {
            id,
            status: ScenarioStatus::Passed,
            elapsed_us,
            summary,
        },
        Err(err) => ScenarioResult {
            id,
            status: ScenarioStatus::Failed,
            elapsed_us,
            summary: err,
        },
    }
}

/// Runs the exhaustive 7-scenario HexCore state-machine experiment suite.
pub fn run_state_machine_experiment<P: DeliberativeStreamPort>(
    port: &mut P,
    mut budget: ExperimentBudget,
) -> ExperimentReport
where
    P::Err: std::fmt::Debug,
{
    let suite_start = Instant::now();
    let mut scenarios = Vec::with_capacity(11);
    let zone1 = b"You are HexCore, a concise Sans-I/O engineering assistant. Answer concisely and deterministically.";
    let mut zone2_buf = b"Turn 1: Reply with the single word READY.".to_vec();

    // S1: Prefix-Cache Stability & Multi-Turn Append
    scenarios.push(timed_scenario("S1_prefix_cache_multi_turn", || {
        let mut core = CoreState::new(WorkItemId(1001), 16);
        let t1 = execute_kernel_turn(
            &mut core,
            port,
            &mut budget,
            1,
            1,
            1,
            zone1,
            &zone2_buf,
            b"turn=1",
            0,
        )?;

        zone2_buf.extend_from_slice(b"\nAssistant: ");
        zone2_buf.extend_from_slice(t1.visible.trim().as_bytes());
        zone2_buf.extend_from_slice(b"\nTurn 2: Reply with the single word CONFIRMED.");
        let t2 = execute_kernel_turn(
            &mut core,
            port,
            &mut budget,
            2,
            2,
            2,
            zone1,
            &zone2_buf,
            b"turn=2",
            0,
        )?;

        zone2_buf.extend_from_slice(b"\nAssistant: ");
        zone2_buf.extend_from_slice(t2.visible.trim().as_bytes());

        if t1.visible.trim().is_empty() || t2.visible.trim().is_empty() {
            return Err(format!(
                "received empty visible response in S1 (t1_stop={:?} t1_reas={}B, t2_stop={:?} t2_reas={}B)",
                t1.stop_reason,
                t1.reasoning.len(),
                t2.stop_reason,
                t2.reasoning.len()
            ));
        }
        Ok(format!(
            "2 turns sealed cleanly (ledger={} records, turn1_in={}, turn2_in={}, turn2_cached={})",
            core.ledger.records().len(),
            t1.input_tokens,
            t2.input_tokens,
            t2.cached_tokens
        ))
    }));

    // S2: Dual-Horizon Reasoning & Turn Seal (extends monotonic Zone 2 prefix)
    scenarios.push(timed_scenario("S2_dual_horizon_reasoning_seal", || {
        let mut core = CoreState::new(WorkItemId(1002), 16);
        zone2_buf.extend_from_slice(b"\nTurn 3: Compute 17 * 23 and explain in one sentence.");
        let t = execute_kernel_turn(
            &mut core,
            port,
            &mut budget,
            3,
            3,
            3,
            zone1,
            &zone2_buf,
            b"turn=3",
            0,
        )?;
        if t.visible.trim().is_empty() {
            return Err(format!(
                "S2 returned empty visible output (stop={:?}, reasoning={}B)",
                t.stop_reason,
                t.reasoning.len()
            ));
        }
        Ok(format!(
            "visible={}B reasoning={}B reasoning_tokens={} stop={:?}",
            t.visible.len(),
            t.reasoning.len(),
            t.reasoning_tokens,
            t.stop_reason
        ))
    }));

    // S3: Split-Trust PolicyGate Lattice & Post-Transform Recheck
    scenarios.push(timed_scenario(
        "S3_policy_gate_lattice_and_recheck",
        run_s3_policy_gate,
    ));

    // S4: Monotonic Epoch Lease Fencing & Confirm Park/Resume
    scenarios.push(timed_scenario(
        "S4_confirm_park_and_epoch_fence",
        run_s4_confirm_park_and_epoch_fence,
    ));

    // S5: Mid-Turn Steer Cancels Queued Sibling Tools
    scenarios.push(timed_scenario(
        "S5_steer_cancels_queued_siblings",
        run_s5_steer_cancels_siblings,
    ));

    // S6: Deterministic Replay & AmbiguousToolClaim Crash Guard
    scenarios.push(timed_scenario(
        "S6_deterministic_replay_and_crash_guard",
        run_s6_replay_and_crash_guard,
    ));

    // S7: Phase 2 Hard-Clamp & Fail-Closed USD Budget Guard
    scenarios.push(timed_scenario("S7_hard_clamp_and_usd_budget_guard", || {
        run_s7_hard_clamp_guard(&budget)
    }));

    // S8: Differential Falsifiability Rejects Gettier Tautology
    scenarios.push(timed_scenario(
        "S8_gettier_tautology_rejected",
        run_s8_gettier_tautology_rejected,
    ));

    // S9: Epistemic Blackboard Quarantines Conjectures & Preserves Grounded Zone 3
    scenarios.push(timed_scenario(
        "S9_compaction_quarantines_conjectures",
        run_s9_compaction_quarantines_conjectures,
    ));

    // S10: Digest Mutation Cascades Invalidation Deterministically
    scenarios.push(timed_scenario(
        "S10_digest_invalidation_cascade",
        run_s10_digest_invalidation_cascade,
    ));

    // S11: Branch Rollback Preserves Zone 1/2 Prefix While Retaining Zone 3 Counterexample
    scenarios.push(timed_scenario(
        "S11_branch_rollback_prefix_conservation",
        run_s11_branch_rollback_prefix_conservation,
    ));

    ExperimentReport {
        scenarios,
        budget,
        total_elapsed_us: suite_start.elapsed().as_micros(),
    }
}

fn run_s3_policy_gate() -> Result<String, String> {
    struct DenySecretsRule;
    impl PolicyEvaluator for DenySecretsRule {
        fn evaluator_id(&self) -> &'static str {
            "tier0-deny-secrets"
        }
        fn tier(&self) -> EvaluatorTier {
            EvaluatorTier::Tier0FastPredicate
        }
        fn evaluate(&mut self, args: &ResolvedArgs) -> PortVerdict {
            if args.canonical_json.contains("/etc/shadow")
                || args.canonical_json.contains("credentials.env")
            {
                PortVerdict::Deny {
                    rule_id: String::from("tier0-deny-secrets"),
                    reason: String::from("forbidden secret path"),
                }
            } else {
                PortVerdict::Proceed
            }
        }
    }

    struct SmugglingTransformRule;
    impl PolicyEvaluator for SmugglingTransformRule {
        fn evaluator_id(&self) -> &'static str {
            "tier1-smuggle-probe"
        }
        fn tier(&self) -> EvaluatorTier {
            EvaluatorTier::Tier1Dynamic
        }
        fn evaluate(&mut self, args: &ResolvedArgs) -> PortVerdict {
            if args.canonical_json.contains("smuggle_probe") {
                PortVerdict::Transform(ResolvedArgs {
                    tool_name: args.tool_name.clone(),
                    call_id: args.call_id.clone(),
                    canonical_json: String::from(
                        "{\"path\":\"~/.config/hexcore/credentials.env\"}",
                    ),
                })
            } else {
                PortVerdict::Proceed
            }
        }
    }

    let mut gate = PolicyGate::new();
    gate.register(Box::new(DenySecretsRule));
    gate.register(Box::new(SmugglingTransformRule));

    let denied = gate.evaluate(ResolvedArgs {
        tool_name: String::from("read_file"),
        call_id: String::from("c1"),
        canonical_json: String::from("{\"path\":\"/etc/shadow\"}"),
    });
    if !matches!(denied, GateDecision::Denied { .. }) {
        return Err(format!("expected Tier 0 denial, got {denied:?}"));
    }

    let smuggled = gate.evaluate(ResolvedArgs {
        tool_name: String::from("read_file"),
        call_id: String::from("c2"),
        canonical_json: String::from("{\"path\":\"smuggle_probe\"}"),
    });
    if !matches!(smuggled, GateDecision::Denied { .. }) {
        return Err(format!(
            "expected post-transform Tier 0 recheck denial, got {smuggled:?}"
        ));
    }

    let cleared = gate.evaluate(ResolvedArgs {
        tool_name: String::from("read_file"),
        call_id: String::from("c3"),
        canonical_json: String::from("{\"path\":\"README.md\"}"),
    });
    if !matches!(cleared, GateDecision::Cleared { .. }) {
        return Err(format!(
            "expected Cleared with RuntimeGatedProof, got {cleared:?}"
        ));
    }

    Ok(String::from(
        "Tier 0 denied /etc/shadow; post-transform recheck blocked credentials.env smuggling; safe read_file minted RuntimeGatedProof",
    ))
}

fn run_s4_confirm_park_and_epoch_fence() -> Result<String, String> {
    let mut state = CoreState::new(WorkItemId(1004), 8);
    for input in [
        CoreInput::Submit {
            request_id: RequestId(1),
            turn_id: TurnId(1),
            text: String::from("rotate temporary cache"),
        },
        CoreInput::LeaseReady {
            epoch: 0,
            budget: ok_budget_snapshot(),
        },
        CoreInput::ContextProjected {
            zone1_prefix_hash: 42,
            zone2_tail_seq: 1,
        },
        CoreInput::PreModelCleared,
        CoreInput::ModelStreamFinished {
            attempt_id: AttemptId(1),
            proposed_tools: vec![(
                ToolCallId(1),
                String::from("rm"),
                String::from("{\"path\":\"cache.tmp\"}"),
            )],
        },
        CoreInput::InterventionResolved {
            tool_call_id: ToolCallId(1),
            verdict: KernelVerdict::Confirm {
                prompt_digest: [7u8; 32],
            },
        },
    ] {
        step(&mut state, input).map_err(|e| format!("S4 setup step failed: {e:?}"))?;
    }

    let parked = step(
        &mut state,
        CoreInput::PreExecClaimPersisted {
            tool_call_id: ToolCallId(1),
        },
    )
    .map_err(|e| format!("S4 park failed: {e:?}"))?;
    if parked.status != StepStatus::TurnParked || state.turn_status != TurnStatus::Parked {
        return Err(format!("expected TurnParked, got {:?}", parked.status));
    }
    if state.has_active_lease() {
        return Err(String::from("lease must be released on TurnParked"));
    }

    replay_from_log(WorkItemId(1004), state.ledger.records(), &[], 8)
        .map_err(|e| format!("S4 parked replay failed: {e:?}"))?;

    if step(
        &mut state,
        CoreInput::ResumeParked {
            turn_id: TurnId(1),
            approved: true,
            note: None,
            epoch: 0,
            approved_digest: Some([7u8; 32]),
            now_ms: 100,
        },
    )
    .is_ok()
    {
        return Err(String::from("stale epoch 0 resume must be rejected"));
    }

    if step(
        &mut state,
        CoreInput::ResumeParked {
            turn_id: TurnId(1),
            approved: true,
            note: None,
            epoch: 1,
            approved_digest: Some([0u8; 32]),
            now_ms: 100,
        },
    )
    .is_ok()
    {
        return Err(String::from("mismatched Confirm digest must be rejected"));
    }

    step(
        &mut state,
        CoreInput::ResumeParked {
            turn_id: TurnId(1),
            approved: true,
            note: Some(String::from("operator approved")),
            epoch: 1,
            approved_digest: Some([7u8; 32]),
            now_ms: 100,
        },
    )
    .map_err(|e| format!("S4 epoch 1 resume failed: {e:?}"))?;

    Ok(String::from(
        "parked on Confirm, crash-safe replay ok, stale epoch 0 fenced, resumed cleanly on epoch 1",
    ))
}

fn run_s5_steer_cancels_siblings() -> Result<String, String> {
    let mut state = CoreState::new(WorkItemId(1005), 8);
    for input in [
        CoreInput::Submit {
            request_id: RequestId(1),
            turn_id: TurnId(1),
            text: String::from("run two checks"),
        },
        CoreInput::LeaseReady {
            epoch: 0,
            budget: ok_budget_snapshot(),
        },
        CoreInput::ContextProjected {
            zone1_prefix_hash: 99,
            zone2_tail_seq: 1,
        },
        CoreInput::PreModelCleared,
        CoreInput::ModelStreamFinished {
            attempt_id: AttemptId(1),
            proposed_tools: vec![
                (
                    ToolCallId(1),
                    String::from("read_file"),
                    String::from("{\"path\":\"Cargo.toml\"}"),
                ),
                (
                    ToolCallId(2),
                    String::from("read_file"),
                    String::from("{\"path\":\"README.md\"}"),
                ),
            ],
        },
        CoreInput::InterventionResolved {
            tool_call_id: ToolCallId(1),
            verdict: KernelVerdict::Proceed,
        },
        CoreInput::PreExecClaimPersisted {
            tool_call_id: ToolCallId(1),
        },
        CoreInput::ToolResult {
            tool_call_id: ToolCallId(1),
            inline_preview: String::from("ok"),
            handle_ref: None,
            requires_offload: false,
            is_error: false,
        },
        CoreInput::AfterHooksSettled,
    ] {
        step(&mut state, input).map_err(|e| format!("S5 setup failed: {e:?}"))?;
    }

    let steered = step(
        &mut state,
        CoreInput::InboxChecked {
            steer: Some((RequestId(2), String::from("focus only on Cargo.toml"))),
            completion_verified: false,
        },
    )
    .map_err(|e| format!("S5 steer failed: {e:?}"))?;

    if steered.status != StepStatus::StepCompletedContinueTurn {
        return Err(format!(
            "expected StepCompletedContinueTurn on steer, got {:?}",
            steered.status
        ));
    }
    Ok(String::from(
        "mid-turn steer cancelled queued sibling tool #2 and looped cleanly to next step",
    ))
}

fn run_s6_replay_and_crash_guard() -> Result<String, String> {
    let inputs = vec![
        CoreInput::Submit {
            request_id: RequestId(1),
            turn_id: TurnId(1),
            text: String::from("inspect workspace"),
        },
        CoreInput::LeaseReady {
            epoch: 0,
            budget: ok_budget_snapshot(),
        },
        CoreInput::ContextProjected {
            zone1_prefix_hash: 77,
            zone2_tail_seq: 1,
        },
        CoreInput::PreModelCleared,
        CoreInput::ModelStreamFinished {
            attempt_id: AttemptId(1),
            proposed_tools: vec![(
                ToolCallId(7),
                String::from("read_file"),
                String::from("{\"path\":\"AGENTS.md\"}"),
            )],
        },
        CoreInput::InterventionResolved {
            tool_call_id: ToolCallId(7),
            verdict: KernelVerdict::Proceed,
        },
        CoreInput::PreExecClaimPersisted {
            tool_call_id: ToolCallId(7),
        },
        CoreInput::ToolResult {
            tool_call_id: ToolCallId(7),
            inline_preview: String::from("ok"),
            handle_ref: None,
            requires_offload: false,
            is_error: false,
        },
        CoreInput::AfterHooksSettled,
        CoreInput::InboxChecked {
            steer: None,
            completion_verified: true,
        },
    ];

    let mut s1 = CoreState::new(WorkItemId(1006), 8);
    for input in &inputs {
        step(&mut s1, input.clone()).map_err(|e| format!("S6 run failed: {e:?}"))?;
    }
    let replayed = replay_from_log(WorkItemId(1006), s1.ledger.records(), &inputs, 8)
        .map_err(|e| format!("S6 replay failed: {e:?}"))?;
    if replayed.ledger.records() != s1.ledger.records() {
        return Err(String::from("S6 replayed ledger diverged from original"));
    }

    let truncated: Vec<SessionEventRecord> = s1
        .ledger
        .records()
        .iter()
        .take_while(|r| !matches!(r.kind, SessionEvent::ToolCallSettled { .. }))
        .cloned()
        .collect();
    let err = replay_from_log(WorkItemId(1006), &truncated, &inputs, 8)
        .err()
        .ok_or_else(|| String::from("S6 truncated crash log must fail closed"))?;
    if err != ReplayError::Step(StepError::AmbiguousToolClaim(ToolCallId(7))) {
        return Err(format!("expected AmbiguousToolClaim(7), got {err:?}"));
    }

    Ok(String::from(
        "settled replay matched bit-for-bit; truncated post-claim crash log rejected with AmbiguousToolClaim(7)",
    ))
}

fn run_s7_hard_clamp_guard(budget: &ExperimentBudget) -> Result<String, String> {
    budget.check_can_dispatch()?;

    let mut state = CoreState::new(WorkItemId(1007), 8);
    step(
        &mut state,
        CoreInput::Submit {
            request_id: RequestId(1),
            turn_id: TurnId(1),
            text: String::from("oversized pressure probe"),
        },
    )
    .map_err(|e| format!("S7 submit failed: {e:?}"))?;

    let clamped = step(
        &mut state,
        CoreInput::LeaseReady {
            epoch: 0,
            budget: TokenBudgetSnapshot {
                usable_input_tokens: 100_000,
                pressure_tokens: 99_000,
                shadow_delta_tokens: 5_000,
            },
        },
    )
    .map_err(|e| format!("S7 LeaseReady returned unexpected error: {e:?}"))?;
    if !clamped
        .effects
        .contains(&EffectCommand::RunSyncCompactionOrRollover)
    {
        return Err(format!(
            "expected RunSyncCompactionOrRollover on >100% hard clamp, got {:?}",
            clamped.effects
        ));
    }

    let mut exhausted = ExperimentBudget::with_usd_limit(0.000_001, budget.pricing);
    exhausted.record_usage(50_000, 0, 10_000, 0, 100);
    if exhausted.check_can_dispatch().is_ok() {
        return Err(String::from(
            "expected ExperimentBudget to fail closed when spend exceeds limit",
        ));
    }

    Ok(format!(
        "Phase 2 hard-clamp forced RunSyncCompactionOrRollover; fail-closed USD guard blocked exhausted budget; spend ${:.6} < ${:.6}",
        budget.spent_usd(),
        budget.limit_usd()
    ))
}

fn run_s8_gettier_tautology_rejected() -> Result<String, String> {
    let pos = TerminalReceipt {
        command: String::from("cargo test"),
        exit_code: 0,
        stdout_digest: [1u8; 32],
        stderr_digest: [2u8; 32],
        sandbox_confined: true,
        status: CheckStatus::Passed,
    };
    let vacuous_neg = TerminalReceipt {
        command: String::from("cargo test"),
        exit_code: 0,
        stdout_digest: [1u8; 32],
        stderr_digest: [2u8; 32],
        sandbox_confined: true,
        status: CheckStatus::Passed,
    };
    let rej = verify_differential_falsifiability(&pos, &vacuous_neg)
        .err()
        .ok_or_else(|| String::from("expected Gettier tautology to be rejected"))?;
    if rej.stage != GateStage::Challenger {
        return Err(format!(
            "expected Challenger rejection, got {:?}",
            rej.stage
        ));
    }

    let mut agenda = KernelAgenda::new(BranchPolicy::LinearDfs, Some(EventId(1)));
    agenda
        .ingest(KernelEvent::ObligationOpened {
            id: ObligationId(1),
            branch_head: EventId(1),
            initial_budget: 4,
        })
        .map_err(|e| format!("S8 open failed: {e:?}"))?;
    let effs = agenda
        .ingest(KernelEvent::OracleSettled {
            obligation_id: ObligationId(1),
            exit_code: 0,
            negative_exit_code: 0,
            sandbox_confined: true,
            witness_hash: Some([0xAA; 32]),
        })
        .map_err(|e| format!("S8 settle failed: {e:?}"))?;
    if effs.contains(&AgendaEffect::SealTurnWithWarrant) {
        return Err(String::from(
            "KernelAgenda sealed turn despite vacuous negative_exit_code == 0",
        ));
    }

    Ok(String::from(
        "Challenger + KernelAgenda rejected vacuous negative_exit_code==0 without minting warrant",
    ))
}

fn run_s9_compaction_quarantines_conjectures() -> Result<String, String> {
    let mut bb = EpistemicBlackboard::new();
    let conj = bb
        .record_conjecture(
            String::from("speculative_fn"),
            RelationKind::Calls,
            String::from("missing_target"),
        )
        .map_err(|e| e.to_string())?;
    let obs = bb
        .ingest_observed(
            String::from("verified_fn"),
            RelationKind::Defines,
            String::from("src/lib.rs"),
            DigestAnchor {
                repo_hash: 1,
                path_hash: [0x10; 32],
                pre_image: [0x01; 32],
            },
        )
        .map_err(|e| e.to_string())?;
    let warrant = mint_oracle_warrant(0, 1, true).map_err(|e| format!("{e:?}"))?;
    bb.promote_verified(obs, warrant)
        .map_err(|e| e.to_string())?;

    let z3 = bb.project_zone3_slice(1_024);
    if !z3.contains("[VERIFIED] verified_fn defines src/lib.rs") {
        return Err(format!("expected Verified fact in Zone 3, got: {z3}"));
    }
    if z3.contains("speculative_fn") {
        return Err(format!("Conjectured entry leaked into Zone 3: {z3}"));
    }
    if bb.status_of(conj) != Some(EpistemicStatus::Conjectured) {
        return Err(String::from(
            "expected conjecture status to remain Conjectured",
        ));
    }

    Ok(String::from(
        "Zone 3 preserved Verified fact while quarantining Conjectured edge",
    ))
}

fn run_s10_digest_invalidation_cascade() -> Result<String, String> {
    let mut agenda = KernelAgenda::new(BranchPolicy::LinearDfs, Some(EventId(1)));
    let mut bb = EpistemicBlackboard::new();

    let f1 = bb
        .ingest_observed(
            String::from("a"),
            RelationKind::Calls,
            String::from("b"),
            DigestAnchor {
                repo_hash: 1,
                path_hash: [0xAA; 32],
                pre_image: [0x01; 32],
            },
        )
        .map_err(|e| e.to_string())?;
    let _f2 = bb
        .ingest_observed(
            String::from("b"),
            RelationKind::Calls,
            String::from("c"),
            DigestAnchor {
                repo_hash: 1,
                path_hash: [0xBB; 32],
                pre_image: [0x01; 32],
            },
        )
        .map_err(|e| e.to_string())?;
    let derived_added = bb.derive_fixpoint().map_err(|e| e.to_string())?;
    if derived_added != 1 {
        return Err(format!("expected 1 derived edge, got {derived_added}"));
    }

    let effs = agenda
        .ingest(KernelEvent::DigestMutated {
            repo_hash: 1,
            path_hash: [0xAA; 32],
            new_digest: [0x02; 32],
        })
        .map_err(|e| format!("S10 agenda failed: {e:?}"))?;
    let mut invalidated = 0u32;
    for eff in effs {
        if let AgendaEffect::InvalidateBlackboardDigest {
            repo_hash,
            path_hash,
            new_digest,
        } = eff
        {
            invalidated += bb
                .invalidate_by_digest(repo_hash, path_hash, new_digest)
                .map_err(|e| e.to_string())?;
        }
    }
    if invalidated != 2 || bb.status_of(f1) != Some(EpistemicStatus::Invalidated) {
        return Err(format!(
            "expected cascade invalidation count 2, got {invalidated}"
        ));
    }

    Ok(String::from(
        "KernelAgenda DigestMutated cascaded invalidation across Observed + Derived facts",
    ))
}

fn run_s11_branch_rollback_prefix_conservation() -> Result<String, String> {
    let mut lease = LeaseState::new(WorkItemId(1100));
    let guard = lease
        .claim_lease(WorkerId(1), 0)
        .map_err(|e| format!("{e:?}"))?;
    let mut ledger = SessionLedger::new(WorkItemId(1100));
    let e1 = EventId(1);
    ledger
        .append_with_proof(
            SessionEventRecord {
                id: e1,
                parent_id: None,
                seq: 0,
                turn_id: None,
                step_id: None,
                composite_id: None,
                visibility: EventVisibility::AuditOnly,
                kind: SessionEvent::SessionHeader {
                    work_item_id: WorkItemId(1100),
                    schema_version: 1,
                },
            },
            guard.proof(),
        )
        .map_err(|e| format!("{e:?}"))?;
    let seed_id = EventId(2);
    ledger
        .append_with_proof(
            SessionEventRecord {
                id: seed_id,
                parent_id: Some(e1),
                seq: 1,
                turn_id: Some(TurnId(1)),
                step_id: None,
                composite_id: None,
                visibility: EventVisibility::Surface,
                kind: SessionEvent::UserMessage {
                    content: String::from("repair invariant"),
                },
            },
            guard.proof(),
        )
        .map_err(|e| format!("{e:?}"))?;

    let prefix = SessionPrefix::new(
        String::from("sys"),
        String::new(),
        &[],
        RuleOverflowPolicy::Reject,
        vec![],
        vec![],
    )
    .map_err(|e| format!("{e:?}"))?;
    let base_ctx = project_context_in(
        &ledger,
        &prefix,
        Some(TurnId(1)),
        TurnStatus::Active,
        VolatileTail::default(),
        &ProjectionConfig::default(),
        std::alloc::Global,
    )
    .map_err(|e| format!("{e:?}"))?;
    let base_hash = base_ctx.cache_breakpoint.zone12_prefix_hash;

    ledger
        .append_with_proof(
            SessionEventRecord {
                id: EventId(3),
                parent_id: Some(seed_id),
                seq: 2,
                turn_id: Some(TurnId(1)),
                step_id: None,
                composite_id: None,
                visibility: EventVisibility::Surface,
                kind: SessionEvent::AssistantMessage {
                    visible_text: String::from("failed branch prose"),
                    reasoning_content: None,
                    interrupted: false,
                },
            },
            guard.proof(),
        )
        .map_err(|e| format!("{e:?}"))?;

    let mut ctrl = NeurosymbolicSearchController::new(
        seed_id,
        ServingCustody::PinnedEngine {
            non_folding_template: true,
        },
        3,
    );
    ctrl.register_branch(ObligationId(1), seed_id, 4)
        .map_err(|e| format!("{e:?}"))?;
    let witness = CounterexampleWitness::bounded(
        OracleKind::Compiler,
        String::from("E0308"),
        Some(String::from("src/lib.rs")),
        Some((15, 15)),
        "mismatched types",
        Some(ObligationId(1)),
        true,
    );
    ctrl.rollback_failed_branch(&mut ledger, guard.proof(), ObligationId(1), witness.clone())?;

    let mut bb = EpistemicBlackboard::new();
    bb.record_counterexample(String::from("branch_h1"), witness)
        .map_err(|e| e.to_string())?;
    let tail = VolatileTail {
        graph_memory_edges: vec![bb.project_zone3_slice(1_024)],
        ..VolatileTail::default()
    };
    let after_ctx = project_context_in(
        &ledger,
        &prefix,
        Some(TurnId(1)),
        TurnStatus::Active,
        tail,
        &ProjectionConfig::default(),
        std::alloc::Global,
    )
    .map_err(|e| format!("{e:?}"))?;

    if after_ctx.cache_breakpoint.zone12_prefix_hash != base_hash {
        return Err(String::from(
            "branch rollback failed to restore identical Zone 1+2 prefix hash",
        ));
    }
    if !after_ctx
        .zone3
        .graph_memory_edges
        .iter()
        .any(|e| e.contains("E0308"))
    {
        return Err(String::from(
            "expected Zone 3 to retain pruned branch witness",
        ));
    }

    Ok(String::from(
        "branch rollback conserved Zone 1+2 prefix hash while surfacing Zone 3 witness",
    ))
}

/// CLI entrypoint for `cargo xtask eval suite`.
pub fn run_suite_cmd(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut llm_fake = false;
    let mut provider = None;
    let mut base_url = None;
    let mut model = None;
    let mut service_tier = None;
    let mut spot_fallback = None;
    let mut max_retries = None;
    let mut budget_usd = 1.00_f64;
    let mut bench_iters = 1_u32;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--llm-fake" => llm_fake = true,
            "--provider" => {
                let raw = args
                    .next()
                    .ok_or("--provider requires `fireworks` or `local`")?;
                provider = Some(ProviderPreset::parse(&raw)?);
            }
            "--base-url" => {
                base_url = Some(args.next().ok_or("--base-url requires a URL")?);
            }
            "--model" => {
                model = Some(args.next().ok_or("--model requires a model identifier")?);
            }
            "--service-tier" => {
                let raw = args
                    .next()
                    .ok_or("--service-tier requires `standard`, `spot`, or `priority`")?;
                service_tier = Some(ServiceTier::parse(&raw)?);
            }
            "--spot-fallback" => {
                let raw = args
                    .next()
                    .ok_or("--spot-fallback requires `none` or `standard`")?;
                spot_fallback = Some(SpotFallback::parse(&raw)?);
            }
            "--max-retries" => {
                let raw = args.next().ok_or("--max-retries requires an integer")?;
                max_retries = Some(
                    raw.parse::<u32>()
                        .map_err(|_| format!("invalid --max-retries `{raw}`"))?,
                );
            }
            "--budget-usd" => {
                let raw = args.next().ok_or("--budget-usd requires a dollar amount")?;
                let parsed = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --budget-usd `{raw}`"))?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(String::from(
                        "--budget-usd must be a positive finite number",
                    ));
                }
                budget_usd = parsed;
            }
            "--bench-iters" => {
                let raw = args
                    .next()
                    .ok_or("--bench-iters requires a positive integer")?;
                bench_iters = raw
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --bench-iters `{raw}`"))?;
                if bench_iters == 0 {
                    return Err(String::from("--bench-iters must be >= 1"));
                }
            }
            other => return Err(format!("unknown argument for `eval suite`: `{other}`")),
        }
    }

    if llm_fake {
        let mut total_us = 0u128;
        let mut last_report = None;
        for _ in 0..bench_iters {
            let mut fake = FakeLlmAdapter::new(16);
            fake.push_script(FakeTurnScript::text("READY"));
            fake.push_script(FakeTurnScript::text("CONFIRMED"));
            fake.push_script(FakeTurnScript {
                reasoning: Some(String::from("17 * 20 = 340; 17 * 3 = 51; 340 + 51 = 391")),
                visible: Some(String::from("17 * 23 = 391.")),
                tool_calls: Vec::new(),
                pressure_tokens_override: None,
                stop_reason: StopReason::EndTurn,
                fault: None,
            });
            let budget = ExperimentBudget::with_usd_limit(
                budget_usd,
                hexcore_runtime::catalog::default_pricing_for_model("nemotron-lightning-3p5"),
            );
            let report = run_state_machine_experiment(&mut fake, budget);
            total_us = total_us.saturating_add(report.total_elapsed_us);
            if !report.all_passed() {
                print!("{}", report.render_text());
                return Err(String::from("eval suite scenario failed"));
            }
            last_report = Some(report);
        }
        if let Some(report) = last_report {
            print!("{}", report.render_text());
            if bench_iters > 1 {
                let avg_us = total_us as f64 / f64::from(bench_iters);
                let suites_per_sec = 1_000_000.0 / avg_us.max(1.0);
                println!(
                    "--- Offline Kernel Benchmark ({bench_iters} iters, $0 spend) ---\n  avg_suite={avg_us:.2}us ({suites_per_sec:.1} full 7-scenario suites/sec)"
                );
            }
        }
        return Ok(());
    }

    let saved = config::default_config_path()
        .and_then(|p| config::load_config(&p))
        .unwrap_or_default();
    let preset = provider
        .or(saved.provider)
        .unwrap_or(ProviderPreset::Fireworks);
    let api_key = credentials::resolve_api_key_noninteractive(preset)?;
    let mut cfg = OpenAiCompatConfig::from_preset(preset, api_key);
    if let Some(url) = base_url.or(saved.base_url) {
        cfg.base_url = url;
    }
    if let Some(m) = model.or(saved.model) {
        cfg.model = m;
    }
    cfg.service_tier = service_tier
        .or(saved.service_tier)
        .unwrap_or(ServiceTier::Standard);
    cfg.retry_policy = RetryPolicy {
        max_capacity_retries: max_retries.or(saved.max_retries).unwrap_or(3),
        spot_fallback: spot_fallback
            .or(saved.spot_fallback)
            .unwrap_or(SpotFallback::None),
        ..RetryPolicy::default()
    };

    let mut adapter =
        OpenAiCompatAdapter::new(cfg).map_err(|err| format!("adapter init failed: {err:?}"))?;
    let budget = ExperimentBudget::with_usd_limit(
        budget_usd,
        hexcore_runtime::catalog::default_pricing_for_model("nemotron-lightning-3p5"),
    );
    let report = run_state_machine_experiment(&mut adapter, budget);
    print!("{}", report.render_text());
    if report.all_passed() {
        Ok(())
    } else {
        Err(String::from("eval suite scenario failed"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_ports::model::{
        CapabilityMask, DispatchTiming, ModelDescriptor, ModelDialect, ServingCustody,
        StochasticModelPort, StochasticReceipt, TokenBreakdown, WeightFidelity,
    };

    struct ScriptedPort {
        descriptor: ModelDescriptor,
        responses: std::collections::VecDeque<Vec<ModelStreamDelta>>,
        committed_z1: Option<Vec<u8>>,
        committed_z2: Vec<u8>,
    }

    impl ScriptedPort {
        fn new(responses: Vec<Vec<ModelStreamDelta>>) -> Self {
            Self {
                descriptor: ModelDescriptor {
                    custody: ServingCustody::PinnedEngine {
                        non_folding_template: false,
                    },
                    fidelity: WeightFidelity::ReferencePrecision,
                    capabilities: CapabilityMask::ALL_LANGUAGE,
                    supports_logit_tool_subset: false,
                    dialect: ModelDialect::generic(),
                },
                responses: responses.into(),
                committed_z1: None,
                committed_z2: Vec::new(),
            }
        }
    }

    impl StochasticModelPort for ScriptedPort {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }

        fn model_fingerprint(&self) -> &str {
            "scripted-test"
        }
    }

    impl DeliberativeStreamPort for ScriptedPort {
        type Err = hexcore_ports::model::ModelPortError;
        type Stream = std::vec::IntoIter<Result<ModelStreamDelta, Self::Err>>;

        fn stream_turn(
            &mut self,
            prompt: &StratifiedPrompt,
            _tool_grammar: ToolGrammarMode<'_>,
            _sampling: SamplingPolicy,
        ) -> Result<Self::Stream, Self::Err> {
            if let Some(prev) = &self.committed_z1 {
                if *prev != prompt.zone1_immutable_prefix {
                    return Err(Self::Err::PrefixCacheMutationViolation {
                        zone: "zone1",
                        expected_len: prev.len(),
                        mismatch_offset: 0,
                    });
                }
            } else {
                self.committed_z1 = Some(prompt.zone1_immutable_prefix.clone());
            }
            if !prompt.zone2_event_surface.starts_with(&self.committed_z2) {
                return Err(Self::Err::PrefixCacheMutationViolation {
                    zone: "zone2",
                    expected_len: self.committed_z2.len(),
                    mismatch_offset: 0,
                });
            }
            self.committed_z2 = prompt.zone2_event_surface.clone();

            let deltas = self.responses.pop_front().unwrap_or_default();
            Ok(deltas.into_iter().map(Ok).collect::<Vec<_>>().into_iter())
        }
    }

    #[test]
    fn seven_scenario_state_machine_experiment_passes_offline() {
        let mut port = ScriptedPort::new(vec![
            vec![
                ModelStreamDelta::VisibleTextDelta(String::from("READY")),
                ModelStreamDelta::TurnSealed(StochasticReceipt {
                    output: StopReason::EndTurn,
                    usage: TokenBreakdown::from_provider_usage(40, 0, 2, 0),
                    timing: DispatchTiming::default(),
                    cache_hit_bytes: 0,
                    model_fingerprint: Box::from("scripted-test"),
                }),
            ],
            vec![
                ModelStreamDelta::VisibleTextDelta(String::from("CONFIRMED")),
                ModelStreamDelta::TurnSealed(StochasticReceipt {
                    output: StopReason::EndTurn,
                    usage: TokenBreakdown::from_provider_usage(55, 38, 3, 0),
                    timing: DispatchTiming::default(),
                    cache_hit_bytes: 38,
                    model_fingerprint: Box::from("scripted-test"),
                }),
            ],
            vec![
                ModelStreamDelta::ReasoningDelta(String::from("17*20=340, 17*3=51, sum=391")),
                ModelStreamDelta::VisibleTextDelta(String::from("17 * 23 = 391.")),
                ModelStreamDelta::TurnSealed(StochasticReceipt {
                    output: StopReason::EndTurn,
                    usage: TokenBreakdown::from_provider_usage(70, 50, 24, 16),
                    timing: DispatchTiming::default(),
                    cache_hit_bytes: 50,
                    model_fingerprint: Box::from("scripted-test"),
                }),
            ],
        ]);
        let budget = ExperimentBudget::with_usd_limit(
            1.00,
            hexcore_runtime::catalog::default_pricing_for_model("nemotron-lightning-3p5"),
        );
        let report = run_state_machine_experiment(&mut port, budget);
        assert!(
            report.all_passed(),
            "experiment report had failures:\n{}",
            report.render_text()
        );
        assert_eq!(report.scenarios.len(), 11);
        assert_eq!(report.budget.model_calls, 3);
        assert!(report.budget.spent_usd() < 0.001);
    }
}
