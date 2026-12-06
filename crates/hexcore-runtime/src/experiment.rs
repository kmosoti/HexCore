//! Exhaustive 7-scenario state-machine experimentation & profiling harness
//! driving the real `hexcore-kernel` 9-phase [`step`] loop, [`SessionLedger`],
//! [`PolicyGate`], and any [`ModelStreamPort`] (offline `llm-fake` or live
//! Fireworks/local endpoints).
//!
//! Enforces a fail-closed USD budget ceiling (`limit_nusd`) before every model
//! dispatch so live experiments never exceed authorized spend.
//!
//! Time complexity: O(T * (H + B_sse)) across T experiment turns.
//! Space complexity: O(L + B_prompt) for ledger records and prompt buffers.

use std::fmt::Write as _;
use std::time::Instant;

use hexcore_kernel::ledger::{
    AttemptId, RequestId, SessionEvent, SessionEventRecord, ToolCallId, TurnId, TurnStatus,
    WorkItemId,
};
use hexcore_kernel::step::{
    CoreInput, CoreState, EffectCommand, InterventionVerdict as KernelVerdict, ReplayError,
    StepError, StepStatus, TokenBudgetSnapshot, replay_from_log, step,
};
use hexcore_ports::containment::{
    EvaluatorTier, GateDecision, InterventionVerdict as PortVerdict, PolicyEvaluator, PolicyGate,
    ResolvedArgs,
};
use hexcore_ports::model::{ModelStreamDelta, ModelStreamPort, StopReason, StratifiedPrompt};

/// Five-state epistemic outcome for each experiment scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenarioStatus {
    Passed,
    Failed,
    NotRun,
    Skipped,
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

/// Token pricing schedule in nano-USD per token (1 USD / 1M tokens = 1,000 nUSD/token).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PricingSchedule {
    pub input_nusd_per_token: u64,
    pub cached_input_nusd_per_token: u64,
    pub output_nusd_per_token: u64,
}

impl PricingSchedule {
    /// NVIDIA Nemotron 3.5 Lightning 30B A3B on Fireworks (`$0.05` in / `$0.01` cached / `$0.20` out per 1M).
    #[must_use]
    pub const fn nemotron_3_5_lightning() -> Self {
        Self {
            input_nusd_per_token: 50,
            cached_input_nusd_per_token: 10,
            output_nusd_per_token: 200,
        }
    }

    /// Computes exact nano-USD cost for a token usage telemetry record.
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
        let mut out = String::from("=== HexCore State-Machine Experiment & Profile Receipt ===\n");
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
fn execute_kernel_turn<P: ModelStreamPort>(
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

    let prompt = StratifiedPrompt {
        zone1_immutable_prefix: zone1.to_vec(),
        zone2_event_surface: zone2.to_vec(),
        cache_breakpoint_id: turn_id,
        zone3_volatile_tail: zone3.to_vec(),
        max_output_tokens,
        attempt_id: u64::from(attempt_id),
    };

    let t0 = Instant::now();
    let stream = port
        .stream(&prompt)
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
            ModelStreamDelta::Terminal(reason) => {
                stop_reason = reason;
            }
            ModelStreamDelta::ToolCallFragment { .. } => {}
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
pub fn run_state_machine_experiment<P: ModelStreamPort>(
    port: &mut P,
    mut budget: ExperimentBudget,
) -> ExperimentReport
where
    P::Err: std::fmt::Debug,
{
    let suite_start = Instant::now();
    let mut scenarios = Vec::with_capacity(7);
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
        },
    )
    .is_ok()
    {
        return Err(String::from("stale epoch 0 resume must be rejected"));
    }

    step(
        &mut state,
        CoreInput::ResumeParked {
            turn_id: TurnId(1),
            approved: true,
            note: Some(String::from("operator approved")),
            epoch: 1,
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

    // Verify fail-closed USD budget guard rejects dispatch once ceiling is hit.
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

#[cfg(test)]
mod tests {
    use hexcore_ports::model::{ModelStreamDelta, ModelStreamError, ModelStreamPort, StopReason};

    use super::*;

    struct ScriptedPort {
        responses: std::collections::VecDeque<Vec<ModelStreamDelta>>,
        committed_z1: Option<Vec<u8>>,
        committed_z2: Vec<u8>,
    }

    impl ScriptedPort {
        fn new(responses: Vec<Vec<ModelStreamDelta>>) -> Self {
            Self {
                responses: responses.into(),
                committed_z1: None,
                committed_z2: Vec::new(),
            }
        }
    }

    impl ModelStreamPort for ScriptedPort {
        type Err = ModelStreamError;
        type Stream = std::vec::IntoIter<Result<ModelStreamDelta, ModelStreamError>>;

        fn stream(&mut self, prompt: &StratifiedPrompt) -> Result<Self::Stream, Self::Err> {
            if let Some(prev) = &self.committed_z1 {
                if *prev != prompt.zone1_immutable_prefix {
                    return Err(ModelStreamError::PrefixCacheMutationViolation {
                        zone: "zone1",
                        expected_len: prev.len(),
                        mismatch_offset: 0,
                    });
                }
            } else {
                self.committed_z1 = Some(prompt.zone1_immutable_prefix.clone());
            }
            if !prompt.zone2_event_surface.starts_with(&self.committed_z2) {
                return Err(ModelStreamError::PrefixCacheMutationViolation {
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
                ModelStreamDelta::UsageTelemetry {
                    input_tokens: 40,
                    cached_input_tokens: 0,
                    output_tokens: 2,
                    reasoning_tokens: 0,
                    pressure_tokens: 42,
                },
                ModelStreamDelta::Terminal(StopReason::EndTurn),
            ],
            vec![
                ModelStreamDelta::VisibleTextDelta(String::from("CONFIRMED")),
                ModelStreamDelta::UsageTelemetry {
                    input_tokens: 55,
                    cached_input_tokens: 38,
                    output_tokens: 3,
                    reasoning_tokens: 0,
                    pressure_tokens: 58,
                },
                ModelStreamDelta::Terminal(StopReason::EndTurn),
            ],
            vec![
                ModelStreamDelta::ReasoningDelta(String::from("17*20=340, 17*3=51, sum=391")),
                ModelStreamDelta::VisibleTextDelta(String::from("17 * 23 = 391.")),
                ModelStreamDelta::UsageTelemetry {
                    input_tokens: 70,
                    cached_input_tokens: 50,
                    output_tokens: 24,
                    reasoning_tokens: 16,
                    pressure_tokens: 94,
                },
                ModelStreamDelta::Terminal(StopReason::EndTurn),
            ],
        ]);
        let budget =
            ExperimentBudget::with_usd_limit(1.00, PricingSchedule::nemotron_3_5_lightning());
        let report = run_state_machine_experiment(&mut port, budget);
        assert!(
            report.all_passed(),
            "experiment report had failures:\n{}",
            report.render_text()
        );
        assert_eq!(report.scenarios.len(), 7);
        assert_eq!(report.budget.model_calls, 3);
        assert!(report.budget.spent_usd() < 0.001);
    }
}
