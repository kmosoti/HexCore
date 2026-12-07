//! Single-turn and interactive prompt execution routed through `hexcore-kernel`.
//!
//! Eliminates the `hexcore run` split-brain path where `hexcore-cli` previously
//! constructed `StratifiedPrompt::flat` and invoked `ModelStreamPort::stream`
//! directly outside `CoreState` and `SessionLedger`.
//!
//! Time complexity: `O(B_prompt + B_sse)` over prompt bytes and streamed SSE deltas.
//! Space complexity: `O(Q_arena + B_resp)` bounded by the `256 KiB` `StepArena` slab.

use hexcore_arena::StepArena;
use hexcore_kernel::context::{
    ModelDialect, ProjectionConfig, RuleOverflowPolicy, SessionPrefix, VolatileTail,
    project_context_in,
};
use hexcore_kernel::ledger::{AttemptId, RequestId, TurnId, WorkItemId};
use hexcore_kernel::step::{CoreInput, CoreState, EffectCommand, TokenBudgetSnapshot, step};
use hexcore_ports::compaction::to_structured_wire_prompt;
use hexcore_ports::model::{ModelStreamDelta, ModelStreamPort, ToolChoiceMode};

/// Parameters for a single-brain `hexcore run` prompt execution.
pub struct PromptSessionRequest<'a> {
    pub system_prompt: &'a str,
    pub user_prompt: &'a str,
    pub provider_label: &'a str,
    pub model_id: &'a str,
    pub max_output_tokens: u32,
    pub llm_fake: bool,
}

/// Drives a single user prompt through all 9 Sans-I/O kernel phases (`CoreState` ->
/// `SessionLedger` -> `StepArena` projection -> `ModelStreamPort::stream` -> `TurnSealed`),
/// forwarding each `ModelStreamDelta` to `on_delta`.
pub fn run_prompt_session<P, F>(
    port: &mut P,
    req: PromptSessionRequest<'_>,
    mut on_delta: F,
) -> Result<(), String>
where
    P: ModelStreamPort,
    P::Err: core::fmt::Debug,
    F: FnMut(ModelStreamDelta) -> Result<(), String>,
{
    let dialect = if req.llm_fake {
        ModelDialect::generic_openai()
    } else {
        ModelDialect::resolve(req.provider_label, req.model_id)
    };

    let z1_prefix = SessionPrefix::new(
        req.system_prompt.to_owned(),
        String::from("single-prompt-cli"),
        &[],
        RuleOverflowPolicy::ClampUtf8Boundary,
        Vec::new(),
        Vec::new(),
    )
    .map_err(|e| format!("session prefix error: {e:?}"))?;

    let mut state = CoreState::new(WorkItemId(1), 4);
    step(
        &mut state,
        CoreInput::Submit {
            request_id: RequestId(1),
            turn_id: TurnId(1),
            text: req.user_prompt.to_owned(),
        },
    )
    .map_err(|e| format!("kernel submit error: {e:?}"))?;

    let lease_out = step(
        &mut state,
        CoreInput::LeaseReady {
            epoch: 0,
            budget: TokenBudgetSnapshot {
                usable_input_tokens: 262_144,
                pressure_tokens: 0,
                shadow_delta_tokens: 0,
            },
        },
    )
    .map_err(|e| format!("kernel lease error: {e:?}"))?;

    if lease_out
        .effects
        .contains(&EffectCommand::RunSyncCompactionOrRollover)
    {
        return Err(String::from("initial prompt exceeded hard token clamp"));
    }

    step(
        &mut state,
        CoreInput::ContextProjected {
            zone1_prefix_hash: z1_prefix.prefix_hash,
            zone2_tail_seq: 1,
        },
    )
    .map_err(|e| format!("kernel projection error: {e:?}"))?;

    let pre_out = step(&mut state, CoreInput::PreModelCleared)
        .map_err(|e| format!("kernel pre-model error: {e:?}"))?;
    debug_assert!(pre_out.effects.contains(&EffectCommand::StreamModel));

    let proj_cfg = ProjectionConfig {
        target_family: dialect.provider_family,
        origin_family: dialect.provider_family,
        require_intra_turn_reasoning: false,
        fold_sealed_reasoning: dialect.user_msg_folds_prior_reasoning,
        inline_tool_token_cap: 16_384,
        shadow_bytes_per_token: 3,
    };

    let mut arena =
        StepArena::new(256 * 1024, true).map_err(|e| format!("step arena init failed: {e}"))?;
    let wire_prompt = {
        let ctx = project_context_in(
            &state.ledger,
            &z1_prefix,
            state.active_turn,
            state.turn_status,
            VolatileTail::default(),
            &proj_cfg,
            &arena,
        )
        .map_err(|e| format!("context projection failed: {e:?}"))?;

        to_structured_wire_prompt(
            &ctx,
            Vec::new(),
            ToolChoiceMode::Auto,
            dialect,
            None,
            req.max_output_tokens,
            1,
        )
    };
    arena
        .reset()
        .map_err(|e| format!("step arena reset failed: {e}"))?;

    let stream = port
        .stream(&wire_prompt)
        .map_err(|e| format!("stream_start_error: {e:?}"))?;

    let attempt_id = AttemptId(1);
    for item in stream {
        let delta = item.map_err(|e| format!("stream_delta_error: {e:?}"))?;
        match &delta {
            ModelStreamDelta::ReasoningDelta(r) if !r.is_empty() => {
                step(
                    &mut state,
                    CoreInput::ModelDelta {
                        attempt_id,
                        reasoning_delta: Some(r.clone()),
                        visible_delta: None,
                    },
                )
                .map_err(|e| format!("kernel reasoning delta error: {e:?}"))?;
            }
            ModelStreamDelta::VisibleTextDelta(v) if !v.is_empty() => {
                step(
                    &mut state,
                    CoreInput::ModelDelta {
                        attempt_id,
                        reasoning_delta: None,
                        visible_delta: Some(v.clone()),
                    },
                )
                .map_err(|e| format!("kernel visible delta error: {e:?}"))?;
            }
            _ => {}
        }
        on_delta(delta)?;
    }

    step(
        &mut state,
        CoreInput::ModelStreamFinished {
            attempt_id,
            proposed_tools: Vec::new(),
        },
    )
    .map_err(|e| format!("kernel finish error: {e:?}"))?;

    let seal_out = step(
        &mut state,
        CoreInput::InboxChecked {
            steer: None,
            completion_verified: true,
        },
    )
    .map_err(|e| format!("kernel seal error: {e:?}"))?;
    debug_assert!(seal_out.effects.contains(&EffectCommand::ResetStepArena));
    Ok(())
}

#[cfg(test)]
mod tests {
    use hexcore_ports::model::{ModelStreamError, StopReason, StratifiedPrompt};

    use super::*;

    struct OneShotPort {
        captured: Option<StratifiedPrompt>,
    }

    impl ModelStreamPort for OneShotPort {
        type Err = ModelStreamError;
        type Stream = std::vec::IntoIter<Result<ModelStreamDelta, ModelStreamError>>;

        fn stream(&mut self, prompt: &StratifiedPrompt) -> Result<Self::Stream, Self::Err> {
            self.captured = Some(prompt.clone());
            Ok(vec![
                Ok(ModelStreamDelta::ReasoningDelta(String::from("plan"))),
                Ok(ModelStreamDelta::VisibleTextDelta(String::from("hello"))),
                Ok(ModelStreamDelta::Terminal(StopReason::EndTurn)),
            ]
            .into_iter())
        }
    }

    #[test]
    fn prompt_session_routes_single_turn_through_kernel_ledger_and_arena() {
        let mut port = OneShotPort { captured: None };
        let mut visible = String::new();
        run_prompt_session(
            &mut port,
            PromptSessionRequest {
                system_prompt: "You are HexCore.",
                user_prompt: "Verify single-brain run.",
                provider_label: "https://api.fireworks.ai/inference/v1",
                model_id: "nemotron-lightning-3p5",
                max_output_tokens: 128,
                llm_fake: false,
            },
            |delta| {
                if let ModelStreamDelta::VisibleTextDelta(v) = delta {
                    visible.push_str(&v);
                }
                Ok(())
            },
        )
        .expect("prompt session succeeds");

        assert_eq!(visible, "hello");
        let prompt = port.captured.expect("captured structured prompt");
        assert!(prompt.structured.is_some());
        assert_eq!(prompt.max_output_tokens, 128);
    }
}
