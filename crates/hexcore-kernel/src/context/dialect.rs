//! Model-family and vendor-serving dialect specifications orthogonal to API platform transport.
//!
//! Inference providers (Fireworks, Together, OpenRouter, vLLM, Anthropic, Google, OpenAI)
//! share HTTP transports, yet deployed endpoints differ across three orthogonal axes:
//! Wire Transport × Base Model Family × Vendor Serving/Post-Training Profile (FP8/NVFP4
//! QAT/QAD distillation, function-calling SFT/LoRA, grammar decoders, and patched Jinja
//! templates). Isolating those behaviors into explicit data avoids splitting core runtime
//! execution across ad-hoc provider branches.

use crate::context::reasoning::ProviderFamily;

/// Vendor serving or checkpoint post-training class observed behind a model identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VendorTuningClass {
    /// Unmodified canonical weights served locally or by the first-party model developer.
    CanonicalWeights,
    /// Quantization-Aware Training/Distillation (FP8/NVFP4/W4A16) or speculative-distilled checkpoint.
    QuantizedOrDistilled,
    /// Vendor SFT/RL function-calling or tool-specialized checkpoint (`firefunction`, `tool-tuned`).
    FunctionPostTrained,
    /// Third-party open-weights host without explicit checkpoint suffix where custom Jinja/parsers may apply.
    UnknownVendorStack,
}

impl VendorTuningClass {
    /// Canonical lowercase identifier (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CanonicalWeights => "canonical-weights",
            Self::QuantizedOrDistilled => "quantized-or-distilled",
            Self::FunctionPostTrained => "function-post-trained",
            Self::UnknownVendorStack => "unknown-vendor-stack",
        }
    }
}

/// Wire serialization strategy for reasoning/thinking traces inside assistant turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningWireMode {
    /// Separate JSON string field on the assistant message (e.g., `"reasoning_content"` or `"reasoning"`).
    SeparateField(&'static str),
    /// Inline `<think>...</think>` delimiters wrapped inside `content`.
    InlineThinkTags,
    /// Cryptographic/opaque signature round-trip alongside assistant parts.
    OpaqueSignature,
    /// Model family does not emit or expect reasoning traces in history.
    None,
}

/// Strategy used to converge long multi-turn tool sessions without breaking Zone 1/2 prefixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvergencePolicy {
    /// Preserves Zone 1 `tools` and `ToolChoiceMode::Auto` across turns `0..max_turns-1`
    /// with factual `turn_budget` counters, then escalates cleanly only on the terminal turn.
    TwoStageEscalation,
    /// Injects final-turn synthesis directives inside the final tool result payload,
    /// avoiding mid-turn `user` role messages that trigger reasoning-template cache folds.
    ToolResultNotice,
    /// Switches `"tool_choice"` to `"none"` on the final allowed turn while keeping `tools` intact.
    ToolChoiceNone,
    /// Appends a trailing `user` message notice (safe only when `user_msg_folds_prior_reasoning` is false).
    ProseUserNotice,
}

impl ConvergencePolicy {
    /// Parses a CLI override string into [`ConvergencePolicy`] (`O(1)`).
    pub fn parse(raw: &str) -> Result<Self, &'static str> {
        match raw.trim() {
            "two-stage-escalation" | "two_stage_escalation" => Ok(Self::TwoStageEscalation),
            "tool-result-notice" | "tool_result_notice" => Ok(Self::ToolResultNotice),
            "tool-choice-none" | "tool_choice_none" => Ok(Self::ToolChoiceNone),
            "prose-user-notice" | "prose_user_notice" => Ok(Self::ProseUserNotice),
            _ => Err(
                "expected `two-stage-escalation`, `tool-result-notice`, `tool-choice-none`, or `prose-user-notice`",
            ),
        }
    }

    /// Canonical kebab-case identifier (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TwoStageEscalation => "two-stage-escalation",
            Self::ToolResultNotice => "tool-result-notice",
            Self::ToolChoiceNone => "tool-choice-none",
            Self::ProseUserNotice => "prose-user-notice",
        }
    }
}

/// Parallel vs. serial tool-invocation propensity of a model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolCallPrior {
    /// Reliably batches independent read-only tool calls in a single assistant turn.
    NativeParallel,
    /// Defaults to one tool call per turn unless explicit batch tools or prompts guide it.
    SerialPrior,
}

/// Declarative per-model-family and vendor-serving execution contract (`#62` / `#55`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelDialect {
    pub family_id: &'static str,
    pub provider_family: ProviderFamily,
    pub vendor_tuning: VendorTuningClass,
    pub reasoning_wire_mode: ReasoningWireMode,
    /// True when introducing a `user` turn causes server-side Jinja templates to fold prior
    /// assistant `reasoning_content`, breaking the KV prefix at Turn 0's end.
    pub user_msg_folds_prior_reasoning: bool,
    pub convergence_policy: ConvergencePolicy,
    pub tool_call_prior: ToolCallPrior,
    pub require_sticky_session_affinity: bool,
    pub omit_temperature_when_thinking: bool,
    pub system_role_name: &'static str,
    /// False when the vendor parser/grammar shim still emits `tool_calls` despite `"tool_choice":"none"`.
    pub honors_tool_choice_none: bool,
    /// True when toggling `"tool_choice"` between `"auto"` and `"none"` mutates the rendered prefix token 0.
    pub tool_choice_mutates_prefix: bool,
    /// True when omitting `tools` on the terminal synthesis turn cleanly suppresses tool emission.
    pub supports_toolless_synthesis_turn: bool,
}

impl ModelDialect {
    /// Returns whether inserting a mid-turn `user` role message preserves prior KV prefix stability (`O(1)`).
    #[must_use]
    pub const fn is_mid_turn_user_injection_safe(&self) -> bool {
        !self.user_msg_folds_prior_reasoning
    }

    /// Fallback OpenAI-compatible dialect for unrecognized model identifiers (`O(1)`).
    #[must_use]
    pub const fn generic_openai() -> Self {
        Self {
            family_id: "generic-openai",
            provider_family: ProviderFamily::OpenAiCompatible,
            vendor_tuning: VendorTuningClass::UnknownVendorStack,
            reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning_content"),
            user_msg_folds_prior_reasoning: false,
            convergence_policy: ConvergencePolicy::ToolChoiceNone,
            tool_call_prior: ToolCallPrior::NativeParallel,
            require_sticky_session_affinity: true,
            omit_temperature_when_thinking: false,
            system_role_name: "system",
            honors_tool_choice_none: true,
            tool_choice_mutates_prefix: false,
            supports_toolless_synthesis_turn: true,
        }
    }

    /// Resolves [`ModelDialect`] across both API vendor context and model identifier (`O(|provider| + |model_id|)`).
    #[must_use]
    pub fn resolve(provider: &str, model_id: &str) -> Self {
        let prov = provider.to_ascii_lowercase();
        let lower = model_id.to_ascii_lowercase();
        let is_local = prov.contains("127.0.0.1")
            || prov.contains("localhost")
            || prov == "local"
            || prov.contains("vllm")
            || prov.contains("ollama")
            || prov.contains("llama.cpp");
        let is_fireworks = prov.contains("fireworks") || lower.contains("fireworks");
        let is_third_party_cloud = is_fireworks
            || prov.contains("together")
            || prov.contains("openrouter")
            || prov.contains("baseten")
            || prov.contains("deepinfra")
            || prov.contains("groq")
            || lower.contains("together");

        let vendor_tuning = if lower.contains("firefunction") || lower.contains("tool-tuned") {
            VendorTuningClass::FunctionPostTrained
        } else if lower.contains("lightning")
            || lower.contains("turbo")
            || lower.contains("nvfp4")
            || lower.contains("fp4")
            || lower.contains("int4")
            || lower.contains("awq")
            || lower.contains("gptq")
            || lower.contains("qat")
            || lower.contains("qad")
        {
            VendorTuningClass::QuantizedOrDistilled
        } else if is_third_party_cloud {
            VendorTuningClass::UnknownVendorStack
        } else if is_local
            || lower.contains("claude")
            || lower.contains("gemini")
            || lower.contains("gpt-5")
            || lower.starts_with("o1")
            || lower.starts_with("o3")
            || lower.starts_with("o4")
            || lower.contains("/o1")
            || lower.contains("/o3")
            || lower.contains("/o4")
        {
            VendorTuningClass::CanonicalWeights
        } else {
            VendorTuningClass::UnknownVendorStack
        };

        if lower.contains("nemotron") {
            let degraded_tool_choice =
                is_fireworks || vendor_tuning == VendorTuningClass::QuantizedOrDistilled;
            Self {
                family_id: "nemotron",
                provider_family: ProviderFamily::OpenAiCompatible,
                vendor_tuning,
                reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning_content"),
                user_msg_folds_prior_reasoning: true,
                convergence_policy: ConvergencePolicy::TwoStageEscalation,
                tool_call_prior: ToolCallPrior::SerialPrior,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: false,
                system_role_name: "system",
                honors_tool_choice_none: !degraded_tool_choice,
                tool_choice_mutates_prefix: true,
                supports_toolless_synthesis_turn: true,
            }
        } else if lower.contains("firefunction") {
            Self {
                family_id: "firefunction",
                provider_family: ProviderFamily::OpenAiCompatible,
                vendor_tuning,
                reasoning_wire_mode: ReasoningWireMode::None,
                user_msg_folds_prior_reasoning: false,
                convergence_policy: ConvergencePolicy::ToolChoiceNone,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: false,
                system_role_name: "system",
                honors_tool_choice_none: true,
                tool_choice_mutates_prefix: true,
                supports_toolless_synthesis_turn: true,
            }
        } else if lower.contains("deepseek") {
            Self {
                family_id: "deepseek",
                provider_family: ProviderFamily::OpenAiCompatible,
                vendor_tuning,
                reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning_content"),
                user_msg_folds_prior_reasoning: true,
                convergence_policy: ConvergencePolicy::TwoStageEscalation,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: true,
                system_role_name: "system",
                honors_tool_choice_none: !is_third_party_cloud,
                tool_choice_mutates_prefix: true,
                supports_toolless_synthesis_turn: true,
            }
        } else if lower.contains("qwen3") || lower.contains("qwq") {
            Self {
                family_id: "qwen3",
                provider_family: ProviderFamily::OpenAiCompatible,
                vendor_tuning,
                reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning"),
                user_msg_folds_prior_reasoning: true,
                convergence_policy: ConvergencePolicy::TwoStageEscalation,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: false,
                system_role_name: "system",
                honors_tool_choice_none: !is_third_party_cloud,
                tool_choice_mutates_prefix: true,
                supports_toolless_synthesis_turn: true,
            }
        } else if lower.contains("kimi") {
            Self {
                family_id: "kimi",
                provider_family: ProviderFamily::OpenAiCompatible,
                vendor_tuning,
                reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning_content"),
                user_msg_folds_prior_reasoning: false,
                convergence_policy: ConvergencePolicy::ToolChoiceNone,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: true,
                system_role_name: "system",
                honors_tool_choice_none: true,
                tool_choice_mutates_prefix: false,
                supports_toolless_synthesis_turn: true,
            }
        } else if lower.contains("claude") {
            Self {
                family_id: "claude",
                provider_family: ProviderFamily::Anthropic,
                vendor_tuning,
                reasoning_wire_mode: ReasoningWireMode::OpaqueSignature,
                user_msg_folds_prior_reasoning: false,
                convergence_policy: ConvergencePolicy::ToolChoiceNone,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: false,
                omit_temperature_when_thinking: true,
                system_role_name: "system",
                honors_tool_choice_none: true,
                tool_choice_mutates_prefix: false,
                supports_toolless_synthesis_turn: true,
            }
        } else if lower.contains("gpt-5")
            || lower.starts_with("o1")
            || lower.starts_with("o3")
            || lower.starts_with("o4")
            || lower.contains("/o1")
            || lower.contains("/o3")
            || lower.contains("/o4")
        {
            Self {
                family_id: "openai-reasoning",
                provider_family: ProviderFamily::OpenAiCompatible,
                vendor_tuning,
                reasoning_wire_mode: ReasoningWireMode::None,
                user_msg_folds_prior_reasoning: false,
                convergence_policy: ConvergencePolicy::ToolChoiceNone,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: false,
                omit_temperature_when_thinking: true,
                system_role_name: "developer",
                honors_tool_choice_none: true,
                tool_choice_mutates_prefix: false,
                supports_toolless_synthesis_turn: true,
            }
        } else if lower.contains("gemini") {
            Self {
                family_id: "gemini",
                provider_family: ProviderFamily::Gemini,
                vendor_tuning,
                reasoning_wire_mode: ReasoningWireMode::OpaqueSignature,
                user_msg_folds_prior_reasoning: false,
                convergence_policy: ConvergencePolicy::ToolChoiceNone,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: false,
                omit_temperature_when_thinking: false,
                system_role_name: "system",
                honors_tool_choice_none: true,
                tool_choice_mutates_prefix: false,
                supports_toolless_synthesis_turn: true,
            }
        } else {
            let mut fallback = Self::generic_openai();
            fallback.vendor_tuning = vendor_tuning;
            fallback
        }
    }

    /// Resolves [`ModelDialect`] from an arbitrary model identifier when provider metadata is absent (`O(|model_id|)`).
    #[must_use]
    pub fn resolve_for_model(model_id: &str) -> Self {
        Self::resolve("", model_id)
    }
}

impl Default for ModelDialect {
    fn default() -> Self {
        Self::generic_openai()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_expected_dialects_and_vendor_post_training_profiles() {
        let nem_fw = ModelDialect::resolve(
            "https://api.fireworks.ai/inference/v1",
            "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b",
        );
        assert_eq!(nem_fw.family_id, "nemotron");
        assert_eq!(
            nem_fw.vendor_tuning,
            VendorTuningClass::QuantizedOrDistilled
        );
        assert!(!nem_fw.is_mid_turn_user_injection_safe());
        assert!(!nem_fw.honors_tool_choice_none);
        assert!(nem_fw.tool_choice_mutates_prefix);
        assert!(nem_fw.supports_toolless_synthesis_turn);
        assert_eq!(
            nem_fw.convergence_policy,
            ConvergencePolicy::TwoStageEscalation
        );
        assert_eq!(nem_fw.tool_call_prior, ToolCallPrior::SerialPrior);
        assert_eq!(
            nem_fw.reasoning_wire_mode,
            ReasoningWireMode::SeparateField("reasoning_content")
        );

        let nem_local = ModelDialect::resolve(
            "http://127.0.0.1:8000/v1",
            "nvidia/NVIDIA-Nemotron-3.5-30B-A3B",
        );
        assert_eq!(nem_local.family_id, "nemotron");
        assert_eq!(nem_local.vendor_tuning, VendorTuningClass::CanonicalWeights);
        assert!(nem_local.honors_tool_choice_none);
        assert!(nem_local.tool_choice_mutates_prefix);

        let firefn =
            ModelDialect::resolve("fireworks", "accounts/fireworks/models/firefunction-v2");
        assert_eq!(firefn.family_id, "firefunction");
        assert_eq!(firefn.vendor_tuning, VendorTuningClass::FunctionPostTrained);

        let turbo = ModelDialect::resolve("together", "meta-llama/Llama-3.3-70B-Instruct-Turbo");
        assert_eq!(turbo.vendor_tuning, VendorTuningClass::QuantizedOrDistilled);

        let kimi_or = ModelDialect::resolve("openrouter", "moonshotai/kimi-k2");
        assert_eq!(kimi_or.family_id, "kimi");
        assert_eq!(kimi_or.vendor_tuning, VendorTuningClass::UnknownVendorStack);
        assert!(kimi_or.is_mid_turn_user_injection_safe());

        let qwen = ModelDialect::resolve_for_model("Qwen/Qwen3-32B");
        assert_eq!(qwen.family_id, "qwen3");
        assert_eq!(
            qwen.convergence_policy,
            ConvergencePolicy::TwoStageEscalation
        );
        assert_eq!(
            qwen.reasoning_wire_mode,
            ReasoningWireMode::SeparateField("reasoning")
        );
        assert!(!qwen.is_mid_turn_user_injection_safe());

        let claude = ModelDialect::resolve_for_model("claude-sonnet-4-6");
        assert_eq!(claude.family_id, "claude");
        assert_eq!(claude.provider_family, ProviderFamily::Anthropic);
        assert_eq!(claude.vendor_tuning, VendorTuningClass::CanonicalWeights);
        assert!(claude.is_mid_turn_user_injection_safe());

        let gpt5 = ModelDialect::resolve_for_model("gpt-5-codex");
        assert_eq!(gpt5.system_role_name, "developer");
        assert!(gpt5.is_mid_turn_user_injection_safe());

        let gem = ModelDialect::resolve_for_model("gemini-2.5-pro");
        assert_eq!(gem.provider_family, ProviderFamily::Gemini);
        assert_eq!(gem.reasoning_wire_mode, ReasoningWireMode::OpaqueSignature);
    }

    #[test]
    fn convergence_policy_round_trips() {
        for p in [
            ConvergencePolicy::TwoStageEscalation,
            ConvergencePolicy::ToolResultNotice,
            ConvergencePolicy::ToolChoiceNone,
            ConvergencePolicy::ProseUserNotice,
        ] {
            assert_eq!(ConvergencePolicy::parse(p.as_str()), Ok(p));
        }
        assert!(ConvergencePolicy::parse("bogus").is_err());
    }
}
