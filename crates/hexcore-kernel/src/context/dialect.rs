//! Model-family dialect specifications orthogonal to API platform transport.
//!
//! Inference providers (Fireworks, vLLM, Anthropic, Google, OpenAI) share HTTP
//! transports, yet individual model families differ in their Jinja chat-template
//! behavior, reasoning field serialization, mid-turn user-message folding, and
//! parallel tool-calling priors. Isolating those behaviors into explicit data
//! avoids splitting core runtime execution across ad-hoc provider branches.

use crate::context::reasoning::ProviderFamily;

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
            "tool-result-notice" | "tool_result_notice" => Ok(Self::ToolResultNotice),
            "tool-choice-none" | "tool_choice_none" => Ok(Self::ToolChoiceNone),
            "prose-user-notice" | "prose_user_notice" => Ok(Self::ProseUserNotice),
            _ => Err("expected `tool-result-notice`, `tool-choice-none`, or `prose-user-notice`"),
        }
    }

    /// Canonical kebab-case identifier (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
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

/// Declarative per-model-family execution contract (`#62` / `#55`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelDialect {
    pub family_id: &'static str,
    pub provider_family: ProviderFamily,
    pub reasoning_wire_mode: ReasoningWireMode,
    /// True when introducing a `user` turn causes server-side Jinja templates to fold prior
    /// assistant `reasoning_content`, breaking the KV prefix at Turn 0's end.
    pub user_msg_folds_prior_reasoning: bool,
    pub convergence_policy: ConvergencePolicy,
    pub tool_call_prior: ToolCallPrior,
    pub require_sticky_session_affinity: bool,
    pub omit_temperature_when_thinking: bool,
    pub system_role_name: &'static str,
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
            reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning_content"),
            user_msg_folds_prior_reasoning: false,
            convergence_policy: ConvergencePolicy::ToolChoiceNone,
            tool_call_prior: ToolCallPrior::NativeParallel,
            require_sticky_session_affinity: true,
            omit_temperature_when_thinking: false,
            system_role_name: "system",
        }
    }

    /// Resolves the canonical [`ModelDialect`] from an arbitrary provider model identifier (`O(|model_id|)`).
    #[must_use]
    pub fn resolve_for_model(model_id: &str) -> Self {
        let lower = model_id.to_ascii_lowercase();
        if lower.contains("nemotron") {
            Self {
                family_id: "nemotron",
                provider_family: ProviderFamily::OpenAiCompatible,
                reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning_content"),
                user_msg_folds_prior_reasoning: true,
                convergence_policy: ConvergencePolicy::ToolResultNotice,
                tool_call_prior: ToolCallPrior::SerialPrior,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: false,
                system_role_name: "system",
            }
        } else if lower.contains("deepseek") {
            Self {
                family_id: "deepseek",
                provider_family: ProviderFamily::OpenAiCompatible,
                reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning_content"),
                user_msg_folds_prior_reasoning: true,
                convergence_policy: ConvergencePolicy::ToolResultNotice,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: true,
                system_role_name: "system",
            }
        } else if lower.contains("qwen3") || lower.contains("qwq") {
            Self {
                family_id: "qwen3",
                provider_family: ProviderFamily::OpenAiCompatible,
                reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning"),
                user_msg_folds_prior_reasoning: true,
                convergence_policy: ConvergencePolicy::ToolResultNotice,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: false,
                system_role_name: "system",
            }
        } else if lower.contains("kimi") {
            Self {
                family_id: "kimi",
                provider_family: ProviderFamily::OpenAiCompatible,
                reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning_content"),
                user_msg_folds_prior_reasoning: false,
                convergence_policy: ConvergencePolicy::ToolChoiceNone,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: true,
                system_role_name: "system",
            }
        } else if lower.contains("claude") {
            Self {
                family_id: "claude",
                provider_family: ProviderFamily::Anthropic,
                reasoning_wire_mode: ReasoningWireMode::OpaqueSignature,
                user_msg_folds_prior_reasoning: false,
                convergence_policy: ConvergencePolicy::ToolChoiceNone,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: false,
                omit_temperature_when_thinking: true,
                system_role_name: "system",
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
                reasoning_wire_mode: ReasoningWireMode::None,
                user_msg_folds_prior_reasoning: false,
                convergence_policy: ConvergencePolicy::ToolChoiceNone,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: false,
                omit_temperature_when_thinking: true,
                system_role_name: "developer",
            }
        } else if lower.contains("gemini") {
            Self {
                family_id: "gemini",
                provider_family: ProviderFamily::Gemini,
                reasoning_wire_mode: ReasoningWireMode::OpaqueSignature,
                user_msg_folds_prior_reasoning: false,
                convergence_policy: ConvergencePolicy::ToolChoiceNone,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: false,
                omit_temperature_when_thinking: false,
                system_role_name: "system",
            }
        } else {
            Self::generic_openai()
        }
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
    fn resolves_expected_dialects_and_user_injection_safety() {
        let nem = ModelDialect::resolve_for_model(
            "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b",
        );
        assert_eq!(nem.family_id, "nemotron");
        assert!(!nem.is_mid_turn_user_injection_safe());
        assert_eq!(nem.convergence_policy, ConvergencePolicy::ToolResultNotice);
        assert_eq!(nem.tool_call_prior, ToolCallPrior::SerialPrior);
        assert_eq!(
            nem.reasoning_wire_mode,
            ReasoningWireMode::SeparateField("reasoning_content")
        );

        let qwen = ModelDialect::resolve_for_model("Qwen/Qwen3-32B");
        assert_eq!(qwen.family_id, "qwen3");
        assert_eq!(
            qwen.reasoning_wire_mode,
            ReasoningWireMode::SeparateField("reasoning")
        );
        assert!(!qwen.is_mid_turn_user_injection_safe());

        let claude = ModelDialect::resolve_for_model("claude-sonnet-4-6");
        assert_eq!(claude.family_id, "claude");
        assert_eq!(claude.provider_family, ProviderFamily::Anthropic);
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
            ConvergencePolicy::ToolResultNotice,
            ConvergencePolicy::ToolChoiceNone,
            ConvergencePolicy::ProseUserNotice,
        ] {
            assert_eq!(ConvergencePolicy::parse(p.as_str()), Ok(p));
        }
        assert!(ConvergencePolicy::parse("bogus").is_err());
    }
}
