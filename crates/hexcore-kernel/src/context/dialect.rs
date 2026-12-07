//! Model-family and serving-custody dialect specifications orthogonal to API transport.
//!
//! Deployed model endpoints vary across orthogonal behavioral axes:
//! Serving Custody × Weight Fidelity × Base Model Family (FP8/NVFP4/AWQ/GPTQ
//! quantization, function-calling SFT, grammar decoders, and chat templates).
//! Isolating those behaviors into pure Sans-I/O data keeps core runtime execution
//! unified without ad-hoc provider branches.

use core::ops::{BitAnd, BitOr};

use crate::context::reasoning::SignatureDomain;

/// Operational custody and template-control boundary behind a model endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServingCustody {
    /// Self-hosted or local inference engine where weights and chat templates are pinned.
    PinnedEngine { non_folding_template: bool },
    /// Third-party hosted open-weights API with vendor-managed parser/grammar shims.
    ManagedOpenWeights,
    /// First-party proprietary cloud API with opaque serving infrastructure.
    OpaqueVendorApi,
}

impl ServingCustody {
    /// Canonical lowercase identifier (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PinnedEngine { .. } => "pinned-engine",
            Self::ManagedOpenWeights => "managed-open-weights",
            Self::OpaqueVendorApi => "opaque-vendor-api",
        }
    }
}

/// Checkpoint precision or post-training specialization profile behind a model identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFidelity {
    /// Unmodified canonical or full-precision reference checkpoint weights.
    ReferencePrecision,
    /// Quantized or speculative/distilled checkpoint (`fp8`, `nvfp4`, `int4`, `awq`, `gptq`, `qat`, `qad`).
    CompressedOrDistilled,
    /// Vendor SFT/RL function-calling or tool-specialized checkpoint (`firefunction`, `tool-tuned`).
    ToolSpecializedSft,
    /// Opaque proprietary or undisclosed third-party weight stack.
    UndisclosedVendorStack,
}

impl WeightFidelity {
    /// Canonical lowercase identifier (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReferencePrecision => "reference-precision",
            Self::CompressedOrDistilled => "compressed-or-distilled",
            Self::ToolSpecializedSft => "tool-specialized-sft",
            Self::UndisclosedVendorStack => "undisclosed-vendor-stack",
        }
    }
}

/// Bitmask of stochastic model capabilities advertised by a [`ModelDescriptor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CapabilityMask(pub u8);

impl CapabilityMask {
    pub const DELIBERATION: Self = Self(1 << 0);
    pub const TOOL_PROPOSAL: Self = Self(1 << 1);
    pub const DECISION: Self = Self(1 << 2);
    pub const COMPRESSION: Self = Self(1 << 3);
    pub const EMBEDDING: Self = Self(1 << 4);
    pub const ALL_LANGUAGE: Self =
        Self(Self::DELIBERATION.0 | Self::TOOL_PROPOSAL.0 | Self::DECISION.0 | Self::COMPRESSION.0);

    /// Returns an empty capability mask (`O(1)`).
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Returns `true` when every bit in `required` is present in `self` (`O(1)`).
    #[must_use]
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    /// Combines two capability masks (`O(1)`).
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitOr for CapabilityMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for CapabilityMask {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

/// Full orthogonal model custody, fidelity, capability, and dialect descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelDescriptor {
    pub custody: ServingCustody,
    pub fidelity: WeightFidelity,
    pub capabilities: CapabilityMask,
    pub supports_logit_tool_subset: bool,
    pub dialect: ModelDialect,
}

impl ModelDescriptor {
    /// Resolves a [`ModelDescriptor`] from provider endpoint context and model identifier (`O(|provider| + |model_id|)`).
    #[must_use]
    pub fn resolve(provider: &str, model_id: &str) -> Self {
        let dialect = ModelDialect::resolve(provider, model_id);
        let lower = model_id.to_ascii_lowercase();
        let capabilities =
            if lower.contains("embed") || lower.contains("bge") || lower.contains("nomic-embed") {
                CapabilityMask::EMBEDDING
            } else {
                CapabilityMask::ALL_LANGUAGE
            };
        Self {
            custody: dialect.custody,
            fidelity: dialect.fidelity,
            capabilities,
            supports_logit_tool_subset: false,
            dialect,
        }
    }
}

impl Default for ModelDescriptor {
    fn default() -> Self {
        let dialect = ModelDialect::generic();
        Self {
            custody: dialect.custody,
            fidelity: dialect.fidelity,
            capabilities: CapabilityMask::ALL_LANGUAGE,
            supports_logit_tool_subset: false,
            dialect,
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

/// Declarative per-model-family and serving-custody execution contract (`#62` / `#55`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelDialect {
    pub family_id: &'static str,
    pub signature_domain: SignatureDomain,
    pub custody: ServingCustody,
    pub fidelity: WeightFidelity,
    pub reasoning_wire_mode: ReasoningWireMode,
    /// True when introducing a `user` turn causes server-side chat templates to fold prior
    /// assistant reasoning, breaking the KV prefix at Turn 0's end.
    /// Orthogonal to [`ServingCustody`].
    pub user_msg_folds_prior_reasoning: bool,
    pub convergence_policy: ConvergencePolicy,
    pub tool_call_prior: ToolCallPrior,
    pub require_sticky_session_affinity: bool,
    pub omit_temperature_when_thinking: bool,
    pub system_role_name: &'static str,
    /// False when a managed cloud parser/grammar shim still emits `tool_calls` despite `"tool_choice":"none"`.
    pub honors_tool_choice_none: bool,
    /// True when toggling `"tool_choice"` between `"auto"` and `"none"` mutates rendered prefix token 0.
    pub tool_choice_mutates_prefix: bool,
    /// True when omitting `tools` on the terminal synthesis turn cleanly suppresses tool emission.
    pub supports_toolless_synthesis_turn: bool,
}

impl ModelDialect {
    /// Returns whether inserting a mid-turn `user` role message preserves prior KV prefix stability (`O(1)`).
    #[must_use]
    pub const fn is_mid_turn_user_injection_safe(&self) -> bool {
        match self.custody {
            ServingCustody::PinnedEngine {
                non_folding_template: true,
            } => true,
            _ => !self.user_msg_folds_prior_reasoning,
        }
    }

    /// Fallback neutral dialect for unrecognized model identifiers (`O(1)`).
    #[must_use]
    pub const fn generic() -> Self {
        Self {
            family_id: "generic",
            signature_domain: SignatureDomain::None,
            custody: ServingCustody::ManagedOpenWeights,
            fidelity: WeightFidelity::UndisclosedVendorStack,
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

    /// Resolves [`ModelDialect`] across both serving context and model identifier (`O(|provider| + |model_id|)`).
    #[must_use]
    pub fn resolve(provider: &str, model_id: &str) -> Self {
        let prov = provider.to_ascii_lowercase();
        let lower = model_id.to_ascii_lowercase();
        let is_local = prov.contains("127.0.0.1")
            || prov.contains("localhost")
            || prov.contains("::1")
            || prov == "local"
            || prov.contains("vllm")
            || prov.contains("ollama")
            || prov.contains("llama.cpp")
            || prov.contains("mistral.rs");
        let is_fireworks = prov.contains("fireworks") || lower.contains("fireworks");
        let is_third_party_cloud = is_fireworks
            || prov.contains("together")
            || prov.contains("openrouter")
            || prov.contains("baseten")
            || prov.contains("deepinfra")
            || prov.contains("groq")
            || lower.contains("together");
        let is_proprietary = lower.contains("claude")
            || lower.contains("gemini")
            || lower.contains("gpt-5")
            || lower.starts_with("o1")
            || lower.starts_with("o3")
            || lower.starts_with("o4")
            || lower.contains("/o1")
            || lower.contains("/o3")
            || lower.contains("/o4");

        let custody = if is_proprietary {
            ServingCustody::OpaqueVendorApi
        } else if is_local {
            ServingCustody::PinnedEngine {
                non_folding_template: false,
            }
        } else {
            ServingCustody::ManagedOpenWeights
        };

        let fidelity = if is_proprietary {
            WeightFidelity::UndisclosedVendorStack
        } else if lower.contains("firefunction") || lower.contains("tool-tuned") {
            WeightFidelity::ToolSpecializedSft
        } else if lower.contains("lightning")
            || lower.contains("turbo")
            || lower.contains("nvfp4")
            || lower.contains("fp4")
            || lower.contains("fp8")
            || lower.contains("int4")
            || lower.contains("awq")
            || lower.contains("gptq")
            || lower.contains("qat")
            || lower.contains("qad")
            || lower.contains("gguf")
        {
            WeightFidelity::CompressedOrDistilled
        } else if is_local {
            WeightFidelity::ReferencePrecision
        } else {
            WeightFidelity::UndisclosedVendorStack
        };

        let is_pinned = matches!(custody, ServingCustody::PinnedEngine { .. });

        if lower.contains("nemotron") {
            let degraded_tool_choice =
                !is_pinned && (is_fireworks || fidelity == WeightFidelity::CompressedOrDistilled);
            Self {
                family_id: "nemotron",
                signature_domain: SignatureDomain::None,
                custody,
                fidelity,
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
                signature_domain: SignatureDomain::None,
                custody,
                fidelity,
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
                signature_domain: SignatureDomain::None,
                custody,
                fidelity,
                reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning_content"),
                user_msg_folds_prior_reasoning: true,
                convergence_policy: ConvergencePolicy::TwoStageEscalation,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: true,
                system_role_name: "system",
                honors_tool_choice_none: is_pinned || !is_third_party_cloud,
                tool_choice_mutates_prefix: true,
                supports_toolless_synthesis_turn: true,
            }
        } else if lower.contains("qwen3") || lower.contains("qwq") {
            Self {
                family_id: "qwen3",
                signature_domain: SignatureDomain::None,
                custody,
                fidelity,
                reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning"),
                user_msg_folds_prior_reasoning: true,
                convergence_policy: ConvergencePolicy::TwoStageEscalation,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: false,
                system_role_name: "system",
                honors_tool_choice_none: is_pinned || !is_third_party_cloud,
                tool_choice_mutates_prefix: true,
                supports_toolless_synthesis_turn: true,
            }
        } else if lower.contains("glm") {
            Self {
                family_id: "glm",
                signature_domain: SignatureDomain::None,
                custody,
                fidelity,
                reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning_content"),
                user_msg_folds_prior_reasoning: true,
                convergence_policy: ConvergencePolicy::TwoStageEscalation,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: false,
                system_role_name: "system",
                honors_tool_choice_none: is_pinned || !is_third_party_cloud,
                tool_choice_mutates_prefix: true,
                supports_toolless_synthesis_turn: true,
            }
        } else if lower.contains("gpt-oss") {
            Self {
                family_id: "gpt-oss",
                signature_domain: SignatureDomain::None,
                custody,
                fidelity,
                reasoning_wire_mode: ReasoningWireMode::SeparateField("reasoning_content"),
                user_msg_folds_prior_reasoning: true,
                convergence_policy: ConvergencePolicy::TwoStageEscalation,
                tool_call_prior: ToolCallPrior::NativeParallel,
                require_sticky_session_affinity: true,
                omit_temperature_when_thinking: false,
                system_role_name: "system",
                honors_tool_choice_none: is_pinned || !is_third_party_cloud,
                tool_choice_mutates_prefix: true,
                supports_toolless_synthesis_turn: true,
            }
        } else if lower.contains("kimi") {
            Self {
                family_id: "kimi",
                signature_domain: SignatureDomain::None,
                custody,
                fidelity,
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
                signature_domain: SignatureDomain::AnthropicSigned,
                custody: ServingCustody::OpaqueVendorApi,
                fidelity: WeightFidelity::UndisclosedVendorStack,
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
                family_id: "reasoning-api",
                signature_domain: SignatureDomain::None,
                custody: ServingCustody::OpaqueVendorApi,
                fidelity: WeightFidelity::UndisclosedVendorStack,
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
                signature_domain: SignatureDomain::GeminiThought,
                custody: ServingCustody::OpaqueVendorApi,
                fidelity: WeightFidelity::UndisclosedVendorStack,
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
            let mut fallback = Self::generic();
            fallback.custody = custody;
            fallback.fidelity = fidelity;
            fallback
        }
    }

    /// Conservative usable-input token budget (raw context window minus output and
    /// safety reserve) derived from the model identifier (`O(|model|)`).
    #[must_use]
    pub fn default_usable_input_tokens(model: &str) -> u64 {
        let lower = model.to_ascii_lowercase();
        if lower.contains("deepseek-v4")
            || lower.contains("glm-5")
            || lower.contains("kimi-k3")
            || lower.contains("minimax-m3p1")
            || lower.contains("ember-1")
            || lower.contains("inkling")
        {
            983_040
        } else if lower.contains("minimax-m3") || lower.contains("hy4") {
            458_752
        } else if lower.contains("gpt-oss-120b") {
            114_688
        } else {
            229_376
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
        Self::generic()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_expected_dialects_and_orthogonal_custody_fidelity() {
        let nem_fw = ModelDialect::resolve(
            "https://api.fireworks.ai/inference/v1",
            "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b",
        );
        assert_eq!(nem_fw.family_id, "nemotron");
        assert_eq!(nem_fw.custody, ServingCustody::ManagedOpenWeights);
        assert_eq!(nem_fw.fidelity, WeightFidelity::CompressedOrDistilled);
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
        assert_eq!(
            nem_local.custody,
            ServingCustody::PinnedEngine {
                non_folding_template: false
            }
        );
        assert_eq!(nem_local.fidelity, WeightFidelity::ReferencePrecision);
        assert!(nem_local.honors_tool_choice_none);
        assert!(nem_local.tool_choice_mutates_prefix);
        assert!(!nem_local.is_mid_turn_user_injection_safe());

        // Local quantized checkpoint on PinnedEngine must NOT be misclassified as degraded cloud tool decoder.
        let nem_local_nvfp4 = ModelDialect::resolve(
            "http://127.0.0.1:8000/v1",
            "nvidia/NVIDIA-Nemotron-3.5-30B-A3B-NVFP4",
        );
        assert_eq!(
            nem_local_nvfp4.custody,
            ServingCustody::PinnedEngine {
                non_folding_template: false
            }
        );
        assert_eq!(
            nem_local_nvfp4.fidelity,
            WeightFidelity::CompressedOrDistilled
        );
        assert!(nem_local_nvfp4.honors_tool_choice_none);
        assert!(nem_local_nvfp4.user_msg_folds_prior_reasoning);

        // Orthogonal non_folding_template vs user_msg_folds_prior_reasoning.
        let mut custom_local = nem_local_nvfp4;
        custom_local.custody = ServingCustody::PinnedEngine {
            non_folding_template: true,
        };
        assert!(custom_local.user_msg_folds_prior_reasoning);
        assert!(custom_local.is_mid_turn_user_injection_safe());

        let firefn =
            ModelDialect::resolve("fireworks", "accounts/fireworks/models/firefunction-v2");
        assert_eq!(firefn.family_id, "firefunction");
        assert_eq!(firefn.custody, ServingCustody::ManagedOpenWeights);
        assert_eq!(firefn.fidelity, WeightFidelity::ToolSpecializedSft);

        let turbo = ModelDialect::resolve("together", "meta-llama/Llama-3.3-70B-Instruct-Turbo");
        assert_eq!(turbo.custody, ServingCustody::ManagedOpenWeights);
        assert_eq!(turbo.fidelity, WeightFidelity::CompressedOrDistilled);

        let kimi_or = ModelDialect::resolve("openrouter", "moonshotai/kimi-k2");
        assert_eq!(kimi_or.family_id, "kimi");
        assert_eq!(kimi_or.custody, ServingCustody::ManagedOpenWeights);
        assert_eq!(kimi_or.fidelity, WeightFidelity::UndisclosedVendorStack);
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
        assert_eq!(claude.signature_domain, SignatureDomain::AnthropicSigned);
        assert_eq!(claude.custody, ServingCustody::OpaqueVendorApi);
        assert_eq!(claude.fidelity, WeightFidelity::UndisclosedVendorStack);
        assert!(claude.is_mid_turn_user_injection_safe());

        let gpt5 = ModelDialect::resolve_for_model("gpt-5-codex");
        assert_eq!(gpt5.system_role_name, "developer");
        assert_eq!(gpt5.custody, ServingCustody::OpaqueVendorApi);
        assert_eq!(gpt5.fidelity, WeightFidelity::UndisclosedVendorStack);
        assert!(gpt5.is_mid_turn_user_injection_safe());

        let o3 = ModelDialect::resolve_for_model("o3-mini");
        assert_eq!(o3.custody, ServingCustody::OpaqueVendorApi);
        assert_eq!(o3.fidelity, WeightFidelity::UndisclosedVendorStack);

        let gem = ModelDialect::resolve_for_model("gemini-2.5-pro");
        assert_eq!(gem.signature_domain, SignatureDomain::GeminiThought);
        assert_eq!(gem.custody, ServingCustody::OpaqueVendorApi);
        assert_eq!(gem.fidelity, WeightFidelity::UndisclosedVendorStack);
        assert_eq!(gem.reasoning_wire_mode, ReasoningWireMode::OpaqueSignature);

        let desc = ModelDescriptor::resolve("http://127.0.0.1:8000/v1", "Qwen/Qwen3-32B-AWQ");
        assert!(
            desc.capabilities
                .contains(CapabilityMask::DELIBERATION | CapabilityMask::TOOL_PROPOSAL)
        );
        assert!(!desc.capabilities.contains(CapabilityMask::EMBEDDING));
        assert!(!desc.supports_logit_tool_subset);
        assert_eq!(desc.fidelity, WeightFidelity::CompressedOrDistilled);

        let emb = ModelDescriptor::resolve("local", "BAAI/bge-large-en-v1.5");
        assert_eq!(emb.capabilities, CapabilityMask::EMBEDDING);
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

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn kani_capability_mask_lattice_laws() {
        let a = CapabilityMask(kani::any());
        let b = CapabilityMask(kani::any());
        let union = a.union(b);
        assert!(union.contains(a));
        assert!(union.contains(b));
        assert_eq!(a | b, union);
        let inter = a & b;
        assert!(a.contains(inter));
        assert!(b.contains(inter));
    }
}
