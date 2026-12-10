//! Outer runtime model catalog: maps provider/model identifiers to pure kernel
//! [`ModelDialect`], [`ModelDescriptor`], usable input token windows, and
//! [`PricingSchedule`] defaults.
//!
//! Keeping vendor and SKU lookup tables in `hexcore-runtime` (rather than
//! `hexcore-kernel` or `hexcore-ports`) preserves strict hexagonal purity.
//!
//! Time complexity: `O(|provider| + |model_id|)` per lookup. Space complexity: `O(|provider| + |model_id|)`.

use hexcore_kernel::context::{
    CapabilityMask, ConvergencePolicy, ModelDescriptor, ModelDialect, ReasoningWireMode,
    ServingCustody, SignatureDomain, ToolCallPrior, WeightFidelity,
};

use crate::pricing::PricingSchedule;

/// Resolves a [`ModelDialect`] from provider endpoint context and model identifier.
#[must_use]
pub fn resolve_model_dialect(provider: &str, model_id: &str) -> ModelDialect {
    let prov = provider.to_ascii_lowercase();
    let lower = model_id.to_ascii_lowercase();

    let is_local_engine = prov.contains("local")
        || prov.contains("127.0.0.1")
        || prov.contains("localhost")
        || prov.contains("vllm")
        || prov.contains("ollama")
        || prov.contains("llama.cpp")
        || prov.contains("mistral.rs")
        || prov.contains("mistralrs")
        || prov.contains("10.77.")
        || prov.contains("://10.")
        || prov.contains("://192.168.")
        || prov.contains("://100.")
        || prov.contains(".ts.net")
        || prov.contains("g15");

    let is_fireworks = prov.contains("fireworks") || lower.contains("fireworks");
    let is_third_party_cloud = is_fireworks
        || prov.contains("together")
        || prov.contains("openrouter")
        || prov.contains("baseten")
        || prov.contains("deepinfra")
        || prov.contains("groq");

    let is_proprietary_first_party = lower.contains("claude")
        || lower.contains("gemini")
        || lower.contains("gpt-5")
        || lower.contains("o1")
        || lower.contains("o3")
        || lower.contains("o4");

    let custody = if is_local_engine {
        ServingCustody::PinnedEngine {
            non_folding_template: false,
        }
    } else if is_third_party_cloud {
        ServingCustody::ManagedOpenWeights
    } else if is_proprietary_first_party {
        ServingCustody::OpaqueVendorApi
    } else {
        ServingCustody::ManagedOpenWeights
    };

    let is_compressed = lower.contains("lightning")
        || lower.contains("fp4")
        || lower.contains("fp8")
        || lower.contains("int4")
        || lower.contains("int8")
        || lower.contains("gguf")
        || lower.contains("uqff")
        || lower.contains("q4_")
        || lower.contains("q8_")
        || lower.contains("distill")
        || lower.contains("-mini")
        || lower.contains("-flash")
        || lower.contains("-turbo");

    let fidelity = if is_compressed {
        WeightFidelity::CompressedOrDistilled
    } else if is_local_engine {
        WeightFidelity::ReferencePrecision
    } else {
        WeightFidelity::UndisclosedVendorStack
    };

    let is_pinned = matches!(custody, ServingCustody::PinnedEngine { .. });

    if lower.contains("nemotron") {
        let degraded_tool_choice =
            !is_pinned && (is_fireworks || fidelity == WeightFidelity::CompressedOrDistilled);
        ModelDialect {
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
        ModelDialect {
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
        ModelDialect {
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
        let is_non_thinking = lower.contains("instruct") || lower.contains("barb-qwen3");
        ModelDialect {
            family_id: "qwen3",
            signature_domain: SignatureDomain::None,
            custody,
            fidelity,
            reasoning_wire_mode: if is_non_thinking {
                ReasoningWireMode::None
            } else {
                ReasoningWireMode::SeparateField("reasoning")
            },
            user_msg_folds_prior_reasoning: !is_non_thinking,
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
        ModelDialect {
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
        ModelDialect {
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
        ModelDialect {
            family_id: "kimi",
            signature_domain: SignatureDomain::None,
            custody,
            fidelity,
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
    } else if lower.contains("claude") {
        ModelDialect {
            family_id: "claude",
            signature_domain: SignatureDomain::OpaqueDomain(1),
            custody,
            fidelity,
            reasoning_wire_mode: ReasoningWireMode::SeparateField("thinking"),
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
        || lower.contains("o1")
        || lower.contains("o3")
        || lower.contains("o4")
    {
        ModelDialect {
            family_id: "openai-reasoning",
            signature_domain: SignatureDomain::None,
            custody,
            fidelity,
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
        ModelDialect {
            family_id: "gemini",
            signature_domain: SignatureDomain::OpaqueDomain(2),
            custody,
            fidelity,
            reasoning_wire_mode: ReasoningWireMode::SeparateField("thought"),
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
        let mut fallback = ModelDialect::generic();
        fallback.custody = custody;
        fallback.fidelity = fidelity;
        fallback
    }
}

/// Resolves a [`ModelDescriptor`] from provider endpoint context and model identifier.
#[must_use]
pub fn resolve_model_descriptor(provider: &str, model_id: &str) -> ModelDescriptor {
    let dialect = resolve_model_dialect(provider, model_id);
    let lower = model_id.to_ascii_lowercase();
    let capabilities =
        if lower.contains("embed") || lower.contains("bge") || lower.contains("nomic-embed") {
            CapabilityMask::EMBEDDING
        } else {
            CapabilityMask::ALL_LANGUAGE
        };
    ModelDescriptor {
        custody: dialect.custody,
        fidelity: dialect.fidelity,
        capabilities,
        supports_logit_tool_subset: false,
        dialect,
    }
}

/// Conservative usable-input token budget (raw context window minus output and
/// safety reserve) derived from the model identifier (`O(|model_id|)`).
#[must_use]
pub fn default_usable_input_tokens(model_id: &str) -> u64 {
    let lower = model_id.to_ascii_lowercase();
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

/// Returns the default nano-USD token pricing schedule for known serverless SKUs,
/// defaulting to [`PricingSchedule::zero`] for unknown or local models (`O(|model_id|)`).
#[must_use]
pub fn default_pricing_for_model(model_id: &str) -> PricingSchedule {
    let lower = model_id.to_ascii_lowercase();
    if lower.contains("nemotron-lightning-3p5") {
        PricingSchedule {
            input_nusd_per_token: 50,
            cached_input_nusd_per_token: 10,
            output_nusd_per_token: 200,
        }
    } else if lower.contains("nemotron-3-ultra") {
        PricingSchedule {
            input_nusd_per_token: 600,
            cached_input_nusd_per_token: 120,
            output_nusd_per_token: 2_400,
        }
    } else if lower.contains("glm-5p3-flash") && lower.contains("flex") {
        PricingSchedule {
            input_nusd_per_token: 75,
            cached_input_nusd_per_token: 15,
            output_nusd_per_token: 250,
        }
    } else if lower.contains("glm-5p3-flash") {
        PricingSchedule {
            input_nusd_per_token: 150,
            cached_input_nusd_per_token: 30,
            output_nusd_per_token: 500,
        }
    } else if lower.contains("deepseek-v4p1-flash") && lower.contains("flex") {
        PricingSchedule {
            input_nusd_per_token: 150,
            cached_input_nusd_per_token: 3,
            output_nusd_per_token: 600,
        }
    } else if lower.contains("deepseek-v4p1-flash") {
        PricingSchedule {
            input_nusd_per_token: 300,
            cached_input_nusd_per_token: 6,
            output_nusd_per_token: 1_200,
        }
    } else {
        PricingSchedule::zero()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_dialects_windows_and_pricing_in_runtime_catalog() {
        let nem = resolve_model_dialect(
            "https://api.fireworks.ai/inference/v1",
            "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b",
        );
        assert_eq!(nem.family_id, "nemotron");
        assert_eq!(nem.custody, ServingCustody::ManagedOpenWeights);
        assert_eq!(nem.fidelity, WeightFidelity::CompressedOrDistilled);
        assert!(!nem.honors_tool_choice_none);

        let ds =
            resolve_model_dialect("fireworks", "accounts/fireworks/models/deepseek-v4p1-flash");
        assert_eq!(ds.family_id, "deepseek");
        assert_eq!(
            default_usable_input_tokens("accounts/fireworks/models/deepseek-v4p1-flash"),
            983_040
        );
        assert_eq!(
            default_pricing_for_model("accounts/fireworks/models/deepseek-v4p1-flash")
                .cached_input_nusd_per_token,
            6
        );
        assert_eq!(
            default_pricing_for_model("accounts/fireworks/routers/deepseek-v4p1-flash-1017-flex")
                .input_nusd_per_token,
            150
        );
        assert_eq!(
            default_usable_input_tokens("accounts/fireworks/models/gpt-oss-120b"),
            114_688
        );
        assert_eq!(
            resolve_model_descriptor("local", "BAAI/bge-large-en-v1.5").capabilities,
            CapabilityMask::EMBEDDING
        );
    }

    #[test]
    fn resolves_direct_link_lan_qwen3_instruct_as_pinned_non_thinking() {
        let dialect =
            resolve_model_dialect("http://10.77.0.2:8080/v1", "qwen3-4b-instruct-2507-q4k");
        assert_eq!(dialect.family_id, "qwen3");
        assert_eq!(
            dialect.custody,
            ServingCustody::PinnedEngine {
                non_folding_template: false
            }
        );
        assert_eq!(dialect.reasoning_wire_mode, ReasoningWireMode::None);
        assert!(!dialect.user_msg_folds_prior_reasoning);
        assert!(dialect.honors_tool_choice_none);

        let barb = resolve_model_dialect("g15-01", "barb-qwen3-4b");
        assert_eq!(
            barb.custody,
            ServingCustody::PinnedEngine {
                non_folding_template: false
            }
        );
        assert_eq!(barb.reasoning_wire_mode, ReasoningWireMode::None);
        assert!(!barb.user_msg_folds_prior_reasoning);

        let thinking = resolve_model_dialect("http://100.64.0.5:8080/v1", "Qwen/Qwen3-32B-AWQ");
        assert_eq!(
            thinking.custody,
            ServingCustody::PinnedEngine {
                non_folding_template: false
            }
        );
        assert_eq!(
            thinking.reasoning_wire_mode,
            ReasoningWireMode::SeparateField("reasoning")
        );
        assert!(thinking.user_msg_folds_prior_reasoning);
    }
}
