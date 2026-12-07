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
    fn generic_dialect_and_pinned_non_folding_safety() {
        let mut d = ModelDialect::generic();
        assert!(d.is_mid_turn_user_injection_safe());

        d.user_msg_folds_prior_reasoning = true;
        d.custody = ServingCustody::ManagedOpenWeights;
        assert!(!d.is_mid_turn_user_injection_safe());

        d.custody = ServingCustody::PinnedEngine {
            non_folding_template: false,
        };
        assert!(!d.is_mid_turn_user_injection_safe());

        d.custody = ServingCustody::PinnedEngine {
            non_folding_template: true,
        };
        assert!(d.is_mid_turn_user_injection_safe());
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
