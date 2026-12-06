//! Pure Sans-I/O token accounting and orthogonal model-vs-harness inefficiency
//! classification.
//!
//! All arithmetic uses saturating integer operations with no clocks, I/O, or
//! floating-point math so verification runs identically inside `#![no_std]`
//! kernels and WASM guests.

use alloc::vec::Vec;

/// Default threshold for flagging `LongReasoningNoProgress` when reasoning
/// tokens exceed productive visible output or tool calls (`tokens`).
pub const DEFAULT_LONG_REASONING_THRESHOLD: u64 = 1_500;

/// Default queue wait threshold (`1 ms` in nanoseconds) for flagging
/// `ChannelBackpressure` on non-blocking bounded telemetry channels.
pub const DEFAULT_CHANNEL_BACKPRESSURE_NS: u64 = 1_000_000;

/// Token breakdown enforcing additive conservation laws across input and
/// output streams (`O(1)` time and space).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TokenBreakdown {
    pub billed_input: u64,
    pub cached_read: u64,
    pub uncached_input: u64,
    pub billed_output: u64,
    pub reasoning_tokens: u64,
    pub visible_output_tokens: u64,
}

impl TokenBreakdown {
    /// Constructs a conserved [`TokenBreakdown`] directly from provider usage
    /// counters, clamping sub-components to their respective billed totals (`O(1)`).
    #[must_use]
    pub const fn from_provider_usage(
        billed_input: u64,
        raw_cached_read: u64,
        billed_output: u64,
        raw_reasoning_tokens: u64,
    ) -> Self {
        let cached_read = if raw_cached_read > billed_input {
            billed_input
        } else {
            raw_cached_read
        };
        let uncached_input = billed_input.saturating_sub(cached_read);
        let reasoning_tokens = if raw_reasoning_tokens > billed_output {
            billed_output
        } else {
            raw_reasoning_tokens
        };
        let visible_output_tokens = billed_output.saturating_sub(reasoning_tokens);
        Self {
            billed_input,
            cached_read,
            uncached_input,
            billed_output,
            reasoning_tokens,
            visible_output_tokens,
        }
    }

    /// Returns `true` iff both input and output conservation identities hold (`O(1)`).
    #[must_use]
    pub const fn is_conserved(&self) -> bool {
        self.cached_read.saturating_add(self.uncached_input) == self.billed_input
            && self
                .reasoning_tokens
                .saturating_add(self.visible_output_tokens)
                == self.billed_output
    }

    /// Accumulates `delta` into `self` with saturating addition (`O(1)`).
    pub fn accum_assign(&mut self, delta: &Self) {
        self.billed_input = self.billed_input.saturating_add(delta.billed_input);
        self.cached_read = self.cached_read.saturating_add(delta.cached_read);
        self.uncached_input = self.uncached_input.saturating_add(delta.uncached_input);
        self.billed_output = self.billed_output.saturating_add(delta.billed_output);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(delta.reasoning_tokens);
        self.visible_output_tokens = self
            .visible_output_tokens
            .saturating_add(delta.visible_output_tokens);
    }

    /// Computes saturating delta from an earlier snapshot `prior` (`O(1)`).
    #[must_use]
    pub const fn delta_since(&self, prior: &Self) -> Self {
        Self {
            billed_input: self.billed_input.saturating_sub(prior.billed_input),
            cached_read: self.cached_read.saturating_sub(prior.cached_read),
            uncached_input: self.uncached_input.saturating_sub(prior.uncached_input),
            billed_output: self.billed_output.saturating_sub(prior.billed_output),
            reasoning_tokens: self.reasoning_tokens.saturating_sub(prior.reasoning_tokens),
            visible_output_tokens: self
                .visible_output_tokens
                .saturating_sub(prior.visible_output_tokens),
        }
    }

    /// Total billed tokens (`billed_input + billed_output`, saturating) (`O(1)`).
    #[must_use]
    pub const fn total_billed(&self) -> u64 {
        self.billed_input.saturating_add(self.billed_output)
    }

    /// Prompt KV-cache hit rate in basis points `[0, 10_000]` (`O(1)`).
    #[must_use]
    pub const fn cache_hit_bps(&self) -> u16 {
        ratio_bps(self.cached_read, self.billed_input)
    }

    /// Reasoning share of completion tokens in basis points `[0, 10_000]` (`O(1)`).
    #[must_use]
    pub const fn reasoning_share_bps(&self) -> u16 {
        ratio_bps(self.reasoning_tokens, self.billed_output)
    }
}

const fn ratio_bps(part: u64, whole: u64) -> u16 {
    if whole == 0 {
        return 0;
    }
    let scaled = (part as u128).saturating_mul(10_000) / (whole as u128);
    if scaled > 10_000 {
        10_000
    } else {
        scaled as u16
    }
}

/// Model-attributed inefficiency signatures observed on a turn or session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelInefficiencyClass {
    LongReasoningNoProgress,
    RepeatedToolSignature,
    ZeroVisibleOutputTurn,
    ContextBloatRedundantReads,
    NonCompliantCitation,
}

impl ModelInefficiencyClass {
    /// Canonical lowercase snake_case label for telemetry attributes (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LongReasoningNoProgress => "long_reasoning_no_progress",
            Self::RepeatedToolSignature => "repeated_tool_signature",
            Self::ZeroVisibleOutputTurn => "zero_visible_output_turn",
            Self::ContextBloatRedundantReads => "context_bloat_redundant_reads",
            Self::NonCompliantCitation => "non_compliant_citation",
        }
    }
}

/// Harness/runtime-attributed invariant violations or transport bottlenecks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HarnessInefficiencyClass {
    PrefixCacheBreak,
    IntraTurnReasoningDropped,
    ChannelBackpressure,
    SpindleCustodyError,
    SchemaValidationFailure,
    PolicyGateDenial,
    SandboxTimeout,
    VendorToolChoiceIgnored,
}

impl HarnessInefficiencyClass {
    /// Canonical lowercase snake_case label for telemetry attributes (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PrefixCacheBreak => "prefix_cache_break",
            Self::IntraTurnReasoningDropped => "intra_turn_reasoning_dropped",
            Self::ChannelBackpressure => "channel_backpressure",
            Self::SpindleCustodyError => "spindle_custody_error",
            Self::SchemaValidationFailure => "schema_validation_failure",
            Self::PolicyGateDenial => "policy_gate_denial",
            Self::SandboxTimeout => "sandbox_timeout",
            Self::VendorToolChoiceIgnored => "vendor_tool_choice_ignored",
        }
    }
}

/// Pure input record describing one turn's observables for orthogonal
/// model-vs-harness classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnClassificationInput {
    pub turn_index: u32,
    pub tokens: TokenBreakdown,
    pub prior_cached_read: u64,
    pub visible_output_chars: usize,
    pub tool_calls_emitted: u32,
    pub repeated_tool_signature_count: u32,
    pub redundant_read_count: u32,
    pub citation_failure: bool,
    pub prefix_digest_changed: bool,
    pub prior_reasoning_present: bool,
    pub reasoning_preserved_in_payload: bool,
    pub queue_wait_ns: u64,
    pub custody_error: bool,
    pub schema_validation_failed: bool,
    pub policy_denied_count: u32,
    pub timed_out: bool,
    pub tool_choice_none_requested: bool,
    pub long_reasoning_threshold: u64,
    pub backpressure_threshold_ns: u64,
}

impl Default for TurnClassificationInput {
    fn default() -> Self {
        Self {
            turn_index: 0,
            tokens: TokenBreakdown::default(),
            prior_cached_read: 0,
            visible_output_chars: 0,
            tool_calls_emitted: 0,
            repeated_tool_signature_count: 0,
            redundant_read_count: 0,
            citation_failure: false,
            prefix_digest_changed: false,
            prior_reasoning_present: false,
            reasoning_preserved_in_payload: true,
            queue_wait_ns: 0,
            custody_error: false,
            schema_validation_failed: false,
            policy_denied_count: 0,
            timed_out: false,
            tool_choice_none_requested: false,
            long_reasoning_threshold: DEFAULT_LONG_REASONING_THRESHOLD,
            backpressure_threshold_ns: DEFAULT_CHANNEL_BACKPRESSURE_NS,
        }
    }
}

/// Classifies orthogonal model-class and harness-class inefficiencies from
/// pure turn observations (`O(1)` time and `O(1)` bounded space).
#[must_use]
pub fn classify_turn_inefficiencies(
    input: &TurnClassificationInput,
) -> (Vec<ModelInefficiencyClass>, Vec<HarnessInefficiencyClass>) {
    let mut model = Vec::new();
    let mut harness = Vec::new();

    if input.visible_output_chars == 0 && input.tool_calls_emitted == 0 {
        model.push(ModelInefficiencyClass::ZeroVisibleOutputTurn);
    }
    if input.tokens.reasoning_tokens >= input.long_reasoning_threshold
        && input.tool_calls_emitted == 0
        && input.visible_output_chars < 64
    {
        model.push(ModelInefficiencyClass::LongReasoningNoProgress);
    }
    if input.repeated_tool_signature_count > 0 {
        model.push(ModelInefficiencyClass::RepeatedToolSignature);
    }
    if input.redundant_read_count > 0 {
        model.push(ModelInefficiencyClass::ContextBloatRedundantReads);
    }
    if input.citation_failure {
        model.push(ModelInefficiencyClass::NonCompliantCitation);
    }

    if input.prefix_digest_changed
        || (input.turn_index > 0
            && input.prior_cached_read > 0
            && input.tokens.cached_read < input.prior_cached_read)
    {
        harness.push(HarnessInefficiencyClass::PrefixCacheBreak);
    }
    if input.prior_reasoning_present && !input.reasoning_preserved_in_payload {
        harness.push(HarnessInefficiencyClass::IntraTurnReasoningDropped);
    }
    if input.queue_wait_ns > input.backpressure_threshold_ns {
        harness.push(HarnessInefficiencyClass::ChannelBackpressure);
    }
    if input.custody_error {
        harness.push(HarnessInefficiencyClass::SpindleCustodyError);
    }
    if input.schema_validation_failed {
        harness.push(HarnessInefficiencyClass::SchemaValidationFailure);
    }
    if input.policy_denied_count > 0 {
        harness.push(HarnessInefficiencyClass::PolicyGateDenial);
    }
    if input.timed_out {
        harness.push(HarnessInefficiencyClass::SandboxTimeout);
    }
    if input.tool_choice_none_requested && input.tool_calls_emitted > 0 {
        harness.push(HarnessInefficiencyClass::VendorToolChoiceIgnored);
    }

    (model, harness)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn token_breakdown_enforces_conservation_and_clamps_overflows() {
        let normal = TokenBreakdown::from_provider_usage(1_000, 800, 500, 350);
        assert!(normal.is_conserved());
        assert_eq!(normal.uncached_input, 200);
        assert_eq!(normal.visible_output_tokens, 150);
        assert_eq!(normal.total_billed(), 1_500);
        assert_eq!(normal.cache_hit_bps(), 8_000);
        assert_eq!(normal.reasoning_share_bps(), 7_000);

        let clamped = TokenBreakdown::from_provider_usage(100, 250, 40, 99);
        assert!(clamped.is_conserved());
        assert_eq!(clamped.cached_read, 100);
        assert_eq!(clamped.uncached_input, 0);
        assert_eq!(clamped.reasoning_tokens, 40);
        assert_eq!(clamped.visible_output_tokens, 0);
    }

    #[test]
    fn token_breakdown_zero_totals_avoid_division_by_zero() {
        let zero = TokenBreakdown::default();
        assert!(zero.is_conserved());
        assert_eq!(zero.cache_hit_bps(), 0);
        assert_eq!(zero.reasoning_share_bps(), 0);
    }

    #[test]
    fn token_breakdown_accum_and_delta_preserve_conservation() {
        let a = TokenBreakdown::from_provider_usage(400, 300, 200, 120);
        let b = TokenBreakdown::from_provider_usage(600, 500, 100, 40);
        let mut total = a;
        total.accum_assign(&b);
        assert!(total.is_conserved());
        assert_eq!(total.billed_input, 1_000);
        assert_eq!(total.cached_read, 800);
        assert_eq!(total.billed_output, 300);
        assert_eq!(total.reasoning_tokens, 160);
        let delta = total.delta_since(&a);
        assert_eq!(delta, b);
    }

    #[test]
    fn classifiers_separate_model_and_harness_inefficiencies_orthogonally() {
        let input = TurnClassificationInput {
            turn_index: 2,
            tokens: TokenBreakdown::from_provider_usage(2_000, 200, 1_900, 1_890),
            prior_cached_read: 1_500,
            visible_output_chars: 0,
            tool_calls_emitted: 0,
            repeated_tool_signature_count: 1,
            redundant_read_count: 2,
            citation_failure: true,
            prefix_digest_changed: false,
            prior_reasoning_present: true,
            reasoning_preserved_in_payload: false,
            queue_wait_ns: 2_000_000,
            custody_error: true,
            schema_validation_failed: true,
            policy_denied_count: 1,
            timed_out: true,
            tool_choice_none_requested: true,
            ..TurnClassificationInput::default()
        };
        let (model, harness) = classify_turn_inefficiencies(&input);
        assert_eq!(
            model,
            vec![
                ModelInefficiencyClass::ZeroVisibleOutputTurn,
                ModelInefficiencyClass::LongReasoningNoProgress,
                ModelInefficiencyClass::RepeatedToolSignature,
                ModelInefficiencyClass::ContextBloatRedundantReads,
                ModelInefficiencyClass::NonCompliantCitation,
            ]
        );
        assert_eq!(
            harness,
            vec![
                HarnessInefficiencyClass::PrefixCacheBreak,
                HarnessInefficiencyClass::IntraTurnReasoningDropped,
                HarnessInefficiencyClass::ChannelBackpressure,
                HarnessInefficiencyClass::SpindleCustodyError,
                HarnessInefficiencyClass::SchemaValidationFailure,
                HarnessInefficiencyClass::PolicyGateDenial,
                HarnessInefficiencyClass::SandboxTimeout,
            ]
        );

        let vendor_drift = classify_turn_inefficiencies(&TurnClassificationInput {
            turn_index: 9,
            tool_calls_emitted: 1,
            tool_choice_none_requested: true,
            visible_output_chars: 10,
            ..TurnClassificationInput::default()
        });
        assert!(
            vendor_drift
                .1
                .contains(&HarnessInefficiencyClass::VendorToolChoiceIgnored)
        );
    }
}
