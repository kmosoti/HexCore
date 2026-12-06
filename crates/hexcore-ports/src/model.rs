#![forbid(unsafe_code)]

//! Driven model streaming port (`ModelStreamPort`) and Three-Zone stratified
//! prompt contract (`#29`).
//!
//! Zero HTTP client, TLS, async executor, or provider wire structs cross this
//! module boundary.

/// Stateless Three-Zone stratified inference request projected from the
/// `SessionEvent` ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StratifiedPrompt {
    /// Zone 1: Immutable system identity, sandbox posture, `<= 32 KiB` rules,
    /// deterministically sorted core tools, and deferred MCP namespace digests.
    pub zone1_immutable_prefix: Vec<u8>,
    /// Zone 2: Append-only committed turns, `<= 1,500`-token previews,
    /// and verbatim intra-turn `reasoning_content` prior to turn seal.
    pub zone2_event_surface: Vec<u8>,
    /// Explicit provider prompt-cache breakpoint identifier between Zone 2 and Zone 3.
    pub cache_breakpoint_id: u64,
    /// Zone 3: Volatile knowledge-graph edges, cwd/permission deltas,
    /// steering feedback, and remaining token-headroom telemetry.
    pub zone3_volatile_tail: Vec<u8>,
    /// Upper bound on generated completion tokens.
    pub max_output_tokens: u32,
    /// Monotonic attempt sequence identifier for audit correlation.
    pub attempt_id: u64,
}

impl StratifiedPrompt {
    /// Total serialized byte length across all three zones.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.zone1_immutable_prefix.len()
            + self.zone2_event_surface.len()
            + self.zone3_volatile_tail.len()
    }
}

/// Terminal stop reason emitted at the end of a model inference stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    UserAborted,
    Fault(String),
}

/// Normalized dual-channel stream event emitted by [`ModelStreamPort`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelStreamDelta {
    /// Model reasoning trace delta routed to intra-turn passback buffers.
    ReasoningDelta(String),
    /// User-visible assistant output delta.
    VisibleTextDelta(String),
    /// Incremental structured tool-call invocation fragment.
    ToolCallFragment {
        index: u16,
        call_id: String,
        tool_name: String,
        json_args_fragment: String,
    },
    /// Provider-anchored token accounting and cache-hit telemetry.
    UsageTelemetry {
        input_tokens: u64,
        cached_input_tokens: u64,
        output_tokens: u64,
        reasoning_tokens: u64,
        pressure_tokens: u64,
    },
    /// Terminal event closing the attempt stream.
    Terminal(StopReason),
}

/// Explicit boundary errors emitted by fallible [`ModelStreamPort`] adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelStreamError {
    /// Upstream rate limit (`429`) with suggested backoff in milliseconds.
    RateLimited { retry_after_ms: u64 },
    /// Mid-stream transport disconnect preserving emitted prefix length.
    StreamDisconnected { partial_visible_bytes: usize },
    /// Invalid SSE frame or corrupted wire payload.
    MalformedProtocolFrame(String),
    /// Caller mutated or reordered previously committed Zone 1 or Zone 2 bytes.
    PrefixCacheMutationViolation {
        zone: &'static str,
        expected_len: usize,
        mismatch_offset: usize,
    },
    /// Adapter detected a raw credential outside the L7 egress boundary.
    CredentialBoundaryViolation(String),
    /// Upstream HTTP status fault.
    ProviderFault { status: u16, message: String },
}

/// Driven port streaming normalized dual-channel inference deltas from a
/// [`StratifiedPrompt`].
pub trait ModelStreamPort {
    type Err;
    type Stream: Iterator<Item = Result<ModelStreamDelta, Self::Err>>;

    /// Starts streaming normalized inference deltas for `prompt`.
    fn stream(&mut self, prompt: &StratifiedPrompt) -> Result<Self::Stream, Self::Err>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stratified_prompt_sums_all_three_zones() {
        let prompt = StratifiedPrompt {
            zone1_immutable_prefix: b"sys".to_vec(),
            zone2_event_surface: b"turns".to_vec(),
            cache_breakpoint_id: 1,
            zone3_volatile_tail: b"tail".to_vec(),
            max_output_tokens: 1024,
            attempt_id: 1,
        };
        assert_eq!(prompt.total_bytes(), 12);
    }
}
