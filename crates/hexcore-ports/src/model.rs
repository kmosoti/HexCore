#![forbid(unsafe_code)]

//! Driven model streaming port (`ModelStreamPort`) and Three-Zone stratified
//! prompt contract (`#29`, `#62`).
//!
//! Zero HTTP client, TLS, async executor, or provider wire structs cross this
//! module boundary.

pub use hexcore_kernel::context::{
    ConvergencePolicy, ModelDialect, ReasoningWireMode, VendorTuningClass,
};

/// Function-tool declaration passed in the deterministic Zone 1 tool prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// Raw JSON Schema object string for `function.parameters`.
    pub parameters_json: String,
}

/// Completed assistant tool call attached to a projected assistant message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallRecord {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Tool invocation enforcement mode for a single inference request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolChoiceMode {
    #[default]
    Auto,
    None,
}

/// Structured conversation turn projected from `SessionLedger` (`Single-Brain`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProjectedMessage {
    System(String),
    User(String),
    Assistant {
        content: String,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCallRecord>,
    },
    Tool {
        tool_call_id: String,
        name: String,
        content: String,
    },
}

/// Complete structured chat-completions view projected from Zones 1–3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredPromptView {
    pub tools: Vec<ToolSpec>,
    pub tool_choice: ToolChoiceMode,
    pub messages: Vec<ProjectedMessage>,
}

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
    /// Resolved model-family behavioral dialect governing reasoning & convergence.
    pub dialect: ModelDialect,
    /// Sticky provider cache affinity routing key (e.g., session `run_id`).
    pub session_affinity_key: Option<String>,
    /// Active open turn identifier (`None` when sealed/idle) used by adapter prefix checks.
    pub active_turn_id: Option<u64>,
    /// Byte offset inside `zone2_event_surface` that stays immutable across turn seals.
    pub sealed_zone2_bytes_len: usize,
    /// Structured tool-calling conversation view when operating in multi-turn tool mode.
    pub structured: Option<StructuredPromptView>,
}

impl StratifiedPrompt {
    /// Constructs a flat-text [`StratifiedPrompt`] with default dialect and no structured tools (`O(1)`).
    #[must_use]
    pub fn flat(
        zone1_immutable_prefix: Vec<u8>,
        zone2_event_surface: Vec<u8>,
        cache_breakpoint_id: u64,
        zone3_volatile_tail: Vec<u8>,
        max_output_tokens: u32,
        attempt_id: u64,
    ) -> Self {
        Self {
            zone1_immutable_prefix,
            zone2_event_surface,
            cache_breakpoint_id,
            zone3_volatile_tail,
            max_output_tokens,
            attempt_id,
            dialect: ModelDialect::generic_openai(),
            session_affinity_key: None,
            active_turn_id: None,
            sealed_zone2_bytes_len: 0,
            structured: None,
        }
    }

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
    /// Transport dispatch-anchored timing and framing telemetry emitted right before `Terminal`.
    StreamTiming {
        ttft_ns: u64,
        stream_ns: u64,
        sse_frames: u32,
        capacity_retries: u32,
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
        let prompt = StratifiedPrompt::flat(
            b"sys".to_vec(),
            b"turns".to_vec(),
            1,
            b"tail".to_vec(),
            1024,
            1,
        );
        assert_eq!(prompt.total_bytes(), 12);
    }
}
