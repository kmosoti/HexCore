#![forbid(unsafe_code)]

//! Driven stochastic model ports (`DeliberativeStreamPort`, `StructuredDecisionPort`,
//! `SpanCompressionPort`, `EmbeddingPort`), their object-safe `Dyn*Port` views,
//! and Three-Zone stratified prompt contract (`#29`, `#62`).
//!
//! Zero HTTP client, TLS, async executor, or provider wire structs cross this
//! module boundary.

use core::fmt;

pub use hexcore_kernel::context::{
    CapabilityMask, ConvergencePolicy, ModelDescriptor, ModelDialect, ReasoningWireMode,
    ServingCustody, SignatureDomain, WeightFidelity,
};
use hexcore_kernel::json::Json;
pub use hexcore_kernel::telemetry::TokenBreakdown;

pub use crate::compaction::{CompactionRequest, DynCompressionPort, SpanCompressionPort};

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

/// Legacy tool invocation enforcement mode retained for structured view compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolChoiceMode {
    #[default]
    Auto,
    None,
}

/// Grammar-level tool emission constraint for a single model inference request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolGrammarMode<'a> {
    #[default]
    Auto,
    None,
    Required,
    AllowedSubset(&'a [&'a str]),
}

impl From<ToolChoiceMode> for ToolGrammarMode<'static> {
    fn from(mode: ToolChoiceMode) -> Self {
        match mode {
            ToolChoiceMode::Auto => Self::Auto,
            ToolChoiceMode::None => Self::None,
        }
    }
}

/// Explicit sampling controls forwarded to a stochastic capability port.
///
/// Fixed-point units keep policies `Eq`-comparable and free of floating-point NaN edge cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SamplingPolicy {
    /// Temperature in thousandths (`1_000` = `1.0`, `0` = greedy).
    pub temperature_milli: Option<u16>,
    /// Nucleus sampling probability in basis points (`10_000` = `1.0`).
    pub top_p_bps: Option<u16>,
    /// Optional deterministic RNG seed when supported by the serving engine.
    pub seed: Option<u64>,
}

impl SamplingPolicy {
    /// Greedy deterministic sampling preset (`temperature = 0.0`, `seed = 0`).
    #[must_use]
    pub const fn deterministic() -> Self {
        Self {
            temperature_milli: Some(0),
            top_p_bps: None,
            seed: Some(0),
        }
    }
}

/// Validated RFC 8259 JSON Schema object governing [`StructuredDecisionPort`] outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalJsonSchema {
    pub name: Box<str>,
    pub schema_json: Box<str>,
    pub strict: bool,
}

impl CanonicalJsonSchema {
    /// Parses and validates that `schema_json` is a well-formed RFC 8259 JSON object (`O(B)`).
    pub fn new(
        name: impl Into<Box<str>>,
        schema_json: impl Into<Box<str>>,
        strict: bool,
    ) -> Result<Self, ModelPortError> {
        let name = name.into();
        let schema_json = schema_json.into();
        let parsed = Json::parse(&schema_json).map_err(ModelPortError::InvalidSchema)?;
        if parsed.as_object().is_none() {
            return Err(ModelPortError::InvalidSchema(String::from(
                "JSON schema root must be an object",
            )));
        }
        Ok(Self {
            name,
            schema_json,
            strict,
        })
    }
}

/// Schema-validated JSON decision payload emitted by [`StructuredDecisionPort`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionOutcome {
    pub raw_json: Box<str>,
}

impl DecisionOutcome {
    /// Parses `raw_json` into a [`Json`] tree (`O(|raw_json|)`).
    pub fn parse_json(&self) -> Result<Json, String> {
        Json::parse(&self.raw_json)
    }
}

/// Transport dispatch-anchored timing and framing telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DispatchTiming {
    pub ttft_ns: u64,
    pub stream_ns: u64,
    pub sse_frames: u32,
    pub capacity_retries: u32,
}

/// Uniform audited receipt returned by every stochastic model capability port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StochasticReceipt<T> {
    pub output: T,
    pub usage: TokenBreakdown,
    pub timing: DispatchTiming,
    pub cache_hit_bytes: usize,
    pub model_fingerprint: Box<str>,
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
            dialect: ModelDialect::generic(),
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

/// Normalized dual-channel stream event emitted by [`DeliberativeStreamPort`] and [`ModelStreamPort`].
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
    /// Transport dispatch-anchored timing and framing telemetry emitted right before terminal sealing.
    StreamTiming {
        ttft_ns: u64,
        stream_ns: u64,
        sse_frames: u32,
        capacity_retries: u32,
    },
    /// Terminal event closing a deliberative attempt stream with an audited [`StochasticReceipt`].
    TurnSealed(StochasticReceipt<StopReason>),
    /// Legacy terminal event closing an attempt stream.
    Terminal(StopReason),
}

/// Explicit boundary errors emitted by fallible stochastic model capability ports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelPortError {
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
    /// Endpoint does not advertise the requested [`CapabilityMask`] role.
    UnsupportedCapability(&'static str),
    /// Supplied JSON Schema or structured output failed validation.
    InvalidSchema(String),
    /// Caller-allocated embedding slab length did not match `inputs.len() * dimensions`.
    EmbeddingSlabLengthMismatch { expected: usize, provided: usize },
}

impl fmt::Display for ModelPortError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl From<!> for ModelPortError {
    fn from(never: !) -> Self {
        match never {}
    }
}

/// Backwards-compatibility alias for [`ModelPortError`].
pub type ModelStreamError = ModelPortError;

/// Base metadata trait implemented by every stochastic model capability adapter.
pub trait StochasticModelPort {
    /// Returns the orthogonal custody, fidelity, capability, and dialect descriptor (`O(1)`).
    fn descriptor(&self) -> &ModelDescriptor;

    /// Returns a stable fingerprint identifying the serving model and endpoint (`O(1)`).
    fn model_fingerprint(&self) -> &str;
}

/// Driven port streaming multi-turn deliberative reasoning, visible text, and tool proposals.
pub trait DeliberativeStreamPort: StochasticModelPort {
    type Err;
    type Stream: Iterator<Item = Result<ModelStreamDelta, Self::Err>>;

    /// Starts streaming normalized inference deltas for `prompt` under `tool_grammar` and `sampling`.
    fn stream_turn(
        &mut self,
        prompt: &StratifiedPrompt,
        tool_grammar: ToolGrammarMode<'_>,
        sampling: SamplingPolicy,
    ) -> Result<Self::Stream, Self::Err>;
}

/// Boxed iterator of normalized stream deltas for object-safe [`DynDeliberativePort`].
pub type BoxedModelDeltaStream = Box<dyn Iterator<Item = Result<ModelStreamDelta, ModelPortError>>>;

/// Object-safe view over [`DeliberativeStreamPort`] normalized to [`ModelPortError`].
pub trait DynDeliberativePort: StochasticModelPort {
    /// Starts streaming normalized inference deltas via a boxed iterator.
    fn stream_turn_dyn(
        &mut self,
        prompt: &StratifiedPrompt,
        tool_grammar: ToolGrammarMode<'_>,
        sampling: SamplingPolicy,
    ) -> Result<BoxedModelDeltaStream, ModelPortError>;
}

impl<T> DynDeliberativePort for T
where
    T: DeliberativeStreamPort,
    T::Err: Into<ModelPortError>,
    T::Stream: 'static,
{
    fn stream_turn_dyn(
        &mut self,
        prompt: &StratifiedPrompt,
        tool_grammar: ToolGrammarMode<'_>,
        sampling: SamplingPolicy,
    ) -> Result<BoxedModelDeltaStream, ModelPortError> {
        let stream = self
            .stream_turn(prompt, tool_grammar, sampling)
            .map_err(Into::into)?;
        Ok(Box::new(stream.map(|item| item.map_err(Into::into))))
    }
}

/// Driven port emitting schema-validated structured JSON decisions.
pub trait StructuredDecisionPort: StochasticModelPort {
    type Err;

    /// Executes a structured decision constrained to `schema`.
    fn decide(
        &mut self,
        prompt: &StratifiedPrompt,
        schema: &CanonicalJsonSchema,
        sampling: SamplingPolicy,
    ) -> Result<StochasticReceipt<DecisionOutcome>, Self::Err>;
}

/// Object-safe view over [`StructuredDecisionPort`] normalized to [`ModelPortError`].
pub trait DynDecisionPort: StochasticModelPort {
    /// Executes a structured decision normalized to [`ModelPortError`].
    fn decide_dyn(
        &mut self,
        prompt: &StratifiedPrompt,
        schema: &CanonicalJsonSchema,
        sampling: SamplingPolicy,
    ) -> Result<StochasticReceipt<DecisionOutcome>, ModelPortError>;
}

impl<T> DynDecisionPort for T
where
    T: StructuredDecisionPort,
    T::Err: Into<ModelPortError>,
{
    fn decide_dyn(
        &mut self,
        prompt: &StratifiedPrompt,
        schema: &CanonicalJsonSchema,
        sampling: SamplingPolicy,
    ) -> Result<StochasticReceipt<DecisionOutcome>, ModelPortError> {
        self.decide(prompt, schema, sampling).map_err(Into::into)
    }
}

/// Driven port generating fixed-dimension embeddings into a caller-allocated `f32` slab.
pub trait EmbeddingPort: StochasticModelPort {
    type Err;

    /// Embedding vector dimensionality produced per input text (`O(1)`).
    fn dimensions(&self) -> usize;

    /// Encodes `inputs` row-major into `out_slab` (`len == inputs.len() * dimensions()`),
    /// returning the embedding dimension inside a [`StochasticReceipt`].
    fn embed(
        &mut self,
        inputs: &[&str],
        out_slab: &mut [f32],
    ) -> Result<StochasticReceipt<usize>, Self::Err>;
}

/// Object-safe view over [`EmbeddingPort`] normalized to [`ModelPortError`].
pub trait DynEmbeddingPort: StochasticModelPort {
    /// Embedding vector dimensionality produced per input text (`O(1)`).
    fn dimensions_dyn(&self) -> usize;

    /// Encodes `inputs` row-major into `out_slab` normalized to [`ModelPortError`].
    fn embed_dyn(
        &mut self,
        inputs: &[&str],
        out_slab: &mut [f32],
    ) -> Result<StochasticReceipt<usize>, ModelPortError>;
}

impl<T> DynEmbeddingPort for T
where
    T: EmbeddingPort,
    T::Err: Into<ModelPortError>,
{
    fn dimensions_dyn(&self) -> usize {
        self.dimensions()
    }

    fn embed_dyn(
        &mut self,
        inputs: &[&str],
        out_slab: &mut [f32],
    ) -> Result<StochasticReceipt<usize>, ModelPortError> {
        self.embed(inputs, out_slab).map_err(Into::into)
    }
}

/// Legacy driven port streaming normalized dual-channel inference deltas from a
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

    struct InfallibleRouterStub {
        desc: ModelDescriptor,
    }

    impl StochasticModelPort for InfallibleRouterStub {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.desc
        }

        fn model_fingerprint(&self) -> &str {
            "stub-never"
        }
    }

    impl DeliberativeStreamPort for InfallibleRouterStub {
        type Err = !;
        type Stream = core::iter::Once<Result<ModelStreamDelta, !>>;

        fn stream_turn(
            &mut self,
            _prompt: &StratifiedPrompt,
            _tool_grammar: ToolGrammarMode<'_>,
            _sampling: SamplingPolicy,
        ) -> Result<Self::Stream, Self::Err> {
            Ok(core::iter::once(Ok(ModelStreamDelta::TurnSealed(
                StochasticReceipt {
                    output: StopReason::EndTurn,
                    usage: TokenBreakdown::default(),
                    timing: DispatchTiming::default(),
                    cache_hit_bytes: 0,
                    model_fingerprint: Box::from("stub-never"),
                },
            ))))
        }
    }

    impl EmbeddingPort for InfallibleRouterStub {
        type Err = !;

        fn dimensions(&self) -> usize {
            4
        }

        fn embed(
            &mut self,
            inputs: &[&str],
            out_slab: &mut [f32],
        ) -> Result<StochasticReceipt<usize>, Self::Err> {
            for (row, _) in inputs.iter().enumerate() {
                out_slab[row * 4] = 1.0;
            }
            Ok(StochasticReceipt {
                output: 4,
                usage: TokenBreakdown::default(),
                timing: DispatchTiming::default(),
                cache_hit_bytes: 0,
                model_fingerprint: Box::from("stub-never"),
            })
        }
    }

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

    #[test]
    fn blanket_dyn_views_unify_never_error_and_schema_validation() {
        let mut stub = InfallibleRouterStub {
            desc: ModelDescriptor::default(),
        };
        let dyn_delib: &mut dyn DynDeliberativePort = &mut stub;
        let prompt = StratifiedPrompt::flat(b"s".to_vec(), b"u".to_vec(), 0, vec![], 64, 1);
        let items: Vec<_> = dyn_delib
            .stream_turn_dyn(
                &prompt,
                ToolGrammarMode::AllowedSubset(&["read"]),
                SamplingPolicy::deterministic(),
            )
            .expect("stream")
            .collect::<Result<Vec<_>, _>>()
            .expect("items");
        assert!(matches!(items[0], ModelStreamDelta::TurnSealed(_)));

        let dyn_emb: &mut dyn DynEmbeddingPort = &mut stub;
        let mut slab = vec![0.0f32; 8];
        let receipt = dyn_emb
            .embed_dyn(&["alpha", "beta"], &mut slab)
            .expect("embed");
        assert_eq!(receipt.output, 4);
        assert_eq!(slab[0], 1.0);
        assert_eq!(slab[4], 1.0);

        assert!(CanonicalJsonSchema::new("bad", "[]", true).is_err());
        assert!(
            CanonicalJsonSchema::new("ok", r#"{"type":"object","properties":{}}"#, true).is_ok()
        );
    }
}
