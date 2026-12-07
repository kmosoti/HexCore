#![forbid(unsafe_code)]

//! Stateful, zero-quota protocol fake LLM adapter (`#29`).
//!
//! Runs completely offline with zero network sockets and zero live LLM spend,
//! exercising:
//! - Unified `!` (`DeterministicFakeSeam`) and fallible (`FakeLlmAdapter`) seams
//!   across `DeliberativeStreamPort`, `StructuredDecisionPort`, `SpanCompressionPort`,
//!   and `EmbeddingPort`
//! - Byte-exact Zone 1 and Zone 2 prefix-cache mutation assertions
//! - UTF-8-safe chunked SSE frame splitting across `reasoning_content`,
//!   visible text, and multi-tool arguments
//! - Configurable `pressure_tokens` compaction watermark trajectories
//! - Programmable `429`, mid-stream disconnect, and malformed JSON tool faults

use std::collections::VecDeque;

use hexcore_kernel::context::DerivedTurnEntry;
use hexcore_ports::compaction::{CompactionNode, CompactionRequest, SpanCompressionPort};
use hexcore_ports::json::Json;
use hexcore_ports::model::{
    CanonicalJsonSchema, CapabilityMask, DecisionOutcome, DeliberativeStreamPort, DispatchTiming,
    EmbeddingPort, ModelDescriptor, ModelDialect, ModelPortError, ModelStreamDelta,
    ModelStreamError, ModelStreamPort, SamplingPolicy, ServingCustody, StochasticModelPort,
    StochasticReceipt, StopReason, StratifiedPrompt, StructuredDecisionPort, TokenBreakdown,
    ToolGrammarMode, WeightFidelity,
};
use hexcore_ports::seam::CapabilitySeam;

/// Scripted tool invocation emitted during a fake turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FakeToolCall {
    pub call_id: String,
    pub tool_name: String,
    pub args_json: String,
}

/// Programmable fault injected on a scripted turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FaultSchedule {
    /// Rejects stream startup with HTTP 429 backoff metadata.
    RateLimit429 { retry_after_ms: u64 },
    /// Emits `after_deltas` valid chunks, then disconnects mid-stream.
    MidStreamDisconnect { after_deltas: usize },
    /// Emits an unparseable tool-argument fragment, then fails framing.
    MalformedToolJson {
        call_id: String,
        tool_name: String,
        broken_json: String,
    },
    /// Rejects stream startup with a provider HTTP fault.
    ProviderHttpFault { status: u16, message: String },
}

/// Deterministic scripted response for a single model inference call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FakeTurnScript {
    pub reasoning: Option<String>,
    pub visible: Option<String>,
    pub tool_calls: Vec<FakeToolCall>,
    /// Optional explicit `pressure_tokens` telemetry for compaction watermark tests.
    pub pressure_tokens_override: Option<u64>,
    pub stop_reason: StopReason,
    pub fault: Option<FaultSchedule>,
}

impl FakeTurnScript {
    /// Creates a minimal assistant text turn.
    #[must_use]
    pub fn text(visible: impl Into<String>) -> Self {
        Self {
            reasoning: None,
            visible: Some(visible.into()),
            tool_calls: Vec::new(),
            pressure_tokens_override: None,
            stop_reason: StopReason::EndTurn,
            fault: None,
        }
    }

    /// Creates a reasoning + tool-call turn.
    #[must_use]
    pub fn reasoning_with_tools(
        reasoning: impl Into<String>,
        visible: Option<String>,
        tool_calls: Vec<FakeToolCall>,
    ) -> Self {
        Self {
            reasoning: Some(reasoning.into()),
            visible,
            tool_calls,
            pressure_tokens_override: None,
            stop_reason: StopReason::ToolUse,
            fault: None,
        }
    }
}

/// Session-level prefix-cache and invocation counters recorded by [`FakeLlmAdapter`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FakeSessionStats {
    pub calls_total: u64,
    pub cache_hit_calls: u64,
    pub cache_mutation_failures: u64,
    pub last_cached_input_tokens: u64,
    pub last_pressure_tokens: u64,
}

fn default_fake_descriptor() -> ModelDescriptor {
    ModelDescriptor {
        custody: ServingCustody::PinnedEngine {
            non_folding_template: false,
        },
        fidelity: WeightFidelity::ReferencePrecision,
        capabilities: CapabilityMask(CapabilityMask::ALL_LANGUAGE.0 | CapabilityMask::EMBEDDING.0),
        supports_logit_tool_subset: false,
        dialect: ModelDialect::generic(),
    }
}

/// Infallible offline cassette seam exercising Rust `1.100.1` `type Err = !`.
///
/// Useful for pure deterministic replay and projection harnesses where stream
/// transport faults are absent by construction.
pub struct DeterministicFakeSeam {
    scripts: VecDeque<FakeTurnScript>,
    chunk_size_bytes: usize,
    descriptor: ModelDescriptor,
    fingerprint: Box<str>,
    embedding_dims: usize,
}

impl DeterministicFakeSeam {
    /// Constructs an infallible cassette seam with a fixed UTF-8 chunk size.
    #[must_use]
    pub fn new(scripts: impl IntoIterator<Item = FakeTurnScript>, chunk_size_bytes: usize) -> Self {
        Self {
            scripts: scripts.into_iter().collect(),
            chunk_size_bytes: chunk_size_bytes.max(1),
            descriptor: default_fake_descriptor(),
            fingerprint: Box::from("fake-deterministic-v1"),
            embedding_dims: 8,
        }
    }

    /// Overrides the [`ModelDescriptor`] advertised by this seam.
    #[must_use]
    pub fn with_descriptor(mut self, descriptor: ModelDescriptor) -> Self {
        self.descriptor = descriptor;
        self
    }

    /// Overrides the embedding dimensionality advertised by [`EmbeddingPort`].
    #[must_use]
    pub fn with_embedding_dims(mut self, dims: usize) -> Self {
        self.embedding_dims = dims.max(1);
        self
    }
}

impl CapabilitySeam<StratifiedPrompt> for DeterministicFakeSeam {
    type Ok = Vec<ModelStreamDelta>;
    type Err = !;

    fn invoke(&mut self, prompt: StratifiedPrompt) -> Result<Vec<ModelStreamDelta>, !> {
        let script = self
            .scripts
            .pop_front()
            .unwrap_or_else(|| FakeTurnScript::text(""));
        let items = build_chunked_deltas(
            &script,
            &prompt,
            0,
            0,
            self.chunk_size_bytes,
            false,
            &self.fingerprint,
        );
        Ok(items)
    }
}

impl StochasticModelPort for DeterministicFakeSeam {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn model_fingerprint(&self) -> &str {
        &self.fingerprint
    }
}

impl DeliberativeStreamPort for DeterministicFakeSeam {
    type Err = !;
    type Stream = FakeNeverStreamIter;

    fn stream_turn(
        &mut self,
        prompt: &StratifiedPrompt,
        _tool_grammar: ToolGrammarMode<'_>,
        _sampling: SamplingPolicy,
    ) -> Result<Self::Stream, !> {
        let script = self
            .scripts
            .pop_front()
            .unwrap_or_else(|| FakeTurnScript::text(""));
        let items = build_chunked_deltas(
            &script,
            prompt,
            0,
            0,
            self.chunk_size_bytes,
            true,
            &self.fingerprint,
        );
        Ok(FakeNeverStreamIter {
            items: items.into(),
        })
    }
}

impl StructuredDecisionPort for DeterministicFakeSeam {
    type Err = !;

    fn decide(
        &mut self,
        prompt: &StratifiedPrompt,
        _schema: &CanonicalJsonSchema,
        _sampling: SamplingPolicy,
    ) -> Result<StochasticReceipt<DecisionOutcome>, !> {
        let script = self
            .scripts
            .pop_front()
            .unwrap_or_else(|| FakeTurnScript::text("{}"));
        let raw_json = script.visible.unwrap_or_else(|| String::from("{}"));
        let input_tokens = estimate_tokens(prompt.total_bytes());
        let output_tokens = estimate_tokens(raw_json.len());
        Ok(StochasticReceipt {
            output: DecisionOutcome {
                raw_json: raw_json.into_boxed_str(),
            },
            usage: TokenBreakdown::from_provider_usage(input_tokens, 0, output_tokens, 0),
            timing: DispatchTiming {
                ttft_ns: 1_000,
                stream_ns: 1_500,
                sse_frames: 1,
                capacity_retries: 0,
            },
            cache_hit_bytes: 0,
            model_fingerprint: Box::from(self.model_fingerprint()),
        })
    }
}

impl SpanCompressionPort for DeterministicFakeSeam {
    type Err = !;

    fn compress_span(
        &mut self,
        req: CompactionRequest<'_>,
    ) -> Result<StochasticReceipt<CompactionNode>, !> {
        let script = self.scripts.pop_front();
        let node = build_compaction_node(req, script.as_ref().and_then(|s| s.visible.as_deref()));
        let output_tokens = node.summary_tokens_estimate;
        Ok(StochasticReceipt {
            output: node,
            usage: TokenBreakdown::from_provider_usage(
                (req.events_to_fold.len() as u64).saturating_mul(32),
                0,
                output_tokens,
                0,
            ),
            timing: DispatchTiming {
                ttft_ns: 1_000,
                stream_ns: 1_500,
                sse_frames: 1,
                capacity_retries: 0,
            },
            cache_hit_bytes: 0,
            model_fingerprint: Box::from(self.model_fingerprint()),
        })
    }
}

impl EmbeddingPort for DeterministicFakeSeam {
    type Err = !;

    fn dimensions(&self) -> usize {
        self.embedding_dims
    }

    fn embed(
        &mut self,
        inputs: &[&str],
        out_slab: &mut [f32],
    ) -> Result<StochasticReceipt<usize>, !> {
        fill_deterministic_embeddings(inputs, self.embedding_dims, out_slab);
        let input_tokens: u64 = inputs
            .iter()
            .map(|s| estimate_tokens(s.len()))
            .fold(0, u64::saturating_add);
        Ok(StochasticReceipt {
            output: self.embedding_dims,
            usage: TokenBreakdown::from_provider_usage(input_tokens, 0, 0, 0),
            timing: DispatchTiming {
                ttft_ns: 500,
                stream_ns: 1_000,
                sse_frames: 1,
                capacity_retries: 0,
            },
            cache_hit_bytes: 0,
            model_fingerprint: Box::from(self.model_fingerprint()),
        })
    }
}

/// Infallible streaming iterator yielding [`ModelStreamDelta`] items for [`DeterministicFakeSeam`].
pub struct FakeNeverStreamIter {
    items: VecDeque<ModelStreamDelta>,
}

impl Iterator for FakeNeverStreamIter {
    type Item = Result<ModelStreamDelta, !>;

    fn next(&mut self) -> Option<Self::Item> {
        self.items.pop_front().map(Ok)
    }
}

/// Stateful zero-quota protocol fake implementing [`DeliberativeStreamPort`],
/// [`StructuredDecisionPort`], [`SpanCompressionPort`], [`EmbeddingPort`],
/// [`ModelStreamPort`], and [`CapabilitySeam`].
///
/// Time complexity: `O(P + C)` per call (`P` = prompt bytes checked against the
/// recorded Zone 1/Zone 2 prefix, `C` = emitted SSE delta chunks).
/// Space complexity: `O(|Z_1| + |Z_2| + C)` for the retained prefix snapshot and queued chunks.
pub struct FakeLlmAdapter {
    scripts: VecDeque<FakeTurnScript>,
    chunk_size_bytes: usize,
    descriptor: ModelDescriptor,
    fingerprint: Box<str>,
    embedding_dims: usize,
    committed_zone1: Option<Vec<u8>>,
    committed_zone2: Vec<u8>,
    compaction_rollover_armed: bool,
    stats: FakeSessionStats,
    last_effective_grammar: Option<String>,
    last_zone1_tools_count: Option<usize>,
}

impl FakeLlmAdapter {
    /// Creates a stateful fake adapter with `chunk_size_bytes` SSE frame splitting.
    #[must_use]
    pub fn new(chunk_size_bytes: usize) -> Self {
        Self {
            scripts: VecDeque::new(),
            chunk_size_bytes: chunk_size_bytes.max(1),
            descriptor: default_fake_descriptor(),
            fingerprint: Box::from("fake-llm-v1"),
            embedding_dims: 8,
            committed_zone1: None,
            committed_zone2: Vec::new(),
            compaction_rollover_armed: false,
            stats: FakeSessionStats::default(),
            last_effective_grammar: None,
            last_zone1_tools_count: None,
        }
    }

    /// Overrides the [`ModelDescriptor`] advertised by this fake adapter.
    #[must_use]
    pub fn with_descriptor(mut self, descriptor: ModelDescriptor) -> Self {
        self.descriptor = descriptor;
        self
    }

    /// Overrides the model fingerprint emitted inside [`StochasticReceipt`]s.
    #[must_use]
    pub fn with_fingerprint(mut self, fingerprint: impl Into<Box<str>>) -> Self {
        self.fingerprint = fingerprint.into();
        self
    }

    /// Overrides the embedding dimensionality advertised by [`EmbeddingPort`].
    #[must_use]
    pub fn with_embedding_dims(mut self, dims: usize) -> Self {
        self.embedding_dims = dims.max(1);
        self
    }

    /// Returns the effective tool grammar recorded on the last `stream_turn` call.
    #[must_use]
    pub fn last_effective_grammar(&self) -> Option<&str> {
        self.last_effective_grammar.as_deref()
    }

    /// Returns the Zone 1 `tools.len()` seen on the last `stream_turn` call.
    #[must_use]
    pub fn last_zone1_tools_count(&self) -> Option<usize> {
        self.last_zone1_tools_count
    }

    /// Enqueues a scripted turn response.
    pub fn push_script(&mut self, script: FakeTurnScript) {
        self.scripts.push_back(script);
    }

    /// Authorizes one explicit Zone 2 compaction splice / rollover on the next call.
    pub fn allow_compaction_rollover(&mut self) {
        self.compaction_rollover_armed = true;
    }

    /// Resets session prefix snapshots while keeping queued scripts intact.
    pub fn reset_prefix_tracking(&mut self) {
        self.committed_zone1 = None;
        self.committed_zone2.clear();
        self.compaction_rollover_armed = false;
    }

    /// Returns accumulated session cache and pressure telemetry.
    #[must_use]
    pub fn stats(&self) -> &FakeSessionStats {
        &self.stats
    }

    /// Returns the number of unconsumed scripts remaining in the queue.
    #[must_use]
    pub fn remaining_scripts(&self) -> usize {
        self.scripts.len()
    }

    fn verify_and_update_prefix(
        &mut self,
        prompt: &StratifiedPrompt,
    ) -> Result<(u64, usize), ModelStreamError> {
        let Some(ref z1_expected) = self.committed_zone1 else {
            self.committed_zone1 = Some(prompt.zone1_immutable_prefix.clone());
            self.committed_zone2 = prompt.zone2_event_surface.clone();
            self.compaction_rollover_armed = false;
            return Ok((0, 0));
        };

        if let Some(offset) = first_mismatch(z1_expected, &prompt.zone1_immutable_prefix) {
            self.stats.cache_mutation_failures += 1;
            return Err(ModelStreamError::PrefixCacheMutationViolation {
                zone: "zone1_immutable_prefix",
                expected_len: z1_expected.len(),
                mismatch_offset: offset,
            });
        }

        if self.compaction_rollover_armed {
            self.committed_zone2 = prompt.zone2_event_surface.clone();
            self.compaction_rollover_armed = false;
            let cached_bytes = z1_expected.len();
            let z1_tokens = estimate_tokens(cached_bytes);
            self.stats.cache_hit_calls += 1;
            return Ok((z1_tokens, cached_bytes));
        }

        if let Some(offset) =
            first_prefix_mismatch(&self.committed_zone2, &prompt.zone2_event_surface)
        {
            self.stats.cache_mutation_failures += 1;
            return Err(ModelStreamError::PrefixCacheMutationViolation {
                zone: "zone2_event_surface",
                expected_len: self.committed_zone2.len(),
                mismatch_offset: offset,
            });
        }

        let cached_bytes = z1_expected.len() + self.committed_zone2.len();
        self.committed_zone2 = prompt.zone2_event_surface.clone();
        self.stats.cache_hit_calls += 1;
        Ok((estimate_tokens(cached_bytes), cached_bytes))
    }

    fn start_stream_inner(
        &mut self,
        prompt: &StratifiedPrompt,
        emit_turn_sealed: bool,
    ) -> Result<FakeStreamIter, ModelPortError> {
        self.stats.calls_total += 1;
        let (cached_input_tokens, cache_hit_bytes) = self.verify_and_update_prefix(prompt)?;

        let script = self.scripts.pop_front().ok_or_else(|| {
            ModelPortError::MalformedProtocolFrame("no fake turn script queued".into())
        })?;

        match &script.fault {
            Some(FaultSchedule::RateLimit429 { retry_after_ms }) => {
                return Err(ModelPortError::RateLimited {
                    retry_after_ms: *retry_after_ms,
                });
            }
            Some(FaultSchedule::ProviderHttpFault { status, message }) => {
                return Err(ModelPortError::ProviderFault {
                    status: *status,
                    message: message.clone(),
                });
            }
            _ => {}
        }

        let mut items = VecDeque::new();
        match script.fault {
            Some(FaultSchedule::MidStreamDisconnect { after_deltas }) => {
                let deltas = build_chunked_deltas(
                    &script,
                    prompt,
                    cached_input_tokens,
                    cache_hit_bytes,
                    self.chunk_size_bytes,
                    emit_turn_sealed,
                    &self.fingerprint,
                );
                let mut visible_bytes = 0usize;
                for delta in deltas.into_iter().take(after_deltas) {
                    if let ModelStreamDelta::VisibleTextDelta(ref txt) = delta {
                        visible_bytes += txt.len();
                    }
                    items.push_back(Ok(delta));
                }
                items.push_back(Err(ModelPortError::StreamDisconnected {
                    partial_visible_bytes: visible_bytes,
                }));
            }
            Some(FaultSchedule::MalformedToolJson {
                call_id,
                tool_name,
                broken_json,
            }) => {
                items.push_back(Ok(ModelStreamDelta::ToolCallFragment {
                    index: 0,
                    call_id,
                    tool_name,
                    json_args_fragment: broken_json,
                }));
                items.push_back(Err(ModelPortError::MalformedProtocolFrame(
                    "unterminated tool JSON object".into(),
                )));
            }
            Some(FaultSchedule::RateLimit429 { .. } | FaultSchedule::ProviderHttpFault { .. }) => {
                unreachable!("startup faults return before stream iteration");
            }
            None => {
                let deltas = build_chunked_deltas(
                    &script,
                    prompt,
                    cached_input_tokens,
                    cache_hit_bytes,
                    self.chunk_size_bytes,
                    emit_turn_sealed,
                    &self.fingerprint,
                );
                if let Some(ModelStreamDelta::UsageTelemetry {
                    pressure_tokens, ..
                }) = deltas
                    .iter()
                    .find(|d| matches!(d, ModelStreamDelta::UsageTelemetry { .. }))
                {
                    self.stats.last_pressure_tokens = *pressure_tokens;
                }
                self.stats.last_cached_input_tokens = cached_input_tokens;
                for delta in deltas {
                    items.push_back(Ok(delta));
                }
            }
        }

        Ok(FakeStreamIter { items })
    }
}

/// Streaming iterator yielding chunked [`ModelStreamDelta`] items or injected faults.
pub struct FakeStreamIter {
    items: VecDeque<Result<ModelStreamDelta, ModelStreamError>>,
}

impl Iterator for FakeStreamIter {
    type Item = Result<ModelStreamDelta, ModelStreamError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.items.pop_front()
    }
}

impl StochasticModelPort for FakeLlmAdapter {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn model_fingerprint(&self) -> &str {
        &self.fingerprint
    }
}

impl DeliberativeStreamPort for FakeLlmAdapter {
    type Err = ModelPortError;
    type Stream = FakeStreamIter;

    fn stream_turn(
        &mut self,
        prompt: &StratifiedPrompt,
        tool_grammar: ToolGrammarMode<'_>,
        _sampling: SamplingPolicy,
    ) -> Result<Self::Stream, Self::Err> {
        if !self
            .descriptor
            .capabilities
            .contains(CapabilityMask::DELIBERATION)
        {
            return Err(ModelPortError::UnsupportedCapability("deliberation"));
        }
        self.last_zone1_tools_count = prompt.structured.as_ref().map(|v| v.tools.len());
        self.last_effective_grammar = Some(match tool_grammar {
            ToolGrammarMode::Auto => String::from("auto"),
            ToolGrammarMode::None => String::from("none"),
            ToolGrammarMode::Required => String::from("required"),
            ToolGrammarMode::AllowedSubset(names) => {
                if self.descriptor.supports_logit_tool_subset {
                    format!("allowed_subset:[{}]", names.join(","))
                } else {
                    // Protect Zone 1 KV prefix: never mutate Zone 1 `tools` when logit subsetting is unavailable.
                    String::from("auto(zone1-preserved)")
                }
            }
        });
        self.start_stream_inner(prompt, true)
    }
}

impl StructuredDecisionPort for FakeLlmAdapter {
    type Err = ModelPortError;

    fn decide(
        &mut self,
        prompt: &StratifiedPrompt,
        schema: &CanonicalJsonSchema,
        _sampling: SamplingPolicy,
    ) -> Result<StochasticReceipt<DecisionOutcome>, Self::Err> {
        if !self
            .descriptor
            .capabilities
            .contains(CapabilityMask::DECISION)
        {
            return Err(ModelPortError::UnsupportedCapability("decision"));
        }
        Json::parse(&schema.schema_json).map_err(ModelPortError::InvalidSchema)?;
        self.stats.calls_total += 1;
        let (cached_input_tokens, cache_hit_bytes) = self.verify_and_update_prefix(prompt)?;

        let script = self.scripts.pop_front().ok_or_else(|| {
            ModelPortError::MalformedProtocolFrame("no fake decision script queued".into())
        })?;
        if let Some(fault) = &script.fault {
            return Err(fault_to_error(fault));
        }

        let raw_json = script.visible.unwrap_or_else(|| String::from("{}"));
        Json::parse(&raw_json).map_err(ModelPortError::InvalidSchema)?;
        let input_tokens = estimate_tokens(prompt.total_bytes());
        let output_tokens = estimate_tokens(raw_json.len());
        self.stats.last_cached_input_tokens = cached_input_tokens;

        Ok(StochasticReceipt {
            output: DecisionOutcome {
                raw_json: raw_json.into_boxed_str(),
            },
            usage: TokenBreakdown::from_provider_usage(
                input_tokens,
                cached_input_tokens,
                output_tokens,
                0,
            ),
            timing: DispatchTiming {
                ttft_ns: 1_000,
                stream_ns: 2_000,
                sse_frames: 1,
                capacity_retries: 0,
            },
            cache_hit_bytes,
            model_fingerprint: Box::from(self.model_fingerprint()),
        })
    }
}

impl SpanCompressionPort for FakeLlmAdapter {
    type Err = ModelPortError;

    fn compress_span(
        &mut self,
        req: CompactionRequest<'_>,
    ) -> Result<StochasticReceipt<CompactionNode>, Self::Err> {
        if !self
            .descriptor
            .capabilities
            .contains(CapabilityMask::COMPRESSION)
        {
            return Err(ModelPortError::UnsupportedCapability("compression"));
        }
        self.stats.calls_total += 1;
        let script = self.scripts.pop_front();
        if let Some(ref sc) = script
            && let Some(ref fault) = sc.fault
        {
            return Err(fault_to_error(fault));
        }

        let node = build_compaction_node(req, script.as_ref().and_then(|s| s.visible.as_deref()));
        let input_tokens = (req.events_to_fold.len() as u64).saturating_mul(32);
        let output_tokens = node.summary_tokens_estimate;
        Ok(StochasticReceipt {
            output: node,
            usage: TokenBreakdown::from_provider_usage(input_tokens, 0, output_tokens, 0),
            timing: DispatchTiming {
                ttft_ns: 1_000,
                stream_ns: 2_000,
                sse_frames: 1,
                capacity_retries: 0,
            },
            cache_hit_bytes: 0,
            model_fingerprint: Box::from(self.model_fingerprint()),
        })
    }
}

impl EmbeddingPort for FakeLlmAdapter {
    type Err = ModelPortError;

    fn dimensions(&self) -> usize {
        self.embedding_dims
    }

    fn embed(
        &mut self,
        inputs: &[&str],
        out_slab: &mut [f32],
    ) -> Result<StochasticReceipt<usize>, Self::Err> {
        if !self
            .descriptor
            .capabilities
            .contains(CapabilityMask::EMBEDDING)
        {
            return Err(ModelPortError::UnsupportedCapability("embedding"));
        }
        let expected = inputs.len().saturating_mul(self.embedding_dims);
        if out_slab.len() != expected {
            return Err(ModelPortError::EmbeddingSlabLengthMismatch {
                expected,
                provided: out_slab.len(),
            });
        }
        self.stats.calls_total += 1;
        fill_deterministic_embeddings(inputs, self.embedding_dims, out_slab);
        let input_tokens: u64 = inputs
            .iter()
            .map(|s| estimate_tokens(s.len()))
            .fold(0, u64::saturating_add);
        Ok(StochasticReceipt {
            output: self.embedding_dims,
            usage: TokenBreakdown::from_provider_usage(input_tokens, 0, 0, 0),
            timing: DispatchTiming {
                ttft_ns: 500,
                stream_ns: 1_000,
                sse_frames: 1,
                capacity_retries: 0,
            },
            cache_hit_bytes: 0,
            model_fingerprint: Box::from(self.model_fingerprint()),
        })
    }
}

impl ModelStreamPort for FakeLlmAdapter {
    type Err = ModelStreamError;
    type Stream = FakeStreamIter;

    fn stream(&mut self, prompt: &StratifiedPrompt) -> Result<Self::Stream, Self::Err> {
        self.start_stream_inner(prompt, false)
    }
}

impl CapabilitySeam<StratifiedPrompt> for FakeLlmAdapter {
    type Ok = Vec<ModelStreamDelta>;
    type Err = ModelStreamError;

    fn invoke(&mut self, prompt: StratifiedPrompt) -> Result<Self::Ok, Self::Err> {
        let stream = self.stream(&prompt)?;
        stream.collect()
    }
}

fn fault_to_error(fault: &FaultSchedule) -> ModelPortError {
    match fault {
        FaultSchedule::RateLimit429 { retry_after_ms } => ModelPortError::RateLimited {
            retry_after_ms: *retry_after_ms,
        },
        FaultSchedule::MidStreamDisconnect { after_deltas } => ModelPortError::StreamDisconnected {
            partial_visible_bytes: *after_deltas,
        },
        FaultSchedule::MalformedToolJson { broken_json, .. } => {
            ModelPortError::MalformedProtocolFrame(broken_json.clone())
        }
        FaultSchedule::ProviderHttpFault { status, message } => ModelPortError::ProviderFault {
            status: *status,
            message: message.clone(),
        },
    }
}

fn build_compaction_node(
    req: CompactionRequest<'_>,
    override_summary: Option<&str>,
) -> CompactionNode {
    let raw = if let Some(s) = override_summary {
        s.to_owned()
    } else {
        let prior = req.prior_summary.unwrap_or("none");
        let mut snippets = Vec::new();
        for entry in req.events_to_fold {
            match entry {
                DerivedTurnEntry::UserMessage { text, .. } => snippets.push(format!("U:{text}")),
                DerivedTurnEntry::AssistantStep { visible_text, .. }
                    if !visible_text.is_empty() =>
                {
                    snippets.push(format!("A:{visible_text}"))
                }
                DerivedTurnEntry::ToolResult { tool_name, .. } => {
                    snippets.push(format!("T:{tool_name}"))
                }
                _ => {}
            }
        }
        format!("prior={prior};folded=[{}]", snippets.join("|"))
    };
    let max_bytes = usize::try_from(req.target_max_tokens.saturating_mul(3)).unwrap_or(usize::MAX);
    let summary_utf8 = if raw.len() <= max_bytes {
        raw
    } else {
        let cut = raw.floor_char_boundary(max_bytes);
        raw[..cut].to_owned()
    };
    let summary_tokens_estimate = estimate_tokens(summary_utf8.len()).max(1);
    CompactionNode {
        epoch: req.epoch,
        covered_through_event: req.covered_through_event,
        covered_through_seq: req.covered_through_seq,
        summary_utf8,
        summary_tokens_estimate,
    }
}

fn fill_deterministic_embeddings(inputs: &[&str], dims: usize, out_slab: &mut [f32]) {
    for (row, text) in inputs.iter().enumerate() {
        let base = row.saturating_mul(dims);
        if base.saturating_add(dims) > out_slab.len() {
            break;
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in text.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for col in 0..dims {
            h ^= h >> 12;
            h ^= h << 25;
            h ^= h >> 27;
            let mixed = h.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let unit = ((mixed & 0xFFFF) as f32) / 32_768.0 - 1.0;
            out_slab[base + col] = unit;
        }
    }
}

fn build_chunked_deltas(
    script: &FakeTurnScript,
    prompt: &StratifiedPrompt,
    cached_input_tokens: u64,
    cache_hit_bytes: usize,
    chunk_size_bytes: usize,
    emit_turn_sealed: bool,
    fingerprint: &str,
) -> Vec<ModelStreamDelta> {
    let mut out = Vec::new();
    let mut reasoning_chars = 0usize;
    let mut output_chars = 0usize;

    if let Some(ref reasoning) = script.reasoning {
        reasoning_chars += reasoning.len();
        for chunk in split_utf8_chunks(reasoning, chunk_size_bytes) {
            out.push(ModelStreamDelta::ReasoningDelta(chunk));
        }
    }

    if let Some(ref visible) = script.visible {
        output_chars += visible.len();
        for chunk in split_utf8_chunks(visible, chunk_size_bytes) {
            out.push(ModelStreamDelta::VisibleTextDelta(chunk));
        }
    }

    for (idx, tc) in script.tool_calls.iter().enumerate() {
        output_chars += tc.args_json.len();
        for chunk in split_utf8_chunks(&tc.args_json, chunk_size_bytes) {
            out.push(ModelStreamDelta::ToolCallFragment {
                index: u16::try_from(idx).unwrap_or(u16::MAX),
                call_id: tc.call_id.clone(),
                tool_name: tc.tool_name.clone(),
                json_args_fragment: chunk,
            });
        }
    }

    let input_tokens = estimate_tokens(prompt.total_bytes());
    let output_tokens = estimate_tokens(output_chars);
    let reasoning_tokens = estimate_tokens(reasoning_chars);
    let pressure_tokens = script
        .pressure_tokens_override
        .unwrap_or(input_tokens + output_tokens + reasoning_tokens);

    out.push(ModelStreamDelta::UsageTelemetry {
        input_tokens,
        cached_input_tokens,
        output_tokens,
        reasoning_tokens,
        pressure_tokens,
    });
    let timing = DispatchTiming {
        ttft_ns: 1_000,
        stream_ns: 2_000,
        sse_frames: out.len() as u32,
        capacity_retries: 0,
    };
    out.push(ModelStreamDelta::StreamTiming {
        ttft_ns: timing.ttft_ns,
        stream_ns: timing.stream_ns,
        sse_frames: timing.sse_frames,
        capacity_retries: timing.capacity_retries,
    });
    if emit_turn_sealed {
        out.push(ModelStreamDelta::TurnSealed(StochasticReceipt {
            output: script.stop_reason.clone(),
            usage: TokenBreakdown::from_provider_usage(
                input_tokens,
                cached_input_tokens,
                output_tokens.saturating_add(reasoning_tokens),
                reasoning_tokens,
            ),
            timing,
            cache_hit_bytes,
            model_fingerprint: Box::from(fingerprint),
        }));
    } else {
        out.push(ModelStreamDelta::Terminal(script.stop_reason.clone()));
    }
    out
}

/// Splits `text` into valid UTF-8 chunks of at most `max_bytes` bytes.
#[must_use]
fn split_utf8_chunks(text: &str, max_bytes: usize) -> Vec<String> {
    let cap = max_bytes.max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < text.len() {
        let mut end = (start + cap).min(text.len());
        while end > start && !text.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            // Single UTF-8 scalar exceeds `cap`; advance to next boundary to guarantee progress.
            end = text[start..]
                .char_indices()
                .nth(1)
                .map_or(text.len(), |(offset, _)| start + offset);
        }
        chunks.push(text[start..end].to_owned());
        start = end;
    }
    chunks
}

fn first_mismatch(expected: &[u8], actual: &[u8]) -> Option<usize> {
    let min_len = expected.len().min(actual.len());
    for i in 0..min_len {
        if expected[i] != actual[i] {
            return Some(i);
        }
    }
    if expected.len() != actual.len() {
        Some(min_len)
    } else {
        None
    }
}

fn first_prefix_mismatch(expected_prefix: &[u8], actual: &[u8]) -> Option<usize> {
    if actual.len() < expected_prefix.len() {
        return first_mismatch(expected_prefix, actual);
    }
    for (i, (&exp, &act)) in expected_prefix.iter().zip(actual.iter()).enumerate() {
        if exp != act {
            return Some(i);
        }
    }
    None
}

const fn estimate_tokens(bytes: usize) -> u64 {
    bytes.div_ceil(4) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn prompt(z1: &[u8], z2: &[u8], z3: &[u8], attempt_id: u64) -> StratifiedPrompt {
        StratifiedPrompt::flat(z1.to_vec(), z2.to_vec(), 42, z3.to_vec(), 1024, attempt_id)
    }

    #[test]
    fn multi_turn_tool_loop_preserves_prefix_cache_and_chunked_utf8_in_under_50ms() {
        let started = Instant::now();
        let mut fake = FakeLlmAdapter::new(5);
        fake.push_script(FakeTurnScript::reasoning_with_tools(
            "Inspecting workspace layout — δ",
            Some("Checking Cargo.toml".into()),
            vec![FakeToolCall {
                call_id: "call_1".into(),
                tool_name: "read".into(),
                args_json: r#"{"path":"Cargo.toml"}"#.into(),
            }],
        ));
        fake.push_script(FakeTurnScript {
            reasoning: Some("Verified workspace members.".into()),
            visible: Some("Workspace looks clean.".into()),
            tool_calls: Vec::new(),
            pressure_tokens_override: Some(212_000),
            stop_reason: StopReason::EndTurn,
            fault: None,
        });

        let p1 = prompt(
            b"SYSTEM_V1|TOOLS:[read,edit]",
            b"TURN1:USER:check workspace",
            b"KG:empty",
            1,
        );
        let deltas1 = fake.invoke(p1).unwrap();
        let mut reassembled_args = String::new();
        let mut reassembled_reasoning = String::new();
        for d in &deltas1 {
            match d {
                ModelStreamDelta::ReasoningDelta(s) => reassembled_reasoning.push_str(s),
                ModelStreamDelta::ToolCallFragment {
                    json_args_fragment, ..
                } => reassembled_args.push_str(json_args_fragment),
                ModelStreamDelta::UsageTelemetry {
                    cached_input_tokens,
                    ..
                } => assert_eq!(*cached_input_tokens, 0),
                _ => {}
            }
        }
        assert_eq!(reassembled_reasoning, "Inspecting workspace layout — δ");
        assert_eq!(reassembled_args, r#"{"path":"Cargo.toml"}"#);

        // Turn 2 appends to Zone 2 and changes Zone 3 without mutating committed Zone 1/Zone 2.
        let p2 = prompt(
            b"SYSTEM_V1|TOOLS:[read,edit]",
            b"TURN1:USER:check workspace|TOOL_RESULT:ok",
            b"KG:edge_1;HEADROOM:60000",
            2,
        );
        let deltas2 = fake.invoke(p2).unwrap();
        let telemetry = deltas2
            .iter()
            .find_map(|d| match d {
                ModelStreamDelta::UsageTelemetry {
                    cached_input_tokens,
                    pressure_tokens,
                    ..
                } => Some((*cached_input_tokens, *pressure_tokens)),
                _ => None,
            })
            .unwrap();
        assert!(telemetry.0 > 0);
        assert_eq!(telemetry.1, 212_000);
        assert_eq!(fake.stats().cache_hit_calls, 1);
        assert_eq!(fake.remaining_scripts(), 0);
        assert!(started.elapsed().as_millis() < 50);
    }

    #[test]
    fn prefix_cache_mutation_triggers_explicit_assertion_failure() {
        let mut fake = FakeLlmAdapter::new(8);
        fake.push_script(FakeTurnScript::text("ok-1"));
        fake.push_script(FakeTurnScript::text("ok-2"));
        fake.push_script(FakeTurnScript::text("ok-3"));

        let p1 = prompt(b"SYSTEM_PREFIX_A", b"HIST_1|", b"tail-1", 1);
        assert!(fake.invoke(p1).is_ok());

        // Mutate one byte inside Zone 1 -> explicit failure.
        let p_bad_z1 = prompt(b"SYSTEM_PREFIX_B", b"HIST_1|TURN_2", b"tail-2", 2);
        assert_eq!(
            fake.invoke(p_bad_z1),
            Err(ModelStreamError::PrefixCacheMutationViolation {
                zone: "zone1_immutable_prefix",
                expected_len: 15,
                mismatch_offset: 14,
            })
        );

        // Mutate historical Zone 2 without compaction rollover -> explicit failure.
        let p_bad_z2 = prompt(b"SYSTEM_PREFIX_A", b"HIST_X|TURN_2", b"tail-2", 3);
        assert_eq!(
            fake.invoke(p_bad_z2),
            Err(ModelStreamError::PrefixCacheMutationViolation {
                zone: "zone2_event_surface",
                expected_len: 7,
                mismatch_offset: 5,
            })
        );
        assert_eq!(fake.stats().cache_mutation_failures, 2);

        // Armed compaction rollover permits Zone 2 splice while Zone 1 remains locked.
        fake.allow_compaction_rollover();
        let p_compacted = prompt(b"SYSTEM_PREFIX_A", b"SUMMARY_1|TURN_2", b"tail-3", 4);
        assert!(fake.invoke(p_compacted).is_ok());
    }

    #[test]
    fn fault_schedules_simulate_429_disconnect_and_malformed_json() {
        let mut fake = FakeLlmAdapter::new(4);
        fake.push_script(FakeTurnScript {
            fault: Some(FaultSchedule::RateLimit429 {
                retry_after_ms: 250,
            }),
            ..FakeTurnScript::text("")
        });
        fake.push_script(FakeTurnScript {
            reasoning: Some("thinking".into()),
            visible: Some("partial output".into()),
            fault: Some(FaultSchedule::MidStreamDisconnect { after_deltas: 3 }),
            ..FakeTurnScript::text("")
        });
        fake.push_script(FakeTurnScript {
            fault: Some(FaultSchedule::MalformedToolJson {
                call_id: "c_bad".into(),
                tool_name: "edit".into(),
                broken_json: r#"{"file":"a.rs""#.into(),
            }),
            ..FakeTurnScript::text("")
        });

        let p = prompt(b"Z1", b"Z2", b"Z3", 1);
        assert!(matches!(
            fake.stream(&p),
            Err(ModelStreamError::RateLimited {
                retry_after_ms: 250
            })
        ));

        let mut iter = fake.stream(&p).unwrap();
        let mut ok_count = 0;
        let mut saw_disconnect = false;
        for item in &mut iter {
            match item {
                Ok(_) => ok_count += 1,
                Err(ModelStreamError::StreamDisconnected {
                    partial_visible_bytes,
                }) => {
                    assert_eq!(partial_visible_bytes, 4);
                    saw_disconnect = true;
                }
                Err(other) => panic!("unexpected error: {other:?}"),
            }
        }
        assert_eq!(ok_count, 3);
        assert!(saw_disconnect);

        let err_items: Vec<_> = fake.stream(&p).unwrap().collect();
        assert_eq!(err_items.len(), 2);
        assert!(matches!(
            err_items[1],
            Err(ModelStreamError::MalformedProtocolFrame(_))
        ));
    }

    #[test]
    fn infallible_deterministic_seam_exercises_never_type() {
        use hexcore_ports::model::{DynDeliberativePort, DynEmbeddingPort};

        let mut seam = DeterministicFakeSeam::new(
            [
                FakeTurnScript::text("hello world"),
                FakeTurnScript::text("second turn"),
            ],
            5,
        );
        let Ok(deltas) = seam.invoke(prompt(b"Z1", b"Z2", b"Z3", 1));
        assert!(
            deltas
                .iter()
                .any(|d| matches!(d, ModelStreamDelta::Terminal(StopReason::EndTurn)))
        );

        let dyn_delib: &mut dyn DynDeliberativePort = &mut seam;
        let turn_deltas: Vec<_> = dyn_delib
            .stream_turn_dyn(
                &prompt(b"Z1", b"Z2", b"Z3", 2),
                ToolGrammarMode::Auto,
                SamplingPolicy::deterministic(),
            )
            .expect("dyn stream")
            .collect::<Result<Vec<_>, _>>()
            .expect("items");
        assert!(matches!(
            turn_deltas.last(),
            Some(ModelStreamDelta::TurnSealed(receipt)) if receipt.output == StopReason::EndTurn
        ));

        let dyn_emb: &mut dyn DynEmbeddingPort = &mut seam;
        let mut slab = vec![0.0f32; dyn_emb.dimensions_dyn() * 2];
        let emb_receipt = dyn_emb
            .embed_dyn(&["alpha", "beta"], &mut slab)
            .expect("embed");
        assert_eq!(emb_receipt.output, 8);
    }

    #[test]
    fn fake_adapter_implements_all_capability_ports_and_preserves_zone1_on_allowed_subset() {
        use hexcore_kernel::context::{DerivedTurnEntry, ProjectedReasoning};
        use hexcore_kernel::ledger::{EventId, StepId, TurnId};
        use hexcore_ports::compaction::DynCompressionPort;
        use hexcore_ports::model::{
            DynDecisionPort, DynDeliberativePort, DynEmbeddingPort, ProjectedMessage,
            StructuredPromptView, ToolChoiceMode, ToolSpec,
        };

        let mut fake = FakeLlmAdapter::new(16).with_fingerprint("fake-test-model");
        fake.push_script(FakeTurnScript::text("deliberated"));
        fake.push_script(FakeTurnScript::text(r#"{"decision":"proceed"}"#));

        let mut p = prompt(b"Z1_CONST", b"Z2_INIT", b"Z3", 1);
        p.structured = Some(StructuredPromptView {
            tools: vec![
                ToolSpec {
                    name: String::from("read_slice"),
                    description: String::from("read"),
                    parameters_json: String::from("{}"),
                },
                ToolSpec {
                    name: String::from("patch_apply"),
                    description: String::from("write"),
                    parameters_json: String::from("{}"),
                },
            ],
            tool_choice: ToolChoiceMode::Auto,
            messages: vec![ProjectedMessage::User(String::from("go"))],
        });

        // supports_logit_tool_subset is false by default -> AllowedSubset falls back without mutating Zone 1 tools.
        let delib_deltas: Vec<_> = {
            let dyn_delib: &mut dyn DynDeliberativePort = &mut fake;
            dyn_delib
                .stream_turn_dyn(
                    &p,
                    ToolGrammarMode::AllowedSubset(&["read_slice"]),
                    SamplingPolicy::deterministic(),
                )
                .expect("stream_turn")
                .collect::<Result<Vec<_>, _>>()
                .expect("deltas")
        };
        assert_eq!(fake.last_zone1_tools_count(), Some(2));
        assert_eq!(fake.last_effective_grammar(), Some("auto(zone1-preserved)"));
        assert!(matches!(
            delib_deltas.last(),
            Some(ModelStreamDelta::TurnSealed(r)) if r.model_fingerprint.as_ref() == "fake-test-model"
        ));

        // StructuredDecisionPort via DynDecisionPort.
        let schema = CanonicalJsonSchema::new(
            "gate",
            r#"{"type":"object","properties":{"decision":{"type":"string"}}}"#,
            true,
        )
        .expect("schema");
        let decision = {
            let dyn_dec: &mut dyn DynDecisionPort = &mut fake;
            dyn_dec
                .decide_dyn(&p, &schema, SamplingPolicy::deterministic())
                .expect("decide")
        };
        assert_eq!(
            decision
                .output
                .parse_json()
                .expect("json")
                .field("decision")
                .and_then(Json::as_str),
            Some("proceed")
        );
        assert!(decision.cache_hit_bytes > 0);

        // SpanCompressionPort via DynCompressionPort.
        let entries = [DerivedTurnEntry::AssistantStep {
            turn_id: TurnId(1),
            step_id: StepId(1),
            reasoning: ProjectedReasoning::Folded {
                folded_char_count: 10,
            },
            visible_text: String::from("read cargo"),
            tool_call_ids: Vec::new(),
            tool_calls: Vec::new(),
        }];
        let comp_receipt = {
            let dyn_comp: &mut dyn DynCompressionPort = &mut fake;
            dyn_comp
                .compress_span_dyn(CompactionRequest {
                    epoch: 2,
                    covered_through_event: EventId(4),
                    covered_through_seq: 4,
                    prior_summary: Some("seed"),
                    events_to_fold: &entries,
                    target_max_tokens: 128,
                    sampling: SamplingPolicy::deterministic(),
                })
                .expect("compress")
        };
        assert_eq!(comp_receipt.output.epoch, 2);
        assert!(comp_receipt.output.summary_utf8.contains("read cargo"));

        // EmbeddingPort checks slab length strictly.
        let dyn_emb: &mut dyn DynEmbeddingPort = &mut fake;
        let mut wrong_slab = vec![0.0f32; 3];
        assert!(matches!(
            dyn_emb.embed_dyn(&["one"], &mut wrong_slab),
            Err(ModelPortError::EmbeddingSlabLengthMismatch {
                expected: 8,
                provided: 3
            })
        ));
        let mut ok_slab = vec![0.0f32; 16];
        let emb_receipt = dyn_emb
            .embed_dyn(&["one", "two"], &mut ok_slab)
            .expect("ok");
        assert_eq!(emb_receipt.output, 8);
    }
}
