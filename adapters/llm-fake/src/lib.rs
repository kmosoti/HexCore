#![forbid(unsafe_code)]

//! Stateful, zero-quota protocol fake LLM adapter (`#29`).
//!
//! Runs completely offline with zero network sockets and zero live LLM spend,
//! exercising:
//! - Unified `!` (`DeterministicFakeSeam`) and fallible (`FakeLlmAdapter`) seams
//! - Byte-exact Zone 1 and Zone 2 prefix-cache mutation assertions
//! - UTF-8-safe chunked SSE frame splitting across `reasoning_content`,
//!   visible text, and multi-tool arguments
//! - Configurable `pressure_tokens` compaction watermark trajectories
//! - Programmable `429`, mid-stream disconnect, and malformed JSON tool faults

use std::collections::VecDeque;

use hexcore_kernel::KernelBoundary;
use hexcore_ports::model::{
    ModelStreamDelta, ModelStreamError, ModelStreamPort, StopReason, StratifiedPrompt,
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

/// Infallible offline cassette seam exercising Rust `1.100.1` `type Err = !`.
///
/// Useful for pure deterministic replay and projection harnesses where stream
/// transport faults are absent by construction.
pub struct DeterministicFakeSeam {
    scripts: VecDeque<FakeTurnScript>,
    chunk_size_bytes: usize,
    _kernel: KernelBoundary,
}

impl DeterministicFakeSeam {
    /// Constructs an infallible cassette seam with a fixed UTF-8 chunk size.
    #[must_use]
    pub fn new(scripts: impl IntoIterator<Item = FakeTurnScript>, chunk_size_bytes: usize) -> Self {
        Self {
            scripts: scripts.into_iter().collect(),
            chunk_size_bytes: chunk_size_bytes.max(1),
            _kernel: KernelBoundary::new(),
        }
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
        let items = build_chunked_deltas(&script, &prompt, 0, self.chunk_size_bytes);
        Ok(items)
    }
}

/// Stateful zero-quota protocol fake implementing [`ModelStreamPort`] and
/// [`CapabilitySeam`].
///
/// Time complexity: `O(P + C)` per call (`P` = prompt bytes checked against the
/// recorded Zone 1/Zone 2 prefix, `C` = emitted SSE delta chunks).
/// Space complexity: `O(|Z_1| + |Z_2| + C)` for the retained prefix snapshot and queued chunks.
pub struct FakeLlmAdapter {
    scripts: VecDeque<FakeTurnScript>,
    chunk_size_bytes: usize,
    committed_zone1: Option<Vec<u8>>,
    committed_zone2: Vec<u8>,
    compaction_rollover_armed: bool,
    stats: FakeSessionStats,
    _kernel: KernelBoundary,
}

impl FakeLlmAdapter {
    /// Creates a stateful fake adapter with `chunk_size_bytes` SSE frame splitting.
    #[must_use]
    pub fn new(chunk_size_bytes: usize) -> Self {
        Self {
            scripts: VecDeque::new(),
            chunk_size_bytes: chunk_size_bytes.max(1),
            committed_zone1: None,
            committed_zone2: Vec::new(),
            compaction_rollover_armed: false,
            stats: FakeSessionStats::default(),
            _kernel: KernelBoundary::new(),
        }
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
    ) -> Result<u64, ModelStreamError> {
        let Some(ref z1_expected) = self.committed_zone1 else {
            self.committed_zone1 = Some(prompt.zone1_immutable_prefix.clone());
            self.committed_zone2 = prompt.zone2_event_surface.clone();
            self.compaction_rollover_armed = false;
            return Ok(0);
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
            let z1_tokens = estimate_tokens(z1_expected.len());
            self.stats.cache_hit_calls += 1;
            return Ok(z1_tokens);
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
        Ok(estimate_tokens(cached_bytes))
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

impl ModelStreamPort for FakeLlmAdapter {
    type Err = ModelStreamError;
    type Stream = FakeStreamIter;

    fn stream(&mut self, prompt: &StratifiedPrompt) -> Result<Self::Stream, Self::Err> {
        self.stats.calls_total += 1;
        let cached_input_tokens = self.verify_and_update_prefix(prompt)?;

        let script = self.scripts.pop_front().ok_or_else(|| {
            ModelStreamError::MalformedProtocolFrame("no fake turn script queued".into())
        })?;

        match &script.fault {
            Some(FaultSchedule::RateLimit429 { retry_after_ms }) => {
                return Err(ModelStreamError::RateLimited {
                    retry_after_ms: *retry_after_ms,
                });
            }
            Some(FaultSchedule::ProviderHttpFault { status, message }) => {
                return Err(ModelStreamError::ProviderFault {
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
                    self.chunk_size_bytes,
                );
                let mut visible_bytes = 0usize;
                for delta in deltas.into_iter().take(after_deltas) {
                    if let ModelStreamDelta::VisibleTextDelta(ref txt) = delta {
                        visible_bytes += txt.len();
                    }
                    items.push_back(Ok(delta));
                }
                items.push_back(Err(ModelStreamError::StreamDisconnected {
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
                items.push_back(Err(ModelStreamError::MalformedProtocolFrame(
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
                    self.chunk_size_bytes,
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

impl CapabilitySeam<StratifiedPrompt> for FakeLlmAdapter {
    type Ok = Vec<ModelStreamDelta>;
    type Err = ModelStreamError;

    fn invoke(&mut self, prompt: StratifiedPrompt) -> Result<Self::Ok, Self::Err> {
        let stream = self.stream(&prompt)?;
        stream.collect()
    }
}

fn build_chunked_deltas(
    script: &FakeTurnScript,
    prompt: &StratifiedPrompt,
    cached_input_tokens: u64,
    chunk_size_bytes: usize,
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
    out.push(ModelStreamDelta::Terminal(script.stop_reason.clone()));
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
        StratifiedPrompt {
            zone1_immutable_prefix: z1.to_vec(),
            zone2_event_surface: z2.to_vec(),
            cache_breakpoint_id: 42,
            zone3_volatile_tail: z3.to_vec(),
            max_output_tokens: 1024,
            attempt_id,
        }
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
        let mut seam = DeterministicFakeSeam::new([FakeTurnScript::text("hello world")], 5);
        let Ok(deltas) = seam.invoke(prompt(b"Z1", b"Z2", b"Z3", 1));
        assert!(
            deltas
                .iter()
                .any(|d| matches!(d, ModelStreamDelta::Terminal(StopReason::EndTurn)))
        );
    }
}
