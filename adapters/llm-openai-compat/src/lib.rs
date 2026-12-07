#![forbid(unsafe_code)]

//! OpenAI-compatible HTTP/SSE streaming adapter (`ModelStreamPort`) for
//! Fireworks AI and local OpenAI-compatible inference servers (`vLLM`,
//! `llama.cpp`, `Ollama`, `mistral.rs`).
//!
//! Security & prefix-cache invariants:
//! - Raw API keys are held in zeroizing [`SecretString`] values and injected
//!   exclusively at this L7 egress boundary; plaintext `http://` with an API
//!   key is rejected fail-closed for non-loopback hosts.
//! - Zone 1 and Zone 2 byte prefixes are tracked across turns and checked for
//!   immutability before any HTTP request is dispatched.
//! - Routine unit and integration tests run offline against an in-process
//!   loopback `127.0.0.1` server (`$0` live LLM spend).
//!
//! Time complexity: O(B_req + B_sse), where B_req is the serialized request
//! payload size and B_sse is the total SSE response stream size.
//! Space complexity: O(B_z1 + B_z2 + B_line), holding the tracked prefix
//! bytes and a single bounded SSE line buffer.

mod json;

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::time::{Duration, Instant};

use hexcore_ports::containment::SecretLeaseMaterial;
use hexcore_ports::model::{
    ModelDialect, ModelStreamDelta, ModelStreamError, ModelStreamPort, ProjectedMessage,
    ReasoningWireMode, StopReason, StratifiedPrompt, StructuredPromptView,
};
pub use hexcore_ports::model::{ToolCallRecord, ToolChoiceMode, ToolSpec};

use crate::json::{Json, push_json_str};

/// Default Fireworks AI OpenAI-compatible base URL.
pub const FIREWORKS_BASE_URL: &str = "https://api.fireworks.ai/inference/v1";

/// Default Fireworks AI model identifier (override via `--model` or `hexcore config set`).
pub const FIREWORKS_DEFAULT_MODEL: &str =
    "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b";

/// Fireworks / OpenAI-compatible serverless execution tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ServiceTier {
    #[default]
    Standard,
    Spot,
    Priority,
}

impl ServiceTier {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Spot => "spot",
            Self::Priority => "priority",
        }
    }

    /// Returns the JSON `service_tier` value to include in the request body,
    /// omitting `standard` so local OpenAI-compatible servers stay unaffected.
    #[must_use]
    pub const fn wire_value(self) -> Option<&'static str> {
        match self {
            Self::Standard => None,
            Self::Spot => Some("spot"),
            Self::Priority => Some("priority"),
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "standard" | "default" => Ok(Self::Standard),
            "spot" => Ok(Self::Spot),
            "priority" => Ok(Self::Priority),
            other => Err(format!(
                "unsupported service tier `{other}`; expected `standard`, `spot`, or `priority`"
            )),
        }
    }
}

/// Explicit fallback policy when Spot capacity retries are exhausted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpotFallback {
    /// Never silently upgrade Spot to Standard (protects budget caps).
    #[default]
    None,
    /// Explicitly allow falling back to Standard tier after Spot retries exhaust.
    Standard,
}

impl SpotFallback {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Standard => "standard",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "standard" => Ok(Self::Standard),
            other => Err(format!(
                "unsupported spot fallback `{other}`; expected `none` or `standard`"
            )),
        }
    }
}

/// Attempt-level capacity retry policy for HTTP `429` / `503` responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    pub max_capacity_retries: u32,
    pub base_backoff_ms: u64,
    pub max_backoff_ms: u64,
    pub spot_fallback: SpotFallback,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_capacity_retries: 3,
            base_backoff_ms: 500,
            max_backoff_ms: 15_000,
            spot_fallback: SpotFallback::None,
        }
    }
}

impl RetryPolicy {
    /// Computes backoff delay in milliseconds using exponential backoff with
    /// full jitter and an explicit `Retry-After` floor (`O(1)`).
    #[must_use]
    pub fn compute_backoff_ms(self, attempt: u32, retry_after_ms: u64, jitter_seed: u64) -> u64 {
        let shift = attempt.min(16);
        let exp = self
            .base_backoff_ms
            .saturating_mul(1u64 << shift)
            .min(self.max_backoff_ms);
        let ceiling = exp
            .max(retry_after_ms)
            .min(self.max_backoff_ms.max(retry_after_ms));
        if ceiling <= retry_after_ms {
            return retry_after_ms;
        }
        let span = ceiling - retry_after_ms;
        let mixed = jitter_seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        retry_after_ms.saturating_add(mixed % span.saturating_add(1))
    }
}

/// Model descriptor returned by `GET <base_url>/models`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    pub owned_by: Option<String>,
    pub context_length: Option<u64>,
}

/// Default local OpenAI-compatible base URL (`vLLM` / `llama.cpp` / `Ollama`).
pub const LOCAL_BASE_URL: &str = "http://127.0.0.1:8000/v1";

/// Default local model identifier.
pub const LOCAL_DEFAULT_MODEL: &str = "local-model";

/// Well-known OpenAI-compatible provider presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderPreset {
    Fireworks,
    Local,
}

impl ProviderPreset {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fireworks => "fireworks",
            Self::Local => "local",
        }
    }

    #[must_use]
    pub const fn default_base_url(self) -> &'static str {
        match self {
            Self::Fireworks => FIREWORKS_BASE_URL,
            Self::Local => LOCAL_BASE_URL,
        }
    }

    #[must_use]
    pub const fn default_model(self) -> &'static str {
        match self {
            Self::Fireworks => FIREWORKS_DEFAULT_MODEL,
            Self::Local => LOCAL_DEFAULT_MODEL,
        }
    }

    #[must_use]
    pub const fn env_var_name(self) -> &'static str {
        match self {
            Self::Fireworks => "FIREWORKS_API_KEY",
            Self::Local => "OPENAI_API_KEY",
        }
    }

    #[must_use]
    pub const fn requires_api_key(self) -> bool {
        matches!(self, Self::Fireworks)
    }

    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "fireworks" => Ok(Self::Fireworks),
            "local" => Ok(Self::Local),
            other => Err(format!(
                "unsupported provider `{other}`; expected `fireworks` or `local`"
            )),
        }
    }
}

/// Configuration for [`OpenAiCompatAdapter`].
pub struct OpenAiCompatConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<SecretLeaseMaterial>,
    pub service_tier: ServiceTier,
    pub retry_policy: RetryPolicy,
    pub timeout_secs: u64,
}

impl OpenAiCompatConfig {
    #[must_use]
    pub fn from_preset(preset: ProviderPreset, api_key: Option<SecretLeaseMaterial>) -> Self {
        Self {
            base_url: preset.default_base_url().to_owned(),
            model: preset.default_model().to_owned(),
            api_key,
            service_tier: ServiceTier::Standard,
            retry_policy: RetryPolicy::default(),
            timeout_secs: 120,
        }
    }

    /// Wraps a raw bearer API key into a zeroizing [`SecretLeaseMaterial`].
    #[must_use]
    pub fn bearer_secret(raw_key: &str) -> SecretLeaseMaterial {
        SecretLeaseMaterial {
            header_name: String::from("Authorization"),
            raw_value: format!("Bearer {}", raw_key.trim()).into_bytes(),
        }
    }
}

/// Driven HTTP/SSE adapter implementing [`ModelStreamPort`].
pub struct OpenAiCompatAdapter {
    config: OpenAiCompatConfig,
    agent: ureq::Agent,
    committed_session: Option<String>,
    committed_epoch: u64,
    committed_turn_id: Option<u64>,
    committed_sealed_len: usize,
    committed_zone1: Option<Vec<u8>>,
    committed_zone2: Vec<u8>,
}

impl OpenAiCompatAdapter {
    /// Creates a new adapter after validating the configured egress URL and
    /// credential transport policy.
    pub fn new(config: OpenAiCompatConfig) -> Result<Self, ModelStreamError> {
        let (_endpoint, is_loopback) =
            normalize_and_validate_endpoint(&config.base_url, config.api_key.is_some())?;
        let timeout = Duration::from_secs(config.timeout_secs.max(1));
        let tls_cfg = ureq::tls::TlsConfig::builder()
            .root_certs(ureq::tls::RootCerts::PlatformVerifier)
            .build();
        let mut builder = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(timeout))
            .tls_config(tls_cfg);
        if is_loopback {
            builder = builder.proxy(None);
        }
        let agent_cfg = builder.build();
        Ok(Self {
            config,
            agent: ureq::Agent::new_with_config(agent_cfg),
            committed_session: None,
            committed_epoch: 0,
            committed_turn_id: None,
            committed_sealed_len: 0,
            committed_zone1: None,
            committed_zone2: Vec::new(),
        })
    }

    fn enforce_prefix_immutability(
        &mut self,
        prompt: &StratifiedPrompt,
    ) -> Result<(), ModelStreamError> {
        // Multi-task adapter reuse: reset prefix baselines when session affinity switches.
        if self.committed_zone1.is_some() && prompt.session_affinity_key != self.committed_session {
            self.committed_zone1 = None;
            self.committed_zone2.clear();
            self.committed_epoch = prompt.cache_breakpoint_id;
            self.committed_turn_id = prompt.active_turn_id;
            self.committed_sealed_len = prompt.sealed_zone2_bytes_len;
        }

        if let Some(prev_z1) = &self.committed_zone1 {
            if prompt.zone1_immutable_prefix != *prev_z1 {
                let mismatch = first_mismatch(prev_z1, &prompt.zone1_immutable_prefix);
                return Err(ModelStreamError::PrefixCacheMutationViolation {
                    zone: "zone1",
                    expected_len: prev_z1.len(),
                    mismatch_offset: mismatch,
                });
            }
        } else {
            self.committed_session = prompt.session_affinity_key.clone();
            self.committed_epoch = prompt.cache_breakpoint_id;
            self.committed_turn_id = prompt.active_turn_id;
            self.committed_sealed_len = prompt.sealed_zone2_bytes_len;
            self.committed_zone1 = Some(prompt.zone1_immutable_prefix.clone());
        }

        // Compaction rollover: strictly reject backward epoch jumps; reset Zone 2 baseline on forward compaction.
        if prompt.cache_breakpoint_id < self.committed_epoch {
            return Err(ModelStreamError::PrefixCacheMutationViolation {
                zone: "zone2",
                expected_len: self.committed_zone2.len(),
                mismatch_offset: 0,
            });
        }
        if prompt.cache_breakpoint_id > self.committed_epoch {
            self.committed_epoch = prompt.cache_breakpoint_id;
            self.committed_turn_id = prompt.active_turn_id;
            self.committed_sealed_len = prompt.sealed_zone2_bytes_len;
            self.committed_zone2.clear();
            self.committed_zone2
                .extend_from_slice(&prompt.zone2_event_surface);
            return Ok(());
        }

        let same_turn = prompt.active_turn_id == self.committed_turn_id;
        let baseline_len = if same_turn || !prompt.dialect.user_msg_folds_prior_reasoning {
            self.committed_zone2.len()
        } else {
            self.committed_sealed_len.min(self.committed_zone2.len())
        };
        let baseline = &self.committed_zone2[..baseline_len];
        if !prompt.zone2_event_surface.starts_with(baseline) {
            let mismatch = first_mismatch(baseline, &prompt.zone2_event_surface);
            return Err(ModelStreamError::PrefixCacheMutationViolation {
                zone: "zone2",
                expected_len: baseline.len(),
                mismatch_offset: mismatch,
            });
        }

        self.committed_turn_id = prompt.active_turn_id;
        self.committed_sealed_len = prompt.sealed_zone2_bytes_len;
        self.committed_zone2.clear();
        self.committed_zone2
            .extend_from_slice(&prompt.zone2_event_surface);
        Ok(())
    }

    /// Lists available models from `GET <base_url>/models`.
    pub fn list_models(&self) -> Result<Vec<ModelInfo>, ModelStreamError> {
        let (models_url, _) =
            normalize_models_endpoint(&self.config.base_url, self.config.api_key.is_some())?;
        let mut req = self
            .agent
            .get(&models_url)
            .header("Accept", "application/json");
        if let Some(secret) = &self.config.api_key {
            let header_val = std::str::from_utf8(&secret.raw_value).map_err(|_| {
                ModelStreamError::CredentialBoundaryViolation(String::from(
                    "stored credential is not valid UTF-8",
                ))
            })?;
            req = req.header(&secret.header_name, header_val);
        }
        let response = req.call().map_err(|err| ModelStreamError::ProviderFault {
            status: 0,
            message: format!("HTTP transport error: {err}"),
        })?;
        let status = response.status().as_u16();
        let body = response.into_body().read_to_string().map_err(|err| {
            ModelStreamError::ProviderFault {
                status,
                message: format!("failed to read /models response: {err}"),
            }
        })?;
        if !(200..300).contains(&status) {
            let trimmed: String = body.chars().take(512).collect();
            return Err(ModelStreamError::ProviderFault {
                status,
                message: trimmed,
            });
        }
        let root = Json::parse(&body).map_err(ModelStreamError::MalformedProtocolFrame)?;
        let items = root.field("data").and_then(Json::as_array).ok_or_else(|| {
            ModelStreamError::MalformedProtocolFrame(String::from(
                "/models response missing `data` array",
            ))
        })?;
        let mut models = Vec::with_capacity(items.len());
        for entry in items {
            if let Some(id) = entry.field("id").and_then(Json::as_str) {
                let owned_by = entry
                    .field("owned_by")
                    .and_then(Json::as_str)
                    .map(str::to_owned);
                let context_length = entry
                    .field("context_length")
                    .or_else(|| entry.field("max_model_len"))
                    .and_then(Json::as_u64);
                models.push(ModelInfo {
                    id: id.to_owned(),
                    owned_by,
                    context_length,
                });
            }
        }
        models.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(models)
    }

    fn send_payload_once(
        &self,
        endpoint: &str,
        payload: &str,
        session_affinity: Option<&str>,
    ) -> Result<OpenAiSseStream, ModelStreamError> {
        let mut req = self
            .agent
            .post(endpoint)
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream");
        if let Some(affinity) = session_affinity {
            req = req.header("x-session-affinity", affinity);
        }
        if let Some(secret) = &self.config.api_key {
            let header_val = std::str::from_utf8(&secret.raw_value).map_err(|_| {
                ModelStreamError::CredentialBoundaryViolation(String::from(
                    "stored credential is not valid UTF-8",
                ))
            })?;
            req = req.header(&secret.header_name, header_val);
        }

        let dispatch_instant = Instant::now();
        let response =
            req.send(payload.as_bytes())
                .map_err(|err| ModelStreamError::ProviderFault {
                    status: 0,
                    message: format!("HTTP transport error: {err}"),
                })?;

        let status = response.status().as_u16();
        if status == 429 || status == 503 {
            let retry_after_ms = response
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map_or(1_000, |secs| secs.saturating_mul(1_000));
            return Err(ModelStreamError::RateLimited { retry_after_ms });
        }
        if !(200..300).contains(&status) {
            let body = response
                .into_body()
                .read_to_string()
                .unwrap_or_else(|_| String::from("<unreadable error body>"));
            let trimmed: String = body.chars().take(512).collect();
            return Err(ModelStreamError::ProviderFault {
                status,
                message: trimmed,
            });
        }

        let reader: Box<dyn Read + Send> = Box::new(response.into_body().into_reader());
        Ok(OpenAiSseStream::with_dispatch(reader, dispatch_instant))
    }

    fn send_with_retry<F>(
        &self,
        endpoint: &str,
        attempt_seed: u64,
        session_affinity: Option<&str>,
        build_payload: F,
    ) -> Result<OpenAiSseStream, ModelStreamError>
    where
        F: Fn(ServiceTier) -> String,
    {
        let policy = self.config.retry_policy;
        let mut active_tier = self.config.service_tier;
        let mut attempt: u32 = 0;

        loop {
            let payload = build_payload(active_tier);
            match self.send_payload_once(endpoint, &payload, session_affinity) {
                Ok(mut stream) => {
                    stream.capacity_retries = attempt;
                    return Ok(stream);
                }
                Err(ModelStreamError::RateLimited { retry_after_ms }) => {
                    if attempt < policy.max_capacity_retries {
                        let seed = attempt_seed
                            .wrapping_add(u64::from(attempt))
                            .wrapping_add(u64::from(std::process::id()));
                        let delay_ms = policy.compute_backoff_ms(attempt, retry_after_ms, seed);
                        std::thread::sleep(Duration::from_millis(delay_ms));
                        attempt += 1;
                        continue;
                    }
                    if active_tier == ServiceTier::Spot
                        && policy.spot_fallback == SpotFallback::Standard
                    {
                        active_tier = ServiceTier::Standard;
                        let fallback_payload = build_payload(active_tier);
                        let mut stream =
                            self.send_payload_once(endpoint, &fallback_payload, session_affinity)?;
                        stream.capacity_retries = attempt;
                        return Ok(stream);
                    }
                    return Err(ModelStreamError::RateLimited { retry_after_ms });
                }
                Err(other) => return Err(other),
            }
        }
    }
}

impl ModelStreamPort for OpenAiCompatAdapter {
    type Err = ModelStreamError;
    type Stream = OpenAiSseStream;

    fn stream(&mut self, prompt: &StratifiedPrompt) -> Result<Self::Stream, Self::Err> {
        let (endpoint, _) =
            normalize_and_validate_endpoint(&self.config.base_url, self.config.api_key.is_some())?;
        self.enforce_prefix_immutability(prompt)?;
        let affinity = if prompt.dialect.require_sticky_session_affinity {
            prompt.session_affinity_key.as_deref()
        } else {
            None
        };
        self.send_with_retry(&endpoint, prompt.attempt_id, affinity, |tier| {
            if let Some(view) = &prompt.structured {
                build_structured_payload(
                    &self.config.model,
                    view,
                    &prompt.dialect,
                    prompt.max_output_tokens,
                    tier,
                )
            } else {
                build_chat_completions_payload(&self.config.model, prompt, tier)
            }
        })
    }
}

/// Streaming SSE iterator translating OpenAI-compatible `data:` frames into
/// normalized [`ModelStreamDelta`] events.
pub struct OpenAiSseStream {
    reader: BufReader<Box<dyn Read + Send>>,
    pending: VecDeque<ModelStreamDelta>,
    line_buf: String,
    partial_visible_bytes: usize,
    pending_stop: Option<StopReason>,
    finished: bool,
    dispatch_instant: Instant,
    ttft_ns: Option<u64>,
    stream_ns: u64,
    sse_frames: u32,
    capacity_retries: u32,
}

impl OpenAiSseStream {
    fn with_dispatch(reader: Box<dyn Read + Send>, dispatch_instant: Instant) -> Self {
        Self {
            reader: BufReader::new(reader),
            pending: VecDeque::new(),
            line_buf: String::new(),
            partial_visible_bytes: 0,
            pending_stop: None,
            finished: false,
            dispatch_instant,
            ttft_ns: None,
            stream_ns: 0,
            sse_frames: 0,
            capacity_retries: 0,
        }
    }

    /// Returns measured stream timing `(ttft_ns, stream_ns, sse_frames, capacity_retries)` (`O(1)`).
    #[must_use]
    pub fn timing(&self) -> (u64, u64, u32, u32) {
        (
            self.ttft_ns.unwrap_or(self.stream_ns),
            self.stream_ns,
            self.sse_frames,
            self.capacity_retries,
        )
    }

    fn elapsed_ns(&self) -> u64 {
        self.dispatch_instant
            .elapsed()
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64
    }

    fn parse_sse_data(&mut self, data: &str) -> Result<(), ModelStreamError> {
        let trimmed = data.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        if trimmed == "[DONE]" {
            self.stream_ns = self.elapsed_ns();
            self.pending.push_back(ModelStreamDelta::StreamTiming {
                ttft_ns: self.ttft_ns.unwrap_or(self.stream_ns),
                stream_ns: self.stream_ns,
                sse_frames: self.sse_frames,
                capacity_retries: self.capacity_retries,
            });
            let reason = self.pending_stop.take().unwrap_or(StopReason::EndTurn);
            self.pending.push_back(ModelStreamDelta::Terminal(reason));
            self.finished = true;
            return Ok(());
        }

        if self.ttft_ns.is_none() {
            self.ttft_ns = Some(self.elapsed_ns());
        }
        self.sse_frames = self.sse_frames.saturating_add(1);

        let root = Json::parse(trimmed)
            .map_err(|err| ModelStreamError::MalformedProtocolFrame(format!("{err}: {trimmed}")))?;

        if let Some(choices) = root.field("choices").and_then(Json::as_array)
            && let Some(first) = choices.first()
        {
            if let Some(delta) = first.field("delta") {
                if let Some(reasoning) = delta
                    .field("reasoning_content")
                    .or_else(|| delta.field("reasoning"))
                    .and_then(Json::as_str)
                    && !reasoning.is_empty()
                {
                    self.pending
                        .push_back(ModelStreamDelta::ReasoningDelta(reasoning.to_owned()));
                }
                if let Some(content) = delta.field("content").and_then(Json::as_str)
                    && !content.is_empty()
                {
                    self.partial_visible_bytes += content.len();
                    self.pending
                        .push_back(ModelStreamDelta::VisibleTextDelta(content.to_owned()));
                }
                if let Some(tool_calls) = delta.field("tool_calls").and_then(Json::as_array) {
                    for tc in tool_calls {
                        let index = tc
                            .field("index")
                            .and_then(Json::as_u64)
                            .unwrap_or(0)
                            .min(u64::from(u16::MAX)) as u16;
                        let call_id = tc
                            .field("id")
                            .and_then(Json::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let func = tc.field("function");
                        let tool_name = func
                            .and_then(|f| f.field("name"))
                            .and_then(Json::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let json_args_fragment = func
                            .and_then(|f| f.field("arguments"))
                            .and_then(Json::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        self.pending.push_back(ModelStreamDelta::ToolCallFragment {
                            index,
                            call_id,
                            tool_name,
                            json_args_fragment,
                        });
                    }
                }
            }

            if let Some(reason_str) = first.field("finish_reason").and_then(Json::as_str) {
                self.pending_stop = Some(match reason_str {
                    "stop" => StopReason::EndTurn,
                    "tool_calls" => StopReason::ToolUse,
                    "length" => StopReason::MaxTokens,
                    other => StopReason::Fault(format!("unexpected finish_reason `{other}`")),
                });
            }
        }

        if let Some(usage) = root.field("usage")
            && usage.field("prompt_tokens").is_some()
        {
            let input_tokens = usage
                .field("prompt_tokens")
                .and_then(Json::as_u64)
                .unwrap_or(0);
            let cached_input_tokens = usage
                .field("prompt_tokens_details")
                .and_then(|d| d.field("cached_tokens"))
                .and_then(Json::as_u64)
                .unwrap_or(0);
            let output_tokens = usage
                .field("completion_tokens")
                .and_then(Json::as_u64)
                .unwrap_or(0);
            let reasoning_tokens = usage
                .field("completion_tokens_details")
                .and_then(|d| d.field("reasoning_tokens"))
                .and_then(Json::as_u64)
                .unwrap_or(0);
            let pressure_tokens = usage
                .field("total_tokens")
                .and_then(Json::as_u64)
                .unwrap_or_else(|| input_tokens.saturating_add(output_tokens));
            self.pending.push_back(ModelStreamDelta::UsageTelemetry {
                input_tokens,
                cached_input_tokens,
                output_tokens,
                reasoning_tokens,
                pressure_tokens,
            });
        }

        Ok(())
    }
}

impl Iterator for OpenAiSseStream {
    type Item = Result<ModelStreamDelta, ModelStreamError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(delta) = self.pending.pop_front() {
                return Some(Ok(delta));
            }
            if self.finished {
                return None;
            }
            self.line_buf.clear();
            match self.reader.read_line(&mut self.line_buf) {
                Ok(0) => {
                    self.stream_ns = self.elapsed_ns();
                    self.finished = true;
                    return Some(Err(ModelStreamError::StreamDisconnected {
                        partial_visible_bytes: self.partial_visible_bytes,
                    }));
                }
                Ok(_) => {
                    let mut buf = std::mem::take(&mut self.line_buf);
                    let res = if let Some(data) =
                        buf.trim_end_matches(['\r', '\n']).strip_prefix("data:")
                    {
                        self.parse_sse_data(data)
                    } else {
                        Ok(())
                    };
                    buf.clear();
                    self.line_buf = buf;
                    if let Err(err) = res {
                        self.stream_ns = self.elapsed_ns();
                        self.finished = true;
                        return Some(Err(err));
                    }
                }
                Err(_) => {
                    self.stream_ns = self.elapsed_ns();
                    self.finished = true;
                    return Some(Err(ModelStreamError::StreamDisconnected {
                        partial_visible_bytes: self.partial_visible_bytes,
                    }));
                }
            }
        }
    }
}

/// Validates transport security and normalizes the OpenAI Chat Completions URL,
/// returning `(endpoint_url, is_loopback)`.
pub fn normalize_and_validate_endpoint(
    base_url: &str,
    has_api_key: bool,
) -> Result<(String, bool), ModelStreamError> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let (is_https, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(ModelStreamError::CredentialBoundaryViolation(format!(
            "unsupported endpoint scheme in `{base_url}`; expected https:// or loopback http://"
        )));
    };

    let authority = rest.split('/').next().unwrap_or("");
    let host = if authority.starts_with('[') {
        authority
            .split(']')
            .next()
            .map_or("", |s| s.trim_start_matches('['))
    } else {
        authority.split(':').next().unwrap_or("")
    };
    if host.is_empty() {
        return Err(ModelStreamError::CredentialBoundaryViolation(format!(
            "missing host in endpoint `{base_url}`"
        )));
    }

    let is_loopback = matches!(host, "127.0.0.1" | "localhost" | "::1");
    if !is_https && has_api_key && !is_loopback {
        return Err(ModelStreamError::CredentialBoundaryViolation(format!(
            "refusing to transmit bearer credential over plaintext http:// to non-loopback host `{host}`"
        )));
    }

    let endpoint = if trimmed.ends_with("/chat/completions") {
        trimmed.to_owned()
    } else {
        format!("{trimmed}/chat/completions")
    };
    Ok((endpoint, is_loopback))
}

/// Validates transport security and normalizes the OpenAI `GET /models` URL.
pub fn normalize_models_endpoint(
    base_url: &str,
    has_api_key: bool,
) -> Result<(String, bool), ModelStreamError> {
    let (chat_url, is_loopback) = normalize_and_validate_endpoint(base_url, has_api_key)?;
    let root = chat_url
        .strip_suffix("/chat/completions")
        .unwrap_or(&chat_url);
    Ok((format!("{root}/models"), is_loopback))
}

/// Returns up to `limit` model IDs from `available` best matching `requested`
/// by case-insensitive token overlap (`O(M * T)`).
#[must_use]
pub fn suggest_models(requested: &str, available: &[ModelInfo], limit: usize) -> Vec<String> {
    if limit == 0 || available.is_empty() {
        return Vec::new();
    }
    let req_lower = requested.to_ascii_lowercase();
    let req_leaf = req_lower.rsplit('/').next().unwrap_or(&req_lower);
    let tokens: Vec<&str> = req_leaf
        .split(['-', '_', '.', ' '])
        .filter(|t| t.len() >= 2)
        .collect();

    let mut scored: Vec<(usize, &str)> = available
        .iter()
        .filter_map(|m| {
            let id_lower = m.id.to_ascii_lowercase();
            let mut score = 0usize;
            if id_lower.contains(req_leaf) {
                score += 100;
            }
            for tok in &tokens {
                if id_lower.contains(tok) {
                    score += tok.len();
                }
            }
            (score > 0).then_some((score, m.id.as_str()))
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    scored
        .into_iter()
        .take(limit)
        .map(|(_, id)| id.to_owned())
        .collect()
}

fn build_chat_completions_payload(
    model: &str,
    prompt: &StratifiedPrompt,
    service_tier: ServiceTier,
) -> String {
    let z1 = String::from_utf8_lossy(&prompt.zone1_immutable_prefix);
    let z2 = String::from_utf8_lossy(&prompt.zone2_event_surface);
    let z3 = String::from_utf8_lossy(&prompt.zone3_volatile_tail);

    let mut user_content = String::with_capacity(z2.len() + z3.len() + 2);
    user_content.push_str(&z2);
    if !z2.is_empty() && !z3.is_empty() {
        user_content.push_str("\n\n");
    }
    user_content.push_str(&z3);

    let mut out = String::with_capacity(288 + z1.len() + user_content.len());
    out.push_str("{\"model\":");
    push_json_str(&mut out, model);
    if let Some(tier) = service_tier.wire_value() {
        out.push_str(",\"service_tier\":");
        push_json_str(&mut out, tier);
    }
    out.push_str(",\"stream\":true,\"stream_options\":{\"include_usage\":true}");
    if prompt.max_output_tokens > 0 {
        out.push_str(",\"max_tokens\":");
        out.push_str(&prompt.max_output_tokens.to_string());
    }
    out.push_str(",\"messages\":[");
    let mut need_comma = false;
    if !z1.is_empty() {
        out.push_str("{\"role\":\"system\",\"content\":");
        push_json_str(&mut out, &z1);
        out.push('}');
        need_comma = true;
    }
    if need_comma {
        out.push(',');
    }
    out.push_str("{\"role\":\"user\",\"content\":");
    push_json_str(&mut out, &user_content);
    out.push_str("}]}");
    out
}

/// Appends a JSON-escaped string literal (including quotes) to `out`.
pub fn push_json_escaped(out: &mut String, s: &str) {
    push_json_str(out, s);
}

fn build_structured_payload(
    model: &str,
    view: &StructuredPromptView,
    dialect: &ModelDialect,
    max_output_tokens: u32,
    service_tier: ServiceTier,
) -> String {
    let mut out = String::with_capacity(1024);
    out.push_str("{\"model\":");
    push_json_str(&mut out, model);
    if let Some(tier) = service_tier.wire_value() {
        out.push_str(",\"service_tier\":");
        push_json_str(&mut out, tier);
    }
    out.push_str(",\"stream\":true,\"stream_options\":{\"include_usage\":true}");
    if max_output_tokens > 0 {
        out.push_str(",\"max_tokens\":");
        out.push_str(&max_output_tokens.to_string());
    }
    if !view.tools.is_empty() {
        out.push_str(",\"tools\":[");
        for (i, tool) in view.tools.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"type\":\"function\",\"function\":{\"name\":");
            push_json_str(&mut out, &tool.name);
            out.push_str(",\"description\":");
            push_json_str(&mut out, &tool.description);
            out.push_str(",\"parameters\":");
            out.push_str(&tool.parameters_json);
            out.push_str("}}");
        }
        let choice_wire = match view.tool_choice {
            ToolChoiceMode::Auto => "auto",
            ToolChoiceMode::None => "none",
        };
        out.push_str("],\"tool_choice\":");
        push_json_str(&mut out, choice_wire);
    }
    out.push_str(",\"messages\":[");
    for (i, msg) in view.messages.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match msg {
            ProjectedMessage::System(s) => {
                out.push_str("{\"role\":");
                push_json_str(&mut out, dialect.system_role_name);
                out.push_str(",\"content\":");
                push_json_str(&mut out, s);
                out.push('}');
            }
            ProjectedMessage::User(u) => {
                out.push_str("{\"role\":\"user\",\"content\":");
                push_json_str(&mut out, u);
                out.push('}');
            }
            ProjectedMessage::Assistant {
                content,
                reasoning_content,
                tool_calls,
            } => {
                out.push_str("{\"role\":\"assistant\",\"content\":");
                match (dialect.reasoning_wire_mode, reasoning_content) {
                    (ReasoningWireMode::InlineThinkTags, Some(rc)) if !rc.is_empty() => {
                        let wrapped = format!("<think>\n{rc}\n</think>\n{content}");
                        push_json_str(&mut out, &wrapped);
                    }
                    _ if content.is_empty() && !tool_calls.is_empty() => out.push_str("null"),
                    _ => push_json_str(&mut out, content),
                }
                if let (ReasoningWireMode::SeparateField(field), Some(rc)) =
                    (dialect.reasoning_wire_mode, reasoning_content)
                    && !rc.is_empty()
                {
                    out.push(',');
                    push_json_str(&mut out, field);
                    out.push(':');
                    push_json_str(&mut out, rc);
                }
                if !tool_calls.is_empty() {
                    out.push_str(",\"tool_calls\":[");
                    for (j, tc) in tool_calls.iter().enumerate() {
                        if j > 0 {
                            out.push(',');
                        }
                        out.push_str("{\"id\":");
                        push_json_str(&mut out, &tc.id);
                        out.push_str(",\"type\":\"function\",\"function\":{\"name\":");
                        push_json_str(&mut out, &tc.name);
                        out.push_str(",\"arguments\":");
                        push_json_str(&mut out, &tc.arguments_json);
                        out.push_str("}}");
                    }
                    out.push(']');
                }
                out.push('}');
            }
            ProjectedMessage::Tool {
                tool_call_id,
                name,
                content,
            } => {
                out.push_str("{\"role\":\"tool\",\"tool_call_id\":");
                push_json_str(&mut out, tool_call_id);
                out.push_str(",\"name\":");
                push_json_str(&mut out, name);
                out.push_str(",\"content\":");
                push_json_str(&mut out, content);
                out.push('}');
            }
        }
    }
    out.push_str("]}");
    out
}

fn first_mismatch(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .zip(b.iter())
        .position(|(x, y)| x != y)
        .unwrap_or_else(|| a.len().min(b.len()))
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    use hexcore_ports::model::{ModelStreamDelta, ModelStreamError, ModelStreamPort, StopReason};

    use super::*;

    fn spawn_once_server(response: String) -> (String, thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local_addr");
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
            String::from_utf8_lossy(&buf[..n]).into_owned()
        });
        (format!("http://{addr}/v1"), handle)
    }

    fn read_http_request(stream: &mut std::net::TcpStream) -> String {
        let mut raw = Vec::new();
        let mut buf = [0u8; 4096];
        let mut expected_total: Option<usize> = None;
        while let Ok(n) = stream.read(&mut buf) {
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
            if expected_total.is_none()
                && let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n")
            {
                let headers = String::from_utf8_lossy(&raw[..hdr_end]);
                let content_len = headers
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                expected_total = Some(hdr_end + 4 + content_len);
            }
            if let Some(total) = expected_total
                && raw.len() >= total
            {
                break;
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    fn spawn_seq_server(responses: Vec<String>) -> (String, thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local_addr");
        let handle = thread::spawn(move || {
            let mut reqs = Vec::with_capacity(responses.len());
            for response in responses {
                let (mut stream, _) = listener.accept().expect("accept");
                let req = read_http_request(&mut stream);
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
                reqs.push(req);
            }
            reqs
        });
        (format!("http://{addr}/v1"), handle)
    }

    fn no_retry_policy() -> RetryPolicy {
        RetryPolicy {
            max_capacity_retries: 0,
            base_backoff_ms: 1,
            max_backoff_ms: 10,
            spot_fallback: SpotFallback::None,
        }
    }

    fn sample_prompt(z1: &[u8], z2: &[u8], z3: &[u8]) -> StratifiedPrompt {
        StratifiedPrompt::flat(z1.to_vec(), z2.to_vec(), 1, z3.to_vec(), 256, 1)
    }

    #[test]
    fn streams_fireworks_sse_reasoning_visible_tools_and_usage() {
        let sse = concat!(
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: text/event-stream\r\n",
            "Connection: close\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Fireworks!\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"README.md\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"prompt_tokens_details\":{\"cached_tokens\":80},\"completion_tokens\":25,\"completion_tokens_details\":{\"reasoning_tokens\":10},\"total_tokens\":125}}\n\n",
            "data: [DONE]\n\n"
        );
        let (base_url, handle) = spawn_once_server(sse.to_owned());
        let mut adapter = OpenAiCompatAdapter::new(OpenAiCompatConfig {
            base_url,
            model: FIREWORKS_DEFAULT_MODEL.to_owned(),
            api_key: Some(OpenAiCompatConfig::bearer_secret("fw_test_secret")),
            service_tier: ServiceTier::Standard,
            retry_policy: no_retry_policy(),
            timeout_secs: 5,
        })
        .expect("adapter");

        let prompt = sample_prompt(b"You are HexCore.", b"Say hi.", b"cwd=/repo");
        let deltas: Vec<_> = adapter
            .stream(&prompt)
            .expect("stream")
            .collect::<Result<Vec<_>, _>>()
            .expect("all deltas ok");

        assert_eq!(deltas.len(), 7);
        assert_eq!(
            &deltas[..5],
            &[
                ModelStreamDelta::ReasoningDelta(String::from("think ")),
                ModelStreamDelta::VisibleTextDelta(String::from("Hello ")),
                ModelStreamDelta::VisibleTextDelta(String::from("Fireworks!")),
                ModelStreamDelta::ToolCallFragment {
                    index: 0,
                    call_id: String::from("call_1"),
                    tool_name: String::from("read_file"),
                    json_args_fragment: String::from("{\"path\":\"README.md\"}"),
                },
                ModelStreamDelta::UsageTelemetry {
                    input_tokens: 100,
                    cached_input_tokens: 80,
                    output_tokens: 25,
                    reasoning_tokens: 10,
                    pressure_tokens: 125,
                },
            ]
        );
        assert!(matches!(deltas[5], ModelStreamDelta::StreamTiming { .. }));
        assert_eq!(deltas[6], ModelStreamDelta::Terminal(StopReason::ToolUse));

        let raw_req = handle.join().expect("server thread");
        assert!(raw_req.contains("POST /v1/chat/completions HTTP/1.1"));
        assert!(
            raw_req
                .to_ascii_lowercase()
                .contains("authorization: bearer fw_test_secret")
        );
    }

    #[test]
    fn maps_429_disconnect_and_malformed_frames() {
        let (url_429, h1) = spawn_once_server(
            "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 3\r\nContent-Length: 0\r\n\r\n"
                .to_owned(),
        );
        let mut a1 = OpenAiCompatAdapter::new(OpenAiCompatConfig {
            base_url: url_429,
            model: String::from("m"),
            api_key: None,
            service_tier: ServiceTier::Standard,
            retry_policy: no_retry_policy(),
            timeout_secs: 5,
        })
        .expect("a1");
        let err = a1
            .stream(&sample_prompt(b"s", b"u", b""))
            .err()
            .expect("429");
        assert_eq!(
            err,
            ModelStreamError::RateLimited {
                retry_after_ms: 3000
            }
        );
        let _ = h1.join();

        let (url_eof, h2) = spawn_once_server(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"abc\"}}]}\n\n".to_owned(),
        );
        let mut a2 = OpenAiCompatAdapter::new(OpenAiCompatConfig {
            base_url: url_eof,
            model: String::from("m"),
            api_key: None,
            service_tier: ServiceTier::Standard,
            retry_policy: no_retry_policy(),
            timeout_secs: 5,
        })
        .expect("a2");
        let items: Vec<_> = a2
            .stream(&sample_prompt(b"s", b"u", b""))
            .expect("s")
            .collect();
        assert_eq!(
            items,
            vec![
                Ok(ModelStreamDelta::VisibleTextDelta(String::from("abc"))),
                Err(ModelStreamError::StreamDisconnected {
                    partial_visible_bytes: 3,
                }),
            ]
        );
        let _ = h2.join();

        let (url_bad, h3) = spawn_once_server(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {not-json}\n\n".to_owned(),
        );
        let mut a3 = OpenAiCompatAdapter::new(OpenAiCompatConfig {
            base_url: url_bad,
            model: String::from("m"),
            api_key: None,
            service_tier: ServiceTier::Standard,
            retry_policy: no_retry_policy(),
            timeout_secs: 5,
        })
        .expect("a3");
        let mut stream = a3.stream(&sample_prompt(b"s", b"u", b"")).expect("s");
        assert!(matches!(
            stream.next(),
            Some(Err(ModelStreamError::MalformedProtocolFrame(_)))
        ));
        let _ = h3.join();
    }

    #[test]
    fn rejects_plaintext_bearer_credential_on_non_loopback_host() {
        let err = OpenAiCompatAdapter::new(OpenAiCompatConfig {
            base_url: String::from("http://api.fireworks.ai/inference/v1"),
            model: FIREWORKS_DEFAULT_MODEL.to_owned(),
            api_key: Some(OpenAiCompatConfig::bearer_secret("fw_live_key")),
            service_tier: ServiceTier::Standard,
            retry_policy: no_retry_policy(),
            timeout_secs: 5,
        })
        .err()
        .expect("must fail closed");
        assert!(matches!(
            err,
            ModelStreamError::CredentialBoundaryViolation(_)
        ));
    }

    #[test]
    fn enforces_prefix_cache_immutability_across_turns() {
        let (url, h) = spawn_once_server(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: [DONE]\n\n".to_owned(),
        );
        let mut adapter = OpenAiCompatAdapter::new(OpenAiCompatConfig {
            base_url: url,
            model: String::from("m"),
            api_key: None,
            service_tier: ServiceTier::Standard,
            retry_policy: no_retry_policy(),
            timeout_secs: 5,
        })
        .expect("adapter");
        let _ = adapter
            .stream(&sample_prompt(b"zone1", b"turn1", b"tail1"))
            .expect("first turn")
            .collect::<Vec<_>>();
        let _ = h.join();

        let err = adapter
            .stream(&sample_prompt(b"zone1-mutated", b"turn1", b"tail2"))
            .err()
            .expect("zone1 mutation must fail");
        assert_eq!(
            err,
            ModelStreamError::PrefixCacheMutationViolation {
                zone: "zone1",
                expected_len: 5,
                mismatch_offset: 5,
            }
        );
    }

    #[test]
    fn lists_models_and_suggests_closest_matches() {
        let body = r#"{"object":"list","data":[{"id":"accounts/fireworks/models/nemotron-3-5-lightning-30b-a3b","owned_by":"fireworks"},{"id":"accounts/fireworks/models/deepseek-v4p1-flash-1017","owned_by":"fireworks"}]}"#;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let (url, h) = spawn_once_server(resp);
        let adapter = OpenAiCompatAdapter::new(OpenAiCompatConfig {
            base_url: url,
            model: String::from("m"),
            api_key: Some(OpenAiCompatConfig::bearer_secret("fw_key")),
            service_tier: ServiceTier::Standard,
            retry_policy: no_retry_policy(),
            timeout_secs: 5,
        })
        .expect("adapter");
        let models = adapter.list_models().expect("list_models");
        assert_eq!(models.len(), 2);
        assert_eq!(
            models[0].id,
            "accounts/fireworks/models/deepseek-v4p1-flash-1017"
        );
        assert_eq!(
            models[1].id,
            "accounts/fireworks/models/nemotron-3-5-lightning-30b-a3b"
        );
        let req = h.join().expect("server");
        assert!(req.contains("GET /v1/models HTTP/1.1"));

        let suggestions = suggest_models("deepseek-v3p1", &models, 3);
        assert_eq!(
            suggestions,
            vec![String::from(
                "accounts/fireworks/models/deepseek-v4p1-flash-1017"
            )]
        );
    }

    #[test]
    fn retries_503_spot_without_silent_fallback_and_respects_explicit_fallback() {
        let ok_sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n".to_owned();
        let err_503 =
            "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: 0\r\n\r\n"
                .to_owned();

        // Retry succeeds on attempt 2 while staying on Spot
        let (url1, h1) = spawn_seq_server(vec![err_503.clone(), ok_sse.clone()]);
        let mut a1 = OpenAiCompatAdapter::new(OpenAiCompatConfig {
            base_url: url1,
            model: String::from("m"),
            api_key: None,
            service_tier: ServiceTier::Spot,
            retry_policy: RetryPolicy {
                max_capacity_retries: 2,
                base_backoff_ms: 1,
                max_backoff_ms: 5,
                spot_fallback: SpotFallback::None,
            },
            timeout_secs: 5,
        })
        .expect("a1");
        let deltas: Vec<_> = a1
            .stream(&sample_prompt(b"s", b"u", b""))
            .expect("retry succeeds")
            .collect::<Result<Vec<_>, _>>()
            .expect("ok");
        assert_eq!(
            deltas[0],
            ModelStreamDelta::VisibleTextDelta(String::from("ok"))
        );
        let reqs1 = h1.join().expect("reqs1");
        assert_eq!(reqs1.len(), 2);
        assert!(reqs1[0].contains("\"service_tier\":\"spot\""));
        assert!(reqs1[1].contains("\"service_tier\":\"spot\""));

        // Explicit SpotFallback::Standard drops service_tier after retries exhaust
        let (url2, h2) = spawn_seq_server(vec![err_503, ok_sse]);
        let mut a2 = OpenAiCompatAdapter::new(OpenAiCompatConfig {
            base_url: url2,
            model: String::from("m"),
            api_key: None,
            service_tier: ServiceTier::Spot,
            retry_policy: RetryPolicy {
                max_capacity_retries: 0,
                base_backoff_ms: 1,
                max_backoff_ms: 5,
                spot_fallback: SpotFallback::Standard,
            },
            timeout_secs: 5,
        })
        .expect("a2");
        let _ = a2
            .stream(&sample_prompt(b"s", b"u", b""))
            .expect("fallback succeeds")
            .collect::<Vec<_>>();
        let reqs2 = h2.join().expect("reqs2");
        assert_eq!(reqs2.len(), 2);
        assert!(reqs2[0].contains("\"service_tier\":\"spot\""));
        assert!(!reqs2[1].contains("\"service_tier\""));
    }

    #[test]
    fn structured_port_preserves_reasoning_dialect_affinity_and_pre_send_ttft() {
        let msgs = vec![
            ProjectedMessage::System(String::from("sys")),
            ProjectedMessage::User(String::from("audit")),
            ProjectedMessage::Assistant {
                content: String::new(),
                reasoning_content: Some(String::from("checking tool first")),
                tool_calls: vec![ToolCallRecord {
                    id: String::from("call_1"),
                    name: String::from("read_file_slice"),
                    arguments_json: String::from("{\"path\":\"lib.rs\"}"),
                }],
            },
            ProjectedMessage::Tool {
                tool_call_id: String::from("call_1"),
                name: String::from("read_file_slice"),
                content: String::from("fn ok() {}"),
            },
        ];
        let view = StructuredPromptView {
            tools: vec![ToolSpec {
                name: String::from("read_file_slice"),
                description: String::from("read"),
                parameters_json: String::from("{}"),
            }],
            tool_choice: ToolChoiceMode::None,
            messages: msgs,
        };
        let payload = build_structured_payload(
            "gpt-5-codex",
            &view,
            &ModelDialect::resolve_for_model("nemotron-lightning"),
            512,
            ServiceTier::Standard,
        );
        assert!(payload.contains("\"reasoning_content\":\"checking tool first\""));
        assert!(payload.contains("\"tool_choice\":\"none\""));

        let ok_sse = concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step1\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"prompt_tokens_details\":{\"cached_tokens\":8},\"completion_tokens\":5,\"completion_tokens_details\":{\"reasoning_tokens\":3},\"total_tokens\":15}}\n\n",
            "data: [DONE]\n\n"
        )
        .to_owned();
        let err_429 =
            "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\nContent-Length: 0\r\n\r\n"
                .to_owned();

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let h = thread::spawn(move || {
            let mut captured = Vec::new();
            for resp in [err_429, ok_sse] {
                let (mut stream, _) = listener.accept().expect("accept");
                let req = read_http_request(&mut stream);
                captured.push(req);
                if captured.len() == 2 {
                    thread::sleep(Duration::from_millis(6));
                }
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
            captured
        });

        let mut adapter = OpenAiCompatAdapter::new(OpenAiCompatConfig {
            base_url: format!("http://{addr}/v1"),
            model: String::from("nemotron-lightning"),
            api_key: None,
            service_tier: ServiceTier::Standard,
            retry_policy: RetryPolicy {
                max_capacity_retries: 1,
                base_backoff_ms: 1,
                max_backoff_ms: 5,
                spot_fallback: SpotFallback::None,
            },
            timeout_secs: 5,
        })
        .expect("adapter");
        let mut prompt = sample_prompt(b"sys", b"z2", b"");
        prompt.dialect = ModelDialect::resolve_for_model("nemotron-lightning");
        prompt.session_affinity_key = Some(String::from("sess-affinity-42"));
        prompt.structured = Some(view);

        let mut stream = adapter.stream(&prompt).expect("stream");
        let deltas: Vec<_> = (&mut stream)
            .collect::<Result<Vec<_>, _>>()
            .expect("deltas");
        let timing = deltas.iter().find_map(|d| match d {
            ModelStreamDelta::StreamTiming {
                ttft_ns,
                stream_ns,
                sse_frames,
                capacity_retries,
            } => Some((*ttft_ns, *stream_ns, *sse_frames, *capacity_retries)),
            _ => None,
        });
        let (ttft_ns, stream_ns, sse_frames, capacity_retries) =
            timing.expect("StreamTiming delta");
        assert!(
            ttft_ns >= 4_000_000,
            "pre-send dispatch anchor must include HTTP TTFB ({ttft_ns}ns)"
        );
        assert!(stream_ns >= ttft_ns);
        assert_eq!(sse_frames, 2);
        assert_eq!(capacity_retries, 1);

        let reqs = h.join().expect("reqs");
        assert!(
            reqs[1]
                .to_ascii_lowercase()
                .contains("x-session-affinity: sess-affinity-42")
        );
    }

    #[test]
    fn prefix_check_allows_turn_seals_compaction_rollover_and_session_switches_while_blocking_intra_turn_mutations()
     {
        let mut adapter = OpenAiCompatAdapter::new(OpenAiCompatConfig {
            base_url: String::from("http://127.0.0.1:8000/v1"),
            model: String::from("nemotron-lightning-3p5"),
            api_key: None,
            service_tier: ServiceTier::Standard,
            retry_policy: no_retry_policy(),
            timeout_secs: 5,
        })
        .expect("adapter");

        let nem = ModelDialect::resolve("fireworks", "nemotron-lightning-3p5");
        let make_p =
            |sess: &str, epoch: u64, turn: Option<u64>, sealed_len: usize, z1: &[u8], z2: &[u8]| {
                let mut p = StratifiedPrompt::flat(z1.to_vec(), z2.to_vec(), epoch, vec![], 128, 1);
                p.dialect = nem;
                p.session_affinity_key = Some(sess.to_owned());
                p.active_turn_id = turn;
                p.sealed_zone2_bytes_len = sealed_len;
                p
            };

        // Turn 1 open step 1: baseline U1 + A1(V)
        adapter
            .enforce_prefix_immutability(&make_p("s1", 0, Some(1), 2, b"z1", b"U1A1V"))
            .expect("t1 s1");
        // Same open turn with mutated A1V fails closed.
        assert!(matches!(
            adapter.enforce_prefix_immutability(&make_p("s1", 0, Some(1), 2, b"z1", b"U1A1X")),
            Err(ModelStreamError::PrefixCacheMutationViolation { zone: "zone2", .. })
        ));
        // Turn 1 seals -> Turn 2 begins on folding dialect: A1(V) folds to A1(F), U1 preserved.
        adapter
            .enforce_prefix_immutability(&make_p("s1", 0, Some(2), 8, b"z1", b"U1A1FU2"))
            .expect("t2 after turn seal");
        // Compaction epoch advances 0 -> 1 cleanly.
        adapter
            .enforce_prefix_immutability(&make_p("s1", 1, Some(3), 5, b"z1", b"C1U3"))
            .expect("compaction rollover");
        // Backward compaction epoch fails closed.
        assert!(matches!(
            adapter.enforce_prefix_immutability(&make_p("s1", 0, Some(3), 5, b"z1", b"C1U3")),
            Err(ModelStreamError::PrefixCacheMutationViolation { zone: "zone2", .. })
        ));
        // Switching to a new session resets baselines cleanly even with a different Zone 1.
        adapter
            .enforce_prefix_immutability(&make_p("s2", 0, Some(1), 2, b"z1-task2", b"U1"))
            .expect("multi-session switch");
    }
}
