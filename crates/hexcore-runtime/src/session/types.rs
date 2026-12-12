//! Core session configuration, routing, and trajectory types for [`super::PersistentSession`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use hexcore_kernel::context::{ConvergencePolicy, ModelDialect};
use hexcore_kernel::telemetry::{HarnessInefficiencyClass, ModelInefficiencyClass, TokenBreakdown};
use hexcore_ports::blackboard::SymbolicConstraintSpec;
use hexcore_ports::model::{
    DynCompressionPort, DynDecisionPort, DynDeliberativePort, DynEmbeddingPort, ModelStreamDelta,
    SamplingPolicy, ToolCallRecord, ToolSpec,
};

use crate::hierarchy::ContextHierarchy;
use crate::pricing::PricingSchedule;

/// Default per-step bump arena capacity (`4 MiB`).
pub const DEFAULT_STEP_ARENA_BYTES: usize = 4 * 1024 * 1024;
/// Default cross-step spill store capacity (`8 MiB`).
pub const DEFAULT_SPILL_QUOTA_BYTES: usize = 8 * 1024 * 1024;

/// Multi-capability model router holding object-safe ports for deliberation,
/// structured decisions, span compression, and embeddings.
pub struct ModelRouter<'a> {
    pub deliberative: &'a mut dyn DynDeliberativePort,
    pub decider: Option<&'a mut dyn DynDecisionPort>,
    pub compressor: Option<&'a mut dyn DynCompressionPort>,
    pub embedder: Option<&'a mut dyn DynEmbeddingPort>,
}

impl<'a> ModelRouter<'a> {
    /// Creates a [`ModelRouter`] with the required deliberative streaming port (`O(1)`).
    #[must_use]
    pub fn new(deliberative: &'a mut dyn DynDeliberativePort) -> Self {
        Self {
            deliberative,
            decider: None,
            compressor: None,
            embedder: None,
        }
    }

    /// Attaches an optional structured-decision port (`O(1)`).
    #[must_use]
    pub fn with_decider(mut self, decider: &'a mut dyn DynDecisionPort) -> Self {
        self.decider = Some(decider);
        self
    }

    /// Attaches an optional span-compression port for Phase 2 compaction (`O(1)`).
    #[must_use]
    pub fn with_compressor(mut self, compressor: &'a mut dyn DynCompressionPort) -> Self {
        self.compressor = Some(compressor);
        self
    }

    /// Attaches an optional embedding port (`O(1)`).
    #[must_use]
    pub fn with_embedder(mut self, embedder: &'a mut dyn DynEmbeddingPort) -> Self {
        self.embedder = Some(embedder);
        self
    }
}

/// Output produced by a caller-registered [`ExtraToolHandler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtraToolOutput {
    pub result_json: String,
    pub ok: bool,
    pub schema_error: bool,
}

/// Optional extension point allowing batch harnesses (`xtask eval soak`) to expose
/// auxiliary non-workspace tools (such as `inspect_work_item` or catalog tools)
/// through the single canonical [`SessionDriver`](super::SessionDriver) loop.
pub trait ExtraToolHandler {
    /// Returns extra tool declarations merged into Zone 1.
    fn tool_specs(&self) -> Vec<ToolSpec>;

    /// Handles `tool_name` with `args_json`, or returns `None` to fall through to workspace tools.
    fn execute(&mut self, tool_name: &str, args_json: &str) -> Option<ExtraToolOutput>;
}

/// Bitflags selecting which neurosymbolic mechanisms are active in [`SessionDriver`](super::SessionDriver).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NeurosymbolicArm(pub u8);

impl NeurosymbolicArm {
    pub const BASELINE: Self = Self(0);
    pub const CEGIS_ORACLE: Self = Self(1 << 0);
    pub const RELATIONAL_BLACKBOARD: Self = Self(1 << 1);
    pub const BRANCH_SEARCH: Self = Self(1 << 2);
    pub const CUSTODY_MASK: Self = Self(1 << 3);
    /// Canonical 3-pass grounded semantic transducer: Pass 1 (`QueryPlan` strict JSON Schema),
    /// Pass 2 (confined symbolic pre-grounding + fuzzy/suffix symbol resolution), and Pass 3
    /// (`GroundedReport` strict JSON Schema + deterministic verifier / zero-tool fallback).
    pub const GROUNDED_TRANSDUCER: Self = Self(1 << 4);

    /// Returns `true` when all bits in `flag` are enabled (`O(1)`).
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Combines two arm flag sets (`O(1)`).
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl core::ops::BitOr for NeurosymbolicArm {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

/// Configuration for a single-brain session executed by [`SessionDriver`](super::SessionDriver).
#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub work_item_id: u128,
    pub work_item_label: String,
    pub correlation_id: String,
    pub run_id: String,
    pub domain: String,
    pub source_ref: Option<String>,
    pub system_prompt: String,
    pub user_prompt: String,
    pub posture_label: String,
    pub provider_label: String,
    pub model_label: String,
    pub service_tier_label: String,
    pub dialect: ModelDialect,
    pub convergence_override: Option<ConvergencePolicy>,
    pub max_turns: usize,
    pub max_output_tokens: u32,
    pub usable_input_tokens: u64,
    pub integrity_mode: hexcore_ports::topology::IntegrityMode,
    pub pricing: PricingSchedule,
    pub limit_nusd: u64,
    pub repos: BTreeMap<String, PathBuf>,
    pub allow_write: bool,
    pub sampling: SamplingPolicy,
    pub step_arena_bytes: usize,
    pub spill_quota_bytes: usize,
    pub hierarchy: Option<ContextHierarchy>,
    pub neurosymbolic_arm: NeurosymbolicArm,
    pub symbolic_constraints: SymbolicConstraintSpec,
    pub seed_paths: Vec<String>,
}

impl SessionConfig {
    /// Constructs a [`SessionConfig`] resolving [`ModelDialect`] inside `hexcore-runtime`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        work_item_label: impl Into<String>,
        system_prompt: impl Into<String>,
        user_prompt: impl Into<String>,
        provider_label: impl Into<String>,
        model_label: impl Into<String>,
        max_turns: usize,
        max_output_tokens: u32,
        repos: BTreeMap<String, PathBuf>,
        allow_write: bool,
        llm_fake: bool,
    ) -> Self {
        let provider_str = provider_label.into();
        let model_str = model_label.into();
        let dialect = if llm_fake {
            ModelDialect::generic()
        } else {
            crate::catalog::resolve_model_dialect(&provider_str, &model_str)
        };
        let posture_label = if repos.is_empty() {
            String::from("prompt-only")
        } else if allow_write {
            String::from("workspace-rw")
        } else {
            String::from("workspace-readonly")
        };
        let usable_input_tokens = crate::catalog::default_usable_input_tokens(&model_str);
        let pricing = if llm_fake {
            PricingSchedule::zero()
        } else {
            crate::catalog::default_pricing_for_model(&model_str)
        };
        let label = work_item_label.into();
        Self {
            work_item_id: 1,
            work_item_label: label.clone(),
            correlation_id: format!("corr-{label}"),
            run_id: format!("run-{label}"),
            domain: String::from("session"),
            source_ref: None,
            system_prompt: system_prompt.into(),
            user_prompt: user_prompt.into(),
            posture_label,
            provider_label: provider_str,
            model_label: model_str,
            service_tier_label: String::from("standard"),
            dialect,
            convergence_override: None,
            max_turns: max_turns.max(1),
            max_output_tokens,
            usable_input_tokens,
            integrity_mode: hexcore_ports::topology::IntegrityMode::Development,
            pricing,
            limit_nusd: 0,
            repos,
            allow_write,
            sampling: SamplingPolicy::default(),
            step_arena_bytes: DEFAULT_STEP_ARENA_BYTES,
            spill_quota_bytes: DEFAULT_SPILL_QUOTA_BYTES,
            hierarchy: None,
            neurosymbolic_arm: NeurosymbolicArm::BASELINE,
            symbolic_constraints: SymbolicConstraintSpec::default(),
            seed_paths: Vec::new(),
        }
    }
}

/// Trace of a single executed tool invocation inside a turn.
#[derive(Debug, Clone)]
pub struct ToolExecTrace {
    pub tool_name: String,
    pub arguments_json: String,
    pub result_json: String,
    pub ok: bool,
    pub policy_denied: bool,
    pub duration_ns: u64,
}

/// Per-turn trajectory and telemetry summary.
#[derive(Debug, Clone)]
pub struct TurnTrace {
    pub turn_index: u32,
    pub tokens: TokenBreakdown,
    pub ttft_ns: u64,
    pub stream_ns: u64,
    pub sse_frames: u32,
    pub capacity_retries: u32,
    pub cache_hit_bytes: usize,
    pub model_fingerprint: String,
    pub reasoning_content: String,
    pub visible_output: String,
    pub tool_calls: Vec<ToolCallRecord>,
    pub tool_executions: Vec<ToolExecTrace>,
    pub model_inefficiencies: Vec<ModelInefficiencyClass>,
    pub harness_inefficiencies: Vec<HarnessInefficiencyClass>,
}

/// Complete session execution outcome returned by [`SessionDriver::run`](super::SessionDriver::run).
#[derive(Debug, Clone)]
pub struct SessionOutcome {
    pub status: &'static str,
    pub custody: &'static str,
    pub fidelity: &'static str,
    pub convergence_policy: &'static str,
    pub turns: u64,
    pub tool_calls: u64,
    pub tokens: TokenBreakdown,
    pub verified_citations: u32,
    pub ungrounded_citations: u32,
    pub invalid_citations: u32,
    pub verified_symbols: u32,
    pub ungrounded_symbols: u32,
    pub model_inefficiencies: Vec<ModelInefficiencyClass>,
    pub harness_inefficiencies: Vec<HarnessInefficiencyClass>,
    pub trajectory: Vec<TurnTrace>,
    pub cost_nusd: u64,
    pub wall_ms: u128,
    pub final_visible: String,
    pub verified_read_paths: BTreeSet<String>,
    pub error: Option<String>,
}

/// Streaming delta callback invoked as normalized model deltas arrive.
pub type DeltaCallback<'a> = &'a mut dyn FnMut(&ModelStreamDelta) -> Result<(), String>;

pub(crate) fn failed_outcome(
    custody: &'static str,
    fidelity: &'static str,
    convergence_policy: &'static str,
    err: String,
    wall_ms: u128,
) -> SessionOutcome {
    SessionOutcome {
        status: "error",
        custody,
        fidelity,
        convergence_policy,
        turns: 0,
        tool_calls: 0,
        tokens: TokenBreakdown::default(),
        verified_citations: 0,
        ungrounded_citations: 0,
        invalid_citations: 0,
        verified_symbols: 0,
        ungrounded_symbols: 0,
        model_inefficiencies: Vec::new(),
        harness_inefficiencies: Vec::new(),
        trajectory: Vec::new(),
        cost_nusd: 0,
        wall_ms,
        final_visible: String::new(),
        verified_read_paths: BTreeSet::new(),
        error: Some(err),
    }
}
