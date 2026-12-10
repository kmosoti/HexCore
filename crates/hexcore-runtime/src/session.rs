//! Canonical single-brain multi-turn [`SessionDriver`] and [`ModelRouter`].
//!
//! Routes every CLI (`hexcore run`) and batch evaluation (`xtask eval soak`) workflow
//! through one 9-phase `hexcore_kernel::step` loop, [`CoreState`], [`StepArena`]
//! (reset every step), [`SessionSpillStore`], `PolicyGate`, `adapters/workspace`,
//! [`TelemetryPort`], and `StochasticReceipt` accounting.
//!
//! Time complexity: `O(T * (B_sse + B_slice + B_compaction))` across `T` turns.
//! Space complexity: `O(Q_arena + Q_spill + T * B_msg)` bounded by arena and spill quotas.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::time::Instant;

use hexcore_arena::{SessionSpillStore, StepArena};
use hexcore_kernel::context::{
    ConvergencePolicy, CoreToolDescriptor, DerivedTurnEntry, ModelDialect, ProjectionConfig,
    RuleOverflowPolicy, SessionPrefix, ToolCallPrior, VolatileTail, project_context_in,
};
use hexcore_kernel::epistemic::{DigestAnchor, ObservedLineRange};
use hexcore_kernel::json::{Json, push_json_escaped};
use hexcore_kernel::ledger::{AttemptId, RequestId, SessionEvent, ToolCallId, TurnId, WorkItemId};
use hexcore_kernel::step::{
    CoreInput, CoreState, EffectCommand, InterventionVerdict as KernelVerdict, StepOutcome,
    StepPhase, TokenBudgetSnapshot, step,
};
use hexcore_kernel::telemetry::{
    HarnessInefficiencyClass, ModelInefficiencyClass, TokenBreakdown, TurnClassificationInput,
    classify_turn_inefficiencies,
};
use hexcore_memory::{EpistemicBlackboard, filter_entries_for_compaction};
use hexcore_ports::blackboard::{
    FactBlackboardPort, OracleKind, RelationKind, SymbolicConstraintSpec,
};
use hexcore_ports::compaction::{CompactionRequest, to_structured_wire_prompt};
use hexcore_ports::containment::{GateDecision, OsSandboxPort, PolicyGate, ResolvedArgs};
use hexcore_ports::model::{
    DynCompressionPort, DynDecisionPort, DynDeliberativePort, DynEmbeddingPort, ModelStreamDelta,
    ProjectedMessage, SamplingPolicy, StopReason, ToolCallRecord, ToolChoiceMode, ToolGrammarMode,
    ToolSpec,
};
use hexcore_ports::telemetry::{
    SessionObservation, TelemetryPort, ToolObservation, TurnObservation,
};
use hexcore_ports::verification::sha256_bytes;
use hexcore_sandbox::{LinuxConfinedFs, LinuxOsSandbox};
use hexcore_topology::validate_symbolic_constraints;
use hexcore_verification::extract_counterexample_witness;

use crate::hierarchy::{
    ContextHierarchy, build_deterministic_handoff, execute_verify_milestone,
    verify_milestone_tool_spec, write_handoff_atomic,
};
use crate::pricing::{PricingSchedule, reconcile_budget_nusd, try_reserve_budget_nusd};
use crate::transducer::{
    TransducerIntent, detect_output_integrity_fault, render_grounded_report_markdown,
    resolve_observed_symbol_matches, synthesize_grounded_report, transduce_query_plan,
    verify_grounded_report,
};
use crate::workspace_tools::{
    build_workspace_policy_gate_with_hierarchy, exec_confined_read_slice_raw,
    exec_confined_read_symbol_raw, execute_workspace_tool, is_safe_rel_path, json_error,
    resolve_confined_path, verify_grounded_citations, workspace_tool_specs,
};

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
/// through the single canonical [`SessionDriver`] loop.
pub trait ExtraToolHandler {
    /// Returns extra tool declarations merged into Zone 1.
    fn tool_specs(&self) -> Vec<ToolSpec>;

    /// Handles `tool_name` with `args_json`, or returns `None` to fall through to workspace tools.
    fn execute(&mut self, tool_name: &str, args_json: &str) -> Option<ExtraToolOutput>;
}

/// Bitflags selecting which neurosymbolic mechanisms are active in [`SessionDriver`].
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

/// Configuration for a single-brain session executed by [`SessionDriver`].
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

/// Complete session execution outcome returned by [`SessionDriver::run`].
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

/// Canonical single-brain bounded multi-turn session driver.
pub struct SessionDriver;

impl SessionDriver {
    /// Drives a bounded multi-turn session through all 9 Sans-I/O kernel phases,
    /// `ModelRouter`, per-step `StepArena`, cross-step `SessionSpillStore`, `PolicyGate`,
    /// `WorkspaceTools<LinuxConfinedFs>`, and `TelemetryPort`.
    pub fn run(
        router: &mut ModelRouter<'_>,
        cfg: &SessionConfig,
        spent_nusd: &AtomicU64,
        telemetry: &dyn TelemetryPort,
        extra_tools: Option<&mut dyn ExtraToolHandler>,
        on_delta: Option<DeltaCallback<'_>>,
    ) -> SessionOutcome {
        let mut sandbox = LinuxOsSandbox::default();
        Self::run_with_sandbox(
            router,
            cfg,
            spent_nusd,
            telemetry,
            extra_tools,
            on_delta,
            &mut sandbox,
        )
    }

    /// Drives a one-shot session with an explicit [`OsSandboxPort`] backend (used by offline unit
    /// tests and custom OS sandboxes).
    pub fn run_with_sandbox<S: OsSandboxPort>(
        router: &mut ModelRouter<'_>,
        cfg: &SessionConfig,
        spent_nusd: &AtomicU64,
        telemetry: &dyn TelemetryPort,
        extra_tools: Option<&mut dyn ExtraToolHandler>,
        on_delta: Option<DeltaCallback<'_>>,
        sandbox: &mut S,
    ) -> SessionOutcome {
        let t_start = Instant::now();
        let extra_ref: Option<&dyn ExtraToolHandler> =
            extra_tools.as_deref().map(|h| h as &dyn ExtraToolHandler);
        let mut session = match PersistentSession::open(cfg.clone(), router, extra_ref) {
            Ok(s) => s,
            Err(err) => {
                let conv = cfg
                    .convergence_override
                    .unwrap_or(cfg.dialect.convergence_policy);
                return failed_outcome(
                    cfg.dialect.custody.as_str(),
                    cfg.dialect.fidelity.as_str(),
                    conv.as_str(),
                    err,
                    t_start.elapsed().as_millis(),
                );
            }
        };
        session.run_user_turn(
            &cfg.user_prompt,
            router,
            spent_nusd,
            telemetry,
            extra_tools,
            on_delta,
            sandbox,
        )
    }
}

/// Persistent single-brain session holding one append-only [`CoreState`] /
/// `SessionLedger`, immutable [`SessionPrefix`] (Zone 1), [`StepArena`],
/// [`SessionSpillStore`], and [`PolicyGate`] across multiple interactive human turns.
///
/// Guarantees byte-identical Zone 1 + strictly append-only Zone 2 KV-cache
/// monotonicity across multi-turn human interactions (`hexcore tui`) as well as
/// one-shot runs (`hexcore run`).
pub struct PersistentSession {
    cfg: SessionConfig,
    dialect: ModelDialect,
    convergence: ConvergencePolicy,
    hierarchy: Option<ContextHierarchy>,
    tools: Vec<ToolSpec>,
    z1_prefix: SessionPrefix,
    proj_cfg: ProjectionConfig,
    state: CoreState,
    gate: PolicyGate,
    step_arena: StepArena,
    spill_store: SessionSpillStore,
    active_epoch: u64,
    human_turn_count: u64,
    next_request_id: u128,
    next_tool_num: u64,
    last_pressure: u64,
    prior_cached_read: u64,
    prior_reasoning_present: bool,
    verified_read_paths: BTreeSet<String>,
}

impl PersistentSession {
    /// Opens a persistent session, locking immutable Zone 1 [`SessionPrefix`],
    /// [`CoreState`], [`PolicyGate`], [`StepArena`], and [`SessionSpillStore`] (`O(1)`).
    pub fn open(
        cfg: SessionConfig,
        router: &ModelRouter<'_>,
        extra_tools: Option<&dyn ExtraToolHandler>,
    ) -> Result<Self, String> {
        let mut dialect = cfg.dialect;
        let adapter_desc = *router.deliberative.descriptor();
        if matches!(
            adapter_desc.custody,
            hexcore_kernel::context::ServingCustody::PinnedEngine {
                non_folding_template: true
            }
        ) {
            dialect.custody = adapter_desc.custody;
            dialect.fidelity = adapter_desc.fidelity;
        }
        let convergence = cfg
            .convergence_override
            .unwrap_or(dialect.convergence_policy);

        let hierarchy = cfg.hierarchy.clone();
        let transducer_mode = cfg
            .neurosymbolic_arm
            .contains(NeurosymbolicArm::GROUNDED_TRANSDUCER);
        let mut tools = if transducer_mode || cfg.repos.is_empty() {
            Vec::new()
        } else {
            workspace_tool_specs(cfg.allow_write)
        };
        if !transducer_mode
            && hierarchy
                .as_ref()
                .is_some_and(|h| !h.milestones.is_empty() && h.milestones_rel_path.is_some())
        {
            tools.push(verify_milestone_tool_spec());
        }
        if !transducer_mode && let Some(extra) = extra_tools {
            tools.extend(extra.tool_specs());
        }
        tools.sort_by(|a, b| a.name.cmp(&b.name));

        let mut sys_prompt = cfg.system_prompt.clone();
        if !cfg.repos.is_empty() {
            let aliases: Vec<&str> = cfg.repos.keys().map(String::as_str).collect();
            if aliases.len() == 1 {
                sys_prompt.push_str(&format!(
                    " Registered `--repo` alias: `{}` (`repo` defaults to `{}` when omitted; cite files as `{}:<rel_path>`).",
                    aliases[0], aliases[0], aliases[0]
                ));
            } else {
                sys_prompt.push_str(&format!(
                    " Registered `--repo` aliases: {} (pass `repo` explicitly; cite files as `<alias>:<rel_path>`).",
                    aliases.join(", ")
                ));
            }
            if dialect.tool_call_prior == ToolCallPrior::SerialPrior {
                sys_prompt.push_str(
                    " Use `read_batch` to read multiple discovered files per turn rather than issuing single-file serial turns.",
                );
            }
        }

        let core_tools: Vec<CoreToolDescriptor> = tools
            .iter()
            .map(|t| CoreToolDescriptor {
                name: t.name.clone(),
                canonical_schema_json: t.parameters_json.clone(),
            })
            .collect();
        let rule_layers: Vec<&str> = match &hierarchy {
            Some(h) => h
                .zone1_rule_layers()
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect(),
            None => Vec::new(),
        };
        let z1_prefix = SessionPrefix::new(
            sys_prompt,
            cfg.posture_label.clone(),
            &rule_layers,
            RuleOverflowPolicy::ClampUtf8Boundary,
            core_tools,
            Vec::new(),
        )
        .map_err(|e| format!("session prefix build failed: {e:?}"))?;

        let proj_cfg = ProjectionConfig {
            target_domain: dialect.signature_domain,
            origin_domain: dialect.signature_domain,
            require_intra_turn_reasoning: false,
            fold_sealed_reasoning: dialect.user_msg_folds_prior_reasoning,
            inline_tool_token_cap: 16_384,
            shadow_bytes_per_token: 3,
        };

        let gate = build_workspace_policy_gate_with_hierarchy(
            &cfg.repos,
            cfg.allow_write,
            hierarchy.as_ref(),
        );
        let step_arena = StepArena::new(cfg.step_arena_bytes.max(64 * 1024), true)
            .map_err(|e| format!("step arena init failed: {e}"))?;
        let spill_store = SessionSpillStore::new(cfg.spill_quota_bytes.max(64 * 1024))
            .map_err(|e| format!("spill store init failed: {e}"))?;
        let state = CoreState::new(WorkItemId(cfg.work_item_id), 8);

        Ok(Self {
            cfg,
            dialect,
            convergence,
            hierarchy,
            tools,
            z1_prefix,
            proj_cfg,
            state,
            gate,
            step_arena,
            spill_store,
            active_epoch: 0,
            human_turn_count: 0,
            next_request_id: 0,
            next_tool_num: 1,
            last_pressure: 0,
            prior_cached_read: 0,
            prior_reasoning_present: false,
            verified_read_paths: BTreeSet::new(),
        })
    }

    /// Executes one human turn (up to `cfg.max_turns` inner tool steps) against the
    /// persistent append-only [`CoreState`] and `SessionLedger`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_user_turn<S: OsSandboxPort>(
        &mut self,
        user_text: &str,
        router: &mut ModelRouter<'_>,
        spent_nusd: &AtomicU64,
        telemetry: &dyn TelemetryPort,
        mut extra_tools: Option<&mut dyn ExtraToolHandler>,
        mut on_delta: Option<DeltaCallback<'_>>,
        sandbox: &mut S,
    ) -> SessionOutcome {
        let t_start = Instant::now();
        let cfg = &self.cfg;
        let dialect = self.dialect;
        let convergence = self.convergence;
        let custody_str = dialect.custody.as_str();
        let fidelity_str = dialect.fidelity.as_str();
        let conv_str = convergence.as_str();

        if self.state.phase != StepPhase::Phase1DeduplicateFence {
            let _ = kernel_step(&mut self.state, CoreInput::UserAbort);
        }

        self.human_turn_count = self.human_turn_count.saturating_add(1);
        self.next_request_id = self.next_request_id.saturating_add(1);
        let bb_enabled = cfg
            .neurosymbolic_arm
            .contains(NeurosymbolicArm::RELATIONAL_BLACKBOARD);
        let transducer_enabled = cfg
            .neurosymbolic_arm
            .contains(NeurosymbolicArm::GROUNDED_TRANSDUCER);
        let mut blackboard = EpistemicBlackboard::new();

        let base_user_text = if self.human_turn_count == 1 {
            match self
                .hierarchy
                .as_ref()
                .and_then(|h| h.handoff_markdown.as_deref())
                .filter(|s| !s.trim().is_empty())
            {
                Some(handoff) => {
                    format!("[Prior Session Handoff]\n{}\n\n{user_text}", handoff.trim())
                }
                None => user_text.to_owned(),
            }
        } else {
            user_text.to_owned()
        };

        let mut transducer_tokens = TokenBreakdown::default();
        let mut transducer_cost = 0u64;
        let mut plan_extra_files: Vec<String> = Vec::new();
        let mut plan_extra_symbols: Vec<String> = Vec::new();
        let mut skip_pregrounding = false;
        if transducer_enabled
            && let Some(decider) = router.decider.as_deref_mut()
            && let Ok((plan, usage)) = transduce_query_plan(
                decider,
                &base_user_text,
                &cfg.seed_paths,
                dialect,
                self.next_request_id as u64,
            )
        {
            transducer_tokens.accum_assign(&usage);
            let p1_cost =
                cfg.pricing
                    .cost_nusd(usage.billed_input, usage.cached_read, usage.billed_output);
            transducer_cost = transducer_cost.saturating_add(p1_cost);
            reconcile_budget_nusd(spent_nusd, cfg.limit_nusd, 0, p1_cost);
            plan_extra_files = plan.target_files;
            plan_extra_symbols = plan.target_symbols;
            if plan.intent == TransducerIntent::Chat
                && cfg.seed_paths.is_empty()
                && plan_extra_files.is_empty()
            {
                skip_pregrounding = true;
            }
        }

        let initial_user_text = if transducer_enabled
            && !skip_pregrounding
            && !cfg.repos.is_empty()
            && (!cfg.seed_paths.is_empty() || !plan_extra_files.is_empty())
        {
            run_grounded_transducer_pregrounding(
                &base_user_text,
                cfg,
                &plan_extra_files,
                &plan_extra_symbols,
                &mut self.gate,
                &mut self.verified_read_paths,
                &mut blackboard,
            )
        } else {
            base_user_text
        };
        let grounded_prompt_snapshot = initial_user_text.clone();

        if let Err(err) = kernel_step(
            &mut self.state,
            CoreInput::Submit {
                request_id: RequestId(self.next_request_id),
                turn_id: TurnId(self.human_turn_count),
                text: initial_user_text,
            },
        ) {
            return failed_outcome(
                custody_str,
                fidelity_str,
                conv_str,
                err,
                t_start.elapsed().as_millis(),
            );
        }

        let hierarchy = &mut self.hierarchy;
        let tools = &self.tools;
        let z1_prefix = &self.z1_prefix;
        let proj_cfg = &self.proj_cfg;
        let state = &mut self.state;
        let gate = &mut self.gate;
        let step_arena = &mut self.step_arena;
        let spill_store = &mut self.spill_store;
        let active_epoch = &mut self.active_epoch;
        let last_pressure = &mut self.last_pressure;
        let prior_cached_read = &mut self.prior_cached_read;
        let prior_reasoning_present = &mut self.prior_reasoning_present;
        let verified_read_paths = &mut self.verified_read_paths;
        let next_tool_num = &mut self.next_tool_num;

        let mut turns = 0u64;
        let mut total_tool_calls = 0u64;
        let mut session_tokens = transducer_tokens;
        let mut task_cost = transducer_cost;
        let mut final_visible = String::new();
        let mut last_stop_reason = StopReason::EndTurn;
        let mut last_err: Option<String> = None;
        let mut seen_tool_sigs: BTreeSet<(String, String)> = BTreeSet::new();
        let mut seen_reads: BTreeSet<String> = BTreeSet::new();
        let mut trajectory = Vec::new();
        let mut sess_model_ineff = Vec::new();
        let mut sess_harness_ineff = Vec::new();
        let mut verified_citations = 0u32;
        let mut ungrounded_citations = 0u32;
        let mut invalid_citations = 0u32;
        let mut verified_symbols = 0u32;
        let mut ungrounded_symbols = 0u32;
        let mut pinned_work_item_json: Option<String> = None;
        let mut shadow_delta_bytes: usize = 0;

        let desired_turn_reserve = cfg.pricing.cost_nusd(32_768, 0, 4_096).max(1);
        let min_turn_reserve = cfg.pricing.cost_nusd(4_096, 0, 512).max(1);
        let max_turns = cfg.max_turns.max(1);

        let mut transducer_completed = false;
        if transducer_enabled
            && !verified_read_paths.is_empty()
            && let Some(decider) = router.decider.as_deref_mut()
        {
            let default_alias = cfg
                .repos
                .keys()
                .next()
                .map(String::as_str)
                .unwrap_or("repo");
            let repair_attempts = max_turns.min(3);
            let mut cex_note: Option<String> = None;
            for attempt in 0..repair_attempts {
                let attempt_id = self
                    .next_request_id
                    .saturating_mul(100)
                    .saturating_add(attempt as u128 + 10) as u64;
                match synthesize_grounded_report(
                    decider,
                    &grounded_prompt_snapshot,
                    cex_note.as_deref(),
                    dialect,
                    cfg.max_output_tokens,
                    attempt_id,
                ) {
                    Ok((report, usage, _raw)) => {
                        turns += 1;
                        session_tokens.accum_assign(&usage);
                        let p3_cost = cfg.pricing.cost_nusd(
                            usage.billed_input,
                            usage.cached_read,
                            usage.billed_output,
                        );
                        task_cost = task_cost.saturating_add(p3_cost);
                        reconcile_budget_nusd(spent_nusd, cfg.limit_nusd, 0, p3_cost);

                        let violations = verify_grounded_report(
                            &report,
                            verified_read_paths,
                            blackboard.observed_identifiers(),
                            default_alias,
                        );
                        let rendered = render_grounded_report_markdown(&report, default_alias);
                        let (vc, uc, ic) =
                            verify_grounded_citations(&rendered, &cfg.repos, verified_read_paths);
                        verified_citations = vc;
                        ungrounded_citations = uc;
                        invalid_citations = ic;
                        let sym_audit = blackboard.audit_report_symbols(&rendered);
                        verified_symbols = sym_audit.verified_symbols.len() as u32;
                        ungrounded_symbols = sym_audit.ungrounded_symbols.len() as u32;
                        final_visible = rendered.clone();
                        last_stop_reason = StopReason::EndTurn;

                        let _ = telemetry.record_turn(&TurnObservation {
                            correlation_id: cfg.correlation_id.clone(),
                            run_id: cfg.run_id.clone(),
                            work_item_id: cfg.work_item_label.clone(),
                            provider: cfg.provider_label.clone(),
                            model: cfg.model_label.clone(),
                            service_tier: cfg.service_tier_label.clone(),
                            turn_index: attempt as u32,
                            step_phase: String::from("GroundedTransducerPass3"),
                            prefix_digest: z1_prefix.prefix_hash,
                            prefix_digest_changed: false,
                            tokens: usage,
                            ttft_ns: 0,
                            stream_ns: 0,
                            sse_frames: 1,
                            capacity_retries: 0,
                            visible_output_chars: rendered.len(),
                            reasoning_chars: 0,
                            reasoning_preserved_in_payload: false,
                            tool_calls_emitted: 0,
                            stop_reason: String::from("EndTurn"),
                            model_inefficiencies: Vec::new(),
                            harness_inefficiencies: Vec::new(),
                        });
                        trajectory.push(TurnTrace {
                            turn_index: attempt as u32,
                            tokens: usage,
                            ttft_ns: 0,
                            stream_ns: 0,
                            sse_frames: 1,
                            capacity_retries: 0,
                            cache_hit_bytes: 0,
                            model_fingerprint: decider.model_fingerprint().to_owned(),
                            reasoning_content: String::new(),
                            visible_output: rendered,
                            tool_calls: Vec::new(),
                            tool_executions: Vec::new(),
                            model_inefficiencies: Vec::new(),
                            harness_inefficiencies: Vec::new(),
                        });

                        if violations.is_empty() {
                            transducer_completed = true;
                            break;
                        }
                        let joined = violations.join("; ");
                        let witness = hexcore_ports::blackboard::CounterexampleWitness::bounded(
                            OracleKind::SymbolicConstraint,
                            String::from("GROUNDED_REPORT_VIOLATION"),
                            None,
                            None,
                            &joined,
                            None,
                            true,
                        );
                        let _ = blackboard.record_counterexample(
                            String::from("grounded_transducer_verifier"),
                            witness,
                        );
                        cex_note = Some(joined);
                    }
                    Err(_) => {
                        // Gracefully fall back to the zero-tool deliberative stream loop when
                        // the endpoint rejects strict JSON Schema or times out.
                        break;
                    }
                }
            }
            if !transducer_completed && !final_visible.is_empty() {
                // Keep the best Pass 3 attempt if all repair retries exhausted without error.
                transducer_completed = true;
            }
        }

        for turn_idx in 0..if transducer_completed { 0 } else { max_turns } {
            let Some(reserved_nusd) = try_reserve_budget_nusd(
                spent_nusd,
                cfg.limit_nusd,
                desired_turn_reserve,
                min_turn_reserve,
            ) else {
                last_err = Some(String::from("budget_ceiling_reached"));
                break;
            };
            turns += 1;
            let was_active = state.has_active_lease();
            let epoch = *active_epoch;
            if let Err(err) = drive_pre_inference_phases(
                state,
                router,
                step_arena,
                proj_cfg,
                z1_prefix,
                epoch,
                cfg.usable_input_tokens,
                last_pressure,
                &mut shadow_delta_bytes,
                (turn_idx + 1) as u64,
                verified_read_paths,
                cfg,
                bb_enabled.then_some(&blackboard),
                pinned_work_item_json.as_deref(),
                &mut session_tokens,
                &mut task_cost,
                spent_nusd,
            ) {
                reconcile_budget_nusd(spent_nusd, cfg.limit_nusd, reserved_nusd, 0);
                last_err = Some(err);
                break;
            }
            if !was_active && state.has_active_lease() {
                *active_epoch += 1;
            }

            let mut tail = VolatileTail {
                active_checklist: hierarchy
                    .as_ref()
                    .and_then(ContextHierarchy::render_active_checklist),
                ..VolatileTail::default()
            };
            let is_terminal_turn = turn_idx + 1 == max_turns && turn_idx > 0;
            let use_vendor_tool_choice_none = is_terminal_turn
                && match convergence {
                    ConvergencePolicy::ToolChoiceNone => true,
                    ConvergencePolicy::TwoStageEscalation => {
                        dialect.honors_tool_choice_none && !dialect.tool_choice_mutates_prefix
                    }
                    ConvergencePolicy::ToolResultNotice | ConvergencePolicy::ProseUserNotice => {
                        false
                    }
                };
            let detach_tools_for_synthesis = is_terminal_turn
                && convergence == ConvergencePolicy::TwoStageEscalation
                && !use_vendor_tool_choice_none
                && dialect.supports_toolless_synthesis_turn;
            let escalate_terminal_user = is_terminal_turn
                && (convergence == ConvergencePolicy::ProseUserNotice
                    || (convergence == ConvergencePolicy::TwoStageEscalation
                        && !use_vendor_tool_choice_none));
            let notice_text = build_final_turn_notice(verified_read_paths);
            if escalate_terminal_user {
                tail.steering_feedback
                    .push(format!("[System Notice: {notice_text}]"));
            }

            let turn_tools = if detach_tools_for_synthesis {
                Vec::new()
            } else {
                tools.clone()
            };
            let tool_choice = if use_vendor_tool_choice_none {
                ToolChoiceMode::None
            } else {
                ToolChoiceMode::Auto
            };
            let tool_grammar = if use_vendor_tool_choice_none {
                ToolGrammarMode::None
            } else {
                ToolGrammarMode::Auto
            };

            let prompt = {
                let ctx = match project_context_in(
                    &state.ledger,
                    z1_prefix,
                    state.active_turn,
                    state.turn_status,
                    tail,
                    proj_cfg,
                    &*step_arena,
                ) {
                    Ok(c) => c,
                    Err(e) => {
                        reconcile_budget_nusd(spent_nusd, cfg.limit_nusd, reserved_nusd, 0);
                        last_err = Some(format!("project_context_in failed: {e:?}"));
                        break;
                    }
                };

                to_structured_wire_prompt(
                    &ctx,
                    turn_tools,
                    tool_choice,
                    dialect,
                    Some(cfg.run_id.clone()),
                    cfg.max_output_tokens,
                    (turn_idx + 1) as u64,
                )
            };
            if let Err(err) = step_arena.reset() {
                reconcile_budget_nusd(spent_nusd, cfg.limit_nusd, reserved_nusd, 0);
                last_err = Some(format!("step_arena reset failed: {err}"));
                break;
            }

            let reasoning_preserved = !*prior_reasoning_present
                || prompt.structured.as_ref().is_some_and(|v| {
                    v.messages.iter().any(|m| {
                        matches!(
                            m,
                            ProjectedMessage::Assistant {
                                reasoning_content: Some(rc),
                                ..
                            } if !rc.is_empty()
                        )
                    })
                });

            let stream =
                match router
                    .deliberative
                    .stream_turn_dyn(&prompt, tool_grammar, cfg.sampling)
                {
                    Ok(s) => s,
                    Err(e) => {
                        reconcile_budget_nusd(spent_nusd, cfg.limit_nusd, reserved_nusd, 0);
                        last_err = Some(format!("stream_start: {e:?}"));
                        break;
                    }
                };

            let mut visible = String::new();
            let mut reasoning = String::new();
            let mut tool_acc: BTreeMap<u16, ToolCallRecord> = BTreeMap::new();
            let mut turn_tokens = TokenBreakdown::default();
            let mut stop_reason = StopReason::EndTurn;
            let mut stop_reason_str = String::from("EndTurn");
            let mut ttft_ns = 0u64;
            let mut stream_ns = 0u64;
            let mut sse_frames = 0u32;
            let mut capacity_retries = 0u32;
            let mut cache_hit_bytes = 0usize;
            let mut model_fingerprint = router.deliberative.model_fingerprint().to_owned();
            let mut saw_usage_telemetry = false;

            for item_delta in stream {
                match item_delta {
                    Ok(delta) => {
                        match &delta {
                            ModelStreamDelta::ReasoningDelta(r) => reasoning.push_str(r),
                            ModelStreamDelta::VisibleTextDelta(v) => visible.push_str(v),
                            ModelStreamDelta::ToolCallFragment {
                                index,
                                call_id,
                                tool_name,
                                json_args_fragment,
                            } => {
                                let entry =
                                    tool_acc.entry(*index).or_insert_with(|| ToolCallRecord {
                                        id: String::new(),
                                        name: String::new(),
                                        arguments_json: String::new(),
                                    });
                                if !call_id.is_empty() {
                                    entry.id = call_id.clone();
                                }
                                if !tool_name.is_empty() && entry.name != *tool_name {
                                    entry.name.push_str(tool_name);
                                }
                                entry.arguments_json.push_str(json_args_fragment);
                            }
                            ModelStreamDelta::UsageTelemetry {
                                input_tokens,
                                cached_input_tokens,
                                output_tokens,
                                reasoning_tokens,
                                pressure_tokens,
                            } => {
                                saw_usage_telemetry = true;
                                turn_tokens = TokenBreakdown::from_provider_usage(
                                    *input_tokens,
                                    *cached_input_tokens,
                                    *output_tokens,
                                    *reasoning_tokens,
                                );
                                *last_pressure = *pressure_tokens;
                                shadow_delta_bytes = 0;
                            }
                            ModelStreamDelta::StreamTiming {
                                ttft_ns: t,
                                stream_ns: s,
                                sse_frames: f,
                                capacity_retries: r,
                            } => {
                                ttft_ns = *t;
                                stream_ns = *s;
                                sse_frames = *f;
                                capacity_retries = *r;
                            }
                            ModelStreamDelta::TurnSealed(receipt) => {
                                turn_tokens = receipt.usage;
                                ttft_ns = receipt.timing.ttft_ns;
                                stream_ns = receipt.timing.stream_ns;
                                sse_frames = receipt.timing.sse_frames;
                                capacity_retries = receipt.timing.capacity_retries;
                                cache_hit_bytes = receipt.cache_hit_bytes;
                                model_fingerprint = receipt.model_fingerprint.to_string();
                                stop_reason = receipt.output.clone();
                                stop_reason_str = format_stop_reason(&receipt.output);
                                if !saw_usage_telemetry {
                                    *last_pressure = receipt
                                        .usage
                                        .billed_input
                                        .saturating_add(receipt.usage.billed_output);
                                    shadow_delta_bytes = 0;
                                }
                            }
                            ModelStreamDelta::Terminal(reason) => {
                                stop_reason = reason.clone();
                                stop_reason_str = format_stop_reason(reason);
                            }
                        }
                        if let Some(cb) = on_delta.as_deref_mut()
                            && let Err(cb_err) = cb(&delta)
                        {
                            last_err = Some(cb_err);
                            break;
                        }
                    }
                    Err(e) => {
                        last_err = Some(format!("stream_delta: {e:?}"));
                        break;
                    }
                }
            }

            let mut calls: Vec<ToolCallRecord> = tool_acc
                .into_values()
                .enumerate()
                .map(|(i, mut c)| {
                    if c.id.is_empty() {
                        c.id = format!("call_{}_{}_{}", cfg.work_item_label, turn_idx, i);
                    }
                    c
                })
                .collect();

            let mut spurious_detached_tool_call = false;
            if detach_tools_for_synthesis && !calls.is_empty() {
                spurious_detached_tool_call = true;
                if !visible.trim().is_empty() {
                    calls.clear();
                }
            }

            session_tokens.accum_assign(&turn_tokens);
            let turn_cost = cfg.pricing.cost_nusd(
                turn_tokens.billed_input,
                turn_tokens.cached_read,
                turn_tokens.billed_output,
            );
            task_cost = task_cost.saturating_add(turn_cost);
            reconcile_budget_nusd(spent_nusd, cfg.limit_nusd, reserved_nusd, turn_cost);

            if last_err.is_some() {
                break;
            }

            let attempt_id = AttemptId((turn_idx + 1) as u32);
            if (!visible.is_empty() || !reasoning.is_empty())
                && let Err(err) = kernel_step(
                    state,
                    CoreInput::ModelDelta {
                        attempt_id,
                        reasoning_delta: (!reasoning.is_empty()).then_some(reasoning.clone()),
                        visible_delta: (!visible.is_empty()).then_some(visible.clone()),
                    },
                )
            {
                last_err = Some(err);
                break;
            }

            let proposed: Vec<(ToolCallId, String, String)> = calls
                .iter()
                .map(|c| {
                    let id = ToolCallId(*next_tool_num);
                    *next_tool_num += 1;
                    (id, c.name.clone(), c.arguments_json.clone())
                })
                .collect();
            if let Err(err) = kernel_step(
                state,
                CoreInput::ModelStreamFinished {
                    attempt_id,
                    proposed_tools: proposed.clone(),
                },
            ) {
                last_err = Some(err);
                break;
            }

            if calls.is_empty() {
                let (vc, uc, ic) =
                    verify_grounded_citations(&visible, &cfg.repos, verified_read_paths);
                verified_citations = vc;
                ungrounded_citations = uc;
                invalid_citations = ic;
                let sym_audit = blackboard.audit_report_symbols(&visible);
                verified_symbols = sym_audit.verified_symbols.len() as u32;
                ungrounded_symbols = sym_audit.ungrounded_symbols.len() as u32;
                final_visible = visible.clone();
                last_stop_reason = stop_reason.clone();

                let integrity_fault =
                    detect_output_integrity_fault(&visible, &stop_reason, transducer_enabled);
                let transducer_repair_limit = max_turns.min(3);
                let needs_transducer_repair = transducer_enabled
                    && (turn_idx + 1 < transducer_repair_limit)
                    && (!sym_audit.ungrounded_symbols.is_empty()
                        || ic > 0
                        || integrity_fault.is_some());

                let steer_payload = if needs_transducer_repair {
                    let bad_syms: Vec<&str> = sym_audit
                        .ungrounded_symbols
                        .iter()
                        .take(10)
                        .map(String::as_str)
                        .collect();
                    let mut cex_msg =
                        String::from("[COUNTEREXAMPLE] Your draft violated grounded evidence:");
                    if !bad_syms.is_empty() {
                        cex_msg.push_str(&format!(" ungrounded_symbols=[{}]", bad_syms.join(", ")));
                    }
                    if ic > 0 {
                        cex_msg.push_str(&format!(" invalid_citations={ic}"));
                    }
                    if let Some(fault) = integrity_fault {
                        cex_msg.push_str(&format!(" output_integrity_fault={fault}"));
                    }
                    cex_msg.push_str(
                        ". Rewrite a concise, complete technical synthesis citing ONLY verified `<alias>:<rel_path>` files and ONLY real symbol names present in the grounded evidence above. Remove all fabricated symbols, stay within the output token budget, and do NOT emit `<tool_call>` tags or `read_batch` pseudocode.",
                    );
                    let witness = hexcore_ports::blackboard::CounterexampleWitness::bounded(
                        OracleKind::SymbolicConstraint,
                        String::from("GROUNDING_VIOLATION"),
                        None,
                        None,
                        &cex_msg,
                        None,
                        true,
                    );
                    let _ = blackboard.record_counterexample(
                        String::from("grounded_transducer_verifier"),
                        witness,
                    );
                    Some((
                        RequestId(
                            self.next_request_id
                                .saturating_mul(1_000)
                                .saturating_add(turn_idx as u128 + 1),
                        ),
                        cex_msg,
                    ))
                } else {
                    None
                };

                let completion_verified = steer_payload.is_none();
                if let Err(err) = kernel_step(
                    state,
                    CoreInput::InboxChecked {
                        steer: steer_payload,
                        completion_verified,
                    },
                ) {
                    last_err = Some(err);
                    break;
                }

                let (model_ineff, mut harness_ineff) =
                    classify_turn_inefficiencies(&TurnClassificationInput {
                        turn_index: turn_idx as u32,
                        tokens: turn_tokens,
                        prior_cached_read: *prior_cached_read,
                        visible_output_chars: visible.len(),
                        tool_calls_emitted: u32::from(spurious_detached_tool_call),
                        repeated_tool_signature_count: 0,
                        redundant_read_count: 0,
                        citation_failure: ic > 0,
                        prefix_digest_changed: false,
                        prior_reasoning_present: *prior_reasoning_present,
                        reasoning_preserved_in_payload: reasoning_preserved,
                        tool_choice_none_requested: tool_choice == ToolChoiceMode::None
                            || spurious_detached_tool_call,
                        ..TurnClassificationInput::default()
                    });
                let receipt = telemetry.record_turn(&TurnObservation {
                    correlation_id: cfg.correlation_id.clone(),
                    run_id: cfg.run_id.clone(),
                    work_item_id: cfg.work_item_label.clone(),
                    provider: cfg.provider_label.clone(),
                    model: cfg.model_label.clone(),
                    service_tier: cfg.service_tier_label.clone(),
                    turn_index: turn_idx as u32,
                    step_phase: format!("{:?}", state.phase),
                    prefix_digest: z1_prefix.prefix_hash,
                    prefix_digest_changed: false,
                    tokens: turn_tokens,
                    ttft_ns,
                    stream_ns,
                    sse_frames,
                    capacity_retries,
                    visible_output_chars: visible.len(),
                    reasoning_chars: reasoning.len(),
                    reasoning_preserved_in_payload: reasoning_preserved,
                    tool_calls_emitted: 0,
                    stop_reason: stop_reason_str,
                    model_inefficiencies: model_ineff.clone(),
                    harness_inefficiencies: harness_ineff.clone(),
                });
                if receipt.dropped_backpressure {
                    harness_ineff.push(HarnessInefficiencyClass::ChannelBackpressure);
                }
                if !receipt.accepted && receipt.error.is_some() {
                    harness_ineff.push(HarnessInefficiencyClass::SpindleCustodyError);
                }
                push_unique(&mut sess_model_ineff, &model_ineff);
                push_unique(&mut sess_harness_ineff, &harness_ineff);
                trajectory.push(TurnTrace {
                    turn_index: turn_idx as u32,
                    tokens: turn_tokens,
                    ttft_ns,
                    stream_ns,
                    sse_frames,
                    capacity_retries,
                    cache_hit_bytes,
                    model_fingerprint,
                    reasoning_content: reasoning,
                    visible_output: visible,
                    tool_calls: Vec::new(),
                    tool_executions: Vec::new(),
                    model_inefficiencies: model_ineff,
                    harness_inefficiencies: harness_ineff,
                });
                if completion_verified {
                    break;
                }
                *prior_cached_read = turn_tokens.cached_read;
                *prior_reasoning_present = false;
                continue;
            }

            let this_turn_had_reasoning = !reasoning.is_empty();
            let mut repeated_sigs = 0u32;
            let mut redundant_reads = 0u32;
            let mut policy_denied_count = 0u32;
            let mut schema_failed = false;
            let mut turn_execs = Vec::with_capacity(calls.len());
            let inject_notice_in_last_tool =
                convergence == ConvergencePolicy::ToolResultNotice && turn_idx + 2 == max_turns;
            let inject_budget_in_last_tool =
                convergence == ConvergencePolicy::TwoStageEscalation && turn_idx + 1 < max_turns;

            for (c_idx, ((tc_id, _, _), call)) in proposed.iter().zip(calls.iter()).enumerate() {
                if !seen_tool_sigs.insert((call.name.clone(), call.arguments_json.clone())) {
                    repeated_sigs += 1;
                }
                if matches!(call.name.as_str(), "read_slice" | "read_file_slice")
                    && !seen_reads.insert(call.arguments_json.clone())
                {
                    redundant_reads += 1;
                }

                let tool_t0 = Instant::now();
                let decision = gate.evaluate(ResolvedArgs {
                    tool_name: call.name.clone(),
                    call_id: format!("call_{}", tc_id.0),
                    canonical_json: call.arguments_json.clone(),
                });

                let (result_json, tool_ok, policy_denied, err_code) = match decision {
                    GateDecision::Denied { rule_id, reason } => {
                        policy_denied_count += 1;
                        let combined_reason = format!("{rule_id}: {reason}");
                        match kernel_step(
                            state,
                            CoreInput::InterventionResolved {
                                tool_call_id: *tc_id,
                                verdict: KernelVerdict::Deny {
                                    reason: combined_reason.clone(),
                                },
                            },
                        ) {
                            Ok(out) if out.next_phase == StepPhase::Phase9VerifySealReclaim => {
                                if let Err(err) = kernel_step(
                                    state,
                                    CoreInput::InboxChecked {
                                        steer: None,
                                        completion_verified: false,
                                    },
                                ) {
                                    last_err = Some(err);
                                    break;
                                }
                            }
                            Ok(_) => {}
                            Err(err) => {
                                last_err = Some(err);
                                break;
                            }
                        }
                        let mut preview =
                            String::from("{\"ok\":false,\"error\":\"policy_denied\",\"reason\":");
                        push_json_escaped(&mut preview, &combined_reason);
                        preview.push('}');
                        (preview, false, true, Some(rule_id))
                    }
                    GateDecision::Guided { notes } => {
                        policy_denied_count += 1;
                        let feedback: String = notes
                            .iter()
                            .map(|n| format!("{}: {}", n.handler_id, n.message))
                            .collect::<Vec<_>>()
                            .join("; ");
                        match kernel_step(
                            state,
                            CoreInput::InterventionResolved {
                                tool_call_id: *tc_id,
                                verdict: KernelVerdict::Guide {
                                    feedback: feedback.clone(),
                                },
                            },
                        ) {
                            Ok(out) if out.next_phase == StepPhase::Phase9VerifySealReclaim => {
                                if let Err(err) = kernel_step(
                                    state,
                                    CoreInput::InboxChecked {
                                        steer: None,
                                        completion_verified: false,
                                    },
                                ) {
                                    last_err = Some(err);
                                    break;
                                }
                            }
                            Ok(_) => {}
                            Err(err) => {
                                last_err = Some(err);
                                break;
                            }
                        }
                        let mut preview = String::from(
                            "{\"ok\":false,\"error\":\"intervention_guided\",\"feedback\":",
                        );
                        push_json_escaped(&mut preview, &feedback);
                        preview.push('}');
                        (
                            preview,
                            false,
                            true,
                            Some(String::from("intervention_guided")),
                        )
                    }
                    GateDecision::ConfirmPending {
                        rule_id,
                        prompt: confirm_prompt,
                        ..
                    } => {
                        policy_denied_count += 1;
                        if let Err(err) = kernel_step(
                            state,
                            CoreInput::InterventionResolved {
                                tool_call_id: *tc_id,
                                verdict: KernelVerdict::Confirm {
                                    prompt_digest: [0u8; 32],
                                },
                            },
                        ) {
                            last_err = Some(err);
                            break;
                        }
                        if let Err(err) = kernel_step(
                            state,
                            CoreInput::PreExecClaimPersisted {
                                tool_call_id: *tc_id,
                            },
                        ) {
                            last_err = Some(err);
                            break;
                        }
                        last_err = Some(format!("confirm_required ({rule_id}): {confirm_prompt}"));
                        (
                            json_error(&format!("confirm_required ({rule_id}): {confirm_prompt}")),
                            false,
                            true,
                            Some(rule_id),
                        )
                    }
                    GateDecision::Cleared { args, proof } => {
                        if let Err(err) = kernel_step(
                            state,
                            CoreInput::InterventionResolved {
                                tool_call_id: *tc_id,
                                verdict: KernelVerdict::Proceed,
                            },
                        ) {
                            last_err = Some(err);
                            break;
                        }
                        let claim_out = match kernel_step(
                            state,
                            CoreInput::PreExecClaimPersisted {
                                tool_call_id: *tc_id,
                            },
                        ) {
                            Ok(o) => o,
                            Err(err) => {
                                last_err = Some(err);
                                break;
                            }
                        };
                        debug_assert!(
                            claim_out
                                .effects
                                .iter()
                                .any(|e| matches!(e, EffectCommand::DispatchSandboxedTool { .. }))
                        );

                        let lease_proof = match state.lease.validate_active_epoch(state.lease.epoch)
                        {
                            Ok(p) => p,
                            Err(e) => {
                                last_err = Some(format!("active lease proof unavailable: {e:?}"));
                                break;
                            }
                        };

                        let constraint_err = if cfg
                            .neurosymbolic_arm
                            .contains(NeurosymbolicArm::CUSTODY_MASK)
                            && !cfg.symbolic_constraints.is_empty()
                        {
                            validate_symbolic_constraints(
                                &cfg.symbolic_constraints,
                                &args.canonical_json,
                            )
                            .err()
                        } else {
                            None
                        };

                        if let Some(witness) = constraint_err {
                            let _ = blackboard
                                .record_counterexample(call.name.clone(), witness.clone());
                            let _ = blackboard.derive_fixpoint();
                            let err_msg =
                                format!("{}: {}", witness.error_code, witness.minimal_message);
                            let res = json_error(&err_msg);
                            let _ = step_arena.reset();
                            if let Err(err) = kernel_step(
                                state,
                                CoreInput::ToolResult {
                                    tool_call_id: *tc_id,
                                    inline_preview: res.clone(),
                                    handle_ref: None,
                                    requires_offload: false,
                                    is_error: true,
                                },
                            ) {
                                last_err = Some(err);
                                break;
                            }
                            if let Err(err) = kernel_step(state, CoreInput::AfterHooksSettled) {
                                last_err = Some(err);
                                break;
                            }
                            if let Err(err) = kernel_step(
                                state,
                                CoreInput::InboxChecked {
                                    steer: None,
                                    completion_verified: false,
                                },
                            ) {
                                last_err = Some(err);
                                break;
                            }
                            shadow_delta_bytes = shadow_delta_bytes
                                .saturating_add(res.len())
                                .saturating_add(call.arguments_json.len());
                            (res, false, true, Some(witness.error_code))
                        } else {
                            let (mut res, ok, schema_err) = if call.name == "verify_milestone"
                                && let Some(h) = hierarchy
                            {
                                match LinuxConfinedFs::new(&h.context_root) {
                                    Ok(mut h_fs) => {
                                        let (out_json, ok) = execute_verify_milestone(
                                            &mut h_fs,
                                            sandbox,
                                            h,
                                            cfg.integrity_mode,
                                            &args.canonical_json,
                                            &lease_proof,
                                            proof,
                                            |op| match gate.evaluate(ResolvedArgs {
                                                tool_name: String::from(op),
                                                call_id: format!("gate_{}_{op}", tc_id.0),
                                                canonical_json: String::from("{}"),
                                            }) {
                                                GateDecision::Cleared { proof: cp, .. } => Ok(cp),
                                                other => Err(format!(
                                                    "verify_milestone gate denied by PolicyGate: {other:?}"
                                                )),
                                            },
                                        );
                                        (out_json, ok, false)
                                    }
                                    Err(e) => (
                                        json_error(&format!("hierarchy confined fs failed: {e:?}")),
                                        false,
                                        false,
                                    ),
                                }
                            } else if let Some(extra) = extra_tools.as_deref_mut()
                                && let Some(out) = extra.execute(&call.name, &args.canonical_json)
                            {
                                if call.name == "inspect_work_item" && out.ok {
                                    if pinned_work_item_json.is_some() && bb_enabled {
                                        (
                                            String::from(
                                                "{\"ok\":true,\"dedup_unchanged\":true,\"note\":\"Work-item metadata and seed_paths are already preserved in your context above; proceed directly to unread files, read_symbol, or final synthesis.\"}",
                                            ),
                                            true,
                                            false,
                                        )
                                    } else {
                                        if pinned_work_item_json.is_none() {
                                            pinned_work_item_json = Some(out.result_json.clone());
                                        }
                                        (out.result_json, out.ok, out.schema_error)
                                    }
                                } else {
                                    (out.result_json, out.ok, out.schema_error)
                                }
                            } else {
                                let default_roots = hierarchy
                                    .as_ref()
                                    .map(|h| h.allowed_paths.as_slice())
                                    .unwrap_or(&[]);
                                let mut extra_idx = 0u32;
                                execute_workspace_tool(
                                    &call.name,
                                    &args.canonical_json,
                                    &cfg.repos,
                                    default_roots,
                                    hierarchy.as_ref(),
                                    step_arena,
                                    spill_store,
                                    sandbox,
                                    &lease_proof,
                                    proof,
                                    || {
                                        extra_idx += 1;
                                        match gate.evaluate(ResolvedArgs {
                                            tool_name: call.name.clone(),
                                            call_id: format!("call_{}_run_{extra_idx}", tc_id.0),
                                            canonical_json: args.canonical_json.clone(),
                                        }) {
                                            GateDecision::Cleared { proof: cp, .. } => Ok(cp),
                                            other => Err(format!(
                                                "extra probe run denied by PolicyGate: {other:?}"
                                            )),
                                        }
                                    },
                                    verified_read_paths,
                                    cfg.usable_input_tokens,
                                )
                            };
                            if let Err(err) = step_arena.reset() {
                                last_err = Some(format!("step_arena reset failed: {err}"));
                                break;
                            }

                            if let Some(delta) = update_blackboard_after_tool(
                                &mut blackboard,
                                &cfg.repos,
                                &call.name,
                                &args.canonical_json,
                                &mut res,
                                ok,
                                bb_enabled,
                            ) && bb_enabled
                            {
                                if !res.is_empty() {
                                    res.push('\n');
                                }
                                res.push_str(&delta);
                            }
                            if schema_err {
                                schema_failed = true;
                            }
                            if inject_notice_in_last_tool && c_idx + 1 == calls.len() {
                                append_tool_result_notice(&mut res, &notice_text);
                            } else if inject_budget_in_last_tool && c_idx + 1 == calls.len() {
                                append_turn_budget_telemetry(&mut res, turn_idx + 1, max_turns);
                            }
                            if let Err(err) = kernel_step(
                                state,
                                CoreInput::ToolResult {
                                    tool_call_id: *tc_id,
                                    inline_preview: res.clone(),
                                    handle_ref: None,
                                    requires_offload: false,
                                    is_error: !ok,
                                },
                            ) {
                                last_err = Some(err);
                                break;
                            }
                            if let Err(err) = kernel_step(state, CoreInput::AfterHooksSettled) {
                                last_err = Some(err);
                                break;
                            }
                            if let Err(err) = kernel_step(
                                state,
                                CoreInput::InboxChecked {
                                    steer: None,
                                    completion_verified: false,
                                },
                            ) {
                                last_err = Some(err);
                                break;
                            }
                            shadow_delta_bytes = shadow_delta_bytes
                                .saturating_add(res.len())
                                .saturating_add(call.arguments_json.len());
                            (res, ok, false, (!ok).then(|| String::from("tool_error")))
                        }
                    }
                };

                let tool_ns = tool_t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
                total_tool_calls += 1;
                let tool_receipt = telemetry.record_tool(&ToolObservation {
                    correlation_id: cfg.correlation_id.clone(),
                    run_id: cfg.run_id.clone(),
                    work_item_id: cfg.work_item_label.clone(),
                    turn_index: turn_idx as u32,
                    call_index: c_idx as u32,
                    tool_name: call.name.clone(),
                    arguments_json: call.arguments_json.clone(),
                    ok: tool_ok,
                    policy_denied,
                    duration_ns: tool_ns,
                    result_bytes: result_json.len(),
                    error_code: err_code,
                });
                if tool_receipt.dropped_backpressure {
                    sess_harness_ineff.push(HarnessInefficiencyClass::ChannelBackpressure);
                } else if !tool_receipt.accepted {
                    sess_harness_ineff.push(HarnessInefficiencyClass::SpindleCustodyError);
                }
                turn_execs.push(ToolExecTrace {
                    tool_name: call.name.clone(),
                    arguments_json: call.arguments_json.clone(),
                    result_json,
                    ok: tool_ok,
                    policy_denied,
                    duration_ns: tool_ns,
                });
                if last_err.is_some() {
                    break;
                }
            }

            let (model_ineff, mut harness_ineff) =
                classify_turn_inefficiencies(&TurnClassificationInput {
                    turn_index: turn_idx as u32,
                    tokens: turn_tokens,
                    prior_cached_read: *prior_cached_read,
                    visible_output_chars: visible.len(),
                    tool_calls_emitted: calls.len() as u32,
                    repeated_tool_signature_count: repeated_sigs,
                    redundant_read_count: redundant_reads,
                    citation_failure: false,
                    prefix_digest_changed: false,
                    prior_reasoning_present: *prior_reasoning_present,
                    reasoning_preserved_in_payload: reasoning_preserved,
                    policy_denied_count,
                    schema_validation_failed: schema_failed,
                    tool_choice_none_requested: tool_choice == ToolChoiceMode::None
                        || spurious_detached_tool_call,
                    ..TurnClassificationInput::default()
                });

            let receipt = telemetry.record_turn(&TurnObservation {
                correlation_id: cfg.correlation_id.clone(),
                run_id: cfg.run_id.clone(),
                work_item_id: cfg.work_item_label.clone(),
                provider: cfg.provider_label.clone(),
                model: cfg.model_label.clone(),
                service_tier: cfg.service_tier_label.clone(),
                turn_index: turn_idx as u32,
                step_phase: format!("{:?}", state.phase),
                prefix_digest: z1_prefix.prefix_hash,
                prefix_digest_changed: false,
                tokens: turn_tokens,
                ttft_ns,
                stream_ns,
                sse_frames,
                capacity_retries,
                visible_output_chars: visible.len(),
                reasoning_chars: reasoning.len(),
                reasoning_preserved_in_payload: reasoning_preserved,
                tool_calls_emitted: calls.len() as u32,
                stop_reason: stop_reason_str,
                model_inefficiencies: model_ineff.clone(),
                harness_inefficiencies: harness_ineff.clone(),
            });
            if receipt.dropped_backpressure {
                harness_ineff.push(HarnessInefficiencyClass::ChannelBackpressure);
            }
            push_unique(&mut sess_model_ineff, &model_ineff);
            push_unique(&mut sess_harness_ineff, &harness_ineff);
            trajectory.push(TurnTrace {
                turn_index: turn_idx as u32,
                tokens: turn_tokens,
                ttft_ns,
                stream_ns,
                sse_frames,
                capacity_retries,
                cache_hit_bytes,
                model_fingerprint,
                reasoning_content: reasoning,
                visible_output: visible,
                tool_calls: calls,
                tool_executions: turn_execs,
                model_inefficiencies: model_ineff,
                harness_inefficiencies: harness_ineff,
            });
            if last_err.is_some() {
                break;
            }
            *prior_cached_read = turn_tokens.cached_read;
            *prior_reasoning_present = this_turn_had_reasoning;
        }

        let elapsed = t_start.elapsed();
        let final_integrity_fault =
            detect_output_integrity_fault(&final_visible, &last_stop_reason, transducer_enabled);
        let status = if last_err.is_none()
            && !final_visible.trim().is_empty()
            && final_integrity_fault.is_none()
        {
            "ok"
        } else if last_err.is_none() {
            "partial"
        } else {
            "error"
        };
        let duration_ns = elapsed.as_nanos().min(u128::from(u64::MAX)) as u64;
        let cost_micro_usd = task_cost / 1_000;
        let session_receipt = telemetry.record_session(&SessionObservation {
            correlation_id: cfg.correlation_id.clone(),
            run_id: cfg.run_id.clone(),
            work_item_id: cfg.work_item_label.clone(),
            source_ref: cfg.source_ref.clone(),
            domain: cfg.domain.clone(),
            provider: cfg.provider_label.clone(),
            model: cfg.model_label.clone(),
            ok: status == "ok",
            turns: turns as u32,
            tool_calls: total_tool_calls as u32,
            duration_ns,
            tokens: session_tokens,
            verified_citations,
            invalid_citations,
            cost_micro_usd,
            model_inefficiencies: sess_model_ineff.clone(),
            harness_inefficiencies: sess_harness_ineff.clone(),
            error: last_err.clone(),
        });
        if session_receipt.dropped_backpressure {
            sess_harness_ineff.push(HarnessInefficiencyClass::ChannelBackpressure);
        } else if !session_receipt.accepted {
            sess_harness_ineff.push(HarnessInefficiencyClass::SpindleCustodyError);
        }

        let mut outcome = SessionOutcome {
            status,
            custody: custody_str,
            fidelity: fidelity_str,
            convergence_policy: conv_str,
            turns,
            tool_calls: total_tool_calls,
            tokens: session_tokens,
            verified_citations,
            ungrounded_citations,
            invalid_citations,
            verified_symbols,
            ungrounded_symbols,
            model_inefficiencies: sess_model_ineff,
            harness_inefficiencies: sess_harness_ineff,
            trajectory,
            cost_nusd: task_cost,
            wall_ms: elapsed.as_millis(),
            final_visible,
            verified_read_paths: verified_read_paths.clone(),
            error: last_err,
        };

        if let Some(h) = hierarchy.as_ref() {
            let comp_summary = compress_handoff_summary(
                router,
                state,
                step_arena,
                proj_cfg,
                z1_prefix,
                cfg,
                &mut outcome.tokens,
                &mut outcome.cost_nusd,
                spent_nusd,
            );
            let handoff_md =
                build_deterministic_handoff(Some(h), user_text, &outcome, comp_summary.as_deref());
            if let Err(err) =
                write_handoff_atomic(&h.context_root, &h.handoff_rel_path, &handoff_md)
            {
                eprintln!("hexcore hierarchy warning: failed to write handoff: {err}");
            }
        }

        outcome
    }
}

#[allow(clippy::too_many_arguments)]
fn compress_handoff_summary(
    router: &mut ModelRouter<'_>,
    state: &CoreState,
    step_arena: &mut StepArena,
    proj_cfg: &ProjectionConfig,
    z1_prefix: &SessionPrefix,
    cfg: &SessionConfig,
    session_tokens: &mut TokenBreakdown,
    task_cost: &mut u64,
    spent_nusd: &AtomicU64,
) -> Option<String> {
    let compressor = router.compressor.as_deref_mut()?;
    let branch = state.ledger.active_branch();
    let last_rec = branch.last()?;
    let (epoch, prior_summary, events_to_fold) = {
        let ctx = project_context_in(
            &state.ledger,
            z1_prefix,
            state.active_turn,
            state.turn_status,
            VolatileTail::default(),
            proj_cfg,
            &*step_arena,
        )
        .ok()?;
        let mut prior = None;
        let mut fold = Vec::new();
        for entry in ctx.zone2_entries {
            match entry {
                DerivedTurnEntry::CompactionSummary { summary_utf8, .. } => {
                    prior = Some(summary_utf8);
                }
                other => fold.push(other),
            }
        }
        (ctx.cache_breakpoint.compaction_epoch, prior, fold)
    };
    let _ = step_arena.reset();
    let req = CompactionRequest {
        epoch,
        covered_through_event: last_rec.id,
        covered_through_seq: last_rec.seq,
        prior_summary: prior_summary.as_deref(),
        events_to_fold: &events_to_fold,
        target_max_tokens: 200,
        sampling: cfg.sampling,
    };
    let receipt = compressor.compress_span_dyn(req).ok()?;
    session_tokens.accum_assign(&receipt.usage);
    let comp_cost = cfg.pricing.cost_nusd(
        receipt.usage.billed_input,
        receipt.usage.cached_read,
        receipt.usage.billed_output,
    );
    *task_cost = task_cost.saturating_add(comp_cost);
    reconcile_budget_nusd(spent_nusd, cfg.limit_nusd, 0, comp_cost);
    Some(receipt.output.summary_utf8)
}

fn format_stop_reason(reason: &StopReason) -> String {
    match reason {
        StopReason::EndTurn => String::from("EndTurn"),
        StopReason::ToolUse => String::from("ToolUse"),
        StopReason::MaxTokens => String::from("MaxTokens"),
        StopReason::UserAborted => String::from("UserAborted"),
        StopReason::Fault(s) => format!("Fault:{s}"),
    }
}

fn kernel_step(state: &mut CoreState, input: CoreInput) -> Result<StepOutcome, String> {
    step(state, input).map_err(|e| format!("kernel_step_error: {e:?}"))
}

#[allow(clippy::too_many_arguments)]
fn drive_pre_inference_phases(
    state: &mut CoreState,
    router: &mut ModelRouter<'_>,
    step_arena: &mut StepArena,
    proj_cfg: &ProjectionConfig,
    z1_prefix: &SessionPrefix,
    epoch: u64,
    usable_input_tokens: u64,
    last_pressure: &mut u64,
    shadow_delta_bytes: &mut usize,
    turn_seq: u64,
    verified_reads: &BTreeSet<String>,
    cfg: &SessionConfig,
    blackboard: Option<&EpistemicBlackboard>,
    pinned_work_item: Option<&str>,
    session_tokens: &mut TokenBreakdown,
    task_cost: &mut u64,
    spent_nusd: &AtomicU64,
) -> Result<(), String> {
    let mut lease_out = kernel_step(
        state,
        CoreInput::LeaseReady {
            epoch,
            budget: TokenBudgetSnapshot {
                usable_input_tokens,
                pressure_tokens: *last_pressure,
                shadow_delta_tokens: (*shadow_delta_bytes as u64).div_ceil(3),
            },
        },
    )?;

    if lease_out
        .effects
        .contains(&EffectCommand::RunSyncCompactionOrRollover)
    {
        let summary_event = perform_sync_compaction_rollover(
            state,
            router,
            step_arena,
            proj_cfg,
            z1_prefix,
            *last_pressure,
            verified_reads,
            cfg,
            blackboard,
            pinned_work_item,
            session_tokens,
            task_cost,
            spent_nusd,
        )?;
        lease_out = kernel_step(
            state,
            CoreInput::CompactionSettled {
                compacted_summary_event: Some(summary_event),
            },
        )?;
        *last_pressure = (*last_pressure / 4).max(1);
        *shadow_delta_bytes = 0;
    }

    if !lease_out
        .effects
        .contains(&EffectCommand::ProjectStratifiedContext)
    {
        return Err(String::from(
            "kernel omitted ProjectStratifiedContext effect in Phase 2/3",
        ));
    }

    let proj_out = kernel_step(
        state,
        CoreInput::ContextProjected {
            zone1_prefix_hash: z1_prefix.prefix_hash,
            zone2_tail_seq: turn_seq,
        },
    )?;
    if !proj_out
        .effects
        .contains(&EffectCommand::RunBeforeModelHooks)
    {
        return Err(String::from(
            "kernel omitted RunBeforeModelHooks effect in Phase 3",
        ));
    }

    let pre_out = kernel_step(state, CoreInput::PreModelCleared)?;
    if !pre_out.effects.contains(&EffectCommand::StreamModel) {
        return Err(String::from("kernel omitted StreamModel effect in Phase 4"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn perform_sync_compaction_rollover(
    state: &mut CoreState,
    router: &mut ModelRouter<'_>,
    step_arena: &mut StepArena,
    proj_cfg: &ProjectionConfig,
    z1_prefix: &SessionPrefix,
    pressure_tokens: u64,
    verified_reads: &BTreeSet<String>,
    cfg: &SessionConfig,
    blackboard: Option<&EpistemicBlackboard>,
    pinned_work_item: Option<&str>,
    session_tokens: &mut TokenBreakdown,
    task_cost: &mut u64,
    spent_nusd: &AtomicU64,
) -> Result<hexcore_kernel::ledger::EventId, String> {
    let branch = state.ledger.active_branch();
    let Some(last_rec) = branch.last() else {
        return Err(String::from("cannot compact empty ledger branch"));
    };
    let covered_id = last_rec.id;
    let covered_seq = last_rec.seq;
    let bb_cap = ((cfg.usable_input_tokens as usize) / 2).clamp(1_024, 3_072);
    let bb_slice = blackboard
        .map(|bb| bb.project_zone3_slice(bb_cap))
        .filter(|s| !s.is_empty());

    if let Some(compressor) = router.compressor.as_deref_mut() {
        let (comp_epoch, prior_summary, events_to_fold) = {
            let ctx = project_context_in(
                &state.ledger,
                z1_prefix,
                state.active_turn,
                state.turn_status,
                VolatileTail::default(),
                proj_cfg,
                &*step_arena,
            )
            .map_err(|e| format!("compaction projection failed: {e:?}"))?;

            let mut prior = None;
            let mut fold = Vec::new();
            for entry in ctx.zone2_entries {
                match entry {
                    DerivedTurnEntry::CompactionSummary { summary_utf8, .. } => {
                        prior = Some(summary_utf8);
                    }
                    other => fold.push(other),
                }
            }
            (
                ctx.cache_breakpoint.compaction_epoch.saturating_add(1),
                prior,
                fold,
            )
        };
        step_arena
            .reset()
            .map_err(|e| format!("step_arena reset failed during compaction: {e}"))?;

        let filtered_fold = if blackboard.is_some() {
            Some(filter_entries_for_compaction(&events_to_fold, true))
        } else {
            None
        };
        let req = CompactionRequest {
            epoch: comp_epoch,
            covered_through_event: covered_id,
            covered_through_seq: covered_seq,
            prior_summary: prior_summary.as_deref(),
            events_to_fold: filtered_fold.as_deref().unwrap_or(&events_to_fold),
            target_max_tokens: 2_048,
            sampling: cfg.sampling,
        };
        if let Ok(receipt) = compressor.compress_span_dyn(req) {
            session_tokens.accum_assign(&receipt.usage);
            let comp_cost = cfg.pricing.cost_nusd(
                receipt.usage.billed_input,
                receipt.usage.cached_read,
                receipt.usage.billed_output,
            );
            *task_cost = task_cost.saturating_add(comp_cost);
            reconcile_budget_nusd(spent_nusd, cfg.limit_nusd, 0, comp_cost);
            let mut summary = receipt.output.summary_utf8;
            if let Some(meta) = pinned_work_item {
                summary.push_str(&format!(
                    "\nPinned work-item metadata (already retrieved via inspect_work_item — do NOT call inspect_work_item again): {meta}"
                ));
            }
            if let Some(ref slice) = bb_slice {
                summary.push_str(BLACKBOARD_ROLLOVER_HEADER);
                summary.push_str(slice);
            }
            return state
                .append_compaction_rollover(
                    receipt.output.covered_through_event,
                    summary,
                    pressure_tokens,
                )
                .map_err(|e| format!("compaction rollover failed: {e:?}"));
        }
    }

    let mut objective = String::new();
    let mut settled_count = 0usize;
    for rec in &branch {
        match &rec.kind {
            SessionEvent::UserMessage { content } if objective.is_empty() => {
                objective = content.chars().take(512).collect();
            }
            SessionEvent::ToolCallSettled { .. } => {
                settled_count += 1;
            }
            _ => {}
        }
    }
    let reads: Vec<&str> = verified_reads.iter().map(String::as_str).take(64).collect();
    let mut summary_text = format!(
        "Objective: {objective}\nFolded tool settlements: {settled_count}\nVerified read paths: [{}]",
        reads.join(", ")
    );
    if let Some(meta) = pinned_work_item {
        summary_text.push_str(&format!(
            "\nPinned work-item metadata (already retrieved via inspect_work_item — do NOT call inspect_work_item again): {meta}"
        ));
    }
    if let Some(slice) = bb_slice {
        summary_text.push_str(BLACKBOARD_ROLLOVER_HEADER);
        summary_text.push_str(&slice);
    }
    state
        .append_compaction_rollover(covered_id, summary_text, pressure_tokens)
        .map_err(|e| format!("compaction rollover failed: {e:?}"))
}

fn append_tool_result_notice(result_json: &mut String, notice: &str) {
    let trimmed = result_json.trim_end();
    if let Some(prefix) = trimmed.strip_suffix('}') {
        let mut rebuilt = String::with_capacity(prefix.len() + notice.len() + 32);
        rebuilt.push_str(prefix);
        if !prefix.trim_end().ends_with('{') {
            rebuilt.push(',');
        }
        rebuilt.push_str("\"harness_notice\":");
        push_json_escaped(&mut rebuilt, notice);
        rebuilt.push('}');
        *result_json = rebuilt;
    } else {
        result_json.push_str("\n[Harness Notice: ");
        result_json.push_str(notice);
        result_json.push(']');
    }
}

fn append_turn_budget_telemetry(result_json: &mut String, used_turns: usize, max_turns: usize) {
    let remaining_tool_turns = max_turns.saturating_sub(used_turns).saturating_sub(1);
    let snippet = format!(
        "\"turn_budget\":{{\"used\":{used_turns},\"max\":{max_turns},\"remaining_tool_turns\":{remaining_tool_turns}}}"
    );
    let trimmed = result_json.trim_end();
    if let Some(prefix) = trimmed.strip_suffix('}') {
        let mut rebuilt = String::with_capacity(prefix.len() + snippet.len() + 4);
        rebuilt.push_str(prefix);
        if !prefix.trim_end().ends_with('{') {
            rebuilt.push(',');
        }
        rebuilt.push_str(&snippet);
        rebuilt.push('}');
        *result_json = rebuilt;
    } else {
        result_json.push_str(&format!(
            "\n[Turn Budget: used={used_turns} max={max_turns} remaining_tool_turns={remaining_tool_turns}]"
        ));
    }
}

const FINAL_TURN_NOTICE: &str = "Final turn reached. Do NOT emit any tool_calls on this turn; synthesize your complete grounded report now citing observed `<alias>:<relative_path>` files.";

fn build_final_turn_notice(verified_reads: &BTreeSet<String>) -> String {
    if verified_reads.is_empty() {
        return String::from(FINAL_TURN_NOTICE);
    }
    let list: Vec<&str> = verified_reads.iter().map(String::as_str).take(64).collect();
    format!(
        "{FINAL_TURN_NOTICE} Cite ONLY `<alias>:<relative_path>` files from your verified read set in this session: [{}]. Never cite unread or guessed paths.",
        list.join(", ")
    )
}

fn push_unique<T: Copy + PartialEq>(dst: &mut Vec<T>, src: &[T]) {
    for &item in src {
        if !dst.contains(&item) {
            dst.push(item);
        }
    }
}

fn failed_outcome(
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

fn extract_prompt_code_identifiers(prompt: &str) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for raw in prompt.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if raw.len() < 4 {
            continue;
        }
        let has_underscore = raw.contains('_');
        let upper_count = raw.bytes().filter(u8::is_ascii_uppercase).count();
        let lower_count = raw.bytes().filter(u8::is_ascii_lowercase).count();
        let is_pascal =
            raw.as_bytes()[0].is_ascii_uppercase() && upper_count >= 2 && lower_count >= 1;
        if (has_underscore || is_pascal) && seen.insert(raw.to_owned()) {
            out.push(raw.to_owned());
        }
    }
    out
}

/// Deterministic symbolic HTN pre-grounding for `NeurosymbolicArm::GROUNDED_TRANSDUCER`:
/// reads confined `seed_paths` (plus Pass 1 `extra_files`) through `PolicyGate`, populates
/// `EpistemicBlackboard` SPO triples and bottom-up Datalog closure, resolves exact and
/// suffix/substring symbol matches (`verify_milestone` -> `execute_verify_milestone`), and
/// assembles a bounded grounded evidence packet (`O(S * B_file + Q * (|I| + B_sym))`).
fn run_grounded_transducer_pregrounding(
    user_text: &str,
    cfg: &SessionConfig,
    extra_files: &[String],
    extra_symbols: &[String],
    gate: &mut PolicyGate,
    verified_read_paths: &mut BTreeSet<String>,
    blackboard: &mut EpistemicBlackboard,
) -> String {
    let default_alias = cfg
        .repos
        .keys()
        .next()
        .map(String::as_str)
        .unwrap_or("repo");
    let mut target_paths: Vec<String> =
        Vec::with_capacity(cfg.seed_paths.len() + extra_files.len());
    let mut seed_set: BTreeSet<String> = BTreeSet::new();
    for raw in cfg.seed_paths.iter().chain(extra_files.iter()) {
        let cleaned = raw
            .trim()
            .strip_prefix(&format!("{default_alias}:"))
            .unwrap_or(raw.trim());
        if !cleaned.is_empty() && is_safe_rel_path(cleaned) && seed_set.insert(cleaned.to_owned()) {
            target_paths.push(cleaned.to_owned());
        }
    }

    for (idx, rel_path) in target_paths.iter().enumerate() {
        let mut start_line = 1usize;
        for win in 0..3 {
            let end_line = start_line + 159;
            let mut args = String::from("{\"repo\":");
            push_json_escaped(&mut args, default_alias);
            args.push_str(",\"rel_path\":");
            push_json_escaped(&mut args, rel_path);
            args.push_str(&format!(
                ",\"start_line\":{start_line},\"end_line\":{end_line}}}"
            ));

            let decision = gate.evaluate(ResolvedArgs {
                tool_name: String::from("read_slice"),
                call_id: format!("transducer_read_{idx}_{win}"),
                canonical_json: args.clone(),
            });
            if !matches!(decision, GateDecision::Cleared { .. }) {
                break;
            }
            let (mut res, ok, _) =
                exec_confined_read_slice_raw(&args, &cfg.repos, verified_read_paths);
            if !ok {
                break;
            }
            let _ = update_blackboard_after_tool(
                blackboard,
                &cfg.repos,
                "read_slice",
                &args,
                &mut res,
                true,
                false,
            );
            let Ok(parsed) = Json::parse(&res) else {
                break;
            };
            let actual_end = parsed
                .field("end_line")
                .and_then(Json::as_u64_lenient)
                .unwrap_or(0) as usize;
            let total_lines = parsed
                .field("total_lines")
                .and_then(Json::as_u64_lenient)
                .unwrap_or(0) as usize;
            if actual_end == 0 || actual_end >= total_lines {
                break;
            }
            start_line = actual_end + 1;
        }
    }
    let _ = blackboard.derive_fixpoint();

    let evidence_budget =
        ((cfg.usable_input_tokens as usize).saturating_mul(3) / 2).clamp(1_536, 4_200);
    let mut symbol_excerpts = String::new();
    let mut candidate_syms: Vec<String> = Vec::new();
    let mut seen_cand: BTreeSet<String> = BTreeSet::new();
    for sym in extra_symbols
        .iter()
        .cloned()
        .chain(extract_prompt_code_identifiers(user_text))
    {
        if seen_cand.insert(sym.clone()) {
            candidate_syms.push(sym);
        }
    }

    let mut extracted = 0usize;
    let mut resolved_seen: BTreeSet<String> = BTreeSet::new();
    for raw_sym in candidate_syms {
        if extracted >= 6 || symbol_excerpts.len() >= evidence_budget {
            break;
        }
        let mut resolved_syms =
            resolve_observed_symbol_matches(&raw_sym, blackboard.observed_identifiers(), 2);
        if resolved_syms.is_empty() && raw_sym.len() >= 4 {
            // Deep-file fallback: query `read_symbol` directly for symbols defined past
            // the initial bounded slice window (e.g., > 480 lines into a seed file).
            resolved_syms.push(raw_sym.clone());
        }
        for sym in resolved_syms {
            if extracted >= 6 || symbol_excerpts.len() >= evidence_budget {
                break;
            }
            if !resolved_seen.insert(sym.clone()) {
                continue;
            }
            let mut args = String::from("{\"repo\":");
            push_json_escaped(&mut args, default_alias);
            args.push_str(",\"symbol\":");
            push_json_escaped(&mut args, &sym);
            args.push_str(",\"max_matches\":2}");
            let decision = gate.evaluate(ResolvedArgs {
                tool_name: String::from("read_symbol"),
                call_id: format!("transducer_sym_{extracted}"),
                canonical_json: args.clone(),
            });
            if !matches!(decision, GateDecision::Cleared { .. }) {
                continue;
            }
            let (res, ok, _) =
                exec_confined_read_symbol_raw(&args, &cfg.repos, verified_read_paths);
            if !ok {
                continue;
            }
            let Ok(parsed) = Json::parse(&res) else {
                continue;
            };
            let Some(matches) = parsed.field("matches").and_then(Json::as_array) else {
                continue;
            };
            for m in matches {
                let Some(m_path) = m.field("rel_path").and_then(Json::as_str) else {
                    continue;
                };
                if !seed_set.contains(m_path) {
                    continue;
                }
                let Some(content) = m.field("content").and_then(Json::as_str) else {
                    continue;
                };
                // Ingest deep-file symbol excerpt into the blackboard so its identifiers are
                // grounded for Pass 3 verification even when defined past the initial slices.
                let path_hash = sha256_bytes(m_path.as_bytes());
                let pre_image = confined_file_digest(&cfg.repos, Some(default_alias), m_path)
                    .unwrap_or_else(|| sha256_bytes(content.as_bytes()));
                let _ = blackboard.ingest_observed_code(
                    m_path,
                    content,
                    DigestAnchor {
                        repo_hash: 1,
                        path_hash,
                        pre_image,
                    },
                );
                let sl = m
                    .field("start_line")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(1);
                let el = m
                    .field("end_line")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(sl);
                let header =
                    format!("\n--- {default_alias}:{m_path} `{sym}` (lines {sl}..={el}) ---\n");
                let rem = evidence_budget.saturating_sub(symbol_excerpts.len() + header.len());
                if rem < 120 {
                    break;
                }
                let take_cap = rem.min(900);
                let mut cut = content.len().min(take_cap);
                while cut > 0 && !content.is_char_boundary(cut) {
                    cut -= 1;
                }
                symbol_excerpts.push_str(&header);
                symbol_excerpts.push_str(&content[..cut]);
                if cut < content.len() {
                    symbol_excerpts.push_str("\n// ...truncated\n");
                }
                extracted += 1;
                break;
            }
        }
    }

    let bb_cap = ((cfg.usable_input_tokens as usize) / 2).clamp(900, 1_400);
    let bb_slice = blackboard.project_zone3_slice(bb_cap);
    let reads: Vec<&str> = verified_read_paths.iter().map(String::as_str).collect();

    let mut out =
        String::with_capacity(user_text.len() + bb_slice.len() + symbol_excerpts.len() + 512);
    out.push_str(user_text);
    out.push_str("\n\n[Symbolic Pre-Grounded Evidence — Grounded Transducer]\n");
    out.push_str(&format!("Verified read files: [{}]\n", reads.join(", ")));
    if !bb_slice.is_empty() {
        out.push_str("\n[Epistemic Blackboard SPO Triples]\n");
        out.push_str(&bb_slice);
    }
    if !symbol_excerpts.is_empty() {
        out.push_str("\n[Grounded Verbatim Symbol Bodies]");
        out.push_str(&symbol_excerpts);
    }
    out.push_str(
        "\n\nSynthesize a direct, grounded technical report answering every question above. Cite ONLY verified `<alias>:<rel_path>` files and ONLY real symbol names present in the grounded evidence above. Never invent functions, fields, or types, and do NOT emit `<tool_call>` tags or `read_batch` pseudocode.",
    );
    out
}

const BLACKBOARD_ROLLOVER_HEADER: &str = "\n\n[Epistemic Blackboard - Verified Ground Truth (cite ONLY symbols, constants, and bounds present below or directly read; never invent constants or telemetry numbers; do NOT re-read files/ranges marked [COVERAGE] COMPLETE or already covered—use read_symbol for specific bodies, read only unread line ranges, or synthesize your final report once all required files are covered)]\n";

fn confined_file_digest(
    repos: &BTreeMap<String, PathBuf>,
    repo_alias: Option<&str>,
    rel_path: &str,
) -> Option<[u8; 32]> {
    let root = if let Some(alias) = repo_alias {
        repos.get(alias)?
    } else if repos.len() == 1 {
        repos.values().next()?
    } else {
        return None;
    };
    let canon = resolve_confined_path(root, rel_path).ok()?;
    let bytes = std::fs::read(&canon).ok()?;
    Some(sha256_bytes(&bytes))
}

fn build_dedup_stub_json(
    repo: &str,
    rel_path: &str,
    start_line: u32,
    end_line: u32,
    total_lines: u32,
    covered: &str,
    unread: &str,
) -> String {
    let mut out = String::from("{\"ok\":true,\"repo\":");
    push_json_escaped(&mut out, repo);
    out.push_str(",\"rel_path\":");
    push_json_escaped(&mut out, rel_path);
    out.push_str(&format!(
        ",\"start_line\":{start_line},\"end_line\":{end_line},\"total_lines\":{total_lines},\"dedup_unchanged\":true,\"covered\":"
    ));
    push_json_escaped(&mut out, covered);
    out.push_str(",\"unread\":");
    push_json_escaped(&mut out, unread);
    out.push_str(",\"note\":\"Already observed unchanged in this session; declarations are in [Epistemic Blackboard]. Read unread line ranges, call read_symbol for a specific body, or synthesize your final report.\"}");
    out
}

fn format_read_item_json(
    repo: &str,
    rel_path: &str,
    start_line: u32,
    end_line: u32,
    total_lines: u32,
    truncated: bool,
    content: &str,
) -> String {
    let mut out = String::from("{\"ok\":true,\"repo\":");
    push_json_escaped(&mut out, repo);
    out.push_str(",\"rel_path\":");
    push_json_escaped(&mut out, rel_path);
    out.push_str(&format!(
        ",\"start_line\":{start_line},\"end_line\":{end_line},\"total_lines\":{total_lines},\"truncated\":{truncated},\"content\":"
    ));
    push_json_escaped(&mut out, content);
    out.push('}');
    out
}

fn update_blackboard_after_tool(
    bb: &mut EpistemicBlackboard,
    repos: &BTreeMap<String, PathBuf>,
    tool_name: &str,
    canonical_args: &str,
    result_json: &mut String,
    ok: bool,
    dedup_enabled: bool,
) -> Option<String> {
    let mut paths: Vec<String> = Vec::new();
    let mut arg_repo: Option<String> = None;
    if let Ok(parsed) = Json::parse(canonical_args) {
        arg_repo = parsed
            .field("repo")
            .and_then(Json::as_str)
            .map(ToOwned::to_owned);
        if let Some(single) = parsed
            .field("rel_path")
            .or_else(|| parsed.field("path"))
            .and_then(Json::as_str)
        {
            paths.push(single.to_owned());
        }
        for arr_key in ["requests", "paths"] {
            if let Some(arr) = parsed.field(arr_key).and_then(Json::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        paths.push(s.to_owned());
                    } else if let Some(s) = item
                        .field("rel_path")
                        .or_else(|| item.field("path"))
                        .and_then(Json::as_str)
                    {
                        paths.push(s.to_owned());
                    }
                }
            }
        }
    }

    if !ok && tool_name == "verify_probe" {
        let witness = extract_counterexample_witness(
            OracleKind::TestSuite,
            result_json.as_bytes(),
            b"",
            None,
            false,
        );
        let delta = format!(
            "[CONTRADICTS] {}: {}",
            witness.error_code, witness.minimal_message
        );
        let subject = paths
            .into_iter()
            .next()
            .unwrap_or_else(|| String::from(tool_name));
        let _ = bb.record_counterexample(subject, witness);
        let _ = bb.derive_fixpoint();
        return Some(delta);
    }

    if ok && !paths.is_empty() {
        let digest = sha256_bytes(result_json.as_bytes());
        if tool_name == "patch_apply" {
            let mut invalidated = 0u32;
            for path in &paths {
                let path_hash = sha256_bytes(path.as_bytes());
                let new_digest =
                    confined_file_digest(repos, arg_repo.as_deref(), path).unwrap_or(digest);
                invalidated = invalidated.saturating_add(
                    bb.invalidate_by_digest(1, path_hash, new_digest)
                        .unwrap_or(0),
                );
            }
            let _ = bb.derive_fixpoint();
            if invalidated > 0 {
                return Some(format!(
                    "[INVALIDATED] {invalidated} stale fact(s) invalidated for {}",
                    paths.join(", ")
                ));
            }
            return None;
        }
        if let Ok(res_json) = Json::parse(result_json) {
            if let Some(content) = res_json.field("content").and_then(Json::as_str)
                && let Some(path) = res_json
                    .field("rel_path")
                    .and_then(Json::as_str)
                    .or_else(|| paths.first().map(String::as_str))
            {
                let repo = res_json
                    .field("repo")
                    .and_then(Json::as_str)
                    .or(arg_repo.as_deref())
                    .unwrap_or("");
                let path_hash = sha256_bytes(path.as_bytes());
                let pre_image =
                    confined_file_digest(repos, (!repo.is_empty()).then_some(repo), path)
                        .unwrap_or_else(|| sha256_bytes(content.as_bytes()));
                let anchor = DigestAnchor {
                    repo_hash: 1,
                    path_hash,
                    pre_image,
                };
                let _ = bb.ingest_observed_code(path, content, anchor);
                if tool_name == "read_slice"
                    && let (Some(sl), Some(el), Some(tl)) = (
                        res_json
                            .field("start_line")
                            .and_then(Json::as_u64_lenient)
                            .and_then(|v| u32::try_from(v).ok()),
                        res_json
                            .field("end_line")
                            .and_then(Json::as_u64_lenient)
                            .and_then(|v| u32::try_from(v).ok()),
                        res_json
                            .field("total_lines")
                            .and_then(Json::as_u64_lenient)
                            .and_then(|v| u32::try_from(v).ok()),
                    )
                    && let Some(range) = ObservedLineRange::new(sl, el)
                {
                    let already_covered = bb
                        .record_read_coverage(path, anchor, range, tl)
                        .unwrap_or(false);
                    if dedup_enabled && already_covered {
                        let (covered, unread) = bb
                            .format_file_coverage(1, path_hash)
                            .unwrap_or_else(|| (format!("{sl}..={el}/{tl}"), String::from("none")));
                        *result_json =
                            build_dedup_stub_json(repo, path, sl, el, tl, &covered, &unread);
                    }
                }
            }
            if let Some(files) = res_json.field("files").and_then(Json::as_array) {
                let mut rebuilt_files = Vec::with_capacity(files.len());
                let mut any_deduped = false;
                for f in files {
                    if let (Some(path), Some(content)) = (
                        f.field("rel_path").and_then(Json::as_str),
                        f.field("content").and_then(Json::as_str),
                    ) {
                        let repo = f
                            .field("repo")
                            .and_then(Json::as_str)
                            .or(arg_repo.as_deref())
                            .unwrap_or("");
                        let path_hash = sha256_bytes(path.as_bytes());
                        let pre_image =
                            confined_file_digest(repos, (!repo.is_empty()).then_some(repo), path)
                                .unwrap_or_else(|| sha256_bytes(content.as_bytes()));
                        let anchor = DigestAnchor {
                            repo_hash: 1,
                            path_hash,
                            pre_image,
                        };
                        let _ = bb.ingest_observed_code(path, content, anchor);
                        if tool_name == "read_batch"
                            && let (Some(sl), Some(el), Some(tl)) = (
                                f.field("start_line")
                                    .and_then(Json::as_u64_lenient)
                                    .and_then(|v| u32::try_from(v).ok()),
                                f.field("end_line")
                                    .and_then(Json::as_u64_lenient)
                                    .and_then(|v| u32::try_from(v).ok()),
                                f.field("total_lines")
                                    .and_then(Json::as_u64_lenient)
                                    .and_then(|v| u32::try_from(v).ok()),
                            )
                            && let Some(range) = ObservedLineRange::new(sl, el)
                        {
                            let already_covered = bb
                                .record_read_coverage(path, anchor, range, tl)
                                .unwrap_or(false);
                            if dedup_enabled && already_covered {
                                any_deduped = true;
                                let (covered, unread) =
                                    bb.format_file_coverage(1, path_hash).unwrap_or_else(|| {
                                        (format!("{sl}..={el}/{tl}"), String::from("none"))
                                    });
                                rebuilt_files.push(build_dedup_stub_json(
                                    repo, path, sl, el, tl, &covered, &unread,
                                ));
                            } else if dedup_enabled {
                                let truncated = f
                                    .field("truncated")
                                    .and_then(Json::as_bool)
                                    .unwrap_or(false);
                                rebuilt_files.push(format_read_item_json(
                                    repo, path, sl, el, tl, truncated, content,
                                ));
                            }
                        } else if dedup_enabled {
                            let sl = f
                                .field("start_line")
                                .and_then(Json::as_u64_lenient)
                                .unwrap_or(1) as u32;
                            let el = f
                                .field("end_line")
                                .and_then(Json::as_u64_lenient)
                                .unwrap_or(0) as u32;
                            let tl = f
                                .field("total_lines")
                                .and_then(Json::as_u64_lenient)
                                .unwrap_or(0) as u32;
                            let truncated = f
                                .field("truncated")
                                .and_then(Json::as_bool)
                                .unwrap_or(false);
                            rebuilt_files.push(format_read_item_json(
                                repo, path, sl, el, tl, truncated, content,
                            ));
                        }
                    } else if dedup_enabled {
                        let err_msg = f
                            .field("error")
                            .and_then(Json::as_str)
                            .unwrap_or("read_batch item error");
                        rebuilt_files.push(json_error(err_msg));
                    }
                }
                if dedup_enabled && any_deduped {
                    *result_json =
                        format!("{{\"ok\":true,\"files\":[{}]}}", rebuilt_files.join(","));
                }
            }
            if let Some(matches) = res_json.field("matches").and_then(Json::as_array) {
                for m in matches {
                    if let (Some(path), Some(body)) = (
                        m.field("rel_path").and_then(Json::as_str),
                        m.field("body").and_then(Json::as_str),
                    ) {
                        let anchor = DigestAnchor {
                            repo_hash: 1,
                            path_hash: sha256_bytes(path.as_bytes()),
                            pre_image: sha256_bytes(body.as_bytes()),
                        };
                        let _ = bb.ingest_observed_code(path, body, anchor);
                    }
                }
            }
            if let Some(hits) = res_json.field("hits").and_then(Json::as_array) {
                for h in hits {
                    if let (Some(path), Some(snippet)) = (
                        h.field("path").and_then(Json::as_str),
                        h.field("snippet").and_then(Json::as_str),
                    ) {
                        let anchor = DigestAnchor {
                            repo_hash: 1,
                            path_hash: sha256_bytes(path.as_bytes()),
                            pre_image: digest,
                        };
                        let _ = bb.ingest_observed_code(path, snippet, anchor);
                    }
                }
            }
        }
        for path in paths {
            let path_hash = sha256_bytes(path.as_bytes());
            let anchor = DigestAnchor {
                repo_hash: 1,
                path_hash,
                pre_image: digest,
            };
            let _ = bb.ingest_observed(String::from(tool_name), RelationKind::Reads, path, anchor);
        }
        let _ = bb.derive_fixpoint();
    }
    None
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::{Arc, Mutex};

    use hexcore_ports::containment::{
        ConfinedCommand, ConfinedOutput, ConfinementAttestation, RuntimeGatedProof,
        SandboxConfinedProof, SandboxError, SandboxPlatform,
    };
    use hexcore_ports::model::{
        DeliberativeStreamPort, ModelDescriptor, ModelPortError, StochasticModelPort,
        StochasticReceipt, StratifiedPrompt,
    };
    use hexcore_ports::telemetry::CustodyReceipt;
    use llm_fake::{FakeLlmAdapter, FakeToolCall, FakeTurnScript};

    use super::*;

    #[derive(Default)]
    struct TestTelemetry {
        turns: Mutex<Vec<TurnObservation>>,
        tools: Mutex<Vec<ToolObservation>>,
        sessions: Mutex<Vec<SessionObservation>>,
    }

    impl TelemetryPort for TestTelemetry {
        fn record_turn(&self, obs: &TurnObservation) -> CustodyReceipt {
            self.turns.lock().unwrap().push(obs.clone());
            CustodyReceipt {
                accepted: true,
                sequence_id: 1,
                ..CustodyReceipt::default()
            }
        }

        fn record_tool(&self, obs: &ToolObservation) -> CustodyReceipt {
            self.tools.lock().unwrap().push(obs.clone());
            CustodyReceipt {
                accepted: true,
                sequence_id: 1,
                ..CustodyReceipt::default()
            }
        }

        fn record_session(&self, obs: &SessionObservation) -> CustodyReceipt {
            self.sessions.lock().unwrap().push(obs.clone());
            CustodyReceipt {
                accepted: true,
                sequence_id: 1,
                ..CustodyReceipt::default()
            }
        }

        fn flush(&self) -> Result<u64, hexcore_ports::telemetry::TelemetrySinkError> {
            Ok(1)
        }
    }

    struct FakeExecSandbox;

    impl OsSandboxPort for FakeExecSandbox {
        fn verify_confinement(&self) -> Result<ConfinementAttestation, SandboxError> {
            Ok(ConfinementAttestation {
                platform: SandboxPlatform::LinuxBwrapLandlockSeccomp,
                filesystem_restricted: true,
                network_isolated: true,
                syscall_filtered: true,
                ptrace_disabled: true,
                core_dumps_disabled: true,
                env_secrets_scrubbed: true,
            })
        }

        fn spawn_confined(
            &mut self,
            _cmd: ConfinedCommand,
            _lease: &hexcore_kernel::lease::ActiveLeaseProof,
            _gate: RuntimeGatedProof,
            _confined: &SandboxConfinedProof,
        ) -> Result<ConfinedOutput, SandboxError> {
            let mut bulk = String::new();
            for i in 1..=200 {
                bulk.push_str(&format!("line {i:03}: confined-output-payload\n"));
            }
            Ok(ConfinedOutput {
                exit_code: 0,
                stdout_preview: bulk,
                stderr_preview: String::new(),
                spilled_handle_id: None,
            })
        }
    }

    #[test]
    fn session_driver_routes_single_turn_and_records_receipts() {
        let mut fake = FakeLlmAdapter::new(16);
        fake.push_script(FakeTurnScript {
            reasoning: Some(String::from("plan")),
            visible: Some(String::from("hello")),
            tool_calls: Vec::new(),
            pressure_tokens_override: None,
            stop_reason: StopReason::EndTurn,
            fault: None,
        });

        let mut router = ModelRouter::new(&mut fake);
        let cfg = SessionConfig::new(
            "single",
            "You are HexCore.",
            "Say hello.",
            "fake",
            "llm-fake",
            4,
            128,
            BTreeMap::new(),
            false,
            true,
        );
        let spent = AtomicU64::new(0);
        let telemetry = TestTelemetry::default();
        let mut visible = String::new();
        let mut saw_turn_sealed = false;

        let outcome = SessionDriver::run(
            &mut router,
            &cfg,
            &spent,
            &telemetry,
            None,
            Some(&mut |delta| {
                match delta {
                    ModelStreamDelta::VisibleTextDelta(v) => visible.push_str(v),
                    ModelStreamDelta::TurnSealed(_) => saw_turn_sealed = true,
                    _ => {}
                }
                Ok(())
            }),
        );

        assert_eq!(outcome.status, "ok");
        assert_eq!(visible, "hello");
        assert!(saw_turn_sealed);
        assert_eq!(outcome.turns, 1);
        assert_eq!(telemetry.turns.lock().unwrap().len(), 1);
        assert_eq!(telemetry.sessions.lock().unwrap().len(), 1);
    }

    #[test]
    fn session_driver_enforces_readonly_vs_allow_write_and_cross_step_spill_arena_slice() {
        let base = std::env::temp_dir().join(format!("hexcore-rt-session-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let repo_dir = base.join("sample_repo");
        fs::create_dir_all(repo_dir.join("src")).expect("mkdir");
        fs::write(repo_dir.join("src/lib.rs"), "pub fn alpha() -> u32 { 1 }\n").expect("write");

        let mut repos = BTreeMap::new();
        repos.insert(
            String::from("sample"),
            fs::canonicalize(&repo_dir).expect("canon"),
        );

        // 1. ReadOnly posture denies `patch_apply` and `exec_command`, while allowing `read_outline` + `read_slice`.
        let mut ro_fake = FakeLlmAdapter::new(32);
        ro_fake.push_script(FakeTurnScript::reasoning_with_tools(
            "Trying disallowed patch_apply and allowed read_outline.",
            None,
            vec![
                FakeToolCall {
                    call_id: String::from("c1"),
                    tool_name: String::from("patch_apply"),
                    args_json: String::from(
                        "{\"repo\":\"sample\",\"rel_path\":\"src/lib.rs\",\"hunks\":[{\"search\":\"1\",\"replace\":\"2\"}]}",
                    ),
                },
                FakeToolCall {
                    call_id: String::from("c2"),
                    tool_name: String::from("read_outline"),
                    args_json: String::from("{\"repo\":\"sample\",\"rel_path\":\"src/lib.rs\"}"),
                },
            ],
        ));
        ro_fake.push_script(FakeTurnScript::text("Verified sample:src/lib.rs."));

        let mut ro_router = ModelRouter::new(&mut ro_fake);
        let ro_cfg = SessionConfig::new(
            "ro-test",
            "Inspect repo.",
            "Outline src/lib.rs.",
            "fake",
            "llm-fake",
            4,
            0,
            repos.clone(),
            false,
            true,
        );
        let spent = AtomicU64::new(0);
        let telemetry = TestTelemetry::default();
        let ro_outcome =
            SessionDriver::run(&mut ro_router, &ro_cfg, &spent, &telemetry, None, None);
        assert_eq!(ro_outcome.status, "ok");
        assert_eq!(ro_outcome.verified_citations, 0);
        assert_eq!(ro_outcome.ungrounded_citations, 1);
        assert!(ro_outcome.verified_read_paths.is_empty());
        assert!(ro_outcome.trajectory[0].tool_executions[0].policy_denied);
        assert!(ro_outcome.trajectory[0].tool_executions[1].ok);
        assert!(
            ro_outcome.trajectory[0].tool_executions[1]
                .result_json
                .contains("\"alpha\"")
        );
        assert_eq!(
            fs::read_to_string(repo_dir.join("src/lib.rs")).unwrap(),
            "pub fn alpha() -> u32 { 1 }\n"
        );

        // 2. `--allow-write` posture runs `patch_apply`, `exec_command` (spilling into SessionSpillStore),
        // and cross-step `arena_slice` on the next turn after `StepArena::reset()`.
        let mut rw_fake = FakeLlmAdapter::new(32);
        rw_fake.push_script(FakeTurnScript::reasoning_with_tools(
            "Applying patch and running confined command.",
            None,
            vec![
                FakeToolCall {
                    call_id: String::from("c1"),
                    tool_name: String::from("patch_apply"),
                    args_json: String::from(
                        "{\"repo\":\"sample\",\"rel_path\":\"src/lib.rs\",\"hunks\":[{\"search\":\"pub fn alpha() -> u32 { 1 }\",\"replace\":\"pub fn alpha() -> u32 { 42 }\"}]}",
                    ),
                },
                FakeToolCall {
                    call_id: String::from("c2"),
                    tool_name: String::from("exec_command"),
                    args_json: String::from("{\"repo\":\"sample\",\"program\":\"echo\"}"),
                },
            ],
        ));
        rw_fake.push_script(FakeTurnScript::reasoning_with_tools(
            "Paging spilled output across turns via arena_slice.",
            None,
            vec![FakeToolCall {
                call_id: String::from("c3"),
                tool_name: String::from("arena_slice"),
                args_json: String::from("{\"handle\":1,\"start_line\":150,\"end_line\":152}"),
            }],
        ));
        rw_fake.push_script(FakeTurnScript::text("Patched and paged handle 1."));

        let mut rw_router = ModelRouter::new(&mut rw_fake);
        let rw_cfg = SessionConfig::new(
            "rw-test",
            "Edit and run.",
            "Update alpha and inspect output.",
            "fake",
            "llm-fake",
            4,
            0,
            repos,
            true,
            true,
        );
        let mut fake_sbx = FakeExecSandbox;
        let rw_outcome = SessionDriver::run_with_sandbox(
            &mut rw_router,
            &rw_cfg,
            &spent,
            &telemetry,
            None,
            None,
            &mut fake_sbx,
        );
        assert_eq!(
            rw_outcome.status, "ok",
            "rw outcome failed: {:?}",
            rw_outcome.error
        );
        assert_eq!(
            fs::read_to_string(repo_dir.join("src/lib.rs")).unwrap(),
            "pub fn alpha() -> u32 { 42 }\n"
        );
        assert!(
            rw_outcome.trajectory[0].tool_executions[1]
                .result_json
                .contains("\"handle\":1")
        );
        assert!(
            rw_outcome.trajectory[1].tool_executions[0]
                .result_json
                .contains("150: line 150: confined-output-payload")
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn phase2_compaction_invokes_router_compressor_and_reconciles_budget() {
        struct CountingCompressor {
            calls: usize,
            desc: ModelDescriptor,
        }
        impl StochasticModelPort for CountingCompressor {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.desc
            }
            fn model_fingerprint(&self) -> &str {
                "compressor-v1"
            }
        }
        impl hexcore_ports::compaction::SpanCompressionPort for CountingCompressor {
            type Err = ModelPortError;
            fn compress_span(
                &mut self,
                req: CompactionRequest<'_>,
            ) -> Result<StochasticReceipt<hexcore_ports::compaction::CompactionNode>, Self::Err>
            {
                self.calls += 1;
                Ok(StochasticReceipt {
                    output: hexcore_ports::compaction::CompactionNode {
                        epoch: req.epoch,
                        covered_through_event: req.covered_through_event,
                        covered_through_seq: req.covered_through_seq,
                        summary_utf8: String::from("Compressed prior history"),
                        summary_tokens_estimate: 12,
                    },
                    usage: TokenBreakdown::from_provider_usage(100, 0, 12, 0),
                    timing: hexcore_ports::model::DispatchTiming::default(),
                    cache_hit_bytes: 0,
                    model_fingerprint: Box::from("compressor-v1"),
                })
            }
        }

        struct ScriptedDeliberative {
            steps: std::collections::VecDeque<Vec<ModelStreamDelta>>,
            prompts: Arc<Mutex<Vec<StratifiedPrompt>>>,
            desc: ModelDescriptor,
        }
        impl StochasticModelPort for ScriptedDeliberative {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.desc
            }
            fn model_fingerprint(&self) -> &str {
                "scripted-delib"
            }
        }
        impl DeliberativeStreamPort for ScriptedDeliberative {
            type Err = ModelPortError;
            type Stream = std::vec::IntoIter<Result<ModelStreamDelta, ModelPortError>>;
            fn stream_turn(
                &mut self,
                prompt: &StratifiedPrompt,
                _tool_grammar: ToolGrammarMode<'_>,
                _sampling: SamplingPolicy,
            ) -> Result<Self::Stream, Self::Err> {
                self.prompts.lock().unwrap().push(prompt.clone());
                let items = self.steps.pop_front().unwrap_or_default();
                Ok(items.into_iter().map(Ok).collect::<Vec<_>>().into_iter())
            }
        }

        let base = std::env::temp_dir().join(format!("hexcore-rt-comp-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).expect("mkdir");
        fs::write(base.join("a.rs"), "pub fn a() {}\n").expect("write");
        let mut repos = BTreeMap::new();
        repos.insert(String::from("sample"), fs::canonicalize(&base).unwrap());

        let prompts = Arc::new(Mutex::new(Vec::new()));
        let mut delib = ScriptedDeliberative {
            steps: std::collections::VecDeque::from([
                vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("c1"),
                        tool_name: String::from("read_slice"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"sample\",\"rel_path\":\"a.rs\"}",
                        ),
                    },
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 245_000,
                        cached_input_tokens: 0,
                        output_tokens: 5_000,
                        reasoning_tokens: 0,
                        pressure_tokens: 250_000,
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ],
                vec![
                    ModelStreamDelta::VisibleTextDelta(String::from("Done sample:a.rs.")),
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ],
            ]),
            prompts: Arc::clone(&prompts),
            desc: ModelDescriptor::default(),
        };
        let mut comp = CountingCompressor {
            calls: 0,
            desc: ModelDescriptor::default(),
        };
        let mut router = ModelRouter::new(&mut delib).with_compressor(&mut comp);
        let mut cfg = SessionConfig::new(
            "comp-test",
            "Inspect.",
            "Read a.rs.",
            "https://api.fireworks.ai/inference/v1",
            "accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b",
            3,
            0,
            repos,
            false,
            false,
        );
        cfg.limit_nusd = 1_000_000_000;
        let spent = AtomicU64::new(0);
        let telemetry = TestTelemetry::default();

        let outcome = SessionDriver::run(&mut router, &cfg, &spent, &telemetry, None, None);
        assert_eq!(outcome.status, "ok", "outcome error: {:?}", outcome.error);
        assert_eq!(comp.calls, 1);
        assert_eq!(prompts.lock().unwrap()[1].cache_breakpoint_id, 1);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn four_tier_hierarchy_preserves_z12_prefix_on_milestone_flip_and_handoffs_cold_boot() {
        struct ToggleGateSandbox {
            pass: bool,
        }
        impl OsSandboxPort for ToggleGateSandbox {
            fn verify_confinement(&self) -> Result<ConfinementAttestation, SandboxError> {
                Ok(ConfinementAttestation {
                    platform: SandboxPlatform::LinuxBwrapLandlockSeccomp,
                    filesystem_restricted: true,
                    network_isolated: true,
                    syscall_filtered: true,
                    ptrace_disabled: true,
                    core_dumps_disabled: true,
                    env_secrets_scrubbed: true,
                })
            }
            fn spawn_confined(
                &mut self,
                _cmd: ConfinedCommand,
                _lease: &hexcore_kernel::lease::ActiveLeaseProof,
                _gate: RuntimeGatedProof,
                _confined: &SandboxConfinedProof,
            ) -> Result<ConfinedOutput, SandboxError> {
                Ok(ConfinedOutput {
                    exit_code: if self.pass { 0 } else { 1 },
                    stdout_preview: String::from("ok"),
                    stderr_preview: if self.pass {
                        String::new()
                    } else {
                        String::from("gate failed")
                    },
                    spilled_handle_id: None,
                })
            }
        }

        struct CapturingDeliberative {
            steps: std::collections::VecDeque<Vec<ModelStreamDelta>>,
            prompts: Arc<Mutex<Vec<StratifiedPrompt>>>,
            desc: ModelDescriptor,
        }
        impl StochasticModelPort for CapturingDeliberative {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.desc
            }
            fn model_fingerprint(&self) -> &str {
                "capturing-delib"
            }
        }
        impl DeliberativeStreamPort for CapturingDeliberative {
            type Err = ModelPortError;
            type Stream = std::vec::IntoIter<Result<ModelStreamDelta, ModelPortError>>;
            fn stream_turn(
                &mut self,
                prompt: &StratifiedPrompt,
                _tool_grammar: ToolGrammarMode<'_>,
                _sampling: SamplingPolicy,
            ) -> Result<Self::Stream, Self::Err> {
                self.prompts.lock().unwrap().push(prompt.clone());
                let items = self.steps.pop_front().unwrap_or_default();
                Ok(items.into_iter().map(Ok).collect::<Vec<_>>().into_iter())
            }
        }

        let base = std::env::temp_dir().join(format!("hexcore-rt-hier-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join(".hexcore/state")).expect("mkdir .hexcore");
        fs::create_dir_all(base.join("allowed")).expect("mkdir allowed");
        fs::create_dir_all(base.join("other")).expect("mkdir other");
        fs::create_dir_all(base.join("secrets")).expect("mkdir secrets");
        fs::write(base.join("allowed/code.rs"), "pub fn ok() {}\n").expect("write allowed");
        fs::write(base.join("other/outside.rs"), "pub fn out() {}\n").expect("write other");
        fs::write(base.join("secrets/key.txt"), "secret\n").expect("write secret");
        fs::write(
            base.join(".hexcore/MISSION.md"),
            "# Mission\nKeep invariants intact.\n\nOut of Scope:\n- secrets/\n",
        )
        .expect("write mission");
        fs::write(
            base.join(".hexcore/INITIATIVE.md"),
            "# Initiative\n\nAllowed Paths:\n- allowed/\n",
        )
        .expect("write init");
        fs::write(
            base.join(".hexcore/MILESTONES.md"),
            "- [ ] M1: Check allowed (`cargo test`)\n",
        )
        .expect("write milestones");

        let canon_base = fs::canonicalize(&base).expect("canon");
        let h1 = ContextHierarchy::load_from_dir(&canon_base)
            .expect("load")
            .expect("present");
        let mut repos = BTreeMap::new();
        repos.insert(String::from("app"), canon_base.clone());

        // Session 1:
        // - Turn 0 tries out-of-scope read, outside-Allowed-Paths patch_apply, direct MILESTONES.md edit,
        //   scoped search_files (subpath omitted -> scans only `allowed/`), and passing verify_milestone.
        // - Turn 1 verifies Zone 1 is identical and Zone 2 is monotonic even after MILESTONES.md flipped [ ] -> [x] in Zone 3!
        let prompts_s1 = Arc::new(Mutex::new(Vec::new()));
        let mut delib_s1 = CapturingDeliberative {
            steps: std::collections::VecDeque::from([
                vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("c1"),
                        tool_name: String::from("read_slice"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"app\",\"rel_path\":\"secrets/key.txt\"}",
                        ),
                    },
                    ModelStreamDelta::ToolCallFragment {
                        index: 1,
                        call_id: String::from("c2"),
                        tool_name: String::from("patch_apply"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"app\",\"rel_path\":\"other/outside.rs\",\"hunks\":[{\"search\":\"out\",\"replace\":\"x\"}]}",
                        ),
                    },
                    ModelStreamDelta::ToolCallFragment {
                        index: 2,
                        call_id: String::from("c3"),
                        tool_name: String::from("patch_apply"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"app\",\"rel_path\":\".hexcore/MILESTONES.md\",\"hunks\":[{\"search\":\"[ ]\",\"replace\":\"[x]\"}]}",
                        ),
                    },
                    ModelStreamDelta::ToolCallFragment {
                        index: 3,
                        call_id: String::from("c4"),
                        tool_name: String::from("search_files"),
                        json_args_fragment: String::from("{\"repo\":\"app\",\"glob\":\"**/*.rs\"}"),
                    },
                    ModelStreamDelta::ToolCallFragment {
                        index: 4,
                        call_id: String::from("c5"),
                        tool_name: String::from("verify_milestone"),
                        json_args_fragment: String::from("{}"),
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ],
                vec![
                    ModelStreamDelta::VisibleTextDelta(String::from("Milestone M1 verified.")),
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ],
            ]),
            prompts: Arc::clone(&prompts_s1),
            desc: ModelDescriptor::default(),
        };

        let mut router_s1 = ModelRouter::new(&mut delib_s1);
        let mut cfg_s1 = SessionConfig::new(
            "hier-1",
            "You are HexCore.",
            "Run milestone M1.",
            "fake",
            "llm-fake",
            3,
            0,
            repos.clone(),
            true,
            true,
        );
        cfg_s1.hierarchy = Some(h1);
        let spent = AtomicU64::new(0);
        let telemetry = TestTelemetry::default();
        let mut sbx_ok = ToggleGateSandbox { pass: true };

        let out_s1 = SessionDriver::run_with_sandbox(
            &mut router_s1,
            &cfg_s1,
            &spent,
            &telemetry,
            None,
            None,
            &mut sbx_ok,
        );
        assert_eq!(out_s1.status, "ok", "err={:?}", out_s1.error);
        assert!(out_s1.trajectory[0].tool_executions[0].policy_denied);
        assert!(out_s1.trajectory[0].tool_executions[1].policy_denied);
        assert!(out_s1.trajectory[0].tool_executions[2].policy_denied);
        assert!(out_s1.trajectory[0].tool_executions[3].ok);
        assert!(
            out_s1.trajectory[0].tool_executions[3]
                .result_json
                .contains("allowed/code.rs")
        );
        assert!(
            !out_s1.trajectory[0].tool_executions[3]
                .result_json
                .contains("other/outside.rs")
        );
        assert!(out_s1.trajectory[0].tool_executions[4].ok);
        assert!(
            fs::read_to_string(canon_base.join(".hexcore/MILESTONES.md"))
                .unwrap()
                .contains("- [x] M1:")
        );

        let captured_s1 = prompts_s1.lock().unwrap();
        assert_eq!(captured_s1.len(), 2);
        // Zone 1 bytes are byte-for-byte identical across `[ ] -> [x]` flip!
        assert_eq!(
            captured_s1[0].zone1_immutable_prefix,
            captured_s1[1].zone1_immutable_prefix
        );
        // Zone 2 is strictly append-only across the milestone flip!
        assert!(
            captured_s1[1]
                .zone2_event_surface
                .starts_with(&captured_s1[0].zone2_event_surface)
        );
        // Zone 3 checklist flipped from `[ ]` in turn 0 to `[x]` in turn 1!
        let z3_t0 = String::from_utf8_lossy(&captured_s1[0].zone3_volatile_tail);
        let z3_t1 = String::from_utf8_lossy(&captured_s1[1].zone3_volatile_tail);
        assert!(z3_t0.contains("- [ ] M1:"));
        assert!(z3_t1.contains("- [x] M1:"));

        // Teardown wrote <=200-word state/session_handoff.md with Dead Ends Tried.
        let handoff_path = canon_base.join(".hexcore/state/session_handoff.md");
        let handoff_text = fs::read_to_string(&handoff_path).expect("handoff written");
        assert!(handoff_text.split_whitespace().count() <= crate::hierarchy::MAX_HANDOFF_WORDS);
        assert!(handoff_text.contains("## Dead Ends Tried"));
        assert!(handoff_text.contains("read_slice") || handoff_text.contains("patch_apply"));

        // Session 2 cold-boots from state/session_handoff.md into Turn 1 Zone 2!
        let h2 = ContextHierarchy::load_from_dir(&canon_base)
            .expect("reload")
            .expect("present");
        assert!(h2.handoff_markdown.is_some());
        let prompts_s2 = Arc::new(Mutex::new(Vec::new()));
        let mut delib_s2 = CapturingDeliberative {
            steps: std::collections::VecDeque::from([vec![
                ModelStreamDelta::VisibleTextDelta(String::from("Resumed.")),
                ModelStreamDelta::Terminal(StopReason::EndTurn),
            ]]),
            prompts: Arc::clone(&prompts_s2),
            desc: ModelDescriptor::default(),
        };
        let mut router_s2 = ModelRouter::new(&mut delib_s2);
        let mut cfg_s2 = SessionConfig::new(
            "hier-2",
            "You are HexCore.",
            "Continue work.",
            "fake",
            "llm-fake",
            2,
            0,
            repos,
            false,
            true,
        );
        cfg_s2.hierarchy = Some(h2);
        let out_s2 = SessionDriver::run(&mut router_s2, &cfg_s2, &spent, &telemetry, None, None);
        assert_eq!(out_s2.status, "ok");
        let captured_s2 = prompts_s2.lock().unwrap();
        let z2_s2 = String::from_utf8_lossy(&captured_s2[0].zone2_event_surface);
        assert!(z2_s2.contains("Prior Session Handoff"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn neurosymbolic_arm_preserves_wire_prefix_and_handles_batch_and_invalidations() {
        struct NsTestDeliberative {
            steps: std::collections::VecDeque<Vec<ModelStreamDelta>>,
            prompts: Arc<Mutex<Vec<StratifiedPrompt>>>,
            desc: ModelDescriptor,
        }
        impl StochasticModelPort for NsTestDeliberative {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.desc
            }
            fn model_fingerprint(&self) -> &str {
                "ns-test-delib"
            }
        }
        impl DeliberativeStreamPort for NsTestDeliberative {
            type Err = ModelPortError;
            type Stream = std::vec::IntoIter<Result<ModelStreamDelta, ModelPortError>>;
            fn stream_turn(
                &mut self,
                prompt: &StratifiedPrompt,
                _tool_grammar: ToolGrammarMode<'_>,
                _sampling: SamplingPolicy,
            ) -> Result<Self::Stream, Self::Err> {
                self.prompts.lock().unwrap().push(prompt.clone());
                let items = self.steps.pop_front().unwrap_or_default();
                Ok(items.into_iter().map(Ok).collect::<Vec<_>>().into_iter())
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hexcore-ns-arm-{nanos}"));
        fs::create_dir_all(base.join("src")).unwrap();
        fs::write(base.join("src/lib.rs"), "pub fn ok() -> i32 { 1 }\n").unwrap();
        fs::write(base.join("src/extra.rs"), "pub fn two() -> i32 { 2 }\n").unwrap();
        fs::write(base.join("src/blocked.rs"), "pub fn secret() {}\n").unwrap();
        let canon_base = fs::canonicalize(&base).unwrap();

        let mut non_safe_dialect = ModelDialect::generic();
        non_safe_dialect.user_msg_folds_prior_reasoning = true;
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let mut delib = NsTestDeliberative {
            steps: std::collections::VecDeque::from([
                vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("call_1"),
                        tool_name: String::from("read_slice"),
                        json_args_fragment: String::from(
                            "{\"rel_path\":\"src/lib.rs\",\"start_line\":1,\"end_line\":1}",
                        ),
                    },
                    ModelStreamDelta::ToolCallFragment {
                        index: 1,
                        call_id: String::from("call_2"),
                        tool_name: String::from("read_slice"),
                        json_args_fragment: String::from(
                            "{\"rel_path\":\"src/blocked.rs\",\"start_line\":1,\"end_line\":1}",
                        ),
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ],
                vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("call_3"),
                        tool_name: String::from("read_batch"),
                        json_args_fragment: String::from(
                            "{\"requests\":[{\"rel_path\":\"src/lib.rs\"},{\"rel_path\":\"src/extra.rs\"}]}",
                        ),
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ],
                vec![
                    ModelStreamDelta::VisibleTextDelta(String::from("Done.")),
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ],
            ]),
            prompts: Arc::clone(&prompts),
            desc: ModelDescriptor {
                dialect: non_safe_dialect,
                ..ModelDescriptor::default()
            },
        };
        let mut router = ModelRouter::new(&mut delib);
        let mut repos = BTreeMap::new();
        repos.insert(String::from("app"), canon_base.clone());
        let mut cfg = SessionConfig::new(
            "ns-arm-test",
            "You are HexCore.",
            "Inspect src/lib.rs",
            "fake",
            "llm-fake",
            4,
            0,
            repos,
            false,
            true,
        );
        cfg.dialect = non_safe_dialect;
        cfg.neurosymbolic_arm =
            NeurosymbolicArm::RELATIONAL_BLACKBOARD | NeurosymbolicArm::CUSTODY_MASK;
        cfg.symbolic_constraints = SymbolicConstraintSpec {
            allowed_rel_paths: vec![String::from("src/lib.rs"), String::from("src/extra.rs")],
            allowed_symbols: Vec::new(),
        };
        let spent = AtomicU64::new(0);
        let telemetry = hexcore_ports::telemetry::NoopTelemetryPort;

        let out = SessionDriver::run(&mut router, &cfg, &spent, &telemetry, None, None);
        assert_eq!(out.status, "ok");
        assert!(out.trajectory[0].tool_executions[0].ok);
        assert!(!out.trajectory[0].tool_executions[1].ok);
        assert!(out.trajectory[0].tool_executions[1].policy_denied);
        assert!(
            out.trajectory[0].tool_executions[1]
                .result_json
                .contains("DISALLOWED_PATH")
        );
        assert!(out.trajectory[1].tool_executions[0].ok);

        let captured = prompts.lock().unwrap();
        assert_eq!(captured.len(), 3);
        // Zone 1 stays byte-identical and Zone 2 remains strictly append-only across all turns.
        assert_eq!(
            captured[0].zone1_immutable_prefix,
            captured[1].zone1_immutable_prefix
        );
        assert_eq!(
            captured[1].zone1_immutable_prefix,
            captured[2].zone1_immutable_prefix
        );
        assert!(
            captured[1]
                .zone2_event_surface
                .starts_with(&captured[0].zone2_event_surface)
        );
        assert!(
            captured[2]
                .zone2_event_surface
                .starts_with(&captured[1].zone2_event_surface)
        );
        // Structured wire messages on Turn 1 must remain an exact immutable prefix of Turn 2
        // even with `user_msg_folds_prior_reasoning = true` (zero retroactive Tool mutation).
        let m1 = &captured[1].structured.as_ref().unwrap().messages;
        let m2 = &captured[2].structured.as_ref().unwrap().messages;
        assert_eq!(&m2[..m1.len()], m1.as_slice());

        // Verify `read_batch` requests array ingestion and `patch_apply` invalidation delta directly.
        let mut bb = EpistemicBlackboard::new();
        let empty_repos = BTreeMap::new();
        let mut batch_res = String::from("{\"ok\":true}");
        assert!(
            update_blackboard_after_tool(
                &mut bb,
                &empty_repos,
                "read_batch",
                "{\"requests\":[{\"rel_path\":\"src/lib.rs\"},{\"rel_path\":\"src/extra.rs\"}]}",
                &mut batch_res,
                true,
                true,
            )
            .is_none()
        );
        assert!(bb.project_zone3_slice(1_024).contains("src/extra.rs"));
        let mut patch_res = String::from("{\"ok\":true,\"changed\":1}");
        let inv = update_blackboard_after_tool(
            &mut bb,
            &empty_repos,
            "patch_apply",
            "{\"rel_path\":\"src/lib.rs\"}",
            &mut patch_res,
            true,
            true,
        );
        assert!(inv.as_deref().is_some_and(|s| s.contains("[INVALIDATED]")));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn blackboard_deduplicates_unchanged_rereads_and_refreshes_after_mutation() {
        struct DedupTestDeliberative {
            steps: std::collections::VecDeque<Vec<ModelStreamDelta>>,
            prompts: Arc<Mutex<Vec<StratifiedPrompt>>>,
            desc: ModelDescriptor,
        }
        impl StochasticModelPort for DedupTestDeliberative {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.desc
            }
            fn model_fingerprint(&self) -> &str {
                "dedup-test-delib"
            }
        }
        impl DeliberativeStreamPort for DedupTestDeliberative {
            type Err = ModelPortError;
            type Stream = std::vec::IntoIter<Result<ModelStreamDelta, ModelPortError>>;
            fn stream_turn(
                &mut self,
                prompt: &StratifiedPrompt,
                _tool_grammar: ToolGrammarMode<'_>,
                _sampling: SamplingPolicy,
            ) -> Result<Self::Stream, Self::Err> {
                self.prompts.lock().unwrap().push(prompt.clone());
                let items = self.steps.pop_front().unwrap_or_default();
                Ok(items.into_iter().map(Ok).collect::<Vec<_>>().into_iter())
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hexcore-bb-dedup-{nanos}"));
        fs::create_dir_all(base.join("src")).unwrap();
        fs::write(
            base.join("src/lib.rs"),
            "pub fn ok() -> i32 { 1 }\npub fn two() -> i32 { 2 }\n",
        )
        .unwrap();
        fs::write(base.join("src/extra.rs"), "pub fn three() -> i32 { 3 }\n").unwrap();
        let canon_base = fs::canonicalize(&base).unwrap();

        let prompts = Arc::new(Mutex::new(Vec::new()));
        let mut non_safe_dialect = ModelDialect::generic();
        non_safe_dialect.user_msg_folds_prior_reasoning = true;
        let mut delib = DedupTestDeliberative {
            steps: std::collections::VecDeque::from([
                vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("c1"),
                        tool_name: String::from("read_slice"),
                        json_args_fragment: String::from(
                            "{\"rel_path\":\"src/lib.rs\",\"start_line\":1,\"end_line\":2}",
                        ),
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ],
                vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("c2"),
                        tool_name: String::from("read_batch"),
                        json_args_fragment: String::from(
                            "{\"requests\":[{\"rel_path\":\"src/lib.rs\",\"start_line\":1,\"end_line\":2},{\"rel_path\":\"src/extra.rs\",\"start_line\":1,\"end_line\":1}]}",
                        ),
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ],
                vec![
                    ModelStreamDelta::VisibleTextDelta(String::from("Done.")),
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ],
            ]),
            prompts: Arc::clone(&prompts),
            desc: ModelDescriptor {
                dialect: non_safe_dialect,
                ..ModelDescriptor::default()
            },
        };
        let mut router = ModelRouter::new(&mut delib);
        let mut repos = BTreeMap::new();
        repos.insert(String::from("app"), canon_base.clone());
        let mut cfg = SessionConfig::new(
            "bb-dedup-test",
            "You are HexCore.",
            "Inspect files.",
            "fake",
            "llm-fake",
            4,
            0,
            repos.clone(),
            false,
            true,
        );
        cfg.dialect = non_safe_dialect;
        cfg.neurosymbolic_arm = NeurosymbolicArm::RELATIONAL_BLACKBOARD;
        let spent = AtomicU64::new(0);
        let telemetry = hexcore_ports::telemetry::NoopTelemetryPort;

        let out = SessionDriver::run(&mut router, &cfg, &spent, &telemetry, None, None);
        assert_eq!(out.status, "ok");
        // First read returns full bytes; second turn batch deduplicates `src/lib.rs` while returning `src/extra.rs`.
        assert!(
            out.trajectory[0].tool_executions[0]
                .result_json
                .contains("pub fn ok() -> i32")
        );
        let t1_res = &out.trajectory[1].tool_executions[0].result_json;
        assert!(t1_res.contains("\"dedup_unchanged\":true"));
        assert!(t1_res.contains("pub fn three() -> i32"));
        assert!(!t1_res.contains("pub fn ok() -> i32"));

        let captured = prompts.lock().unwrap();
        let m1 = &captured[1].structured.as_ref().unwrap().messages;
        let m2 = &captured[2].structured.as_ref().unwrap().messages;
        assert_eq!(&m2[..m1.len()], m1.as_slice());

        // BASELINE never deduplicates repeated reads.
        let mut baseline_delib = DedupTestDeliberative {
            steps: std::collections::VecDeque::from([
                vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("b1"),
                        tool_name: String::from("read_slice"),
                        json_args_fragment: String::from(
                            "{\"rel_path\":\"src/lib.rs\",\"start_line\":1,\"end_line\":2}",
                        ),
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ],
                vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("b2"),
                        tool_name: String::from("read_slice"),
                        json_args_fragment: String::from(
                            "{\"rel_path\":\"src/lib.rs\",\"start_line\":1,\"end_line\":2}",
                        ),
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ],
                vec![
                    ModelStreamDelta::VisibleTextDelta(String::from("Baseline done.")),
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ],
            ]),
            prompts: Arc::new(Mutex::new(Vec::new())),
            desc: ModelDescriptor::default(),
        };
        let mut baseline_router = ModelRouter::new(&mut baseline_delib);
        let mut baseline_cfg = cfg;
        baseline_cfg.neurosymbolic_arm = NeurosymbolicArm::BASELINE;
        let baseline_out = SessionDriver::run(
            &mut baseline_router,
            &baseline_cfg,
            &spent,
            &telemetry,
            None,
            None,
        );
        assert!(
            baseline_out.trajectory[1].tool_executions[0]
                .result_json
                .contains("pub fn ok() -> i32")
        );
        assert!(
            !baseline_out.trajectory[1].tool_executions[0]
                .result_json
                .contains("dedup_unchanged")
        );

        // Direct mutation on disk changes whole-file digest, so subsequent read returns fresh content.
        let mut bb = EpistemicBlackboard::new();
        let mut first_res = String::from(
            "{\"ok\":true,\"repo\":\"app\",\"rel_path\":\"src/lib.rs\",\"start_line\":1,\"end_line\":2,\"total_lines\":2,\"truncated\":false,\"content\":\"1: pub fn ok() -> i32 { 1 }\\n2: pub fn two() -> i32 { 2 }\\n\"}",
        );
        update_blackboard_after_tool(
            &mut bb,
            &repos,
            "read_slice",
            "{\"rel_path\":\"src/lib.rs\",\"start_line\":1,\"end_line\":2}",
            &mut first_res,
            true,
            true,
        );
        assert!(first_res.contains("pub fn ok() -> i32"));

        fs::write(
            base.join("src/lib.rs"),
            "pub fn ok_mutated() -> i32 { 99 }\npub fn two() -> i32 { 2 }\n",
        )
        .unwrap();
        let mut post_mut_res = String::from(
            "{\"ok\":true,\"repo\":\"app\",\"rel_path\":\"src/lib.rs\",\"start_line\":1,\"end_line\":2,\"total_lines\":2,\"truncated\":false,\"content\":\"1: pub fn ok_mutated() -> i32 { 99 }\\n2: pub fn two() -> i32 { 2 }\\n\"}",
        );
        update_blackboard_after_tool(
            &mut bb,
            &repos,
            "read_slice",
            "{\"rel_path\":\"src/lib.rs\",\"start_line\":1,\"end_line\":2}",
            &mut post_mut_res,
            true,
            true,
        );
        assert!(post_mut_res.contains("pub fn ok_mutated() -> i32"));
        assert!(!post_mut_res.contains("dedup_unchanged"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn compaction_preserves_inspect_work_item_and_deduplicates_recall() {
        struct PinTestDeliberative {
            steps: std::collections::VecDeque<Vec<ModelStreamDelta>>,
            prompts: Arc<Mutex<Vec<StratifiedPrompt>>>,
            desc: ModelDescriptor,
        }
        impl StochasticModelPort for PinTestDeliberative {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.desc
            }
            fn model_fingerprint(&self) -> &str {
                "pin-test-delib"
            }
        }
        impl DeliberativeStreamPort for PinTestDeliberative {
            type Err = ModelPortError;
            type Stream = std::vec::IntoIter<Result<ModelStreamDelta, ModelPortError>>;
            fn stream_turn(
                &mut self,
                prompt: &StratifiedPrompt,
                _tool_grammar: ToolGrammarMode<'_>,
                _sampling: SamplingPolicy,
            ) -> Result<Self::Stream, Self::Err> {
                self.prompts.lock().unwrap().push(prompt.clone());
                let items = self.steps.pop_front().unwrap_or_default();
                Ok(items.into_iter().map(Ok).collect::<Vec<_>>().into_iter())
            }
        }

        struct PinExtraTools {
            metadata_json: String,
        }
        impl ExtraToolHandler for PinExtraTools {
            fn tool_specs(&self) -> Vec<ToolSpec> {
                vec![ToolSpec {
                    name: String::from("inspect_work_item"),
                    description: String::from("Inspect work-item metadata."),
                    parameters_json: String::from(
                        "{\"type\":\"object\",\"properties\":{},\"required\":[]}",
                    ),
                }]
            }
            fn execute(&mut self, tool_name: &str, _args_json: &str) -> Option<ExtraToolOutput> {
                if tool_name == "inspect_work_item" {
                    Some(ExtraToolOutput {
                        result_json: self.metadata_json.clone(),
                        ok: true,
                        schema_error: false,
                    })
                } else {
                    None
                }
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hexcore-comp-pin-{nanos}"));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("src")).unwrap();
        fs::write(base.join("src/lib.rs"), "pub fn pin_ok() -> i32 { 7 }\n").unwrap();
        let canon_base = fs::canonicalize(&base).unwrap();

        let padding = "x".repeat(720);
        let meta_json = format!(
            "{{\"ok\":true,\"id\":\"PIN-42\",\"seed_paths\":[\"src/lib.rs\"],\"summary\":\"{padding}\"}}"
        );
        let mut extra = PinExtraTools {
            metadata_json: meta_json,
        };

        let prompts = Arc::new(Mutex::new(Vec::new()));
        let mut delib = PinTestDeliberative {
            steps: std::collections::VecDeque::from([
                vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("p1"),
                        tool_name: String::from("inspect_work_item"),
                        json_args_fragment: String::from("{}"),
                    },
                    ModelStreamDelta::ToolCallFragment {
                        index: 1,
                        call_id: String::from("p2"),
                        tool_name: String::from("read_slice"),
                        json_args_fragment: String::from(
                            "{\"repo\":\"app\",\"rel_path\":\"src/lib.rs\"}",
                        ),
                    },
                    // 1600 pressure + >=240 shadow_delta_tokens (>=720 tool bytes) >= 1800 (90% of 2000).
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 1_550,
                        cached_input_tokens: 0,
                        output_tokens: 50,
                        reasoning_tokens: 0,
                        pressure_tokens: 1_600,
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ],
                vec![
                    ModelStreamDelta::ToolCallFragment {
                        index: 0,
                        call_id: String::from("p3"),
                        tool_name: String::from("inspect_work_item"),
                        json_args_fragment: String::from("{}"),
                    },
                    ModelStreamDelta::UsageTelemetry {
                        input_tokens: 500,
                        cached_input_tokens: 0,
                        output_tokens: 20,
                        reasoning_tokens: 0,
                        pressure_tokens: 520,
                    },
                    ModelStreamDelta::Terminal(StopReason::ToolUse),
                ],
                vec![
                    ModelStreamDelta::VisibleTextDelta(String::from("Verified app:src/lib.rs.")),
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ],
            ]),
            prompts: Arc::clone(&prompts),
            desc: ModelDescriptor::default(),
        };
        let mut router = ModelRouter::new(&mut delib);
        let mut repos = BTreeMap::new();
        repos.insert(String::from("app"), canon_base);
        let mut cfg = SessionConfig::new(
            "comp-pin-test",
            "You are HexCore.",
            "Inspect work item and file.",
            "fake",
            "llm-fake",
            4,
            0,
            repos,
            false,
            true,
        );
        cfg.usable_input_tokens = 2_000;
        cfg.neurosymbolic_arm = NeurosymbolicArm::RELATIONAL_BLACKBOARD;
        let spent = AtomicU64::new(0);
        let telemetry = hexcore_ports::telemetry::NoopTelemetryPort;

        let out = SessionDriver::run(
            &mut router,
            &cfg,
            &spent,
            &telemetry,
            Some(&mut extra),
            None,
        );
        assert_eq!(out.status, "ok", "unexpected error: {:?}", out.error);
        assert!(
            out.trajectory[0].tool_executions[0]
                .result_json
                .contains("\"id\":\"PIN-42\"")
        );

        let captured = prompts.lock().unwrap();
        let rollover_sys = captured[1]
            .structured
            .as_ref()
            .unwrap()
            .messages
            .iter()
            .find_map(|m| match m {
                ProjectedMessage::System(s) if s.contains("[Compaction Summary") => Some(s),
                _ => None,
            })
            .expect("expected compaction summary in post-rollover prompt");
        let pin_pos = rollover_sys
            .find("Pinned work-item metadata (already retrieved via inspect_work_item — do NOT call inspect_work_item again):")
            .expect("expected pinned work-item metadata in compaction rollover");
        assert!(rollover_sys.contains("\"id\":\"PIN-42\""));
        let bb_pos = rollover_sys
            .find("[Epistemic Blackboard")
            .expect("expected blackboard rollover header");
        assert!(
            pin_pos < bb_pos,
            "pinned work-item metadata must precede BLACKBOARD_ROLLOVER_HEADER"
        );

        let recall_res = &out.trajectory[1].tool_executions[0].result_json;
        assert!(recall_res.contains("\"dedup_unchanged\":true"));
        assert!(!recall_res.contains("\"id\":\"PIN-42\""));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn grounded_transducer_grounds_evidence_and_repairs_ungrounded_symbols_via_counterexample() {
        struct TransducerDelib {
            steps: std::collections::VecDeque<Vec<ModelStreamDelta>>,
            prompts: Arc<Mutex<Vec<StratifiedPrompt>>>,
            desc: ModelDescriptor,
        }
        impl StochasticModelPort for TransducerDelib {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.desc
            }
            fn model_fingerprint(&self) -> &str {
                "transducer-test-delib"
            }
        }
        impl DeliberativeStreamPort for TransducerDelib {
            type Err = ModelPortError;
            type Stream = std::vec::IntoIter<Result<ModelStreamDelta, ModelPortError>>;
            fn stream_turn(
                &mut self,
                prompt: &StratifiedPrompt,
                _tool_grammar: ToolGrammarMode<'_>,
                _sampling: SamplingPolicy,
            ) -> Result<Self::Stream, Self::Err> {
                self.prompts.lock().unwrap().push(prompt.clone());
                let items = self.steps.pop_front().unwrap_or_default();
                Ok(items.into_iter().map(Ok).collect::<Vec<_>>().into_iter())
            }
        }

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hexcore-transducer-{nanos}"));
        fs::create_dir_all(base.join("src")).unwrap();
        fs::write(
            base.join("src/epistemic.rs"),
            "pub struct OracleWarrantProof { _private: () }\npub fn execute_verify_milestone(exit: i32) -> bool { exit == 0 }\n",
        )
        .unwrap();
        let canon_base = fs::canonicalize(&base).unwrap();

        let prompts = Arc::new(Mutex::new(Vec::new()));
        let mut delib = TransducerDelib {
            steps: std::collections::VecDeque::from([
                // Turn 0 fabricates `hallucinated_warrant_check`, triggering counterexample repair.
                vec![
                    ModelStreamDelta::VisibleTextDelta(String::from(
                        "In `app:src/epistemic.rs`, `OracleWarrantProof` calls `hallucinated_warrant_check`.",
                    )),
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ],
                // Turn 1 repairs strictly to grounded symbols.
                vec![
                    ModelStreamDelta::VisibleTextDelta(String::from(
                        "In `app:src/epistemic.rs`, `OracleWarrantProof` is checked by `execute_verify_milestone`.",
                    )),
                    ModelStreamDelta::Terminal(StopReason::EndTurn),
                ],
            ]),
            prompts: Arc::clone(&prompts),
            desc: ModelDescriptor::default(),
        };
        let mut router = ModelRouter::new(&mut delib);
        let mut repos = BTreeMap::new();
        repos.insert(String::from("app"), canon_base);
        let mut cfg = SessionConfig::new(
            "transducer-1",
            "You are HexCore.",
            "Explain how OracleWarrantProof and verify_milestone work.",
            "local",
            "qwen3-4b-instruct",
            4,
            512,
            repos,
            false,
            true,
        );
        cfg.usable_input_tokens = 2_600;
        cfg.neurosymbolic_arm = NeurosymbolicArm::GROUNDED_TRANSDUCER
            | NeurosymbolicArm::RELATIONAL_BLACKBOARD
            | NeurosymbolicArm::CEGIS_ORACLE;
        cfg.seed_paths = vec![String::from("src/epistemic.rs")];

        let spent = AtomicU64::new(0);
        let telemetry = hexcore_ports::telemetry::NoopTelemetryPort;
        let out = SessionDriver::run(&mut router, &cfg, &spent, &telemetry, None, None);

        assert_eq!(out.status, "ok");
        assert_eq!(out.turns, 2);
        assert_eq!(out.tool_calls, 0);
        assert_eq!(out.verified_citations, 1);
        assert_eq!(out.invalid_citations, 0);
        assert_eq!(out.verified_symbols, 2);
        assert_eq!(out.ungrounded_symbols, 0);

        let captured = prompts.lock().unwrap();
        assert_eq!(captured.len(), 2);
        // Zero tools exposed in Zone 1 under GROUNDED_TRANSDUCER.
        assert!(captured[0].structured.as_ref().unwrap().tools.is_empty());
        // Turn 0 prompt contains grounded SPO + suffix-matched verbatim symbol body.
        let t0_user = captured[0]
            .structured
            .as_ref()
            .unwrap()
            .messages
            .iter()
            .find_map(|m| match m {
                ProjectedMessage::User(u) => Some(u.as_str()),
                _ => None,
            })
            .unwrap();
        assert!(t0_user.contains("[Symbolic Pre-Grounded Evidence"));
        assert!(t0_user.contains("pub fn execute_verify_milestone"));
        // Turn 1 prompt contains the formal counterexample naming the fabricated symbol.
        let t1_has_cex = captured[1]
            .structured
            .as_ref()
            .unwrap()
            .messages
            .iter()
            .any(|m| match m {
                ProjectedMessage::User(u) => {
                    u.contains("[COUNTEREXAMPLE]") && u.contains("hallucinated_warrant_check")
                }
                _ => false,
            });
        assert!(t1_has_cex);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn grounded_transducer_runs_json_schema_query_plan_and_grounded_report_passes() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("hexcore-transducer-schema-{nanos}"));
        fs::create_dir_all(base.join("src")).unwrap();
        fs::write(
            base.join("src/epistemic.rs"),
            "pub struct OracleWarrantProof { _private: () }\npub fn execute_verify_milestone(exit: i32) -> bool { exit == 0 }\n",
        )
        .unwrap();
        let canon_base = fs::canonicalize(&base).unwrap();

        let mut delib = FakeLlmAdapter::new(8);
        let mut decider = FakeLlmAdapter::new(8);
        // Pass 1: QueryPlan JSON.
        decider.push_script(FakeTurnScript::text(
            r#"{"intent":"verify","target_files":["src/epistemic.rs"],"target_symbols":["OracleWarrantProof","verify_milestone"],"questions":["How are warrants minted?"],"needs_clarification":false}"#,
        ));
        // Pass 3 attempt 0: includes an ungrounded symbol -> triggers deterministic counterexample.
        decider.push_script(FakeTurnScript::text(
            r#"{"claims":[{"topic":"Warrant","statement":"Uses fake_check.","cited_files":["app:src/epistemic.rs"],"cited_symbols":["fake_check"],"epistemic_status":"verified"}],"gaps":[],"next_checks":[]}"#,
        ));
        // Pass 3 attempt 1: repaired strictly to observed symbols.
        decider.push_script(FakeTurnScript::text(
            r#"{"claims":[{"topic":"Warrant","statement":"OracleWarrantProof is checked by execute_verify_milestone.","cited_files":["app:src/epistemic.rs"],"cited_symbols":["OracleWarrantProof","execute_verify_milestone"],"epistemic_status":"verified"}],"gaps":["No negative probe observed."],"next_checks":["Add negative_probe test."]}"#,
        ));

        let mut router = ModelRouter::new(&mut delib).with_decider(&mut decider);
        let mut repos = BTreeMap::new();
        repos.insert(String::from("app"), canon_base);
        let mut cfg = SessionConfig::new(
            "transducer-schema-1",
            "You are HexCore.",
            "Verify OracleWarrantProof and verify_milestone.",
            "local",
            "qwen3-4b-instruct",
            4,
            512,
            repos,
            false,
            true,
        );
        cfg.usable_input_tokens = 2_600;
        cfg.neurosymbolic_arm = NeurosymbolicArm::GROUNDED_TRANSDUCER
            | NeurosymbolicArm::RELATIONAL_BLACKBOARD
            | NeurosymbolicArm::CEGIS_ORACLE;

        let spent = AtomicU64::new(0);
        let telemetry = hexcore_ports::telemetry::NoopTelemetryPort;
        let out = SessionDriver::run(&mut router, &cfg, &spent, &telemetry, None, None);

        assert_eq!(out.status, "ok");
        assert_eq!(out.turns, 2);
        assert_eq!(out.tool_calls, 0);
        assert_eq!(out.verified_citations, 1);
        assert_eq!(out.invalid_citations, 0);
        assert_eq!(out.verified_symbols, 2);
        assert_eq!(out.ungrounded_symbols, 0);
        assert!(out.final_visible.contains("`OracleWarrantProof`"));
        assert!(out.final_visible.contains("`execute_verify_milestone`"));

        let _ = fs::remove_dir_all(&base);
    }
}
