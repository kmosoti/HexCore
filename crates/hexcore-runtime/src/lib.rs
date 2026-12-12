//! Composition-root library wiring adapters, ports, and `hexcore-kernel`.
//!
//! Every CLI and batch evaluation workflow executes through [`SessionDriver`]
//! and [`ModelRouter`] over `CoreState` and `SessionLedger` so outer surfaces
//! never maintain parallel conversation state or invoke model ports outside
//! the 9-phase Sans-I/O kernel lifecycle.

pub mod catalog;
pub mod composite;
pub mod config;
pub mod credentials;
pub mod hierarchy;
pub mod pricing;
pub mod probes;
pub mod session;
pub mod surface_driver;
pub mod transducer;
pub mod workspace_tools;

pub use composite::{CompositeOutcome, CompositeRunner, CompositeStatus};
pub use config::{UserConfig, default_config_path, load_config, save_config};
pub use credentials::{
    ZeroizingString, clear_provider_key, default_store_path, load_provider_secret, load_store,
    resolve_api_key_noninteractive, store_provider_key, zeroize_string,
};
pub use hexcore_kernel::context::{ConvergencePolicy, ModelDialect};
pub use hierarchy::{
    ContextHierarchy, MAX_HANDOFF_WORDS, MAX_MISSION_BYTES, MilestoneItem,
    build_deterministic_handoff, enforce_handoff_word_limit, scaffold_context_dir,
    verify_milestone_tool_spec, write_handoff_atomic,
};
pub use pricing::{PricingSchedule, reconcile_budget_nusd, try_reserve_budget_nusd};
pub use probes::{profile_probe_tool_spec, verify_probe_tool_spec};
pub use session::{
    ExtraToolHandler, ExtraToolOutput, ModelRouter, NeurosymbolicArm, PersistentSession,
    SessionConfig, SessionDriver, SessionOutcome, ToolExecTrace, TurnTrace,
};
pub use surface_driver::{InteractiveSurfaceDriver, SurfaceChannel};
pub use transducer::{
    ClaimEpistemicStatus, GroundedClaim, GroundedReport, QueryPlan, TransducerIntent,
    detect_output_integrity_fault, resolve_observed_symbol_matches,
};
pub use workspace_tools::{
    ArenaSpillBridge, build_workspace_policy_gate, canonicalize_repos, is_safe_rel_path,
    resolve_confined_path, verify_citations, verify_grounded_citations, workspace_tool_specs,
};
