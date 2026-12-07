use std::collections::BTreeMap;
use std::sync::atomic::AtomicU64;

use hexcore_arena::StepArena;
use hexcore_kernel::context::{
    ProjectionConfig, RuleOverflowPolicy, SessionPrefix, SignatureDomain, VolatileTail,
    project_context_in,
};
use hexcore_kernel::ledger::{RequestId, TurnId, TurnStatus};
use hexcore_kernel::step::{CoreInput, CoreState, TokenBudgetSnapshot, step};
use hexcore_ports::telemetry::NoopTelemetryPort;
use hexcore_runtime::{ModelRouter, SessionConfig, SessionDriver};
use llm_fake::{FakeLlmAdapter, FakeTurnScript};

#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

#[test]
fn dhat_profiles_step_arena_projection_and_session_driver() {
    let mut builder = dhat::Profiler::builder().testing();
    if let Some(out_path) = std::env::var_os("HEXCORE_DHAT_OUT") {
        builder = builder.file_name(out_path);
    }
    let _profiler = builder.build();

    let prefix = SessionPrefix::new(
        String::from("You are HexCore."),
        String::from("workspace-readonly"),
        &["# Rules\nStay deterministic.\n"],
        RuleOverflowPolicy::ClampUtf8Boundary,
        Vec::new(),
        Vec::new(),
    )
    .expect("prefix");
    let cfg = ProjectionConfig {
        target_domain: SignatureDomain::None,
        origin_domain: SignatureDomain::None,
        require_intra_turn_reasoning: false,
        fold_sealed_reasoning: true,
        inline_tool_token_cap: 16_384,
        shadow_bytes_per_token: 3,
    };

    let mut state = CoreState::new(hexcore_kernel::ledger::WorkItemId(7), 8);
    step(
        &mut state,
        CoreInput::Submit {
            request_id: RequestId(1),
            turn_id: TurnId(1),
            text: String::from("profile step arena"),
        },
    )
    .expect("submit");
    let epoch = state.lease.epoch;
    step(
        &mut state,
        CoreInput::LeaseReady {
            epoch,
            budget: TokenBudgetSnapshot {
                usable_input_tokens: 32_768,
                pressure_tokens: 512,
                shadow_delta_tokens: 0,
            },
        },
    )
    .expect("lease ready");
    step(
        &mut state,
        CoreInput::CompactionSettled {
            compacted_summary_event: None,
        },
    )
    .expect("compaction");

    let mut step_arena = StepArena::new(512 * 1024, true).expect("step arena");
    let before_proj = dhat::HeapStats::get();
    for _ in 0..32 {
        let projected = project_context_in(
            &state.ledger,
            &prefix,
            Some(TurnId(1)),
            TurnStatus::Active,
            VolatileTail::default(),
            &cfg,
            &step_arena,
        )
        .expect("project_context_in");
        assert!(!projected.zone2_entries.is_empty());
        drop(projected);
        let reset_stats = step_arena.reset().expect("arena reset");
        assert_eq!(step_arena.used_bytes(), 0);
        assert!(reset_stats.peak_bytes > 0);
    }
    let after_proj = dhat::HeapStats::get();

    let mut fake = FakeLlmAdapter::new(16);
    fake.push_script(FakeTurnScript::text("Profiling pass complete."));
    let mut router = ModelRouter::new(&mut fake);
    let sess_cfg = SessionConfig::new(
        "dhat-profile",
        "Profile session.",
        "Emit one response.",
        "fake",
        "llm-fake",
        2,
        0,
        BTreeMap::new(),
        false,
        true,
    );
    let spent = AtomicU64::new(0);
    let outcome = SessionDriver::run(
        &mut router,
        &sess_cfg,
        &spent,
        &NoopTelemetryPort,
        None,
        None,
    );
    assert_eq!(outcome.status, "ok");

    let final_stats = dhat::HeapStats::get();
    let proj_delta_blocks = after_proj
        .total_blocks
        .saturating_sub(before_proj.total_blocks);
    let proj_delta_bytes = after_proj
        .total_bytes
        .saturating_sub(before_proj.total_bytes);
    println!(
        "[dhat_summary] total_blocks={} total_bytes={} max_blocks={} max_bytes={} proj_32x_blocks={} proj_32x_bytes={}",
        final_stats.total_blocks,
        final_stats.total_bytes,
        final_stats.max_blocks,
        final_stats.max_bytes,
        proj_delta_blocks,
        proj_delta_bytes
    );
}
