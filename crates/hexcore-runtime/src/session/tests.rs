//! Unit and integration tests for [`super::PersistentSession`] and [`super::SessionDriver`].

use super::epistemic::*;
use hexcore_ports::blackboard::SymbolicConstraintSpec;
use hexcore_ports::compaction::CompactionRequest;
use hexcore_ports::model::SamplingPolicy;
use std::collections::BTreeMap;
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
    let ro_outcome = SessionDriver::run(&mut ro_router, &ro_cfg, &spent, &telemetry, None, None);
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
                    json_args_fragment: String::from("{\"repo\":\"sample\",\"rel_path\":\"a.rs\"}"),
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

#[test]
fn persistent_session_retains_blackboard_across_turns_and_recovers_parked_confirm_from_wal() {
    use hexcore_memory::WalLedgerStore;
    use hexcore_ports::containment::{
        EvaluatorTier, InterventionVerdict as GateVerdict, PolicyEvaluator,
    };
    use hexcore_ports::telemetry::NoopTelemetryPort;

    struct ConfirmWriteEvaluator;
    impl PolicyEvaluator for ConfirmWriteEvaluator {
        fn evaluator_id(&self) -> &'static str {
            "confirm_write_rule"
        }
        fn tier(&self) -> EvaluatorTier {
            EvaluatorTier::Tier1Dynamic
        }
        fn evaluate(&mut self, args: &ResolvedArgs) -> GateVerdict {
            if args.tool_name == "patch_apply" {
                GateVerdict::Confirm {
                    rule_id: String::from("confirm_write_rule"),
                    prompt: String::from("Approve writing release marker?"),
                }
            } else {
                GateVerdict::Proceed
            }
        }
    }

    let dir = std::env::temp_dir().join(format!("hexcore-s5-wal-park-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let src_file = dir.join("lib.rs");
    fs::write(&src_file, "pub fn alpha_unique_symbol() -> u32 { 7 }\n").unwrap();
    let wal_file = dir.join("session.wal");

    let mut repos = BTreeMap::new();
    repos.insert(String::from("demo"), dir.clone());

    let mut cfg = SessionConfig::new(
        "s5-test",
        "System test prompt.",
        "Turn 1",
        "fake",
        "fake-1",
        4,
        512,
        repos,
        true,
        true,
    );
    cfg.work_item_id = 8400;
    cfg.neurosymbolic_arm = NeurosymbolicArm::RELATIONAL_BLACKBOARD;

    let expected_digest;
    {
        let mut fake = FakeLlmAdapter::new(64);
        fake.push_script(FakeTurnScript::reasoning_with_tools(
            "",
            None,
            vec![FakeToolCall {
                call_id: String::from("call_read_1"),
                tool_name: String::from("read_slice"),
                args_json: String::from(
                    r#"{"repo":"demo","rel_path":"lib.rs","start_line":1,"end_line":5}"#,
                ),
            }],
        ));
        fake.push_script(FakeTurnScript::text("Read alpha_unique_symbol in Turn 1."));
        fake.push_script(FakeTurnScript::reasoning_with_tools(
                "",
                None,
                vec![FakeToolCall {
                    call_id: String::from("call_patch_2"),
                    tool_name: String::from("patch_apply"),
                    args_json: String::from(
                        r#"{"repo":"demo","rel_path":"lib.rs","hunks":[{"search":"pub fn alpha_unique_symbol() -> u32 { 7 }","replace":"pub fn alpha_unique_symbol() -> u32 { 42 }"}]}"#,
                    ),
                }],
            ));
        let mut router = ModelRouter::new(&mut fake);
        let wal = WalLedgerStore::open(&wal_file).unwrap();
        let mut session =
            PersistentSession::open_with_store(cfg.clone(), &router, None, Box::new(wal)).unwrap();
        session.register_policy_evaluator(Box::new(ConfirmWriteEvaluator));
        session.set_park_expires_at_ms(Some(5_000));

        let spent = AtomicU64::new(0);
        let mut sandbox = LinuxOsSandbox::default();
        let out1 = session.run_user_turn(
            "Inspect lib.rs",
            &mut router,
            &spent,
            &NoopTelemetryPort,
            None,
            None,
            &mut sandbox,
        );
        assert_eq!(out1.status, "ok");
        assert!(
            session
                .blackboard()
                .observed_identifiers()
                .contains("alpha_unique_symbol"),
            "Turn 1 observed symbol must be recorded on PersistentSession blackboard"
        );

        // Turn 2 triggers ConfirmPending -> parks with SHA-256 digest and persists to WAL!
        let out2 = session.run_user_turn(
            "Write marker.txt",
            &mut router,
            &spent,
            &NoopTelemetryPort,
            None,
            None,
            &mut sandbox,
        );
        assert_eq!(
            out2.status, "parked",
            "out2.error={:?}, trajectory={:?}",
            out2.error, out2.trajectory
        );
        // Turn 1 blackboard knowledge is STILL intact in Turn 2!
        assert!(
            session
                .blackboard()
                .observed_identifiers()
                .contains("alpha_unique_symbol"),
            "PersistentSession blackboard must survive across turns without amnesia"
        );
        expected_digest = session
            .parked_confirm_digest()
            .expect("must have confirm digest");
        assert_ne!(expected_digest, [0u8; 32]);
    } // Drop PersistentSession + WalLedgerStore completely (simulated process exit!)

    // Cold-rehydrate PersistentSession from WAL in a fresh instance and resume!
    let mut fake_reload = FakeLlmAdapter::new(64);
    let router_reload = ModelRouter::new(&mut fake_reload);
    let wal_reload = WalLedgerStore::open(&wal_file).unwrap();
    let mut recovered =
        PersistentSession::open_with_store(cfg, &router_reload, None, Box::new(wal_reload))
            .unwrap();
    assert_eq!(recovered.parked_confirm_digest(), Some(expected_digest));

    let mut sandbox = LinuxOsSandbox::default();
    // Wrong digest rejected!
    let bad_resume = recovered.resume_parked_turn(
        true,
        Some([0xFF; 32]),
        None,
        1_000,
        &NoopTelemetryPort,
        None,
        &mut sandbox,
    );
    assert_eq!(bad_resume.status, "error");

    // Expired timestamp rejected!
    let expired_resume = recovered.resume_parked_turn(
        true,
        Some(expected_digest),
        None,
        9_000,
        &NoopTelemetryPort,
        None,
        &mut sandbox,
    );
    assert_eq!(expired_resume.status, "error");

    // Valid digest within expiry executes write_file and seals turn!
    let ok_resume = recovered.resume_parked_turn(
        true,
        Some(expected_digest),
        Some(String::from("operator verified")),
        2_000,
        &NoopTelemetryPort,
        None,
        &mut sandbox,
    );
    assert_eq!(
        ok_resume.status, "ok",
        "resume error: {:?}",
        ok_resume.error
    );
    assert!(
        fs::read_to_string(&src_file).unwrap().contains("42"),
        "final_visible={}",
        ok_resume.final_visible
    );
    assert!(recovered.parked_checkpoint().is_none());

    let _ = fs::remove_dir_all(&dir);
}
