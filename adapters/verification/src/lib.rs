//! Offline adversarial verification gates (Critic, Challenger, Anti-Mocking
//! Auditor, Success Auditor) and Goal-Mode `floor(log2(b))` stop-hook runner.
//!
//! Zero live LLM spend (`$0`): operates solely on captured pipe receipts and
//! deterministic `adapters/llm-fake` test artifacts.

use hexcore_kernel::epistemic::{ObligationId, OracleWarrantProof, mint_oracle_warrant};
use hexcore_ports::blackboard::{CounterexampleWitness, OracleKind};
use hexcore_ports::topology::IntegrityMode;
use hexcore_ports::verification::{
    AuditedOutputProof, CheckStatus, GateDecision, GateRejection, GateStage, HalvingBudget,
    TerminalReceipt, VerificationGatePort, VerificationReport, audit_stream_output,
    seal_verification,
};

/// Borrowed raw pipe output paired with a [`TerminalReceipt`] for linear-time
/// anti-mocking inspection.
#[derive(Debug, Clone, Copy)]
pub struct CapturedOutput<'a> {
    pub receipt: &'a TerminalReceipt,
    pub stdout: &'a [u8],
    pub stderr: &'a [u8],
}

/// Static design and adversarial-probe preconditions audited by Critic and Challenger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditPreconditions {
    pub prompt_digest: [u8; 32],
    pub architecture_ok: bool,
    pub complexity_documented: bool,
    pub negative_probes_passed: bool,
    pub required_commands: Vec<String>,
}

/// Deterministic verification adapter implementing [`VerificationGatePort`] with
/// infallible local evaluation (`Err = !`).
#[derive(Debug, Clone)]
pub struct HexVerificationAdapter {
    preconditions: AuditPreconditions,
    captured_streams: Vec<(String, Vec<u8>, Vec<u8>)>,
}

impl HexVerificationAdapter {
    /// Creates a verification adapter bound to `preconditions`.
    #[must_use]
    pub fn new(preconditions: AuditPreconditions) -> Self {
        Self {
            preconditions,
            captured_streams: Vec::new(),
        }
    }

    /// Attaches captured anonymous-pipe stdout/stderr bytes for a receipt command.
    pub fn attach_captured_stream(
        &mut self,
        command: impl Into<String>,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    ) {
        self.captured_streams.push((command.into(), stdout, stderr));
    }

    fn find_streams(&self, command: &str) -> Option<(&[u8], &[u8])> {
        self.captured_streams
            .iter()
            .rev()
            .find(|(cmd, _, _)| cmd == command)
            .map(|(_, out, err)| (out.as_slice(), err.as_slice()))
    }
}

/// Inspects a captured receipt and its raw stdout/stderr bytes in `O(L)` time
/// without regex backtracking.
///
/// Permits `adapters/llm-fake` offline LLM wire fakes while rejecting empty test
/// suites, ignored tests in strict mode, unconfined runs, and SUT mock markers.
pub fn audit_captured_output(
    mode: IntegrityMode,
    captured: CapturedOutput<'_>,
) -> Result<AuditedOutputProof, String> {
    let r = captured.receipt;
    if r.command.trim().is_empty() {
        return Err("empty command string in terminal receipt".into());
    }
    if !r.sandbox_confined {
        return Err(format!(
            "command '{}' ran outside OS sandbox confinement",
            r.command
        ));
    }
    if r.status != CheckStatus::Passed {
        return Err(format!(
            "command '{}' reported non-passing status {:?}",
            r.command, r.status
        ));
    }
    if r.exit_code != 0 {
        return Err(format!(
            "command '{}' exited with non-zero code {}",
            r.command, r.exit_code
        ));
    }

    audit_stream_output(mode, &r.command, captured.stdout, captured.stderr)
}

impl VerificationGatePort for HexVerificationAdapter {
    type Err = !;

    fn evaluate_stages(
        &mut self,
        integrity_mode: IntegrityMode,
        receipts: &[TerminalReceipt],
    ) -> Result<VerificationReport, Self::Err> {
        let critic_passed = self.preconditions.prompt_digest != [0u8; 32]
            && self.preconditions.architecture_ok
            && self.preconditions.complexity_documented;
        if !critic_passed {
            return Ok(VerificationReport {
                critic_passed: false,
                challenger_passed: false,
                anti_mocking_passed: false,
                required_checks_passed: false,
                rejection: Some(GateRejection {
                    stage: GateStage::Critic,
                    reason: "Critic rejected: missing prompt digest, boundary check, or complexity bound"
                        .into(),
                    failing_receipts: Vec::new(),
                }),
                receipts: receipts.to_vec(),
                audited_outputs: Vec::new(),
            });
        }

        let challenger_passed = self.preconditions.negative_probes_passed;
        if !challenger_passed {
            return Ok(VerificationReport {
                critic_passed: true,
                challenger_passed: false,
                anti_mocking_passed: false,
                required_checks_passed: false,
                rejection: Some(GateRejection {
                    stage: GateStage::Challenger,
                    reason: "Challenger rejected: negative probes did not pass".into(),
                    failing_receipts: Vec::new(),
                }),
                receipts: receipts.to_vec(),
                audited_outputs: Vec::new(),
            });
        }

        let mut anti_mock_failures = Vec::new();
        let mut audited_outputs = Vec::with_capacity(receipts.len());
        let mut first_reason = None;
        for r in receipts {
            let Some((stdout, stderr)) = self.find_streams(&r.command) else {
                if first_reason.is_none() {
                    first_reason = Some(format!(
                        "command '{}' has no captured stdout/stderr stream attached",
                        r.command
                    ));
                }
                anti_mock_failures.push(r.clone());
                continue;
            };
            match audit_captured_output(
                integrity_mode,
                CapturedOutput {
                    receipt: r,
                    stdout,
                    stderr,
                },
            ) {
                Ok(proof) => audited_outputs.push(proof),
                Err(reason) => {
                    if first_reason.is_none() {
                        first_reason = Some(reason);
                    }
                    anti_mock_failures.push(r.clone());
                }
            }
        }

        if let Some(reason) = first_reason {
            return Ok(VerificationReport {
                critic_passed: true,
                challenger_passed: true,
                anti_mocking_passed: false,
                required_checks_passed: false,
                rejection: Some(GateRejection {
                    stage: GateStage::AntiMockingAuditor,
                    reason,
                    failing_receipts: anti_mock_failures,
                }),
                receipts: receipts.to_vec(),
                audited_outputs: Vec::new(),
            });
        }

        let missing_required: Vec<&str> = self
            .preconditions
            .required_commands
            .iter()
            .map(String::as_str)
            .filter(|req| {
                !receipts
                    .iter()
                    .any(|r| r.command == *req && r.status == CheckStatus::Passed)
            })
            .collect();

        if !missing_required.is_empty() || receipts.is_empty() {
            return Ok(VerificationReport {
                critic_passed: true,
                challenger_passed: true,
                anti_mocking_passed: true,
                required_checks_passed: false,
                rejection: Some(GateRejection {
                    stage: GateStage::SuccessAuditor,
                    reason: format!(
                        "Success Auditor rejected: missing required passing receipts ({})",
                        missing_required.join(", ")
                    ),
                    failing_receipts: Vec::new(),
                }),
                receipts: receipts.to_vec(),
                audited_outputs: Vec::new(),
            });
        }

        Ok(VerificationReport {
            critic_passed: true,
            challenger_passed: true,
            anti_mocking_passed: true,
            required_checks_passed: true,
            rejection: None,
            receipts: receipts.to_vec(),
            audited_outputs,
        })
    }
}

/// Goal-Mode stop-hook entrypoint: runs all four gates infallibly and seals via
/// `hexcore_ports::verification::seal_verification`, halving `budget` on failure.
///
/// Time complexity: `O(R + L)` across `R` receipts and `L` captured pipe bytes.
/// Space complexity: `O(R)`.
#[must_use]
pub fn evaluate_goal_stop(
    adapter: &mut HexVerificationAdapter,
    integrity_mode: IntegrityMode,
    receipts: &[TerminalReceipt],
    budget: &mut HalvingBudget,
) -> GateDecision {
    let Ok(report) = adapter.evaluate_stages(integrity_mode, receipts);
    seal_verification(integrity_mode, report, budget)
}

/// Extracts a compact [`CounterexampleWitness`] (`<= 1,024` bytes) from raw oracle
/// stdout/stderr streams in a single `O(B)` linear scan without regex backtracking.
#[must_use]
pub fn extract_counterexample_witness(
    oracle_kind: OracleKind,
    stdout: &[u8],
    stderr: &[u8],
    obligation: Option<ObligationId>,
    falsifiability_proven: bool,
) -> CounterexampleWitness {
    let combined_err = String::from_utf8_lossy(stderr);
    let combined_out = String::from_utf8_lossy(stdout);
    let primary_stream = if !combined_err.trim().is_empty() {
        combined_err.as_ref()
    } else {
        combined_out.as_ref()
    };

    let mut error_code = String::from(match oracle_kind {
        OracleKind::Compiler => "COMPILE_ERR",
        OracleKind::TestSuite => "TEST_FAILED",
        OracleKind::Kani => "KANI_FAILED",
        OracleKind::SymbolicConstraint => "CONSTRAINT_VIOLATION",
    });
    let mut rel_path: Option<String> = None;
    let mut line_span: Option<(u32, u32)> = None;
    let mut message_line: Option<&str> = None;

    for raw_line in primary_stream.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(after) = line.strip_prefix("error[")
            && let Some((code, rest)) = after.split_once(']')
        {
            error_code = code.trim().to_owned();
            let msg = rest.strip_prefix(':').unwrap_or(rest).trim();
            message_line = Some(if msg.is_empty() { line } else { msg });
        } else if line.starts_with("error:") && message_line.is_none() {
            message_line = Some(line);
        } else if line.contains("VERIFICATION:- FAILED") {
            error_code = String::from("KANI_FAILED");
            message_line = Some(line);
        } else if line.contains("FAILED") && message_line.is_none() {
            error_code = String::from("TEST_FAILED");
            message_line = Some(line);
        }

        if rel_path.is_none()
            && let Some(loc) = line.strip_prefix("-->").map(str::trim)
            && let Some((path, line_col)) = loc.split_once(':')
        {
            rel_path = Some(path.trim().to_owned());
            if let Some(line_num) = line_col
                .split(':')
                .next()
                .and_then(|s| s.trim().parse::<u32>().ok())
            {
                line_span = Some((line_num, line_num));
            }
        }
        if message_line.is_some() && rel_path.is_some() {
            break;
        }
    }

    let fallback = message_line.unwrap_or_else(|| {
        primary_stream
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("oracle failed with empty diagnostics")
            .trim()
    });

    CounterexampleWitness::bounded(
        oracle_kind,
        error_code,
        rel_path,
        line_span,
        fallback,
        obligation,
        falsifiability_proven,
    )
}

/// Enforces differential falsifiability between a `positive` patched run (`exit_code == 0`)
/// and a `negative` unpatched/mutant run (`exit_code != 0`), minting [`OracleWarrantProof`]
/// or returning a [`GateStage::Challenger`] rejection on vacuous Gettier tautologies (`O(1)`).
pub fn verify_differential_falsifiability(
    positive: &TerminalReceipt,
    negative: &TerminalReceipt,
) -> Result<OracleWarrantProof, GateRejection> {
    let confined = positive.sandbox_confined && negative.sandbox_confined;
    mint_oracle_warrant(positive.exit_code, negative.exit_code, confined).map_err(|err| {
        GateRejection {
            stage: GateStage::Challenger,
            reason: format!("differential falsifiability rejected ({err:?})"),
            failing_receipts: vec![positive.clone(), negative.clone()],
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_preconditions() -> AuditPreconditions {
        AuditPreconditions {
            prompt_digest: [7u8; 32],
            architecture_ok: true,
            complexity_documented: true,
            negative_probes_passed: true,
            required_commands: vec!["cargo test --workspace".into()],
        }
    }

    fn receipt_with_streams(
        cmd: &str,
        status: CheckStatus,
        exit_code: i32,
        confined: bool,
        stdout: &[u8],
        stderr: &[u8],
    ) -> TerminalReceipt {
        TerminalReceipt {
            command: cmd.into(),
            exit_code,
            stdout_digest: hexcore_ports::verification::sha256_bytes(stdout),
            stderr_digest: hexcore_ports::verification::sha256_bytes(stderr),
            sandbox_confined: confined,
            status,
        }
    }

    fn receipt(cmd: &str, status: CheckStatus, exit_code: i32, confined: bool) -> TerminalReceipt {
        receipt_with_streams(cmd, status, exit_code, confined, b"", b"")
    }

    #[test]
    fn exhaustive_budget_halving_bound_and_cumulative_cost_ceiling() {
        for b in 0..=4096u64 {
            let mut budget = HalvingBudget::new(b);
            let mut retry_spend_upper_bound = 0u64;
            while let Some(rem) = budget.on_rejection() {
                retry_spend_upper_bound += rem;
            }
            let expected_rounds = if b <= 1 { 0 } else { b.ilog2() };
            assert_eq!(budget.rounds_used(), expected_rounds, "failed for b={b}");
            assert!(
                retry_spend_upper_bound <= b,
                "cumulative retry spend {retry_spend_upper_bound} exceeded initial budget {b}"
            );
        }

        let mut max_budget = HalvingBudget::new(u64::MAX);
        while max_budget.on_rejection().is_some() {}
        assert_eq!(max_budget.rounds_used(), 63);
    }

    #[test]
    fn goal_stop_terminates_in_floor_log2_rounds_and_recovers_before_exhaustion() {
        let mut adapter = HexVerificationAdapter::new(valid_preconditions());
        let bad = vec![receipt(
            "cargo test --workspace",
            CheckStatus::Failed,
            1,
            true,
        )];

        let mut budget = HalvingBudget::new(8);
        assert!(matches!(
            evaluate_goal_stop(&mut adapter, IntegrityMode::Development, &bad, &mut budget),
            GateDecision::Rejected {
                remaining_budget: 4,
                ..
            }
        ));
        assert!(matches!(
            evaluate_goal_stop(&mut adapter, IntegrityMode::Development, &bad, &mut budget),
            GateDecision::Rejected {
                remaining_budget: 2,
                ..
            }
        ));
        assert!(matches!(
            evaluate_goal_stop(&mut adapter, IntegrityMode::Development, &bad, &mut budget),
            GateDecision::Rejected {
                remaining_budget: 1,
                ..
            }
        ));
        assert!(matches!(
            evaluate_goal_stop(&mut adapter, IntegrityMode::Development, &bad, &mut budget),
            GateDecision::Exhausted { .. }
        ));
        assert_eq!(budget.rounds_used(), 3);

        // Recovery on round 2 mints CompletionProof without exhausting budget.
        let mut recovery_budget = HalvingBudget::new(5);
        assert!(matches!(
            evaluate_goal_stop(
                &mut adapter,
                IntegrityMode::Demo,
                &bad,
                &mut recovery_budget
            ),
            GateDecision::Rejected {
                remaining_budget: 2,
                ..
            }
        ));
        let good_stdout =
            b"test result: ok. 12 passed; 0 failed; 0 ignored; using adapters/llm-fake\n";
        let good = vec![receipt_with_streams(
            "cargo test --workspace",
            CheckStatus::Passed,
            0,
            true,
            good_stdout,
            b"",
        )];
        adapter.attach_captured_stream("cargo test --workspace", good_stdout.to_vec(), Vec::new());
        assert!(matches!(
            evaluate_goal_stop(
                &mut adapter,
                IntegrityMode::StrictFromScratchBenchmark,
                &good,
                &mut recovery_budget
            ),
            GateDecision::Accepted(_)
        ));
        assert_eq!(recovery_budget.rounds_used(), 1);
    }

    #[test]
    fn anti_mocking_rejects_not_run_unconfined_empty_suites_and_strict_ignored() {
        let modes = [
            IntegrityMode::Development,
            IntegrityMode::Demo,
            IntegrityMode::StrictFromScratchBenchmark,
        ];

        for mode in modes {
            let mut adapter = HexVerificationAdapter::new(valid_preconditions());
            let mut budget = HalvingBudget::new(16);

            let not_run = vec![receipt(
                "cargo test --workspace",
                CheckStatus::NotRun,
                0,
                true,
            )];
            assert!(matches!(
                evaluate_goal_stop(&mut adapter, mode, &not_run, &mut budget),
                GateDecision::Rejected {
                    rejection: GateRejection {
                        stage: GateStage::AntiMockingAuditor,
                        ..
                    },
                    ..
                }
            ));

            let unconfined = vec![receipt(
                "cargo test --workspace",
                CheckStatus::Passed,
                0,
                false,
            )];
            assert!(matches!(
                evaluate_goal_stop(&mut adapter, mode, &unconfined, &mut budget),
                GateDecision::Rejected {
                    rejection: GateRejection {
                        stage: GateStage::AntiMockingAuditor,
                        ..
                    },
                    ..
                }
            ));

            let good_receipt = vec![receipt(
                "cargo test --workspace",
                CheckStatus::Passed,
                0,
                true,
            )];
            adapter.attach_captured_stream(
                "cargo test --workspace",
                b"test result: ok. 0 passed; 0 failed; 0 ignored\n".to_vec(),
                Vec::new(),
            );
            assert!(matches!(
                evaluate_goal_stop(&mut adapter, mode, &good_receipt, &mut budget),
                GateDecision::Rejected {
                    rejection: GateRejection {
                        stage: GateStage::AntiMockingAuditor,
                        ..
                    },
                    ..
                }
            ));
        }

        // StrictFromScratchBenchmark rejects nonzero ignored tests, while llm-fake passes.
        let mut strict_adapter = HexVerificationAdapter::new(valid_preconditions());
        let good_receipt = vec![receipt(
            "cargo test --workspace",
            CheckStatus::Passed,
            0,
            true,
        )];
        strict_adapter.attach_captured_stream(
            "cargo test --workspace",
            b"test result: ok. 5 passed; 0 failed; 1 ignored\n".to_vec(),
            Vec::new(),
        );
        let mut budget = HalvingBudget::new(4);
        assert!(matches!(
            evaluate_goal_stop(
                &mut strict_adapter,
                IntegrityMode::StrictFromScratchBenchmark,
                &good_receipt,
                &mut budget
            ),
            GateDecision::Rejected {
                rejection: GateRejection {
                    stage: GateStage::AntiMockingAuditor,
                    ..
                },
                ..
            }
        ));

        for marker in [
            b"MOCK_PASS\n".as_slice(),
            b"\xffMOCK_PASS\n".as_slice(),
            b"SKIP_ASSERTION\n".as_slice(),
            b"stub_verdict\n".as_slice(),
            b"test result: FAILED. 1 passed; 1 failed\n".as_slice(),
            b"\xfftest result: FAILED. 1 passed; 1 failed\n".as_slice(),
        ] {
            let mut marker_adapter = HexVerificationAdapter::new(valid_preconditions());
            marker_adapter.attach_captured_stream(
                "cargo test --workspace",
                marker.to_vec(),
                Vec::new(),
            );
            let mut b = HalvingBudget::new(4);
            assert!(matches!(
                evaluate_goal_stop(
                    &mut marker_adapter,
                    IntegrityMode::Development,
                    &good_receipt,
                    &mut b
                ),
                GateDecision::Rejected {
                    rejection: GateRejection {
                        stage: GateStage::AntiMockingAuditor,
                        ..
                    },
                    ..
                }
            ));
        }

        // Benign compiler prose mentioning "ignored" without a numeric count must pass.
        let mut prose_adapter = HexVerificationAdapter::new(valid_preconditions());
        let prose_stdout =
            b"warning: ignored return value\ntest result: ok. 5 passed; 0 failed; 0 ignored; 0 measured\n";
        prose_adapter.attach_captured_stream(
            "cargo test --workspace",
            prose_stdout.to_vec(),
            Vec::new(),
        );
        let prose_receipt = vec![receipt_with_streams(
            "cargo test --workspace",
            CheckStatus::Passed,
            0,
            true,
            prose_stdout,
            b"",
        )];
        let mut prose_budget = HalvingBudget::new(4);
        assert!(matches!(
            evaluate_goal_stop(
                &mut prose_adapter,
                IntegrityMode::StrictFromScratchBenchmark,
                &prose_receipt,
                &mut prose_budget
            ),
            GateDecision::Accepted(_)
        ));
    }

    #[test]
    fn critic_challenger_and_success_auditor_gates_fire_in_order() {
        let mut bad_critic_pre = valid_preconditions();
        bad_critic_pre.complexity_documented = false;
        let mut critic_adapter = HexVerificationAdapter::new(bad_critic_pre);
        let good = vec![receipt(
            "cargo test --workspace",
            CheckStatus::Passed,
            0,
            true,
        )];
        let mut budget = HalvingBudget::new(4);
        assert!(matches!(
            evaluate_goal_stop(
                &mut critic_adapter,
                IntegrityMode::Development,
                &good,
                &mut budget
            ),
            GateDecision::Rejected {
                rejection: GateRejection {
                    stage: GateStage::Critic,
                    ..
                },
                ..
            }
        ));

        let mut bad_challenger_pre = valid_preconditions();
        bad_challenger_pre.negative_probes_passed = false;
        let mut challenger_adapter = HexVerificationAdapter::new(bad_challenger_pre);
        assert!(matches!(
            evaluate_goal_stop(
                &mut challenger_adapter,
                IntegrityMode::Development,
                &good,
                &mut budget
            ),
            GateDecision::Rejected {
                rejection: GateRejection {
                    stage: GateStage::Challenger,
                    ..
                },
                ..
            }
        ));

        let mut missing_cmd_pre = valid_preconditions();
        missing_cmd_pre
            .required_commands
            .push("cargo xtask arch".into());
        let mut success_adapter = HexVerificationAdapter::new(missing_cmd_pre);
        success_adapter.attach_captured_stream("cargo test --workspace", Vec::new(), Vec::new());
        let mut fresh_budget = HalvingBudget::new(4);
        assert!(matches!(
            evaluate_goal_stop(
                &mut success_adapter,
                IntegrityMode::Development,
                &good,
                &mut fresh_budget
            ),
            GateDecision::Rejected {
                rejection: GateRejection {
                    stage: GateStage::SuccessAuditor,
                    ..
                },
                remaining_budget: 2,
            }
        ));
        assert!(matches!(
            evaluate_goal_stop(
                &mut success_adapter,
                IntegrityMode::Development,
                &good,
                &mut budget
            ),
            GateDecision::Exhausted {
                final_rejection: GateRejection {
                    stage: GateStage::SuccessAuditor,
                    ..
                },
            }
        ));
    }

    #[test]
    fn extracts_compiler_and_test_counterexample_witnesses_and_rejects_gettier_tautology() {
        let stderr = b"error[E0308]: mismatched types\n  --> crates/hexcore-kernel/src/step.rs:42:5\n   | expected u64, found i32\n";
        let witness = extract_counterexample_witness(
            OracleKind::Compiler,
            b"",
            stderr,
            Some(ObligationId(3)),
            true,
        );
        assert_eq!(witness.error_code, "E0308");
        assert_eq!(
            witness.rel_path.as_deref(),
            Some("crates/hexcore-kernel/src/step.rs")
        );
        assert_eq!(witness.line_span, Some((42, 42)));
        assert!(witness.minimal_message.contains("mismatched types"));
        assert!(witness.minimal_message.len() <= hexcore_ports::blackboard::MAX_WITNESS_BYTES);

        let pos = receipt("cargo test", CheckStatus::Passed, 0, true);
        let vacuous_neg = receipt("cargo test", CheckStatus::Passed, 0, true);
        let rej = verify_differential_falsifiability(&pos, &vacuous_neg).unwrap_err();
        assert_eq!(rej.stage, GateStage::Challenger);

        let real_neg = receipt("cargo test", CheckStatus::Failed, 101, true);
        assert!(verify_differential_falsifiability(&pos, &real_neg).is_ok());
    }
}
