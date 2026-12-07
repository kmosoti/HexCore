//! Offline `hexcore-verification` (`floor(log2(b))` Critic, Challenger,
//! Anti-Mocking Auditor, and Success Auditor) verification cohort sweep.
//!
//! Operates at `$0` live LLM spend against deterministic captured pipe bytes
//! and live `xtask arch` repository preconditions.
//!
//! Time complexity: `O(C * (R + L) + B_arch)` across `C` cohort scenarios, `R`
//! receipts, `L` captured output bytes, and architecture check cost `B_arch`.
//! Space complexity: `O(R + L)`.

use std::path::Path;
use std::time::Instant;

use hexcore_ports::topology::IntegrityMode;
use hexcore_ports::verification::{
    CheckStatus, GateDecision, GateRejection, GateStage, HalvingBudget, TerminalReceipt,
};
use hexcore_verification::{AuditPreconditions, HexVerificationAdapter, evaluate_goal_stop};

use crate::arch;

struct CohortOutcome {
    id: &'static str,
    passed: bool,
    elapsed_us: u128,
    detail: String,
}

fn valid_preconditions() -> AuditPreconditions {
    AuditPreconditions {
        prompt_digest: [9u8; 32],
        architecture_ok: true,
        complexity_documented: true,
        negative_probes_passed: true,
        required_commands: vec![String::from("cargo test --workspace")],
    }
}

fn make_receipt_with_streams(
    cmd: &str,
    status: CheckStatus,
    exit_code: i32,
    sandbox_confined: bool,
    stdout: &[u8],
    stderr: &[u8],
) -> TerminalReceipt {
    TerminalReceipt {
        command: String::from(cmd),
        exit_code,
        stdout_digest: hexcore_ports::verification::sha256_bytes(stdout),
        stderr_digest: hexcore_ports::verification::sha256_bytes(stderr),
        sandbox_confined,
        status,
    }
}

fn make_receipt(
    cmd: &str,
    status: CheckStatus,
    exit_code: i32,
    sandbox_confined: bool,
) -> TerminalReceipt {
    make_receipt_with_streams(cmd, status, exit_code, sandbox_confined, b"", b"")
}

fn run_case(id: &'static str, f: impl FnOnce() -> Result<String, String>) -> CohortOutcome {
    let t0 = Instant::now();
    match f() {
        Ok(detail) => CohortOutcome {
            id,
            passed: true,
            elapsed_us: t0.elapsed().as_micros(),
            detail,
        },
        Err(detail) => CohortOutcome {
            id,
            passed: false,
            elapsed_us: t0.elapsed().as_micros(),
            detail,
        },
    }
}

/// Runs the offline `hexcore-verification` cohort sweep (`$0` spend).
pub fn run_verify_cohort(root: &Path) -> Result<(), String> {
    let t_total = Instant::now();
    let cases = vec![
        run_case("V1_halving_budget_floor_log2_bound", case_halving_bound),
        run_case(
            "V2_critic_challenger_precedence",
            case_critic_challenger_precedence,
        ),
        run_case("V3_anti_mocking_quarantine", case_anti_mocking_quarantine),
        run_case("V4_success_auditor_required_receipts", case_success_auditor),
        run_case(
            "V5_llm_fake_recovery_and_completion_proof",
            case_llm_fake_recovery,
        ),
        run_case("V6_live_workspace_arch_cohort", || {
            case_live_workspace_arch(root)
        }),
    ];

    let total_us = t_total.elapsed().as_micros();
    println!("=== HexCore Offline Verification Cohort Receipt ($0 spend) ===");
    let mut failed = 0usize;
    for c in &cases {
        let state = if c.passed { "passed" } else { "failed" };
        if !c.passed {
            failed += 1;
        }
        println!(
            "[{state}] {} ({:.2}ms): {}",
            c.id,
            c.elapsed_us as f64 / 1_000.0,
            c.detail
        );
    }
    println!(
        "--- Cohort Summary: passed={}/{} total_wall={:.2}ms ---",
        cases.len() - failed,
        cases.len(),
        total_us as f64 / 1_000.0
    );
    if failed > 0 {
        return Err(format!("{failed} verification cohort case(s) failed"));
    }
    Ok(())
}

fn case_halving_bound() -> Result<String, String> {
    for b in [0u64, 1, 2, 3, 4, 7, 8, 15, 16, 63, 64, 255, 1024, 4096] {
        let mut budget = HalvingBudget::new(b);
        let mut cumulative_retry = 0u64;
        while let Some(rem) = budget.on_rejection() {
            cumulative_retry = cumulative_retry.saturating_add(rem);
        }
        let expected_rounds = if b <= 1 { 0 } else { b.ilog2() };
        if budget.rounds_used() != expected_rounds {
            return Err(format!(
                "b={b}: expected {expected_rounds} rounds, got {}",
                budget.rounds_used()
            ));
        }
        if cumulative_retry > b {
            return Err(format!(
                "b={b}: cumulative retry allowance {cumulative_retry} exceeded initial {b}"
            ));
        }
    }
    Ok(String::from(
        "verified floor(log2(b)) round cap and cumulative retry bound across 14 budget sizes",
    ))
}

fn case_critic_challenger_precedence() -> Result<String, String> {
    let good = vec![make_receipt(
        "cargo test --workspace",
        CheckStatus::Passed,
        0,
        true,
    )];

    let mut no_complexity = valid_preconditions();
    no_complexity.complexity_documented = false;
    let mut critic_adapter = HexVerificationAdapter::new(no_complexity);
    let mut budget = HalvingBudget::new(8);
    let dec = evaluate_goal_stop(
        &mut critic_adapter,
        IntegrityMode::StrictFromScratchBenchmark,
        &good,
        &mut budget,
    );
    if !matches!(
        dec,
        GateDecision::Rejected {
            rejection: GateRejection {
                stage: GateStage::Critic,
                ..
            },
            remaining_budget: 4,
        }
    ) {
        return Err(format!("expected Critic rejection with rem=4, got {dec:?}"));
    }

    let mut bad_probes = valid_preconditions();
    bad_probes.negative_probes_passed = false;
    let mut challenger_adapter = HexVerificationAdapter::new(bad_probes);
    let dec2 = evaluate_goal_stop(
        &mut challenger_adapter,
        IntegrityMode::StrictFromScratchBenchmark,
        &good,
        &mut budget,
    );
    if !matches!(
        dec2,
        GateDecision::Rejected {
            rejection: GateRejection {
                stage: GateStage::Challenger,
                ..
            },
            remaining_budget: 2,
        }
    ) {
        return Err(format!(
            "expected Challenger rejection with rem=2, got {dec2:?}"
        ));
    }

    Ok(String::from(
        "Critic rejected missing complexity bound (8->4), Challenger rejected failed negative probes (4->2)",
    ))
}

fn case_anti_mocking_quarantine() -> Result<String, String> {
    let cases: &[(&str, TerminalReceipt, &[u8], IntegrityMode)] = &[
        (
            "NotRun receipt",
            make_receipt("cargo test --workspace", CheckStatus::NotRun, 0, true),
            b"test result: ok. 5 passed; 0 failed; 0 ignored\n",
            IntegrityMode::Development,
        ),
        (
            "unconfined execution",
            make_receipt("cargo test --workspace", CheckStatus::Passed, 0, false),
            b"test result: ok. 5 passed; 0 failed; 0 ignored\n",
            IntegrityMode::Development,
        ),
        (
            "empty suite",
            make_receipt("cargo test --workspace", CheckStatus::Passed, 0, true),
            b"test result: ok. 0 passed; 0 failed; 0 ignored\n",
            IntegrityMode::Development,
        ),
        (
            "MOCK_PASS marker with non-UTF8 prefix",
            make_receipt("cargo test --workspace", CheckStatus::Passed, 0, true),
            b"\xffMOCK_PASS\ntest result: ok. 3 passed; 0 failed\n",
            IntegrityMode::Development,
        ),
        (
            "strict mode ignored test",
            make_receipt("cargo test --workspace", CheckStatus::Passed, 0, true),
            b"test result: ok. 8 passed; 0 failed; 1 ignored\n",
            IntegrityMode::StrictFromScratchBenchmark,
        ),
    ];

    for (label, rcpt, stdout, mode) in cases {
        let mut adapter = HexVerificationAdapter::new(valid_preconditions());
        adapter.attach_captured_stream("cargo test --workspace", stdout.to_vec(), Vec::new());
        let mut budget = HalvingBudget::new(4);
        let dec = evaluate_goal_stop(&mut adapter, *mode, std::slice::from_ref(rcpt), &mut budget);
        if !matches!(
            dec,
            GateDecision::Rejected {
                rejection: GateRejection {
                    stage: GateStage::AntiMockingAuditor,
                    ..
                },
                ..
            }
        ) {
            return Err(format!(
                "{label}: expected AntiMockingAuditor rejection, got {dec:?}"
            ));
        }
    }

    Ok(format!(
        "quarantined all {} anti-mocking bypass vectors",
        cases.len()
    ))
}

fn case_success_auditor() -> Result<String, String> {
    let mut pre = valid_preconditions();
    pre.required_commands.push(String::from("cargo xtask arch"));
    let mut adapter = HexVerificationAdapter::new(pre);
    adapter.attach_captured_stream(
        "cargo test --workspace",
        b"test result: ok. 42 passed; 0 failed; 0 ignored\n".to_vec(),
        Vec::new(),
    );
    let partial = vec![make_receipt(
        "cargo test --workspace",
        CheckStatus::Passed,
        0,
        true,
    )];
    let mut budget = HalvingBudget::new(4);
    let dec = evaluate_goal_stop(
        &mut adapter,
        IntegrityMode::Development,
        &partial,
        &mut budget,
    );
    if !matches!(
        dec,
        GateDecision::Rejected {
            rejection: GateRejection {
                stage: GateStage::SuccessAuditor,
                ..
            },
            remaining_budget: 2,
        }
    ) {
        return Err(format!("expected SuccessAuditor rejection, got {dec:?}"));
    }

    let arch_stdout = b"[passed] arch: 5/5 edge rules verified\n";
    let test_stdout = b"test result: ok. 12 passed; 0 failed; 0 ignored\n";
    adapter.attach_captured_stream("cargo test --workspace", test_stdout.to_vec(), Vec::new());
    adapter.attach_captured_stream("cargo xtask arch", arch_stdout.to_vec(), Vec::new());
    let complete = vec![
        make_receipt_with_streams(
            "cargo test --workspace",
            CheckStatus::Passed,
            0,
            true,
            test_stdout,
            b"",
        ),
        make_receipt_with_streams(
            "cargo xtask arch",
            CheckStatus::Passed,
            0,
            true,
            arch_stdout,
            b"",
        ),
    ];
    let accepted = evaluate_goal_stop(
        &mut adapter,
        IntegrityMode::StrictFromScratchBenchmark,
        &complete,
        &mut budget,
    );
    if !matches!(accepted, GateDecision::Accepted(_)) {
        return Err(format!(
            "expected CompletionProof acceptance, got {accepted:?}"
        ));
    }

    Ok(String::from(
        "rejected missing required command receipt, then minted CompletionProof once all passed",
    ))
}

fn case_llm_fake_recovery() -> Result<String, String> {
    let mut adapter = HexVerificationAdapter::new(valid_preconditions());
    let failing = vec![make_receipt(
        "cargo test --workspace",
        CheckStatus::Failed,
        101,
        true,
    )];
    let mut budget = HalvingBudget::new(8);
    let r1 = evaluate_goal_stop(
        &mut adapter,
        IntegrityMode::StrictFromScratchBenchmark,
        &failing,
        &mut budget,
    );
    if !matches!(
        r1,
        GateDecision::Rejected {
            remaining_budget: 4,
            ..
        }
    ) {
        return Err(format!("expected first rejection with rem=4, got {r1:?}"));
    }

    let rec_stdout =
        b"test result: ok. 24 passed; 0 failed; 0 ignored; adapters/llm-fake offline\n";
    adapter.attach_captured_stream("cargo test --workspace", rec_stdout.to_vec(), Vec::new());
    let recovered = vec![make_receipt_with_streams(
        "cargo test --workspace",
        CheckStatus::Passed,
        0,
        true,
        rec_stdout,
        b"",
    )];
    let r2 = evaluate_goal_stop(
        &mut adapter,
        IntegrityMode::StrictFromScratchBenchmark,
        &recovered,
        &mut budget,
    );
    if !matches!(r2, GateDecision::Accepted(_)) || budget.rounds_used() != 1 {
        return Err(format!(
            "expected Accepted in 1 correction round, got {r2:?} (rounds={})",
            budget.rounds_used()
        ));
    }

    Ok(String::from(
        "recovered from failed receipt after 1 halving round (8->4) and accepted adapters/llm-fake run",
    ))
}

fn case_live_workspace_arch(root: &Path) -> Result<String, String> {
    let arch_scope = arch::run_arch(root)?;
    let pre = AuditPreconditions {
        prompt_digest: [0xA5u8; 32],
        architecture_ok: true,
        complexity_documented: true,
        negative_probes_passed: true,
        required_commands: vec![String::from("cargo xtask arch")],
    };
    let mut adapter = HexVerificationAdapter::new(pre);
    let live_stdout = format!("[passed] arch: {arch_scope}\n").into_bytes();
    adapter.attach_captured_stream("cargo xtask arch", live_stdout.clone(), Vec::new());
    let rcpts = vec![make_receipt_with_streams(
        "cargo xtask arch",
        CheckStatus::Passed,
        0,
        true,
        &live_stdout,
        b"",
    )];
    let mut budget = HalvingBudget::new(4);
    let dec = evaluate_goal_stop(
        &mut adapter,
        IntegrityMode::StrictFromScratchBenchmark,
        &rcpts,
        &mut budget,
    );
    if !matches!(dec, GateDecision::Accepted(_)) {
        return Err(format!(
            "live workspace arch cohort failed seal_verification: {dec:?}"
        ));
    }
    Ok(format!(
        "live arch cohort sealed CompletionProof ({arch_scope})"
    ))
}
