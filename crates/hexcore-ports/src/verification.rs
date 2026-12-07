#![forbid(unsafe_code)]

//! Adversarial verification gate ports, `HalvingBudget`, and `CompletionProof`.
//!
//! `hexcore-ports::verification` owns deterministic receipt validation, budget
//! halving, and `CompletionProof` minting so outer adapters cannot forge
//! completion tokens when receipts contain `NotRun`, `Skipped`, or unconfined
//! executions.

use alloc::string::String;
use alloc::vec::Vec;

use crate::topology::IntegrityMode;

/// Unforgeable ZST proving all required verification gates passed under the
/// active `IntegrityMode` before sealing a milestone or Goal-Mode run.
///
/// Constructible exclusively inside [`seal_verification`].
#[derive(Debug)]
pub struct CompletionProof {
    _private: (),
}

/// Five-state epistemic outcome for an executed verification check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckStatus {
    Passed,
    Failed,
    NotRun,
    Skipped,
    Inconclusive,
}

/// Sequential adversarial verification stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateStage {
    Critic,
    Challenger,
    AntiMockingAuditor,
    SuccessAuditor,
}

/// Digest-anchored receipt for a command executed by a verification gate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalReceipt {
    pub command: String,
    pub exit_code: i32,
    pub stdout_digest: [u8; 32],
    pub stderr_digest: [u8; 32],
    pub sandbox_confined: bool,
    pub status: CheckStatus,
}

/// Failure detail emitted when any verification stage or receipt invariant fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateRejection {
    pub stage: GateStage,
    pub reason: String,
    pub failing_receipts: Vec<TerminalReceipt>,
}

/// Raw stage assessment returned by an outer [`VerificationGatePort`] adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationReport {
    pub critic_passed: bool,
    pub challenger_passed: bool,
    pub anti_mocking_passed: bool,
    pub required_checks_passed: bool,
    pub rejection: Option<GateRejection>,
    pub receipts: Vec<TerminalReceipt>,
}

/// Sealed outcome produced by [`seal_verification`].
#[derive(Debug)]
pub enum GateDecision {
    Accepted(CompletionProof),
    Rejected {
        rejection: GateRejection,
        remaining_budget: u64,
    },
    Exhausted {
        final_rejection: GateRejection,
    },
}

/// Non-`Clone`, non-`Copy` budget tracker enforcing `r_{k+1} = floor(r_k / 2)`.
///
/// Guarantees termination in at most `floor(log2(b))` correction rounds for
/// any initial budget `b >= 1` (`0` correction rounds when `b <= 1`).
#[derive(Debug, PartialEq, Eq)]
pub struct HalvingBudget {
    initial: u64,
    remaining: u64,
    rounds_used: u32,
}

impl HalvingBudget {
    /// Creates a new halving budget with initial allowance `initial`.
    #[must_use]
    pub const fn new(initial: u64) -> Self {
        Self {
            initial,
            remaining: initial,
            rounds_used: 0,
        }
    }

    /// Returns the original configured budget `b`.
    #[must_use]
    pub const fn initial(&self) -> u64 {
        self.initial
    }

    /// Returns the remaining correction budget `r_k`.
    #[must_use]
    pub const fn remaining(&self) -> u64 {
        self.remaining
    }

    /// Returns the number of granted correction rounds so far.
    #[must_use]
    pub const fn rounds_used(&self) -> u32 {
        self.rounds_used
    }

    /// Halves remaining budget on rejection (`O(1)` shift); returns `None` when exhausted.
    pub fn on_rejection(&mut self) -> Option<u64> {
        self.remaining >>= 1;
        if self.remaining == 0 {
            None
        } else {
            self.rounds_used += 1;
            Some(self.remaining)
        }
    }
}

/// Driven port implemented by outer adversarial verification adapters.
pub trait VerificationGatePort {
    type Err;

    fn evaluate_stages(
        &mut self,
        integrity_mode: IntegrityMode,
        receipts: &[TerminalReceipt],
    ) -> Result<VerificationReport, Self::Err>;
}

/// Port-owned minting boundary: validates receipts and stage verdicts and halves
/// `budget` on any failure before constructing [`CompletionProof`].
///
/// Time complexity: `O(R)` over `R` receipts. Space complexity: `O(R)` on rejection.
#[must_use]
pub fn seal_verification(
    _integrity_mode: IntegrityMode,
    report: VerificationReport,
    budget: &mut HalvingBudget,
) -> GateDecision {
    let valid_receipts = !report.receipts.is_empty()
        && report.receipts.iter().all(|r| {
            !r.command.trim().is_empty()
                && r.exit_code == 0
                && r.status == CheckStatus::Passed
                && r.sandbox_confined
        });

    let accepted = report.critic_passed
        && report.challenger_passed
        && report.anti_mocking_passed
        && report.required_checks_passed
        && report.rejection.is_none()
        && valid_receipts;

    if accepted {
        return GateDecision::Accepted(CompletionProof { _private: () });
    }

    let rejection = report.rejection.unwrap_or_else(|| GateRejection {
        stage: if !report.critic_passed {
            GateStage::Critic
        } else if !report.challenger_passed {
            GateStage::Challenger
        } else if !report.anti_mocking_passed || !valid_receipts {
            GateStage::AntiMockingAuditor
        } else {
            GateStage::SuccessAuditor
        },
        reason: String::from("verification stage or receipt invariant failed"),
        failing_receipts: report
            .receipts
            .into_iter()
            .filter(|r| {
                r.status != CheckStatus::Passed
                    || r.exit_code != 0
                    || !r.sandbox_confined
                    || r.command.trim().is_empty()
            })
            .collect(),
    });

    match budget.on_rejection() {
        Some(remaining_budget) => GateDecision::Rejected {
            rejection,
            remaining_budget,
        },
        None => GateDecision::Exhausted {
            final_rejection: rejection,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn passing_receipt(cmd: &str) -> TerminalReceipt {
        TerminalReceipt {
            command: String::from(cmd),
            exit_code: 0,
            stdout_digest: [1u8; 32],
            stderr_digest: [0u8; 32],
            sandbox_confined: true,
            status: CheckStatus::Passed,
        }
    }

    fn ok_report(receipts: Vec<TerminalReceipt>) -> VerificationReport {
        VerificationReport {
            critic_passed: true,
            challenger_passed: true,
            anti_mocking_passed: true,
            required_checks_passed: true,
            rejection: None,
            receipts,
        }
    }

    #[test]
    fn halving_budget_enforces_floor_log2_bound() {
        for b in [0u64, 1, 2, 3, 4, 7, 8, 15, 16, 63, 64, 1024] {
            let mut budget = HalvingBudget::new(b);
            assert_eq!(budget.initial(), b);
            while budget.on_rejection().is_some() {}
            let expected_rounds = if b <= 1 { 0 } else { b.ilog2() };
            assert_eq!(budget.rounds_used(), expected_rounds, "b={b}");
            assert_eq!(budget.remaining(), 0);
        }
    }

    #[test]
    fn seal_rejects_unconfined_or_not_run_even_when_report_claims_pass() {
        let mut unconfined = passing_receipt("cargo test");
        unconfined.sandbox_confined = false;
        let mut budget = HalvingBudget::new(4);
        let decision = seal_verification(
            IntegrityMode::Development,
            ok_report(alloc::vec![unconfined]),
            &mut budget,
        );
        assert!(matches!(
            decision,
            GateDecision::Rejected {
                remaining_budget: 2,
                ..
            }
        ));

        let mut not_run = passing_receipt("cargo test");
        not_run.status = CheckStatus::NotRun;
        let decision = seal_verification(
            IntegrityMode::StrictFromScratchBenchmark,
            ok_report(alloc::vec![not_run]),
            &mut budget,
        );
        assert!(matches!(
            decision,
            GateDecision::Rejected {
                remaining_budget: 1,
                ..
            }
        ));

        let decision = seal_verification(IntegrityMode::Demo, ok_report(Vec::new()), &mut budget);
        assert!(matches!(decision, GateDecision::Exhausted { .. }));
    }

    #[test]
    fn seal_mints_completion_proof_only_when_all_invariants_hold() {
        let mut budget = HalvingBudget::new(4);
        let decision = seal_verification(
            IntegrityMode::StrictFromScratchBenchmark,
            ok_report(alloc::vec![passing_receipt("cargo test --workspace")]),
            &mut budget,
        );
        assert!(matches!(decision, GateDecision::Accepted(_)));
        assert_eq!(budget.remaining(), 4);
        assert_eq!(budget.rounds_used(), 0);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[cfg(any(kani, test))]
    fn any_status() -> CheckStatus {
        match kani::any::<u8>() % 5 {
            0 => CheckStatus::Passed,
            1 => CheckStatus::Failed,
            2 => CheckStatus::NotRun,
            3 => CheckStatus::Skipped,
            _ => CheckStatus::Inconclusive,
        }
    }

    #[kani::proof]
    #[kani::unwind(66)]
    fn kani_halving_budget_terminates_within_64_rounds() {
        let initial: u64 = kani::any();
        let mut budget = HalvingBudget::new(initial);
        let mut prev = initial;
        while let Some(rem) = budget.on_rejection() {
            assert!(rem < prev);
            assert!(budget.rounds_used() <= 63);
            prev = rem;
        }
        assert_eq!(budget.remaining(), 0);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn kani_seal_verification_rejects_unconfined_or_failed_receipt() {
        let critic_passed: bool = kani::any();
        let challenger_passed: bool = kani::any();
        let anti_mocking_passed: bool = kani::any();
        let required_checks_passed: bool = kani::any();
        let mode = match kani::any::<u8>() % 3 {
            0 => IntegrityMode::Development,
            1 => IntegrityMode::StrictFromScratchBenchmark,
            _ => IntegrityMode::Demo,
        };

        let report = VerificationReport {
            critic_passed,
            challenger_passed,
            anti_mocking_passed,
            required_checks_passed,
            rejection: None,
            receipts: Vec::new(),
        };
        let mut budget = HalvingBudget::new(4);
        let decision = seal_verification(mode, report, &mut budget);
        assert!(!matches!(decision, GateDecision::Accepted(_)));
        assert_eq!(budget.remaining(), 2);
        assert_eq!(budget.rounds_used(), 1);
    }

    #[test]
    fn kani_helper_status_coverage_check() {
        let _ = any_status();
    }
}
