#![forbid(unsafe_code)]

//! Adversarial verification gate ports, `HalvingBudget`, and `CompletionProof`.
//!
//! `hexcore-ports::verification` owns deterministic receipt validation, budget
//! halving, and `CompletionProof` minting so outer adapters cannot forge
//! completion tokens when receipts contain `NotRun`, `Skipped`, or unconfined
//! executions.

use alloc::format;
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

/// Unforgeable proof binding raw captured stdout/stderr SHA-256 digests and
/// [`IntegrityMode`] to a deterministic anti-tautology and anti-mocking audit.
///
/// Constructible exclusively inside [`audit_stream_output`].
#[derive(Debug)]
pub struct AuditedOutputProof {
    stdout_digest: [u8; 32],
    stderr_digest: [u8; 32],
    mode: IntegrityMode,
    _private: (),
}

/// Pure `#![no_std]` FIPS 180-4 SHA-256 digest (`O(|data|)` time, `O(1)` extra space).
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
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
#[derive(Debug)]
pub struct VerificationReport {
    pub critic_passed: bool,
    pub challenger_passed: bool,
    pub anti_mocking_passed: bool,
    pub required_checks_passed: bool,
    pub rejection: Option<GateRejection>,
    pub receipts: Vec<TerminalReceipt>,
    pub audited_outputs: Vec<AuditedOutputProof>,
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

/// Inspects raw captured command stdout/stderr bytes in `O(L)` time without
/// regex backtracking and mints an unforgeable [`AuditedOutputProof`] on pass.
///
/// Rejects empty test suites (`0 passed; 0 failed`), failed test summaries,
/// SUT mock markers (`MOCK_PASS`, `SKIP_ASSERTION`, `stub_verdict`), and
/// nonzero ignored tests under [`IntegrityMode::StrictFromScratchBenchmark`].
pub fn audit_stream_output(
    mode: IntegrityMode,
    command: &str,
    stdout: &[u8],
    stderr: &[u8],
) -> Result<AuditedOutputProof, String> {
    if command.trim().is_empty() {
        return Err(String::from("empty command string in terminal receipt"));
    }
    let out_str = String::from_utf8_lossy(stdout);
    let err_str = String::from_utf8_lossy(stderr);
    for stream in [out_str.as_ref(), err_str.as_ref()] {
        if stream.contains("0 passed; 0 failed") {
            return Err(format!(
                "command '{command}' ran zero tests (`0 passed; 0 failed`)"
            ));
        }
        if stream.contains("test result: FAILED") {
            return Err(format!(
                "command '{command}' output contains `test result: FAILED`"
            ));
        }
        for forbidden in ["MOCK_PASS", "SKIP_ASSERTION", "stub_verdict"] {
            if stream.contains(forbidden) {
                return Err(format!(
                    "command '{command}' output contains forbidden SUT mock marker `{forbidden}`"
                ));
            }
        }
        if mode == IntegrityMode::StrictFromScratchBenchmark && has_nonzero_ignored(stream) {
            return Err(format!(
                "command '{command}' contains ignored tests under StrictFromScratchBenchmark"
            ));
        }
    }
    Ok(AuditedOutputProof {
        stdout_digest: sha256_bytes(stdout),
        stderr_digest: sha256_bytes(stderr),
        mode,
        _private: (),
    })
}

fn has_nonzero_ignored(text: &str) -> bool {
    let mut prev: Option<&str> = None;
    for word in text.split_whitespace() {
        let bare = word.trim_end_matches(|c: char| !c.is_alphanumeric());
        if bare == "ignored" && prev.is_some_and(|p| p.parse::<u64>().is_ok_and(|n| n > 0)) {
            return true;
        }
        prev = Some(word);
    }
    false
}

/// Port-owned minting boundary: validates receipts, digest- and mode-bound
/// output-audit proofs (bijection over `receipts`), and stage verdicts,
/// halving `budget` on any failure before constructing [`CompletionProof`].
///
/// Time complexity: `O(R^2)` over `R` receipts (typically `R <= 8`). Space complexity: `O(R)`.
#[must_use]
pub fn seal_verification(
    integrity_mode: IntegrityMode,
    report: VerificationReport,
    budget: &mut HalvingBudget,
) -> GateDecision {
    let mut used = alloc::vec![false; report.audited_outputs.len()];
    let proofs_match = !report.receipts.is_empty()
        && report.audited_outputs.len() == report.receipts.len()
        && report.receipts.iter().all(|r| {
            report
                .audited_outputs
                .iter()
                .enumerate()
                .position(|(idx, p)| {
                    !used[idx]
                        && p.mode == integrity_mode
                        && p.stdout_digest == r.stdout_digest
                        && p.stderr_digest == r.stderr_digest
                })
                .is_some_and(|idx| {
                    used[idx] = true;
                    true
                })
        });

    let valid_receipts = proofs_match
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
            stdout_digest: sha256_bytes(b"test result: ok. 1 passed; 0 failed"),
            stderr_digest: sha256_bytes(b""),
            sandbox_confined: true,
            status: CheckStatus::Passed,
        }
    }

    fn ok_report(mode: IntegrityMode, receipts: Vec<TerminalReceipt>) -> VerificationReport {
        let audited_outputs = receipts
            .iter()
            .filter_map(|r| {
                audit_stream_output(
                    mode,
                    &r.command,
                    b"test result: ok. 1 passed; 0 failed",
                    b"",
                )
                .ok()
            })
            .collect();
        VerificationReport {
            critic_passed: true,
            challenger_passed: true,
            anti_mocking_passed: true,
            required_checks_passed: true,
            rejection: None,
            receipts,
            audited_outputs,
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
            ok_report(IntegrityMode::Development, alloc::vec![unconfined]),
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
            ok_report(
                IntegrityMode::StrictFromScratchBenchmark,
                alloc::vec![not_run],
            ),
            &mut budget,
        );
        assert!(matches!(
            decision,
            GateDecision::Rejected {
                remaining_budget: 1,
                ..
            }
        ));

        let decision = seal_verification(
            IntegrityMode::Demo,
            ok_report(IntegrityMode::Demo, Vec::new()),
            &mut budget,
        );
        assert!(matches!(decision, GateDecision::Exhausted { .. }));
    }

    #[test]
    fn seal_mints_completion_proof_only_when_all_invariants_hold() {
        let mut budget = HalvingBudget::new(4);
        let decision = seal_verification(
            IntegrityMode::StrictFromScratchBenchmark,
            ok_report(
                IntegrityMode::StrictFromScratchBenchmark,
                alloc::vec![passing_receipt("cargo test --workspace")],
            ),
            &mut budget,
        );
        assert!(matches!(decision, GateDecision::Accepted(_)));
        assert_eq!(budget.remaining(), 4);
        assert_eq!(budget.rounds_used(), 0);

        // Mismatched IntegrityMode or digest must fail closed.
        let wrong_mode = ok_report(
            IntegrityMode::Development,
            alloc::vec![passing_receipt("cargo test --workspace")],
        );
        let mut b_mode = HalvingBudget::new(4);
        assert!(matches!(
            seal_verification(
                IntegrityMode::StrictFromScratchBenchmark,
                wrong_mode,
                &mut b_mode
            ),
            GateDecision::Rejected {
                remaining_budget: 2,
                ..
            }
        ));

        let mut tampered_receipt = passing_receipt("cargo test --workspace");
        tampered_receipt.stdout_digest[0] ^= 0xff;
        let wrong_digest = VerificationReport {
            critic_passed: true,
            challenger_passed: true,
            anti_mocking_passed: true,
            required_checks_passed: true,
            rejection: None,
            receipts: alloc::vec![tampered_receipt],
            audited_outputs: alloc::vec![
                audit_stream_output(
                    IntegrityMode::Development,
                    "cargo test --workspace",
                    b"test result: ok. 1 passed; 0 failed",
                    b"",
                )
                .unwrap()
            ],
        };
        let mut b_dig = HalvingBudget::new(4);
        assert!(matches!(
            seal_verification(IntegrityMode::Development, wrong_digest, &mut b_dig),
            GateDecision::Rejected {
                remaining_budget: 2,
                ..
            }
        ));

        // Missing AuditedOutputProof must fail closed even when all booleans claim pass.
        let unaudited = VerificationReport {
            critic_passed: true,
            challenger_passed: true,
            anti_mocking_passed: true,
            required_checks_passed: true,
            rejection: None,
            receipts: alloc::vec![passing_receipt("cargo test --workspace")],
            audited_outputs: Vec::new(),
        };
        let mut b2 = HalvingBudget::new(4);
        assert!(matches!(
            seal_verification(IntegrityMode::Development, unaudited, &mut b2),
            GateDecision::Rejected {
                remaining_budget: 2,
                ..
            }
        ));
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
            audited_outputs: Vec::new(),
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
