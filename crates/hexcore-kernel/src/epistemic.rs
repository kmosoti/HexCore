//! Epistemic provenance lattice, `DigestAnchor`, and unforgeable `OracleWarrantProof`.
//!
//! Time complexity: `O(1)` per status check, warrant mint, and `HalvingBudget` step.
//! Space complexity: `O(1)` per fact provenance tag and `ObligationRecord`.

use crate::ledger::EventId;

/// Monotonic identifier for a blackboard fact entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FactId(pub u64);

/// Monotonic identifier for a tracked verification obligation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObligationId(pub u64);

/// Epistemic warrant level attached to every blackboard entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EpistemicStatus {
    /// Unverified neural hypothesis; never cited as ground truth or laundered in compaction.
    Conjectured,
    /// Ground bytes or AST span read from a confined workspace sensor (`DigestAnchor`-bound).
    Observed,
    /// Deterministically deduced from `Observed` or `Verified` premises.
    Derived,
    /// Discharged by an empirical or symbolic oracle paired with a falsifiability check.
    Verified,
    /// Superseded by a mutated `PreImageDigest` or refuted by an oracle counterexample.
    Invalidated,
}

impl EpistemicStatus {
    /// Compact numeric code stored in `AuditOnly` ledger records (`O(1)`).
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::Conjectured => 0,
            Self::Observed => 1,
            Self::Derived => 2,
            Self::Verified => 3,
            Self::Invalidated => 4,
        }
    }

    /// Returns `true` when this fact is grounded in observation, derivation, or oracle proof.
    #[must_use]
    pub const fn is_grounded(self) -> bool {
        matches!(self, Self::Observed | Self::Derived | Self::Verified)
    }
}

/// Cryptographic pre-image anchor tying an `Observed` fact to a confined workspace state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DigestAnchor {
    pub repo_hash: u64,
    pub path_hash: [u8; 32],
    pub pre_image: [u8; 32],
}

/// Errors emitted when minting [`OracleWarrantProof`] or updating [`ObligationRecord`] state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpistemicError {
    UnconfinedOracle,
    PositiveCheckFailed(i32),
    VacuousFalsifiabilityCheck,
    InvalidTransition,
}

/// Unforgeable zero-sized proof token required to promote a claim or obligation to
/// [`EpistemicStatus::Verified`].
///
/// Constructible exclusively inside [`mint_oracle_warrant`], preventing tautological
/// self-tests (`negative_exit_code == 0`) or unconfined checks from minting warrant.
#[derive(Debug)]
pub struct OracleWarrantProof {
    _private: (),
}

/// Mints [`OracleWarrantProof`] only when an oracle passes inside OS sandbox confinement
/// (`exit_code == 0`) and its paired negative/pre-image probe falsifies (`negative_exit_code != 0`).
pub fn mint_oracle_warrant(
    exit_code: i32,
    negative_exit_code: i32,
    sandbox_confined: bool,
) -> Result<OracleWarrantProof, EpistemicError> {
    if !sandbox_confined {
        return Err(EpistemicError::UnconfinedOracle);
    }
    if exit_code != 0 {
        return Err(EpistemicError::PositiveCheckFailed(exit_code));
    }
    if negative_exit_code == 0 {
        return Err(EpistemicError::VacuousFalsifiabilityCheck);
    }
    Ok(OracleWarrantProof { _private: () })
}

/// Lifecycle state of a tracked obligation inside [`crate::agenda::KernelAgenda`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObligationState {
    Open,
    PendingOracle,
    Discharged,
    Exhausted,
}

/// Tracked obligation record with deterministic budget halving (`floor(log2(b))`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObligationRecord {
    pub id: ObligationId,
    pub branch_head: EventId,
    pub state: ObligationState,
    pub remaining_budget: u64,
    pub attempts: u32,
    pub last_witness_hash: Option<[u8; 32]>,
}

impl ObligationRecord {
    /// Creates an open obligation bound to `branch_head` with halving budget `initial_budget`.
    #[must_use]
    pub const fn new(id: ObligationId, branch_head: EventId, initial_budget: u64) -> Self {
        Self {
            id,
            branch_head,
            state: ObligationState::Open,
            remaining_budget: initial_budget,
            attempts: 0,
            last_witness_hash: None,
        }
    }

    /// Halves `remaining_budget` (`r_{k+1} = floor(r_k / 2)`), returning `true` if further
    /// refinement budget remains (`O(1)`).
    pub fn halve_budget(&mut self) -> bool {
        self.attempts = self.attempts.saturating_add(1);
        self.remaining_budget /= 2;
        if self.remaining_budget == 0 {
            self.state = ObligationState::Exhausted;
            false
        } else {
            self.state = ObligationState::Open;
            true
        }
    }

    /// Marks the obligation discharged by consuming an unforgeable [`OracleWarrantProof`] (`O(1)`).
    pub fn discharge(&mut self, _warrant: OracleWarrantProof) {
        self.state = ObligationState::Discharged;
    }
}

/// Inclusive 1-based line interval observed in a confined workspace file (`O(1)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObservedLineRange {
    pub start_line: u32,
    pub end_line: u32,
}

impl ObservedLineRange {
    /// Constructs a valid non-empty 1-based inclusive line range (`O(1)`).
    #[must_use]
    pub const fn new(start_line: u32, end_line: u32) -> Option<Self> {
        if start_line >= 1 && start_line <= end_line {
            Some(Self {
                start_line,
                end_line,
            })
        } else {
            None
        }
    }

    /// Returns `true` when `other` lies completely inside `self` (`O(1)`).
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.start_line <= other.start_line && other.end_line <= self.end_line
    }

    /// Coalesces two overlapping or directly adjacent line intervals into one span (`O(1)`).
    #[must_use]
    pub const fn merge_if_adjacent_or_overlapping(self, other: Self) -> Option<Self> {
        if self.start_line <= other.end_line.saturating_add(1)
            && other.start_line <= self.end_line.saturating_add(1)
        {
            let start_line = if self.start_line < other.start_line {
                self.start_line
            } else {
                other.start_line
            };
            let end_line = if self.end_line > other.end_line {
                self.end_line
            } else {
                other.end_line
            };
            Some(Self {
                start_line,
                end_line,
            })
        } else {
            None
        }
    }
}

/// Returns `true` iff `requested` is already covered by `covered` under an identical
/// cryptographic whole-file `pre_image` digest (`O(1)`).
#[must_use]
pub const fn can_deduplicate_read_range(
    recorded_pre_image: [u8; 32],
    current_pre_image: [u8; 32],
    covered: ObservedLineRange,
    requested: ObservedLineRange,
) -> bool {
    let mut i = 0;
    while i < 32 {
        if recorded_pre_image[i] != current_pre_image[i] {
            return false;
        }
        i += 1;
    }
    covered.contains(requested)
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn kani_oracle_warrant_iff_confined_pass_and_nonzero_negative() {
        let exit_code: i32 = kani::any();
        let negative_exit_code: i32 = kani::any();
        let sandbox_confined: bool = kani::any();
        let expected_ok = sandbox_confined && exit_code == 0 && negative_exit_code != 0;
        let res = mint_oracle_warrant(exit_code, negative_exit_code, sandbox_confined);
        assert_eq!(res.is_ok(), expected_ok);
    }

    #[kani::proof]
    #[kani::unwind(14)]
    fn kani_obligation_halving_terminates_within_log2_bound() {
        let initial: u64 = kani::any();
        kani::assume(initial <= 1_024);
        let mut rec = ObligationRecord::new(ObligationId(1), EventId(1), initial);
        let mut prev = initial;
        while rec.halve_budget() {
            assert!(rec.remaining_budget < prev);
            assert!(rec.attempts <= 11);
            prev = rec.remaining_budget;
        }
        assert!(rec.attempts <= 11);
        assert_eq!(rec.remaining_budget, 0);
        assert_eq!(rec.state, ObligationState::Exhausted);
    }

    #[kani::proof]
    fn kani_observed_line_range_merge_preserves_exact_membership() {
        let a_start: u32 = kani::any();
        let a_end: u32 = kani::any();
        let b_start: u32 = kani::any();
        let b_end: u32 = kani::any();
        let probe: u32 = kani::any();

        let (Some(a), Some(b)) = (
            ObservedLineRange::new(a_start, a_end),
            ObservedLineRange::new(b_start, b_end),
        ) else {
            return;
        };

        if let Some(merged) = a.merge_if_adjacent_or_overlapping(b) {
            assert!(merged.start_line >= 1 && merged.start_line <= merged.end_line);
            assert!(merged.contains(a) && merged.contains(b));
            let in_merged = probe >= merged.start_line && probe <= merged.end_line;
            let in_either = (probe >= a.start_line && probe <= a.end_line)
                || (probe >= b.start_line && probe <= b.end_line);
            assert_eq!(in_merged, in_either);
        }
    }

    #[kani::proof]
    fn kani_read_dedup_requires_matching_digest_and_contained_span() {
        let rec_b: u8 = kani::any();
        let cur_b: u8 = kani::any();
        let cov_start: u32 = kani::any();
        let cov_end: u32 = kani::any();
        let req_start: u32 = kani::any();
        let req_end: u32 = kani::any();

        let (Some(cov), Some(req)) = (
            ObservedLineRange::new(cov_start, cov_end),
            ObservedLineRange::new(req_start, req_end),
        ) else {
            return;
        };

        let allowed = can_deduplicate_read_range([rec_b; 32], [cur_b; 32], cov, req);
        let expected =
            rec_b == cur_b && cov.start_line <= req.start_line && req.end_line <= cov.end_line;
        assert_eq!(allowed, expected);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warrant_rejects_vacuous_unconfined_and_failing_oracles() {
        assert_eq!(
            mint_oracle_warrant(0, 0, true).unwrap_err(),
            EpistemicError::VacuousFalsifiabilityCheck
        );
        assert_eq!(
            mint_oracle_warrant(0, 1, false).unwrap_err(),
            EpistemicError::UnconfinedOracle
        );
        assert_eq!(
            mint_oracle_warrant(101, 1, true).unwrap_err(),
            EpistemicError::PositiveCheckFailed(101)
        );
        assert!(mint_oracle_warrant(0, 1, true).is_ok());
    }

    #[test]
    fn obligation_halving_terminates_within_floor_log2_rounds() {
        let mut rec = ObligationRecord::new(ObligationId(1), EventId(1), 16);
        let mut rounds = 0u32;
        while rec.halve_budget() {
            rounds += 1;
        }
        // 16 -> 8 -> 4 -> 2 -> 1 -> 0: 4 continuing rounds, exhausted on 5th halving.
        assert_eq!(rounds, 4);
        assert_eq!(rec.state, ObligationState::Exhausted);
    }

    #[test]
    fn discharge_consumes_warrant() {
        let mut rec = ObligationRecord::new(ObligationId(7), EventId(3), 8);
        let warrant = mint_oracle_warrant(0, 1, true).expect("valid warrant");
        rec.discharge(warrant);
        assert_eq!(rec.state, ObligationState::Discharged);
    }

    #[test]
    fn observed_line_range_merges_adjacent_and_gates_dedup_on_digest() {
        assert!(ObservedLineRange::new(0, 10).is_none());
        assert!(ObservedLineRange::new(10, 5).is_none());

        let r1 = ObservedLineRange::new(1, 120).unwrap();
        let r2 = ObservedLineRange::new(121, 191).unwrap();
        let r_gap = ObservedLineRange::new(122, 191).unwrap();
        assert_eq!(
            r1.merge_if_adjacent_or_overlapping(r2),
            ObservedLineRange::new(1, 191)
        );
        assert!(r1.merge_if_adjacent_or_overlapping(r_gap).is_none());

        let sub = ObservedLineRange::new(10, 80).unwrap();
        assert!(can_deduplicate_read_range([0xAA; 32], [0xAA; 32], r1, sub));
        assert!(!can_deduplicate_read_range([0xAA; 32], [0xAB; 32], r1, sub));
        assert!(!can_deduplicate_read_range([0xAA; 32], [0xAA; 32], r1, r2));
    }
}
