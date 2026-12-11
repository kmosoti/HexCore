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

/// Monotonic identifier for a sealed epistemic probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProbeId(pub u64);

/// Stable identifier for a causal subsystem / sensor locus in a world model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocusId(pub u32);

/// Monotonic identifier for a competing hypothesis in a world model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HypothesisId(pub u64);

/// Cryptographic digest identifying an immutable checkpoint of plastic world-model state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorldModelDigest(pub [u8; 32]);

/// Fixed-point `Q0.16` representation of `1.0` (`65_535`).
pub const Q16_ONE: u16 = u16::MAX;
/// Minimum probes before classifying a locus as `AleatoricNoise`, `EscalatedAnomaly`, or `Mastered`.
pub const QUENCH_MIN_PROBES: u16 = 4;
/// High realized error threshold (`0.50` in `Q0.16`).
pub const HIGH_ERROR_Q16: u16 = 32_768;
/// Low realized error threshold (`~0.0625` in `Q0.16`).
pub const LOW_ERROR_Q16: u16 = 4_096;
/// Hypothesis consensus disagreement threshold (`~0.0625` in `Q0.16`).
pub const CONSENSUS_DISAGREEMENT_Q16: u16 = 4_096;
/// Flat cumulative average compression-gain threshold (`~0.0156` in `Q0.16`).
pub const FLAT_GAIN_AVG_Q16: u16 = 1_024;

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

/// Errors emitted when minting [`OracleWarrantProof`], [`EpistemicGainWarrant`],
/// or updating [`ObligationRecord`] state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpistemicError {
    UnconfinedOracle,
    PositiveCheckFailed(i32),
    VacuousFalsifiabilityCheck,
    InvalidTransition,
    UnverifiedPlasticitySource,
    AleatoricLocusQuenched,
    ZeroEpistemicGain,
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

/// Hash-sealed pre-action prediction emitted by a world model before an interventional probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PredictionEnvelope {
    pub probe_id: ProbeId,
    pub locus_id: LocusId,
    pub hypothesis_id: HypothesisId,
    pub state_action_digest: [u8; 32],
    pub expected_invariants_digest: [u8; 32],
    pub prior_uncertainty_q16: u16,
}

/// Realized post-action comparison between a sealed [`PredictionEnvelope`] and ground observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpistemicOutcome {
    pub prediction_error_q16: u16,
    pub posterior_uncertainty_q16: u16,
    pub observation_digest: [u8; 32],
    pub falsified: bool,
}

/// Unforgeable affine proof minted exclusively by [`crate::ledger::SessionLedger::seal_prediction`]
/// before an epistemic probe is dispatched.
#[derive(Debug, PartialEq, Eq)]
pub struct SealedPredictionProof {
    probe_id: ProbeId,
    locus_id: LocusId,
    state_action_digest: [u8; 32],
    _private: (),
}

impl SealedPredictionProof {
    pub(crate) const fn mint(
        probe_id: ProbeId,
        locus_id: LocusId,
        state_action_digest: [u8; 32],
    ) -> Self {
        Self {
            probe_id,
            locus_id,
            state_action_digest,
            _private: (),
        }
    }

    /// Returns the probe identifier sealed before dispatch (`O(1)`).
    #[must_use]
    pub const fn probe_id(&self) -> ProbeId {
        self.probe_id
    }

    /// Returns the causal locus bound to this sealed prediction (`O(1)`).
    #[must_use]
    pub const fn locus_id(&self) -> LocusId {
        self.locus_id
    }

    /// Returns the `(state, do(action))` pre-action digest (`O(1)`).
    #[must_use]
    pub const fn state_action_digest(&self) -> [u8; 32] {
        self.state_action_digest
    }
}

/// Unforgeable affine warrant required by `WorldModelPort::consolidate`.
///
/// Constructible exclusively inside [`mint_epistemic_gain_warrant`], ensuring plastic
/// state never trains on `Conjectured` claims, unsealed post-hoc rationalizations, or
/// quenched `AleatoricNoise` loci.
#[derive(Debug, PartialEq, Eq)]
pub struct EpistemicGainWarrant {
    probe_id: ProbeId,
    locus_id: LocusId,
    compression_gain_q16: u16,
    falsified: bool,
    _private: (),
}

impl EpistemicGainWarrant {
    /// Returns the probe identifier that earned this plasticity warrant (`O(1)`).
    #[must_use]
    pub const fn probe_id(&self) -> ProbeId {
        self.probe_id
    }

    /// Returns the locus authorized for bounded plastic update (`O(1)`).
    #[must_use]
    pub const fn locus_id(&self) -> LocusId {
        self.locus_id
    }

    /// Returns realized prequential compression gain in `Q0.16` (`O(1)`).
    #[must_use]
    pub const fn compression_gain_q16(&self) -> u16 {
        self.compression_gain_q16
    }

    /// Returns `true` when the observation falsified the sealed prediction (`O(1)`).
    #[must_use]
    pub const fn falsified(&self) -> bool {
        self.falsified
    }
}

/// Epistemic regime assigned to a causal locus by prequential compression-progress tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocusClass {
    Unexplored,
    Learnable,
    Mastered,
    AleatoricNoise,
    EscalatedAnomaly,
}

/// Fixed-point `Q0.16` prequential error and repeatability tracker for one causal locus.
///
/// Time complexity: `O(1)` per observation and score calculation.
/// Space complexity: `O(1)` fixed struct footprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocusEpistemicState {
    pub probes: u16,
    pub fast_error_q16: u16,
    pub slow_error_q16: u16,
    pub cum_compression_gain_q16: u32,
    pub disagreement_q16: u16,
    pub last_state_action_digest: Option<[u8; 32]>,
    pub last_observation_digest: Option<[u8; 32]>,
    pub repeat_divergent_count: u16,
    pub repeat_identical_count: u16,
    pub class: LocusClass,
}

impl LocusEpistemicState {
    /// Initializes an unexplored locus with maximum uncertainty (`O(1)`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            probes: 0,
            fast_error_q16: Q16_ONE,
            slow_error_q16: Q16_ONE,
            cum_compression_gain_q16: 0,
            disagreement_q16: Q16_ONE,
            last_state_action_digest: None,
            last_observation_digest: None,
            repeat_divergent_count: 0,
            repeat_identical_count: 0,
            class: LocusClass::Unexplored,
        }
    }

    /// Ingests one commit-before-peek [`EpistemicOutcome`] in `O(1)` integer `Q0.16` arithmetic,
    /// returning realized prequential compression gain `max(0, slow_{t-1} - fast_t)`.
    ///
    /// Automatically reopens `Mastered` loci on non-stationary regime shifts and separates
    /// irreducible `AleatoricNoise` (`H(O | S, do(A)) > 0`) from deterministic
    /// `EscalatedAnomaly` (`H(O | S, do(A)) == 0`, ontology lock-in).
    pub fn observe_outcome(
        &mut self,
        state_action_digest: [u8; 32],
        outcome: &EpistemicOutcome,
        disagreement_q16: u16,
    ) -> u16 {
        let err = outcome.prediction_error_q16;
        if self.class == LocusClass::Mastered && (outcome.falsified || err >= HIGH_ERROR_Q16) {
            self.probes = 1;
            self.fast_error_q16 = err;
            self.slow_error_q16 = err;
            self.cum_compression_gain_q16 = 0;
            self.disagreement_q16 = disagreement_q16;
            self.last_state_action_digest = Some(state_action_digest);
            self.last_observation_digest = Some(outcome.observation_digest);
            self.repeat_divergent_count = 0;
            self.repeat_identical_count = 0;
            self.class = LocusClass::Learnable;
            return 0;
        }

        if let (Some(prev_sa), Some(prev_obs)) =
            (self.last_state_action_digest, self.last_observation_digest)
            && prev_sa == state_action_digest
        {
            if prev_obs == outcome.observation_digest {
                self.repeat_identical_count = self.repeat_identical_count.saturating_add(1);
            } else {
                self.repeat_divergent_count = self.repeat_divergent_count.saturating_add(1);
            }
        }
        self.last_state_action_digest = Some(state_action_digest);
        self.last_observation_digest = Some(outcome.observation_digest);

        let gain = if self.probes == 0 {
            self.fast_error_q16 = err;
            self.slow_error_q16 = err;
            0
        } else {
            let prev_slow = self.slow_error_q16;
            let fast = ((u32::from(self.fast_error_q16) + u32::from(err)) >> 1) as u16;
            let slow = ((7 * u32::from(self.slow_error_q16) + u32::from(err)) >> 3) as u16;
            self.fast_error_q16 = fast;
            self.slow_error_q16 = slow;
            prev_slow.saturating_sub(fast)
        };

        self.probes = self.probes.saturating_add(1);
        self.cum_compression_gain_q16 = self
            .cum_compression_gain_q16
            .saturating_add(u32::from(gain));
        self.disagreement_q16 = disagreement_q16;

        let avg_gain = (self.cum_compression_gain_q16 / u32::from(self.probes.max(1))) as u16;

        self.class = if self.repeat_divergent_count >= 2
            || (self.probes >= QUENCH_MIN_PROBES
                && self.fast_error_q16 >= HIGH_ERROR_Q16
                && avg_gain <= FLAT_GAIN_AVG_Q16
                && self.repeat_identical_count == 0)
        {
            LocusClass::AleatoricNoise
        } else if self.probes >= QUENCH_MIN_PROBES
            && self.fast_error_q16 >= HIGH_ERROR_Q16
            && avg_gain <= FLAT_GAIN_AVG_Q16
            && self.repeat_identical_count > 0
        {
            LocusClass::EscalatedAnomaly
        } else if self.probes >= QUENCH_MIN_PROBES
            && self.fast_error_q16 <= LOW_ERROR_Q16
            && self.disagreement_q16 <= CONSENSUS_DISAGREEMENT_Q16
        {
            LocusClass::Mastered
        } else {
            LocusClass::Learnable
        };

        gain
    }

    /// Computes integer Expected Information Gain per token cost for `P3: EpistemicFrontier` (`O(1)`).
    ///
    /// Returns `0` for quenched `AleatoricNoise`, `Mastered`, and `EscalatedAnomaly` loci.
    #[must_use]
    pub const fn frontier_priority_score(&self, cost_tokens: u32) -> u32 {
        match self.class {
            LocusClass::AleatoricNoise | LocusClass::Mastered | LocusClass::EscalatedAnomaly => 0,
            LocusClass::Unexplored | LocusClass::Learnable => {
                let denom = if cost_tokens == 0 { 1 } else { cost_tokens };
                let avg_gain = if self.probes == 0 {
                    0
                } else {
                    self.cum_compression_gain_q16 / (self.probes as u32)
                };
                let unexplored_bonus = if matches!(self.class, LocusClass::Unexplored) {
                    HIGH_ERROR_Q16 as u32
                } else {
                    0
                };
                let num = ((self.disagreement_q16 as u32) * 2)
                    .saturating_add(avg_gain)
                    .saturating_add(unexplored_bonus);
                let scaled = num / denom;
                if scaled == 0 { 1 } else { scaled }
            }
        }
    }
}

impl Default for LocusEpistemicState {
    fn default() -> Self {
        Self::new()
    }
}

/// Mints an unforgeable [`EpistemicGainWarrant`] strictly when:
/// 1. A pre-action [`SealedPredictionProof`] is consumed affinely,
/// 2. `source_status` is grounded (`Observed`, `Derived`, or `Verified` — never `Conjectured`),
/// 3. The locus is not quenched as [`LocusClass::AleatoricNoise`], and
/// 4. Either the prediction was falsified or positive compression progress occurred (`O(1)`).
pub fn mint_epistemic_gain_warrant(
    sealed: SealedPredictionProof,
    source_status: EpistemicStatus,
    outcome: &EpistemicOutcome,
    compression_gain_q16: u16,
    locus_class: LocusClass,
) -> Result<EpistemicGainWarrant, EpistemicError> {
    if !source_status.is_grounded() {
        return Err(EpistemicError::UnverifiedPlasticitySource);
    }
    if locus_class == LocusClass::AleatoricNoise {
        return Err(EpistemicError::AleatoricLocusQuenched);
    }
    if !outcome.falsified && compression_gain_q16 == 0 {
        return Err(EpistemicError::ZeroEpistemicGain);
    }
    Ok(EpistemicGainWarrant {
        probe_id: sealed.probe_id,
        locus_id: sealed.locus_id,
        compression_gain_q16,
        falsified: outcome.falsified,
        _private: (),
    })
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

    #[kani::proof]
    fn kani_locus_q16_update_never_overflows_and_bounds_gain() {
        let mut st = LocusEpistemicState::new();
        let e1: u16 = kani::any();
        let e2: u16 = kani::any();
        let d1: u16 = kani::any();
        let d2: u16 = kani::any();
        let sa: u8 = kani::any();
        let obs1: u8 = kani::any();
        let obs2: u8 = kani::any();
        let g1 = st.observe_outcome(
            [sa; 32],
            &EpistemicOutcome {
                prediction_error_q16: e1,
                posterior_uncertainty_q16: e1,
                observation_digest: [obs1; 32],
                falsified: e1 > 0,
            },
            d1,
        );
        assert_eq!(g1, 0);
        let prev_slow = st.slow_error_q16;
        let g2 = st.observe_outcome(
            [sa; 32],
            &EpistemicOutcome {
                prediction_error_q16: e2,
                posterior_uncertainty_q16: e2,
                observation_digest: [obs2; 32],
                falsified: e2 > 0,
            },
            d2,
        );
        assert!(g2 <= prev_slow);
        assert_eq!(st.probes, 2);
    }

    #[kani::proof]
    #[kani::unwind(34)]
    fn kani_stationary_nonrepeatable_noise_quenches_within_k_min() {
        let mut st = LocusEpistemicState::new();
        let err: u16 = kani::any();
        kani::assume(err >= HIGH_ERROR_Q16);
        let sa = [0x11; 32];
        for step in 0..QUENCH_MIN_PROBES {
            let obs = [step as u8; 32];
            st.observe_outcome(
                sa,
                &EpistemicOutcome {
                    prediction_error_q16: err,
                    posterior_uncertainty_q16: err,
                    observation_digest: obs,
                    falsified: true,
                },
                HIGH_ERROR_Q16,
            );
        }
        assert_eq!(st.class, LocusClass::AleatoricNoise);
        assert_eq!(st.frontier_priority_score(100), 0);
    }

    #[kani::proof]
    #[kani::unwind(34)]
    fn kani_deterministic_repeatable_anomaly_escalates_not_quenches() {
        let mut st = LocusEpistemicState::new();
        let err: u16 = kani::any();
        kani::assume(err >= HIGH_ERROR_Q16);
        let sa = [0x22; 32];
        let obs = [0x33; 32];
        for _ in 0..QUENCH_MIN_PROBES {
            st.observe_outcome(
                sa,
                &EpistemicOutcome {
                    prediction_error_q16: err,
                    posterior_uncertainty_q16: err,
                    observation_digest: obs,
                    falsified: true,
                },
                HIGH_ERROR_Q16,
            );
        }
        assert_eq!(st.class, LocusClass::EscalatedAnomaly);
        assert_eq!(st.frontier_priority_score(100), 0);
    }

    #[kani::proof]
    fn kani_epistemic_gain_warrant_rejects_conjectured_and_aleatoric() {
        let status_code: u8 = kani::any();
        let status = match status_code % 5 {
            0 => EpistemicStatus::Conjectured,
            1 => EpistemicStatus::Observed,
            2 => EpistemicStatus::Derived,
            3 => EpistemicStatus::Verified,
            _ => EpistemicStatus::Invalidated,
        };
        let is_aleatoric: bool = kani::any();
        let falsified: bool = kani::any();
        let gain: u16 = kani::any();
        let class = if is_aleatoric {
            LocusClass::AleatoricNoise
        } else {
            LocusClass::Learnable
        };
        let sealed = SealedPredictionProof::mint(ProbeId(1), LocusId(1), [0xAA; 32]);
        let outcome = EpistemicOutcome {
            prediction_error_q16: gain,
            posterior_uncertainty_q16: 0,
            observation_digest: [0xBB; 32],
            falsified,
        };
        let res = mint_epistemic_gain_warrant(sealed, status, &outcome, gain, class);
        let expected_ok = status.is_grounded() && !is_aleatoric && (falsified || gain > 0);
        assert_eq!(res.is_ok(), expected_ok);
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

    #[test]
    fn locus_separates_aleatoric_noise_from_deterministic_anomaly_and_reopens_on_shift() {
        // 1. Aleatoric Noisy-TV: identical (s, do(a)) yields divergent observations -> AleatoricNoise.
        let mut noisy = LocusEpistemicState::new();
        for step in 0..QUENCH_MIN_PROBES {
            noisy.observe_outcome(
                [0x10; 32],
                &EpistemicOutcome {
                    prediction_error_q16: 50_000,
                    posterior_uncertainty_q16: 50_000,
                    observation_digest: [step as u8; 32],
                    falsified: true,
                },
                40_000,
            );
        }
        assert_eq!(noisy.class, LocusClass::AleatoricNoise);
        assert_eq!(noisy.frontier_priority_score(64), 0);

        // 2. Deterministic Ontology Lock-In: identical (s, do(a)) yields identical observations
        //    yet model keeps failing -> EscalatedAnomaly (not AleatoricNoise).
        let mut anomaly = LocusEpistemicState::new();
        for _ in 0..QUENCH_MIN_PROBES {
            anomaly.observe_outcome(
                [0x20; 32],
                &EpistemicOutcome {
                    prediction_error_q16: 50_000,
                    posterior_uncertainty_q16: 50_000,
                    observation_digest: [0x99; 32],
                    falsified: true,
                },
                40_000,
            );
        }
        assert_eq!(anomaly.class, LocusClass::EscalatedAnomaly);
        assert_eq!(anomaly.frontier_priority_score(64), 0);

        // 3. Learnable locus reaches Mastered, then reopens cleanly on a regime shift.
        let mut learnable = LocusEpistemicState::new();
        for err in [48_000u16, 12_000, 1_000, 0, 0] {
            learnable.observe_outcome(
                [0x30; 32],
                &EpistemicOutcome {
                    prediction_error_q16: err,
                    posterior_uncertainty_q16: err,
                    observation_digest: [0x44; 32],
                    falsified: err > 0,
                },
                if err == 0 { 0 } else { 20_000 },
            );
        }
        assert_eq!(learnable.class, LocusClass::Mastered);
        assert_eq!(learnable.frontier_priority_score(64), 0);

        // Regime shift falsifies the mastered rule -> immediately reopens.
        learnable.observe_outcome(
            [0x30; 32],
            &EpistemicOutcome {
                prediction_error_q16: Q16_ONE,
                posterior_uncertainty_q16: Q16_ONE,
                observation_digest: [0x55; 32],
                falsified: true,
            },
            40_000,
        );
        assert_eq!(learnable.class, LocusClass::Learnable);
        assert!(learnable.frontier_priority_score(64) > 0);
    }
}
