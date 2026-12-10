#![forbid(unsafe_code)]

//! Driven epistemic blackboard port, bounded counterexample witness contract,
//! and dual-custody symbolic constraints (`#18`).
//!
//! Time complexity: `O(|msg|)` for [`CounterexampleWitness::bounded`] UTF-8 clamping,
//! `O(1)` for [`NoopBlackboard`] operations.
//! Space complexity: `O(min(|msg|, MAX_WITNESS_BYTES))` per bounded witness.

use alloc::string::String;
use alloc::vec::Vec;

pub use hexcore_kernel::epistemic::{
    DigestAnchor, EpistemicStatus, FactId, ObligationId, OracleWarrantProof,
};

/// Maximum UTF-8 byte budget for a single [`CounterexampleWitness`] message (`1 KiB`).
pub const MAX_WITNESS_BYTES: usize = 1_024;

/// Symbolic or empirical oracle family producing a [`CounterexampleWitness`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OracleKind {
    Compiler,
    TestSuite,
    Kani,
    SymbolicConstraint,
}

impl OracleKind {
    /// Canonical lowercase label (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compiler => "compiler",
            Self::TestSuite => "test-suite",
            Self::Kani => "kani",
            Self::SymbolicConstraint => "symbolic-constraint",
        }
    }
}

/// Compact structured failure summary emitted by symbolic/empirical oracles (`<= 1,024` bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CounterexampleWitness {
    pub oracle_kind: OracleKind,
    pub error_code: String,
    pub rel_path: Option<String>,
    pub line_span: Option<(u32, u32)>,
    pub minimal_message: String,
    pub unsat_obligation: Option<ObligationId>,
    pub falsifiability_proven: bool,
}

impl CounterexampleWitness {
    /// Constructs a [`CounterexampleWitness`] while clamping `minimal_message` on a valid
    /// UTF-8 scalar boundary so total witness size stays within [`MAX_WITNESS_BYTES`] (`O(|msg|)`).
    #[must_use]
    pub fn bounded(
        oracle_kind: OracleKind,
        error_code: String,
        rel_path: Option<String>,
        line_span: Option<(u32, u32)>,
        minimal_message: &str,
        unsat_obligation: Option<ObligationId>,
        falsifiability_proven: bool,
    ) -> Self {
        let fixed_overhead = error_code.len() + rel_path.as_ref().map_or(0, String::len) + 32;
        let msg_budget = MAX_WITNESS_BYTES.saturating_sub(fixed_overhead).max(64);
        let clamped_msg = clamp_utf8(minimal_message, msg_budget);
        Self {
            oracle_kind,
            error_code,
            rel_path,
            line_span,
            minimal_message: clamped_msg,
            unsat_obligation,
            falsifiability_proven,
        }
    }
}

fn clamp_utf8(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return String::from(input);
    }
    let suffix = "...[truncated]";
    if max_bytes <= suffix.len() {
        let mut end = max_bytes;
        while end > 0 && !input.is_char_boundary(end) {
            end -= 1;
        }
        return String::from(&input[..end]);
    }
    let mut end = max_bytes - suffix.len();
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = String::with_capacity(end + suffix.len());
    out.push_str(&input[..end]);
    out.push_str(suffix);
    out
}

/// Typed relational predicate stored in the epistemic blackboard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RelationKind {
    Defines,
    Calls,
    Reads,
    Supports,
    Contradicts,
    DischargedBy,
}

impl RelationKind {
    /// Canonical lowercase label (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Defines => "defines",
            Self::Calls => "calls",
            Self::Reads => "reads",
            Self::Supports => "supports",
            Self::Contradicts => "contradicts",
            Self::DischargedBy => "discharged-by",
        }
    }
}

/// Single epistemic fact entry stored in a [`FactBlackboardPort`] adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FactRecord {
    pub id: FactId,
    pub status: EpistemicStatus,
    pub subject: String,
    pub predicate: RelationKind,
    pub object: String,
    pub anchor: Option<DigestAnchor>,
    pub witness: Option<CounterexampleWitness>,
}

/// Dual-custody symbolic constraint specification enforced pre-sample on `PinnedEngine`
/// endpoints and post-sample on `OpaqueVendorApi` / `ManagedOpenWeights` endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SymbolicConstraintSpec {
    pub allowed_rel_paths: Vec<String>,
    pub allowed_symbols: Vec<String>,
}

impl SymbolicConstraintSpec {
    /// Returns `true` when neither path nor symbol constraints are active (`O(1)`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.allowed_rel_paths.is_empty() && self.allowed_symbols.is_empty()
    }
}

/// Driven port implemented by epistemic relational blackboard adapters (`#18`).
pub trait FactBlackboardPort {
    type Err;

    /// Records a ground `Observed` fact anchored to a confined workspace pre-image digest.
    fn ingest_observed(
        &mut self,
        subject: String,
        predicate: RelationKind,
        object: String,
        anchor: DigestAnchor,
    ) -> Result<FactId, Self::Err>;

    /// Records an unverified neural `Conjectured` edge.
    fn record_conjecture(
        &mut self,
        subject: String,
        predicate: RelationKind,
        object: String,
    ) -> Result<FactId, Self::Err>;

    /// Records a structured oracle `CounterexampleWitness` as a `Contradicts` fact.
    fn record_counterexample(
        &mut self,
        subject: String,
        witness: CounterexampleWitness,
    ) -> Result<FactId, Self::Err>;

    /// Promotes `id` to [`EpistemicStatus::Verified`] strictly by consuming [`OracleWarrantProof`].
    fn promote_verified(
        &mut self,
        id: FactId,
        warrant: OracleWarrantProof,
    ) -> Result<(), Self::Err>;

    /// Invalidates `Observed` facts bound to `(repo_hash, path_hash)` whose digest differs
    /// from `new_digest`, cascading invalidation across dependent `Derived` facts.
    fn invalidate_by_digest(
        &mut self,
        repo_hash: u64,
        path_hash: [u8; 32],
        new_digest: [u8; 32],
    ) -> Result<u32, Self::Err>;

    /// Runs bounded deductive fixpoint closure over `Observed` and `Verified` premises.
    fn derive_fixpoint(&mut self) -> Result<u32, Self::Err>;

    /// Projects a deterministic, byte-bounded Zone 3 summary excluding `Conjectured`
    /// and `Invalidated` entries as ground truth.
    fn project_zone3_slice(&self, max_bytes: usize) -> String;

    /// Queries the current [`EpistemicStatus`] of `id`.
    fn status_of(&self, id: FactId) -> Option<EpistemicStatus>;
}

/// Zero-overhead infallible no-op blackboard used by control `Arm 0` (`Err = !`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopBlackboard {
    next_id: u64,
}

impl NoopBlackboard {
    /// Creates a new [`NoopBlackboard`] (`O(1)`).
    #[must_use]
    pub const fn new() -> Self {
        Self { next_id: 1 }
    }

    fn alloc_id(&mut self) -> FactId {
        let id = FactId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        id
    }
}

impl FactBlackboardPort for NoopBlackboard {
    type Err = !;

    fn ingest_observed(
        &mut self,
        _subject: String,
        _predicate: RelationKind,
        _object: String,
        _anchor: DigestAnchor,
    ) -> Result<FactId, !> {
        Ok(self.alloc_id())
    }

    fn record_conjecture(
        &mut self,
        _subject: String,
        _predicate: RelationKind,
        _object: String,
    ) -> Result<FactId, !> {
        Ok(self.alloc_id())
    }

    fn record_counterexample(
        &mut self,
        _subject: String,
        _witness: CounterexampleWitness,
    ) -> Result<FactId, !> {
        Ok(self.alloc_id())
    }

    fn promote_verified(&mut self, _id: FactId, _warrant: OracleWarrantProof) -> Result<(), !> {
        Ok(())
    }

    fn invalidate_by_digest(
        &mut self,
        _repo_hash: u64,
        _path_hash: [u8; 32],
        _new_digest: [u8; 32],
    ) -> Result<u32, !> {
        Ok(0)
    }

    fn derive_fixpoint(&mut self) -> Result<u32, !> {
        Ok(0)
    }

    fn project_zone3_slice(&self, _max_bytes: usize) -> String {
        String::new()
    }

    fn status_of(&self, _id: FactId) -> Option<EpistemicStatus> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_kernel::epistemic::mint_oracle_warrant;

    #[test]
    fn witness_clamps_long_messages_on_utf8_boundary() {
        let huge = "α".repeat(900);
        let witness = CounterexampleWitness::bounded(
            OracleKind::Compiler,
            String::from("E0308"),
            Some(String::from("src/lib.rs")),
            Some((12, 18)),
            &huge,
            Some(ObligationId(1)),
            true,
        );
        assert!(witness.minimal_message.len() <= MAX_WITNESS_BYTES);
        assert!(witness.minimal_message.ends_with("...[truncated]"));
    }

    #[test]
    fn noop_blackboard_is_infallible_and_projects_empty_zone3() {
        let mut bb = NoopBlackboard::new();
        let Ok(fid) =
            bb.record_conjecture(String::from("a"), RelationKind::Calls, String::from("b"));
        let warrant = mint_oracle_warrant(0, 1, true).unwrap();
        let Ok(()) = bb.promote_verified(fid, warrant);
        assert!(bb.project_zone3_slice(512).is_empty());
    }
}
