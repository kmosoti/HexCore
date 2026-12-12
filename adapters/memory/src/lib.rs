#![forbid(unsafe_code)]

//! Epistemic relational blackboard adapter (`#18`, Track B).
//!
//! Stores `u32`-interned structural and verification facts tagged with
//! [`EpistemicStatus`], tracks `(repo_hash, path_hash, pre_image)` digest anchors
//! for deterministic cascade invalidation, performs bounded semi-naive deduction
//! over grounded (`Observed` / `Verified`) premises, and projects a deterministic
//! Zone 3 summary that excludes `Conjectured` and `Invalidated` entries as ground truth.
//!
//! Time complexity:
//! - `ingest_observed` / `record_*`: `O(log F + |s|)`
//! - `invalidate_by_digest`: `O(|Delta| log F)` BFS cascade over provenance edges
//! - `derive_fixpoint`: `O(|Delta| * d_out * log F)` delta-worklist join (`O(1)` when quiescent)
//! - `project_zone3_slice`: `O(F log F)` deterministic priority projection
//!
//! Space complexity: `O(F + B_intern)` capped at [`MAX_BLACKBOARD_FACTS`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

pub mod fast_weight;
pub mod ledger_wal;
pub mod store;
pub mod wake_sleep;
pub mod world_model;
pub use fast_weight::{
    FastWeightWorldModel, LATENT_DIM, MAX_FAST_WEIGHT_CHECKPOINTS, MAX_PROTOTYPES, digest_to_latent,
};
pub use ledger_wal::WalLedgerStore;
pub use store::{
    BiTemporalTriple, EpisodicRecord, MAX_EPISODIC_RECORDS, MAX_TRIPLES, ManageConsolidationReport,
    MemoryStoreError, PersistentMemoryStore, RecallHit, VECTOR_DIM, cosine_q16,
    project_text_vector_256,
};
pub use wake_sleep::{SLEEP_ADAPTER_RANK, SleepConsolidationReport, WakeSleepWorldModel};
pub use world_model::{
    CausalRuleHypothesis, HypothesisWorldModel, LocusProbeSpec, MAX_CHECKPOINTS,
    MAX_HYPOTHESES_PER_LOCUS, WorldModelError,
};

use hexcore_kernel::context::DerivedTurnEntry;
use hexcore_kernel::epistemic::{
    DigestAnchor, EpistemicStatus, FactId, ObservedLineRange, OracleWarrantProof,
    can_deduplicate_read_range,
};
use hexcore_ports::blackboard::{
    CounterexampleWitness, FactBlackboardPort, FactRecord, RelationKind,
};

/// Hard cap on stored blackboard entries preventing unbounded per-session memory growth.
pub const MAX_BLACKBOARD_FACTS: usize = 16_384;

/// Hard cap on tracked observed code identifiers (`[A-Za-z_][A-Za-z0-9_]*`).
pub const MAX_OBSERVED_IDENTIFIERS: usize = 32_768;

/// Result of auditing backticked symbol claims in a model report against observed code.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SymbolAuditReport {
    pub verified_symbols: Vec<String>,
    pub ungrounded_symbols: Vec<String>,
}

/// Observed 1-based line coverage for a single confined file bound to its whole-file `pre_image`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileCoverage {
    pub rel_path: String,
    pub pre_image: [u8; 32],
    pub total_lines: u32,
    /// Sorted, disjoint, coalesced inclusive 1-based line intervals.
    pub ranges: Vec<ObservedLineRange>,
}

/// Errors emitted by [`EpistemicBlackboard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlackboardError {
    CapacityExceeded { max: usize },
    UnknownFact(FactId),
    CannotPromoteInvalidated(FactId),
}

impl fmt::Display for BlackboardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CapacityExceeded { max } => {
                write!(f, "blackboard capacity exceeded (max {max} facts)")
            }
            Self::UnknownFact(id) => write!(f, "unknown blackboard fact id {}", id.0),
            Self::CannotPromoteInvalidated(id) => {
                write!(f, "cannot promote invalidated fact id {}", id.0)
            }
        }
    }
}

struct FactDraft<'a> {
    status: EpistemicStatus,
    subject: String,
    predicate: RelationKind,
    object: String,
    anchor: Option<DigestAnchor>,
    witness: Option<CounterexampleWitness>,
    parents: &'a [FactId],
}

/// Deterministic `u32`-interned relational blackboard implementing [`FactBlackboardPort`].
#[derive(Debug, Default, Clone)]
pub struct EpistemicBlackboard {
    next_id: u64,
    intern_map: BTreeMap<String, u32>,
    intern_strings: Vec<String>,
    facts: BTreeMap<FactId, FactRecord>,
    fact_intern_ids: BTreeMap<FactId, (u32, u32)>,
    by_path_key: BTreeMap<(u64, [u8; 32]), Vec<FactId>>,
    dependents: BTreeMap<FactId, Vec<FactId>>,
    calls_by_sub: BTreeMap<u32, Vec<FactId>>,
    calls_by_obj: BTreeMap<u32, Vec<FactId>>,
    reads_by_obj: BTreeMap<u32, Vec<FactId>>,
    contradicts_by_sub: BTreeMap<u32, Vec<FactId>>,
    delta_queue: VecDeque<FactId>,
    invalidated_queue: VecDeque<FactId>,
    dedup_triples: BTreeSet<(u32, RelationKind, u32, u8)>,
    observed_identifiers: BTreeSet<String>,
    file_coverage: BTreeMap<(u64, [u8; 32]), FileCoverage>,
}

impl EpistemicBlackboard {
    /// Creates an empty [`EpistemicBlackboard`] (`O(1)`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_id: 1,
            ..Self::default()
        }
    }

    /// Returns the set of raw identifier tokens seen in confined workspace reads (`O(1)`).
    #[must_use]
    pub const fn observed_identifiers(&self) -> &BTreeSet<String> {
        &self.observed_identifiers
    }

    /// Records observed 1-based line coverage for `rel_path` bound to `anchor.pre_image`,
    /// returning `Ok(true)` iff `range` was already completely covered under the same whole-file
    /// digest (`O(log F + K)`).
    pub fn record_read_coverage(
        &mut self,
        rel_path: &str,
        anchor: DigestAnchor,
        range: ObservedLineRange,
        total_lines: u32,
    ) -> Result<bool, BlackboardError> {
        let key = (anchor.repo_hash, anchor.path_hash);
        if let Some(existing) = self.file_coverage.get(&key) {
            if existing.pre_image == anchor.pre_image {
                let already_covered = existing.ranges.iter().any(|&cov| {
                    can_deduplicate_read_range(existing.pre_image, anchor.pre_image, cov, range)
                });
                if already_covered {
                    return Ok(true);
                }
                if let Some(entry) = self.file_coverage.get_mut(&key) {
                    entry.total_lines = entry.total_lines.max(total_lines);
                    entry.ranges.push(range);
                    entry.ranges.sort();
                    let mut coalesced: Vec<ObservedLineRange> =
                        Vec::with_capacity(entry.ranges.len());
                    for r in entry.ranges.drain(..) {
                        if let Some(last) = coalesced.last_mut()
                            && let Some(merged) = last.merge_if_adjacent_or_overlapping(r)
                        {
                            *last = merged;
                            continue;
                        }
                        coalesced.push(r);
                    }
                    entry.ranges = coalesced;
                }
                return Ok(false);
            }
            let _ =
                self.invalidate_by_digest(anchor.repo_hash, anchor.path_hash, anchor.pre_image)?;
        }

        self.file_coverage.insert(
            key,
            FileCoverage {
                rel_path: rel_path.to_owned(),
                pre_image: anchor.pre_image,
                total_lines,
                ranges: vec![range],
            },
        );
        Ok(false)
    }

    /// Formats `(covered_str, unread_str)` for a tracked file (`O(K)` over disjoint intervals).
    #[must_use]
    pub fn format_file_coverage(
        &self,
        repo_hash: u64,
        path_hash: [u8; 32],
    ) -> Option<(String, String)> {
        let cov = self.file_coverage.get(&(repo_hash, path_hash))?;
        Some(format_coverage_strings(cov))
    }

    /// Ingests raw code/outline identifiers and top-level lexical declarations (`pub fn`,
    /// `pub struct`, `pub enum`, `pub trait`, `pub const`, `pub type`) from `content` as
    /// `Observed` [`RelationKind::Defines`] facts bound to `anchor` (`O(B log F)`).
    pub fn ingest_observed_code(
        &mut self,
        rel_path: &str,
        content: &str,
        anchor: DigestAnchor,
    ) -> Result<u32, BlackboardError> {
        for tok in extract_identifier_tokens(content) {
            if self.observed_identifiers.len() >= MAX_OBSERVED_IDENTIFIERS {
                break;
            }
            self.observed_identifiers.insert(tok);
        }

        let mut added = 0u32;
        for (sym, sig) in extract_observed_declarations(content) {
            if self.observed_identifiers.len() < MAX_OBSERVED_IDENTIFIERS {
                self.observed_identifiers.insert(sym);
            }
            if self.facts.len() >= MAX_BLACKBOARD_FACTS && !self.reclaim_oldest_invalidated() {
                break;
            }
            let sub_id = self.intern(rel_path);
            let obj_id = self.intern(&sig);
            if self.dedup_triples.contains(&(
                sub_id,
                RelationKind::Defines,
                obj_id,
                EpistemicStatus::Observed.code(),
            )) {
                continue;
            }
            self.insert_fact(FactDraft {
                status: EpistemicStatus::Observed,
                subject: rel_path.to_owned(),
                predicate: RelationKind::Defines,
                object: sig,
                anchor: Some(anchor),
                witness: None,
                parents: &[],
            })?;
            added = added.saturating_add(1);
        }
        Ok(added)
    }

    /// Audits backticked code identifiers in `report_text` against `observed_identifiers`
    /// (`O(B_report log I)`), separating grounded symbols from ungrounded fabrications.
    #[must_use]
    pub fn audit_report_symbols(&self, report_text: &str) -> SymbolAuditReport {
        if self.observed_identifiers.is_empty() {
            return SymbolAuditReport::default();
        }
        let mut seen = BTreeSet::new();
        let mut verified_symbols = Vec::new();
        let mut ungrounded_symbols = Vec::new();

        for span in iter_inline_backtick_spans(report_text) {
            let trimmed = span.trim();
            if trimmed.is_empty()
                || trimmed.contains('/')
                || trimmed.contains('\\')
                || trimmed.contains(' ')
                || trimmed.contains('\t')
                || trimmed.starts_with("http")
                || trimmed.starts_with("hexcore:")
            {
                continue;
            }
            // Strip trailing function parens `foo()` or tuple/index noise.
            let no_parens = trimmed.trim_end_matches("()");
            for seg in no_parens.split("::") {
                let candidate = seg.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
                if !is_auditable_code_identifier(candidate) {
                    continue;
                }
                if !seen.insert(candidate.to_owned()) {
                    continue;
                }
                if self.observed_identifiers.contains(candidate) {
                    verified_symbols.push(candidate.to_owned());
                } else {
                    ungrounded_symbols.push(candidate.to_owned());
                }
            }
        }

        SymbolAuditReport {
            verified_symbols,
            ungrounded_symbols,
        }
    }

    /// Total number of stored facts across all epistemic states (`O(1)`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.facts.len()
    }

    /// Returns `true` when no facts have been recorded (`O(1)`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }

    /// Returns a read-only handle to a stored [`FactRecord`] (`O(log F)`).
    #[must_use]
    pub fn get(&self, id: FactId) -> Option<&FactRecord> {
        self.facts.get(&id)
    }

    /// Extracts strictly grounded (`Observed` / `Verified`) triples, excluding
    /// `Conjectured` and `Invalidated` entries (`O(F)`).
    #[must_use]
    pub fn grounded_triples(&self) -> Vec<(String, String, String)> {
        self.facts
            .values()
            .filter(|f| f.status.is_grounded())
            .map(|f| {
                (
                    f.subject.clone(),
                    String::from(f.predicate.as_str()),
                    f.object.clone(),
                )
            })
            .collect()
    }

    fn intern(&mut self, value: &str) -> u32 {
        if let Some(&id) = self.intern_map.get(value) {
            return id;
        }
        let id = u32::try_from(self.intern_strings.len()).unwrap_or(u32::MAX);
        let owned = value.to_owned();
        self.intern_strings.push(owned.clone());
        self.intern_map.insert(owned, id);
        id
    }

    fn index_grounded_edge(&mut self, id: FactId, sub_id: u32, pred: RelationKind, obj_id: u32) {
        match pred {
            RelationKind::Calls => {
                self.calls_by_sub.entry(sub_id).or_default().push(id);
                self.calls_by_obj.entry(obj_id).or_default().push(id);
                self.delta_queue.push_back(id);
            }
            RelationKind::Reads => {
                self.reads_by_obj.entry(obj_id).or_default().push(id);
                self.delta_queue.push_back(id);
            }
            RelationKind::Contradicts => {
                self.contradicts_by_sub.entry(sub_id).or_default().push(id);
                self.delta_queue.push_back(id);
            }
            RelationKind::Defines | RelationKind::Supports | RelationKind::DischargedBy => {}
        }
    }

    fn unindex_grounded_edge(&mut self, id: FactId, sub_id: u32, pred: RelationKind, obj_id: u32) {
        let prune = |map: &mut BTreeMap<u32, Vec<FactId>>, key: u32| {
            let empty = if let Some(vec) = map.get_mut(&key) {
                vec.retain(|&fid| fid != id);
                vec.is_empty()
            } else {
                false
            };
            if empty {
                map.remove(&key);
            }
        };
        match pred {
            RelationKind::Calls => {
                prune(&mut self.calls_by_sub, sub_id);
                prune(&mut self.calls_by_obj, obj_id);
            }
            RelationKind::Reads => prune(&mut self.reads_by_obj, obj_id),
            RelationKind::Contradicts => prune(&mut self.contradicts_by_sub, sub_id),
            RelationKind::Defines | RelationKind::Supports | RelationKind::DischargedBy => {}
        }
    }

    fn reclaim_oldest_invalidated(&mut self) -> bool {
        while let Some(fid) = self.invalidated_queue.pop_front() {
            let Some(rec) = self
                .facts
                .get(&fid)
                .filter(|r| r.status == EpistemicStatus::Invalidated)
                .cloned()
            else {
                continue;
            };
            self.facts.remove(&fid);
            self.fact_intern_ids.remove(&fid);
            self.dependents.remove(&fid);
            if let Some(anc) = rec.anchor {
                let pkey = (anc.repo_hash, anc.path_hash);
                let empty = if let Some(vec) = self.by_path_key.get_mut(&pkey) {
                    vec.retain(|&x| x != fid);
                    vec.is_empty()
                } else {
                    false
                };
                if empty {
                    self.by_path_key.remove(&pkey);
                }
            }
            return true;
        }
        false
    }

    fn insert_fact(&mut self, draft: FactDraft<'_>) -> Result<FactId, BlackboardError> {
        if self.facts.len() >= MAX_BLACKBOARD_FACTS && !self.reclaim_oldest_invalidated() {
            return Err(BlackboardError::CapacityExceeded {
                max: MAX_BLACKBOARD_FACTS,
            });
        }
        let sub_id = self.intern(&draft.subject);
        let obj_id = self.intern(&draft.object);
        let id = FactId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);

        if let Some(anc) = draft.anchor {
            self.by_path_key
                .entry((anc.repo_hash, anc.path_hash))
                .or_default()
                .push(id);
        }
        for &parent in draft.parents {
            self.dependents.entry(parent).or_default().push(id);
        }
        self.fact_intern_ids.insert(id, (sub_id, obj_id));
        if draft.status != EpistemicStatus::Invalidated {
            self.dedup_triples
                .insert((sub_id, draft.predicate, obj_id, draft.status.code()));
        } else {
            self.invalidated_queue.push_back(id);
        }
        if draft.status.is_grounded() {
            self.index_grounded_edge(id, sub_id, draft.predicate, obj_id);
        }
        self.facts.insert(
            id,
            FactRecord {
                id,
                status: draft.status,
                subject: draft.subject,
                predicate: draft.predicate,
                object: draft.object,
                anchor: draft.anchor,
                witness: draft.witness,
            },
        );
        Ok(id)
    }
}

impl FactBlackboardPort for EpistemicBlackboard {
    type Err = BlackboardError;

    fn ingest_observed(
        &mut self,
        subject: String,
        predicate: RelationKind,
        object: String,
        anchor: DigestAnchor,
    ) -> Result<FactId, Self::Err> {
        self.insert_fact(FactDraft {
            status: EpistemicStatus::Observed,
            subject,
            predicate,
            object,
            anchor: Some(anchor),
            witness: None,
            parents: &[],
        })
    }

    fn record_conjecture(
        &mut self,
        subject: String,
        predicate: RelationKind,
        object: String,
    ) -> Result<FactId, Self::Err> {
        self.insert_fact(FactDraft {
            status: EpistemicStatus::Conjectured,
            subject,
            predicate,
            object,
            anchor: None,
            witness: None,
            parents: &[],
        })
    }

    fn record_counterexample(
        &mut self,
        subject: String,
        witness: CounterexampleWitness,
    ) -> Result<FactId, Self::Err> {
        let object = format!("{}:{}", witness.error_code, witness.minimal_message);
        self.insert_fact(FactDraft {
            status: EpistemicStatus::Observed,
            subject,
            predicate: RelationKind::Contradicts,
            object,
            anchor: None,
            witness: Some(witness),
            parents: &[],
        })
    }

    fn promote_verified(
        &mut self,
        id: FactId,
        _warrant: OracleWarrantProof,
    ) -> Result<(), Self::Err> {
        let (old_status, pred) = {
            let rec = self
                .facts
                .get_mut(&id)
                .ok_or(BlackboardError::UnknownFact(id))?;
            if rec.status == EpistemicStatus::Invalidated {
                return Err(BlackboardError::CannotPromoteInvalidated(id));
            }
            let prev = rec.status;
            rec.status = EpistemicStatus::Verified;
            (prev, rec.predicate)
        };
        if let Some(&(sub_id, obj_id)) = self.fact_intern_ids.get(&id) {
            self.dedup_triples
                .remove(&(sub_id, pred, obj_id, old_status.code()));
            self.dedup_triples
                .insert((sub_id, pred, obj_id, EpistemicStatus::Verified.code()));
            if !old_status.is_grounded() {
                self.index_grounded_edge(id, sub_id, pred, obj_id);
            }
        }
        Ok(())
    }

    fn invalidate_by_digest(
        &mut self,
        repo_hash: u64,
        path_hash: [u8; 32],
        new_digest: [u8; 32],
    ) -> Result<u32, Self::Err> {
        let key = (repo_hash, path_hash);
        if self
            .file_coverage
            .get(&key)
            .is_some_and(|cov| cov.pre_image != new_digest)
        {
            self.file_coverage.remove(&key);
        }
        let Some(candidates) = self.by_path_key.get(&key).cloned() else {
            return Ok(0);
        };
        let mut queue = VecDeque::new();
        for fid in candidates {
            if let Some(rec) = self.facts.get_mut(&fid)
                && rec.status != EpistemicStatus::Invalidated
                && rec.anchor.is_some_and(|anc| anc.pre_image != new_digest)
            {
                let old_status = rec.status;
                let pred = rec.predicate;
                rec.status = EpistemicStatus::Invalidated;
                if let Some(&(sub_id, obj_id)) = self.fact_intern_ids.get(&fid) {
                    self.dedup_triples
                        .remove(&(sub_id, pred, obj_id, old_status.code()));
                    self.unindex_grounded_edge(fid, sub_id, pred, obj_id);
                }
                self.invalidated_queue.push_back(fid);
                queue.push_back(fid);
            }
        }

        let mut invalidated_count = 0u32;
        while let Some(fid) = queue.pop_front() {
            invalidated_count = invalidated_count.saturating_add(1);
            if let Some(children) = self.dependents.get(&fid).cloned() {
                for child_id in children {
                    if let Some(child) = self.facts.get_mut(&child_id)
                        && child.status == EpistemicStatus::Derived
                    {
                        let pred = child.predicate;
                        child.status = EpistemicStatus::Invalidated;
                        if let Some(&(sub_id, obj_id)) = self.fact_intern_ids.get(&child_id) {
                            self.dedup_triples.remove(&(
                                sub_id,
                                pred,
                                obj_id,
                                EpistemicStatus::Derived.code(),
                            ));
                            self.unindex_grounded_edge(child_id, sub_id, pred, obj_id);
                        }
                        self.invalidated_queue.push_back(child_id);
                        queue.push_back(child_id);
                    }
                }
            }
        }
        Ok(invalidated_count)
    }

    fn derive_fixpoint(&mut self) -> Result<u32, Self::Err> {
        // Delta-driven semi-naive closure (`O(|Delta| * d_out * log F)`):
        // 1. Calls(A, B) & Calls(B, C) -> Derived Calls(A, C) (A != C)
        // 2. Reads(A, F) & Contradicts(F, W) -> Derived Contradicts(A, W)
        let mut added = 0u32;
        while let Some(fid) = self.delta_queue.pop_front() {
            let Some((pred, is_grounded)) = self
                .facts
                .get(&fid)
                .map(|r| (r.predicate, r.status.is_grounded()))
            else {
                continue;
            };
            if !is_grounded {
                continue;
            }
            let Some(&(sub_id, obj_id)) = self.fact_intern_ids.get(&fid) else {
                continue;
            };

            let mut pending: Vec<(u32, RelationKind, u32, [FactId; 2])> = Vec::new();
            match pred {
                RelationKind::Calls => {
                    if let Some(rhs_list) = self.calls_by_sub.get(&obj_id) {
                        for &rhs_id in rhs_list {
                            if let Some(&(_, c_id)) = self.fact_intern_ids.get(&rhs_id)
                                && sub_id != c_id
                            {
                                pending.push((sub_id, RelationKind::Calls, c_id, [fid, rhs_id]));
                            }
                        }
                    }
                    if let Some(lhs_list) = self.calls_by_obj.get(&sub_id) {
                        for &lhs_id in lhs_list {
                            if let Some(&(z_id, _)) = self.fact_intern_ids.get(&lhs_id)
                                && z_id != obj_id
                            {
                                pending.push((z_id, RelationKind::Calls, obj_id, [lhs_id, fid]));
                            }
                        }
                    }
                }
                RelationKind::Reads => {
                    if let Some(rhs_list) = self.contradicts_by_sub.get(&obj_id) {
                        for &rhs_id in rhs_list {
                            if let Some(&(_, w_id)) = self.fact_intern_ids.get(&rhs_id) {
                                pending.push((
                                    sub_id,
                                    RelationKind::Contradicts,
                                    w_id,
                                    [fid, rhs_id],
                                ));
                            }
                        }
                    }
                }
                RelationKind::Contradicts => {
                    if let Some(lhs_list) = self.reads_by_obj.get(&sub_id) {
                        for &lhs_id in lhs_list {
                            if let Some(&(a_id, _)) = self.fact_intern_ids.get(&lhs_id) {
                                pending.push((
                                    a_id,
                                    RelationKind::Contradicts,
                                    obj_id,
                                    [lhs_id, fid],
                                ));
                            }
                        }
                    }
                }
                RelationKind::Defines | RelationKind::Supports | RelationKind::DischargedBy => {}
            }

            for (s_id, out_pred, o_id, parents) in pending {
                let already = [
                    EpistemicStatus::Derived.code(),
                    EpistemicStatus::Observed.code(),
                    EpistemicStatus::Verified.code(),
                ]
                .into_iter()
                .any(|code| self.dedup_triples.contains(&(s_id, out_pred, o_id, code)));
                if already {
                    continue;
                }
                let sub_str = self.intern_strings[s_id as usize].clone();
                let obj_str = self.intern_strings[o_id as usize].clone();
                match self.insert_fact(FactDraft {
                    status: EpistemicStatus::Derived,
                    subject: sub_str,
                    predicate: out_pred,
                    object: obj_str,
                    anchor: None,
                    witness: None,
                    parents: &parents,
                }) {
                    Ok(_) => added = added.saturating_add(1),
                    Err(BlackboardError::CapacityExceeded { .. }) => {
                        self.delta_queue.clear();
                        return Ok(added);
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        Ok(added)
    }

    fn project_zone3_slice(&self, max_bytes: usize) -> String {
        if max_bytes == 0 {
            return String::new();
        }
        // Rank priority strictly: Verified > Contradicts > Observed > Derived.
        // Conjectured and Invalidated facts are NEVER projected as ground truth.
        let mut ranked: Vec<(u8, FactId, &FactRecord)> = self
            .facts
            .values()
            .filter_map(|rec| {
                let rank = match (rec.status, rec.predicate) {
                    (EpistemicStatus::Verified, _) => 0,
                    (EpistemicStatus::Observed, RelationKind::Contradicts) => 1,
                    (EpistemicStatus::Derived, RelationKind::Contradicts) => 2,
                    (EpistemicStatus::Observed, RelationKind::Defines) => 3,
                    (EpistemicStatus::Observed, _) => 4,
                    (EpistemicStatus::Derived, _) => 5,
                    (EpistemicStatus::Conjectured | EpistemicStatus::Invalidated, _) => {
                        return None;
                    }
                };
                Some((rank, rec.id, rec))
            })
            .collect();
        ranked.sort_by_key(|(rank, id, _)| (*rank, *id));

        let mut out = String::new();
        let mut coverage_sorted: Vec<&FileCoverage> = self.file_coverage.values().collect();
        coverage_sorted.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        let mut coverage_emitted = false;

        for (rank, _, rec) in ranked {
            if !coverage_emitted && rank >= 3 {
                emit_coverage_lines(&mut out, max_bytes, &coverage_sorted);
                coverage_emitted = true;
            }
            let tag = match rec.status {
                EpistemicStatus::Verified => "VERIFIED",
                EpistemicStatus::Observed => "OBSERVED",
                EpistemicStatus::Derived => "DERIVED",
                EpistemicStatus::Conjectured | EpistemicStatus::Invalidated => continue,
            };
            let line = format!(
                "[{tag}] {} {} {}\n",
                rec.subject,
                rec.predicate.as_str(),
                rec.object
            );
            if out.len() + line.len() > max_bytes {
                break;
            }
            out.push_str(&line);
        }
        if !coverage_emitted {
            emit_coverage_lines(&mut out, max_bytes, &coverage_sorted);
        }
        out
    }

    fn status_of(&self, id: FactId) -> Option<EpistemicStatus> {
        self.facts.get(&id).map(|r| r.status)
    }
}

fn format_coverage_strings(cov: &FileCoverage) -> (String, String) {
    if cov.ranges.is_empty() || cov.total_lines == 0 {
        return (format!("0/{}", cov.total_lines), String::from("none"));
    }
    let spans: Vec<String> = cov
        .ranges
        .iter()
        .map(|r| format!("{}..={}", r.start_line, r.end_line))
        .collect();
    let covered = format!("{}/{}", spans.join(","), cov.total_lines);

    let mut unread_parts = Vec::new();
    let mut cursor = 1u32;
    let mut complete = false;
    for r in &cov.ranges {
        if cursor < r.start_line {
            let gap_end = r.start_line.saturating_sub(1).min(cov.total_lines);
            if cursor <= gap_end {
                unread_parts.push(format!("{cursor}..={gap_end}"));
            }
        }
        if r.end_line >= cov.total_lines {
            complete = true;
            break;
        }
        cursor = cursor.max(r.end_line.saturating_add(1));
    }
    if !complete && cursor <= cov.total_lines {
        unread_parts.push(format!("{cursor}..={}", cov.total_lines));
    }
    let unread = if unread_parts.is_empty() {
        String::from("none")
    } else {
        unread_parts.join(",")
    };
    (covered, unread)
}

fn emit_coverage_lines(out: &mut String, max_bytes: usize, coverage_sorted: &[&FileCoverage]) {
    for cov in coverage_sorted {
        let (covered, unread) = format_coverage_strings(cov);
        let line = if unread == "none" {
            format!("[COVERAGE] {} lines {covered} (COMPLETE)\n", cov.rel_path)
        } else {
            format!(
                "[COVERAGE] {} lines {covered} (unread: {unread})\n",
                cov.rel_path
            )
        };
        if out.len() + line.len() > max_bytes {
            break;
        }
        out.push_str(&line);
    }
}

/// Filters `DerivedTurnEntry` spans prior to stochastic `SpanCompressionPort` compaction,
/// tagging unverified assistant assertions explicitly as `[CONJECTURED_UNVERIFIED]` so
/// compaction cannot launder guesses into verified facts (`O(N_entries)`).
#[must_use]
pub fn filter_entries_for_compaction(
    entries: &[DerivedTurnEntry],
    has_unverified_conjectures: bool,
) -> Vec<DerivedTurnEntry> {
    if !has_unverified_conjectures {
        return entries.to_vec();
    }
    entries
        .iter()
        .map(|entry| match entry {
            DerivedTurnEntry::AssistantStep {
                turn_id,
                step_id,
                reasoning,
                visible_text,
                tool_call_ids,
                tool_calls,
            } if !visible_text.is_empty()
                && !visible_text.starts_with("[CONJECTURED_UNVERIFIED]") =>
            {
                DerivedTurnEntry::AssistantStep {
                    turn_id: *turn_id,
                    step_id: *step_id,
                    reasoning: reasoning.clone(),
                    visible_text: format!("[CONJECTURED_UNVERIFIED] {visible_text}"),
                    tool_call_ids: tool_call_ids.clone(),
                    tool_calls: tool_calls.clone(),
                }
            }
            other => other.clone(),
        })
        .collect()
}

/// Extracts `(symbol_name, compact_signature)` pairs from Rust source or line-numbered
/// `read_slice`/`read_batch` text in a single `O(B)` pass.
#[must_use]
pub fn extract_observed_declarations(content: &str) -> Vec<(String, String)> {
    const PREFIXES: &[&str] = &[
        "pub const fn ",
        "pub async fn ",
        "pub unsafe fn ",
        "pub(crate) const fn ",
        "pub(crate) async fn ",
        "pub(crate) fn ",
        "pub(crate) struct ",
        "pub(crate) enum ",
        "pub(crate) trait ",
        "pub(crate) const ",
        "pub(crate) type ",
        "pub const ",
        "pub struct ",
        "pub enum ",
        "pub trait ",
        "pub type ",
        "pub fn ",
        "const ",
        "struct ",
        "enum ",
        "trait ",
        "fn ",
    ];

    let mut out = Vec::new();
    for raw_line in content.lines() {
        let stripped = strip_line_number_prefix(raw_line).trim();
        let Some(prefix) = PREFIXES.iter().find(|p| stripped.starts_with(**p)) else {
            continue;
        };
        let after = stripped[prefix.len()..].trim_start();
        let sym: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if sym.len() < 3 {
            continue;
        }
        let clean_sig = stripped.trim_end_matches('{').trim();
        let bounded = clamp_utf8_len(clean_sig, 120);
        out.push((sym, bounded));
    }
    out
}

fn strip_line_number_prefix(line: &str) -> &str {
    let trimmed = line.trim_start();
    let digits_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_len > 0 {
        let rest = &trimmed[digits_len..];
        if let Some(after) = rest.strip_prefix(':').or_else(|| rest.strip_prefix('|')) {
            return after;
        }
    }
    trimmed
}

fn clamp_utf8_len(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = String::with_capacity(end + 3);
    out.push_str(&s[..end]);
    out.push_str("...");
    out
}

fn extract_identifier_tokens(content: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = content.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if i - start >= 4 {
                out.push(content[start..i].to_owned());
            }
        } else {
            i += 1;
        }
    }
    out
}

fn iter_inline_backtick_spans(text: &str) -> Vec<&str> {
    let mut spans = Vec::new();
    let mut in_fence = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        let mut rest = line;
        while let Some(start) = rest.find('`') {
            let after_open = &rest[start + 1..];
            let Some(end) = after_open.find('`') else {
                break;
            };
            spans.push(&after_open[..end]);
            rest = &after_open[end + 1..];
        }
    }
    spans
}

fn is_auditable_code_identifier(tok: &str) -> bool {
    if tok.len() < 5 || !tok.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return false;
    }
    let first = tok.as_bytes()[0];
    if !first.is_ascii_alphabetic() && first != b'_' {
        return false;
    }
    let has_underscore = tok.contains('_');
    let all_upper_or_digit = tok
        .bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    let all_lower_or_digit = tok
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');

    // SCREAMING_SNAKE_CASE constants or snake_case functions/fields.
    if has_underscore && (all_upper_or_digit || all_lower_or_digit) {
        return !matches!(tok, "snake_case" | "true_belief" | "soft_pass");
    }

    // PascalCase types (at least 2 uppercase chars and at least 1 lowercase char).
    let upper_count = tok.bytes().filter(|b| b.is_ascii_uppercase()).count();
    let lower_count = tok.bytes().filter(|b| b.is_ascii_lowercase()).count();
    first.is_ascii_uppercase()
        && upper_count >= 2
        && lower_count >= 1
        && !matches!(tok, "GitHub" | "OpenAI" | "DeepSeek" | "Fireworks")
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_kernel::epistemic::{ObligationId, mint_oracle_warrant};
    use hexcore_ports::blackboard::OracleKind;

    fn anchor(path_byte: u8, digest_byte: u8) -> DigestAnchor {
        DigestAnchor {
            repo_hash: 1,
            path_hash: [path_byte; 32],
            pre_image: [digest_byte; 32],
        }
    }

    #[test]
    fn digest_invalidation_cascades_to_derived_facts() {
        let mut bb = EpistemicBlackboard::new();
        let f1 = bb
            .ingest_observed(
                String::from("fn_a"),
                RelationKind::Calls,
                String::from("fn_b"),
                anchor(0xAA, 0x01),
            )
            .unwrap();
        let f2 = bb
            .ingest_observed(
                String::from("fn_b"),
                RelationKind::Calls,
                String::from("fn_c"),
                anchor(0xBB, 0x01),
            )
            .unwrap();
        let derived_count = bb.derive_fixpoint().unwrap();
        assert_eq!(derived_count, 1);
        // Quiescent second call drains in O(1) with 0 new edges.
        assert_eq!(bb.derive_fixpoint().unwrap(), 0);

        let f3 = FactId(3);
        assert_eq!(bb.status_of(f3), Some(EpistemicStatus::Derived));

        // Unchanged digest does not invalidate.
        assert_eq!(
            bb.invalidate_by_digest(1, [0xAA; 32], [0x01; 32]).unwrap(),
            0
        );
        assert_eq!(bb.status_of(f1), Some(EpistemicStatus::Observed));
        assert_eq!(bb.status_of(f3), Some(EpistemicStatus::Derived));

        // Mutated digest invalidates f1 AND cascades to Derived f3, leaving f2 Observed.
        let count = bb.invalidate_by_digest(1, [0xAA; 32], [0x02; 32]).unwrap();
        assert_eq!(count, 2);
        assert_eq!(bb.status_of(f1), Some(EpistemicStatus::Invalidated));
        assert_eq!(bb.status_of(f2), Some(EpistemicStatus::Observed));
        assert_eq!(bb.status_of(f3), Some(EpistemicStatus::Invalidated));
    }

    #[test]
    fn zone3_excludes_conjectured_and_invalidated_and_promotes_verified_only_with_warrant() {
        let mut bb = EpistemicBlackboard::new();
        let conj = bb
            .record_conjecture(
                String::from("guess_fn"),
                RelationKind::Calls,
                String::from("hallucinated_fn"),
            )
            .unwrap();
        let obs = bb
            .ingest_observed(
                String::from("real_fn"),
                RelationKind::Defines,
                String::from("src/lib.rs"),
                anchor(0x10, 0x01),
            )
            .unwrap();
        let cex = bb
            .record_counterexample(
                String::from("step.rs"),
                CounterexampleWitness::bounded(
                    OracleKind::Compiler,
                    String::from("E0308"),
                    Some(String::from("src/step.rs")),
                    Some((10, 10)),
                    "mismatched types",
                    Some(ObligationId(1)),
                    true,
                ),
            )
            .unwrap();

        let warrant = mint_oracle_warrant(0, 1, true).unwrap();
        bb.promote_verified(obs, warrant).unwrap();

        let slice = bb.project_zone3_slice(1_024);
        assert!(slice.contains("[VERIFIED] real_fn defines src/lib.rs"));
        assert!(slice.contains("[OBSERVED] step.rs contradicts E0308:mismatched types"));
        assert!(!slice.contains("guess_fn"));
        assert!(!slice.contains("hallucinated_fn"));
        assert_eq!(bb.status_of(conj), Some(EpistemicStatus::Conjectured));
        assert_eq!(bb.status_of(cex), Some(EpistemicStatus::Observed));
    }

    #[test]
    fn extracts_declarations_and_audits_grounded_vs_fabricated_symbols() {
        let mut bb = EpistemicBlackboard::new();
        let src = "\
  10: pub const MAX_INTERNAL_TICKS_PER_INGEST: u32 = 1_024;
  11: pub fn mint_oracle_warrant(exit_code: i32) -> Result<OracleWarrantProof, EpistemicError> {
  12:     Ok(OracleWarrantProof { _private: () })
  13: }";
        let added = bb
            .ingest_observed_code(
                "crates/hexcore-kernel/src/epistemic.rs",
                src,
                anchor(0x33, 0x01),
            )
            .unwrap();
        assert_eq!(added, 2);

        let slice = bb.project_zone3_slice(1_024);
        assert!(slice.contains("MAX_INTERNAL_TICKS_PER_INGEST: u32 = 1_024;"));
        assert!(slice.contains("pub fn mint_oracle_warrant"));

        let report = "\
Verified `OracleWarrantProof`, `MAX_INTERNAL_TICKS_PER_INGEST`, and `mint_oracle_warrant`.
Fabricated `MAX_QUIESCE_STEPS`, `warrant_score`, and `ECONSTRINT_MISMATCH`.
```rust
// Code fences are skipped: `fake_in_fence`
```";
        let audit = bb.audit_report_symbols(report);
        assert_eq!(
            audit.verified_symbols,
            vec![
                "OracleWarrantProof",
                "MAX_INTERNAL_TICKS_PER_INGEST",
                "mint_oracle_warrant",
            ]
        );
        assert_eq!(
            audit.ungrounded_symbols,
            vec!["MAX_QUIESCE_STEPS", "warrant_score", "ECONSTRINT_MISMATCH",]
        );

        // Digest invalidation clears extracted Defines facts cleanly.
        let invalidated = bb.invalidate_by_digest(1, [0x33; 32], [0x99; 32]).unwrap();
        assert_eq!(invalidated, 2);
        assert!(bb.project_zone3_slice(1_024).is_empty());
    }

    #[test]
    fn coverage_coalesces_ranges_reports_unread_gaps_and_invalidates_on_digest_change() {
        let mut bb = EpistemicBlackboard::new();
        let path = "crates/hexcore-kernel/src/epistemic.rs";
        let anc1 = anchor(0x55, 0x01);

        let r_head = ObservedLineRange::new(1, 120).unwrap();
        assert!(
            !bb.record_read_coverage(path, anc1, r_head, 191)
                .expect("initial read")
        );
        // Subrange under identical pre_image triggers dedup.
        assert!(
            bb.record_read_coverage(path, anc1, ObservedLineRange::new(1, 120).unwrap(), 191)
                .expect("dup read")
        );
        assert!(
            bb.record_read_coverage(path, anc1, ObservedLineRange::new(10, 80).unwrap(), 191)
                .expect("subrange dup")
        );

        let slice_partial = bb.project_zone3_slice(1_024);
        assert!(slice_partial.contains("[COVERAGE] crates/hexcore-kernel/src/epistemic.rs lines 1..=120/191 (unread: 121..=191)"));

        // Reading remaining lines coalesces to COMPLETE.
        let r_tail = ObservedLineRange::new(121, 191).unwrap();
        assert!(
            !bb.record_read_coverage(path, anc1, r_tail, 191)
                .expect("tail read")
        );
        let slice_complete = bb.project_zone3_slice(1_024);
        assert!(slice_complete.contains(
            "[COVERAGE] crates/hexcore-kernel/src/epistemic.rs lines 1..=191/191 (COMPLETE)"
        ));

        // Also ingest a Defines fact and confirm whole-file digest change invalidates both facts and coverage.
        bb.ingest_observed(
            String::from(path),
            RelationKind::Defines,
            String::from("pub fn mint_oracle_warrant"),
            anc1,
        )
        .unwrap();
        let invalidated = bb.invalidate_by_digest(1, [0x55; 32], [0x02; 32]).unwrap();
        assert_eq!(invalidated, 1);
        assert!(bb.format_file_coverage(1, [0x55; 32]).is_none());
        assert!(bb.project_zone3_slice(1_024).is_empty());

        // Reading after mutation is NOT deduplicated.
        let anc2 = anchor(0x55, 0x02);
        assert!(
            !bb.record_read_coverage(path, anc2, r_head, 195)
                .expect("post-mutation read")
        );
        assert_eq!(
            bb.format_file_coverage(1, [0x55; 32]),
            Some((String::from("1..=120/195"), String::from("121..=195")))
        );
    }

    #[test]
    fn invalidated_facts_can_be_reingested_and_reclaimed_at_capacity() {
        let mut bb = EpistemicBlackboard::new();
        let src = "pub fn stable_helper() -> bool { true }";
        assert_eq!(
            bb.ingest_observed_code("src/lib.rs", src, anchor(0x77, 0x01))
                .unwrap(),
            1
        );
        assert_eq!(
            bb.invalidate_by_digest(1, [0x77; 32], [0x02; 32]).unwrap(),
            1
        );

        // Unchanged declaration inside a modified file must re-ingest cleanly under new digest.
        assert_eq!(
            bb.ingest_observed_code("src/lib.rs", src, anchor(0x77, 0x02))
                .unwrap(),
            1
        );
        assert!(bb.project_zone3_slice(512).contains("stable_helper"));

        // Fill blackboard to MAX_BLACKBOARD_FACTS with invalidated entries and verify reclamation.
        let mut cap_bb = EpistemicBlackboard::new();
        for i in 0..MAX_BLACKBOARD_FACTS {
            cap_bb
                .ingest_observed(
                    format!("s_{i}"),
                    RelationKind::Defines,
                    String::from("item"),
                    anchor(0x88, 0x01),
                )
                .unwrap();
        }
        assert_eq!(
            cap_bb
                .invalidate_by_digest(1, [0x88; 32], [0x02; 32])
                .unwrap(),
            MAX_BLACKBOARD_FACTS as u32
        );
        let fresh = cap_bb
            .ingest_observed(
                String::from("live_fn"),
                RelationKind::Defines,
                String::from("live_sig"),
                anchor(0x88, 0x02),
            )
            .expect("tombstone slot reclaimed without CapacityExceeded");
        assert_eq!(cap_bb.status_of(fresh), Some(EpistemicStatus::Observed));
        assert_eq!(cap_bb.len(), MAX_BLACKBOARD_FACTS);
    }
}
