#![forbid(unsafe_code)]

//! Single-file pure-Rust persistent multi-tiered agentic memory store (`PersistentMemoryStore`).
//!
//! Co-locates four memory tiers inside one crash-safe append-only WAL file with zero C/FFI
//! dependencies (`< 15 MiB` active RAM on edge hosts like `g15-01`):
//! 1. **Episodic tier:** bounded FIFO ring of time-ordered event records (`EpisodicRecord`).
//! 2. **Bi-temporal relational graph tier:** typed `(subject, predicate, object)` triples with
//!    `[valid_from, valid_to)` intervals so superseded claims close cleanly without history loss.
//! 3. **Lexical BM25 tier:** deterministic inverted term-frequency index unindexed on eviction.
//! 4. **Vector tier:** deterministic `256`-dim quantized signed projection (`[i8; 256]`, `256 B`/entry)
//!    scored in pure integer `Q0.16` fixed-point arithmetic (`u128::isqrt`).
//!
//! Separates the fast **Write loop** (`append_episodic`, `stage_triple` via buffered `sync_data`)
//! from the bounded **Manage consolidation loop** (`run_manage_consolidation`: dedup, contradiction
//! closure, time-decay pruning of stale `Conjectured` staging rows, and atomic WAL compaction).
//!
//! Time complexity:
//! - Write (`append_episodic` / `stage_triple`): `O(|text| * log V)` with `O(1)` ring eviction.
//! - Hybrid recall (`query_hybrid`): `O(Q * P + |Cand| * 256 + K log K)`.
//! - Manage consolidation (`run_manage_consolidation`): `O(T log T + E)`.
//!
//! Space complexity: `O(E + T)` strictly bounded by `MAX_EPISODIC_RECORDS` and `MAX_TRIPLES`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hexcore_kernel::epistemic::EpistemicStatus;
use hexcore_kernel::json::{Json, push_json_escaped};
use hexcore_ports::verification::sha256_bytes;

/// Fixed quantized embedding dimension (`256 B` per record).
pub const VECTOR_DIM: usize = 256;
/// Hard cap on retained episodic records in active memory.
pub const MAX_EPISODIC_RECORDS: usize = 8_192;
/// Hard cap on retained bi-temporal triples in active memory.
pub const MAX_TRIPLES: usize = 16_384;

/// Immutable episodic event persisted in the WAL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodicRecord {
    pub seq: u64,
    pub session_id: String,
    pub epoch: u64,
    pub role: String,
    pub content: String,
    pub content_digest: [u8; 32],
    pub status: EpistemicStatus,
}

/// Bi-temporal subject-predicate-object fact with epistemic status and provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BiTemporalTriple {
    pub id: u64,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub valid_from: u64,
    pub valid_to: Option<u64>,
    pub status: EpistemicStatus,
    pub confidence_q16: u16,
    pub source_seq: u64,
}

/// Ranked recall hit returned by [`PersistentMemoryStore::query_hybrid`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecallHit {
    pub doc_id: u64,
    pub is_triple: bool,
    pub score_q16: u16,
    pub status: EpistemicStatus,
    pub summary: String,
}

/// Summary metrics emitted by [`PersistentMemoryStore::run_manage_consolidation`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ManageConsolidationReport {
    pub deduplicated_triples: usize,
    pub contradictions_closed: usize,
    pub decayed_conjectures_pruned: usize,
    pub wal_compacted_records: usize,
}

/// Errors emitted by [`PersistentMemoryStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryStoreError {
    Io(String),
    CorruptWalLine { line: usize, detail: String },
}

impl std::fmt::Display for MemoryStoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "memory store I/O error: {msg}"),
            Self::CorruptWalLine { line, detail } => {
                write!(f, "corrupt WAL record at line {line}: {detail}")
            }
        }
    }
}

/// Deterministic `256`-dim signed feature-hashing projection (`O(|text|)` time, `256 B` output).
#[must_use]
pub fn project_text_vector_256(text: &str) -> [i8; VECTOR_DIM] {
    let mut acc = [0i32; VECTOR_DIM];
    for tok in tokenize_terms(text) {
        let digest = sha256_bytes(tok.as_bytes());
        for chunk in 0..8 {
            let idx = (digest[chunk * 4] as usize) % VECTOR_DIM;
            let sign = if (digest[chunk * 4 + 1] & 1) == 0 {
                1
            } else {
                -1
            };
            acc[idx] = acc[idx].saturating_add(sign * 16);
        }
    }
    let max_abs = acc
        .iter()
        .map(|v| v.saturating_abs())
        .max()
        .unwrap_or(1)
        .max(1);
    let mut out = [0i8; VECTOR_DIM];
    for (slot, val) in out.iter_mut().zip(acc.iter()) {
        let scaled = (*val * 127) / max_abs;
        *slot = scaled.clamp(-127, 127) as i8;
    }
    out
}

/// Fixed-point cosine similarity in `Q0.16` (`0..=65_535`, pure integer `u128::isqrt`, `O(256)`).
#[must_use]
pub fn cosine_q16(a: &[i8; VECTOR_DIM], b: &[i8; VECTOR_DIM]) -> u16 {
    let mut dot = 0i64;
    let mut na = 0u64;
    let mut nb = 0u64;
    for i in 0..VECTOR_DIM {
        let av = i64::from(a[i]);
        let bv = i64::from(b[i]);
        dot += av * bv;
        na += (av * av) as u64;
        nb += (bv * bv) as u64;
    }
    if dot <= 0 || na == 0 || nb == 0 {
        return 0;
    }
    let denom = (u128::from(na) * u128::from(nb)).isqrt().max(1);
    let scaled = ((dot as u128) * 65_535) / denom;
    scaled.min(65_535) as u16
}

/// Deterministic integer `log2(num / den)` in `Q16` for `num >= den >= 1` (`O(1)`).
#[must_use]
fn log2_ratio_q16(num: u64, den: u64) -> u32 {
    if num <= den || den == 0 {
        return 0;
    }
    let ratio_q16 = ((u128::from(num) << 16) / u128::from(den)) as u64;
    let k = ratio_q16.ilog2().saturating_sub(16);
    let mantissa_q16 = ((ratio_q16 >> k).saturating_sub(65_536)) as u32;
    (k << 16).saturating_add(mantissa_q16)
}

fn tokenize_terms(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 2 {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 {
        out.push(cur);
    }
    out
}

fn status_from_code(code: u8) -> EpistemicStatus {
    match code {
        0 => EpistemicStatus::Conjectured,
        1 => EpistemicStatus::Observed,
        2 => EpistemicStatus::Derived,
        3 => EpistemicStatus::Verified,
        _ => EpistemicStatus::Invalidated,
    }
}

#[derive(Debug, Clone)]
pub(crate) struct MemoryInMemorySnapshot {
    next_seq: u64,
    next_triple_id: u64,
    episodic: VecDeque<EpisodicRecord>,
    triples: BTreeMap<u64, BiTemporalTriple>,
}

/// Single-file persistent multi-tiered memory store with separate Write and Manage loops.
#[derive(Debug, Clone)]
pub struct PersistentMemoryStore {
    wal_path: Option<PathBuf>,
    wal_writer: Option<Arc<Mutex<BufWriter<File>>>>,
    next_seq: u64,
    next_triple_id: u64,
    episodic: VecDeque<EpisodicRecord>,
    triples: BTreeMap<u64, BiTemporalTriple>,
    /// Inverted BM25 index: term -> (doc_id, tf). Episodic IDs use `seq`; triples use `1<<63 | id`.
    postings: BTreeMap<String, BTreeMap<u64, u16>>,
    doc_lens: BTreeMap<u64, u32>,
    total_indexed_terms: u64,
    vectors: BTreeMap<u64, [i8; VECTOR_DIM]>,
}

const TRIPLE_DOC_FLAG: u64 = 1u64 << 63;

impl Default for PersistentMemoryStore {
    fn default() -> Self {
        Self::in_memory()
    }
}

impl PersistentMemoryStore {
    /// Creates an ephemeral in-memory store (useful for offline unit tests, `O(1)`).
    #[must_use]
    pub fn in_memory() -> Self {
        Self {
            wal_path: None,
            wal_writer: None,
            next_seq: 1,
            next_triple_id: 1,
            episodic: VecDeque::new(),
            triples: BTreeMap::new(),
            postings: BTreeMap::new(),
            doc_lens: BTreeMap::new(),
            total_indexed_terms: 0,
            vectors: BTreeMap::new(),
        }
    }

    /// Opens or creates a WAL-backed [`PersistentMemoryStore`] at `path`, replaying all
    /// committed records deterministically (`O(N * |record|)`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, MemoryStoreError> {
        let path_buf = path.as_ref().to_path_buf();
        let mut store = Self::in_memory();
        store.wal_path = Some(path_buf.clone());

        if !path_buf.exists() {
            if let Some(parent) = path_buf.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| MemoryStoreError::Io(e.to_string()))?;
            }
            store.reopen_wal_writer()?;
            return Ok(store);
        }

        let file = File::open(&path_buf).map_err(|e| MemoryStoreError::Io(e.to_string()))?;
        let reader = BufReader::new(file);
        for (idx, line_res) in reader.lines().enumerate() {
            let line_no = idx + 1;
            let line = line_res.map_err(|e| MemoryStoreError::Io(e.to_string()))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let parsed = Json::parse(trimmed).map_err(|e| MemoryStoreError::CorruptWalLine {
                line: line_no,
                detail: e,
            })?;
            let kind = parsed.field("kind").and_then(Json::as_str).ok_or_else(|| {
                MemoryStoreError::CorruptWalLine {
                    line: line_no,
                    detail: String::from("missing `kind`"),
                }
            })?;
            match kind {
                "episodic" => {
                    let seq = parsed
                        .field("seq")
                        .and_then(Json::as_u64)
                        .unwrap_or(store.next_seq);
                    let session_id = parsed
                        .field("session_id")
                        .and_then(Json::as_str)
                        .unwrap_or("default")
                        .to_owned();
                    let epoch = parsed.field("epoch").and_then(Json::as_u64).unwrap_or(0);
                    let role = parsed
                        .field("role")
                        .and_then(Json::as_str)
                        .unwrap_or("user")
                        .to_owned();
                    let content = parsed
                        .field("content")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let status = status_from_code(
                        parsed.field("status").and_then(Json::as_u64).unwrap_or(1) as u8,
                    );
                    let rec = EpisodicRecord {
                        seq,
                        session_id,
                        epoch,
                        role,
                        content_digest: sha256_bytes(content.as_bytes()),
                        content,
                        status,
                    };
                    store.next_seq = store.next_seq.max(seq.saturating_add(1));
                    if store.episodic.len() >= MAX_EPISODIC_RECORDS
                        && let Some(evicted) = store.episodic.pop_front()
                    {
                        store.unindex_doc(evicted.seq, &evicted.content);
                    }
                    if rec.status != EpistemicStatus::Invalidated {
                        store.index_episodic(&rec);
                    }
                    store.episodic.push_back(rec);
                }
                "triple" => {
                    let id = parsed
                        .field("id")
                        .and_then(Json::as_u64)
                        .unwrap_or(store.next_triple_id);
                    let subject = parsed
                        .field("subject")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let predicate = parsed
                        .field("predicate")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let object = parsed
                        .field("object")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let valid_from = parsed
                        .field("valid_from")
                        .and_then(Json::as_u64)
                        .unwrap_or(0);
                    let valid_to = parsed.field("valid_to").and_then(Json::as_u64);
                    let status = status_from_code(
                        parsed.field("status").and_then(Json::as_u64).unwrap_or(0) as u8,
                    );
                    let confidence_q16 = parsed
                        .field("confidence_q16")
                        .and_then(Json::as_u64)
                        .unwrap_or(32_768) as u16;
                    let source_seq = parsed
                        .field("source_seq")
                        .and_then(Json::as_u64)
                        .unwrap_or(0);
                    let triple = BiTemporalTriple {
                        id,
                        subject,
                        predicate,
                        object,
                        valid_from,
                        valid_to,
                        status,
                        confidence_q16,
                        source_seq,
                    };
                    store.next_triple_id = store.next_triple_id.max(id.saturating_add(1));
                    if store.triples.len() >= MAX_TRIPLES
                        && !store.triples.contains_key(&id)
                        && let Some((_, evicted)) = store.triples.pop_first()
                    {
                        store.unindex_triple(&evicted);
                    }
                    if let Some(prev) = store.triples.remove(&id) {
                        store.unindex_triple(&prev);
                    }
                    if triple.valid_to.is_none() && triple.status != EpistemicStatus::Invalidated {
                        store.index_triple(&triple);
                    }
                    store.triples.insert(id, triple);
                }
                other => {
                    return Err(MemoryStoreError::CorruptWalLine {
                        line: line_no,
                        detail: format!("unknown record kind `{other}`"),
                    });
                }
            }
        }
        store.reopen_wal_writer()?;
        Ok(store)
    }

    pub(crate) fn snapshot_in_memory(&self) -> MemoryInMemorySnapshot {
        MemoryInMemorySnapshot {
            next_seq: self.next_seq,
            next_triple_id: self.next_triple_id,
            episodic: self.episodic.clone(),
            triples: self.triples.clone(),
        }
    }

    pub(crate) fn restore_in_memory(&mut self, snap: MemoryInMemorySnapshot) {
        self.next_seq = snap.next_seq;
        self.next_triple_id = snap.next_triple_id;
        self.episodic = snap.episodic;
        self.triples = snap.triples;
        self.rebuild_indexes();
    }

    fn reopen_wal_writer(&mut self) -> Result<(), MemoryStoreError> {
        let Some(ref path) = self.wal_path else {
            self.wal_writer = None;
            return Ok(());
        };
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| MemoryStoreError::Io(e.to_string()))?;
        self.wal_writer = Some(Arc::new(Mutex::new(BufWriter::new(file))));
        Ok(())
    }

    /// **Write Loop:** Appends an immutable episodic record to memory and the WAL (`O(|content| * log V)`).
    pub fn append_episodic(
        &mut self,
        session_id: impl Into<String>,
        epoch: u64,
        role: impl Into<String>,
        content: impl Into<String>,
        status: EpistemicStatus,
    ) -> Result<u64, MemoryStoreError> {
        let content_str = content.into();
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let rec = EpisodicRecord {
            seq,
            session_id: session_id.into(),
            epoch,
            role: role.into(),
            content_digest: sha256_bytes(content_str.as_bytes()),
            content: content_str,
            status,
        };
        self.append_wal_line(&encode_episodic_json(&rec))?;
        if self.episodic.len() >= MAX_EPISODIC_RECORDS
            && let Some(evicted) = self.episodic.pop_front()
        {
            self.unindex_doc(evicted.seq, &evicted.content);
        }
        if rec.status != EpistemicStatus::Invalidated {
            self.index_episodic(&rec);
        }
        self.episodic.push_back(rec);
        Ok(seq)
    }

    /// **Write Loop:** Stages a bi-temporal triple in the WAL (`O((|s|+|p|+|o|) * log V)`).
    #[allow(clippy::too_many_arguments)]
    pub fn stage_triple(
        &mut self,
        subject: impl Into<String>,
        predicate: impl Into<String>,
        object: impl Into<String>,
        valid_from: u64,
        status: EpistemicStatus,
        confidence_q16: u16,
        source_seq: u64,
    ) -> Result<u64, MemoryStoreError> {
        let id = self.next_triple_id;
        self.next_triple_id = self.next_triple_id.saturating_add(1);
        let triple = BiTemporalTriple {
            id,
            subject: subject.into(),
            predicate: predicate.into(),
            object: object.into(),
            valid_from,
            valid_to: None,
            status,
            confidence_q16,
            source_seq,
        };
        self.append_wal_line(&encode_triple_json(&triple))?;
        if self.triples.len() >= MAX_TRIPLES
            && let Some((_, evicted)) = self.triples.pop_first()
        {
            self.unindex_triple(&evicted);
        }
        if triple.status != EpistemicStatus::Invalidated {
            self.index_triple(&triple);
        }
        self.triples.insert(id, triple);
        Ok(id)
    }

    pub(crate) fn consolidate_in_memory(
        &mut self,
        now_epoch: u64,
        conjecture_ttl_epochs: u64,
    ) -> ManageConsolidationReport {
        let mut report = ManageConsolidationReport::default();

        // 1. Deduplicate exact active (subject, predicate, object, status) triples (keep newest).
        let mut seen_exact: BTreeMap<(String, String, String, u8), u64> = BTreeMap::new();
        let mut dup_ids = Vec::new();
        for (&id, t) in &self.triples {
            if t.valid_to.is_some() {
                continue;
            }
            let key = (
                t.subject.clone(),
                t.predicate.clone(),
                t.object.clone(),
                t.status.code(),
            );
            if let Some(prev_id) = seen_exact.insert(key, id) {
                dup_ids.push(prev_id);
            }
        }
        for id in dup_ids {
            self.triples.remove(&id);
            report.deduplicated_triples += 1;
        }

        // 2. Resolve contradictions: for each (subject, predicate) with multiple active grounded objects,
        //    close older triples by setting `valid_to = Some(now_epoch)` while retaining newest truth.
        let mut latest_by_sp: BTreeMap<(String, String), (u64, u64)> = BTreeMap::new();
        for (&id, t) in &self.triples {
            if t.valid_to.is_some() || !t.status.is_grounded() {
                continue;
            }
            let key = (t.subject.clone(), t.predicate.clone());
            let replace = match latest_by_sp.get(&key) {
                None => true,
                Some(&(prev_vf, prev_id)) => (t.valid_from, id) > (prev_vf, prev_id),
            };
            if replace {
                latest_by_sp.insert(key, (t.valid_from, id));
            }
        }
        for (&id, t) in &mut self.triples {
            if t.valid_to.is_some() || !t.status.is_grounded() {
                continue;
            }
            let key = (t.subject.clone(), t.predicate.clone());
            if let Some(&(_, winner_id)) = latest_by_sp.get(&key)
                && id != winner_id
            {
                t.valid_to = Some(now_epoch);
                report.contradictions_closed += 1;
            }
        }

        // 3. Apply time-decay pruning to stale unverified `Conjectured` staging triples.
        let mut expired_conjectures = Vec::new();
        for (&id, t) in &self.triples {
            if t.status == EpistemicStatus::Conjectured
                && now_epoch.saturating_sub(t.valid_from) >= conjecture_ttl_epochs
            {
                expired_conjectures.push(id);
            }
        }
        for id in expired_conjectures {
            self.triples.remove(&id);
            report.decayed_conjectures_pruned += 1;
        }

        // 4. Rebuild active lexical + vector indexes.
        self.rebuild_indexes();
        report
    }

    /// **Manage Loop:** Deduplicates identical active triples, closes temporal contradictions
    /// (`(subject, predicate)` superseded by a newer grounded object), prunes decayed stale
    /// `Conjectured` staging triples, and atomically compacts the WAL file (`O(T log T + E)`).
    pub fn run_manage_consolidation(
        &mut self,
        now_epoch: u64,
        conjecture_ttl_epochs: u64,
    ) -> Result<ManageConsolidationReport, MemoryStoreError> {
        let mut report = self.consolidate_in_memory(now_epoch, conjecture_ttl_epochs);
        report.wal_compacted_records = self.compact_wal_atomic()?;
        Ok(report)
    }

    /// Hybrid BM25 + 256-dim candidate-filtered integer `Q16` recall (`O(Q * P + |Cand| * 256 + K log K)`).
    #[must_use]
    pub fn query_hybrid(&self, query: &str, top_k: usize, grounded_only: bool) -> Vec<RecallHit> {
        if top_k == 0 || self.doc_lens.is_empty() {
            return Vec::new();
        }
        let q_terms: BTreeSet<String> = tokenize_terms(query).into_iter().collect();
        let q_vec = project_text_vector_256(query);
        let n_docs = self.doc_lens.len() as u64;
        let total_tokens = u128::from(self.total_indexed_terms.max(n_docs).max(1));

        let mut bm25_scores: BTreeMap<u64, u64> = BTreeMap::new();
        for term in &q_terms {
            if let Some(posting) = self.postings.get(term) {
                let df = posting.len() as u64;
                let idf_q16 = u128::from(log2_ratio_q16(2 * n_docs + 2, 2 * df + 1).max(1));
                for (&doc_id, &tf) in posting {
                    let dl = u128::from(*self.doc_lens.get(&doc_id).unwrap_or(&1));
                    let tf_u = u128::from(tf);
                    let num = idf_q16 * 22 * tf_u * total_tokens;
                    let den = ((10 * tf_u + 3) * total_tokens + 9 * dl * u128::from(n_docs)).max(1);
                    let score = (num / den) as u64;
                    let slot = bm25_scores.entry(doc_id).or_insert(0);
                    *slot = slot.saturating_add(score);
                }
            }
        }
        let max_bm25 = bm25_scores.values().copied().max().unwrap_or(1).max(1);

        let mut candidates: Vec<RecallHit> = Vec::new();
        let score_doc = |doc_id: u64, bm25_raw: u64| -> u16 {
            let bm25_q16 =
                ((u128::from(bm25_raw) * 65_535) / u128::from(max_bm25)).min(65_535) as u32;
            let vec_q16 = self
                .vectors
                .get(&doc_id)
                .map_or(0u32, |v| u32::from(cosine_q16(&q_vec, v)));
            ((55 * bm25_q16 + 45 * vec_q16) / 100).min(65_535) as u16
        };

        if !bm25_scores.is_empty() {
            let ep_base = self.episodic.front().map_or(0, |r| r.seq);
            for (&doc_id, &bm25_raw) in &bm25_scores {
                if (doc_id & TRIPLE_DOC_FLAG) != 0 {
                    let id = doc_id & !TRIPLE_DOC_FLAG;
                    if let Some(t) = self.triples.get(&id)
                        && t.valid_to.is_none()
                        && (!grounded_only || t.status.is_grounded())
                    {
                        let score_q16 = score_doc(doc_id, bm25_raw);
                        if score_q16 > 0 {
                            candidates.push(RecallHit {
                                doc_id,
                                is_triple: true,
                                score_q16,
                                status: t.status,
                                summary: format!(
                                    "{} --[{}]--> {}",
                                    t.subject, t.predicate, t.object
                                ),
                            });
                        }
                    }
                } else if let Some(rec) = (doc_id >= ep_base)
                    .then(|| self.episodic.get((doc_id - ep_base) as usize))
                    .flatten()
                    .filter(|r| r.seq == doc_id)
                    .or_else(|| {
                        self.episodic
                            .binary_search_by_key(&doc_id, |r| r.seq)
                            .ok()
                            .and_then(|idx| self.episodic.get(idx))
                    })
                    && (!grounded_only || rec.status.is_grounded())
                {
                    let score_q16 = score_doc(doc_id, bm25_raw);
                    if score_q16 > 0 {
                        candidates.push(RecallHit {
                            doc_id,
                            is_triple: false,
                            score_q16,
                            status: rec.status,
                            summary: format!("[{}] {}", rec.role, rec.content),
                        });
                    }
                }
            }
        }

        candidates.sort_by(|a, b| {
            b.score_q16
                .cmp(&a.score_q16)
                .then_with(|| b.is_triple.cmp(&a.is_triple))
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        candidates.truncate(top_k);
        candidates
    }

    /// Returns all currently active (`valid_to.is_none()`) grounded triples (`O(T)`).
    #[must_use]
    pub fn active_grounded_triples(&self) -> Vec<&BiTemporalTriple> {
        self.triples
            .values()
            .filter(|t| t.valid_to.is_none() && t.status.is_grounded())
            .collect()
    }

    /// Returns the bounded episodic ring buffer (`O(1)`).
    #[must_use]
    pub const fn episodic_records(&self) -> &VecDeque<EpisodicRecord> {
        &self.episodic
    }

    fn index_doc(&mut self, doc_id: u64, text: &str) {
        let terms = tokenize_terms(text);
        let len = terms.len().max(1) as u32;
        if let Some(prev) = self.doc_lens.insert(doc_id, len) {
            self.total_indexed_terms = self.total_indexed_terms.saturating_sub(u64::from(prev));
        }
        self.total_indexed_terms = self.total_indexed_terms.saturating_add(u64::from(len));
        for term in terms {
            let entry = self
                .postings
                .entry(term)
                .or_default()
                .entry(doc_id)
                .or_insert(0);
            *entry = entry.saturating_add(1);
        }
        self.vectors.insert(doc_id, project_text_vector_256(text));
    }

    fn unindex_doc(&mut self, doc_id: u64, text: &str) {
        if let Some(prev) = self.doc_lens.remove(&doc_id) {
            self.total_indexed_terms = self.total_indexed_terms.saturating_sub(u64::from(prev));
        }
        self.vectors.remove(&doc_id);
        for term in tokenize_terms(text) {
            let remove_term = if let Some(posting) = self.postings.get_mut(&term) {
                posting.remove(&doc_id);
                posting.is_empty()
            } else {
                false
            };
            if remove_term {
                self.postings.remove(&term);
            }
        }
    }

    fn index_episodic(&mut self, rec: &EpisodicRecord) {
        self.index_doc(rec.seq, &rec.content);
    }

    fn index_triple(&mut self, triple: &BiTemporalTriple) {
        let text = format!("{} {} {}", triple.subject, triple.predicate, triple.object);
        self.index_doc(TRIPLE_DOC_FLAG | triple.id, &text);
    }

    fn unindex_triple(&mut self, triple: &BiTemporalTriple) {
        let text = format!("{} {} {}", triple.subject, triple.predicate, triple.object);
        self.unindex_doc(TRIPLE_DOC_FLAG | triple.id, &text);
    }

    fn rebuild_indexes(&mut self) {
        self.postings.clear();
        self.doc_lens.clear();
        self.total_indexed_terms = 0;
        self.vectors.clear();
        let eps: Vec<EpisodicRecord> = self.episodic.iter().cloned().collect();
        for rec in &eps {
            if rec.status != EpistemicStatus::Invalidated {
                self.index_episodic(rec);
            }
        }
        let trips: Vec<BiTemporalTriple> = self.triples.values().cloned().collect();
        for t in &trips {
            if t.valid_to.is_none() && t.status != EpistemicStatus::Invalidated {
                self.index_triple(t);
            }
        }
    }

    fn append_wal_line(&mut self, line: &str) -> Result<(), MemoryStoreError> {
        if self.wal_path.is_none() {
            return Ok(());
        }
        if self.wal_writer.is_none() {
            self.reopen_wal_writer()?;
        }
        let Some(ref writer_arc) = self.wal_writer else {
            return Ok(());
        };
        let mut guard = writer_arc
            .lock()
            .map_err(|_| MemoryStoreError::Io(String::from("WAL writer mutex poisoned")))?;
        writeln!(guard, "{line}").map_err(|e| MemoryStoreError::Io(e.to_string()))?;
        guard
            .flush()
            .map_err(|e| MemoryStoreError::Io(e.to_string()))?;
        guard
            .get_ref()
            .sync_data()
            .map_err(|e| MemoryStoreError::Io(e.to_string()))
    }

    pub(crate) fn compact_wal_atomic(&mut self) -> Result<usize, MemoryStoreError> {
        let count = self.episodic.len() + self.triples.len();
        let Some(ref path) = self.wal_path else {
            return Ok(count);
        };
        let tmp_path = path.with_extension("wal.tmp");
        {
            let file = File::create(&tmp_path).map_err(|e| MemoryStoreError::Io(e.to_string()))?;
            let mut writer = BufWriter::new(file);
            for rec in &self.episodic {
                writeln!(writer, "{}", encode_episodic_json(rec))
                    .map_err(|e| MemoryStoreError::Io(e.to_string()))?;
            }
            for t in self.triples.values() {
                writeln!(writer, "{}", encode_triple_json(t))
                    .map_err(|e| MemoryStoreError::Io(e.to_string()))?;
            }
            writer
                .flush()
                .map_err(|e| MemoryStoreError::Io(e.to_string()))?;
            writer
                .get_ref()
                .sync_all()
                .map_err(|e| MemoryStoreError::Io(e.to_string()))?;
        }
        fs::rename(&tmp_path, path).map_err(|e| MemoryStoreError::Io(e.to_string()))?;
        self.reopen_wal_writer()?;
        Ok(count)
    }
}

fn encode_episodic_json(rec: &EpisodicRecord) -> String {
    let mut out = String::with_capacity(rec.content.len() + 128);
    out.push_str(r#"{"kind":"episodic","seq":"#);
    out.push_str(&rec.seq.to_string());
    out.push_str(r#","session_id":"#);
    push_json_escaped(&mut out, &rec.session_id);
    out.push_str(r#","epoch":"#);
    out.push_str(&rec.epoch.to_string());
    out.push_str(r#","role":"#);
    push_json_escaped(&mut out, &rec.role);
    out.push_str(r#","status":"#);
    out.push_str(&rec.status.code().to_string());
    out.push_str(r#","content":"#);
    push_json_escaped(&mut out, &rec.content);
    out.push('}');
    out
}

fn encode_triple_json(t: &BiTemporalTriple) -> String {
    let mut out = String::with_capacity(t.subject.len() + t.predicate.len() + t.object.len() + 160);
    out.push_str(r#"{"kind":"triple","id":"#);
    out.push_str(&t.id.to_string());
    out.push_str(r#","subject":"#);
    push_json_escaped(&mut out, &t.subject);
    out.push_str(r#","predicate":"#);
    push_json_escaped(&mut out, &t.predicate);
    out.push_str(r#","object":"#);
    push_json_escaped(&mut out, &t.object);
    out.push_str(r#","valid_from":"#);
    out.push_str(&t.valid_from.to_string());
    if let Some(vt) = t.valid_to {
        out.push_str(r#","valid_to":"#);
        out.push_str(&vt.to_string());
    }
    out.push_str(r#","status":"#);
    out.push_str(&t.status.code().to_string());
    out.push_str(r#","confidence_q16":"#);
    out.push_str(&t.confidence_q16.to_string());
    out.push_str(r#","source_seq":"#);
    out.push_str(&t.source_seq.to_string());
    out.push('}');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wal_persists_across_restart_resolves_contradictions_and_prunes_stale_conjectures() {
        let dir =
            std::env::temp_dir().join(format!("hexcore-mem-store-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let wal = dir.join("memory.wal");

        {
            let mut store = PersistentMemoryStore::open(&wal).unwrap();
            let s1 = store
                .append_episodic(
                    "qc-1",
                    1,
                    "assistant",
                    "Superposition uses complex amplitudes whose squared magnitudes sum to one.",
                    EpistemicStatus::Observed,
                )
                .unwrap();
            store
                .stage_triple(
                    "qubit",
                    "uses",
                    "classical probability",
                    1,
                    EpistemicStatus::Observed,
                    50_000,
                    s1,
                )
                .unwrap();
            store
                .stage_triple(
                    "qubit",
                    "uses",
                    "complex amplitudes",
                    2,
                    EpistemicStatus::Verified,
                    65_000,
                    s1,
                )
                .unwrap();
            store
                .stage_triple(
                    "entanglement",
                    "allows",
                    "ftl signaling",
                    1,
                    EpistemicStatus::Conjectured,
                    10_000,
                    s1,
                )
                .unwrap();

            let report = store.run_manage_consolidation(10, 5).unwrap();
            assert_eq!(report.contradictions_closed, 1);
            assert_eq!(report.decayed_conjectures_pruned, 1);
        }

        // Reload fresh from WAL on disk and verify grounded hybrid recall.
        let reloaded = PersistentMemoryStore::open(&wal).unwrap();
        let active = reloaded.active_grounded_triples();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].object, "complex amplitudes");

        let hits = reloaded.query_hybrid("complex amplitudes qubit", 3, true);
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|h| h.status.is_grounded()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ring_eviction_unindexes_postings_and_vectors_without_memory_leak() {
        let mut store = PersistentMemoryStore::in_memory();
        let sentinel_seq = store
            .append_episodic(
                "s",
                0,
                "user",
                "uniquefirsttoken alpha",
                EpistemicStatus::Observed,
            )
            .unwrap();
        assert!(store.vectors.contains_key(&sentinel_seq));
        assert!(store.postings.contains_key("uniquefirsttoken"));

        for i in 0..MAX_EPISODIC_RECORDS {
            store
                .append_episodic(
                    "s",
                    1,
                    "user",
                    format!("fillerrecord {i}"),
                    EpistemicStatus::Observed,
                )
                .unwrap();
        }

        assert_eq!(store.episodic_records().len(), MAX_EPISODIC_RECORDS);
        assert_eq!(store.vectors.len(), MAX_EPISODIC_RECORDS);
        assert_eq!(store.doc_lens.len(), MAX_EPISODIC_RECORDS);
        assert!(!store.vectors.contains_key(&sentinel_seq));
        assert!(!store.postings.contains_key("uniquefirsttoken"));
        assert!(store.query_hybrid("uniquefirsttoken", 5, true).is_empty());
    }

    #[test]
    fn query_hybrid_recalls_non_contiguous_episodic_seq_from_wal() {
        let dir =
            std::env::temp_dir().join(format!("hexcore-mem-gap-seq-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let wal = dir.join("memory.wal");
        fs::write(
            &wal,
            concat!(
                r#"{"kind":"episodic","seq":1,"session_id":"s","epoch":1,"role":"user","status":1,"content":"initial baseline note"}"#,
                "\n",
                r#"{"kind":"episodic","seq":10,"session_id":"s","epoch":2,"role":"assistant","status":1,"content":"noncontiguous gapped sentinel payload"}"#,
                "\n"
            ),
        )
        .unwrap();

        let store = PersistentMemoryStore::open(&wal).unwrap();
        let hits = store.query_hybrid("noncontiguous gapped sentinel", 3, true);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, 10);
        assert!(hits[0].summary.contains("noncontiguous gapped sentinel"));
        let _ = fs::remove_dir_all(&dir);
    }
}
