#![forbid(unsafe_code)]

//! Single-file pure-Rust persistent multi-tiered agentic memory store (`PersistentMemoryStore`).
//!
//! Co-locates four memory tiers inside one crash-safe append-only WAL file with zero C/FFI
//! dependencies (`< 15 MiB` active RAM on edge hosts like `g15-01`):
//! 1. **Episodic tier:** immutable time-ordered event log (`EpisodicRecord`).
//! 2. **Bi-temporal relational graph tier:** typed `(subject, predicate, object)` triples with
//!    `[valid_from, valid_to)` intervals so superseded claims close cleanly without history loss.
//! 3. **Lexical BM25 tier:** deterministic inverted term-frequency index.
//! 4. **Vector tier:** deterministic `256`-dim quantized signed projection (`[i8; 256]`, `256 B`/entry)
//!    pre-filtered by `EpistemicStatus::is_grounded()` and `valid_to.is_none()`.
//!
//! Separates the fast **Write loop** (`append_episodic`, `stage_triple`) from the bounded
//! **Manage consolidation loop** (`run_manage_consolidation`: dedup, contradiction closure,
//! time-decay pruning of stale `Conjectured` staging rows, and atomic WAL compaction).
//!
//! Time complexity:
//! - Write (`append_episodic` / `stage_triple`): `O(|text| + log N)`.
//! - Hybrid recall (`query_hybrid`): `O(Q * P + V * 256 + K log K)`.
//! - Manage consolidation (`run_manage_consolidation`): `O(T log T + E)`.
//!
//! Space complexity: `O(E + T + V * 256)` bounded by `MAX_EPISODIC_RECORDS` and `MAX_TRIPLES`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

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

/// Fixed-point cosine similarity in `Q0.16` (`0..=65_535`, clamping negative similarity to `0`, `O(256)`).
#[must_use]
pub fn cosine_q16(a: &[i8; VECTOR_DIM], b: &[i8; VECTOR_DIM]) -> u16 {
    let mut dot = 0i64;
    let mut na = 0i64;
    let mut nb = 0i64;
    for i in 0..VECTOR_DIM {
        let av = i64::from(a[i]);
        let bv = i64::from(b[i]);
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    if dot <= 0 || na == 0 || nb == 0 {
        return 0;
    }
    let denom = ((na as f64).sqrt() * (nb as f64).sqrt()).max(1.0);
    let sim = ((dot as f64) / denom).clamp(0.0, 1.0);
    (sim * 65_535.0) as u16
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

/// Single-file persistent multi-tiered memory store with separate Write and Manage loops.
#[derive(Debug, Clone)]
pub struct PersistentMemoryStore {
    wal_path: Option<PathBuf>,
    next_seq: u64,
    next_triple_id: u64,
    episodic: Vec<EpisodicRecord>,
    triples: BTreeMap<u64, BiTemporalTriple>,
    /// Inverted BM25 index: term -> (doc_id, tf). Episodic IDs use `seq`; triples use `1<<63 | id`.
    postings: BTreeMap<String, BTreeMap<u64, u16>>,
    doc_lens: BTreeMap<u64, u32>,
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
            next_seq: 1,
            next_triple_id: 1,
            episodic: Vec::new(),
            triples: BTreeMap::new(),
            postings: BTreeMap::new(),
            doc_lens: BTreeMap::new(),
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
                    store.index_episodic(&rec);
                    store.episodic.push(rec);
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
                    store.index_triple(&triple);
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
        Ok(store)
    }

    /// **Write Loop:** Appends an immutable episodic record to memory and the WAL (`O(|content| + log N)`).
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
        self.index_episodic(&rec);
        if self.episodic.len() >= MAX_EPISODIC_RECORDS {
            self.episodic.remove(0);
        }
        self.episodic.push(rec);
        Ok(seq)
    }

    /// **Write Loop:** Stages a bi-temporal triple in the WAL (`O(|s|+|p|+|o| + log T)`).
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
        self.index_triple(&triple);
        if self.triples.len() >= MAX_TRIPLES
            && let Some((&oldest_id, _)) = self.triples.first_key_value()
        {
            self.triples.remove(&oldest_id);
        }
        self.triples.insert(id, triple);
        Ok(id)
    }

    /// **Manage Loop:** Deduplicates identical active triples, closes temporal contradictions
    /// (`(subject, predicate)` superseded by a newer grounded object), prunes decayed stale
    /// `Conjectured` staging triples, and atomically compacts the WAL file (`O(T log T + E)`).
    pub fn run_manage_consolidation(
        &mut self,
        now_epoch: u64,
        conjecture_ttl_epochs: u64,
    ) -> Result<ManageConsolidationReport, MemoryStoreError> {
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

        // 4. Rebuild lexical + vector indexes and compact WAL atomically.
        self.rebuild_indexes();
        report.wal_compacted_records = self.compact_wal_atomic()?;
        Ok(report)
    }

    /// Hybrid BM25 + 256-dim pre-filtered vector recall (`O(Q * P + V * 256 + K log K)`).
    #[must_use]
    pub fn query_hybrid(&self, query: &str, top_k: usize, grounded_only: bool) -> Vec<RecallHit> {
        if top_k == 0 {
            return Vec::new();
        }
        let q_terms: BTreeSet<String> = tokenize_terms(query).into_iter().collect();
        let q_vec = project_text_vector_256(query);
        let total_docs = self.doc_lens.len().max(1) as f64;
        let avg_len = (self.doc_lens.values().map(|&l| u64::from(l)).sum::<u64>() as f64
            / total_docs)
            .max(1.0);

        let mut bm25_scores: BTreeMap<u64, f64> = BTreeMap::new();
        for term in &q_terms {
            if let Some(posting) = self.postings.get(term) {
                let df = posting.len() as f64;
                let idf = ((total_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.0);
                for (&doc_id, &tf) in posting {
                    let dl = f64::from(*self.doc_lens.get(&doc_id).unwrap_or(&1));
                    let tf_f = f64::from(tf);
                    let score = idf * (tf_f * 2.2) / (tf_f + 1.2 * (0.25 + 0.75 * dl / avg_len));
                    *bm25_scores.entry(doc_id).or_insert(0.0) += score;
                }
            }
        }
        let max_bm25 = bm25_scores
            .values()
            .copied()
            .fold(0.0f64, f64::max)
            .max(1e-6);

        let mut candidates: Vec<RecallHit> = Vec::new();

        // Score active bi-temporal triples.
        for (&id, t) in &self.triples {
            if t.valid_to.is_some() || (grounded_only && !t.status.is_grounded()) {
                continue;
            }
            let doc_id = TRIPLE_DOC_FLAG | id;
            let bm25_norm = bm25_scores.get(&doc_id).copied().unwrap_or(0.0) / max_bm25;
            let vec_norm = self
                .vectors
                .get(&doc_id)
                .map_or(0.0, |v| f64::from(cosine_q16(&q_vec, v)) / 65_535.0);
            let fused = (0.55 * bm25_norm + 0.45 * vec_norm).clamp(0.0, 1.0);
            let score_q16 = (fused * 65_535.0) as u16;
            if score_q16 > 0 {
                candidates.push(RecallHit {
                    doc_id,
                    is_triple: true,
                    score_q16,
                    status: t.status,
                    summary: format!("{} --[{}]--> {}", t.subject, t.predicate, t.object),
                });
            }
        }

        // Score episodic records.
        for rec in &self.episodic {
            if grounded_only && !rec.status.is_grounded() {
                continue;
            }
            let doc_id = rec.seq;
            let bm25_norm = bm25_scores.get(&doc_id).copied().unwrap_or(0.0) / max_bm25;
            let vec_norm = self
                .vectors
                .get(&doc_id)
                .map_or(0.0, |v| f64::from(cosine_q16(&q_vec, v)) / 65_535.0);
            let fused = (0.55 * bm25_norm + 0.45 * vec_norm).clamp(0.0, 1.0);
            let score_q16 = (fused * 65_535.0) as u16;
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

    /// Returns all episodic records (`O(1)`).
    #[must_use]
    pub fn episodic_records(&self) -> &[EpisodicRecord] {
        &self.episodic
    }

    fn index_episodic(&mut self, rec: &EpisodicRecord) {
        let doc_id = rec.seq;
        let terms = tokenize_terms(&rec.content);
        self.doc_lens.insert(doc_id, terms.len().max(1) as u32);
        for term in terms {
            let entry = self
                .postings
                .entry(term)
                .or_default()
                .entry(doc_id)
                .or_insert(0);
            *entry = entry.saturating_add(1);
        }
        self.vectors
            .insert(doc_id, project_text_vector_256(&rec.content));
    }

    fn index_triple(&mut self, triple: &BiTemporalTriple) {
        let doc_id = TRIPLE_DOC_FLAG | triple.id;
        let text = format!("{} {} {}", triple.subject, triple.predicate, triple.object);
        let terms = tokenize_terms(&text);
        self.doc_lens.insert(doc_id, terms.len().max(1) as u32);
        for term in terms {
            let entry = self
                .postings
                .entry(term)
                .or_default()
                .entry(doc_id)
                .or_insert(0);
            *entry = entry.saturating_add(1);
        }
        self.vectors.insert(doc_id, project_text_vector_256(&text));
    }

    fn rebuild_indexes(&mut self) {
        self.postings.clear();
        self.doc_lens.clear();
        self.vectors.clear();
        let eps = self.episodic.clone();
        for rec in &eps {
            self.index_episodic(rec);
        }
        let trips: Vec<BiTemporalTriple> = self.triples.values().cloned().collect();
        for t in &trips {
            self.index_triple(t);
        }
    }

    fn append_wal_line(&self, line: &str) -> Result<(), MemoryStoreError> {
        let Some(ref path) = self.wal_path else {
            return Ok(());
        };
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| MemoryStoreError::Io(e.to_string()))?;
        writeln!(file, "{line}").map_err(|e| MemoryStoreError::Io(e.to_string()))?;
        file.flush()
            .map_err(|e| MemoryStoreError::Io(e.to_string()))
    }

    fn compact_wal_atomic(&self) -> Result<usize, MemoryStoreError> {
        let count = self.episodic.len() + self.triples.len();
        let Some(ref path) = self.wal_path else {
            return Ok(count);
        };
        let tmp_path = path.with_extension("wal.tmp");
        {
            let mut file =
                File::create(&tmp_path).map_err(|e| MemoryStoreError::Io(e.to_string()))?;
            for rec in &self.episodic {
                writeln!(file, "{}", encode_episodic_json(rec))
                    .map_err(|e| MemoryStoreError::Io(e.to_string()))?;
            }
            for t in self.triples.values() {
                writeln!(file, "{}", encode_triple_json(t))
                    .map_err(|e| MemoryStoreError::Io(e.to_string()))?;
            }
            file.sync_all()
                .map_err(|e| MemoryStoreError::Io(e.to_string()))?;
        }
        fs::rename(&tmp_path, path).map_err(|e| MemoryStoreError::Io(e.to_string()))?;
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
}
