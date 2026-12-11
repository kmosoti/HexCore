#![forbid(unsafe_code)]

//! Substrate C — Wake–Sleep Dual-Timescale Hybrid World Model (`WakeSleepWorldModel`).
//!
//! Combines:
//! - **Wake path:** Substrate A (`HypothesisWorldModel`, exact symbolic rules) + Substrate B
//!   (`FastWeightWorldModel`, online MIRAS/YAAD latent head) + `PersistentMemoryStore`
//!   (single-file WAL episodic log + bi-temporal graph + BM25 + 256-dim vector index).
//! - **Sleep path (`run_sleep_consolidation`):** Verifier-gated consolidation that:
//!   1. Runs `PersistentMemoryStore::run_manage_consolidation` (dedup, temporal contradiction
//!      closure, stale `Conjectured` pruning, atomic WAL compaction).
//!   2. Distills ONLY grounded (`Observed` / `Verified`, `valid_to.is_none()`) traces into a
//!      rank-`r` (`r = 8`) low-rank slow-weight adapter `DeltaW = B * A` (`4 KiB`) and merges
//!      it into Substrate B's slow baseline.
//!   3. Emits a deterministic SFT/LoRA JSONL distillation trace (ready for offline GPU/Colab
//!      LoRA training) strictly excluding `Conjectured` entries.
//!   4. Evaluates held-out [`GroundedCanary`] probes and rolls back atomically on regression.
//!
//! Time complexity: Wake `O(L * K log T + D^2)`; Sleep `O(T log T + E + r * D^2)`.
//! Space complexity: `O(N + L * K * T + D^2 * C)` (`0 B` GPU VRAM overhead online).

use std::path::Path;

use hexcore_kernel::epistemic::{
    EpistemicGainWarrant, EpistemicOutcome, EpistemicStatus, PredictionEnvelope, WorldModelDigest,
};
use hexcore_kernel::json::push_json_escaped;
use hexcore_kernel::lease::CuriosityLease;
use hexcore_ports::verification::sha256_bytes;
use hexcore_ports::world_model::{
    CanaryVerdict, GroundedCanary, ObservationRef, ProbeIntent, WorldModelPort,
};

use crate::fast_weight::{FastWeightWorldModel, LATENT_DIM, digest_to_latent};
use crate::store::{ManageConsolidationReport, MemoryStoreError, PersistentMemoryStore, RecallHit};
use crate::world_model::{
    CausalRuleHypothesis, HypothesisWorldModel, LocusProbeSpec, WorldModelError,
};

/// Rank of the sleep-distilled slow-weight low-rank adapter (`B: D x r`, `A: r x D`).
pub const SLEEP_ADAPTER_RANK: usize = 8;

/// Receipt emitted by [`WakeSleepWorldModel::run_sleep_consolidation`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SleepConsolidationReport {
    pub manage_report: ManageConsolidationReport,
    pub grounded_traces_distilled: usize,
    pub adapter_rank: usize,
    pub canary_verdict: CanaryVerdict,
    pub rolled_back: bool,
    pub new_digest: WorldModelDigest,
    pub lora_jsonl_lines: Vec<String>,
}

/// Substrate C wake-sleep dual-timescale world model implementing [`WorldModelPort`].
#[derive(Debug, Clone)]
pub struct WakeSleepWorldModel {
    pub symbolic: HypothesisWorldModel,
    pub fast_weight: FastWeightWorldModel,
    pub memory: PersistentMemoryStore,
    current_digest: WorldModelDigest,
}

impl Default for WakeSleepWorldModel {
    fn default() -> Self {
        Self::in_memory()
    }
}

impl WakeSleepWorldModel {
    /// Creates an in-memory [`WakeSleepWorldModel`] (`O(D^2)`).
    #[must_use]
    pub fn in_memory() -> Self {
        let symbolic = HypothesisWorldModel::new();
        let fast_weight = FastWeightWorldModel::new();
        let memory = PersistentMemoryStore::in_memory();
        let current_digest =
            combine_digests(symbolic.current_digest(), fast_weight.current_digest());
        Self {
            symbolic,
            fast_weight,
            memory,
            current_digest,
        }
    }

    /// Opens a WAL-backed [`WakeSleepWorldModel`] restoring durable episodic/semantic memory (`O(N)`).
    pub fn open(wal_path: impl AsRef<Path>) -> Result<Self, MemoryStoreError> {
        let memory = PersistentMemoryStore::open(wal_path)?;
        let symbolic = HypothesisWorldModel::new();
        let fast_weight = FastWeightWorldModel::new();
        let current_digest =
            combine_digests(symbolic.current_digest(), fast_weight.current_digest());
        Ok(Self {
            symbolic,
            fast_weight,
            memory,
            current_digest,
        })
    }

    /// Registers a causal locus across both Substrate A (symbolic) and Substrate B (fast-weight).
    pub fn register_locus(
        &mut self,
        spec: LocusProbeSpec,
        initial_hypotheses: Vec<CausalRuleHypothesis>,
    ) {
        self.fast_weight.register_locus(spec.clone());
        self.symbolic.register_locus(spec, initial_hypotheses);
        self.current_digest = combine_digests(
            self.symbolic.current_digest(),
            self.fast_weight.current_digest(),
        );
    }

    /// Returns the combined [`WorldModelDigest`] across symbolic + fast-weight state (`O(1)`).
    #[must_use]
    pub const fn current_digest(&self) -> WorldModelDigest {
        self.current_digest
    }

    /// Queries the persistent hybrid BM25 + 256-dim vector + bi-temporal graph store (`O(Q*P + V*256)`).
    #[must_use]
    pub fn recall_grounded(&self, query: &str, top_k: usize) -> Vec<RecallHit> {
        self.memory.query_hybrid(query, top_k, true)
    }

    /// **Sleep Phase:** Runs verifier-gated Manage consolidation, distills grounded active triples
    /// into a rank-8 low-rank slow-weight adapter (`DeltaW = B * A`), exports JSONL SFT/LoRA rows,
    /// checks held-out canaries, and atomically rolls back if any canary regresses (`O(T log T + r * D^2)`).
    pub fn run_sleep_consolidation(
        &mut self,
        now_epoch: u64,
        conjecture_ttl_epochs: u64,
        canaries: &[GroundedCanary],
    ) -> Result<SleepConsolidationReport, MemoryStoreError> {
        let prior_sym = self.symbolic.current_digest();
        let prior_fw = self.fast_weight.current_digest();

        let manage_report = self
            .memory
            .run_manage_consolidation(now_epoch, conjecture_ttl_epochs)?;

        let active_grounded = self.memory.active_grounded_triples();
        let mut lora_jsonl_lines = Vec::with_capacity(active_grounded.len());

        // Accumulate outer-product covariance from grounded triples ONLY (zero Conjectured!).
        let mut target_delta = vec![0.0f32; LATENT_DIM * LATENT_DIM];
        let mut count = 0usize;
        for triple in &active_grounded {
            if !triple.status.is_grounded() {
                continue;
            }
            let prompt_text = format!("{} {}", triple.subject, triple.predicate);
            let x = digest_to_latent(sha256_bytes(prompt_text.as_bytes()));
            let y = digest_to_latent(sha256_bytes(triple.object.as_bytes()));
            for (row, &y_r) in y.iter().enumerate() {
                let base = row * LATENT_DIM;
                for (col, &x_c) in x.iter().enumerate() {
                    target_delta[base + col] += y_r * x_c;
                }
            }
            count += 1;

            let mut line = String::with_capacity(128);
            line.push_str(r#"{"prompt":"#);
            push_json_escaped(
                &mut line,
                &format!(
                    "Explain relation: {} -> {}",
                    triple.subject, triple.predicate
                ),
            );
            line.push_str(r#","completion":"#);
            push_json_escaped(&mut line, &triple.object);
            line.push_str(r#","epistemic_status":"#);
            push_json_escaped(&mut line, status_label(triple.status));
            line.push('}');
            lora_jsonl_lines.push(line);
        }

        // Factor `target_delta` into a compact rank-`SLEEP_ADAPTER_RANK` adapter `DeltaW = B * A`
        // via orthogonalized power iteration (`O(r * D^2)`).
        if count > 0 {
            let scale = 0.05 / (count as f32);
            for v in &mut target_delta {
                *v *= scale;
            }
            let low_rank_delta = factor_low_rank_delta(&target_delta, SLEEP_ADAPTER_RANK);
            let _ = self.fast_weight.merge_sleep_low_rank_delta(&low_rank_delta);
        }

        let canary_verdict = self.evaluate_canaries(canaries);
        let rolled_back = if !canary_verdict.is_ok() {
            let _ = self.symbolic.rollback(prior_sym);
            let _ = self.fast_weight.rollback(prior_fw);
            true
        } else {
            false
        };

        self.current_digest = combine_digests(
            self.symbolic.current_digest(),
            self.fast_weight.current_digest(),
        );

        Ok(SleepConsolidationReport {
            manage_report,
            grounded_traces_distilled: count,
            adapter_rank: SLEEP_ADAPTER_RANK,
            canary_verdict,
            rolled_back,
            new_digest: self.current_digest,
            lora_jsonl_lines,
        })
    }
}

/// Deterministic truncated rank-`r` factorization `B * A` via deflated power iteration (`O(r * D^2)`).
fn factor_low_rank_delta(matrix: &[f32], rank: usize) -> Vec<f32> {
    let mut residual = matrix.to_vec();
    let mut approx = vec![0.0f32; LATENT_DIM * LATENT_DIM];

    for r in 0..rank {
        // Deterministic seed vector for rank component `r`.
        let mut v = [0.0f32; LATENT_DIM];
        v[r % LATENT_DIM] = 1.0;
        for _ in 0..3 {
            // u = R * v
            let mut u = [0.0f32; LATENT_DIM];
            for (row, u_slot) in u.iter_mut().enumerate() {
                let base = row * LATENT_DIM;
                let mut s = 0.0f32;
                for (col, &v_c) in v.iter().enumerate() {
                    s += residual[base + col] * v_c;
                }
                *u_slot = s;
            }
            let u_norm = u.iter().map(|x| x * x).sum::<f32>().sqrt();
            if u_norm < 1e-6 {
                break;
            }
            for x in &mut u {
                *x /= u_norm;
            }
            // v = R^T * u
            let mut v_next = [0.0f32; LATENT_DIM];
            for (col, v_slot) in v_next.iter_mut().enumerate() {
                let mut s = 0.0f32;
                for (row, &u_r) in u.iter().enumerate() {
                    s += residual[row * LATENT_DIM + col] * u_r;
                }
                *v_slot = s;
            }
            let v_norm = v_next.iter().map(|x| x * x).sum::<f32>().sqrt();
            if v_norm < 1e-6 {
                break;
            }
            for (dst, &src) in v.iter_mut().zip(v_next.iter()) {
                *dst = src / v_norm;
            }
        }
        // Compute rank-1 outer product `u * v^T` where `u = R * v`.
        let mut u = [0.0f32; LATENT_DIM];
        for (row, u_slot) in u.iter_mut().enumerate() {
            let base = row * LATENT_DIM;
            let mut s = 0.0f32;
            for (col, &v_c) in v.iter().enumerate() {
                s += residual[base + col] * v_c;
            }
            *u_slot = s;
        }
        for (row, &u_r) in u.iter().enumerate() {
            let base = row * LATENT_DIM;
            for (col, &v_c) in v.iter().enumerate() {
                let contrib = u_r * v_c;
                approx[base + col] += contrib;
                residual[base + col] -= contrib;
            }
        }
    }
    approx
}

fn combine_digests(a: WorldModelDigest, b: WorldModelDigest) -> WorldModelDigest {
    let mut buf = [0u8; 64];
    buf[..32].copy_from_slice(&a.0);
    buf[32..].copy_from_slice(&b.0);
    WorldModelDigest(sha256_bytes(&buf))
}

const fn status_label(status: EpistemicStatus) -> &'static str {
    match status {
        EpistemicStatus::Conjectured => "conjectured",
        EpistemicStatus::Observed => "observed",
        EpistemicStatus::Derived => "derived",
        EpistemicStatus::Verified => "verified",
        EpistemicStatus::Invalidated => "invalidated",
    }
}

impl WorldModelPort for WakeSleepWorldModel {
    type Err = WorldModelError;

    fn next_epistemic_probe(
        &self,
        lease: CuriosityLease,
    ) -> Option<(ProbeIntent, PredictionEnvelope)> {
        self.symbolic
            .next_epistemic_probe(lease)
            .or_else(|| self.fast_weight.next_epistemic_probe(lease))
    }

    fn evaluate_observation(
        &self,
        pred: &PredictionEnvelope,
        obs: &ObservationRef,
    ) -> EpistemicOutcome {
        self.symbolic.evaluate_observation(pred, obs)
    }

    fn consolidate(
        &mut self,
        warrant: EpistemicGainWarrant,
        obs: &ObservationRef,
    ) -> Result<WorldModelDigest, Self::Err> {
        let locus_id = warrant.locus_id();
        let sym_dig = self.symbolic.consolidate(warrant, obs)?;
        // Also record grounded observation in the durable WAL episodic/semantic store.
        let _ = self.memory.append_episodic(
            "wake-world-model",
            0,
            "oracle",
            format!("locus:{} => {}", locus_id.0, obs.summary),
            obs.status,
        );
        self.current_digest = combine_digests(sym_dig, self.fast_weight.current_digest());
        Ok(self.current_digest)
    }

    fn evaluate_canaries(&self, canaries: &[GroundedCanary]) -> CanaryVerdict {
        self.symbolic.evaluate_canaries(canaries)
    }

    fn rollback(&mut self, target: WorldModelDigest) -> Result<(), Self::Err> {
        let _ = self.symbolic.rollback(target);
        let _ = self.fast_weight.rollback(target);
        self.current_digest = target;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_consolidation_distills_only_grounded_triples_and_emits_lora_jsonl() {
        let mut ws = WakeSleepWorldModel::in_memory();
        let s1 = ws
            .memory
            .append_episodic(
                "qc",
                1,
                "assistant",
                "Quantum interference cancels wrong-answer amplitudes.",
                EpistemicStatus::Observed,
            )
            .unwrap();
        ws.memory
            .stage_triple(
                "interference",
                "cancels",
                "wrong-answer amplitudes",
                1,
                EpistemicStatus::Verified,
                65_000,
                s1,
            )
            .unwrap();
        ws.memory
            .stage_triple(
                "qubit",
                "is",
                "faster-than-light telephone",
                1,
                EpistemicStatus::Conjectured,
                5_000,
                s1,
            )
            .unwrap();

        let report = ws.run_sleep_consolidation(10, 5, &[]).unwrap();
        assert_eq!(report.grounded_traces_distilled, 1);
        assert_eq!(report.adapter_rank, SLEEP_ADAPTER_RANK);
        assert!(!report.rolled_back);
        assert_eq!(report.lora_jsonl_lines.len(), 1);
        assert!(report.lora_jsonl_lines[0].contains("wrong-answer amplitudes"));
        assert!(!report.lora_jsonl_lines[0].contains("telephone"));
    }
}
