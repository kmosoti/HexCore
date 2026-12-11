#![forbid(unsafe_code)]

//! Substrate C — Wake–Sleep Dual-Timescale Hybrid World Model (`WakeSleepWorldModel`).
//!
//! Combines:
//! - **Wake path:** Substrate A (`HypothesisWorldModel`, exact symbolic rules) + Substrate B
//!   (`FastWeightWorldModel`, online MIRAS/YAAD latent head) + `PersistentMemoryStore`
//!   (single-file WAL episodic log + bi-temporal graph + BM25 + 256-dim vector index).
//! - **Sleep path (`run_sleep_consolidation`):** Verifier-gated consolidation that:
//!   1. Runs in-memory `PersistentMemoryStore` consolidation (dedup, temporal contradiction
//!      closure, stale `Conjectured` pruning).
//!   2. Distills ONLY grounded (`Observed` / `Verified`, `valid_to.is_none()`) traces into a
//!      rank-`r` (`r = 8`) low-rank slow-weight adapter `DeltaW = B * A` (`4 KiB`) and merges
//!      it into Substrate B's slow baseline.
//!   3. Emits a deterministic SFT/LoRA JSONL distillation trace (ready for offline GPU/Colab
//!      LoRA training) strictly excluding `Conjectured` entries.
//!   4. Evaluates held-out [`GroundedCanary`] probes across active substrates BEFORE touching
//!      the on-disk WAL, rolling back symbolic, fast-weight, and memory state atomically on regression.
//!
//! Time complexity: Wake `O(L * K log T + D^2)`; Sleep `O(T log T + E + r * D^2)`.
//! Space complexity: `O(N + L * K * T + D^2 * C)` (`0 B` GPU VRAM overhead online).

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;

use hexcore_kernel::epistemic::{
    EpistemicGainWarrant, EpistemicOutcome, EpistemicStatus, HypothesisId, LocusClass, LocusId,
    PredictionEnvelope, WorldModelDigest,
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
    CausalRuleHypothesis, HypothesisWorldModel, LocusProbeSpec, MAX_CHECKPOINTS, WorldModelError,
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
    checkpoints: BTreeMap<WorldModelDigest, (WorldModelDigest, WorldModelDigest)>,
    checkpoint_order: VecDeque<WorldModelDigest>,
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
        let mut model = Self {
            symbolic,
            fast_weight,
            memory,
            checkpoints: BTreeMap::new(),
            checkpoint_order: VecDeque::new(),
            current_digest: WorldModelDigest([0u8; 32]),
        };
        model.save_composite_checkpoint();
        model
    }

    /// Opens a WAL-backed [`WakeSleepWorldModel`] restoring durable episodic/semantic memory (`O(N)`).
    pub fn open(wal_path: impl AsRef<Path>) -> Result<Self, MemoryStoreError> {
        let memory = PersistentMemoryStore::open(wal_path)?;
        let symbolic = HypothesisWorldModel::new();
        let fast_weight = FastWeightWorldModel::new();
        let mut model = Self {
            symbolic,
            fast_weight,
            memory,
            checkpoints: BTreeMap::new(),
            checkpoint_order: VecDeque::new(),
            current_digest: WorldModelDigest([0u8; 32]),
        };
        model.save_composite_checkpoint();
        Ok(model)
    }

    fn save_composite_checkpoint(&mut self) -> WorldModelDigest {
        let sym_dig = self.symbolic.current_digest();
        let fw_dig = self.fast_weight.current_digest();
        let combined = combine_digests(sym_dig, fw_dig);
        if !self.checkpoints.contains_key(&combined) {
            if self.checkpoint_order.len() >= MAX_CHECKPOINTS
                && let Some(oldest) = self.checkpoint_order.pop_front()
            {
                self.checkpoints.remove(&oldest);
            }
            self.checkpoint_order.push_back(combined);
            self.checkpoints.insert(combined, (sym_dig, fw_dig));
        }
        self.current_digest = combined;
        combined
    }

    /// Registers a causal locus across both Substrate A (symbolic) and Substrate B (fast-weight).
    pub fn register_locus(
        &mut self,
        spec: LocusProbeSpec,
        initial_hypotheses: Vec<CausalRuleHypothesis>,
    ) {
        self.fast_weight.register_locus(spec.clone());
        self.symbolic.register_locus(spec, initial_hypotheses);
        self.save_composite_checkpoint();
    }

    /// Records a ground observation into both symbolic and fast-weight locus trackers (`O(log L + K log T)`).
    pub fn record_locus_observation(
        &mut self,
        locus_id: LocusId,
        state_action_digest: [u8; 32],
        outcome: &EpistemicOutcome,
    ) -> (u16, LocusClass) {
        let _ = self
            .fast_weight
            .record_locus_observation(locus_id, state_action_digest, outcome);
        self.symbolic
            .record_locus_observation(locus_id, state_action_digest, outcome)
    }

    /// Returns the combined [`WorldModelDigest`] across symbolic + fast-weight state (`O(1)`).
    #[must_use]
    pub const fn current_digest(&self) -> WorldModelDigest {
        self.current_digest
    }

    /// Queries the persistent hybrid BM25 + 256-dim vector + bi-temporal graph store (`O(Q * P + |Cand| * 256)`).
    #[must_use]
    pub fn recall_grounded(&self, query: &str, top_k: usize) -> Vec<RecallHit> {
        self.memory.query_hybrid(query, top_k, true)
    }

    /// **Sleep Phase:** Runs verifier-gated Manage consolidation in memory, distills grounded active
    /// triples into a rank-8 low-rank slow-weight adapter (`DeltaW = B * A`), exports JSONL SFT/LoRA
    /// rows, checks held-out canaries across active substrates, and compacts the on-disk WAL strictly
    /// when zero canaries regress (`O(T log T + r * D^2)`).
    pub fn run_sleep_consolidation(
        &mut self,
        now_epoch: u64,
        conjecture_ttl_epochs: u64,
        canaries: &[GroundedCanary],
    ) -> Result<SleepConsolidationReport, MemoryStoreError> {
        let prior_sym = self.symbolic.current_digest();
        let prior_fw = self.fast_weight.current_digest();
        let prior_mem = self.memory.snapshot_in_memory();

        let mut manage_report = self
            .memory
            .consolidate_in_memory(now_epoch, conjecture_ttl_epochs);

        let active_grounded = self.memory.active_grounded_triples();
        let mut lora_jsonl_lines = Vec::with_capacity(active_grounded.len());

        // Accumulate outer-product covariance from grounded triples ONLY (zero Conjectured!).
        let mut target_delta = vec![0.0f32; LATENT_DIM * LATENT_DIM];
        let mut sleep_prototypes: Vec<([u8; 32], [f32; LATENT_DIM])> = Vec::new();
        let mut count = 0usize;
        for triple in &active_grounded {
            if !triple.status.is_grounded() {
                continue;
            }
            let prompt_text = format!("{} {}", triple.subject, triple.predicate);
            let x = digest_to_latent(sha256_bytes(prompt_text.as_bytes()));
            let obj_dig = sha256_bytes(triple.object.as_bytes());
            let y = digest_to_latent(obj_dig);
            sleep_prototypes.push((obj_dig, y));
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
            for (dig, proto) in sleep_prototypes {
                self.fast_weight.upsert_prototype(dig, proto);
            }
            let scale = 0.05 / (count as f32);
            for v in &mut target_delta {
                *v *= scale;
            }
            let low_rank_delta = factor_low_rank_delta(&target_delta, SLEEP_ADAPTER_RANK);
            let _ = self.fast_weight.merge_sleep_low_rank_delta(&low_rank_delta);
        }

        let canary_verdict = self.evaluate_canaries(canaries);
        let rolled_back = if !canary_verdict.is_ok() {
            self.symbolic
                .rollback(prior_sym)
                .map_err(|e| MemoryStoreError::Io(e.to_string()))?;
            self.fast_weight
                .rollback(prior_fw)
                .map_err(|e| MemoryStoreError::Io(e.to_string()))?;
            self.memory.restore_in_memory(prior_mem);
            self.current_digest = combine_digests(prior_sym, prior_fw);
            true
        } else {
            manage_report.wal_compacted_records = self.memory.compact_wal_atomic()?;
            self.save_composite_checkpoint();
            false
        };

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
        if pred.hypothesis_id == HypothesisId(0) {
            self.fast_weight.evaluate_observation(pred, obs)
        } else {
            self.symbolic.evaluate_observation(pred, obs)
        }
    }

    fn consolidate(
        &mut self,
        warrant: EpistemicGainWarrant,
        obs: &ObservationRef,
    ) -> Result<WorldModelDigest, Self::Err> {
        let prior_sym = self.symbolic.current_digest();
        let prior_fw = self.fast_weight.current_digest();
        let locus_id = warrant.locus_id();

        self.symbolic.consolidate_with_warrant_ref(&warrant, obs)?;
        if let Err(err) = self.fast_weight.consolidate_with_warrant_ref(&warrant, obs) {
            let _ = self.symbolic.rollback(prior_sym);
            return Err(err);
        }
        if let Err(err) = self.memory.append_episodic(
            "wake-world-model",
            0,
            "oracle",
            format!("locus:{} => {}", locus_id.0, obs.summary),
            obs.status,
        ) {
            let _ = self.symbolic.rollback(prior_sym);
            let _ = self.fast_weight.rollback(prior_fw);
            return Err(WorldModelError::MemoryStore(err));
        }

        Ok(self.save_composite_checkpoint())
    }

    fn evaluate_canaries(&self, canaries: &[GroundedCanary]) -> CanaryVerdict {
        let mut passed = 0usize;
        let mut failed = 0usize;
        let check_fw = !self.fast_weight.prototypes_is_empty();
        for c in canaries {
            let has_sym = self.symbolic.locus_state(c.locus_id).is_some();
            let sym_ok = !has_sym
                || self
                    .symbolic
                    .evaluate_canaries(std::slice::from_ref(c))
                    .is_ok();
            let fw_ok = !check_fw
                || self
                    .fast_weight
                    .evaluate_canaries(std::slice::from_ref(c))
                    .is_ok();
            if (has_sym || check_fw) && sym_ok && fw_ok {
                passed += 1;
            } else {
                failed += 1;
            }
        }
        CanaryVerdict { passed, failed }
    }

    fn rollback(&mut self, target: WorldModelDigest) -> Result<(), Self::Err> {
        let &(sym_target, fw_target) = self
            .checkpoints
            .get(&target)
            .ok_or(WorldModelError::UnknownCheckpoint(target))?;
        self.symbolic.rollback(sym_target)?;
        self.fast_weight.rollback(fw_target)?;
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

    #[test]
    fn wake_consolidate_updates_both_substrates_and_composite_rollback_verifies_digest() {
        use hexcore_kernel::epistemic::mint_epistemic_gain_warrant;
        use hexcore_kernel::lease::LeaseState;
        use hexcore_kernel::ledger::{
            EventId, EventVisibility, SessionEvent, SessionEventRecord, SessionLedger, WorkItemId,
            WorkerId,
        };

        let mut ws = WakeSleepWorldModel::in_memory();
        let sa = sha256_bytes(b"valve:open");
        let obs_ok = sha256_bytes(b"flow:steady");
        ws.register_locus(
            LocusProbeSpec {
                locus_id: LocusId(1),
                action_name: String::from("epistemic_probe"),
                args_json: String::from("{}"),
                state_action_digest: sa,
                est_tokens: 32,
            },
            vec![CausalRuleHypothesis::new(HypothesisId(1), LocusId(1), "h1")],
        );
        let baseline_digest = ws.current_digest();

        // Unknown digest must fail closed rather than silently succeeding.
        assert!(matches!(
            ws.rollback(WorldModelDigest([0xFF; 32])),
            Err(WorldModelError::UnknownCheckpoint(_))
        ));

        let mut lease = LeaseState::new(WorkItemId(9));
        let guard = lease.claim_lease(WorkerId(1), 0).unwrap();
        let mut ledger = SessionLedger::new(WorkItemId(9));
        ledger
            .append_with_proof(
                SessionEventRecord {
                    id: EventId(1),
                    parent_id: None,
                    seq: 0,
                    turn_id: None,
                    step_id: None,
                    composite_id: None,
                    visibility: EventVisibility::AuditOnly,
                    kind: SessionEvent::SessionHeader {
                        work_item_id: WorkItemId(9),
                        schema_version: 1,
                    },
                },
                guard.proof(),
            )
            .unwrap();

        let (_, env) = ws
            .next_epistemic_probe(CuriosityLease::new(4, 500, 1))
            .unwrap();
        let (_, sealed) = ledger
            .seal_prediction(None, None, &env, guard.proof())
            .unwrap();
        let obs = ObservationRef {
            locus_id: LocusId(1),
            state_action_digest: sa,
            observation_digest: obs_ok,
            summary: String::from("flow:steady"),
            status: EpistemicStatus::Observed,
        };
        let outcome = ws.evaluate_observation(&env, &obs);
        let (gain, class) = ws.record_locus_observation(LocusId(1), sa, &outcome);
        let warrant =
            mint_epistemic_gain_warrant(sealed, obs.status, &outcome, gain, class).unwrap();
        let post_wake = ws.consolidate(warrant, &obs).unwrap();

        assert_eq!(ws.fast_weight.total_updates(), 1);
        let canaries = [GroundedCanary {
            locus_id: LocusId(1),
            state_action_digest: sa,
            expected_observation_digest: obs_ok,
        }];
        assert!(ws.evaluate_canaries(&canaries).is_ok());

        ws.rollback(baseline_digest).unwrap();
        assert_eq!(ws.current_digest(), baseline_digest);
        assert!(ws.fast_weight.prototypes_is_empty());
        assert_ne!(post_wake, baseline_digest);
        guard.commit(&mut lease).unwrap();
    }
}
