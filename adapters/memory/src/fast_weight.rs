#![forbid(unsafe_code)]

//! Substrate B — MIRAS/YAAD Fast-Weight Latent Predictor (`FastWeightWorldModel`).
//!
//! Implements a compact, pure-Rust neural latent transition head
//! `f_phi(z_sa) = normalize(W * z_sa + b)` (`D = 64`, `4,160` parameters, `~33 KiB` base RAM,
//! `0 B` GPU VRAM) behind [`WorldModelPort`]:
//! - **YAAD Huber gradient clipping (`delta = 0.5`) on `T_{z} S^{D-1}`:** projects clipped
//!   chordal residuals onto the unit-sphere tangent plane so single noisy observations cannot
//!   overwrite prior latent associations or cause radial norm drift.
//! - **MEMORA retention-gated momentum (`beta = 0.85`, `eta = 0.35`, `lambda = 0.02`):**
//!   bounds catastrophic forgetting across sequential updates.
//! - **Plasticity quarantine & rollback:** updates strictly require a kernel
//!   [`EpistemicGainWarrant`]; every consolidated checkpoint snapshots weights, slow baseline,
//!   and bounded prototypes (`MAX_PROTOTYPES = 1_024`) anchored to a SHA-256
//!   [`WorldModelDigest`] and reverts atomically if held-out canaries regress.
//!
//! Time complexity: `O(D^2 + P * D)` per forward/readout step (`D = 64`, `P <= 1_024`).
//! Space complexity: `O(D^2 * C + P_max * D * C)` bounded by `MAX_FAST_WEIGHT_CHECKPOINTS = 32`
//! and `MAX_PROTOTYPES = 1_024`.

use std::collections::{BTreeMap, VecDeque};

use hexcore_kernel::epistemic::{
    EpistemicGainWarrant, EpistemicOutcome, HypothesisId, LocusClass, LocusEpistemicState, LocusId,
    PredictionEnvelope, ProbeId, Q16_ONE, WorldModelDigest,
};
use hexcore_kernel::lease::CuriosityLease;
use hexcore_ports::verification::sha256_bytes;
use hexcore_ports::world_model::{
    CanaryVerdict, ExperimentTier, GroundedCanary, ObservationRef, ProbeIntent, WorldModelPort,
};

use crate::world_model::{LocusProbeSpec, WorldModelError};

/// Latent predictor dimension (`D = 64`, `4,096` matrix weights + `64` bias).
pub const LATENT_DIM: usize = 64;
/// Maximum rollback snapshots retained by [`FastWeightWorldModel`].
pub const MAX_FAST_WEIGHT_CHECKPOINTS: usize = 32;
/// Hard cap on stored observation prototypes (`1,024 * 288 B ≈ 288 KiB` worst-case).
pub const MAX_PROTOTYPES: usize = 1_024;

const HUBER_DELTA: f32 = 0.5;
const MOMENTUM_BETA: f32 = 0.85;
const LEARNING_RATE: f32 = 0.35;
const RETENTION_DECAY: f32 = 0.02;
const MIN_PREACT_NORM: f32 = 0.25;

/// Deterministic unit-sphere Rademacher projection `psi: [u8; 32] -> R^64` (`O(D)`).
#[must_use]
pub fn digest_to_latent(digest: [u8; 32]) -> [f32; LATENT_DIM] {
    let mut out = [0.0f32; LATENT_DIM];
    let mut norm_sq = 0.0f32;
    let expanded_a = sha256_bytes(&digest);
    let mut tagged = [0u8; 33];
    tagged[..32].copy_from_slice(&digest);
    tagged[32] = 0x5A;
    let expanded_b = sha256_bytes(&tagged);

    for i in 0..32 {
        let va = (f32::from(expanded_a[i]) - 127.5) / 127.5;
        let vb = (f32::from(expanded_b[i]) - 127.5) / 127.5;
        out[i] = va;
        out[32 + i] = vb;
        norm_sq += va * va + vb * vb;
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-6);
    for v in &mut out {
        *v *= inv;
    }
    out
}

fn dot_latent(a: &[f32; LATENT_DIM], b: &[f32; LATENT_DIM]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..LATENT_DIM {
        s += a[i] * b[i];
    }
    s
}

fn normalize_latent(mut v: [f32; LATENT_DIM]) -> [f32; LATENT_DIM] {
    let norm = dot_latent(&v, &v).sqrt();
    if norm > 1e-6 {
        let inv = 1.0 / norm;
        for x in &mut v {
            *x *= inv;
        }
    }
    v
}

#[derive(Debug, Clone)]
struct FastWeightSnapshot {
    weights: Vec<f32>,
    bias: [f32; LATENT_DIM],
    momentum: Vec<f32>,
    slow_baseline: Vec<f32>,
    prototypes: BTreeMap<[u8; 32], [f32; LATENT_DIM]>,
    prototype_order: VecDeque<[u8; 32]>,
    loci: BTreeMap<LocusId, LocusEpistemicState>,
}

/// Substrate B fast-weight latent transition model (`~33 KiB` base RAM, `0 B` GPU VRAM).
#[derive(Debug, Clone)]
pub struct FastWeightWorldModel {
    /// Row-major `LATENT_DIM x LATENT_DIM` fast-weight transition matrix `W`.
    weights: Vec<f32>,
    /// Output bias vector `b`.
    bias: [f32; LATENT_DIM],
    /// Row-major momentum accumulator `M`.
    momentum: Vec<f32>,
    /// Optional slow-weight rank-`r` baseline matrix merged during Sleep consolidation (Substrate C).
    slow_baseline: Vec<f32>,
    /// Bounded grounded observation prototypes (`obs_digest -> latent vector`) for readout.
    prototypes: BTreeMap<[u8; 32], [f32; LATENT_DIM]>,
    prototype_order: VecDeque<[u8; 32]>,
    loci: BTreeMap<LocusId, LocusEpistemicState>,
    probe_specs: BTreeMap<LocusId, LocusProbeSpec>,
    checkpoints: BTreeMap<WorldModelDigest, FastWeightSnapshot>,
    checkpoint_order: VecDeque<WorldModelDigest>,
    current_digest: WorldModelDigest,
    next_probe_id: u64,
    total_updates: u64,
}

impl Default for FastWeightWorldModel {
    fn default() -> Self {
        Self::new()
    }
}

impl FastWeightWorldModel {
    /// Initializes an identity-seeded [`FastWeightWorldModel`] (`O(D^2)`).
    #[must_use]
    pub fn new() -> Self {
        let mut weights = vec![0.0f32; LATENT_DIM * LATENT_DIM];
        for i in 0..LATENT_DIM {
            weights[i * LATENT_DIM + i] = 0.5;
        }
        let slow_baseline = weights.clone();
        let mut model = Self {
            weights,
            bias: [0.0f32; LATENT_DIM],
            momentum: vec![0.0f32; LATENT_DIM * LATENT_DIM],
            slow_baseline,
            prototypes: BTreeMap::new(),
            prototype_order: VecDeque::new(),
            loci: BTreeMap::new(),
            probe_specs: BTreeMap::new(),
            checkpoints: BTreeMap::new(),
            checkpoint_order: VecDeque::new(),
            current_digest: WorldModelDigest([0u8; 32]),
            next_probe_id: 1,
            total_updates: 0,
        };
        model.current_digest = model.compute_digest();
        model.save_checkpoint(model.current_digest);
        model
    }

    /// Registers a causal locus for fast-weight prediction (`O(log L)`).
    pub fn register_locus(&mut self, spec: LocusProbeSpec) {
        self.loci.entry(spec.locus_id).or_default();
        self.probe_specs.insert(spec.locus_id, spec);
        if let Some(snap) = self.checkpoints.get_mut(&self.current_digest) {
            snap.loci = self.loci.clone();
        }
    }

    /// Returns the current [`WorldModelDigest`] (`O(1)`).
    #[must_use]
    pub const fn current_digest(&self) -> WorldModelDigest {
        self.current_digest
    }

    /// Returns total online fast-weight updates applied (`O(1)`).
    #[must_use]
    pub const fn total_updates(&self) -> u64 {
        self.total_updates
    }

    /// Returns a read-only slice of the current `D x D` fast-weight matrix (`O(1)`).
    #[must_use]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Returns the current slow-weight baseline matrix (`O(1)`).
    #[must_use]
    pub fn slow_baseline(&self) -> &[f32] {
        &self.slow_baseline
    }

    /// Returns `true` when no grounded observation prototypes have been recorded (`O(1)`).
    #[must_use]
    pub fn prototypes_is_empty(&self) -> bool {
        self.prototypes.is_empty()
    }

    /// Inserts or refreshes a grounded observation prototype inside the `MAX_PROTOTYPES` ring (`O(log P)`).
    pub(crate) fn upsert_prototype(&mut self, obs_digest: [u8; 32], latent: [f32; LATENT_DIM]) {
        if let std::collections::btree_map::Entry::Occupied(mut occ) =
            self.prototypes.entry(obs_digest)
        {
            occ.insert(latent);
            return;
        }
        if self.prototype_order.len() >= MAX_PROTOTYPES
            && let Some(oldest) = self.prototype_order.pop_front()
        {
            self.prototypes.remove(&oldest);
        }
        self.prototype_order.push_back(obs_digest);
        self.prototypes.insert(obs_digest, latent);
    }

    /// Merges a rank-`r` sleep-distilled delta `B * A` into `slow_baseline` and re-anchors
    /// fast weights toward the new slow baseline (`O(D^2)`).
    pub fn merge_sleep_low_rank_delta(&mut self, delta_w: &[f32]) -> WorldModelDigest {
        if delta_w.len() == LATENT_DIM * LATENT_DIM {
            for i in 0..delta_w.len() {
                self.slow_baseline[i] += delta_w[i];
                self.weights[i] = 0.5 * self.weights[i] + 0.5 * self.slow_baseline[i];
            }
            self.momentum.fill(0.0);
        }
        self.current_digest = self.compute_digest();
        self.save_checkpoint(self.current_digest);
        self.current_digest
    }

    fn forward_with_norm(&self, x: &[f32; LATENT_DIM]) -> ([f32; LATENT_DIM], f32) {
        let mut u = self.bias;
        for (row, slot) in u.iter_mut().enumerate() {
            let base = row * LATENT_DIM;
            let mut acc = *slot;
            for col in 0..LATENT_DIM {
                acc += self.weights[base + col] * x[col];
            }
            *slot = acc;
        }
        let u_norm = dot_latent(&u, &u).sqrt();
        (normalize_latent(u), u_norm)
    }

    /// Forward pass `f_phi(z_sa) = normalize(W * z_sa + b)` (`O(D^2)`).
    #[must_use]
    pub fn predict_latent(&self, state_action_digest: [u8; 32]) -> [f32; LATENT_DIM] {
        let x = digest_to_latent(state_action_digest);
        self.forward_with_norm(&x).0
    }

    /// Nearest-prototype readout mapping predicted latent vector back to a grounded observation
    /// digest and cosine confidence in `Q0.16` (`O(D^2 + P * D)`).
    #[must_use]
    pub fn predict_nearest_digest(&self, state_action_digest: [u8; 32]) -> Option<([u8; 32], u16)> {
        if self.prototypes.is_empty() {
            return None;
        }
        let z_hat = self.predict_latent(state_action_digest);
        let mut best: Option<([u8; 32], f32)> = None;
        for (&dig, proto) in &self.prototypes {
            let sim = dot_latent(&z_hat, proto);
            if best.is_none_or(|(_, bsim)| sim > bsim) {
                best = Some((dig, sim));
            }
        }
        best.map(|(dig, sim)| {
            let conf = ((sim.clamp(0.0, 1.0)) * f32::from(Q16_ONE)) as u16;
            (dig, conf)
        })
    }

    /// Records a ground observation into the kernel [`LocusEpistemicState`] tracker (`O(log L)`).
    pub fn record_locus_observation(
        &mut self,
        locus_id: LocusId,
        state_action_digest: [u8; 32],
        outcome: &EpistemicOutcome,
    ) -> (u16, LocusClass) {
        let st = self.loci.entry(locus_id).or_default();
        let gain = st.observe_outcome(
            state_action_digest,
            outcome,
            outcome.posterior_uncertainty_q16,
        );
        (gain, st.class)
    }

    fn compute_digest(&self) -> WorldModelDigest {
        let mut bytes = Vec::with_capacity(
            (self.weights.len() * 2 + LATENT_DIM) * 2 + self.prototypes.len() * 32,
        );
        for &w in &self.weights {
            let q = (w.clamp(-16.0, 16.0) * 2_048.0) as i16;
            bytes.extend_from_slice(&q.to_be_bytes());
        }
        for &b in &self.bias {
            let q = (b.clamp(-16.0, 16.0) * 2_048.0) as i16;
            bytes.extend_from_slice(&q.to_be_bytes());
        }
        for &sb in &self.slow_baseline {
            let q = (sb.clamp(-16.0, 16.0) * 2_048.0) as i16;
            bytes.extend_from_slice(&q.to_be_bytes());
        }
        for key in self.prototypes.keys() {
            bytes.extend_from_slice(key);
        }
        WorldModelDigest(sha256_bytes(&bytes))
    }

    fn save_checkpoint(&mut self, digest: WorldModelDigest) {
        if self.checkpoints.contains_key(&digest) {
            return;
        }
        if self.checkpoint_order.len() >= MAX_FAST_WEIGHT_CHECKPOINTS
            && let Some(oldest) = self.checkpoint_order.pop_front()
        {
            self.checkpoints.remove(&oldest);
        }
        self.checkpoint_order.push_back(digest);
        self.checkpoints.insert(
            digest,
            FastWeightSnapshot {
                weights: self.weights.clone(),
                bias: self.bias,
                momentum: self.momentum.clone(),
                slow_baseline: self.slow_baseline.clone(),
                prototypes: self.prototypes.clone(),
                prototype_order: self.prototype_order.clone(),
                loci: self.loci.clone(),
            },
        );
    }

    /// Crate-internal consolidation using exact unit-sphere tangent-plane Huber projection (`O(D^2)`).
    pub(crate) fn consolidate_with_warrant_ref(
        &mut self,
        _warrant: &EpistemicGainWarrant,
        obs: &ObservationRef,
    ) -> Result<WorldModelDigest, WorldModelError> {
        let x = digest_to_latent(obs.state_action_digest);
        let y = digest_to_latent(obs.observation_digest);
        self.upsert_prototype(obs.observation_digest, y);

        // Apply 4 bounded MIRAS/YAAD Huber + MEMORA retention steps projected onto T_{z_hat} S^{D-1}.
        for _ in 0..4 {
            let (z_hat, u_norm) = self.forward_with_norm(&x);
            let mut grad_raw = [0.0f32; LATENT_DIM];
            for i in 0..LATENT_DIM {
                let r = z_hat[i] - y[i];
                grad_raw[i] = if r.abs() <= HUBER_DELTA {
                    r
                } else {
                    HUBER_DELTA * r.signum()
                };
            }
            let radial = dot_latent(&grad_raw, &z_hat);
            let inv_norm = 1.0 / u_norm.max(MIN_PREACT_NORM);
            let mut grad_tan = [0.0f32; LATENT_DIM];
            for i in 0..LATENT_DIM {
                grad_tan[i] = (grad_raw[i] - radial * z_hat[i]) * inv_norm;
            }

            for (row, &g_r) in grad_tan.iter().enumerate() {
                let base = row * LATENT_DIM;
                for (col, &x_c) in x.iter().enumerate() {
                    let idx = base + col;
                    let m = MOMENTUM_BETA * self.momentum[idx] + g_r * x_c;
                    self.momentum[idx] = m;
                    let anchor_pull =
                        RETENTION_DECAY * (self.weights[idx] - self.slow_baseline[idx]);
                    self.weights[idx] =
                        (self.weights[idx] - anchor_pull - LEARNING_RATE * m).clamp(-4.0, 4.0);
                }
                self.bias[row] = (self.bias[row] - LEARNING_RATE * g_r * 0.1).clamp(-2.0, 2.0);
            }
        }

        self.total_updates = self.total_updates.saturating_add(1);
        self.current_digest = self.compute_digest();
        self.save_checkpoint(self.current_digest);
        Ok(self.current_digest)
    }
}

impl WorldModelPort for FastWeightWorldModel {
    type Err = WorldModelError;

    fn next_epistemic_probe(
        &self,
        lease: CuriosityLease,
    ) -> Option<(ProbeIntent, PredictionEnvelope)> {
        let mut best: Option<(u32, LocusId, &LocusProbeSpec)> = None;
        for (&locus_id, spec) in &self.probe_specs {
            if !lease.can_probe(spec.est_tokens) {
                continue;
            }
            let st = self.loci.get(&locus_id).copied().unwrap_or_default();
            let score = st.frontier_priority_score(spec.est_tokens as u32);
            if score == 0 {
                continue;
            }
            if best.is_none_or(|(bs, bid, _)| score > bs || (score == bs && locus_id < bid)) {
                best = Some((score, locus_id, spec));
            }
        }
        let (_, locus_id, spec) = best?;
        let (expected_digest, conf_q16) = self
            .predict_nearest_digest(spec.state_action_digest)
            .unwrap_or(([0u8; 32], 0));
        let envelope = PredictionEnvelope {
            probe_id: ProbeId(self.next_probe_id),
            locus_id,
            hypothesis_id: HypothesisId(0),
            state_action_digest: spec.state_action_digest,
            expected_invariants_digest: expected_digest,
            prior_uncertainty_q16: Q16_ONE.saturating_sub(conf_q16),
        };
        let intent = ProbeIntent {
            locus_id,
            tier: ExperimentTier::Tier0SandboxReadOnly,
            action_name: spec.action_name.clone(),
            args_json: spec.args_json.clone(),
            state_action_digest: spec.state_action_digest,
            est_tokens: spec.est_tokens,
        };
        Some((intent, envelope))
    }

    fn evaluate_observation(
        &self,
        pred: &PredictionEnvelope,
        obs: &ObservationRef,
    ) -> EpistemicOutcome {
        let z_hat = self.predict_latent(obs.state_action_digest);
        let z_true = digest_to_latent(obs.observation_digest);
        let cos = dot_latent(&z_hat, &z_true).clamp(-1.0, 1.0);
        // Normalized cosine distance in [0, 1] -> Q0.16.
        let err_f = ((1.0 - cos) * 0.5).clamp(0.0, 1.0);
        let prediction_error_q16 = (err_f * f32::from(Q16_ONE)) as u16;
        let falsified = pred.expected_invariants_digest != obs.observation_digest;
        EpistemicOutcome {
            prediction_error_q16,
            posterior_uncertainty_q16: prediction_error_q16,
            observation_digest: obs.observation_digest,
            falsified,
        }
    }

    fn consolidate(
        &mut self,
        warrant: EpistemicGainWarrant,
        obs: &ObservationRef,
    ) -> Result<WorldModelDigest, Self::Err> {
        self.consolidate_with_warrant_ref(&warrant, obs)
    }

    fn evaluate_canaries(&self, canaries: &[GroundedCanary]) -> CanaryVerdict {
        let mut passed = 0usize;
        let mut failed = 0usize;
        for c in canaries {
            match self.predict_nearest_digest(c.state_action_digest) {
                Some((pred, _)) if pred == c.expected_observation_digest => passed += 1,
                _ => failed += 1,
            }
        }
        CanaryVerdict { passed, failed }
    }

    fn rollback(&mut self, target: WorldModelDigest) -> Result<(), Self::Err> {
        let snap = self
            .checkpoints
            .get(&target)
            .cloned()
            .ok_or(WorldModelError::UnknownCheckpoint(target))?;
        self.weights = snap.weights;
        self.bias = snap.bias;
        self.momentum = snap.momentum;
        self.slow_baseline = snap.slow_baseline;
        self.prototypes = snap.prototypes;
        self.prototype_order = snap.prototype_order;
        self.loci = snap.loci;
        self.current_digest = target;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hexcore_kernel::epistemic::{EpistemicStatus, mint_epistemic_gain_warrant};
    use hexcore_kernel::lease::LeaseState;
    use hexcore_kernel::ledger::{
        EventId, EventVisibility, SessionEvent, SessionEventRecord, SessionLedger, WorkItemId,
        WorkerId,
    };

    #[test]
    fn fast_weight_learns_transition_under_huber_gate_and_rolls_back_cleanly() {
        let mut fw = FastWeightWorldModel::new();
        let sa = sha256_bytes(b"qubit:hadamard");
        let obs_dig = sha256_bytes(b"state:plus_superposition");
        fw.register_locus(LocusProbeSpec {
            locus_id: LocusId(1),
            action_name: String::from("epistemic_probe"),
            args_json: String::from(r#"{"locus":1}"#),
            state_action_digest: sa,
            est_tokens: 32,
        });

        let mut lease = LeaseState::new(WorkItemId(2));
        let guard = lease.claim_lease(WorkerId(1), 0).unwrap();
        let mut ledger = SessionLedger::new(WorkItemId(2));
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
                        work_item_id: WorkItemId(2),
                        schema_version: 1,
                    },
                },
                guard.proof(),
            )
            .unwrap();

        let initial_digest = fw.current_digest();
        let (_, env) = fw
            .next_epistemic_probe(CuriosityLease::new(4, 500, 1))
            .unwrap();
        let (_, sealed) = ledger
            .seal_prediction(None, None, &env, guard.proof())
            .unwrap();
        let obs = ObservationRef {
            locus_id: LocusId(1),
            state_action_digest: sa,
            observation_digest: obs_dig,
            summary: String::from("state:plus_superposition"),
            status: EpistemicStatus::Observed,
        };
        let outcome = fw.evaluate_observation(&env, &obs);
        let (gain, class) = fw.record_locus_observation(LocusId(1), sa, &outcome);
        let warrant =
            mint_epistemic_gain_warrant(sealed, obs.status, &outcome, gain, class).unwrap();
        let updated_digest = fw.consolidate(warrant, &obs).unwrap();
        assert_ne!(updated_digest, initial_digest);

        let canaries = [GroundedCanary {
            locus_id: LocusId(1),
            state_action_digest: sa,
            expected_observation_digest: obs_dig,
        }];
        assert!(fw.evaluate_canaries(&canaries).is_ok());

        fw.rollback(initial_digest).unwrap();
        assert_eq!(fw.current_digest(), initial_digest);
        assert!(fw.prototypes_is_empty());
        guard.commit(&mut lease).unwrap();
    }

    #[test]
    fn fast_weight_rollback_reverts_prototypes_and_slow_baseline_and_caps_ring() {
        let mut fw = FastWeightWorldModel::new();
        let init = fw.current_digest();

        for i in 0..(MAX_PROTOTYPES + 16) {
            let dig = sha256_bytes(&(i as u64).to_le_bytes());
            fw.upsert_prototype(dig, digest_to_latent(dig));
        }
        assert_eq!(fw.prototypes.len(), MAX_PROTOTYPES);

        let poison_delta = vec![1.25f32; LATENT_DIM * LATENT_DIM];
        let after_sleep = fw.merge_sleep_low_rank_delta(&poison_delta);
        assert_ne!(after_sleep, init);
        assert!(!fw.prototypes_is_empty());

        fw.rollback(init).unwrap();
        assert!(fw.prototypes_is_empty());
        assert_eq!(fw.slow_baseline()[0], 0.5);
        assert_eq!(fw.current_digest(), init);
    }
}
