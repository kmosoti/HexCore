#![forbid(unsafe_code)]

//! Substrate A executable/relational hypothesis world model (`M-Epistemic-Stitch`).
//!
//! Runs in `0 B` GPU VRAM and `< 16 MiB` system RAM: maintains up to `K <= 3` competing
//! transition-rule hypotheses per causal locus, scores frontier probes by hypothesis
//! disagreement + prequential compression progress, seals commit-before-peek
//! [`PredictionEnvelope`]s, consolidates strictly under kernel [`EpistemicGainWarrant`]s,
//! and rolls back atomically to a prior [`WorldModelDigest`] on canary regression.
//!
//! Time complexity: `O(L * K)` probe selection over `L` loci and `K <= 3` hypotheses;
//! `O(log T)` per counterfactual transition lookup.
//! Space complexity: `O(L * K * T + C)` bounded by checkpoint ring capacity `MAX_CHECKPOINTS`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use hexcore_kernel::epistemic::{
    EpistemicGainWarrant, EpistemicOutcome, HypothesisId, LocusClass, LocusEpistemicState, LocusId,
    PredictionEnvelope, ProbeId, Q16_ONE, WorldModelDigest,
};
use hexcore_kernel::lease::CuriosityLease;
use hexcore_ports::verification::sha256_bytes;
use hexcore_ports::world_model::{
    CanaryVerdict, ExperimentTier, GroundedCanary, ObservationRef, ProbeIntent, WorldModelPort,
};

/// Maximum competing hypotheses retained per causal locus (`K <= 3`).
pub const MAX_HYPOTHESES_PER_LOCUS: usize = 3;
/// Maximum atomic rollback snapshots retained in memory.
pub const MAX_CHECKPOINTS: usize = 32;

/// One competing causal transition hypothesis for a subsystem locus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CausalRuleHypothesis {
    pub id: HypothesisId,
    pub locus_id: LocusId,
    pub label: String,
    /// Map from `(state, do(action))` digest to predicted `observation_digest`.
    pub transitions: BTreeMap<[u8; 32], [u8; 32]>,
    /// Relative plausibility weight in `Q0.16` (`1..=65_535`).
    pub weight_q16: u16,
    pub confirmations: u32,
    pub falsifications: u32,
}

impl CausalRuleHypothesis {
    /// Creates a new hypothesis with default balanced weight (`O(1)`).
    #[must_use]
    pub fn new(id: HypothesisId, locus_id: LocusId, label: impl Into<String>) -> Self {
        Self {
            id,
            locus_id,
            label: label.into(),
            transitions: BTreeMap::new(),
            weight_q16: 32_768,
            confirmations: 0,
            falsifications: 0,
        }
    }
}

/// Candidate probe action registered for a locus in the environment model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocusProbeSpec {
    pub locus_id: LocusId,
    pub action_name: String,
    pub args_json: String,
    pub state_action_digest: [u8; 32],
    pub est_tokens: u64,
}

/// Errors emitted by [`HypothesisWorldModel`], [`crate::FastWeightWorldModel`], and [`crate::WakeSleepWorldModel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorldModelError {
    UnknownLocus(LocusId),
    UnknownCheckpoint(WorldModelDigest),
    MemoryStore(crate::store::MemoryStoreError),
}

impl std::fmt::Display for WorldModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownLocus(id) => write!(f, "unknown world-model locus {}", id.0),
            Self::UnknownCheckpoint(dig) => {
                write!(f, "unknown world-model checkpoint {:02x?}", &dig.0[..4])
            }
            Self::MemoryStore(err) => write!(f, "{err}"),
        }
    }
}

impl From<crate::store::MemoryStoreError> for WorldModelError {
    fn from(value: crate::store::MemoryStoreError) -> Self {
        Self::MemoryStore(value)
    }
}

#[derive(Debug, Clone)]
struct WorldModelSnapshot {
    loci: BTreeMap<LocusId, LocusEpistemicState>,
    hypotheses: BTreeMap<LocusId, Vec<CausalRuleHypothesis>>,
}

/// Substrate A plastic world model (`0 B` GPU VRAM) implementing [`WorldModelPort`].
#[derive(Debug, Clone)]
pub struct HypothesisWorldModel {
    loci: BTreeMap<LocusId, LocusEpistemicState>,
    hypotheses: BTreeMap<LocusId, Vec<CausalRuleHypothesis>>,
    probe_specs: BTreeMap<LocusId, LocusProbeSpec>,
    checkpoints: BTreeMap<WorldModelDigest, WorldModelSnapshot>,
    checkpoint_order: VecDeque<WorldModelDigest>,
    current_digest: WorldModelDigest,
    next_probe_id: u64,
    next_hypothesis_id: u64,
}

impl Default for HypothesisWorldModel {
    fn default() -> Self {
        Self::new()
    }
}

impl HypothesisWorldModel {
    /// Creates an empty [`HypothesisWorldModel`] (`O(1)`).
    #[must_use]
    pub fn new() -> Self {
        let mut model = Self {
            loci: BTreeMap::new(),
            hypotheses: BTreeMap::new(),
            probe_specs: BTreeMap::new(),
            checkpoints: BTreeMap::new(),
            checkpoint_order: VecDeque::new(),
            current_digest: WorldModelDigest([0u8; 32]),
            next_probe_id: 1,
            next_hypothesis_id: 1,
        };
        model.current_digest = model.compute_digest();
        model.save_checkpoint(model.current_digest);
        model
    }

    /// Registers a causal locus with its initial candidate probe and `<= K` competing hypotheses (`O(K)`).
    pub fn register_locus(
        &mut self,
        spec: LocusProbeSpec,
        initial_hypotheses: Vec<CausalRuleHypothesis>,
    ) {
        let locus_id = spec.locus_id;
        self.loci.entry(locus_id).or_default();
        self.probe_specs.insert(locus_id, spec);
        let mut hyps = initial_hypotheses;
        hyps.truncate(MAX_HYPOTHESES_PER_LOCUS);
        if hyps.is_empty() {
            let hid = HypothesisId(self.next_hypothesis_id);
            self.next_hypothesis_id = self.next_hypothesis_id.saturating_add(1);
            hyps.push(CausalRuleHypothesis::new(hid, locus_id, "prior-default"));
        }
        self.hypotheses.insert(locus_id, hyps);
        self.current_digest = self.compute_digest();
        self.save_checkpoint(self.current_digest);
    }

    /// Updates the candidate probe `(state, do(action))` for `locus_id` as environment state evolves (`O(log L)`).
    pub fn update_probe_spec(&mut self, spec: LocusProbeSpec) {
        self.probe_specs.insert(spec.locus_id, spec);
    }

    /// Returns the current [`WorldModelDigest`] (`O(1)`).
    #[must_use]
    pub const fn current_digest(&self) -> WorldModelDigest {
        self.current_digest
    }

    /// Returns the [`LocusEpistemicState`] for `locus_id` (`O(log L)`).
    #[must_use]
    pub fn locus_state(&self, locus_id: LocusId) -> Option<&LocusEpistemicState> {
        self.loci.get(&locus_id)
    }

    /// Returns a read-only view of all tracked loci (`O(1)`).
    #[must_use]
    pub const fn loci(&self) -> &BTreeMap<LocusId, LocusEpistemicState> {
        &self.loci
    }

    /// Advances the internal probe sequence counter and returns the next [`ProbeId`] (`O(1)`).
    pub fn alloc_probe_id(&mut self) -> ProbeId {
        let id = ProbeId(self.next_probe_id);
        self.next_probe_id = self.next_probe_id.saturating_add(1);
        id
    }

    /// Computes hypothesis disagreement `Q0.16` across competing hypotheses for `(locus_id, sa)` (`O(K log T)`).
    #[must_use]
    pub fn hypothesis_disagreement_q16(
        &self,
        locus_id: LocusId,
        state_action_digest: [u8; 32],
    ) -> u16 {
        let Some(hyps) = self.hypotheses.get(&locus_id) else {
            return Q16_ONE;
        };
        if hyps.len() <= 1 {
            let known = hyps
                .first()
                .is_some_and(|h| h.transitions.contains_key(&state_action_digest));
            return if known { 0 } else { Q16_ONE };
        }
        let mut distinct: BTreeSet<Option<[u8; 32]>> = BTreeSet::new();
        for h in hyps {
            distinct.insert(h.transitions.get(&state_action_digest).copied());
        }
        if distinct.len() <= 1 {
            if distinct.contains(&None) {
                return Q16_ONE;
            }
            return 0;
        }
        let num = u32::from(Q16_ONE) * ((distinct.len() - 1) as u32);
        let denom = (hyps.len() - 1).max(1) as u32;
        (num / denom).min(u32::from(Q16_ONE)) as u16
    }

    /// Returns the highest-weight surviving hypothesis prediction for counterfactual `do(a)` (`O(K log T)`).
    #[must_use]
    pub fn predict_counterfactual(
        &self,
        locus_id: LocusId,
        state_action_digest: [u8; 32],
    ) -> Option<(HypothesisId, [u8; 32])> {
        let hyps = self.hypotheses.get(&locus_id)?;
        hyps.iter()
            .filter_map(|h| {
                h.transitions
                    .get(&state_action_digest)
                    .copied()
                    .map(|pred| (h.weight_q16, h.confirmations, h.id, pred))
            })
            .max_by_key(|&(w, conf, id, _)| (w, conf, std::cmp::Reverse(id)))
            .map(|(_, _, id, pred)| (id, pred))
    }

    /// Records a ground observation into the kernel [`LocusEpistemicState`] tracker and returns
    /// `(compression_gain_q16, updated_class)` (`O(log L + K log T)`).
    pub fn record_locus_observation(
        &mut self,
        locus_id: LocusId,
        state_action_digest: [u8; 32],
        outcome: &EpistemicOutcome,
    ) -> (u16, LocusClass) {
        let disagreement = self.hypothesis_disagreement_q16(locus_id, state_action_digest);
        let state = self.loci.entry(locus_id).or_default();
        let gain = state.observe_outcome(state_action_digest, outcome, disagreement);
        (gain, state.class)
    }

    /// Injects an abducted/reinduced rival hypothesis (e.g., from `StructuredDecisionPort::decide`)
    /// into `locus_id`, replacing the lowest-weight hypothesis when at `MAX_HYPOTHESES_PER_LOCUS` (`O(K)`).
    pub fn propose_rival_hypothesis(
        &mut self,
        locus_id: LocusId,
        label: impl Into<String>,
        transitions: BTreeMap<[u8; 32], [u8; 32]>,
    ) -> HypothesisId {
        let hid = HypothesisId(self.next_hypothesis_id);
        self.next_hypothesis_id = self.next_hypothesis_id.saturating_add(1);
        let mut hyp = CausalRuleHypothesis::new(hid, locus_id, label);
        hyp.transitions = transitions;

        let list = self.hypotheses.entry(locus_id).or_default();
        if list.len() < MAX_HYPOTHESES_PER_LOCUS {
            list.push(hyp);
        } else if let Some((min_idx, _)) = list
            .iter()
            .enumerate()
            .min_by_key(|&(_, h)| (h.weight_q16, h.confirmations))
        {
            list[min_idx] = hyp;
        }
        hid
    }

    fn compute_digest(&self) -> WorldModelDigest {
        let mut buf = Vec::new();
        for (locus_id, hyps) in &self.hypotheses {
            buf.extend_from_slice(&locus_id.0.to_be_bytes());
            for h in hyps {
                buf.extend_from_slice(&h.id.0.to_be_bytes());
                buf.extend_from_slice(&h.weight_q16.to_be_bytes());
                for (k, v) in &h.transitions {
                    buf.extend_from_slice(k);
                    buf.extend_from_slice(v);
                }
            }
        }
        WorldModelDigest(sha256_bytes(&buf))
    }

    fn save_checkpoint(&mut self, digest: WorldModelDigest) {
        if self.checkpoints.contains_key(&digest) {
            return;
        }
        if self.checkpoint_order.len() >= MAX_CHECKPOINTS
            && let Some(oldest) = self.checkpoint_order.pop_front()
        {
            self.checkpoints.remove(&oldest);
        }
        self.checkpoint_order.push_back(digest);
        self.checkpoints.insert(
            digest,
            WorldModelSnapshot {
                loci: self.loci.clone(),
                hypotheses: self.hypotheses.clone(),
            },
        );
    }

    /// Crate-internal consolidation accepting a borrowed [`EpistemicGainWarrant`] so composite
    /// substrates (`WakeSleepWorldModel`) can update multiple inner models under one affine warrant (`O(K log T)`).
    pub(crate) fn consolidate_with_warrant_ref(
        &mut self,
        warrant: &EpistemicGainWarrant,
        obs: &ObservationRef,
    ) -> Result<WorldModelDigest, WorldModelError> {
        let locus_id = warrant.locus_id();
        let hyps = self
            .hypotheses
            .get_mut(&locus_id)
            .ok_or(WorldModelError::UnknownLocus(locus_id))?;

        let mut any_matched = false;
        for h in hyps.iter_mut() {
            match h.transitions.get(&obs.state_action_digest) {
                Some(&pred) if pred == obs.observation_digest => {
                    h.confirmations = h.confirmations.saturating_add(1);
                    h.weight_q16 = h.weight_q16.saturating_add(8_192);
                    any_matched = true;
                }
                Some(_) => {
                    h.falsifications = h.falsifications.saturating_add(1);
                    h.weight_q16 = (h.weight_q16 / 2).max(1);
                }
                None => {}
            }
        }

        // If every surviving hypothesis missed or was falsified, revise the weakest hypothesis
        // (or update all consensus slots) strictly with the grounded observation.
        if !any_matched {
            if let Some(target) = hyps
                .iter_mut()
                .min_by_key(|h| (h.weight_q16, h.confirmations))
            {
                target
                    .transitions
                    .insert(obs.state_action_digest, obs.observation_digest);
                target.weight_q16 = target.weight_q16.max(40_000);
                target.confirmations = target.confirmations.saturating_add(1);
            }
        } else {
            // Propagate grounded transition into any uninitialized hypothesis slot to tighten consensus.
            for h in hyps.iter_mut() {
                h.transitions
                    .entry(obs.state_action_digest)
                    .or_insert(obs.observation_digest);
            }
        }

        self.current_digest = self.compute_digest();
        self.save_checkpoint(self.current_digest);
        Ok(self.current_digest)
    }
}

impl WorldModelPort for HypothesisWorldModel {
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
            let mut scored_state = st;
            scored_state.disagreement_q16 =
                self.hypothesis_disagreement_q16(locus_id, spec.state_action_digest);
            let score = scored_state.frontier_priority_score(spec.est_tokens as u32);
            if score == 0 {
                continue;
            }
            let replace = match best {
                None => true,
                Some((best_score, best_id, _)) => {
                    score > best_score || (score == best_score && locus_id < best_id)
                }
            };
            if replace {
                best = Some((score, locus_id, spec));
            }
        }

        let (_, locus_id, spec) = best?;
        let (hypothesis_id, expected_digest) = self
            .predict_counterfactual(locus_id, spec.state_action_digest)
            .unwrap_or_else(|| {
                let hid = self
                    .hypotheses
                    .get(&locus_id)
                    .and_then(|v| v.first())
                    .map_or(HypothesisId(0), |h| h.id);
                (hid, [0u8; 32])
            });
        let prior_uncertainty =
            self.hypothesis_disagreement_q16(locus_id, spec.state_action_digest);
        let envelope = PredictionEnvelope {
            probe_id: ProbeId(self.next_probe_id),
            locus_id,
            hypothesis_id,
            state_action_digest: spec.state_action_digest,
            expected_invariants_digest: expected_digest,
            prior_uncertainty_q16: prior_uncertainty,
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
        let matched = pred.expected_invariants_digest == obs.observation_digest;
        let prediction_error_q16 = if matched { 0 } else { Q16_ONE };
        let posterior_uncertainty_q16 = if matched {
            pred.prior_uncertainty_q16 / 2
        } else {
            Q16_ONE
        };
        EpistemicOutcome {
            prediction_error_q16,
            posterior_uncertainty_q16,
            observation_digest: obs.observation_digest,
            falsified: !matched,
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
            match self.predict_counterfactual(c.locus_id, c.state_action_digest) {
                Some((_, pred)) if pred == c.expected_observation_digest => passed += 1,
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
        self.loci = snap.loci;
        self.hypotheses = snap.hypotheses;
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
        EventId, SessionEvent, SessionEventRecord, SessionLedger, WorkItemId, WorkerId,
    };

    #[test]
    fn consolidate_updates_grounded_beliefs_and_rollback_restores_canary_state() {
        let mut wm = HypothesisWorldModel::new();
        let sa = sha256_bytes(b"locus1:toggle");
        let obs_true = sha256_bytes(b"lamp:on");
        let obs_corrupt = sha256_bytes(b"lamp:melted");

        wm.register_locus(
            LocusProbeSpec {
                locus_id: LocusId(1),
                action_name: String::from("epistemic_probe"),
                args_json: String::from(r#"{"locus":1}"#),
                state_action_digest: sa,
                est_tokens: 32,
            },
            vec![CausalRuleHypothesis::new(HypothesisId(1), LocusId(1), "h1")],
        );

        let mut lease = LeaseState::new(WorkItemId(1));
        let guard = lease.claim_lease(WorkerId(1), 0).unwrap();
        let mut ledger = SessionLedger::new(WorkItemId(1));
        ledger
            .append_with_proof(
                SessionEventRecord {
                    id: EventId(1),
                    parent_id: None,
                    seq: 0,
                    turn_id: None,
                    step_id: None,
                    composite_id: None,
                    visibility: hexcore_kernel::ledger::EventVisibility::AuditOnly,
                    kind: SessionEvent::SessionHeader {
                        work_item_id: WorkItemId(1),
                        schema_version: 1,
                    },
                },
                guard.proof(),
            )
            .unwrap();

        let (_, env) = wm
            .next_epistemic_probe(CuriosityLease::new(5, 500, 1))
            .expect("probe proposed");
        let (_, sealed) = ledger
            .seal_prediction(None, None, &env, guard.proof())
            .expect("sealed");
        let obs = ObservationRef {
            locus_id: LocusId(1),
            state_action_digest: sa,
            observation_digest: obs_true,
            summary: String::from("lamp:on"),
            status: EpistemicStatus::Observed,
        };
        let outcome = wm.evaluate_observation(&env, &obs);
        let (gain, class) = wm.record_locus_observation(LocusId(1), sa, &outcome);
        let warrant =
            mint_epistemic_gain_warrant(sealed, obs.status, &outcome, gain, class).unwrap();
        let good_digest = wm.consolidate(warrant, &obs).unwrap();

        let canaries = [GroundedCanary {
            locus_id: LocusId(1),
            state_action_digest: sa,
            expected_observation_digest: obs_true,
        }];
        assert!(wm.evaluate_canaries(&canaries).is_ok());

        // Inject a corrupt rival hypothesis that breaks the canary, then rollback atomically.
        let mut bad_map = BTreeMap::new();
        bad_map.insert(sa, obs_corrupt);
        wm.propose_rival_hypothesis(LocusId(1), "corrupt", bad_map);
        wm.hypotheses.get_mut(&LocusId(1)).unwrap()[0].weight_q16 = 1;
        wm.hypotheses.get_mut(&LocusId(1)).unwrap()[1].weight_q16 = Q16_ONE;
        assert!(!wm.evaluate_canaries(&canaries).is_ok());

        wm.rollback(good_digest).unwrap();
        assert!(wm.evaluate_canaries(&canaries).is_ok());
        guard.commit(&mut lease).unwrap();
    }
}
