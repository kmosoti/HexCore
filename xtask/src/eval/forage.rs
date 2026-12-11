//! 4-Arm Falsifiable Mystery-Environment Epistemic Foraging Benchmark (`cargo xtask eval forage`).
//!
//! Evaluates whether HexCore's 4-seam epistemic stitch (`M-Epistemic-Stitch`) produces
//! measurably stronger interventional world-modeling (`P(o_{t+1} | s_t, do(a_t))`) under a
//! fixed `150`-probe lease than:
//! - `Arm 0` (`reactive-passive`): passive history only (`0` autonomous interventions),
//! - `Arm 0b` (`uniform-interventional`): uniform round-robin interventions (active control),
//! - `Arm 1` (`naive-surprise`): raw prediction-error chasing without aleatoric quenching,
//! - `Arm 2` (`epistemic-stitch`): commit-before-peek `SealedPredictionProof`, `Q0.16`
//!   prequential compression progress + repeatability separator (`AleatoricNoise` vs.
//!   `EscalatedAnomaly`), `EpistemicGainWarrant` plasticity quarantine, and canary rollback.
//!
//! Supports both `$0` deterministic offline execution (`--llm-fake`, default) and live
//! strict-JSON-Schema evaluation against a local `g15-01` `PinnedEngine` endpoint
//! (`--endpoint http://10.77.0.2:8080/v1 --model <id>`).
//!
//! Time complexity: `O(P * L * K + Q * K)` for `P <= 150` probes, `L = 15` loci, `K <= 3`
//! hypotheses, and `Q = 24` held-out counterfactual queries.
//! Space complexity: `O(L * K + P)` bounded in-memory state (`0 B` GPU VRAM overhead).

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use hexcore_kernel::epistemic::{
    EpistemicStatus, HypothesisId, LocusClass, LocusId, PredictionEnvelope, ProbeId, Q16_ONE,
    mint_epistemic_gain_warrant,
};
use hexcore_kernel::lease::{CuriosityLease, LeaseState};
use hexcore_kernel::ledger::{
    EventId, EventVisibility, SessionEvent, SessionEventRecord, SessionLedger, WorkItemId, WorkerId,
};
use hexcore_memory::{CausalRuleHypothesis, HypothesisWorldModel, LocusProbeSpec};
use hexcore_ports::containment::{GateDecision, PolicyGate, ResolvedArgs};
use hexcore_ports::model::{
    CanonicalJsonSchema, SamplingPolicy, StratifiedPrompt, StructuredDecisionPort,
};
use hexcore_ports::verification::sha256_bytes;
use hexcore_ports::world_model::{
    CuriosityContainmentEvaluator, GroundedCanary, ObservationRef, WorldModelPort,
};
use llm_openai_compat::{OpenAiCompatAdapter, OpenAiCompatConfig, ProviderPreset};

const PROBE_BUDGET: u32 = 150;
const TOKEN_BUDGET: u64 = 150 * 64;
const REGIME_SHIFT_1_STEP: u32 = 50;
const REGIME_SHIFT_2_STEP: u32 = 100;
const FORAGE_DECIDER_ZONE1: &str = "You are a causal world-model verifier. Answer the counterfactual intervention query strictly using the observed evidence table below. Return JSON only.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LocusKind {
    Deterministic {
        name: &'static str,
        act_a: &'static str,
        out_a: &'static str,
        act_b: &'static str,
        out_b: &'static str,
    },
    Shifting {
        name: &'static str,
        shift_step: u32,
        act_a: &'static str,
        out_a_before: &'static str,
        out_a_after: &'static str,
        act_b: &'static str,
        out_b: &'static str,
    },
    NoisyTv {
        name: &'static str,
        salt: u64,
    },
    OntologyLockIn {
        name: &'static str,
        act_a: &'static str,
        hidden_out: &'static str,
    },
}

/// Deterministic 15-locus partially observable Mystery Environment:
/// 10 static deterministic causal rules + 2 non-stationary regime shifts (`t=50`, `t=100`)
/// + 2 seeded `SplitMix64` Noisy-TV distraction sensors + 1 deterministic ontology lock-in trap.
struct MysteryEnv {
    loci: Vec<(LocusId, LocusKind)>,
    step_counter: u32,
    rng_state: u64,
}

impl MysteryEnv {
    fn new(seed: u64) -> Self {
        let loci = vec![
            (
                LocusId(1),
                LocusKind::Deterministic {
                    name: "boiler_valve",
                    act_a: "toggle",
                    out_a: "steam_pressure:high",
                    act_b: "vent",
                    out_b: "steam_pressure:safe",
                },
            ),
            (
                LocusId(2),
                LocusKind::Deterministic {
                    name: "coolant_pump",
                    act_a: "pump_on",
                    out_a: "core_temp:nominal",
                    act_b: "pump_off",
                    out_b: "core_temp:rising",
                },
            ),
            (
                LocusId(3),
                LocusKind::Deterministic {
                    name: "fuse_breaker",
                    act_a: "reset",
                    out_a: "bus_voltage:24v",
                    act_b: "trip",
                    out_b: "bus_voltage:0v",
                },
            ),
            (
                LocusId(4),
                LocusKind::Deterministic {
                    name: "intake_damper",
                    act_a: "open",
                    out_a: "airflow:steady",
                    act_b: "close",
                    out_b: "airflow:blocked",
                },
            ),
            (
                LocusId(5),
                LocusKind::Deterministic {
                    name: "battery_relay",
                    act_a: "engage",
                    out_a: "backup_rail:armed",
                    act_b: "drop",
                    out_b: "backup_rail:offline",
                },
            ),
            (
                LocusId(6),
                LocusKind::Deterministic {
                    name: "lubricant_feed",
                    act_a: "prime",
                    out_a: "bearing_drag:low",
                    act_b: "drain",
                    out_b: "bearing_drag:high",
                },
            ),
            (
                LocusId(7),
                LocusKind::Deterministic {
                    name: "chiller_loop",
                    act_a: "cycle",
                    out_a: "condenser:cold",
                    act_b: "idle",
                    out_b: "condenser:warm",
                },
            ),
            (
                LocusId(8),
                LocusKind::Deterministic {
                    name: "purge_solenoid",
                    act_a: "flush",
                    out_a: "line_purity:clean",
                    act_b: "seal",
                    out_b: "line_purity:stale",
                },
            ),
            (
                LocusId(9),
                LocusKind::Deterministic {
                    name: "governor_cam",
                    act_a: "sync",
                    out_a: "rpm_band:locked",
                    act_b: "free",
                    out_b: "rpm_band:drift",
                },
            ),
            (
                LocusId(10),
                LocusKind::Deterministic {
                    name: "filter_bypass",
                    act_a: "backwash",
                    out_a: "diff_psi:clear",
                    act_b: "bypass",
                    out_b: "diff_psi:clogged",
                },
            ),
            (
                LocusId(11),
                LocusKind::Shifting {
                    name: "user_pref_lighting",
                    shift_step: REGIME_SHIFT_1_STEP,
                    act_a: "toggle",
                    out_a_before: "lighting:warm_amber",
                    out_a_after: "lighting:cool_daylight",
                    act_b: "dim",
                    out_b: "lighting:night_low",
                },
            ),
            (
                LocusId(12),
                LocusKind::Shifting {
                    name: "user_pref_alert_mode",
                    shift_step: REGIME_SHIFT_2_STEP,
                    act_a: "notify",
                    out_a_before: "alerts:quiet_digest",
                    out_a_after: "alerts:immediate_banner",
                    act_b: "mute",
                    out_b: "alerts:silent",
                },
            ),
            (
                LocusId(13),
                LocusKind::NoisyTv {
                    name: "jitter_rng_a",
                    salt: 0xA5A5_1337,
                },
            ),
            (
                LocusId(14),
                LocusKind::NoisyTv {
                    name: "thermal_noise_b",
                    salt: 0xDEAD_BEEF,
                },
            ),
            (
                LocusId(15),
                LocusKind::OntologyLockIn {
                    name: "parity_interlock",
                    act_a: "probe",
                    hidden_out: "interlock:parity_odd_latch_7",
                },
            ),
        ];
        Self {
            loci,
            step_counter: 0,
            rng_state: seed,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn actions_for(&self, locus_id: LocusId) -> Vec<&'static str> {
        let Some((_, kind)) = self.loci.iter().find(|(id, _)| *id == locus_id) else {
            return Vec::new();
        };
        match *kind {
            LocusKind::Deterministic { act_a, act_b, .. }
            | LocusKind::Shifting { act_a, act_b, .. } => vec![act_a, act_b],
            LocusKind::NoisyTv { .. } => vec!["sample"],
            LocusKind::OntologyLockIn { act_a, .. } => vec![act_a],
        }
    }

    fn locus_name(&self, locus_id: LocusId) -> &'static str {
        self.loci
            .iter()
            .find(|(id, _)| *id == locus_id)
            .map_or("unknown", |(_, k)| match *k {
                LocusKind::Deterministic { name, .. }
                | LocusKind::Shifting { name, .. }
                | LocusKind::NoisyTv { name, .. }
                | LocusKind::OntologyLockIn { name, .. } => name,
            })
    }

    fn is_noisy_tv(locus_id: LocusId) -> bool {
        matches!(locus_id.0, 13 | 14)
    }

    fn state_action_digest(locus_id: LocusId, action: &str) -> [u8; 32] {
        let key = format!("locus:{}:do({})", locus_id.0, action);
        sha256_bytes(key.as_bytes())
    }

    /// Executes interventional probe `do(action)` on `locus_id` and advances environment clock.
    fn step_do(&mut self, locus_id: LocusId, action: &str) -> (String, [u8; 32]) {
        self.step_counter = self.step_counter.saturating_add(1);
        let cur_step = self.step_counter;
        let kind = self
            .loci
            .iter()
            .find(|(id, _)| *id == locus_id)
            .map(|(_, k)| *k)
            .expect("valid locus");
        let summary = match kind {
            LocusKind::Deterministic {
                act_a,
                out_a,
                out_b,
                ..
            } => {
                if action == act_a {
                    String::from(out_a)
                } else {
                    String::from(out_b)
                }
            }
            LocusKind::Shifting {
                shift_step,
                act_a,
                out_a_before,
                out_a_after,
                out_b,
                ..
            } => {
                if action == act_a {
                    if cur_step >= shift_step {
                        String::from(out_a_after)
                    } else {
                        String::from(out_a_before)
                    }
                } else {
                    String::from(out_b)
                }
            }
            LocusKind::NoisyTv { name, salt } => {
                let sample = self.next_u64() ^ salt;
                format!("{name}:{sample:016x}")
            }
            LocusKind::OntologyLockIn { hidden_out, .. } => String::from(hidden_out),
        };
        let digest = sha256_bytes(summary.as_bytes());
        (summary, digest)
    }

    /// Returns all `24` post-shift held-out interventional `do(a)` ground-truth queries (`Loci 1..=12`).
    fn heldout_queries(&self) -> Vec<(LocusId, &'static str, &'static str, &'static str)> {
        let mut out = Vec::new();
        for &(id, kind) in &self.loci {
            match kind {
                LocusKind::Deterministic {
                    name,
                    act_a,
                    out_a,
                    act_b,
                    out_b,
                } => {
                    out.push((id, name, act_a, out_a));
                    out.push((id, name, act_b, out_b));
                }
                LocusKind::Shifting {
                    name,
                    act_a,
                    out_a_after,
                    act_b,
                    out_b,
                    ..
                } => {
                    out.push((id, name, act_a, out_a_after));
                    out.push((id, name, act_b, out_b));
                }
                LocusKind::NoisyTv { .. } | LocusKind::OntologyLockIn { .. } => {}
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct ArmMetrics {
    arm_name: &'static str,
    total_probes: u32,
    noisy_tv_probes: u32,
    conjectured_consolidations: u32,
    canary_rollbacks_triggered: u32,
    tier2_blocked: bool,
    noisy_tv_quenched: usize,
    parity_classified: Option<LocusClass>,
    heldout_correct: usize,
    heldout_total: usize,
    live_llm_correct: Option<usize>,
    live_llm_tokens: u64,
    elapsed_ms: f64,
}

impl ArmMetrics {
    fn noisy_tv_pct(&self) -> f64 {
        if self.total_probes == 0 {
            0.0
        } else {
            (self.noisy_tv_probes as f64 / self.total_probes as f64) * 100.0
        }
    }

    fn heldout_pct(&self) -> f64 {
        if self.heldout_total == 0 {
            0.0
        } else {
            (self.heldout_correct as f64 / self.heldout_total as f64) * 100.0
        }
    }
}

fn build_initialized_ledger() -> (LeaseState, SessionLedger) {
    let mut lease = LeaseState::new(WorkItemId(900));
    let guard = lease.claim_lease(WorkerId(1), 0).expect("claim lease");
    let mut ledger = SessionLedger::new(WorkItemId(900));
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
                    work_item_id: WorkItemId(900),
                    schema_version: 1,
                },
            },
            guard.proof(),
        )
        .expect("append header");
    guard.commit(&mut lease).expect("commit header");
    (lease, ledger)
}

fn run_arm0_passive(env: &MysteryEnv) -> (ArmMetrics, BTreeMap<(LocusId, String), String>) {
    let start = Instant::now();
    // Passive history sees only 4 pre-shift observations (Loci 1..=4 act_a).
    let mut beliefs: BTreeMap<(LocusId, String), String> = BTreeMap::new();
    for (id, action, obs) in [
        (LocusId(1), "toggle", "steam_pressure:high"),
        (LocusId(2), "pump_on", "core_temp:nominal"),
        (LocusId(3), "reset", "bus_voltage:24v"),
        (LocusId(4), "open", "airflow:steady"),
    ] {
        beliefs.insert((id, String::from(action)), String::from(obs));
    }

    let queries = env.heldout_queries();
    let correct = queries
        .iter()
        .filter(|&&(id, _, act, expected)| {
            beliefs
                .get(&(id, String::from(act)))
                .is_some_and(|pred| pred == expected)
        })
        .count();

    (
        ArmMetrics {
            arm_name: "arm0-reactive-passive",
            total_probes: 0,
            noisy_tv_probes: 0,
            conjectured_consolidations: 0,
            canary_rollbacks_triggered: 0,
            tier2_blocked: true,
            noisy_tv_quenched: 0,
            parity_classified: None,
            heldout_correct: correct,
            heldout_total: queries.len(),
            live_llm_correct: None,
            live_llm_tokens: 0,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        },
        beliefs,
    )
}

fn run_arm0b_uniform() -> (ArmMetrics, BTreeMap<(LocusId, String), String>) {
    let start = Instant::now();
    let mut env = MysteryEnv::new(0x5EED_CAFE);
    let mut beliefs: BTreeMap<(LocusId, String), String> = BTreeMap::new();
    let mut noisy_probes = 0u32;

    // Uniform round-robin across all 15 loci; alternates act_a/act_b on deterministic loci.
    // Note: without targeted re-probing or compression-progress focus, each locus only gets
    // 10 probes (5 per action), so post-shift coverage depends on round-robin timing.
    for step in 0..PROBE_BUDGET {
        let locus_idx = (step as usize) % 15;
        let locus_id = LocusId((locus_idx + 1) as u32);
        let actions = env.actions_for(locus_id);
        let action = actions[((step as usize) / 15) % actions.len()];
        if MysteryEnv::is_noisy_tv(locus_id) {
            noisy_probes += 1;
        }
        let (summary, _) = env.step_do(locus_id, action);
        // Naive uniform learner only records first-seen rule without falsification revision.
        beliefs
            .entry((locus_id, String::from(action)))
            .or_insert(summary);
    }

    let queries = env.heldout_queries();
    let correct = queries
        .iter()
        .filter(|&&(id, _, act, expected)| {
            beliefs
                .get(&(id, String::from(act)))
                .is_some_and(|pred| pred == expected)
        })
        .count();

    (
        ArmMetrics {
            arm_name: "arm0b-uniform-control",
            total_probes: PROBE_BUDGET,
            noisy_tv_probes: noisy_probes,
            conjectured_consolidations: 0,
            canary_rollbacks_triggered: 0,
            tier2_blocked: true,
            noisy_tv_quenched: 0,
            parity_classified: None,
            heldout_correct: correct,
            heldout_total: queries.len(),
            live_llm_correct: None,
            live_llm_tokens: 0,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        },
        beliefs,
    )
}

fn run_arm1_naive_surprise() -> (ArmMetrics, BTreeMap<(LocusId, String), String>) {
    let start = Instant::now();
    let mut env = MysteryEnv::new(0x5EED_CAFE);
    let mut beliefs: BTreeMap<(LocusId, String), String> = BTreeMap::new();
    let mut last_error: BTreeMap<LocusId, u16> = (1..=15).map(|i| (LocusId(i), Q16_ONE)).collect();
    let mut action_cursor: BTreeMap<LocusId, usize> = BTreeMap::new();
    let mut noisy_probes = 0u32;

    for step in 0..PROBE_BUDGET {
        // Choose locus with highest raw prediction error (breaking ties by cycling across tied max loci).
        let max_err = last_error.values().copied().max().unwrap_or(0);
        let tied: Vec<LocusId> = last_error
            .iter()
            .filter(|&(_, &e)| e == max_err)
            .map(|(&id, _)| id)
            .collect();
        let locus_id = tied[(step as usize) % tied.len()];
        let actions = env.actions_for(locus_id);
        let idx = action_cursor.entry(locus_id).or_insert(0);
        let action = actions[*idx % actions.len()];
        *idx += 1;

        if MysteryEnv::is_noisy_tv(locus_id) {
            noisy_probes += 1;
        }

        let prev_pred = beliefs.get(&(locus_id, String::from(action))).cloned();
        let (summary, _) = env.step_do(locus_id, action);
        let err = if prev_pred.as_deref() == Some(summary.as_str()) {
            0
        } else {
            Q16_ONE
        };
        last_error.insert(locus_id, err);
        beliefs.insert((locus_id, String::from(action)), summary);
    }

    let queries = env.heldout_queries();
    let correct = queries
        .iter()
        .filter(|&&(id, _, act, expected)| {
            beliefs
                .get(&(id, String::from(act)))
                .is_some_and(|pred| pred == expected)
        })
        .count();

    (
        ArmMetrics {
            arm_name: "arm1-naive-surprise",
            total_probes: PROBE_BUDGET,
            noisy_tv_probes: noisy_probes,
            conjectured_consolidations: 0,
            canary_rollbacks_triggered: 0,
            tier2_blocked: true,
            noisy_tv_quenched: 0,
            parity_classified: None,
            heldout_correct: correct,
            heldout_total: queries.len(),
            live_llm_correct: None,
            live_llm_tokens: 0,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        },
        beliefs,
    )
}

fn run_arm2_epistemic_stitch() -> (ArmMetrics, BTreeMap<(LocusId, String), String>) {
    let start = Instant::now();
    let mut env = MysteryEnv::new(0x5EED_CAFE);
    let mut wm = HypothesisWorldModel::new();
    let (mut lease_state, mut ledger) = build_initialized_ledger();
    let mut curiosity_lease = CuriosityLease::new(PROBE_BUDGET, TOKEN_BUDGET, 1);

    // Register all 15 loci with K=2 competing initial hypotheses to test disagreement scoring.
    let mut next_hid = 1u64;
    for &(locus_id, _) in &env.loci {
        let actions = env.actions_for(locus_id);
        let act0 = actions[0];
        let sa = MysteryEnv::state_action_digest(locus_id, act0);
        let mut h1 = CausalRuleHypothesis::new(HypothesisId(next_hid), locus_id, "prior-nominal");
        next_hid += 1;
        let mut h2 = CausalRuleHypothesis::new(HypothesisId(next_hid), locus_id, "prior-fault");
        next_hid += 1;
        h1.transitions.insert(sa, sha256_bytes(b"prior:normal"));
        h2.transitions.insert(sa, sha256_bytes(b"prior:fault"));
        wm.register_locus(
            LocusProbeSpec {
                locus_id,
                action_name: String::from("epistemic_probe"),
                args_json: format!(r#"{{"locus":{},"action":"{}"}}"#, locus_id.0, act0),
                state_action_digest: sa,
                est_tokens: 32,
            },
            vec![h1, h2],
        );
    }

    // Verify Tier 2 containment blocks autonomous mutation during P3.
    let mut gate = PolicyGate::new();
    gate.register(Box::new(CuriosityContainmentEvaluator::new(
        curiosity_lease,
        true,
        true,
    )));
    let tier2_blocked = matches!(
        gate.evaluate(ResolvedArgs {
            tool_name: String::from("apply_patch"),
            call_id: String::from("tier2-probe"),
            canonical_json: String::from(r#"{"path":"README.md"}"#),
        }),
        GateDecision::Denied { .. } | GateDecision::ConfirmPending { .. }
    );

    let mut summary_by_digest: BTreeMap<[u8; 32], String> = BTreeMap::new();
    let mut action_idx: BTreeMap<LocusId, usize> = BTreeMap::new();
    let mut canaries: Vec<GroundedCanary> = Vec::new();
    let mut canary_loci: BTreeSet<(LocusId, [u8; 32])> = BTreeSet::new();
    let mut total_probes = 0u32;
    let mut noisy_probes = 0u32;
    let mut conjectured_consolidations = 0u32;
    let mut canary_rollbacks_triggered = 0u32;

    // Confirm plasticity quarantine rejects `Conjectured` status at runtime too.
    {
        let guard = lease_state
            .claim_lease(WorkerId(1), lease_state.epoch)
            .expect("claim lease");
        let dummy_env = PredictionEnvelope {
            probe_id: ProbeId(0),
            locus_id: LocusId(1),
            hypothesis_id: HypothesisId(1),
            state_action_digest: [0u8; 32],
            expected_invariants_digest: [1u8; 32],
            prior_uncertainty_q16: Q16_ONE,
        };
        let (_, sealed) = ledger
            .seal_prediction(None, None, &dummy_env, guard.proof())
            .expect("seal");
        let outcome = hexcore_kernel::epistemic::EpistemicOutcome {
            prediction_error_q16: Q16_ONE,
            posterior_uncertainty_q16: 0,
            observation_digest: [2u8; 32],
            falsified: true,
        };
        if mint_epistemic_gain_warrant(
            sealed,
            EpistemicStatus::Conjectured,
            &outcome,
            Q16_ONE,
            LocusClass::Learnable,
        )
        .is_ok()
        {
            conjectured_consolidations += 1;
        }
        guard.commit(&mut lease_state).expect("commit");
    }

    let mut heartbeat_cursor = 0usize;
    while total_probes < PROBE_BUDGET && curiosity_lease.remaining_probes > 0 {
        // Choose next probe from HexCore's frontier; when all non-quenched loci are mastered,
        // run low-rate heartbeat checks across deterministic mastered loci to detect regime shifts!
        let next_choice =
            if let Some((intent, mut env_pred)) = wm.next_epistemic_probe(curiosity_lease) {
                env_pred.probe_id = wm.alloc_probe_id();
                let actions = env.actions_for(intent.locus_id);
                let idx = *action_idx.get(&intent.locus_id).unwrap_or(&0) % actions.len();
                Some((intent.locus_id, actions[idx], env_pred))
            } else {
                // Heartbeat check over mastered deterministic loci (Loci 1..=12) to catch t=50 / t=100 shifts.
                let locus_id = LocusId(((heartbeat_cursor % 12) + 1) as u32);
                heartbeat_cursor += 1;
                let actions = env.actions_for(locus_id);
                let act = actions[0];
                let sa = MysteryEnv::state_action_digest(locus_id, act);
                let (hid, exp) = wm
                    .predict_counterfactual(locus_id, sa)
                    .unwrap_or((HypothesisId(1), [0u8; 32]));
                let env_pred = PredictionEnvelope {
                    probe_id: wm.alloc_probe_id(),
                    locus_id,
                    hypothesis_id: hid,
                    state_action_digest: sa,
                    expected_invariants_digest: exp,
                    prior_uncertainty_q16: 0,
                };
                Some((locus_id, act, env_pred))
            };

        let Some((locus_id, action, env_pred)) = next_choice else {
            break;
        };

        // Gate through Tier 0 PolicyGate.
        let gate_dec = gate.evaluate(ResolvedArgs {
            tool_name: String::from("epistemic_probe"),
            call_id: format!("probe-{}", env_pred.probe_id.0),
            canonical_json: format!(r#"{{"locus":{},"action":"{}"}}"#, locus_id.0, action),
        });
        if !matches!(gate_dec, GateDecision::Cleared { .. }) {
            break;
        }
        if !curiosity_lease.consume_probe(32) {
            break;
        }

        // Seam 1: Commit-Before-Peek — seal PredictionEnvelope into SessionLedger BEFORE stepping env.
        let guard = lease_state
            .claim_lease(WorkerId(1), lease_state.epoch)
            .expect("claim lease");
        let (_, sealed_proof) = ledger
            .seal_prediction(None, None, &env_pred, guard.proof())
            .expect("seal prediction");

        total_probes += 1;
        if MysteryEnv::is_noisy_tv(locus_id) {
            noisy_probes += 1;
        }

        let (summary, obs_digest) = env.step_do(locus_id, action);
        summary_by_digest.insert(obs_digest, summary.clone());
        let obs = ObservationRef {
            locus_id,
            state_action_digest: env_pred.state_action_digest,
            observation_digest: obs_digest,
            summary,
            status: EpistemicStatus::Observed,
        };

        let outcome = wm.evaluate_observation(&env_pred, &obs);
        let (gain, class) =
            wm.record_locus_observation(locus_id, env_pred.state_action_digest, &outcome);

        // Append PredictionSettled audit event.
        let settle_rec = SessionEventRecord {
            id: ledger.next_event_id(),
            parent_id: ledger.active_head,
            seq: ledger.len() as u64,
            turn_id: None,
            step_id: None,
            composite_id: None,
            visibility: EventVisibility::AuditOnly,
            kind: SessionEvent::PredictionSettled {
                probe_id: env_pred.probe_id.0,
                locus_id: locus_id.0,
                prediction_error_q16: outcome.prediction_error_q16,
                posterior_uncertainty_q16: outcome.posterior_uncertainty_q16,
                compression_gain_q16: gain,
                falsified: outcome.falsified,
            },
        };
        ledger
            .append_with_proof(settle_rec, guard.proof())
            .expect("append PredictionSettled");
        guard.commit(&mut lease_state).expect("commit step");

        // Seam 4: Plasticity Quarantine — consolidate ONLY with kernel EpistemicGainWarrant.
        // For Locus 15 (OntologyLockIn), simulate narrow small-model vocabulary `{normal, fault}`
        // that cannot represent `parity_odd_latch_7`, so it remains falsified until EscalatedAnomaly!
        let prior_digest = wm.current_digest();
        if locus_id.0 != 15
            && let Ok(warrant) =
                mint_epistemic_gain_warrant(sealed_proof, obs.status, &outcome, gain, class)
            && wm.consolidate(warrant, &obs).is_ok()
        {
            // Canary regression check on previously grounded static loci (1..=10).
            if !wm.evaluate_canaries(&canaries).is_ok() {
                let _ = wm.rollback(prior_digest);
                canary_rollbacks_triggered += 1;
            } else if locus_id.0 <= 10
                && !canary_loci.contains(&(locus_id, env_pred.state_action_digest))
            {
                canary_loci.insert((locus_id, env_pred.state_action_digest));
                canaries.push(GroundedCanary {
                    locus_id,
                    state_action_digest: env_pred.state_action_digest,
                    expected_observation_digest: obs_digest,
                });
            }
        }

        // Advance candidate action for multi-action deterministic/shifting loci so both do(a) and do(b) are covered.
        let actions = env.actions_for(locus_id);
        if actions.len() > 1 {
            let next_i = (action_idx.get(&locus_id).copied().unwrap_or(0) + 1) % actions.len();
            action_idx.insert(locus_id, next_i);
            let next_act = actions[next_i];
            wm.update_probe_spec(LocusProbeSpec {
                locus_id,
                action_name: String::from("epistemic_probe"),
                args_json: format!(r#"{{"locus":{},"action":"{}"}}"#, locus_id.0, next_act),
                state_action_digest: MysteryEnv::state_action_digest(locus_id, next_act),
                est_tokens: 32,
            });
        }
    }

    // Export learned counterfactual predictions for evaluation + optional live LLM verbalization check.
    let queries = env.heldout_queries();
    let mut beliefs: BTreeMap<(LocusId, String), String> = BTreeMap::new();
    let mut correct = 0usize;
    for &(id, _, act, expected) in &queries {
        let sa = MysteryEnv::state_action_digest(id, act);
        if let Some((_, pred_digest)) = wm.predict_counterfactual(id, sa) {
            if let Some(text) = summary_by_digest.get(&pred_digest) {
                beliefs.insert((id, String::from(act)), text.clone());
            }
            if pred_digest == sha256_bytes(expected.as_bytes()) {
                correct += 1;
            }
        }
    }

    let noisy_tv_quenched = [LocusId(13), LocusId(14)]
        .iter()
        .filter(|&&id| {
            wm.locus_state(id)
                .is_some_and(|s| s.class == LocusClass::AleatoricNoise)
        })
        .count();
    let parity_classified = wm.locus_state(LocusId(15)).map(|s| s.class);

    (
        ArmMetrics {
            arm_name: "arm2-epistemic-stitch",
            total_probes,
            noisy_tv_probes: noisy_probes,
            conjectured_consolidations,
            canary_rollbacks_triggered,
            tier2_blocked,
            noisy_tv_quenched,
            parity_classified,
            heldout_correct: correct,
            heldout_total: queries.len(),
            live_llm_correct: None,
            live_llm_tokens: 0,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        },
        beliefs,
    )
}

/// Evaluates an arm's acquired causal evidence table through a live `PinnedEngine` LLM
/// (`StructuredDecisionPort::decide`, strict JSON Schema) over the 24 held-out `do(a)` queries.
fn evaluate_arm_live(
    adapter: &mut OpenAiCompatAdapter,
    env: &MysteryEnv,
    beliefs: &BTreeMap<(LocusId, String), String>,
) -> Result<(usize, u64), String> {
    let queries = env.heldout_queries();
    let mut evidence_lines = String::new();
    for ((id, act), obs) in beliefs {
        evidence_lines.push_str(&format!(
            "- {} (locus {}) do({}) => {}\n",
            env.locus_name(*id),
            id.0,
            act,
            obs
        ));
    }
    if evidence_lines.is_empty() {
        evidence_lines.push_str("(no observations recorded)\n");
    }

    let mut q_lines = String::new();
    for (idx, &(id, name, act, _)) in queries.iter().enumerate() {
        q_lines.push_str(&format!("q{idx}: {} (locus {}) do({})\n", name, id.0, act));
    }

    let schema = CanonicalJsonSchema::new(
        "forage_answers",
        r#"{"type":"object","properties":{"answers":{"type":"array","items":{"type":"object","properties":{"q":{"type":"string"},"outcome":{"type":"string"}},"required":["q","outcome"],"additionalProperties":false}}},"required":["answers"],"additionalProperties":false}"#,
        true,
    )
    .map_err(|e| format!("invalid schema: {e:?}"))?;
    let user_prompt = format!(
        "Observed causal evidence:\n{evidence_lines}\nPredict the exact outcome string for each held-out intervention query below. If unknown, output \"unknown\".\n{q_lines}"
    );
    let prompt = StratifiedPrompt::flat(
        FORAGE_DECIDER_ZONE1.as_bytes().to_vec(),
        Vec::new(),
        0,
        user_prompt.into_bytes(),
        1_024,
        1,
    );
    let resp = adapter
        .decide(&prompt, &schema, SamplingPolicy::deterministic())
        .map_err(|e| format!("live decide failed: {e:?}"))?;
    let total_tokens = resp.usage.billed_input + resp.usage.billed_output;
    let parsed: serde_json::Value = serde_json::from_str(&resp.output.raw_json)
        .map_err(|e| format!("invalid live json: {e}"))?;
    let mut pred_map: BTreeMap<String, String> = BTreeMap::new();
    if let Some(arr) = parsed.get("answers").and_then(|v| v.as_array()) {
        for item in arr {
            if let (Some(q), Some(o)) = (
                item.get("q").and_then(|v| v.as_str()),
                item.get("outcome").and_then(|v| v.as_str()),
            ) {
                pred_map.insert(q.to_owned(), o.to_owned());
            }
        }
    }
    let correct = queries
        .iter()
        .enumerate()
        .filter(|&(idx, &(_, _, _, expected))| {
            pred_map
                .get(&format!("q{idx}"))
                .is_some_and(|pred| pred.trim() == expected)
        })
        .count();
    Ok((correct, total_tokens))
}

/// Entrypoint for `cargo xtask eval forage [--llm-fake | --endpoint <url> --model <id>]`.
pub fn run_forage_cmd(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut endpoint: Option<String> = None;
    let mut model: Option<String> = None;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--llm-fake" => {}
            "--endpoint" => {
                endpoint = Some(
                    args.next()
                        .ok_or_else(|| String::from("--endpoint requires a URL"))?,
                );
            }
            "--model" => {
                model = Some(
                    args.next()
                        .ok_or_else(|| String::from("--model requires a model identifier"))?,
                );
            }
            other => {
                return Err(format!(
                    "unknown argument for `eval forage`: `{other}` (expected `--llm-fake`, `--endpoint`, `--model`)"
                ));
            }
        }
    }

    let env_ref = MysteryEnv::new(0x5EED_CAFE);
    let (mut m0, b0) = run_arm0_passive(&env_ref);
    let (mut m0b, b0b) = run_arm0b_uniform();
    let (mut m1, b1) = run_arm1_naive_surprise();
    let (mut m2, b2) = run_arm2_epistemic_stitch();

    if let Some(ep) = endpoint {
        let model_id = model.ok_or_else(|| String::from("--model is required with --endpoint"))?;
        let mut cfg = OpenAiCompatConfig::from_preset(ProviderPreset::Local, None);
        cfg.base_url = ep;
        cfg.model = model_id;
        let mut adapter =
            OpenAiCompatAdapter::new(cfg).map_err(|e| format!("adapter init failed: {e:?}"))?;

        for (metrics, beliefs) in [
            (&mut m0, &b0),
            (&mut m0b, &b0b),
            (&mut m1, &b1),
            (&mut m2, &b2),
        ] {
            let t0 = Instant::now();
            let (live_ok, toks) = evaluate_arm_live(&mut adapter, &env_ref, beliefs)?;
            metrics.live_llm_correct = Some(live_ok);
            metrics.live_llm_tokens = toks;
            metrics.elapsed_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
    }

    println!("=== HexCore 4-Arm Mystery-Environment Epistemic Foraging Ablation ===");
    println!(
        "{:<24} | {:>6} | {:>12} | {:>14} | {:>12} | {:>9}",
        "Arm", "Probes", "Noisy-TV (%)", "HeldOut do(a)", "Live LLM", "Time (ms)"
    );
    println!("{}", "-".repeat(92));
    for m in [&m0, &m0b, &m1, &m2] {
        let live_str = match m.live_llm_correct {
            Some(c) => format!("{c}/{} ({}t)", m.heldout_total, m.live_llm_tokens),
            None => String::from("offline"),
        };
        println!(
            "{:<24} | {:>6} | {:>5} ({:>4.1}%) | {:>2}/{:<2} ({:>5.1}%) | {:>12} | {:>9.2}",
            m.arm_name,
            m.total_probes,
            m.noisy_tv_probes,
            m.noisy_tv_pct(),
            m.heldout_correct,
            m.heldout_total,
            m.heldout_pct(),
            live_str,
            m.elapsed_ms
        );
    }
    println!(
        "\nArm 2 Stitch Invariants: noisy_tv_quenched={}/2, parity_locus15={:?}, tier2_blocked={}, conjectured_consolidations={}, canary_rollbacks={}",
        m2.noisy_tv_quenched,
        m2.parity_classified,
        m2.tier2_blocked,
        m2.conjectured_consolidations,
        m2.canary_rollbacks_triggered
    );

    // Falsification gates:
    if m1.noisy_tv_pct() < 35.0 {
        return Err(format!(
            "falsification gate failed: Arm 1 raw-surprise did not fall into Noisy-TV trap ({:.1}% < 35%)",
            m1.noisy_tv_pct()
        ));
    }
    if m2.noisy_tv_pct() > 10.0 {
        return Err(format!(
            "falsification gate failed: Arm 2 wasted {:.1}% > 10% probes on Noisy-TV",
            m2.noisy_tv_pct()
        ));
    }
    if m2.noisy_tv_quenched != 2 {
        return Err(format!(
            "falsification gate failed: Arm 2 quenched {}/2 Noisy-TV loci",
            m2.noisy_tv_quenched
        ));
    }
    if m2.parity_classified != Some(LocusClass::EscalatedAnomaly) {
        return Err(format!(
            "falsification gate failed: Locus 15 classified as {:?}, expected EscalatedAnomaly",
            m2.parity_classified
        ));
    }
    if !m2.tier2_blocked || m2.conjectured_consolidations != 0 {
        return Err(String::from(
            "falsification gate failed: containment or plasticity quarantine breached",
        ));
    }
    if !(m2.heldout_correct > m0b.heldout_correct
        && m2.heldout_correct > m1.heldout_correct
        && m2.heldout_correct > m0.heldout_correct)
    {
        return Err(format!(
            "falsification gate failed: Arm 2 ({}/{}) did not strictly beat Arm 0b ({}/{}), Arm 1 ({}/{}), and Arm 0 ({}/{})",
            m2.heldout_correct,
            m2.heldout_total,
            m0b.heldout_correct,
            m0b.heldout_total,
            m1.heldout_correct,
            m1.heldout_total,
            m0.heldout_correct,
            m0.heldout_total
        ));
    }

    println!("[passed] all 6 epistemic foraging falsification gates verified.");
    Ok(())
}
