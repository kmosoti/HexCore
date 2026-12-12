//! Long-running scientific conversation benchmark exercising `PersistentMemoryStore` (WAL +
//! bi-temporal graph + BM25 + 256-dim vectors) and `WakeSleepWorldModel` (Substrates A + B + C)
//! across a simulated process restart (`cargo xtask eval dialogue`).
//!
//! Runs a 5-turn rigorous scientific dialogue translating **Quantum Computing into Plain English**
//! (Superposition/Amplitudes -> Entanglement/No-Signaling -> Interference/Grover-Shor ->
//! Decoherence/No-Cloning/Surface Codes -> Post-Restart Sleep-Consolidated Synthesis) against
//! either `--llm-fake`, Fireworks (`--provider fireworks --model <id>`), or local `g15-01`
//! (`--provider local --endpoint http://10.77.0.2:8080/v1 --model <id>`).
//!
//! Time complexity: `O(T * (B_turn + Q * P + V * 256) + r * D^2)` over `T = 5` turns.
//! Space complexity: `O(E + T_triples + D^2)` bounded by `PersistentMemoryStore` and `WakeSleepWorldModel`.

use std::fs;
use std::time::Instant;

use hexcore_kernel::epistemic::EpistemicStatus;
use hexcore_kernel::json::Json;
use hexcore_memory::WakeSleepWorldModel;
use hexcore_ports::model::{
    CanonicalJsonSchema, SamplingPolicy, StratifiedPrompt, StructuredDecisionPort,
};
use hexcore_runtime::credentials::resolve_api_key_noninteractive;
use llm_openai_compat::{OpenAiCompatAdapter, OpenAiCompatConfig, ProviderPreset};

const DIALOGUE_ZONE1: &str = "You are a rigorous physicist translating quantum computing into clear, accurate plain English without dumbing down the math or repeating pop-science myths. Keep each JSON field concise (2-3 crisp sentences). Return strict JSON matching the schema.";

struct DialogueTurnSpec {
    id: &'static str,
    topic: &'static str,
    prompt: &'static str,
    required_concepts: &'static [&'static str],
    extracted_triples: &'static [(&'static str, &'static str, &'static str)],
}

const QUANTUM_TURNS: &[DialogueTurnSpec] = &[
    DialogueTurnSpec {
        id: "T1",
        topic: "Superposition & Complex Amplitudes",
        prompt: "Turn 1: Explain why a qubit state |psi> = alpha|0> + beta|1> (with |alpha|^2 + |beta|^2 = 1) is NOT 'both 0 and 1 at the same time' or a spinning coin. Translate complex probability amplitudes and phase into plain English.",
        required_concepts: &["amplitude", "phase", "probability"],
        extracted_triples: &[
            (
                "qubit",
                "uses",
                "complex probability amplitudes whose squared magnitudes sum to 1",
            ),
            (
                "superposition",
                "is_not",
                "a classical coin spinning between 0 and 1",
            ),
        ],
    },
    DialogueTurnSpec {
        id: "T2",
        topic: "Entanglement, Bell States & No-Signaling",
        prompt: "Turn 2: Building on complex amplitudes, explain the Bell state (|00> + |11>)/sqrt(2), why Bell's inequality rules out local hidden variables, and why entanglement cannot send faster-than-light messages—in plain English.",
        required_concepts: &["bell", "correlation", "light"],
        extracted_triples: &[
            (
                "entanglement",
                "produces",
                "non-classical joint correlations violating Bell inequality",
            ),
            (
                "entanglement",
                "cannot_send",
                "faster-than-light messages (no-signaling theorem)",
            ),
        ],
    },
    DialogueTurnSpec {
        id: "T3",
        topic: "Quantum Interference, Grover & Shor",
        prompt: "Turn 3: Explain how quantum algorithms actually get speedups via destructive interference canceling wrong answers and constructive interference amplifying right answers. Contrast Grover's quadratic sqrt(N) search with Shor's exponential period-finding in plain English.",
        required_concepts: &["interference", "grover", "shor"],
        extracted_triples: &[
            (
                "quantum_speedup",
                "comes_from",
                "destructive interference canceling wrong paths and amplifying right ones",
            ),
            (
                "grover_vs_shor",
                "contrasts",
                "quadratic sqrt(N) unstructured search vs exponential period-finding",
            ),
        ],
    },
    DialogueTurnSpec {
        id: "T4",
        topic: "Decoherence, No-Cloning & Surface-Code Error Correction",
        prompt: "Turn 4: Explain T1 relaxation vs T2 dephasing, why the no-cloning theorem forbids naive copying of qubits, and how surface-code syndrome measurements fix errors without reading the logical state—in plain English.",
        required_concepts: &["cloning", "syndrome", "decoherence"],
        extracted_triples: &[
            (
                "no_cloning_theorem",
                "forbids",
                "copying an arbitrary unknown quantum state",
            ),
            (
                "surface_code",
                "repairs_errors_via",
                "parity syndrome measurements without collapsing the logical qubit",
            ),
        ],
    },
];

fn dialogue_schema() -> Result<CanonicalJsonSchema, String> {
    CanonicalJsonSchema::new(
        "quantum_plain_english_turn",
        r#"{"type":"object","properties":{"plain_english":{"type":"string"},"core_mechanism":{"type":"string"},"myth_debunked":{"type":"string"},"key_terms":{"type":"array","items":{"type":"string"}}},"required":["plain_english","core_mechanism","myth_debunked","key_terms"],"additionalProperties":false}"#,
        true,
    )
    .map_err(|e| format!("invalid dialogue schema: {e:?}"))
}

fn call_turn(
    adapter: Option<&mut OpenAiCompatAdapter>,
    schema: &CanonicalJsonSchema,
    user_tail: &str,
    max_output_tokens: u32,
    attempt_id: u64,
) -> Result<(String, String, u64), String> {
    if let Some(live) = adapter {
        let prompt = StratifiedPrompt::flat(
            DIALOGUE_ZONE1.as_bytes().to_vec(),
            Vec::new(),
            0,
            user_tail.as_bytes().to_vec(),
            max_output_tokens,
            attempt_id,
        );
        let resp = live
            .decide(&prompt, schema, SamplingPolicy::deterministic())
            .map_err(|e| format!("dialogue decide failed: {e:?}"))?;
        let tokens = resp.usage.billed_input + resp.usage.billed_output;
        let parsed =
            Json::parse(&resp.output.raw_json).map_err(|e| format!("invalid turn json: {e}"))?;
        let plain = parsed
            .field("plain_english")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned();
        let mech = parsed
            .field("core_mechanism")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_owned();
        Ok((plain, mech, tokens))
    } else {
        // Offline deterministic fake turn for `$0` CI verification.
        let lower = user_tail.to_ascii_lowercase();
        let (plain, mech) = if lower.contains("turn 1") {
            (
                "A qubit stores complex probability amplitudes with phase; squaring them gives outcome probabilities.",
                "Complex amplitudes allow wave phase interference, unlike a spinning coin.",
            )
        } else if lower.contains("turn 2") {
            (
                "Bell states share joint correlation violating Bell inequalities, yet no faster-than-light message can be sent.",
                "Marginal outcomes stay random locally, preserving the no-signaling theorem.",
            )
        } else if lower.contains("turn 3") {
            (
                "Quantum algorithms use destructive interference to cancel wrong answers; Grover gives sqrt(N) search while Shor finds hidden periods exponentially faster.",
                "Amplitude amplification and Quantum Fourier Transform phase interference.",
            )
        } else if lower.contains("turn 4") {
            (
                "Decoherence (T1 energy loss, T2 phase drift) corrupts qubits; no-cloning prevents copying, so surface codes measure parity syndromes instead.",
                "Stabilizer syndrome checks detect bit/phase flips without measuring the logical state.",
            )
        } else {
            (
                "Complex amplitudes create phase interference (Grover/Shor), Bell correlations obey no-signaling (no FTL light messages), and surface-code syndromes defeat decoherence despite no-cloning.",
                "Unified plain-English quantum computing model synthesized from WAL memory.",
            )
        };
        Ok((plain.to_owned(), mech.to_owned(), 120))
    }
}

/// Entrypoint for `cargo xtask eval dialogue [--llm-fake | --provider fireworks|local --endpoint <url> --model <id>]`.
pub fn run_dialogue_cmd(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut provider: Option<String> = None;
    let mut endpoint: Option<String> = None;
    let mut model: Option<String> = None;
    let mut llm_fake = false;

    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--llm-fake" => llm_fake = true,
            "--provider" => {
                provider =
                    Some(args.next().ok_or_else(|| {
                        String::from("--provider requires `fireworks` or `local`")
                    })?);
            }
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
                return Err(format!("unknown argument for `eval dialogue`: `{other}`"));
            }
        }
    }

    let mut live_adapter = if llm_fake || (provider.is_none() && endpoint.is_none()) {
        None
    } else {
        let preset = ProviderPreset::parse(provider.as_deref().unwrap_or("local"))?;
        let api_key = resolve_api_key_noninteractive(preset)
            .map_err(|e| format!("credential resolution failed: {e}"))?;
        let mut cfg = OpenAiCompatConfig::from_preset(preset, api_key);
        if let Some(ep) = endpoint {
            cfg.base_url = ep;
        }
        if let Some(m) = model {
            cfg.model = m;
        }
        Some(OpenAiCompatAdapter::new(cfg).map_err(|e| format!("adapter init failed: {e:?}"))?)
    };

    let schema = dialogue_schema()?;
    let wal_dir = std::env::temp_dir().join(format!("hexcore-qc-dialogue-{}", std::process::id()));
    let _ = fs::remove_dir_all(&wal_dir);
    let wal_path = wal_dir.join("quantum_memory.wal");

    let start_all = Instant::now();
    let mut total_tokens = 0u64;
    let mut concept_hits = 0usize;
    let mut concept_total = 0usize;

    println!("=== HexCore Quantum Computing Plain-English Scientific Dialogue ===");
    println!(
        "Backend: {}",
        if live_adapter.is_some() {
            provider.as_deref().unwrap_or("live")
        } else {
            "llm-fake (offline)"
        }
    );

    // Phase 1: Wake turns T1..T4 writing to PersistentMemoryStore + WakeSleepWorldModel.
    {
        let mut ws =
            WakeSleepWorldModel::open(&wal_path).map_err(|e| format!("open WAL failed: {e}"))?;

        // Seed an unverified myth (`Conjectured`) to verify Sleep Manage Loop prunes it!
        ws.memory
            .stage_triple(
                "entanglement",
                "transmits",
                "faster-than-light telepathy",
                1,
                EpistemicStatus::Conjectured,
                5_000,
                0,
            )
            .map_err(|e| format!("stage myth failed: {e}"))?;

        for (idx, spec) in QUANTUM_TURNS.iter().enumerate() {
            let epoch = (idx + 1) as u64;
            let recall = ws.recall_grounded(spec.topic, 3);
            let mut prompt_tail = String::new();
            if !recall.is_empty() {
                prompt_tail.push_str("Grounded prior memory:\n");
                for hit in &recall {
                    prompt_tail.push_str(&format!("- {}\n", hit.summary));
                }
                prompt_tail.push('\n');
            }
            prompt_tail.push_str(spec.prompt);

            let t0 = Instant::now();
            let (plain, mech, toks) =
                call_turn(live_adapter.as_mut(), &schema, &prompt_tail, 2_048, epoch)?;
            total_tokens += toks;

            let combined = format!("{plain} {mech}").to_ascii_lowercase();
            let matched = spec
                .required_concepts
                .iter()
                .filter(|&&kw| combined.contains(kw))
                .count();
            concept_hits += matched;
            concept_total += spec.required_concepts.len();

            let seq = ws
                .memory
                .append_episodic(
                    "qc-session",
                    epoch,
                    "assistant",
                    &plain,
                    EpistemicStatus::Observed,
                )
                .map_err(|e| format!("append episodic failed: {e}"))?;
            for &(s, p, o) in spec.extracted_triples {
                ws.memory
                    .stage_triple(s, p, o, epoch, EpistemicStatus::Verified, 62_000, seq)
                    .map_err(|e| format!("stage triple failed: {e}"))?;
            }

            println!(
                "\n[{}] {} ({}t, {:.0}ms, concepts {}/{}):\n  Plain English: {}\n  Mechanism: {}",
                spec.id,
                spec.topic,
                toks,
                t0.elapsed().as_secs_f64() * 1000.0,
                matched,
                spec.required_concepts.len(),
                plain,
                mech
            );
        }

        // Sleep Phase: consolidate WAL, prune stale Conjectured myth, distill rank-8 slow adapter!
        let sleep_report = ws
            .run_sleep_consolidation(20, 5, &[])
            .map_err(|e| format!("sleep consolidation failed: {e}"))?;
        println!(
            "\n--- Sleep Consolidation Complete ---\n  grounded_traces_distilled={}, adapter_rank={}, decayed_conjectures_pruned={}, wal_records={}, lora_jsonl_rows={}",
            sleep_report.grounded_traces_distilled,
            sleep_report.adapter_rank,
            sleep_report.manage_report.decayed_conjectures_pruned,
            sleep_report.manage_report.wal_compacted_records,
            sleep_report.lora_jsonl_lines.len()
        );
        if sleep_report.manage_report.decayed_conjectures_pruned == 0 {
            return Err(String::from(
                "sleep consolidation failed to prune stale Conjectured myth",
            ));
        }
    } // <--- Drop entire in-memory WakeSleepWorldModel (simulated process restart!)

    // Phase 2: Fresh reload strictly from WAL on disk -> Turn 5 cross-restart synthesis!
    let reloaded =
        WakeSleepWorldModel::open(&wal_path).map_err(|e| format!("reload WAL failed: {e}"))?;
    let recalled = reloaded.recall_grounded(
        "complex amplitudes Bell no-signaling interference Grover Shor no-cloning surface code syndrome",
        8,
    );
    let mut synth_prompt = String::from(
        "Turn 5 (Post-Restart Synthesis — fresh process reloaded from HexCore WAL memory):\nGrounded memories recalled from disk:\n",
    );
    for hit in &recalled {
        synth_prompt.push_str(&format!("- {}\n", hit.summary));
    }
    synth_prompt.push_str(
        "\nUsing ONLY the recalled grounded memories above, give a single plain-English synthesis connecting: (1) complex amplitudes, (2) Bell no-signaling, (3) destructive interference (Grover/Shor), and (4) no-cloning + surface-code syndromes.",
    );

    let t5 = Instant::now();
    let (plain5, mech5, toks5) =
        call_turn(live_adapter.as_mut(), &schema, &synth_prompt, 2_048, 5)?;
    total_tokens += toks5;
    let combined5 = format!("{plain5} {mech5}").to_ascii_lowercase();
    let synth_keywords = ["amplitude", "bell", "interference", "cloning"];
    let synth_hits = synth_keywords
        .iter()
        .filter(|&&kw| combined5.contains(kw))
        .count();
    concept_hits += synth_hits;
    concept_total += synth_keywords.len();

    println!(
        "\n[T5] Post-Restart Cross-Session Synthesis ({}t, {:.0}ms, recall_hits={}, synth_concepts {}/{}):\n  Plain English: {}\n  Mechanism: {}",
        toks5,
        t5.elapsed().as_secs_f64() * 1000.0,
        recalled.len(),
        synth_hits,
        synth_keywords.len(),
        plain5,
        mech5
    );
    // Compute FAMA (Forgetting-Aware Memory Accuracy) in Q0.16:
    // rewards retaining grounded triples across restart while actively ejecting decayed Conjectured myths.
    let myth_check = reloaded.recall_grounded("faster-than-light telepathy", 4);
    let myth_ejected = !myth_check
        .iter()
        .any(|h| h.summary.to_ascii_lowercase().contains("telepathy"));
    let retention_q16 =
        ((concept_hits as u64) * 65_535 / (concept_total.max(1) as u64)).min(65_535) as u16;
    let ejection_q16: u16 = if myth_ejected { 65_535 } else { 0 };
    let fama_q16 = if retention_q16 == 0 || ejection_q16 == 0 {
        0
    } else {
        ((2 * u64::from(retention_q16) * u64::from(ejection_q16))
            / (u64::from(retention_q16) + u64::from(ejection_q16))) as u16
    };

    println!(
        "\n--- Dialogue Summary: concepts={}/{}, fama_q16={}, myth_ejected={}, total_tokens={}, total_wall={:.2}s ---",
        concept_hits,
        concept_total,
        fama_q16,
        myth_ejected,
        total_tokens,
        start_all.elapsed().as_secs_f64()
    );

    let _ = fs::remove_dir_all(&wal_dir);
    if recalled.is_empty() || synth_hits < 3 || !myth_ejected {
        return Err(format!(
            "cross-restart synthesis gate failed: recalled={}, synth_hits={}/{}",
            recalled.len(),
            synth_hits,
            synth_keywords.len()
        ));
    }
    println!("[passed] persistent WAL + wake-sleep quantum computing dialogue verified.");
    Ok(())
}
