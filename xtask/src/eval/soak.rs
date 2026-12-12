//! Concurrent 50-task `FARM_TASKS` and JSONL manifest A/B soak runner (`cargo xtask eval soak`).
//!
//! Invokes `hexcore_runtime::SessionDriver` and `hexcore_runtime::credentials`
//! directly with zero duplicated `kernel::step` or credential logic.
//!
//! Time complexity: `O(N * T * (B_sse + B_slice))` across `N` work items, `T` turns,
//! streamed SSE bytes `B_sse`, and workspace slice bytes `B_slice`.
//! Space complexity: `O(C * (Q_arena + Q_spill + T * B_msg))` across `C` concurrent workers.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use hexcore_kernel::context::{ConvergencePolicy, ModelDialect};
use hexcore_kernel::json::push_json_escaped;
use hexcore_kernel::telemetry::TokenBreakdown;
use hexcore_ports::model::ToolSpec;
use hexcore_ports::telemetry::{NoopTelemetryPort, TelemetryPort};
use hexcore_runtime::{
    ExtraToolHandler, ExtraToolOutput, ModelRouter, NeurosymbolicArm, SessionConfig, SessionDriver,
    SessionOutcome, canonicalize_repos, config, credentials,
};
use llm_fake::{FakeLlmAdapter, FakeToolCall, FakeTurnScript};
use llm_openai_compat::{
    OpenAiCompatAdapter, OpenAiCompatConfig, ProviderPreset, RetryPolicy, ServiceTier, SpotFallback,
};
use telemetry_fabrico11y::{FabricSpindlePipeline, resolve_spindle_socket};

use super::catalog::{WorkItemSpec, catalog_tool_specs, execute_catalog_tool, load_work_items};

const CATALOG_SYSTEM_PROMPT: &str = "\
You are a principal platform/infrastructure engineer and systems philosopher running inside HexCore. \
For every task, call at least two of your available tools across turns before giving your final answer. \
Write a direct, mechanism-first synthesis with concrete failure modes, invariants, and trade-offs.";

const AUDIT_SYSTEM_PROMPT: &str = "\
You are a principal systems auditor running inside HexCore. \
First call `inspect_work_item` to retrieve target metadata and `seed_paths`. \
Then use `read_batch` (up to 4 files at once) and `search_files` to inspect `seed_paths` and key modules together, \
passing plain literal keywords to `search_literals` or bounded regex to `search_regex`. \
Complete your repository inspection within 4 to 6 turns so you reserve a final turn to write a thorough report citing exact `<alias>:<relative_path>` files. \
Synthesize: (a) Implemented Mechanisms Verified, (b) Spec-vs-Code Gaps / Failure Modes, (c) Quantitative Bounds / Invariants, and (d) Falsifiable Next Checks.";

const GROUNDED_TRANSDUCER_SYSTEM_PROMPT: &str = "\
You are a principal systems auditor running inside HexCore in grounded zero-tool synthesis mode. \
No tools are available; all verified source excerpts and symbolic blackboard facts are already provided in the prompt. \
Never emit tool invocations (`read_batch`, `read_slice`, `inspect_work_item`) or XML tool-invocation markup. \
Cite ONLY verified `<alias>:<relative_path>` files and real symbols present in the grounded evidence. \
If a requested symbol or behavior is absent from the provided evidence, explicitly state that it was not observed rather than guessing. \
Synthesize concisely: (a) Implemented Mechanisms Verified, (b) Spec-vs-Code Gaps / Failure Modes, (c) Quantitative Bounds / Invariants, and (d) Falsifiable Next Checks.";

/// Configuration for `cargo xtask eval soak`.
pub struct SoakRunConfig {
    pub llm_fake: bool,
    pub provider: Option<ProviderPreset>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub service_tier: Option<ServiceTier>,
    pub spot_fallback: Option<SpotFallback>,
    pub max_retries: Option<u32>,
    pub out_path: String,
    pub manifest: Option<String>,
    pub repos: Vec<(String, String)>,
    pub reports_dir: Option<String>,
    pub convergence_policy: Option<ConvergencePolicy>,
    pub limit: usize,
    pub concurrency: usize,
    pub max_turns: usize,
    pub budget_usd: f64,
    pub fabric_socket: Option<String>,
    pub no_fabric: bool,
    pub allow_write: bool,
    pub usable_input_tokens: Option<u64>,
    pub max_output_tokens: Option<u32>,
    pub neurosymbolic_arm: NeurosymbolicArm,
}

/// Summary of a completed `cargo xtask eval soak` batch.
#[derive(Debug, Clone)]
pub struct SoakSummary {
    pub completed: usize,
    pub failed: usize,
    pub skipped_budget: usize,
    pub total_turns: u64,
    pub total_tool_calls: u64,
    pub total_input_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_output_tokens: u64,
    pub total_reasoning_tokens: u64,
    pub spent_nusd: u64,
    pub wall_ms: u128,
    pub telemetry_accepted: u64,
    pub verified_citations: u64,
    pub invalid_citations: u64,
    pub verified_symbols: u64,
    pub ungrounded_symbols: u64,
    pub model_inefficiency_hits: u64,
    pub harness_inefficiency_hits: u64,
}

struct SoakTaskRecord {
    item: WorkItemSpec,
    correlation_id: String,
    run_id: String,
    outcome: SessionOutcome,
}

struct SoakExtraTools<'a> {
    item: &'a WorkItemSpec,
    repos: &'a BTreeMap<String, PathBuf>,
    grounded: bool,
}

impl ExtraToolHandler for SoakExtraTools<'_> {
    fn tool_specs(&self) -> Vec<ToolSpec> {
        if self.grounded {
            vec![ToolSpec {
                name: String::from("inspect_work_item"),
                description: String::from(
                    "Returns full structured metadata for the active work item (id, domain, source_ref, target repo alias, seed_paths, and full objective).",
                ),
                parameters_json: String::from(
                    "{\"type\":\"object\",\"properties\":{},\"required\":[]}",
                ),
            }]
        } else {
            catalog_tool_specs()
        }
    }

    fn execute(&mut self, tool_name: &str, args_json: &str) -> Option<ExtraToolOutput> {
        if self.grounded && tool_name == "inspect_work_item" {
            let mut out = String::from("{\"ok\":true,\"id\":");
            push_json_escaped(&mut out, &self.item.id);
            out.push_str(",\"domain\":");
            push_json_escaped(&mut out, &self.item.domain);
            if let Some(src) = &self.item.source_ref {
                out.push_str(",\"source_ref\":");
                push_json_escaped(&mut out, src);
            }
            if let Some(r) = &self.item.repo {
                out.push_str(",\"repo\":");
                push_json_escaped(&mut out, r);
            }
            out.push_str(",\"available_repos\":[");
            for (idx, alias) in self.repos.keys().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                push_json_escaped(&mut out, alias);
            }
            out.push_str("],\"seed_paths\":[");
            for (idx, p) in self.item.seed_paths.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                push_json_escaped(&mut out, p);
            }
            out.push_str("],\"prompt\":");
            push_json_escaped(&mut out, &self.item.prompt);
            out.push('}');
            return Some(ExtraToolOutput {
                result_json: out,
                ok: true,
                schema_error: false,
            });
        }
        if !self.grounded
            && matches!(
                tool_name,
                "lookup_invariant"
                    | "calc_budget_or_scale"
                    | "verify_policy_probe"
                    | "record_finding"
            )
        {
            let (result_json, ok) = execute_catalog_tool(tool_name, args_json);
            return Some(ExtraToolOutput {
                result_json,
                ok,
                schema_error: false,
            });
        }
        None
    }
}

/// CLI entrypoint for `cargo xtask eval soak`.
pub fn run_soak_cmd(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut cfg = SoakRunConfig {
        llm_fake: false,
        provider: None,
        base_url: None,
        model: None,
        service_tier: None,
        spot_fallback: None,
        max_retries: None,
        out_path: String::from("hexcore-soak.jsonl"),
        manifest: None,
        repos: Vec::new(),
        reports_dir: None,
        convergence_policy: None,
        limit: 50,
        concurrency: 4,
        max_turns: 6,
        budget_usd: 1.00,
        fabric_socket: None,
        no_fabric: false,
        allow_write: false,
        usable_input_tokens: None,
        max_output_tokens: None,
        neurosymbolic_arm: NeurosymbolicArm::BASELINE,
    };

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--llm-fake" => cfg.llm_fake = true,
            "--no-fabric" => cfg.no_fabric = true,
            "--allow-write" => cfg.allow_write = true,
            "--provider" => {
                let raw = args
                    .next()
                    .ok_or("--provider requires `fireworks` or `local`")?;
                cfg.provider = Some(ProviderPreset::parse(&raw)?);
            }
            "--base-url" => {
                cfg.base_url = Some(args.next().ok_or("--base-url requires a URL")?);
            }
            "--model" => {
                cfg.model = Some(args.next().ok_or("--model requires a model identifier")?);
            }
            "--service-tier" => {
                let raw = args
                    .next()
                    .ok_or("--service-tier requires `standard`, `spot`, or `priority`")?;
                cfg.service_tier = Some(ServiceTier::parse(&raw)?);
            }
            "--spot-fallback" => {
                let raw = args
                    .next()
                    .ok_or("--spot-fallback requires `none` or `standard`")?;
                cfg.spot_fallback = Some(SpotFallback::parse(&raw)?);
            }
            "--max-retries" => {
                let raw = args.next().ok_or("--max-retries requires an integer")?;
                cfg.max_retries = Some(
                    raw.parse::<u32>()
                        .map_err(|_| format!("invalid --max-retries `{raw}`"))?,
                );
            }
            "--out" => {
                cfg.out_path = args.next().ok_or("--out requires a file path")?;
            }
            "--manifest" => {
                cfg.manifest = Some(args.next().ok_or("--manifest requires a JSONL path")?);
            }
            "--repo" => {
                let spec = args.next().ok_or("--repo requires `<alias>=<directory>`")?;
                let (alias, dir) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("invalid --repo `{spec}`; expected `<alias>=<dir>`"))?;
                if alias.trim().is_empty() || dir.trim().is_empty() {
                    return Err(format!(
                        "invalid --repo `{spec}`; alias and directory must be non-empty"
                    ));
                }
                cfg.repos
                    .push((alias.trim().to_owned(), dir.trim().to_owned()));
            }
            "--reports-dir" => {
                cfg.reports_dir = Some(
                    args.next()
                        .ok_or("--reports-dir requires a directory path")?,
                );
            }
            "--convergence-policy" => {
                let raw = args.next().ok_or(
                    "--convergence-policy requires `auto`, `two-stage-escalation`, `tool-result-notice`, `tool-choice-none`, or `prose-user-notice`",
                )?;
                let trimmed = raw.trim();
                if trimmed == "auto" {
                    cfg.convergence_policy = None;
                } else {
                    cfg.convergence_policy =
                        Some(ConvergencePolicy::parse(trimmed).map_err(str::to_owned)?);
                }
            }
            "--limit" => {
                let raw = args.next().ok_or("--limit requires a positive integer")?;
                cfg.limit = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --limit `{raw}`"))?;
                if cfg.limit == 0 {
                    return Err(String::from("--limit must be >= 1"));
                }
            }
            "--concurrency" => {
                let raw = args
                    .next()
                    .ok_or("--concurrency requires a positive integer")?;
                cfg.concurrency = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --concurrency `{raw}`"))?;
                if cfg.concurrency == 0 {
                    return Err(String::from("--concurrency must be >= 1"));
                }
            }
            "--max-turns" => {
                let raw = args
                    .next()
                    .ok_or("--max-turns requires a positive integer")?;
                cfg.max_turns = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-turns `{raw}`"))?;
                if cfg.max_turns == 0 {
                    return Err(String::from("--max-turns must be >= 1"));
                }
            }
            "--budget-usd" => {
                let raw = args.next().ok_or("--budget-usd requires a dollar amount")?;
                let parsed = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --budget-usd `{raw}`"))?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(String::from(
                        "--budget-usd must be a positive finite number",
                    ));
                }
                cfg.budget_usd = parsed;
            }
            "--fabric-socket" => {
                cfg.fabric_socket = Some(
                    args.next()
                        .ok_or("--fabric-socket requires a socket path")?,
                );
            }
            "--arm" => {
                let raw = args.next().ok_or(
                    "--arm requires `baseline`, `cegis`, `blackboard`, `search`, `cegis+blackboard`, `grounded-transducer`, or `full`",
                )?;
                cfg.neurosymbolic_arm = parse_neurosymbolic_arm(&raw)?;
            }
            "--usable-input-tokens" => {
                let raw = args
                    .next()
                    .ok_or("--usable-input-tokens requires a positive integer >= 1024")?;
                let parsed = raw
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --usable-input-tokens `{raw}`"))?;
                if parsed < 1_024 {
                    return Err(String::from("--usable-input-tokens must be >= 1024"));
                }
                cfg.usable_input_tokens = Some(parsed);
            }
            "--max-output-tokens" => {
                let raw = args
                    .next()
                    .ok_or("--max-output-tokens requires a positive integer >= 1")?;
                let parsed = raw
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --max-output-tokens `{raw}`"))?;
                if parsed == 0 {
                    return Err(String::from("--max-output-tokens must be >= 1"));
                }
                cfg.max_output_tokens = Some(parsed);
            }
            other => return Err(format!("unknown argument for `eval soak`: `{other}`")),
        }
    }

    let out_display = cfg.out_path.clone();
    let budget_limit = cfg.budget_usd;
    let (summary, fabric_active) = run_soak(cfg)?;

    let cache_pct = if summary.total_input_tokens == 0 {
        0.0
    } else {
        (summary.total_cached_tokens as f64 / summary.total_input_tokens as f64) * 100.0
    };
    let spent_usd = summary.spent_nusd as f64 / 1_000_000_000.0;
    let tok_s = if summary.wall_ms == 0 {
        0.0
    } else {
        summary.total_output_tokens as f64 / (summary.wall_ms as f64 / 1_000.0)
    };
    println!("=== HexCore Knowledge-Work Soak Receipt ===");
    println!("  dataset_jsonl  = {out_display}");
    println!(
        "  tasks          = completed={} failed={} skipped_budget={}",
        summary.completed, summary.failed, summary.skipped_budget
    );
    println!(
        "  trajectory     = turns={} tool_calls={} citations={}/{} symbols={}/{}",
        summary.total_turns,
        summary.total_tool_calls,
        summary.verified_citations,
        summary.invalid_citations,
        summary.verified_symbols,
        summary.ungrounded_symbols
    );
    println!(
        "  tokens         = input={} cached={} ({cache_pct:.1}%) output={} reasoning={}",
        summary.total_input_tokens,
        summary.total_cached_tokens,
        summary.total_output_tokens,
        summary.total_reasoning_tokens
    );
    println!(
        "  inefficiencies = model={} harness={}",
        summary.model_inefficiency_hits, summary.harness_inefficiency_hits
    );
    println!(
        "  performance    = wall={:.2}s agg_throughput={tok_s:.1} out_tok/s",
        summary.wall_ms as f64 / 1_000.0
    );
    println!("  spend          = ${spent_usd:.6} / limit=${budget_limit:.6}");
    if fabric_active {
        println!("  fabric_o11y    = accepted={}", summary.telemetry_accepted);
    } else {
        println!("  fabric_o11y    = disabled");
    }

    if summary.failed > 0 {
        return Err(format!("{} soak task(s) failed", summary.failed));
    }
    Ok(())
}

/// Executes concurrent multi-turn soak tasks through [`SessionDriver`].
pub fn run_soak(cfg: SoakRunConfig) -> Result<(SoakSummary, bool), String> {
    let t_suite = Instant::now();
    let saved = config::default_config_path()
        .and_then(|p| config::load_config(&p))
        .unwrap_or_default();

    let (telemetry, fabric_active): (Arc<dyn TelemetryPort>, bool) = if cfg.no_fabric {
        (Arc::new(NoopTelemetryPort), false)
    } else if let Some(sock) = resolve_spindle_socket(cfg.fabric_socket.as_deref()) {
        match FabricSpindlePipeline::connect(&sock, "hexcore-eval-soak") {
            Ok(pipeline) => {
                eprintln!(
                    "FabricO11y telemetry active: hexcore-eval-soak -> {}",
                    pipeline.socket().display()
                );
                (Arc::new(pipeline), true)
            }
            Err(err) => {
                if cfg.fabric_socket.is_some() {
                    return Err(err);
                }
                eprintln!("FabricO11y unavailable (continuing without telemetry): {err}");
                (Arc::new(NoopTelemetryPort), false)
            }
        }
    } else {
        (Arc::new(NoopTelemetryPort), false)
    };

    let preset = cfg
        .provider
        .or(saved.provider)
        .unwrap_or(ProviderPreset::Fireworks);
    let inherit_saved = cfg.provider.is_none() || saved.provider == Some(preset);
    let api_key = if cfg.llm_fake {
        None
    } else {
        credentials::resolve_api_key_noninteractive(preset)?
    };
    let mut adapter_cfg = OpenAiCompatConfig::from_preset(preset, api_key);
    if let Some(url) = cfg
        .base_url
        .or_else(|| inherit_saved.then_some(saved.base_url).flatten())
    {
        adapter_cfg.base_url = url;
    }
    if let Some(model) = cfg
        .model
        .or_else(|| inherit_saved.then_some(saved.model).flatten())
    {
        adapter_cfg.model = model;
    }
    adapter_cfg.service_tier = cfg
        .service_tier
        .or_else(|| inherit_saved.then_some(saved.service_tier).flatten())
        .unwrap_or(ServiceTier::Standard);
    adapter_cfg.retry_policy = RetryPolicy {
        max_capacity_retries: cfg.max_retries.or(saved.max_retries).unwrap_or(3),
        spot_fallback: cfg
            .spot_fallback
            .or(saved.spot_fallback)
            .unwrap_or(SpotFallback::None),
        ..RetryPolicy::default()
    };

    let out_path = Path::new(&cfg.out_path);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(out_path)
        .map_err(|e| format!("failed to open {}: {e}", out_path.display()))?;
    let out_file = Arc::new(Mutex::new(file));

    let reports_dir = cfg.reports_dir.as_ref().map(PathBuf::from);
    if let Some(dir) = &reports_dir {
        fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create reports dir {}: {e}", dir.display()))?;
    }

    let repos = Arc::new(canonicalize_repos(&cfg.repos)?);
    let grounded = !repos.is_empty();
    let default_repo = cfg
        .repos
        .first()
        .map(|(alias, _)| alias.clone())
        .unwrap_or_else(|| String::from("repo"));
    let items: Arc<Vec<WorkItemSpec>> =
        Arc::new(load_work_items(cfg.manifest.as_deref(), cfg.limit)?);
    let count = items.len();
    let next_idx = Arc::new(AtomicUsize::new(0));
    let spent_nusd = Arc::new(AtomicU64::new(0));
    let limit_nusd = if cfg.budget_usd.is_finite() && cfg.budget_usd > 0.0 {
        (cfg.budget_usd * 1_000_000_000.0) as u64
    } else {
        0
    };
    let batch_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let model_id = adapter_cfg.model.clone();
    let provider_label = adapter_cfg.base_url.clone();
    let tier_label = adapter_cfg
        .service_tier
        .wire_value()
        .unwrap_or("standard")
        .to_owned();
    let dialect = if cfg.llm_fake {
        ModelDialect::generic()
    } else {
        hexcore_runtime::catalog::resolve_model_dialect(&provider_label, &model_id)
    };
    let transducer_batch = cfg
        .neurosymbolic_arm
        .contains(NeurosymbolicArm::GROUNDED_TRANSDUCER);
    let max_output_tokens = cfg
        .max_output_tokens
        .or_else(|| {
            (!transducer_batch && inherit_saved)
                .then_some(saved.max_tokens)
                .flatten()
        })
        .unwrap_or(0);
    let pricing = hexcore_runtime::catalog::default_pricing_for_model(&model_id);
    let workers = cfg.concurrency.max(1).min(count.max(1));
    let results = Arc::new(Mutex::new(Vec::<SoakTaskRecord>::with_capacity(count)));

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let items = Arc::clone(&items);
            let next_idx = Arc::clone(&next_idx);
            let spent_nusd = Arc::clone(&spent_nusd);
            let out_file = Arc::clone(&out_file);
            let results = Arc::clone(&results);
            let repos = Arc::clone(&repos);
            let reports_dir = reports_dir.clone();
            let telemetry = Arc::clone(&telemetry);
            let adapter_cfg = clone_compat_cfg(&adapter_cfg);
            let provider_label = provider_label.clone();
            let model_id = model_id.clone();
            let tier_label = tier_label.clone();
            let default_repo = default_repo.clone();

            scope.spawn(move || {
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= items.len() {
                        break;
                    }
                    let item = items[idx].clone();
                    let correlation_id = format!("corr-{batch_ts}-{}", item.id);
                    let run_id = format!("hexcore-soak-{batch_ts}-{}", item.id);
                    let transducer_mode = cfg
                        .neurosymbolic_arm
                        .contains(NeurosymbolicArm::GROUNDED_TRANSDUCER);
                    let sys_prompt = if grounded && transducer_mode {
                        GROUNDED_TRANSDUCER_SYSTEM_PROMPT
                    } else if grounded {
                        AUDIT_SYSTEM_PROMPT
                    } else {
                        CATALOG_SYSTEM_PROMPT
                    };
                    let mut session_cfg = SessionConfig::new(
                        item.id.clone(),
                        sys_prompt,
                        item.prompt.clone(),
                        provider_label.clone(),
                        model_id.clone(),
                        cfg.max_turns,
                        max_output_tokens,
                        (*repos).clone(),
                        cfg.allow_write,
                        cfg.llm_fake,
                    );
                    session_cfg.work_item_id = (idx + 1) as u128;
                    session_cfg.correlation_id = correlation_id.clone();
                    session_cfg.run_id = run_id.clone();
                    session_cfg.domain = item.domain.clone();
                    session_cfg.source_ref = item.source_ref.clone();
                    session_cfg.service_tier_label = tier_label.clone();
                    session_cfg.dialect = dialect;
                    session_cfg.convergence_override = cfg.convergence_policy;
                    session_cfg.pricing = pricing;
                    session_cfg.limit_nusd = limit_nusd;
                    if let Some(cap) = cfg.usable_input_tokens {
                        session_cfg.usable_input_tokens = cap;
                    }
                    session_cfg.neurosymbolic_arm = cfg.neurosymbolic_arm;
                    session_cfg.seed_paths = item.seed_paths.clone();

                    let mut extra = SoakExtraTools {
                        item: &item,
                        repos: &repos,
                        grounded,
                    };

                    let outcome = if cfg.llm_fake {
                        let mut fake = build_fake_item_adapter(&item, grounded, &default_repo);
                        let mut router = ModelRouter::new(&mut fake);
                        SessionDriver::run(
                            &mut router,
                            &session_cfg,
                            &spent_nusd,
                            &*telemetry,
                            Some(&mut extra),
                            None,
                        )
                    } else {
                        match OpenAiCompatAdapter::new(clone_compat_cfg(&adapter_cfg)) {
                            Ok(mut adapter) => {
                                let mut decider_adapter = if transducer_mode {
                                    OpenAiCompatAdapter::new(clone_compat_cfg(&adapter_cfg)).ok()
                                } else {
                                    None
                                };
                                let mut router = ModelRouter::new(&mut adapter);
                                if let Some(dec) = decider_adapter.as_mut() {
                                    router.decider = Some(dec);
                                }
                                SessionDriver::run(
                                    &mut router,
                                    &session_cfg,
                                    &spent_nusd,
                                    &*telemetry,
                                    Some(&mut extra),
                                    None,
                                )
                            }
                            Err(err) => SessionOutcome {
                                status: "error",
                                custody: dialect.custody.as_str(),
                                fidelity: dialect.fidelity.as_str(),
                                convergence_policy: cfg
                                    .convergence_policy
                                    .unwrap_or(dialect.convergence_policy)
                                    .as_str(),
                                turns: 0,
                                tool_calls: 0,
                                tokens: TokenBreakdown::default(),
                                verified_citations: 0,
                                ungrounded_citations: 0,
                                invalid_citations: 0,
                                verified_symbols: 0,
                                ungrounded_symbols: 0,
                                model_inefficiencies: Vec::new(),
                                harness_inefficiencies: Vec::new(),
                                trajectory: Vec::new(),
                                cost_nusd: 0,
                                wall_ms: 0,
                                final_visible: String::new(),
                                verified_read_paths: Default::default(),
                                error: Some(format!("adapter init failed: {err:?}")),
                            },
                        }
                    };

                    let rec = SoakTaskRecord {
                        item,
                        correlation_id,
                        run_id,
                        outcome,
                    };
                    if let Some(dir) = &reports_dir {
                        write_optional_report(dir, &rec);
                    }
                    let jsonl = serialize_record_jsonl(&rec);
                    if let Ok(mut f) = out_file.lock() {
                        let _ = writeln!(f, "{jsonl}");
                        let _ = f.flush();
                    }
                    eprintln!(
                        "[{:02}/{}] {} ({}) status={} turns={} tools={} in={} cached={} out={} reas={} cite={}/{} sym={}/{} cost=${:.5} ({}ms)",
                        idx + 1,
                        items.len(),
                        rec.item.id,
                        rec.item.domain,
                        rec.outcome.status,
                        rec.outcome.turns,
                        rec.outcome.tool_calls,
                        rec.outcome.tokens.billed_input,
                        rec.outcome.tokens.cached_read,
                        rec.outcome.tokens.billed_output,
                        rec.outcome.tokens.reasoning_tokens,
                        rec.outcome.verified_citations,
                        rec.outcome.invalid_citations,
                        rec.outcome.verified_symbols,
                        rec.outcome.ungrounded_symbols,
                        rec.outcome.cost_nusd as f64 / 1_000_000_000.0,
                        rec.outcome.wall_ms
                    );
                    if let Ok(mut guard) = results.lock() {
                        guard.push(rec);
                    }
                }
            });
        }
    });

    let telemetry_accepted = telemetry.flush().unwrap_or(0);
    let outcomes = results
        .lock()
        .map_err(|_| String::from("results mutex poisoned"))?;

    let mut completed = 0usize;
    let mut failed = 0usize;
    let mut skipped_budget = 0usize;
    let mut total_turns = 0u64;
    let mut total_tool_calls = 0u64;
    let mut total_tokens = TokenBreakdown::default();
    let mut verified_citations = 0u64;
    let mut invalid_citations = 0u64;
    let mut verified_symbols = 0u64;
    let mut ungrounded_symbols = 0u64;
    let mut model_ineff_hits = 0u64;
    let mut harness_ineff_hits = 0u64;

    for r in outcomes.iter() {
        let o = &r.outcome;
        if o.status == "ok" {
            completed += 1;
        } else if o.error.as_deref() == Some("budget_ceiling_reached") {
            skipped_budget += 1;
        } else {
            failed += 1;
        }
        total_turns += o.turns;
        total_tool_calls += o.tool_calls;
        total_tokens.accum_assign(&o.tokens);
        verified_citations += u64::from(o.verified_citations);
        invalid_citations += u64::from(o.invalid_citations);
        verified_symbols += u64::from(o.verified_symbols);
        ungrounded_symbols += u64::from(o.ungrounded_symbols);
        model_ineff_hits += o.model_inefficiencies.len() as u64;
        harness_ineff_hits += o.harness_inefficiencies.len() as u64;
    }

    Ok((
        SoakSummary {
            completed,
            failed,
            skipped_budget,
            total_turns,
            total_tool_calls,
            total_input_tokens: total_tokens.billed_input,
            total_cached_tokens: total_tokens.cached_read,
            total_output_tokens: total_tokens.billed_output,
            total_reasoning_tokens: total_tokens.reasoning_tokens,
            spent_nusd: spent_nusd.load(Ordering::Relaxed),
            wall_ms: t_suite.elapsed().as_millis(),
            telemetry_accepted,
            verified_citations,
            invalid_citations,
            verified_symbols,
            ungrounded_symbols,
            model_inefficiency_hits: model_ineff_hits,
            harness_inefficiency_hits: harness_ineff_hits,
        },
        fabric_active,
    ))
}

fn clone_compat_cfg(src: &OpenAiCompatConfig) -> OpenAiCompatConfig {
    OpenAiCompatConfig {
        base_url: src.base_url.clone(),
        model: src.model.clone(),
        api_key: src.api_key.as_ref().map(|k| {
            let lossy = String::from_utf8_lossy(&k.raw_value);
            let token = lossy.strip_prefix("Bearer ").unwrap_or(&lossy);
            OpenAiCompatConfig::bearer_secret(token)
        }),
        service_tier: src.service_tier,
        retry_policy: src.retry_policy,
        timeout_secs: src.timeout_secs,
    }
}

fn build_fake_item_adapter(
    item: &WorkItemSpec,
    grounded: bool,
    default_repo: &str,
) -> FakeLlmAdapter {
    let mut fake = FakeLlmAdapter::new(32);
    if grounded {
        let alias = item.repo.as_deref().unwrap_or(default_repo);
        let mut tool_calls = vec![
            FakeToolCall {
                call_id: format!("fake_{}_0", item.id),
                tool_name: String::from("inspect_work_item"),
                args_json: String::from("{}"),
            },
            FakeToolCall {
                call_id: format!("fake_{}_1", item.id),
                tool_name: String::from("search_files"),
                args_json: format!("{{\"repo\":\"{alias}\",\"glob\":\"*\",\"max_hits\":20}}"),
            },
        ];
        if !item.seed_paths.is_empty() {
            let mut reqs = String::from("{\"requests\":[");
            for (idx, seed) in item.seed_paths.iter().take(4).enumerate() {
                if idx > 0 {
                    reqs.push(',');
                }
                reqs.push_str(&format!(
                    "{{\"repo\":\"{alias}\",\"rel_path\":\"{seed}\",\"start_line\":1,\"end_line\":40}}"
                ));
            }
            reqs.push_str("]}");
            tool_calls.push(FakeToolCall {
                call_id: format!("fake_{}_2", item.id),
                tool_name: String::from("read_batch"),
                args_json: reqs,
            });
        }
        fake.push_script(FakeTurnScript::reasoning_with_tools(
            format!("Batch reading seed paths for {}.", item.id),
            None,
            tool_calls,
        ));
        let cite = item
            .seed_paths
            .first()
            .map(|s| format!(" Verified evidence at `{alias}:{s}`."))
            .unwrap_or_default();
        fake.push_script(FakeTurnScript {
            reasoning: Some(format!("Synthesizing report for {}.", item.id)),
            visible: Some(format!(
                "[llm-fake] completed {} ({}).{cite}",
                item.id, item.domain
            )),
            ..FakeTurnScript::text("")
        });
    } else {
        fake.push_script(FakeTurnScript::reasoning_with_tools(
            format!("Calling catalog tools for {}.", item.id),
            None,
            vec![
                FakeToolCall {
                    call_id: format!("fake_{}_0", item.id),
                    tool_name: String::from("lookup_invariant"),
                    args_json: format!("{{\"topic\":\"{}\"}}", item.domain),
                },
                FakeToolCall {
                    call_id: format!("fake_{}_1", item.id),
                    tool_name: String::from("record_finding"),
                    args_json: String::from(
                        "{\"invariant\":\"bounded\",\"failure_mode\":\"unbounded\",\"mitigation\":\"clamp\"}",
                    ),
                },
            ],
        ));
        fake.push_script(FakeTurnScript::text(format!(
            "[llm-fake] completed {} ({})",
            item.id, item.domain
        )));
    }
    fake
}

fn push_json_str_list<'a, I>(out: &mut String, items: I)
where
    I: IntoIterator<Item = &'a str>,
{
    out.push('[');
    for (idx, item) in items.into_iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_escaped(out, item);
    }
    out.push(']');
}

fn serialize_record_jsonl(r: &SoakTaskRecord) -> String {
    let o = &r.outcome;
    let mut s = String::with_capacity(1024 + o.final_visible.len());
    s.push_str("{\"task_id\":");
    push_json_escaped(&mut s, &r.item.id);
    s.push_str(",\"domain\":");
    push_json_escaped(&mut s, &r.item.domain);
    if let Some(src) = &r.item.source_ref {
        s.push_str(",\"source_ref\":");
        push_json_escaped(&mut s, src);
    }
    if let Some(repo) = &r.item.repo {
        s.push_str(",\"repo\":");
        push_json_escaped(&mut s, repo);
    }
    s.push_str(",\"correlation_id\":");
    push_json_escaped(&mut s, &r.correlation_id);
    s.push_str(",\"run_id\":");
    push_json_escaped(&mut s, &r.run_id);
    s.push_str(",\"status\":");
    push_json_escaped(&mut s, o.status);
    s.push_str(",\"custody\":");
    push_json_escaped(&mut s, o.custody);
    s.push_str(",\"fidelity\":");
    push_json_escaped(&mut s, o.fidelity);
    s.push_str(",\"convergence_policy\":");
    push_json_escaped(&mut s, o.convergence_policy);
    let cost_usd = o.cost_nusd as f64 / 1_000_000_000.0;
    s.push_str(&format!(
        ",\"turns\":{},\"tool_calls\":{},\"tokens\":{{\"billed_input\":{},\"cached_read\":{},\"uncached_input\":{},\"billed_output\":{},\"reasoning_tokens\":{},\"visible_output_tokens\":{},\"conserved\":{}}},\"cache_hit_bps\":{},\"reasoning_share_bps\":{},\"verified_citations\":{},\"invalid_citations\":{},\"verified_symbols\":{},\"ungrounded_symbols\":{},\"cost_usd\":{cost_usd:.6},\"wall_ms\":{},\"model_inefficiencies\":",
        o.turns,
        o.tool_calls,
        o.tokens.billed_input,
        o.tokens.cached_read,
        o.tokens.uncached_input,
        o.tokens.billed_output,
        o.tokens.reasoning_tokens,
        o.tokens.visible_output_tokens,
        o.tokens.is_conserved(),
        o.tokens.cache_hit_bps(),
        o.tokens.reasoning_share_bps(),
        o.verified_citations,
        o.invalid_citations,
        o.verified_symbols,
        o.ungrounded_symbols,
        o.wall_ms
    ));
    push_json_str_list(&mut s, o.model_inefficiencies.iter().map(|c| c.as_str()));
    s.push_str(",\"harness_inefficiencies\":");
    push_json_str_list(&mut s, o.harness_inefficiencies.iter().map(|c| c.as_str()));
    s.push_str(",\"trajectory\":[");
    for (t_idx, t) in o.trajectory.iter().enumerate() {
        if t_idx > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"turn_index\":{},\"ttft_ns\":{},\"stream_ns\":{},\"sse_frames\":{},\"capacity_retries\":{},\"cache_hit_bytes\":{},\"tokens\":{{\"billed_input\":{},\"cached_read\":{},\"uncached_input\":{},\"billed_output\":{},\"reasoning_tokens\":{},\"visible_output_tokens\":{}}},\"model_fingerprint\":",
            t.turn_index,
            t.ttft_ns,
            t.stream_ns,
            t.sse_frames,
            t.capacity_retries,
            t.cache_hit_bytes,
            t.tokens.billed_input,
            t.tokens.cached_read,
            t.tokens.uncached_input,
            t.tokens.billed_output,
            t.tokens.reasoning_tokens,
            t.tokens.visible_output_tokens
        ));
        push_json_escaped(&mut s, &t.model_fingerprint);
        s.push_str(",\"reasoning_content\":");
        push_json_escaped(&mut s, &t.reasoning_content);
        s.push_str(",\"visible_output\":");
        push_json_escaped(&mut s, &t.visible_output);
        s.push_str(",\"tool_calls\":[");
        for (c_idx, tc) in t.tool_calls.iter().enumerate() {
            if c_idx > 0 {
                s.push(',');
            }
            s.push_str("{\"id\":");
            push_json_escaped(&mut s, &tc.id);
            s.push_str(",\"name\":");
            push_json_escaped(&mut s, &tc.name);
            s.push_str(",\"arguments_json\":");
            push_json_escaped(&mut s, &tc.arguments_json);
            s.push('}');
        }
        s.push_str("],\"tool_executions\":[");
        for (e_idx, ex) in t.tool_executions.iter().enumerate() {
            if e_idx > 0 {
                s.push(',');
            }
            s.push_str("{\"tool_name\":");
            push_json_escaped(&mut s, &ex.tool_name);
            s.push_str(",\"arguments_json\":");
            push_json_escaped(&mut s, &ex.arguments_json);
            s.push_str(",\"result_json\":");
            push_json_escaped(&mut s, &ex.result_json);
            s.push_str(&format!(
                ",\"ok\":{},\"policy_denied\":{},\"duration_ns\":{}}}",
                ex.ok, ex.policy_denied, ex.duration_ns
            ));
        }
        s.push_str("],\"model_inefficiencies\":");
        push_json_str_list(&mut s, t.model_inefficiencies.iter().map(|m| m.as_str()));
        s.push_str(",\"harness_inefficiencies\":");
        push_json_str_list(&mut s, t.harness_inefficiencies.iter().map(|h| h.as_str()));
        s.push('}');
    }
    s.push_str("],\"prompt\":");
    push_json_escaped(&mut s, &r.item.prompt);
    s.push_str(",\"response\":");
    push_json_escaped(&mut s, &o.final_visible);
    if let Some(err) = &o.error {
        s.push_str(",\"error\":");
        push_json_escaped(&mut s, err);
    }
    s.push('}');
    s
}

fn write_optional_report(dir: &Path, r: &SoakTaskRecord) {
    let safe_id: String = r
        .item
        .id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let path = dir.join(format!("{safe_id}.md"));
    let body = format!(
        "# Audit Report: {}\n\n- Domain: {}\n- Source: {}\n- Status: {}\n- Turns: {}\n- Tool Calls: {}\n- Citations: {} verified, {} invalid\n\n{}\n",
        r.item.id,
        r.item.domain,
        r.item.source_ref.as_deref().unwrap_or("catalog"),
        r.outcome.status,
        r.outcome.turns,
        r.outcome.tool_calls,
        r.outcome.verified_citations,
        r.outcome.invalid_citations,
        r.outcome.final_visible
    );
    let _ = fs::write(path, body);
}

fn parse_neurosymbolic_arm(raw: &str) -> Result<NeurosymbolicArm, String> {
    match raw.trim() {
        "baseline" => Ok(NeurosymbolicArm::BASELINE),
        "cegis" => Ok(NeurosymbolicArm::CEGIS_ORACLE),
        "blackboard" => Ok(NeurosymbolicArm::RELATIONAL_BLACKBOARD),
        "search" => Ok(NeurosymbolicArm::BRANCH_SEARCH),
        "cegis+blackboard" => {
            Ok(NeurosymbolicArm::CEGIS_ORACLE | NeurosymbolicArm::RELATIONAL_BLACKBOARD)
        }
        "grounded-transducer" => Ok(NeurosymbolicArm::GROUNDED_TRANSDUCER
            | NeurosymbolicArm::RELATIONAL_BLACKBOARD
            | NeurosymbolicArm::CEGIS_ORACLE),
        "full" => Ok(NeurosymbolicArm::CEGIS_ORACLE
            | NeurosymbolicArm::RELATIONAL_BLACKBOARD
            | NeurosymbolicArm::BRANCH_SEARCH
            | NeurosymbolicArm::CUSTODY_MASK),
        other => Err(format!(
            "unknown --arm `{other}`; expected `baseline`, `cegis`, `blackboard`, `search`, `cegis+blackboard`, `grounded-transducer`, or `full`"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::TempDirGuard;
    use crate::eval::catalog::FARM_TASKS;
    use std::collections::BTreeSet;

    #[test]
    fn catalog_contains_fifty_unique_tasks_across_five_domains() {
        assert_eq!(FARM_TASKS.len(), 50);
        let mut ids = BTreeSet::new();
        let mut domains: BTreeMap<&str, usize> = BTreeMap::new();
        for t in FARM_TASKS {
            assert!(ids.insert(t.id), "duplicate task id {}", t.id);
            *domains.entry(t.domain).or_insert(0) += 1;
        }
        assert_eq!(domains.len(), 5);
        for (_, count) in domains {
            assert_eq!(count, 10);
        }
    }

    #[test]
    fn offline_soak_routes_manifest_and_catalog_through_session_driver() {
        let guard = TempDirGuard::create("hexcore-xtask-soak").expect("temp dir");
        let repo_dir = guard.path.join("sample_repo");
        let src_dir = repo_dir.join("crates");
        let reports_dir = guard.path.join("reports");
        fs::create_dir_all(&src_dir).expect("mkdir");
        fs::write(src_dir.join("a.rs"), "pub fn alpha() {}\n").expect("write a");

        let manifest_path = guard.path.join("manifest.jsonl");
        fs::write(
            &manifest_path,
            "{\"id\":\"SOAK-1\",\"domain\":\"audit\",\"source_ref\":\"Sample#1\",\"repo\":\"sample\",\"prompt\":\"Audit alpha\",\"seed_paths\":[\"crates/a.rs\"]}\n",
        )
        .expect("manifest");
        let out_path = guard.path.join("out.jsonl");

        let (summary, fabric_active) = run_soak(SoakRunConfig {
            llm_fake: true,
            provider: None,
            base_url: None,
            model: None,
            service_tier: None,
            spot_fallback: None,
            max_retries: None,
            out_path: out_path.to_string_lossy().into_owned(),
            manifest: Some(manifest_path.to_string_lossy().into_owned()),
            repos: vec![(
                String::from("sample"),
                repo_dir.to_string_lossy().into_owned(),
            )],
            reports_dir: Some(reports_dir.to_string_lossy().into_owned()),
            convergence_policy: None,
            limit: 1,
            concurrency: 1,
            max_turns: 4,
            budget_usd: 1.0,
            fabric_socket: None,
            no_fabric: true,
            allow_write: false,
            usable_input_tokens: None,
            max_output_tokens: None,
            neurosymbolic_arm: NeurosymbolicArm::BASELINE,
        })
        .expect("offline grounded soak");

        assert!(!fabric_active);
        assert_eq!(summary.completed, 1);
        assert_eq!(summary.failed, 0);
        assert_eq!(summary.total_turns, 2);
        assert_eq!(summary.total_tool_calls, 3);
        assert_eq!(summary.verified_citations, 1);
        assert!(reports_dir.join("SOAK-1.md").is_file());
        let jsonl = fs::read_to_string(&out_path).expect("jsonl");
        assert!(jsonl.contains("\"task_id\":\"SOAK-1\""));
        assert!(jsonl.contains("\"custody\":"));

        // Catalog mode without --repo
        let catalog_out = guard.path.join("catalog.jsonl");
        let (cat_summary, _) = run_soak(SoakRunConfig {
            llm_fake: true,
            provider: None,
            base_url: None,
            model: None,
            service_tier: None,
            spot_fallback: None,
            max_retries: None,
            out_path: catalog_out.to_string_lossy().into_owned(),
            manifest: None,
            repos: Vec::new(),
            reports_dir: None,
            convergence_policy: None,
            limit: 2,
            concurrency: 2,
            max_turns: 4,
            budget_usd: 1.0,
            fabric_socket: None,
            no_fabric: true,
            allow_write: false,
            usable_input_tokens: None,
            max_output_tokens: None,
            neurosymbolic_arm: NeurosymbolicArm::BASELINE,
        })
        .expect("offline catalog soak");
        assert_eq!(cat_summary.completed, 2);
        assert_eq!(cat_summary.total_tool_calls, 4);
    }
}
