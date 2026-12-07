//! Single fat-LTO CLI entrypoint and composition root for `hexcore`.

mod bootstrap;
mod cli;
mod config;
mod credentials;

use std::env;
use std::fs;
use std::io::{self, Write};
use std::process::ExitCode;
use std::sync::Arc;

use hexcore_ports::containment::SandboxBootstrapPort;
use hexcore_ports::model::{ConvergencePolicy, ModelStreamDelta};
use hexcore_ports::telemetry::{NoopTelemetryPort, TelemetryPort};
use hexcore_runtime::experiment::{
    ExperimentBudget, PricingSchedule, run_state_machine_experiment,
};
use hexcore_runtime::farm::{FarmRunConfig, WorkItemSpec, run_farm};
use hexcore_runtime::{PromptSessionRequest, run_prompt_session};
use llm_fake::{FakeLlmAdapter, FakeToolCall, FakeTurnScript};
use llm_openai_compat::{
    OpenAiCompatAdapter, OpenAiCompatConfig, ProviderPreset, RetryPolicy, ServiceTier,
    SpotFallback, suggest_models,
};
use telemetry_fabrico11y::{FabricSpindlePipeline, resolve_spindle_socket};

use crate::bootstrap::CliSandboxBootstrap;
use crate::cli::{
    AuthCommand, CliAction, CliMode, ConfigCommand, ExperimentOptions, FarmOptions, ModelsOptions,
    RunOptions,
};

const DEFAULT_SYSTEM_PROMPT: &str =
    "You are HexCore, a concise, accurate Sans-I/O engineering assistant.";

fn main() -> ExitCode {
    let mut bootstrap = CliSandboxBootstrap::new();
    if let Err(err) = bootstrap.harden_pre_main() {
        bootstrap.fail_closed(err);
    }

    let action = match cli::parse_args(env::args().skip(1)) {
        Ok(action) => action,
        Err(err) => {
            eprintln!("hexcore error: {err}");
            return ExitCode::from(2);
        }
    };

    match action {
        CliAction::Help => {
            println!("{}", cli::usage_text());
            ExitCode::SUCCESS
        }
        CliAction::Version => {
            println!("hexcore {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        CliAction::Execute(CliMode::InternalSandboxReexec { pipe_fd }) => {
            bootstrap::execute_sandbox_reexec(pipe_fd, &mut bootstrap)
        }
        CliAction::Execute(CliMode::Auth(cmd)) => match dispatch_auth(cmd) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("hexcore auth error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Execute(CliMode::Config(cmd)) => match dispatch_config(cmd) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("hexcore config error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Execute(CliMode::Models(opts)) => match dispatch_models(opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("hexcore models error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Execute(CliMode::Experiment(opts)) => match dispatch_experiment(opts) {
            Ok(all_passed) => {
                if all_passed {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                }
            }
            Err(err) => {
                eprintln!("hexcore experiment error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Execute(CliMode::Farm(opts)) => match dispatch_farm(*opts) {
            Ok(ok) => {
                if ok {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                }
            }
            Err(err) => {
                eprintln!("hexcore farm error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Execute(CliMode::Run(opts)) => match dispatch_run(opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("hexcore run error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Execute(mode) => dispatch_unimplemented_surface(mode),
    }
}

fn dispatch_auth(cmd: AuthCommand) -> Result<(), String> {
    let store_path = credentials::default_store_path()?;
    match cmd {
        AuthCommand::Set { provider } => {
            let name = provider.as_str();
            let key = credentials::prompt_secret(&format!("Enter API key for {name}: "))?;
            credentials::store_provider_key(&store_path, name, &key)?;
            println!(
                "Stored API key for `{name}` in {} (owner-only 0600).",
                store_path.display()
            );
            Ok(())
        }
        AuthCommand::Status => {
            let entries = credentials::load_store(&store_path)?;
            println!("Credential store: {}", store_path.display());
            for preset in [ProviderPreset::Fireworks, ProviderPreset::Local] {
                let name = preset.as_str();
                let env_name = preset.env_var_name();
                let in_env = env::var(env_name).is_ok_and(|v| !v.trim().is_empty());
                let in_store = entries.contains_key(name);
                let state = match (in_env, in_store) {
                    (true, true) => format!("configured ({env_name} env + store)"),
                    (true, false) => format!("configured ({env_name} env)"),
                    (false, true) => String::from("configured (store 0600)"),
                    (false, false) => String::from("not configured"),
                };
                println!("  {name:<10} {state}");
            }
            Ok(())
        }
        AuthCommand::Clear { provider } => {
            let name = provider.as_str();
            let removed = credentials::clear_provider_key(&store_path, name)?;
            if removed {
                println!("Removed stored API key for `{name}`.");
            } else {
                println!("No stored API key found for `{name}`.");
            }
            Ok(())
        }
    }
}

fn dispatch_config(cmd: ConfigCommand) -> Result<(), String> {
    let cfg_path = config::default_config_path()?;
    match cmd {
        ConfigCommand::Show => {
            let cfg = config::load_config(&cfg_path)?;
            println!("Config file: {}", cfg_path.display());
            println!(
                "  provider       = {}",
                cfg.provider
                    .map_or("(default: fireworks)", ProviderPreset::as_str)
            );
            println!(
                "  model          = {}",
                cfg.model.as_deref().unwrap_or("(preset default)")
            );
            println!(
                "  base_url       = {}",
                cfg.base_url.as_deref().unwrap_or("(preset default)")
            );
            println!(
                "  service_tier   = {}",
                cfg.service_tier.map_or("standard", ServiceTier::as_str)
            );
            println!(
                "  spot_fallback  = {}",
                cfg.spot_fallback.map_or("none", SpotFallback::as_str)
            );
            match cfg.max_tokens {
                Some(n) => println!("  max_tokens     = {n}"),
                None => println!("  max_tokens     = (model context window)"),
            }
            println!("  max_retries    = {}", cfg.max_retries.unwrap_or(3));
            println!("  show_reasoning = {}", cfg.show_reasoning.unwrap_or(false));
            Ok(())
        }
        ConfigCommand::Clear => {
            if cfg_path.exists() {
                fs::remove_file(&cfg_path)
                    .map_err(|e| format!("failed to remove {}: {e}", cfg_path.display()))?;
                println!("Cleared config file {}.", cfg_path.display());
            } else {
                println!("No config file found at {}.", cfg_path.display());
            }
            Ok(())
        }
        ConfigCommand::Set {
            provider,
            model,
            base_url,
            service_tier,
            spot_fallback,
            max_tokens,
            max_retries,
            show_reasoning,
        } => {
            let mut cfg = config::load_config(&cfg_path)?;
            if let Some(v) = provider {
                cfg.provider = Some(v);
            }
            if let Some(v) = model {
                cfg.model = Some(v);
            }
            if let Some(v) = base_url {
                cfg.base_url = Some(v);
            }
            if let Some(v) = service_tier {
                cfg.service_tier = Some(v);
            }
            if let Some(v) = spot_fallback {
                cfg.spot_fallback = Some(v);
            }
            if let Some(v) = max_tokens {
                cfg.max_tokens = Some(v);
            }
            if let Some(v) = max_retries {
                cfg.max_retries = Some(v);
            }
            if let Some(v) = show_reasoning {
                cfg.show_reasoning = Some(v);
            }
            config::save_config(&cfg_path, &cfg)?;
            println!("Saved defaults to {}.", cfg_path.display());
            Ok(())
        }
    }
}

fn dispatch_models(opts: ModelsOptions) -> Result<(), String> {
    let saved = config::default_config_path()
        .and_then(|p| config::load_config(&p))
        .unwrap_or_default();
    let preset = opts
        .provider
        .or(saved.provider)
        .unwrap_or(ProviderPreset::Fireworks);
    let api_key = credentials::resolve_api_key(preset, false, false)?;
    let mut cfg = OpenAiCompatConfig::from_preset(preset, api_key);
    if let Some(url) = opts.base_url.or(saved.base_url) {
        cfg.base_url = url;
    }
    let adapter =
        OpenAiCompatAdapter::new(cfg).map_err(|err| format!("adapter init failed: {err:?}"))?;
    let models = adapter
        .list_models()
        .map_err(|err| format!("failed to list models: {err:?}"))?;

    let filter_lower = opts.filter.as_deref().map(str::to_ascii_lowercase);
    let mut shown = 0usize;
    for m in &models {
        if let Some(needle) = &filter_lower
            && !m.id.to_ascii_lowercase().contains(needle)
        {
            continue;
        }
        if let Some(ctx) = m.context_length {
            println!("{}  (ctx={ctx})", m.id);
        } else {
            println!("{}", m.id);
        }
        shown += 1;
    }
    eprintln!(
        "({shown} model(s) shown out of {} from {})",
        models.len(),
        preset.as_str()
    );
    Ok(())
}

fn dispatch_experiment(opts: ExperimentOptions) -> Result<bool, String> {
    let saved = config::default_config_path()
        .and_then(|p| config::load_config(&p))
        .unwrap_or_default();

    if opts.llm_fake {
        let mut total_us = 0u128;
        let mut last_report = None;
        for _ in 0..opts.bench_iters {
            let mut fake = FakeLlmAdapter::new(16);
            fake.push_script(FakeTurnScript::text("READY"));
            fake.push_script(FakeTurnScript::text("CONFIRMED"));
            fake.push_script(FakeTurnScript {
                reasoning: Some(String::from("17 * 20 = 340; 17 * 3 = 51; 340 + 51 = 391")),
                visible: Some(String::from("17 * 23 = 391.")),
                tool_calls: Vec::new(),
                pressure_tokens_override: None,
                stop_reason: hexcore_ports::model::StopReason::EndTurn,
                fault: None,
            });
            let budget = ExperimentBudget::with_usd_limit(
                opts.budget_usd,
                PricingSchedule::nemotron_3_5_lightning(),
            );
            let report = run_state_machine_experiment(&mut fake, budget);
            total_us = total_us.saturating_add(report.total_elapsed_us);
            if !report.all_passed() {
                print!("{}", report.render_text());
                return Ok(false);
            }
            last_report = Some(report);
        }
        if let Some(report) = last_report {
            print!("{}", report.render_text());
            if opts.bench_iters > 1 {
                let avg_us = total_us as f64 / f64::from(opts.bench_iters);
                let suites_per_sec = 1_000_000.0 / avg_us.max(1.0);
                println!(
                    "--- Offline Kernel Benchmark ({} iters, $0 spend) ---\n  avg_suite={:.2}us ({:.1} full 7-scenario suites/sec)",
                    opts.bench_iters, avg_us, suites_per_sec
                );
            }
        }
        return Ok(true);
    }

    let preset = opts
        .provider
        .or(saved.provider)
        .unwrap_or(ProviderPreset::Fireworks);
    let api_key = credentials::resolve_api_key(preset, false, false)?;
    let mut cfg = OpenAiCompatConfig::from_preset(preset, api_key);
    if let Some(url) = opts.base_url.or(saved.base_url) {
        cfg.base_url = url;
    }
    if let Some(model) = opts.model.or(saved.model) {
        cfg.model = model;
    }
    cfg.service_tier = opts
        .service_tier
        .or(saved.service_tier)
        .unwrap_or(ServiceTier::Standard);
    cfg.retry_policy = RetryPolicy {
        max_capacity_retries: opts.max_retries.or(saved.max_retries).unwrap_or(3),
        spot_fallback: opts
            .spot_fallback
            .or(saved.spot_fallback)
            .unwrap_or(SpotFallback::None),
        ..RetryPolicy::default()
    };

    let mut adapter =
        OpenAiCompatAdapter::new(cfg).map_err(|err| format!("adapter init failed: {err:?}"))?;
    let budget = ExperimentBudget::with_usd_limit(
        opts.budget_usd,
        PricingSchedule::nemotron_3_5_lightning(),
    );
    let report = run_state_machine_experiment(&mut adapter, budget);
    print!("{}", report.render_text());
    Ok(report.all_passed())
}

fn dispatch_farm(opts: FarmOptions) -> Result<bool, String> {
    let saved = config::default_config_path()
        .and_then(|p| config::load_config(&p))
        .unwrap_or_default();

    let (telemetry, fabric_active): (Arc<dyn TelemetryPort>, bool) = if opts.no_fabric {
        (Arc::new(NoopTelemetryPort), false)
    } else if let Some(sock) = resolve_spindle_socket(opts.fabric_socket.as_deref()) {
        match FabricSpindlePipeline::connect(&sock, "hexcore-farm") {
            Ok(pipeline) => {
                eprintln!(
                    "FabricO11y telemetry active: hexcore-farm -> {}",
                    pipeline.socket().display()
                );
                (Arc::new(pipeline), true)
            }
            Err(err) => {
                if opts.fabric_socket.is_some() {
                    return Err(err);
                }
                eprintln!("FabricO11y unavailable (continuing without telemetry): {err}");
                (Arc::new(NoopTelemetryPort), false)
            }
        }
    } else {
        (Arc::new(NoopTelemetryPort), false)
    };

    let preset = opts
        .provider
        .or(saved.provider)
        .unwrap_or(ProviderPreset::Fireworks);
    let api_key = if opts.llm_fake {
        None
    } else {
        credentials::resolve_api_key(preset, false, false)?
    };
    let mut adapter_cfg = OpenAiCompatConfig::from_preset(preset, api_key);
    if let Some(url) = opts.base_url.or(saved.base_url) {
        adapter_cfg.base_url = url;
    }
    if let Some(model) = opts.model.or(saved.model) {
        adapter_cfg.model = model;
    }
    adapter_cfg.service_tier = opts
        .service_tier
        .or(saved.service_tier)
        .unwrap_or(ServiceTier::Standard);
    adapter_cfg.retry_policy = RetryPolicy {
        max_capacity_retries: opts.max_retries.or(saved.max_retries).unwrap_or(3),
        spot_fallback: opts
            .spot_fallback
            .or(saved.spot_fallback)
            .unwrap_or(SpotFallback::None),
        ..RetryPolicy::default()
    };

    let convergence_override = match opts.convergence_policy.as_deref() {
        Some(raw) => Some(ConvergencePolicy::parse(raw).map_err(str::to_owned)?),
        None => None,
    };

    let out_display = opts.out_path.clone();
    let budget_limit = opts.budget_usd;
    let grounded = !opts.repos.is_empty();
    let default_repo = opts
        .repos
        .first()
        .map(|(alias, _)| alias.clone())
        .unwrap_or_else(|| String::from("repo"));
    let max_output_tokens = saved.max_tokens.unwrap_or(0);
    let tier_label = adapter_cfg
        .service_tier
        .wire_value()
        .unwrap_or("standard")
        .to_owned();

    let runtime_cfg = FarmRunConfig {
        model_id: adapter_cfg.model.clone(),
        provider_label: adapter_cfg.base_url.clone(),
        service_tier_label: tier_label,
        max_output_tokens,
        convergence_override,
        out_path: opts.out_path,
        manifest: opts.manifest,
        repos: opts.repos,
        reports_dir: opts.reports_dir,
        limit: opts.limit,
        concurrency: opts.concurrency,
        max_turns: opts.max_turns,
        budget_usd: opts.budget_usd,
        pricing: PricingSchedule::nemotron_3_5_lightning(),
        llm_fake: opts.llm_fake,
    };

    let summary = if opts.llm_fake {
        run_farm(
            runtime_cfg,
            move |item| Ok(build_fake_item_adapter(item, grounded, &default_repo)),
            telemetry,
        )?
    } else {
        run_farm(
            runtime_cfg,
            move |_| {
                OpenAiCompatAdapter::new(clone_compat_cfg(&adapter_cfg))
                    .map_err(|e| format!("adapter init failed: {e:?}"))
            },
            telemetry,
        )?
    };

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
    println!("=== HexCore Knowledge-Work Farm Receipt ===");
    println!("  dataset_jsonl  = {out_display}");
    println!(
        "  tasks          = completed={} failed={} skipped_budget={}",
        summary.completed, summary.failed, summary.skipped_budget
    );
    println!(
        "  trajectory     = turns={} tool_calls={} citations={}/{}",
        summary.total_turns,
        summary.total_tool_calls,
        summary.verified_citations,
        summary.invalid_citations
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
    Ok(summary.failed == 0)
}

fn dispatch_run(opts: RunOptions) -> Result<(), String> {
    let saved = config::default_config_path()
        .and_then(|p| config::load_config(&p))
        .unwrap_or_default();

    let max_tokens = opts.max_tokens.or(saved.max_tokens).unwrap_or(0);
    let show_reasoning = opts
        .show_reasoning
        .or(saved.show_reasoning)
        .unwrap_or(false);
    let system = opts.system.as_deref().unwrap_or(DEFAULT_SYSTEM_PROMPT);

    if opts.llm_fake {
        let mut fake = FakeLlmAdapter::new(16);
        fake.push_script(FakeTurnScript::text(format!(
            "[hexcore llm-fake] echoed prompt: {}",
            opts.prompt
        )));
        return render_runtime_session(
            &mut fake,
            PromptSessionRequest {
                system_prompt: system,
                user_prompt: &opts.prompt,
                provider_label: "fake",
                model_id: "llm-fake",
                max_output_tokens: max_tokens,
                llm_fake: true,
            },
            show_reasoning,
        );
    }

    let preset = opts
        .provider
        .or(saved.provider)
        .unwrap_or(ProviderPreset::Fireworks);
    let api_key = credentials::resolve_api_key(preset, opts.ask_key, opts.save_key)?;
    let mut cfg = OpenAiCompatConfig::from_preset(preset, api_key);
    if let Some(url) = opts.base_url.or(saved.base_url) {
        cfg.base_url = url;
    }
    if let Some(model) = opts.model.or(saved.model) {
        cfg.model = model;
    }
    cfg.service_tier = opts
        .service_tier
        .or(saved.service_tier)
        .unwrap_or(ServiceTier::Standard);
    cfg.retry_policy = RetryPolicy {
        max_capacity_retries: opts.max_retries.or(saved.max_retries).unwrap_or(3),
        spot_fallback: opts
            .spot_fallback
            .or(saved.spot_fallback)
            .unwrap_or(SpotFallback::None),
        ..RetryPolicy::default()
    };
    let requested_model = cfg.model.clone();
    let provider_url = cfg.base_url.clone();

    let mut adapter =
        OpenAiCompatAdapter::new(cfg).map_err(|err| format!("adapter init failed: {err:?}"))?;
    let res = render_runtime_session(
        &mut adapter,
        PromptSessionRequest {
            system_prompt: system,
            user_prompt: &opts.prompt,
            provider_label: &provider_url,
            model_id: &requested_model,
            max_output_tokens: max_tokens,
            llm_fake: false,
        },
        show_reasoning,
    );
    if let Err(ref err_msg) = res
        && err_msg.contains("status: 404")
        && let Ok(available) = adapter.list_models()
    {
        let suggestions = suggest_models(&requested_model, &available, 5);
        if !suggestions.is_empty() {
            eprintln!("Model `{requested_model}` not found. Closest available models:");
            for s in suggestions {
                eprintln!("  {s}");
            }
            eprintln!("Tip: run `hexcore config set --model <id>` to save your default.");
        }
    }
    res
}

fn render_runtime_session<P>(
    adapter: &mut P,
    req: PromptSessionRequest<'_>,
    show_reasoning: bool,
) -> Result<(), String>
where
    P: hexcore_ports::model::ModelStreamPort,
    P::Err: core::fmt::Debug,
{
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    let mut printed_visible = false;
    let mut printed_reasoning = false;

    run_prompt_session(adapter, req, |delta| {
        match delta {
            ModelStreamDelta::ReasoningDelta(text) => {
                if show_reasoning {
                    if !printed_reasoning {
                        let _ = write!(stderr, "[reasoning] ");
                        printed_reasoning = true;
                    }
                    let _ = write!(stderr, "{text}");
                    let _ = stderr.flush();
                }
            }
            ModelStreamDelta::VisibleTextDelta(text) => {
                if printed_reasoning && !printed_visible {
                    let _ = writeln!(stderr);
                }
                let _ = write!(stdout, "{text}");
                let _ = stdout.flush();
                printed_visible = true;
            }
            ModelStreamDelta::ToolCallFragment {
                index,
                call_id,
                tool_name,
                json_args_fragment,
            } => {
                let _ = writeln!(
                    stderr,
                    "\n[tool_call #{index} id={call_id} name={tool_name}] {json_args_fragment}"
                );
            }
            ModelStreamDelta::UsageTelemetry {
                input_tokens,
                cached_input_tokens,
                output_tokens,
                reasoning_tokens,
                pressure_tokens,
            } => {
                if printed_visible {
                    let _ = writeln!(stdout);
                }
                let _ = writeln!(
                    stderr,
                    "[usage] input={input_tokens} cached={cached_input_tokens} output={output_tokens} reasoning={reasoning_tokens} total={pressure_tokens}"
                );
            }
            ModelStreamDelta::Terminal(_) | ModelStreamDelta::StreamTiming { .. } => {}
        }
        Ok(())
    })?;

    if printed_visible {
        let _ = writeln!(stdout);
    }
    Ok(())
}

fn clone_compat_cfg(src: &OpenAiCompatConfig) -> OpenAiCompatConfig {
    OpenAiCompatConfig {
        base_url: src.base_url.clone(),
        model: src.model.clone(),
        api_key: src.api_key.as_ref().map(|k| {
            let lossy = String::from_utf8_lossy(&k.raw_value);
            let token = lossy.strip_prefix("Bearer ").unwrap_or(&lossy);
            llm_openai_compat::OpenAiCompatConfig::bearer_secret(token)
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
                tool_name: String::from("list_directory"),
                args_json: format!("{{\"repo\":\"{alias}\",\"rel_path\":\".\"}}"),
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
                tool_name: String::from("read_files_batch"),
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

fn dispatch_unimplemented_surface(mode: CliMode) -> ExitCode {
    let label = match mode {
        CliMode::Tui => "tui",
        CliMode::Rpc => "rpc",
        CliMode::Mcp => "mcp",
        CliMode::Ci { .. } => "ci",
        _ => "surface",
    };
    eprintln!(
        "hexcore error: driving surface `{label}` is not yet wired (`not_run`); use `hexcore run`, `hexcore farm`, or `hexcore experiment`"
    );
    ExitCode::from(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unimplemented_surface_fails_closed_and_fake_run_routes_via_runtime() {
        assert_eq!(
            dispatch_unimplemented_surface(CliMode::Tui),
            ExitCode::from(2)
        );
        assert_eq!(
            dispatch_unimplemented_surface(CliMode::Mcp),
            ExitCode::from(2)
        );

        dispatch_run(RunOptions {
            prompt: String::from("test single-brain cli"),
            llm_fake: true,
            provider: None,
            base_url: None,
            model: None,
            service_tier: None,
            spot_fallback: None,
            max_retries: None,
            system: None,
            max_tokens: Some(64),
            ask_key: false,
            save_key: false,
            show_reasoning: Some(false),
        })
        .expect("llm-fake run succeeds via hexcore-runtime");
    }
}
