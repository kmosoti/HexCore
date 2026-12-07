//! Single fat-LTO CLI entrypoint and composition root for `hexcore`.

mod bootstrap;
mod cli;
mod config;
mod credentials;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::net::SocketAddr;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::thread;

use hexcore_ports::containment::SandboxBootstrapPort;
use hexcore_ports::model::{ModelStreamDelta, StopReason};
use hexcore_ports::surface::WorkItemId;
use hexcore_ports::telemetry::{NoopTelemetryPort, TelemetryPort};
use hexcore_runtime::{
    ContextHierarchy, InteractiveSurfaceDriver, ModelRouter, SessionConfig, SessionDriver,
    SurfaceChannel, canonicalize_repos, scaffold_context_dir,
};
use hexcore_surface_tui::{TuiConfig, run_tui};
use hexcore_surface_web::{
    WebSurfaceConfig, generate_pairing_pin, generate_session_token, run_web_surface,
};
use llm_fake::{FakeLlmAdapter, FakeToolCall, FakeTurnScript};
use llm_openai_compat::{
    OpenAiCompatAdapter, OpenAiCompatConfig, ProviderPreset, RetryPolicy, ServiceTier,
    SpotFallback, suggest_models,
};
use telemetry_fabrico11y::{FabricSpindlePipeline, resolve_spindle_socket};

use crate::bootstrap::CliSandboxBootstrap;
use crate::cli::{
    AuthCommand, CliAction, CliMode, ConfigCommand, ContextCommand, ModelsOptions, RunOptions,
    ServeOptions, TuiOptions,
};

const DEFAULT_SYSTEM_PROMPT: &str =
    "You are HexCore, a concise, accurate Sans-I/O engineering assistant.";

const WORKSPACE_SYSTEM_PROMPT: &str = "\
You are HexCore, a principal systems engineer operating inside confined workspace tools. \
Inspect files with `read_slice`, `read_batch`, `read_outline`, `search_literals`, `search_regex`, and `search_files`. \
Cite exact observed `<alias>:<relative_path>` files in your final response.";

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
        CliAction::Execute(CliMode::Context(cmd)) => match dispatch_context(cmd) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("hexcore context error: {err}");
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
        CliAction::Execute(CliMode::Run(opts)) => match dispatch_run(*opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("hexcore run error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Execute(CliMode::Tui(opts)) => match dispatch_tui(*opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("hexcore tui error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Execute(CliMode::Serve(opts)) => match dispatch_serve(*opts) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("hexcore serve error: {err}");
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

fn dispatch_context(cmd: ContextCommand) -> Result<(), String> {
    match cmd {
        ContextCommand::Init { dir, initiative } => {
            let root = Path::new(dir.as_deref().unwrap_or("."));
            let created = scaffold_context_dir(root, initiative.as_deref())?;
            if created.is_empty() {
                println!(
                    "Context hierarchy already initialized under {}.",
                    root.join(".hexcore").display()
                );
            } else {
                println!(
                    "Initialized .hexcore hierarchy under {}:",
                    root.join(".hexcore").display()
                );
                for path in created {
                    println!("  {}", path.display());
                }
            }
            Ok(())
        }
        ContextCommand::Status { dir } => {
            let root = Path::new(dir.as_deref().unwrap_or("."));
            let Some(h) = ContextHierarchy::load_from_dir(root)? else {
                println!(
                    "No .hexcore/ hierarchy found under {} (run `hexcore context init`).",
                    root.display()
                );
                return Ok(());
            };
            println!("Context root: {}", h.context_root.display());
            println!(
                "  initiative     = {}",
                h.active_initiative.as_deref().unwrap_or("(default)")
            );
            println!(
                "  out_of_scope   = {}",
                if h.out_of_scope_prefixes.is_empty() {
                    String::from("(none)")
                } else {
                    h.out_of_scope_prefixes.join(", ")
                }
            );
            println!(
                "  allowed_paths  = {}",
                if h.allowed_paths.is_empty() {
                    String::from("(unrestricted)")
                } else {
                    h.allowed_paths.join(", ")
                }
            );
            if h.milestones.is_empty() {
                println!("  milestones     = (none)");
            } else {
                println!("  milestones:");
                for m in &h.milestones {
                    let mark = if m.completed { 'x' } else { ' ' };
                    println!("    [{mark}] {}: {} (`{}`)", m.id, m.description, m.command);
                }
                if let Some(next) = h.active_milestone() {
                    println!("  next_gate      = {} (`{}`)", next.id, next.command);
                } else {
                    println!("  next_gate      = (all complete)");
                }
            }
            match &h.handoff_markdown {
                Some(md) => {
                    let words = md.split_whitespace().count();
                    println!("  handoff        = {} ({words} words)", h.handoff_rel_path);
                    for line in md.lines().take(6) {
                        println!("    {line}");
                    }
                }
                None => println!("  handoff        = (none)"),
            }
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

fn dispatch_run(opts: RunOptions) -> Result<(), String> {
    let saved = config::default_config_path()
        .and_then(|p| config::load_config(&p))
        .unwrap_or_default();

    let telemetry: Arc<dyn TelemetryPort> = if opts.no_fabric {
        Arc::new(NoopTelemetryPort)
    } else if let Some(sock) = resolve_spindle_socket(opts.fabric_socket.as_deref()) {
        match FabricSpindlePipeline::connect(&sock, "hexcore-run") {
            Ok(pipeline) => {
                eprintln!(
                    "FabricO11y telemetry active: hexcore-run -> {}",
                    pipeline.socket().display()
                );
                Arc::new(pipeline)
            }
            Err(err) => {
                if opts.fabric_socket.is_some() {
                    return Err(err);
                }
                eprintln!("FabricO11y unavailable (continuing without telemetry): {err}");
                Arc::new(NoopTelemetryPort)
            }
        }
    } else {
        Arc::new(NoopTelemetryPort)
    };

    let repos = canonicalize_repos(&opts.repos)?;
    let hierarchy = if opts.no_hierarchy {
        None
    } else {
        let cwd = env::current_dir().map_err(|e| format!("failed to read cwd: {e}"))?;
        ContextHierarchy::discover(opts.context_dir.as_deref().map(Path::new), &repos, &cwd)?
    };
    let max_tokens = opts.max_tokens.or(saved.max_tokens).unwrap_or(0);
    let show_reasoning = opts
        .show_reasoning
        .or(saved.show_reasoning)
        .unwrap_or(false);
    let system = opts.system.as_deref().unwrap_or(if repos.is_empty() {
        DEFAULT_SYSTEM_PROMPT
    } else {
        WORKSPACE_SYSTEM_PROMPT
    });
    let limit_nusd = if opts.budget_usd.is_finite() && opts.budget_usd > 0.0 {
        (opts.budget_usd * 1_000_000_000.0) as u64
    } else {
        0
    };

    if opts.llm_fake {
        let mut fake = build_fake_run_adapter(&opts, &repos);
        let mut cfg = SessionConfig::new(
            "cli-run",
            system,
            &opts.prompt,
            "fake",
            "llm-fake",
            opts.max_turns,
            max_tokens,
            repos,
            opts.allow_write,
            true,
        );
        cfg.limit_nusd = limit_nusd;
        cfg.hierarchy = hierarchy;
        let mut router = ModelRouter::new(&mut fake);
        let res = drive_and_render(&mut router, &cfg, &*telemetry, show_reasoning);
        let _ = telemetry.flush();
        return res;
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
    let tier_label = cfg
        .service_tier
        .wire_value()
        .unwrap_or("standard")
        .to_owned();

    let mut adapter =
        OpenAiCompatAdapter::new(cfg).map_err(|err| format!("adapter init failed: {err:?}"))?;
    let mut session_cfg = SessionConfig::new(
        "cli-run",
        system,
        &opts.prompt,
        &provider_url,
        &requested_model,
        opts.max_turns,
        max_tokens,
        repos,
        opts.allow_write,
        false,
    );
    session_cfg.service_tier_label = tier_label;
    session_cfg.limit_nusd = limit_nusd;
    session_cfg.hierarchy = hierarchy;

    let mut router = ModelRouter::new(&mut adapter);
    let res = drive_and_render(&mut router, &session_cfg, &*telemetry, show_reasoning);
    let _ = telemetry.flush();

    if let Err(ref err_msg) = res
        && (err_msg.contains("status: 404") || err_msg.contains("status:404"))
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

fn build_fake_run_adapter(
    opts: &RunOptions,
    repos: &BTreeMap<String, std::path::PathBuf>,
) -> FakeLlmAdapter {
    let mut fake = FakeLlmAdapter::new(16);
    if !repos.is_empty() && opts.max_turns > 1 {
        let first_alias = repos.keys().next().map(String::as_str).unwrap_or("repo");
        fake.push_script(FakeTurnScript::reasoning_with_tools(
            "Listing workspace files via search_files.",
            None,
            vec![FakeToolCall {
                call_id: String::from("fake_search_0"),
                tool_name: String::from("search_files"),
                args_json: format!("{{\"repo\":\"{first_alias}\",\"glob\":\"*\",\"max_hits\":10}}"),
            }],
        ));
    }
    fake.push_script(FakeTurnScript::text(format!(
        "[hexcore llm-fake] echoed prompt: {}",
        opts.prompt
    )));
    fake
}

fn drive_and_render(
    router: &mut ModelRouter<'_>,
    cfg: &SessionConfig,
    telemetry: &dyn TelemetryPort,
    show_reasoning: bool,
) -> Result<(), String> {
    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    let mut printed_visible = false;
    let mut printed_reasoning = false;
    let spent_nusd = AtomicU64::new(0);

    let outcome = SessionDriver::run(
        router,
        cfg,
        &spent_nusd,
        telemetry,
        None,
        Some(&mut |delta: &ModelStreamDelta| {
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
                ModelStreamDelta::TurnSealed(receipt) => {
                    if printed_visible {
                        let _ = writeln!(stdout);
                    }
                    let _ = writeln!(
                        stderr,
                        "[usage] input={} cached={} output={} reasoning={} cache_hit_bytes={} stop={}",
                        receipt.usage.billed_input,
                        receipt.usage.cached_read,
                        receipt.usage.billed_output,
                        receipt.usage.reasoning_tokens,
                        receipt.cache_hit_bytes,
                        match &receipt.output {
                            StopReason::EndTurn => "EndTurn",
                            StopReason::ToolUse => "ToolUse",
                            StopReason::MaxTokens => "MaxTokens",
                            StopReason::UserAborted => "UserAborted",
                            StopReason::Fault(_) => "Fault",
                        }
                    );
                }
                ModelStreamDelta::StreamTiming {
                    stream_ns,
                    sse_frames,
                    ..
                } => {
                    if !printed_visible && !show_reasoning && *stream_ns >= 10_000_000_000 {
                        let _ = writeln!(
                            stderr,
                            "[heartbeat] elapsed={:.1}s frames={sse_frames}",
                            *stream_ns as f64 / 1_000_000_000.0
                        );
                    }
                }
                ModelStreamDelta::UsageTelemetry { .. } | ModelStreamDelta::Terminal(_) => {}
            }
            Ok(())
        }),
    );

    if printed_visible {
        let _ = writeln!(stdout);
    }
    if let Some(err) = outcome.error {
        return Err(err);
    }
    Ok(())
}

fn dispatch_tui(opts: TuiOptions) -> Result<(), String> {
    let saved = config::default_config_path()
        .and_then(|p| config::load_config(&p))
        .unwrap_or_default();

    let telemetry: Arc<dyn TelemetryPort> = if opts.no_fabric {
        Arc::new(NoopTelemetryPort)
    } else if let Some(sock) = resolve_spindle_socket(opts.fabric_socket.as_deref()) {
        match FabricSpindlePipeline::connect(&sock, "hexcore-tui") {
            Ok(pipeline) => Arc::new(pipeline),
            Err(err) => {
                if opts.fabric_socket.is_some() {
                    return Err(err);
                }
                Arc::new(NoopTelemetryPort)
            }
        }
    } else {
        Arc::new(NoopTelemetryPort)
    };

    let repos = canonicalize_repos(&opts.repos)?;
    let hierarchy = if opts.no_hierarchy {
        None
    } else {
        let cwd = env::current_dir().map_err(|e| format!("failed to read cwd: {e}"))?;
        ContextHierarchy::discover(opts.context_dir.as_deref().map(Path::new), &repos, &cwd)?
    };
    let max_tokens = opts.max_tokens.or(saved.max_tokens).unwrap_or(0);
    let show_reasoning = opts
        .show_reasoning
        .or(saved.show_reasoning)
        .unwrap_or(false);
    let system = opts.system.as_deref().unwrap_or(if repos.is_empty() {
        DEFAULT_SYSTEM_PROMPT
    } else {
        WORKSPACE_SYSTEM_PROMPT
    });
    let limit_nusd = if opts.budget_usd.is_finite() && opts.budget_usd > 0.0 {
        (opts.budget_usd * 1_000_000_000.0) as u64
    } else {
        0
    };
    let posture_label = if opts.allow_write {
        String::from("write-enabled")
    } else {
        String::from("read-only")
    };

    let work_item_id = WorkItemId(1);
    let channel = SurfaceChannel::new(work_item_id, 64, 512);
    let spent_nusd = AtomicU64::new(0);

    if opts.llm_fake {
        let mut fake = FakeLlmAdapter::new(32);
        for idx in 1..=32u32 {
            fake.push_script(FakeTurnScript::text(format!(
                "[hexcore tui llm-fake] response #{idx}"
            )));
        }
        let mut session_cfg = SessionConfig::new(
            "cli-tui",
            system,
            "",
            "fake",
            "llm-fake",
            opts.max_turns,
            max_tokens,
            repos,
            opts.allow_write,
            true,
        );
        session_cfg.limit_nusd = limit_nusd;
        session_cfg.hierarchy = hierarchy;

        let tui_cfg = TuiConfig {
            work_item_id: work_item_id.0,
            provider_label: String::from("fake"),
            model_label: String::from("llm-fake"),
            posture_label,
            show_reasoning,
        };
        let res = run_tui_with_worker(
            &channel,
            tui_cfg,
            &session_cfg,
            &spent_nusd,
            &*telemetry,
            &mut fake,
        );
        let _ = telemetry.flush();
        return res;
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
    let tier_label = cfg
        .service_tier
        .wire_value()
        .unwrap_or("standard")
        .to_owned();

    let mut adapter =
        OpenAiCompatAdapter::new(cfg).map_err(|err| format!("adapter init failed: {err:?}"))?;
    let mut session_cfg = SessionConfig::new(
        "cli-tui",
        system,
        "",
        &provider_url,
        &requested_model,
        opts.max_turns,
        max_tokens,
        repos,
        opts.allow_write,
        false,
    );
    session_cfg.service_tier_label = tier_label;
    session_cfg.limit_nusd = limit_nusd;
    session_cfg.hierarchy = hierarchy;

    let tui_cfg = TuiConfig {
        work_item_id: work_item_id.0,
        provider_label: preset.as_str().to_owned(),
        model_label: requested_model,
        posture_label,
        show_reasoning,
    };
    let res = run_tui_with_worker(
        &channel,
        tui_cfg,
        &session_cfg,
        &spent_nusd,
        &*telemetry,
        &mut adapter,
    );
    let _ = telemetry.flush();
    res
}

fn run_tui_with_worker<M>(
    channel: &SurfaceChannel,
    tui_cfg: TuiConfig,
    session_cfg: &SessionConfig,
    spent_nusd: &AtomicU64,
    telemetry: &dyn TelemetryPort,
    model_port: &mut M,
) -> Result<(), String>
where
    M: hexcore_ports::model::DynDeliberativePort + Send,
{
    let mut ui_result = Ok(());
    thread::scope(|scope| {
        let _shutdown = channel.shutdown_guard();
        let worker_chan = channel.clone();
        scope.spawn(move || {
            let mut router = ModelRouter::new(model_port);
            InteractiveSurfaceDriver::run_loop(
                &worker_chan,
                &mut router,
                session_cfg,
                spent_nusd,
                telemetry,
            );
        });

        let mut sub_handle = channel.clone();
        let mut evt_handle = channel.clone();
        ui_result = run_tui(tui_cfg, &mut sub_handle, &mut evt_handle)
            .map_err(|e| format!("terminal UI error: {e}"));
    });
    ui_result
}

fn dispatch_serve(serve_opts: ServeOptions) -> Result<(), String> {
    let bind_addr: SocketAddr = serve_opts
        .bind
        .parse()
        .map_err(|e| format!("invalid --bind address `{}`: {e}", serve_opts.bind))?;
    let session_token =
        generate_session_token().map_err(|e| format!("failed to generate CSPRNG token: {e}"))?;
    let pairing_pin =
        generate_pairing_pin().map_err(|e| format!("failed to generate pairing PIN: {e}"))?;
    let tailscale_user = serve_opts.tailscale_user;
    let opts = serve_opts.session;
    let saved = config::default_config_path()
        .and_then(|p| config::load_config(&p))
        .unwrap_or_default();

    let telemetry: Arc<dyn TelemetryPort> = if opts.no_fabric {
        Arc::new(NoopTelemetryPort)
    } else if let Some(sock) = resolve_spindle_socket(opts.fabric_socket.as_deref()) {
        match FabricSpindlePipeline::connect(&sock, "hexcore-serve") {
            Ok(pipeline) => Arc::new(pipeline),
            Err(err) => {
                if opts.fabric_socket.is_some() {
                    return Err(err);
                }
                Arc::new(NoopTelemetryPort)
            }
        }
    } else {
        Arc::new(NoopTelemetryPort)
    };

    let repos = canonicalize_repos(&opts.repos)?;
    let hierarchy = if opts.no_hierarchy {
        None
    } else {
        let cwd = env::current_dir().map_err(|e| format!("failed to read cwd: {e}"))?;
        ContextHierarchy::discover(opts.context_dir.as_deref().map(Path::new), &repos, &cwd)?
    };
    let max_tokens = opts.max_tokens.or(saved.max_tokens).unwrap_or(0);
    let show_reasoning = opts
        .show_reasoning
        .or(saved.show_reasoning)
        .unwrap_or(false);
    let system = opts.system.as_deref().unwrap_or(if repos.is_empty() {
        DEFAULT_SYSTEM_PROMPT
    } else {
        WORKSPACE_SYSTEM_PROMPT
    });
    let limit_nusd = if opts.budget_usd.is_finite() && opts.budget_usd > 0.0 {
        (opts.budget_usd * 1_000_000_000.0) as u64
    } else {
        0
    };
    let posture_label = if opts.allow_write {
        String::from("write-enabled")
    } else {
        String::from("read-only")
    };

    let work_item_id = WorkItemId(1);
    let channel = SurfaceChannel::new(work_item_id, 64, 512);
    let spent_nusd = AtomicU64::new(0);

    if opts.llm_fake {
        let mut fake = FakeLlmAdapter::new(32);
        for idx in 1..=32u32 {
            fake.push_script(FakeTurnScript::text(format!(
                "[hexcore serve llm-fake] response #{idx}"
            )));
        }
        let mut session_cfg = SessionConfig::new(
            "cli-serve",
            system,
            "",
            "fake",
            "llm-fake",
            opts.max_turns,
            max_tokens,
            repos,
            opts.allow_write,
            true,
        );
        session_cfg.limit_nusd = limit_nusd;
        session_cfg.hierarchy = hierarchy;

        let web_cfg = WebSurfaceConfig {
            bind_addr,
            allow_non_loopback: serve_opts.allow_non_loopback,
            work_item_id: work_item_id.0,
            provider_label: String::from("fake"),
            model_label: String::from("llm-fake"),
            posture_label,
            show_reasoning,
            session_token,
            pairing_pin: Some(pairing_pin),
            tailscale_user,
        };
        let res = run_web_with_worker(
            &channel,
            web_cfg,
            &session_cfg,
            &spent_nusd,
            &*telemetry,
            &mut fake,
        );
        let _ = telemetry.flush();
        return res;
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
    let tier_label = cfg
        .service_tier
        .wire_value()
        .unwrap_or("standard")
        .to_owned();

    let mut adapter =
        OpenAiCompatAdapter::new(cfg).map_err(|err| format!("adapter init failed: {err:?}"))?;
    let mut session_cfg = SessionConfig::new(
        "cli-serve",
        system,
        "",
        &provider_url,
        &requested_model,
        opts.max_turns,
        max_tokens,
        repos,
        opts.allow_write,
        false,
    );
    session_cfg.service_tier_label = tier_label;
    session_cfg.limit_nusd = limit_nusd;
    session_cfg.hierarchy = hierarchy;

    let web_cfg = WebSurfaceConfig {
        bind_addr,
        allow_non_loopback: serve_opts.allow_non_loopback,
        work_item_id: work_item_id.0,
        provider_label: preset.as_str().to_owned(),
        model_label: requested_model,
        posture_label,
        show_reasoning,
        session_token,
        pairing_pin: Some(pairing_pin),
        tailscale_user,
    };
    let res = run_web_with_worker(
        &channel,
        web_cfg,
        &session_cfg,
        &spent_nusd,
        &*telemetry,
        &mut adapter,
    );
    let _ = telemetry.flush();
    res
}

fn run_web_with_worker<M>(
    channel: &SurfaceChannel,
    web_cfg: WebSurfaceConfig,
    session_cfg: &SessionConfig,
    spent_nusd: &AtomicU64,
    telemetry: &dyn TelemetryPort,
    model_port: &mut M,
) -> Result<(), String>
where
    M: hexcore_ports::model::DynDeliberativePort + Send,
{
    let pin_display = web_cfg.pairing_pin.clone();
    let ts_user_display = web_cfg.tailscale_user.clone();
    let shutdown = Arc::new(AtomicBool::new(false));
    let mut ui_result = Ok(());
    thread::scope(|scope| {
        let _shutdown_guard = channel.shutdown_guard();
        let worker_chan = channel.clone();
        scope.spawn(move || {
            let mut router = ModelRouter::new(model_port);
            InteractiveSurfaceDriver::run_loop(
                &worker_chan,
                &mut router,
                session_cfg,
                spent_nusd,
                telemetry,
            );
        });

        let sub_handle = channel.clone();
        let evt_handle = channel.clone();
        ui_result = run_web_surface(
            web_cfg,
            sub_handle,
            evt_handle,
            Arc::clone(&shutdown),
            move |addr| {
                println!("HexCore mobile web UI listening on http://{addr}");
                if let Some(ref ts_user) = ts_user_display {
                    println!(
                        "Tailscale SSO enabled for: {ts_user} (zero-click unlock via tailscale serve)"
                    );
                }
                if let Some(ref pin) = pin_display {
                    println!("6-digit pairing PIN (5 attempts max): {pin}");
                }
                println!(
                    "Secure mobile access (zero open ports): sudo tailscale serve --bg --https=8443 http://{addr}"
                );
                println!("Press Ctrl+C to stop.");
            },
        );
    });
    ui_result
}

fn dispatch_unimplemented_surface(mode: CliMode) -> ExitCode {
    let label = match mode {
        CliMode::Rpc => "rpc",
        CliMode::Mcp => "mcp",
        CliMode::Ci { .. } => "ci",
        _ => "surface",
    };
    eprintln!(
        "hexcore error: driving surface `{label}` is not yet wired (`not_run`); use `hexcore run` or `hexcore tui`"
    );
    ExitCode::from(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unimplemented_surface_fails_closed_and_fake_run_routes_via_runtime() {
        assert_eq!(
            dispatch_unimplemented_surface(CliMode::Rpc),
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
            repos: Vec::new(),
            max_turns: 4,
            allow_write: false,
            budget_usd: 1.00,
            fabric_socket: None,
            no_fabric: true,
            context_dir: None,
            no_hierarchy: true,
        })
        .expect("llm-fake run succeeds via hexcore-runtime");

        let tmp = std::env::temp_dir().join(format!("hexcore-cli-repo-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");
        fs::write(tmp.join("README.md"), "# Sample\n").expect("write");
        dispatch_run(RunOptions {
            prompt: String::from("inspect sample repo"),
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
            repos: vec![(String::from("sample"), tmp.to_string_lossy().into_owned())],
            max_turns: 4,
            allow_write: false,
            budget_usd: 1.00,
            fabric_socket: None,
            no_fabric: true,
            context_dir: None,
            no_hierarchy: true,
        })
        .expect("llm-fake grounded run succeeds via hexcore-runtime");

        dispatch_context(ContextCommand::Init {
            dir: Some(tmp.to_string_lossy().into_owned()),
            initiative: Some(String::from("demo")),
        })
        .expect("context init");
        dispatch_context(ContextCommand::Status {
            dir: Some(tmp.to_string_lossy().into_owned()),
        })
        .expect("context status");
        dispatch_run(RunOptions {
            prompt: String::from("run with hierarchy"),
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
            repos: Vec::new(),
            max_turns: 2,
            allow_write: false,
            budget_usd: 1.00,
            fabric_socket: None,
            no_fabric: true,
            context_dir: Some(tmp.to_string_lossy().into_owned()),
            no_hierarchy: false,
        })
        .expect("llm-fake hierarchy run succeeds");
        assert!(tmp.join(".hexcore/state/session_handoff.md").is_file());
        let _ = fs::remove_dir_all(&tmp);
    }
}
