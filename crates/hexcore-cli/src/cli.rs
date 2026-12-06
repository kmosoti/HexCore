//! CLI argument parsing and environment allowlist filtering for `hexcore`.

use llm_openai_compat::{ProviderPreset, ServiceTier, SpotFallback};

/// Parsed CLI command action.
#[derive(Debug, Clone, PartialEq)]
pub enum CliAction {
    Help,
    Version,
    Execute(CliMode),
}

/// Credential management subcommands (`hexcore auth ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthCommand {
    Set { provider: ProviderPreset },
    Status,
    Clear { provider: ProviderPreset },
}

/// Persistent default config subcommands (`hexcore config ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigCommand {
    Show,
    Clear,
    Set {
        provider: Option<ProviderPreset>,
        model: Option<String>,
        base_url: Option<String>,
        service_tier: Option<ServiceTier>,
        spot_fallback: Option<SpotFallback>,
        max_tokens: Option<u32>,
        max_retries: Option<u32>,
        show_reasoning: Option<bool>,
    },
}

/// Model discovery options (`hexcore models ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelsOptions {
    pub provider: Option<ProviderPreset>,
    pub base_url: Option<String>,
    pub filter: Option<String>,
}

/// Options for `hexcore run` (or shorthand `hexcore "<prompt>"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunOptions {
    pub prompt: String,
    pub llm_fake: bool,
    pub provider: Option<ProviderPreset>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub service_tier: Option<ServiceTier>,
    pub spot_fallback: Option<SpotFallback>,
    pub max_retries: Option<u32>,
    pub system: Option<String>,
    pub max_tokens: Option<u32>,
    pub ask_key: bool,
    pub save_key: bool,
    pub show_reasoning: Option<bool>,
}

/// Options for `hexcore experiment` (state-machine harness & benchmark).
#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentOptions {
    pub llm_fake: bool,
    pub provider: Option<ProviderPreset>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub service_tier: Option<ServiceTier>,
    pub spot_fallback: Option<SpotFallback>,
    pub max_retries: Option<u32>,
    pub budget_usd: f64,
    pub bench_iters: u32,
}

/// Options for `hexcore farm` (multi-turn tool-calling dataset farmer & audit runner).
#[derive(Debug, Clone, PartialEq)]
pub struct FarmOptions {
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
    pub convergence_policy: Option<String>,
    pub limit: usize,
    pub concurrency: usize,
    pub max_turns: usize,
    pub budget_usd: f64,
    pub fabric_socket: Option<String>,
    pub no_fabric: bool,
}

/// Driving surface, auth/config/models/experiment/farm command, or internal sandbox re-exec mode.
#[derive(Debug, Clone, PartialEq)]
pub enum CliMode {
    Tui,
    Run(RunOptions),
    Experiment(ExperimentOptions),
    Farm(Box<FarmOptions>),
    Ci { work_item: String, llm_fake: bool },
    Auth(AuthCommand),
    Config(ConfigCommand),
    Models(ModelsOptions),
    Rpc,
    Mcp,
    InternalSandboxReexec { pipe_fd: i32 },
}

/// Default allowlisted non-secret environment variable keys propagated to sandboxed children.
pub const CHILD_ENV_ALLOWLIST: &[&str] = &["PATH", "TERM", "LANG", "LC_ALL"];

/// Dynamic-linker injection environment variables rejected during pre-main hardening.
pub const FORBIDDEN_LOADER_VARS: &[&str] = &["LD_PRELOAD", "LD_AUDIT", "DYLD_INSERT_LIBRARIES"];

/// Parses command-line arguments (excluding `argv[0]`).
pub fn parse_args<I>(args: I) -> Result<CliAction, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter();
    let Some(first) = iter.next() else {
        return Ok(CliAction::Execute(CliMode::Tui));
    };

    match first.as_str() {
        "-h" | "--help" | "help" => Ok(CliAction::Help),
        "-V" | "--version" => Ok(CliAction::Version),
        "tui" => {
            if let Some(extra) = iter.next() {
                return Err(format!("unexpected argument for `tui`: {extra}"));
            }
            Ok(CliAction::Execute(CliMode::Tui))
        }
        "rpc" => {
            if let Some(extra) = iter.next() {
                return Err(format!("unexpected argument for `rpc`: {extra}"));
            }
            Ok(CliAction::Execute(CliMode::Rpc))
        }
        "mcp" => {
            if let Some(extra) = iter.next() {
                return Err(format!("unexpected argument for `mcp`: {extra}"));
            }
            Ok(CliAction::Execute(CliMode::Mcp))
        }
        "auth" => parse_auth(iter),
        "config" => parse_config(iter),
        "models" => parse_models(iter),
        "experiment" => parse_experiment(iter),
        "farm" => parse_farm(iter),
        "run" => parse_run(iter, None),
        "ci" => parse_ci(iter),
        "--internal-sandbox-reexec" => parse_reexec(iter),
        flag if flag.starts_with('-') => Err(format!("unknown flag `{flag}` (use --help)")),
        shorthand_prompt => parse_run(iter, Some(shorthand_prompt.to_owned())),
    }
}

fn parse_auth<I>(mut iter: I) -> Result<CliAction, String>
where
    I: Iterator<Item = String>,
{
    let Some(sub) = iter.next() else {
        return Err(String::from(
            "missing auth subcommand; expected `set`, `status`, or `clear`",
        ));
    };
    let cmd = match sub.as_str() {
        "set" => {
            let provider = match iter.next() {
                Some(p) => ProviderPreset::parse(&p)?,
                None => ProviderPreset::Fireworks,
            };
            if let Some(extra) = iter.next() {
                return Err(format!("unexpected argument for `auth set`: {extra}"));
            }
            AuthCommand::Set { provider }
        }
        "status" => {
            if let Some(extra) = iter.next() {
                return Err(format!("unexpected argument for `auth status`: {extra}"));
            }
            AuthCommand::Status
        }
        "clear" => {
            let provider = match iter.next() {
                Some(p) => ProviderPreset::parse(&p)?,
                None => ProviderPreset::Fireworks,
            };
            if let Some(extra) = iter.next() {
                return Err(format!("unexpected argument for `auth clear`: {extra}"));
            }
            AuthCommand::Clear { provider }
        }
        other => {
            return Err(format!(
                "unknown auth subcommand `{other}`; expected `set`, `status`, or `clear`"
            ));
        }
    };
    Ok(CliAction::Execute(CliMode::Auth(cmd)))
}

fn parse_config<I>(mut iter: I) -> Result<CliAction, String>
where
    I: Iterator<Item = String>,
{
    let Some(sub) = iter.next() else {
        return Ok(CliAction::Execute(CliMode::Config(ConfigCommand::Show)));
    };
    match sub.as_str() {
        "show" => {
            if let Some(extra) = iter.next() {
                return Err(format!("unexpected argument for `config show`: {extra}"));
            }
            Ok(CliAction::Execute(CliMode::Config(ConfigCommand::Show)))
        }
        "clear" => {
            if let Some(extra) = iter.next() {
                return Err(format!("unexpected argument for `config clear`: {extra}"));
            }
            Ok(CliAction::Execute(CliMode::Config(ConfigCommand::Clear)))
        }
        "set" => {
            let mut provider = None;
            let mut model = None;
            let mut base_url = None;
            let mut service_tier = None;
            let mut spot_fallback = None;
            let mut max_tokens = None;
            let mut max_retries = None;
            let mut show_reasoning = None;
            let mut any_set = false;

            while let Some(arg) = iter.next() {
                match arg.as_str() {
                    "--provider" => {
                        let raw = iter
                            .next()
                            .ok_or("--provider requires `fireworks` or `local`")?;
                        provider = Some(ProviderPreset::parse(&raw)?);
                        any_set = true;
                    }
                    "--model" => {
                        let raw = iter.next().ok_or("--model requires a model identifier")?;
                        model = Some(raw);
                        any_set = true;
                    }
                    "--base-url" => {
                        let raw = iter.next().ok_or("--base-url requires a URL")?;
                        base_url = Some(raw);
                        any_set = true;
                    }
                    "--service-tier" => {
                        let raw = iter
                            .next()
                            .ok_or("--service-tier requires `standard`, `spot`, or `priority`")?;
                        service_tier = Some(ServiceTier::parse(&raw)?);
                        any_set = true;
                    }
                    "--spot-fallback" => {
                        let raw = iter
                            .next()
                            .ok_or("--spot-fallback requires `none` or `standard`")?;
                        spot_fallback = Some(SpotFallback::parse(&raw)?);
                        any_set = true;
                    }
                    "--max-tokens" => {
                        let raw = iter
                            .next()
                            .ok_or("--max-tokens requires a positive integer")?;
                        let n = raw
                            .parse::<u32>()
                            .map_err(|_| format!("invalid --max-tokens integer `{raw}`"))?;
                        if n == 0 {
                            return Err(String::from("--max-tokens must be >= 1"));
                        }
                        max_tokens = Some(n);
                        any_set = true;
                    }
                    "--max-retries" => {
                        let raw = iter.next().ok_or("--max-retries requires an integer")?;
                        let n = raw
                            .parse::<u32>()
                            .map_err(|_| format!("invalid --max-retries integer `{raw}`"))?;
                        max_retries = Some(n);
                        any_set = true;
                    }
                    "--show-reasoning" => {
                        let raw = iter
                            .next()
                            .ok_or("--show-reasoning requires `true` or `false`")?;
                        show_reasoning = Some(match raw.trim().to_ascii_lowercase().as_str() {
                            "true" | "1" | "yes" => true,
                            "false" | "0" | "no" => false,
                            other => {
                                return Err(format!(
                                    "invalid --show-reasoning value `{other}`; expected `true` or `false`"
                                ));
                            }
                        });
                        any_set = true;
                    }
                    other => return Err(format!("unknown flag for `config set`: `{other}`")),
                }
            }
            if !any_set {
                return Err(String::from(
                    "`config set` requires at least one option (--provider, --model, --base-url, --service-tier, --spot-fallback, --max-tokens, --max-retries, --show-reasoning)",
                ));
            }
            Ok(CliAction::Execute(CliMode::Config(ConfigCommand::Set {
                provider,
                model,
                base_url,
                service_tier,
                spot_fallback,
                max_tokens,
                max_retries,
                show_reasoning,
            })))
        }
        other => Err(format!(
            "unknown config subcommand `{other}`; expected `show`, `set`, or `clear`"
        )),
    }
}

fn parse_models<I>(mut iter: I) -> Result<CliAction, String>
where
    I: Iterator<Item = String>,
{
    let mut provider = None;
    let mut base_url = None;
    let mut filter = None;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--provider" => {
                let raw = iter
                    .next()
                    .ok_or("--provider requires `fireworks` or `local`")?;
                provider = Some(ProviderPreset::parse(&raw)?);
            }
            "--base-url" => {
                let raw = iter.next().ok_or("--base-url requires a URL")?;
                base_url = Some(raw);
            }
            "--filter" => {
                let raw = iter.next().ok_or("--filter requires a substring")?;
                filter = Some(raw);
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown flag for `models`: `{flag}`"));
            }
            positional => {
                if filter.is_some() {
                    return Err(format!(
                        "unexpected extra positional argument `{positional}` for `models`"
                    ));
                }
                filter = Some(positional.to_owned());
            }
        }
    }

    Ok(CliAction::Execute(CliMode::Models(ModelsOptions {
        provider,
        base_url,
        filter,
    })))
}

fn parse_experiment<I>(mut iter: I) -> Result<CliAction, String>
where
    I: Iterator<Item = String>,
{
    let mut llm_fake = false;
    let mut provider = None;
    let mut base_url = None;
    let mut model = None;
    let mut service_tier = None;
    let mut spot_fallback = None;
    let mut max_retries = None;
    let mut budget_usd = 1.00_f64;
    let mut bench_iters = 1_u32;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--llm-fake" => llm_fake = true,
            "--provider" => {
                let raw = iter
                    .next()
                    .ok_or("--provider requires `fireworks` or `local`")?;
                provider = Some(ProviderPreset::parse(&raw)?);
            }
            "--base-url" => {
                let raw = iter.next().ok_or("--base-url requires a URL")?;
                base_url = Some(raw);
            }
            "--model" => {
                let raw = iter.next().ok_or("--model requires a model identifier")?;
                model = Some(raw);
            }
            "--service-tier" => {
                let raw = iter
                    .next()
                    .ok_or("--service-tier requires `standard`, `spot`, or `priority`")?;
                service_tier = Some(ServiceTier::parse(&raw)?);
            }
            "--spot-fallback" => {
                let raw = iter
                    .next()
                    .ok_or("--spot-fallback requires `none` or `standard`")?;
                spot_fallback = Some(SpotFallback::parse(&raw)?);
            }
            "--max-retries" => {
                let raw = iter.next().ok_or("--max-retries requires an integer")?;
                max_retries = Some(
                    raw.parse::<u32>()
                        .map_err(|_| format!("invalid --max-retries `{raw}`"))?,
                );
            }
            "--budget-usd" => {
                let raw = iter.next().ok_or("--budget-usd requires a dollar amount")?;
                let parsed = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --budget-usd `{raw}`"))?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(String::from(
                        "--budget-usd must be a positive finite number",
                    ));
                }
                budget_usd = parsed;
            }
            "--bench-iters" => {
                let raw = iter
                    .next()
                    .ok_or("--bench-iters requires a positive integer")?;
                bench_iters = raw
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --bench-iters `{raw}`"))?;
                if bench_iters == 0 {
                    return Err(String::from("--bench-iters must be >= 1"));
                }
            }
            other => return Err(format!("unknown argument for `experiment`: `{other}`")),
        }
    }

    Ok(CliAction::Execute(CliMode::Experiment(ExperimentOptions {
        llm_fake,
        provider,
        base_url,
        model,
        service_tier,
        spot_fallback,
        max_retries,
        budget_usd,
        bench_iters,
    })))
}

fn parse_farm<I>(mut iter: I) -> Result<CliAction, String>
where
    I: Iterator<Item = String>,
{
    let mut llm_fake = false;
    let mut provider = None;
    let mut base_url = None;
    let mut model = None;
    let mut service_tier = None;
    let mut spot_fallback = None;
    let mut max_retries = None;
    let mut out_path = String::from("hexcore-farm.jsonl");
    let mut manifest = None;
    let mut repos: Vec<(String, String)> = Vec::new();
    let mut reports_dir = None;
    let mut convergence_policy = None;
    let mut limit = 50usize;
    let mut concurrency = 4usize;
    let mut max_turns = 6usize;
    let mut budget_usd = 1.00_f64;
    let mut fabric_socket = None;
    let mut no_fabric = false;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--llm-fake" => llm_fake = true,
            "--no-fabric" => no_fabric = true,
            "--provider" => {
                let raw = iter
                    .next()
                    .ok_or("--provider requires `fireworks` or `local`")?;
                provider = Some(ProviderPreset::parse(&raw)?);
            }
            "--base-url" => {
                base_url = Some(iter.next().ok_or("--base-url requires a URL")?);
            }
            "--model" => {
                model = Some(iter.next().ok_or("--model requires a model identifier")?);
            }
            "--service-tier" => {
                let raw = iter
                    .next()
                    .ok_or("--service-tier requires `standard`, `spot`, or `priority`")?;
                service_tier = Some(ServiceTier::parse(&raw)?);
            }
            "--spot-fallback" => {
                let raw = iter
                    .next()
                    .ok_or("--spot-fallback requires `none` or `standard`")?;
                spot_fallback = Some(SpotFallback::parse(&raw)?);
            }
            "--max-retries" => {
                let raw = iter.next().ok_or("--max-retries requires an integer")?;
                max_retries = Some(
                    raw.parse::<u32>()
                        .map_err(|_| format!("invalid --max-retries `{raw}`"))?,
                );
            }
            "--out" => {
                out_path = iter.next().ok_or("--out requires a file path")?;
            }
            "--manifest" => {
                manifest = Some(iter.next().ok_or("--manifest requires a JSONL path")?);
            }
            "--repo" => {
                let spec = iter.next().ok_or("--repo requires `<alias>=<directory>`")?;
                let (alias, dir) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("invalid --repo `{spec}`; expected `<alias>=<dir>`"))?;
                if alias.trim().is_empty() || dir.trim().is_empty() {
                    return Err(format!(
                        "invalid --repo `{spec}`; alias and directory must be non-empty"
                    ));
                }
                repos.push((alias.trim().to_owned(), dir.trim().to_owned()));
            }
            "--reports-dir" => {
                reports_dir = Some(
                    iter.next()
                        .ok_or("--reports-dir requires a directory path")?,
                );
            }
            "--convergence-policy" => {
                let raw = iter.next().ok_or(
                    "--convergence-policy requires `auto`, `two-stage-escalation`, `tool-result-notice`, `tool-choice-none`, or `prose-user-notice`",
                )?;
                let trimmed = raw.trim();
                if trimmed == "auto" {
                    convergence_policy = None;
                } else {
                    hexcore_ports::model::ConvergencePolicy::parse(trimmed)
                        .map_err(|e| format!("invalid --convergence-policy `{raw}`: {e}"))?;
                    convergence_policy = Some(trimmed.to_owned());
                }
            }
            "--limit" => {
                let raw = iter.next().ok_or("--limit requires a positive integer")?;
                limit = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --limit `{raw}`"))?;
                if limit == 0 {
                    return Err(String::from("--limit must be >= 1"));
                }
            }
            "--concurrency" => {
                let raw = iter
                    .next()
                    .ok_or("--concurrency requires a positive integer")?;
                concurrency = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --concurrency `{raw}`"))?;
                if concurrency == 0 {
                    return Err(String::from("--concurrency must be >= 1"));
                }
            }
            "--max-turns" => {
                let raw = iter
                    .next()
                    .ok_or("--max-turns requires a positive integer")?;
                max_turns = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-turns `{raw}`"))?;
                if max_turns == 0 {
                    return Err(String::from("--max-turns must be >= 1"));
                }
            }
            "--budget-usd" => {
                let raw = iter.next().ok_or("--budget-usd requires a dollar amount")?;
                let parsed = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --budget-usd `{raw}`"))?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(String::from(
                        "--budget-usd must be a positive finite number",
                    ));
                }
                budget_usd = parsed;
            }
            "--fabric-socket" => {
                fabric_socket = Some(
                    iter.next()
                        .ok_or("--fabric-socket requires a socket path")?,
                );
            }
            other => return Err(format!("unknown argument for `farm`: `{other}`")),
        }
    }

    Ok(CliAction::Execute(CliMode::Farm(Box::new(FarmOptions {
        llm_fake,
        provider,
        base_url,
        model,
        service_tier,
        spot_fallback,
        max_retries,
        out_path,
        manifest,
        repos,
        reports_dir,
        convergence_policy,
        limit,
        concurrency,
        max_turns,
        budget_usd,
        fabric_socket,
        no_fabric,
    }))))
}

fn parse_run<I>(mut iter: I, initial_prompt: Option<String>) -> Result<CliAction, String>
where
    I: Iterator<Item = String>,
{
    let mut llm_fake = false;
    let mut provider = None;
    let mut base_url = None;
    let mut model = None;
    let mut service_tier = None;
    let mut spot_fallback = None;
    let mut max_retries = None;
    let mut system = None;
    let mut max_tokens = None;
    let mut ask_key = false;
    let mut save_key = false;
    let mut show_reasoning = None;
    let mut prompt = initial_prompt;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--llm-fake" => llm_fake = true,
            "--ask-key" => ask_key = true,
            "--save-key" => save_key = true,
            "--show-reasoning" => show_reasoning = Some(true),
            "--no-reasoning" => show_reasoning = Some(false),
            "--provider" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| String::from("--provider requires `fireworks` or `local`"))?;
                provider = Some(ProviderPreset::parse(&raw)?);
            }
            "--base-url" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| String::from("--base-url requires a URL"))?;
                base_url = Some(raw);
            }
            "--model" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| String::from("--model requires a model identifier"))?;
                model = Some(raw);
            }
            "--service-tier" => {
                let raw = iter.next().ok_or_else(|| {
                    String::from("--service-tier requires `standard`, `spot`, or `priority`")
                })?;
                service_tier = Some(ServiceTier::parse(&raw)?);
            }
            "--spot-fallback" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| String::from("--spot-fallback requires `none` or `standard`"))?;
                spot_fallback = Some(SpotFallback::parse(&raw)?);
            }
            "--max-retries" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| String::from("--max-retries requires an integer"))?;
                let n = raw
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --max-retries integer `{raw}`"))?;
                max_retries = Some(n);
            }
            "--system" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| String::from("--system requires a prompt string"))?;
                system = Some(raw);
            }
            "--max-tokens" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| String::from("--max-tokens requires a positive integer"))?;
                let n = raw
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --max-tokens integer `{raw}`"))?;
                if n == 0 {
                    return Err(String::from("--max-tokens must be >= 1"));
                }
                max_tokens = Some(n);
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown flag `{flag}`"));
            }
            positional => {
                if prompt.is_some() {
                    return Err(format!(
                        "unexpected extra positional argument `{positional}`"
                    ));
                }
                prompt = Some(positional.to_owned());
            }
        }
    }

    let Some(prompt) = prompt else {
        return Err(String::from("missing required <prompt> argument"));
    };

    Ok(CliAction::Execute(CliMode::Run(RunOptions {
        prompt,
        llm_fake,
        provider,
        base_url,
        model,
        service_tier,
        spot_fallback,
        max_retries,
        system,
        max_tokens,
        ask_key,
        save_key,
        show_reasoning,
    })))
}

fn parse_ci<I>(iter: I) -> Result<CliAction, String>
where
    I: Iterator<Item = String>,
{
    let mut llm_fake = false;
    let mut value: Option<String> = None;

    for arg in iter {
        match arg.as_str() {
            "--llm-fake" => llm_fake = true,
            flag if flag.starts_with('-') => {
                return Err(format!("unknown flag `{flag}`"));
            }
            positional => {
                if value.is_some() {
                    return Err(format!(
                        "unexpected extra positional argument `{positional}`"
                    ));
                }
                value = Some(positional.to_owned());
            }
        }
    }

    let Some(work_item) = value else {
        return Err(String::from("missing required <work_item> argument"));
    };

    Ok(CliAction::Execute(CliMode::Ci {
        work_item,
        llm_fake,
    }))
}

fn parse_reexec<I>(mut iter: I) -> Result<CliAction, String>
where
    I: Iterator<Item = String>,
{
    let mut pipe_fd: Option<i32> = None;
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--pipe-fd" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| String::from("--pipe-fd requires an integer descriptor"))?;
                let parsed: i32 = raw
                    .parse()
                    .map_err(|_| format!("invalid --pipe-fd integer `{raw}`"))?;
                if parsed < 3 {
                    return Err(format!("--pipe-fd must be >= 3, got {parsed}"));
                }
                pipe_fd = Some(parsed);
            }
            other => return Err(format!("unexpected reexec flag `{other}`")),
        }
    }

    let pipe_fd =
        pipe_fd.ok_or_else(|| String::from("--internal-sandbox-reexec requires --pipe-fd <fd>"))?;
    Ok(CliAction::Execute(CliMode::InternalSandboxReexec {
        pipe_fd,
    }))
}

/// Filters an inherited environment iterator down to non-secret allowlisted keys (`O(E_env)`).
#[must_use]
pub fn scrub_child_env_allowlist<'a, I>(vars: I) -> Vec<(String, String)>
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
{
    vars.into_iter()
        .filter(|(k, _)| CHILD_ENV_ALLOWLIST.contains(k))
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect()
}

/// Returns concise usage text for `hexcore`.
#[must_use]
pub const fn usage_text() -> &'static str {
    concat!(
        "Usage:\n",
        "  hexcore \"<prompt>\"                                  # shorthand using saved defaults\n",
        "  hexcore auth <set [fireworks|local] | status | clear [fireworks|local]>\n",
        "  hexcore models [--provider fireworks|local] [--base-url <url>] [--filter <substr>]\n",
        "  hexcore experiment [--llm-fake] [--provider fireworks|local] [--model <id>]\n",
        "                     [--service-tier standard|spot|priority] [--budget-usd <usd>]\n",
        "                     [--bench-iters <n>]\n",
        "  hexcore farm [--manifest <jsonl>] [--repo <alias>=<dir>]... [--reports-dir <dir>]\n",
        "               [--convergence-policy <auto|two-stage-escalation|tool-result-notice|tool-choice-none|prose-user-notice>]\n",
        "               [--out <jsonl>] [--limit <n>] [--concurrency <n>] [--max-turns <n>]\n",
        "               [--budget-usd <usd>] [--fabric-socket <sock> | --no-fabric] [--llm-fake]\n",
        "  hexcore config <show | set [--provider ...] [--model ...] [--service-tier ...] ... | clear>\n",
        "  hexcore run [--llm-fake] [--provider fireworks|local] [--base-url <url>]\n",
        "              [--model <id>] [--service-tier standard|spot|priority]\n",
        "              [--spot-fallback none|standard] [--max-retries <n>]\n",
        "              [--system <text>] [--max-tokens <n>] [--ask-key] [--save-key]\n",
        "              [--show-reasoning | --no-reasoning] <prompt>\n",
        "  hexcore ci [--llm-fake] <work_item>\n",
        "  hexcore <tui | rpc | mcp>"
    )
}

#[cfg(test)]
mod tests {
    use llm_openai_compat::{ProviderPreset, ServiceTier, SpotFallback};

    use super::{
        AuthCommand, CliAction, CliMode, ConfigCommand, ModelsOptions, RunOptions, parse_args,
        scrub_child_env_allowlist,
    };

    #[test]
    fn parses_default_and_surface_modes() {
        assert_eq!(
            parse_args(Vec::<String>::new()),
            Ok(CliAction::Execute(CliMode::Tui))
        );
        assert_eq!(
            parse_args(["Explain HexCore"].into_iter().map(str::to_owned)),
            Ok(CliAction::Execute(CliMode::Run(RunOptions {
                prompt: String::from("Explain HexCore"),
                llm_fake: false,
                provider: None,
                base_url: None,
                model: None,
                service_tier: None,
                spot_fallback: None,
                max_retries: None,
                system: None,
                max_tokens: None,
                ask_key: false,
                save_key: false,
                show_reasoning: None,
            })))
        );
        assert_eq!(
            parse_args(
                ["run", "--llm-fake", "audit repo"]
                    .into_iter()
                    .map(str::to_owned)
            ),
            Ok(CliAction::Execute(CliMode::Run(RunOptions {
                prompt: String::from("audit repo"),
                llm_fake: true,
                provider: None,
                base_url: None,
                model: None,
                service_tier: None,
                spot_fallback: None,
                max_retries: None,
                system: None,
                max_tokens: None,
                ask_key: false,
                save_key: false,
                show_reasoning: None,
            })))
        );
        assert_eq!(
            parse_args(
                ["models", "--filter", "nemotron"]
                    .into_iter()
                    .map(str::to_owned)
            ),
            Ok(CliAction::Execute(CliMode::Models(ModelsOptions {
                provider: None,
                base_url: None,
                filter: Some(String::from("nemotron")),
            })))
        );
        assert_eq!(
            parse_args(
                [
                    "config",
                    "set",
                    "--provider",
                    "fireworks",
                    "--service-tier",
                    "spot",
                    "--spot-fallback",
                    "none"
                ]
                .into_iter()
                .map(str::to_owned)
            ),
            Ok(CliAction::Execute(CliMode::Config(ConfigCommand::Set {
                provider: Some(ProviderPreset::Fireworks),
                model: None,
                base_url: None,
                service_tier: Some(ServiceTier::Spot),
                spot_fallback: Some(SpotFallback::None),
                max_tokens: None,
                max_retries: None,
                show_reasoning: None,
            })))
        );
        assert_eq!(
            parse_args(["auth", "set", "fireworks"].into_iter().map(str::to_owned)),
            Ok(CliAction::Execute(CliMode::Auth(AuthCommand::Set {
                provider: ProviderPreset::Fireworks,
            })))
        );
        assert_eq!(
            parse_args(["ci", "task.json"].into_iter().map(str::to_owned)),
            Ok(CliAction::Execute(CliMode::Ci {
                work_item: String::from("task.json"),
                llm_fake: false,
            }))
        );
    }

    #[test]
    fn rejects_invalid_reexec_fd_and_unknown_flags() {
        assert!(
            parse_args(
                ["--internal-sandbox-reexec", "--pipe-fd", "2"]
                    .into_iter()
                    .map(str::to_owned)
            )
            .is_err()
        );
        assert_eq!(
            parse_args(
                ["--internal-sandbox-reexec", "--pipe-fd", "5"]
                    .into_iter()
                    .map(str::to_owned)
            ),
            Ok(CliAction::Execute(CliMode::InternalSandboxReexec {
                pipe_fd: 5
            }))
        );
        assert!(parse_args(["--bogus"].into_iter().map(str::to_owned)).is_err());
    }

    #[test]
    fn scrubs_secrets_and_loader_vars_from_child_env() {
        let env = [
            ("PATH", "/usr/bin"),
            ("OPENAI_API_KEY", "sk-secret"),
            ("LD_PRELOAD", "/tmp/evil.so"),
            ("TERM", "xterm-256color"),
            ("AWS_SECRET_ACCESS_KEY", "aws-secret"),
        ];
        let clean = scrub_child_env_allowlist(env);
        assert_eq!(
            clean,
            vec![
                (String::from("PATH"), String::from("/usr/bin")),
                (String::from("TERM"), String::from("xterm-256color")),
            ]
        );
    }

    #[test]
    fn parses_farm_manifest_repos_and_reports_flags() {
        let parsed = parse_args(
            [
                "farm",
                "--manifest",
                "manifest.jsonl",
                "--repo",
                "fabrico11y=repo_a",
                "--repo",
                "hexcore=repo_b",
                "--reports-dir",
                "reports",
                "--convergence-policy",
                "tool-result-notice",
                "--limit",
                "60",
                "--max-turns",
                "10",
            ]
            .into_iter()
            .map(str::to_owned),
        );
        match parsed {
            Ok(CliAction::Execute(CliMode::Farm(opts))) => {
                assert_eq!(opts.manifest.as_deref(), Some("manifest.jsonl"));
                assert_eq!(
                    opts.repos,
                    vec![
                        (String::from("fabrico11y"), String::from("repo_a")),
                        (String::from("hexcore"), String::from("repo_b")),
                    ]
                );
                assert_eq!(opts.reports_dir.as_deref(), Some("reports"));
                assert_eq!(
                    opts.convergence_policy.as_deref(),
                    Some("tool-result-notice")
                );
                assert_eq!(opts.limit, 60);
                assert_eq!(opts.max_turns, 10);
            }
            other => panic!("unexpected parse result: {other:?}"),
        }
        assert!(
            parse_args(
                ["farm", "--repo", "missing_equals"]
                    .into_iter()
                    .map(str::to_owned)
            )
            .is_err()
        );
        assert!(
            parse_args(
                ["farm", "--convergence-policy", "invalid"]
                    .into_iter()
                    .map(str::to_owned)
            )
            .is_err()
        );
    }
}
