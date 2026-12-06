//! Single fat-LTO CLI entrypoint and composition root for HexCore.

mod bootstrap;
mod cli;
mod credentials;

use std::env;
use std::io::{self, Write};
use std::process::ExitCode;

use hexcore_ports::containment::SandboxBootstrapPort;
use hexcore_ports::model::{ModelStreamDelta, ModelStreamPort, StratifiedPrompt};
use hexcore_runtime::RuntimeConfig;
use llm_fake::{FakeLlmAdapter, FakeTurnScript};
use llm_openai_compat::{OpenAiCompatAdapter, OpenAiCompatConfig, ProviderPreset};

use crate::cli::{AuthCommand, CliAction, CliMode, RunOptions};

const DEFAULT_SYSTEM_PROMPT: &str =
    "You are HexCore, a concise, accurate Sans-I/O engineering assistant.";

fn main() -> ExitCode {
    let mut bootstrap = CliSandboxBootstrap::new();
    if let Err(err) = bootstrap.harden_pre_main() {
        bootstrap.fail_closed(err);
    }
    let status = bootstrap.status.take().unwrap_or_else(|| {
        bootstrap::fail_closed("pre-main hardening produced empty status");
    });

    let action = match cli::parse_args(env::args().skip(1)) {
        Ok(action) => action,
        Err(err) => {
            eprintln!("hexcore-cli error: {err}");
            return ExitCode::from(2);
        }
    };

    match action {
        CliAction::Help => {
            println!("{}", cli::usage_text());
            ExitCode::SUCCESS
        }
        CliAction::Version => {
            println!("hexcore-cli {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        CliAction::Execute(CliMode::InternalSandboxReexec { pipe_fd }) => {
            bootstrap::execute_sandbox_reexec(pipe_fd, &mut bootstrap)
        }
        CliAction::Execute(CliMode::Auth(cmd)) => match dispatch_auth(cmd) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("hexcore-cli auth error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Execute(CliMode::Run(opts)) => match dispatch_run(opts, &status) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("hexcore-cli run error: {err}");
                ExitCode::FAILURE
            }
        },
        CliAction::Execute(mode) => dispatch_surface(mode, status),
    }
}

use crate::bootstrap::CliSandboxBootstrap;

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

fn dispatch_run(opts: RunOptions, status: &bootstrap::HardeningStatus) -> Result<(), String> {
    let config = RuntimeConfig::new();
    let _ = (
        config.kernel(),
        status.core_dumps_disabled,
        status.child_env.len(),
    );

    let system = opts.system.as_deref().unwrap_or(DEFAULT_SYSTEM_PROMPT);
    let prompt = StratifiedPrompt {
        zone1_immutable_prefix: system.as_bytes().to_vec(),
        zone2_event_surface: opts.prompt.as_bytes().to_vec(),
        cache_breakpoint_id: 1,
        zone3_volatile_tail: Vec::new(),
        max_output_tokens: opts.max_tokens,
        attempt_id: 1,
    };

    if opts.llm_fake {
        let mut fake = FakeLlmAdapter::new(16);
        fake.push_script(FakeTurnScript::text(format!(
            "[hexcore llm-fake] echoed prompt: {}",
            opts.prompt
        )));
        return stream_to_terminal(&mut fake, &prompt, opts.show_reasoning);
    }

    let api_key = credentials::resolve_api_key(opts.provider, opts.ask_key, opts.save_key)?;
    let mut cfg = OpenAiCompatConfig::from_preset(opts.provider, api_key);
    if let Some(url) = opts.base_url {
        cfg.base_url = url;
    }
    if let Some(model) = opts.model {
        cfg.model = model;
    }

    let mut adapter =
        OpenAiCompatAdapter::new(cfg).map_err(|err| format!("adapter init failed: {err:?}"))?;
    stream_to_terminal(&mut adapter, &prompt, opts.show_reasoning)
}

fn stream_to_terminal<P: ModelStreamPort>(
    port: &mut P,
    prompt: &StratifiedPrompt,
    show_reasoning: bool,
) -> Result<(), String>
where
    P::Err: std::fmt::Debug,
{
    let stream = port
        .stream(prompt)
        .map_err(|err| format!("stream start failed: {err:?}"))?;

    let mut stdout = io::stdout().lock();
    let mut stderr = io::stderr().lock();
    let mut printed_visible = false;
    let mut printed_reasoning = false;

    for item in stream {
        let delta = item.map_err(|err| format!("stream error: {err:?}"))?;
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
            ModelStreamDelta::Terminal(_) => {}
        }
    }

    if printed_visible {
        let _ = writeln!(stdout);
    }
    Ok(())
}

fn dispatch_surface(mode: CliMode, status: bootstrap::HardeningStatus) -> ExitCode {
    let config = RuntimeConfig::new();
    let _ = (
        config.kernel(),
        status.core_dumps_disabled,
        status.child_env.len(),
        mode,
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use hexcore_runtime::RuntimeConfig;

    #[test]
    fn cli_initializes_runtime_config() {
        let config = RuntimeConfig::default();
        assert_eq!(config.kernel(), config.ports().kernel());
    }
}
