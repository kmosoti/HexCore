//! CLI argument parsing and environment allowlist filtering for `hexcore-cli`.

use llm_openai_compat::ProviderPreset;

/// Parsed CLI command action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliAction {
    Help,
    Version,
    Execute(CliMode),
}

/// Credential management subcommands (`hexcore-cli auth ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthCommand {
    Set { provider: ProviderPreset },
    Status,
    Clear { provider: ProviderPreset },
}

/// Options for `hexcore-cli run`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunOptions {
    pub prompt: String,
    pub llm_fake: bool,
    pub provider: ProviderPreset,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub system: Option<String>,
    pub max_tokens: u32,
    pub ask_key: bool,
    pub save_key: bool,
    pub show_reasoning: bool,
}

/// Driving surface, auth command, or internal sandbox re-exec mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliMode {
    Tui,
    Run(RunOptions),
    Ci { work_item: String, llm_fake: bool },
    Auth(AuthCommand),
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
        "run" => parse_run(iter),
        "ci" => parse_ci(iter),
        "--internal-sandbox-reexec" => parse_reexec(iter),
        other => Err(format!("unknown subcommand or flag `{other}` (use --help)")),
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

fn parse_run<I>(mut iter: I) -> Result<CliAction, String>
where
    I: Iterator<Item = String>,
{
    let mut llm_fake = false;
    let mut provider = ProviderPreset::Fireworks;
    let mut base_url: Option<String> = None;
    let mut model: Option<String> = None;
    let mut system: Option<String> = None;
    let mut max_tokens: u32 = 1024;
    let mut ask_key = false;
    let mut save_key = false;
    let mut show_reasoning = false;
    let mut prompt: Option<String> = None;

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--llm-fake" => llm_fake = true,
            "--ask-key" => ask_key = true,
            "--save-key" => save_key = true,
            "--show-reasoning" => show_reasoning = true,
            "--provider" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| String::from("--provider requires `fireworks` or `local`"))?;
                provider = ProviderPreset::parse(&raw)?;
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
                max_tokens = raw
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --max-tokens integer `{raw}`"))?;
                if max_tokens == 0 {
                    return Err(String::from("--max-tokens must be >= 1"));
                }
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

/// Returns concise usage text for `hexcore-cli`.
#[must_use]
pub const fn usage_text() -> &'static str {
    concat!(
        "Usage:\n",
        "  hexcore-cli auth <set [fireworks|local] | status | clear [fireworks|local]>\n",
        "  hexcore-cli run [--llm-fake] [--provider fireworks|local] [--base-url <url>]\n",
        "                  [--model <id>] [--system <text>] [--max-tokens <n>]\n",
        "                  [--ask-key] [--save-key] [--show-reasoning] <prompt>\n",
        "  hexcore-cli ci [--llm-fake] <work_item>\n",
        "  hexcore-cli <tui | rpc | mcp>"
    )
}

#[cfg(test)]
mod tests {
    use llm_openai_compat::ProviderPreset;

    use super::{
        AuthCommand, CliAction, CliMode, RunOptions, parse_args, scrub_child_env_allowlist,
    };

    #[test]
    fn parses_default_and_surface_modes() {
        assert_eq!(
            parse_args(Vec::<String>::new()),
            Ok(CliAction::Execute(CliMode::Tui))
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
                provider: ProviderPreset::Fireworks,
                base_url: None,
                model: None,
                system: None,
                max_tokens: 1024,
                ask_key: false,
                save_key: false,
                show_reasoning: false,
            })))
        );
        assert_eq!(
            parse_args(
                [
                    "run",
                    "--provider",
                    "fireworks",
                    "--model",
                    "accounts/fireworks/models/deepseek-v3p1",
                    "--ask-key",
                    "--save-key",
                    "--show-reasoning",
                    "hello"
                ]
                .into_iter()
                .map(str::to_owned)
            ),
            Ok(CliAction::Execute(CliMode::Run(RunOptions {
                prompt: String::from("hello"),
                llm_fake: false,
                provider: ProviderPreset::Fireworks,
                base_url: None,
                model: Some(String::from("accounts/fireworks/models/deepseek-v3p1")),
                system: None,
                max_tokens: 1024,
                ask_key: true,
                save_key: true,
                show_reasoning: true,
            })))
        );
        assert_eq!(
            parse_args(["auth", "set", "fireworks"].into_iter().map(str::to_owned)),
            Ok(CliAction::Execute(CliMode::Auth(AuthCommand::Set {
                provider: ProviderPreset::Fireworks,
            })))
        );
        assert_eq!(
            parse_args(["auth", "status"].into_iter().map(str::to_owned)),
            Ok(CliAction::Execute(CliMode::Auth(AuthCommand::Status)))
        );
        assert_eq!(
            parse_args(["ci", "task.json"].into_iter().map(str::to_owned)),
            Ok(CliAction::Execute(CliMode::Ci {
                work_item: String::from("task.json"),
                llm_fake: false,
            }))
        );
        assert_eq!(
            parse_args(["rpc"].into_iter().map(str::to_owned)),
            Ok(CliAction::Execute(CliMode::Rpc))
        );
        assert_eq!(
            parse_args(["mcp"].into_iter().map(str::to_owned)),
            Ok(CliAction::Execute(CliMode::Mcp))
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
}
