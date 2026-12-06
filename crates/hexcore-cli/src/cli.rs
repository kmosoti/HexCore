//! CLI argument parsing and environment allowlist filtering for `hexcore-cli`.

/// Parsed CLI command action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliAction {
    Help,
    Version,
    Execute(CliMode),
}

/// Driving surface or internal sandbox re-exec mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliMode {
    Tui,
    Run { prompt: String, llm_fake: bool },
    Ci { work_item: String, llm_fake: bool },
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
        "run" => parse_run_or_ci(iter, false),
        "ci" => parse_run_or_ci(iter, true),
        "--internal-sandbox-reexec" => parse_reexec(iter),
        other => Err(format!("unknown subcommand or flag `{other}` (use --help)")),
    }
}

fn parse_run_or_ci<I>(iter: I, is_ci: bool) -> Result<CliAction, String>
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

    let Some(text) = value else {
        let label = if is_ci { "work_item" } else { "prompt" };
        return Err(format!("missing required <{label}> argument"));
    };

    let mode = if is_ci {
        CliMode::Ci {
            work_item: text,
            llm_fake,
        }
    } else {
        CliMode::Run {
            prompt: text,
            llm_fake,
        }
    };
    Ok(CliAction::Execute(mode))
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
    "Usage: hexcore-cli <tui | run [--llm-fake] <prompt> | ci [--llm-fake] <work_item> | rpc | mcp>"
}

#[cfg(test)]
mod tests {
    use super::{CliAction, CliMode, parse_args, scrub_child_env_allowlist};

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
            Ok(CliAction::Execute(CliMode::Run {
                prompt: String::from("audit repo"),
                llm_fake: true,
            }))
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
