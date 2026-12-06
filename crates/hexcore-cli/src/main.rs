//! Single fat-LTO CLI entrypoint and composition root for HexCore.

mod bootstrap;
mod cli;

use std::env;
use std::process::ExitCode;

use hexcore_ports::containment::SandboxBootstrapPort;
use hexcore_runtime::RuntimeConfig;

use crate::bootstrap::CliSandboxBootstrap;
use crate::cli::{CliAction, CliMode};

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
        CliAction::Execute(mode) => dispatch_surface(mode, status),
    }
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
