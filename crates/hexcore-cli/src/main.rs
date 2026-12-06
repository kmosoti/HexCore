//! Single fat-LTO CLI entrypoint for HexCore.

use std::process::ExitCode;

use hexcore_runtime::RuntimeConfig;

fn main() -> ExitCode {
    let config = RuntimeConfig::new();
    let _ = config.kernel();
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::RuntimeConfig;

    #[test]
    fn cli_initializes_runtime_config() {
        let config = RuntimeConfig::default();
        assert_eq!(config.kernel(), config.ports().kernel());
    }
}
