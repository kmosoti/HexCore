//! Offline and live evaluation harness (`cargo xtask eval ...`).
//!
//! Subcommands:
//! - `cargo xtask eval suite [--llm-fake] [--bench-iters <n>]`: 7-scenario state-machine suite.
//! - `cargo xtask eval soak [...]`: 50-task `FARM_TASKS` + JSONL manifest A/B soak runner
//!   backed by `hexcore_runtime::SessionDriver`.
//! - `cargo xtask eval verify-cohort`: offline `hexcore-verification` (`floor(log2(b))`) sweep.
//! - `cargo xtask eval forage [--llm-fake | --endpoint <url> --model <id>]`: 4-arm mystery-env
//!   epistemic foraging ablation.
//! - `cargo xtask eval dialogue [--llm-fake | --provider fireworks|local --model <id>]`:
//!   long-running persistent WAL + wake-sleep scientific dialogue benchmark.

pub mod catalog;
pub mod dialogue;
pub mod forage;
pub mod soak;
pub mod suite;
pub mod verify_cohort;

use std::path::Path;

/// Dispatches `cargo xtask eval <subcommand> [args...]`.
pub fn run_eval_cmd(root: &Path, args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    match args.next().as_deref() {
        Some("suite") => suite::run_suite_cmd(args),
        Some("soak") => soak::run_soak_cmd(args),
        Some("verify-cohort") => {
            if let Some(extra) = args.next() {
                return Err(format!(
                    "unexpected argument for `eval verify-cohort`: `{extra}`"
                ));
            }
            verify_cohort::run_verify_cohort(root)
        }
        Some("forage") => forage::run_forage_cmd(args),
        Some("dialogue") => dialogue::run_dialogue_cmd(args),
        other => Err(format!(
            "unknown eval subcommand {other:?}; expected `suite`, `soak`, `verify-cohort`, `forage`, or `dialogue`"
        )),
    }
}
