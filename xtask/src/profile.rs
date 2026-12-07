//! Profiling runner (`cargo xtask profile`) using `[profile.profiling]`, `dhat`, and optional `perf`.
//!
//! Time complexity: `O(T * B + H_dhat)` across `iters` benchmark iterations and DHAT audit.
//! Space complexity: `O(Q_arena + Q_dhat)` with optional outputs written strictly under `--out <dir>`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Serialize;

use crate::{CheckResult, Status, report_results, run_cargo, tool_available};

#[derive(Serialize)]
struct ProfileCheckJson {
    name: &'static str,
    status: &'static str,
    scope: String,
}

#[derive(Serialize)]
struct ProfileReceiptJson {
    profile_mode: &'static str,
    bench_iters: u32,
    dhat_summary: Option<String>,
    checks: Vec<ProfileCheckJson>,
}

/// Runs release-symbol profiling benchmarks, DHAT allocation audit, and optional CPU `perf` sampling.
pub(crate) fn run_profile(
    root: &Path,
    args: &mut impl Iterator<Item = String>,
) -> Result<(), String> {
    let mut iters: u32 = 100;
    let mut out_dir: Option<PathBuf> = None;
    let mut enable_cpu = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--iters" => {
                let raw = args
                    .next()
                    .ok_or_else(|| String::from("--iters requires an integer value"))?;
                iters = raw
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --iters value `{raw}`"))?;
                if iters == 0 {
                    return Err(String::from("--iters must be >= 1"));
                }
            }
            "--out" => {
                let raw = args
                    .next()
                    .ok_or_else(|| String::from("--out requires a directory path"))?;
                out_dir = Some(PathBuf::from(raw));
            }
            "--cpu" => enable_cpu = true,
            other => {
                return Err(format!(
                    "unknown argument for profile: `{other}` (expected `--iters <n>`, `--out <dir>`, `--cpu`)"
                ));
            }
        }
    }

    if let Some(ref dir) = out_dir {
        fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create --out dir {}: {e}", dir.display()))?;
    }

    let mut results = Vec::new();
    let iters_str = iters.to_string();
    run_cargo(
        root,
        &[
            "run",
            "--profile",
            "profiling",
            "-p",
            "xtask",
            "--",
            "eval",
            "suite",
            "--llm-fake",
            "--bench-iters",
            &iters_str,
        ],
    )?;
    results.push(CheckResult {
        name: "phase_latency_bench",
        status: Status::Passed,
        scope: format!(
            "cargo run --profile profiling -p xtask -- eval suite --llm-fake --bench-iters {iters}"
        ),
    });

    let mut dhat_cmd = Command::new("cargo");
    dhat_cmd.current_dir(root).args([
        "test",
        "--profile",
        "profiling",
        "-p",
        "hexcore-runtime",
        "--test",
        "dhat_heap_profile",
        "--",
        "--nocapture",
    ]);
    if let Some(ref dir) = out_dir {
        dhat_cmd.env("HEXCORE_DHAT_OUT", dir.join("dhat-heap.json"));
    }
    let dhat_out = dhat_cmd
        .output()
        .map_err(|e| format!("failed to invoke dhat_heap_profile: {e}"))?;
    let dhat_stdout = String::from_utf8_lossy(&dhat_out.stdout);
    let dhat_stderr = String::from_utf8_lossy(&dhat_out.stderr);
    if !dhat_out.status.success() {
        return Err(format!(
            "dhat_heap_profile failed ({}):\n{}\n{}",
            dhat_out.status, dhat_stdout, dhat_stderr
        ));
    }
    let dhat_summary = dhat_stdout
        .lines()
        .find(|l| l.contains("[dhat_summary]"))
        .map(str::trim)
        .map(str::to_owned);
    results.push(CheckResult {
        name: "dhat_heap_audit",
        status: Status::Passed,
        scope: dhat_summary
            .clone()
            .unwrap_or_else(|| String::from("dhat_heap_profile passed")),
    });

    if !enable_cpu {
        results.push(CheckResult {
            name: "cpu_sampling",
            status: Status::NotRun,
            scope: String::from("cpu sampling skipped unless --cpu is passed"),
        });
    } else if !tool_available("perf") {
        results.push(CheckResult {
            name: "cpu_sampling",
            status: Status::NotRun,
            scope: String::from("`perf` binary not installed in environment"),
        });
    } else {
        let perf_res = run_perf_stat(root)?;
        results.push(perf_res);
    }

    if let Some(ref dir) = out_dir {
        let receipt = ProfileReceiptJson {
            profile_mode: "profiling",
            bench_iters: iters,
            dhat_summary,
            checks: results
                .iter()
                .map(|r| ProfileCheckJson {
                    name: r.name,
                    status: r.status.as_str(),
                    scope: r.scope.clone(),
                })
                .collect(),
        };
        let encoded = serde_json::to_string_pretty(&receipt)
            .map_err(|e| format!("failed to serialize profile receipt: {e}"))?;
        fs::write(dir.join("profile-receipt.json"), encoded)
            .map_err(|e| format!("failed to write profile-receipt.json: {e}"))?;
    }

    report_results("HexCore Profiling Receipt", &results)
}

fn run_perf_stat(root: &Path) -> Result<CheckResult, String> {
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target"));
    let xtask_bin = target_dir.join("profiling/xtask");
    if !xtask_bin.is_file() {
        return Ok(CheckResult {
            name: "cpu_sampling",
            status: Status::Inconclusive,
            scope: format!("profiling binary not found at {}", xtask_bin.display()),
        });
    }
    let out = Command::new("perf")
        .current_dir(root)
        .arg("stat")
        .arg(&xtask_bin)
        .args(["eval", "suite", "--llm-fake", "--bench-iters", "25"])
        .output()
        .map_err(|e| format!("failed to launch perf stat: {e}"))?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    if out.status.success() {
        let cycles = stderr
            .lines()
            .find(|l| l.contains("task-clock") || l.contains("cycles"))
            .map(str::trim)
            .unwrap_or("perf stat completed");
        Ok(CheckResult {
            name: "cpu_sampling",
            status: Status::Passed,
            scope: format!("perf stat ({cycles})"),
        })
    } else if stderr.contains("perf_event_paranoid") || stderr.contains("Permission denied") {
        Ok(CheckResult {
            name: "cpu_sampling",
            status: Status::Skipped,
            scope: String::from("perf blocked by host perf_event_paranoid / container permissions"),
        })
    } else {
        Ok(CheckResult {
            name: "cpu_sampling",
            status: Status::Inconclusive,
            scope: format!("perf stat exited with {}: {}", out.status, stderr.trim()),
        })
    }
}
