#![forbid(unsafe_code)]

//! Pure-Rust repository automation, architecture fitness checks, and CI runner.
//!
//! Commands:
//! - `cargo xtask arch`: Verify 5 hexagonal dependency rules + negative ambient-effect probe.
//! - `cargo xtask ci`: Fast lane (`fmt`, `clippy`, `arch`, workspace tests, governance, `zero_scripts`, PR gate).
//! - `cargo xtask verify`: Slow lane (`wasm32` `no_std` check, workspace tests, `arch`, optional `cargo-deny`/`zizmor`).
//! - `cargo xtask preflight-tag <tag>`: Validate SemVer release tag channel (`alpha`/`beta`/`rc`/`stable`) and version parity.
//! - `cargo xtask package <tag> [--out <dir>]`: Build stripped release binary, scan for host-path leaks, emit `SHA256SUMS` and `RELEASE-MANIFEST.json`.
//! - `cargo xtask bench [iters]`: Run release-profile offline 7-scenario state-machine profiler & benchmark (`$0` spend).
//! - `cargo xtask prove [--skip-kani]`: Run `proptest` suites and `Kani` bounded model-checking proofs.
//! - `cargo xtask profile [--iters <n>] [--out <dir>] [--cpu]`: Run profiling benchmarks, DHAT heap audit, and optional `perf` sampling.
//! - `cargo xtask eval <suite|soak|verify-cohort>`: Run evaluation suites, 50-task A/B soak harness, and verification cohort sweeps.
//!
//! Time complexity: O(F + B + C_ws), where F is repository files scanned,
//! B is bytes read across docs/SVGs/metadata, and C_ws is workspace compilation/test cost.
//! Space complexity: O(D + V + E + B_meta), where D is directory depth and V, E are workspace crates/edges.

mod arch;
mod eval;
mod profile;
mod prove;
mod release;

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Status {
    Passed,
    Failed,
    NotRun,
    Skipped,
    #[allow(dead_code)]
    Inconclusive,
}

impl Status {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Failed => "failed",
            Self::NotRun => "not_run",
            Self::Skipped => "skipped",
            Self::Inconclusive => "inconclusive",
        }
    }
}

pub(crate) struct CheckResult {
    pub(crate) name: &'static str,
    pub(crate) status: Status,
    pub(crate) scope: String,
}

const REQUIRED_DOCS: &[&str] = &[
    "README.md",
    "AGENTS.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    ".agents/README.md",
    ".agents/skills/jj-stack-and-pr/SKILL.md",
    ".agents/skills/fakes-and-verification/SKILL.md",
    ".agents/skills/boundary-review/SKILL.md",
    "assets/logo/README.md",
    "docs/philosophy.md",
    "docs/emergence/README.md",
    "docs/research/00-rust-native-agentic-harness-synthesis.md",
    "docs/architecture/01-sans-io-hexagonal-architecture.md",
    "docs/architecture/02-delivery-sequence.md",
    "docs/architecture/03-model-dialect-and-single-brain-execution.md",
    "docs/architecture/diagrams.md",
];

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let result = match args.next().as_deref() {
        Some("arch") => run_arch_cmd(),
        Some("ci") => run_ci(),
        Some("verify") => run_verify(),
        Some("preflight-tag") => run_preflight_tag_cmd(&mut args),
        Some("package") => run_package_cmd(&mut args),
        Some("bench") => run_bench_cmd(&mut args),
        Some("prove") => run_prove_cmd(&mut args),
        Some("profile") => run_profile_cmd(&mut args),
        Some("eval") => run_eval_cmd(&mut args),
        Some("build-web") => run_build_web(),
        other => {
            eprintln!(
                "xtask: unknown command {other:?}. Available commands: arch, ci, verify, build-web, prove, profile, bench, eval, preflight-tag, package"
            );
            return ExitCode::FAILURE;
        }
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("xtask failed: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_arch_cmd() -> Result<(), String> {
    let root = repo_root()?;
    let scope = arch::run_arch(&root)?;
    let results = vec![CheckResult {
        name: "arch",
        status: Status::Passed,
        scope,
    }];
    report_results("HexCore Architecture Fitness Receipt", &results)
}

fn run_preflight_tag_cmd(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let tag = args.next().ok_or_else(|| {
        "usage: cargo xtask preflight-tag <vX.Y.Z[-alpha.N|-beta.N|-rc.N]>".to_string()
    })?;
    let root = repo_root()?;
    release::preflight_tag(&root, &tag)?;
    Ok(())
}

fn run_package_cmd(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let tag = args
        .next()
        .ok_or_else(|| "usage: cargo xtask package <tag> [--out <dir>]".to_string())?;
    let root = repo_root()?;
    let mut out_dir = root.join("dist");
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--out requires a directory path".to_string())?;
                out_dir = PathBuf::from(val);
            }
            other => {
                return Err(format!("unknown argument for package: {other}"));
            }
        }
    }
    release::package_release(&root, &tag, &out_dir)
}

fn run_eval_cmd(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let root = repo_root()?;
    eval::run_eval_cmd(&root, args)
}

fn run_prove_cmd(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let root = repo_root()?;
    prove::run_prove(&root, args)
}

fn run_profile_cmd(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let root = repo_root()?;
    profile::run_profile(&root, args)
}

fn run_bench_cmd(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let iters = match args.next() {
        Some(raw) => {
            let n = raw
                .parse::<u32>()
                .map_err(|_| format!("invalid bench iteration count `{raw}`"))?;
            if n == 0 {
                return Err(String::from("bench iteration count must be >= 1"));
            }
            n
        }
        None => 250,
    };
    let root = repo_root()?;
    let iters_str = iters.to_string();
    run_cargo(
        &root,
        &[
            "run",
            "--release",
            "--locked",
            "--package",
            "xtask",
            "--",
            "eval",
            "suite",
            "--llm-fake",
            "--bench-iters",
            &iters_str,
        ],
    )
}

fn run_ci() -> Result<(), String> {
    let root = repo_root()?;
    let locked = env::var_os("CI").is_some();
    let mut results = Vec::new();

    run_cargo(&root, &["fmt", "--all", "--check"])?;
    results.push(CheckResult {
        name: "fmt",
        status: Status::Passed,
        scope: "cargo fmt --all --check".into(),
    });

    let mut clippy_args = vec!["clippy", "--workspace", "--all-targets"];
    if locked {
        clippy_args.push("--locked");
    }
    clippy_args.extend(["--", "-D", "warnings"]);
    run_cargo(&root, &clippy_args)?;
    results.push(CheckResult {
        name: "clippy",
        status: Status::Passed,
        scope: "cargo clippy --workspace --all-targets -- -D warnings".into(),
    });

    let arch_scope = arch::run_arch(&root)?;
    results.push(CheckResult {
        name: "arch",
        status: Status::Passed,
        scope: arch_scope,
    });

    run_rustdoc_check(&root, locked)?;
    results.push(CheckResult {
        name: "rustdoc",
        status: Status::Passed,
        scope: "RUSTDOCFLAGS=-D warnings cargo doc --workspace --no-deps".into(),
    });

    let test_scope = run_tests(&root, &["--workspace"], locked)?;
    results.push(CheckResult {
        name: "workspace_tests",
        status: Status::Passed,
        scope: test_scope,
    });

    results.extend(run_governance(&root)?);

    let scanned = check_zero_scripts(&root)?;
    results.push(CheckResult {
        name: "zero_scripts",
        status: Status::Passed,
        scope: format!("0 .py/.sh files across {scanned} repository files"),
    });

    results.push(check_pr_complexity_gate()?);

    report_results("HexCore Fast-Lane CI Receipt", &results)
}

fn run_build_web() -> Result<(), String> {
    let root = repo_root()?;
    let locked = env::var_os("CI").is_some();
    let mut args = vec![
        "check",
        "-p",
        "hexcore-kernel",
        "-p",
        "hexcore-ui",
        "-p",
        "hexcore-surface-web",
        "--target",
        "wasm32-unknown-unknown",
    ];
    if locked {
        args.push("--locked");
    }
    run_cargo(&root, &args)?;
    let results = vec![CheckResult {
        name: "build_web",
        status: Status::Passed,
        scope: "verified wasm32-unknown-unknown target portability for hexcore-ui and hexcore-surface-web".into(),
    }];
    report_results("HexCore Web/PWA Build Receipt", &results)
}

fn run_verify() -> Result<(), String> {
    let root = repo_root()?;
    let locked = env::var_os("CI").is_some();
    let mut results = Vec::new();

    let mut wasm_args = vec![
        "check",
        "-p",
        "hexcore-kernel",
        "-p",
        "hexcore-ui",
        "-p",
        "hexcore-surface-web",
        "--target",
        "wasm32-unknown-unknown",
    ];
    if locked {
        wasm_args.push("--locked");
    }
    run_cargo(&root, &wasm_args)?;
    results.push(CheckResult {
        name: "wasm32_no_std",
        status: Status::Passed,
        scope: "hexcore-kernel, hexcore-ui, and hexcore-surface-web compiled for wasm32-unknown-unknown".into(),
    });

    let test_scope = run_tests(&root, &["--workspace"], locked)?;
    results.push(CheckResult {
        name: "workspace_tests",
        status: Status::Passed,
        scope: test_scope,
    });

    let arch_scope = arch::run_arch(&root)?;
    results.push(CheckResult {
        name: "arch",
        status: Status::Passed,
        scope: arch_scope,
    });

    results.extend(run_governance(&root)?);

    let scanned = check_zero_scripts(&root)?;
    results.push(CheckResult {
        name: "zero_scripts",
        status: Status::Passed,
        scope: format!("0 .py/.sh files across {scanned} repository files"),
    });

    if root.join("deny.toml").is_file() && tool_available("cargo-deny") {
        run_cargo(&root, &["deny", "check"])?;
        results.push(CheckResult {
            name: "cargo_deny",
            status: Status::Passed,
            scope: "cargo deny check".into(),
        });
    } else {
        results.push(CheckResult {
            name: "cargo_deny",
            status: Status::NotRun,
            scope: "deny.toml or cargo-deny not installed".into(),
        });
    }

    if tool_available("zizmor") {
        let output = Command::new("zizmor")
            .current_dir(&root)
            .arg(".github/workflows")
            .output()
            .map_err(|e| format!("failed to run zizmor: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "zizmor workflow audit failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        results.push(CheckResult {
            name: "zizmor",
            status: Status::Passed,
            scope: "zizmor .github/workflows".into(),
        });
    } else {
        results.push(CheckResult {
            name: "zizmor",
            status: Status::NotRun,
            scope: "zizmor not installed in environment".into(),
        });
    }

    report_results("HexCore Slow-Lane Verify Receipt", &results)
}

fn run_governance(root: &Path) -> Result<Vec<CheckResult>, String> {
    let mut results = Vec::new();

    let license = fs::read_to_string(root.join("LICENSE"))
        .map_err(|e| format!("failed to read LICENSE: {e}"))?;
    if !(license.contains("Apache License") && license.contains("Version 2.0")) {
        return Err("LICENSE must contain Apache License, Version 2.0".into());
    }
    results.push(CheckResult {
        name: "license",
        status: Status::Passed,
        scope: "Apache-2.0 text verified".into(),
    });

    let toolchain = fs::read_to_string(root.join("rust-toolchain.toml"))
        .map_err(|e| format!("failed to read rust-toolchain.toml: {e}"))?;
    if !toolchain.contains("channel = \"1.100.1\"") {
        return Err("rust-toolchain.toml must pin channel = \"1.100.1\"".into());
    }
    results.push(CheckResult {
        name: "toolchain",
        status: Status::Passed,
        scope: "rust-toolchain.toml pinned to 1.100.1".into(),
    });

    let cargo_cfg = fs::read_to_string(root.join(".cargo/config.toml"))
        .map_err(|e| format!("failed to read .cargo/config.toml: {e}"))?;
    for required in [
        "min-publish-age = \"7 days\"",
        "incompatible-publish-age = \"deny\"",
    ] {
        if !cargo_cfg.contains(required) {
            return Err(format!(".cargo/config.toml must set `{required}`"));
        }
    }
    results.push(CheckResult {
        name: "supply_chain_policy",
        status: Status::Passed,
        scope: ".cargo/config.toml min-publish-age=7 days & incompatible-publish-age=deny".into(),
    });

    for rel in REQUIRED_DOCS {
        let meta = fs::metadata(root.join(rel))
            .map_err(|e| format!("missing required document {rel}: {e}"))?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(format!("required document is empty or not a file: {rel}"));
        }
    }
    results.push(CheckResult {
        name: "required_docs",
        status: Status::Passed,
        scope: format!("{} documents present and non-empty", REQUIRED_DOCS.len()),
    });

    let logo_count = check_svgs(&root.join("assets/logo"))?;
    let diagram_count = check_svgs(&root.join("assets/diagrams"))?;
    results.push(CheckResult {
        name: "svg_assets",
        status: Status::Passed,
        scope: format!(
            "{} SVG assets verified ({logo_count} logo, {diagram_count} diagrams)",
            logo_count + diagram_count
        ),
    });

    Ok(results)
}

fn check_pr_complexity_gate() -> Result<CheckResult, String> {
    let event_name = env::var("EVENT_NAME").unwrap_or_default();
    if event_name == "pull_request" {
        let pr_body = env::var("PR_BODY").unwrap_or_default();
        check_pr_complexity(&pr_body)?;
        Ok(CheckResult {
            name: "pr_complexity_gate",
            status: Status::Passed,
            scope: "PR Time and Space Complexity section verified".into(),
        })
    } else {
        let scope = if event_name.is_empty() {
            "Local invocation (non-PR)".into()
        } else {
            format!("Non-PR event ({event_name})")
        };
        Ok(CheckResult {
            name: "pr_complexity_gate",
            status: Status::Skipped,
            scope,
        })
    }
}

fn run_tests(root: &Path, targets: &[&str], locked: bool) -> Result<String, String> {
    let use_nextest = tool_available("cargo-nextest");
    let mut args = if use_nextest {
        vec!["nextest", "run"]
    } else {
        vec!["test"]
    };
    args.extend_from_slice(targets);
    if locked {
        args.push("--locked");
    }
    run_cargo(root, &args)?;
    let runner = if use_nextest {
        "cargo nextest run"
    } else {
        "cargo test"
    };
    Ok(format!("{runner} {}", targets.join(" ")))
}

fn run_rustdoc_check(root: &Path, locked: bool) -> Result<(), String> {
    let mut args = vec!["doc", "--workspace", "--no-deps"];
    if locked {
        args.push("--locked");
    }
    let status = Command::new("cargo")
        .current_dir(root)
        .env("RUSTDOCFLAGS", "-D warnings")
        .args(&args)
        .status()
        .map_err(|e| format!("failed to run `cargo {}`: {e}", args.join(" ")))?;
    if !status.success() {
        return Err(format!("`cargo {}` exited with {status}", args.join(" ")));
    }
    Ok(())
}

pub(crate) fn run_cargo(root: &Path, args: &[&str]) -> Result<(), String> {
    let status = Command::new("cargo")
        .current_dir(root)
        .args(args)
        .status()
        .map_err(|e| format!("failed to run `cargo {}`: {e}", args.join(" ")))?;
    if !status.success() {
        return Err(format!("`cargo {}` exited with {status}", args.join(" ")));
    }
    Ok(())
}

pub(crate) fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn repo_root() -> Result<PathBuf, String> {
    let cwd = env::current_dir().ok();
    resolve_repo_root(cwd.as_deref(), Path::new(env!("CARGO_MANIFEST_DIR")))
}

/// Resolves the repository root from `cwd` ancestors before falling back to
/// the compile-time `CARGO_MANIFEST_DIR` parent so shared `target-dir` binaries
/// operate on the caller's active checkout.
fn resolve_repo_root(cwd: Option<&Path>, manifest_dir: &Path) -> Result<PathBuf, String> {
    if let Some(root) = cwd.and_then(find_workspace_root) {
        return Ok(root);
    }
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "unable to resolve repository root from cwd or CARGO_MANIFEST_DIR".into())
}

/// Walks ancestors of `start` to locate a checkout with both `Cargo.toml` and
/// `xtask/Cargo.toml`.
fn find_workspace_root(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .find(|dir| dir.join("Cargo.toml").is_file() && dir.join("xtask/Cargo.toml").is_file())
        .map(Path::to_path_buf)
}

fn check_svgs(dir: &Path) -> Result<usize, String> {
    let mut count = 0usize;
    let entries =
        fs::read_dir(dir).map_err(|e| format!("failed to read {}: {e}", dir.display()))?;
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().and_then(|s| s.to_str()) == Some("svg") {
            let text = fs::read_to_string(&path)
                .map_err(|e| format!("invalid UTF-8 in {}: {e}", path.display()))?;
            let trimmed = text.trim();
            if !(trimmed.starts_with("<svg") && trimmed.ends_with("</svg>")) {
                return Err(format!("malformed SVG envelope in {}", path.display()));
            }
            count += 1;
        }
    }
    if count < 3 {
        return Err(format!(
            "expected at least 3 SVG assets in {}, found {count}",
            dir.display()
        ));
    }
    Ok(count)
}

fn check_zero_scripts(root: &Path) -> Result<usize, String> {
    let mut stack = vec![root.to_path_buf()];
    let mut scanned = 0usize;
    while let Some(dir) = stack.pop() {
        let entries =
            fs::read_dir(&dir).map_err(|e| format!("failed to read {}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(name, ".git" | ".jj" | "target") {
                continue;
            }
            let file_type = entry.file_type().map_err(|e| e.to_string())?;
            if file_type.is_dir() {
                stack.push(path);
            } else if file_type.is_file() {
                scanned += 1;
                if matches!(path.extension().and_then(|s| s.to_str()), Some("py" | "sh")) {
                    return Err(format!(
                        "forbidden script file found (use Rust xtask instead): {}",
                        path.display()
                    ));
                }
            }
        }
    }
    Ok(scanned)
}

fn check_pr_complexity(pr_body: &str) -> Result<(), String> {
    const HEADING: &str = "## Time and Space Complexity";
    let Some((_, after)) = pr_body.split_once(HEADING) else {
        return Err(format!("PR description must include a '{HEADING}' section"));
    };
    let section = after.split("\n## ").next().unwrap_or("").trim();
    if section.len() < 20 {
        return Err(format!(
            "'{HEADING}' section in PR description must not be empty"
        ));
    }
    if section.contains("State worst-case and amortized bounds") {
        return Err(format!(
            "replace template placeholder text in '{HEADING}' with concrete bounds or 'N/A (documentation-only)'"
        ));
    }
    Ok(())
}

pub(crate) fn report_results(title: &str, results: &[CheckResult]) -> Result<(), String> {
    write_step_summary(title, results)?;
    for r in results {
        println!("[{}] {}: {}", r.status.as_str(), r.name, r.scope);
    }
    if results.iter().any(|r| r.status == Status::Failed) {
        return Err("one or more checks failed".into());
    }
    Ok(())
}

fn write_step_summary(title: &str, results: &[CheckResult]) -> Result<(), String> {
    let Ok(summary_path) = env::var("GITHUB_STEP_SUMMARY") else {
        return Ok(());
    };
    if summary_path.is_empty() {
        return Ok(());
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&summary_path)
        .map_err(|e| format!("failed to open GITHUB_STEP_SUMMARY: {e}"))?;
    writeln!(file, "### {title}\n").map_err(|e| e.to_string())?;
    writeln!(file, "| Check | Status | Scope |").map_err(|e| e.to_string())?;
    writeln!(file, "| :--- | :--- | :--- |").map_err(|e| e.to_string())?;
    for r in results {
        writeln!(
            file,
            "| `{}` | `{}` | {} |",
            r.name,
            r.status.as_str(),
            r.scope
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::TempDirGuard;

    #[test]
    fn resolves_repo_root_from_root_and_nested_subdirs_ignoring_stale_manifest_dir() {
        let guard = TempDirGuard::create("hexcore-repo-root-ancestors").expect("temp dir");
        let fake_root = guard.path.join("worktree-a");
        let xtask_dir = fake_root.join("xtask");
        let nested_dir = fake_root.join("crates/hexcore-kernel/src");
        let unrelated_dir = guard.path.join("outside-cargo-project/sub");
        let stale_manifest_dir = guard.path.join("worktree-b/xtask");

        fs::create_dir_all(&xtask_dir).expect("create xtask dir");
        fs::create_dir_all(&nested_dir).expect("create nested dir");
        fs::create_dir_all(&unrelated_dir).expect("create unrelated dir");
        fs::write(fake_root.join("Cargo.toml"), "[workspace]\n").expect("write root Cargo.toml");
        fs::write(
            xtask_dir.join("Cargo.toml"),
            "[package]\nname = \"xtask\"\n",
        )
        .expect("write xtask Cargo.toml");
        fs::write(
            guard.path.join("outside-cargo-project/Cargo.toml"),
            "[package]\nname = \"other\"\n",
        )
        .expect("write unrelated Cargo.toml");

        assert_eq!(
            resolve_repo_root(Some(&fake_root), &stale_manifest_dir).expect("from root"),
            fake_root
        );
        assert_eq!(
            resolve_repo_root(Some(&xtask_dir), &stale_manifest_dir).expect("from xtask subdir"),
            fake_root
        );
        assert_eq!(
            resolve_repo_root(Some(&nested_dir), &stale_manifest_dir).expect("from nested subdir"),
            fake_root
        );
        assert_eq!(
            resolve_repo_root(Some(&unrelated_dir), &stale_manifest_dir)
                .expect("fallback from unrelated dir"),
            stale_manifest_dir.parent().expect("parent")
        );
        assert_eq!(
            resolve_repo_root(None, &stale_manifest_dir).expect("fallback when cwd missing"),
            stale_manifest_dir.parent().expect("parent")
        );
    }
}
