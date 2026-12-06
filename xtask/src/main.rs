#![forbid(unsafe_code)]

//! Pure-Rust repository automation and M0 CI governance runner.
//!
//! Time complexity: O(F + B), where F is the number of repository files visited
//! and B is the total bytes read across required governance/SVG files and PR_BODY.
//! Space complexity: O(D + max_file_bytes), where D is directory depth.

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

struct CheckResult {
    name: &'static str,
    status: &'static str,
    scope: String,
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
    "docs/research/00-rust-native-agentic-harness-synthesis.md",
    "docs/architecture/01-sans-io-hexagonal-architecture.md",
    "docs/architecture/02-delivery-sequence.md",
];

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("ci") => match run_ci() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("xtask ci failed: {err}");
                ExitCode::FAILURE
            }
        },
        other => {
            eprintln!("xtask: unknown command {:?}. Available commands: ci", other);
            ExitCode::FAILURE
        }
    }
}

fn run_ci() -> Result<(), String> {
    let root = repo_root()?;
    let mut results = Vec::new();

    let license = fs::read_to_string(root.join("LICENSE"))
        .map_err(|e| format!("failed to read LICENSE: {e}"))?;
    if !(license.contains("Apache License") && license.contains("Version 2.0")) {
        return Err("LICENSE must contain Apache License, Version 2.0".into());
    }
    results.push(CheckResult {
        name: "license",
        status: "passed",
        scope: "Apache-2.0 text verified".into(),
    });

    let toolchain = fs::read_to_string(root.join("rust-toolchain.toml"))
        .map_err(|e| format!("failed to read rust-toolchain.toml: {e}"))?;
    if !toolchain.contains("channel = \"1.100.1\"") {
        return Err("rust-toolchain.toml must pin channel = \"1.100.1\"".into());
    }
    results.push(CheckResult {
        name: "toolchain",
        status: "passed",
        scope: "rust-toolchain.toml pinned to 1.100.1".into(),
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
        status: "passed",
        scope: format!("{} documents present and non-empty", REQUIRED_DOCS.len()),
    });

    let svg_count = check_svgs(&root.join("assets/logo"))?;
    results.push(CheckResult {
        name: "svg_assets",
        status: "passed",
        scope: format!("{svg_count} SVG assets verified"),
    });

    let scanned = check_zero_scripts(&root)?;
    results.push(CheckResult {
        name: "zero_scripts",
        status: "passed",
        scope: format!("0 .py/.sh files across {scanned} repository files"),
    });

    let event_name = env::var("EVENT_NAME").unwrap_or_default();
    if event_name == "pull_request" {
        let pr_body = env::var("PR_BODY").unwrap_or_default();
        check_pr_complexity(&pr_body)?;
        results.push(CheckResult {
            name: "pr_complexity_gate",
            status: "passed",
            scope: "PR Time and Space Complexity section verified".into(),
        });
    } else {
        let scope = if event_name.is_empty() {
            "Local invocation (non-PR)".into()
        } else {
            format!("Non-PR event ({event_name})")
        };
        results.push(CheckResult {
            name: "pr_complexity_gate",
            status: "skipped",
            scope,
        });
    }

    write_step_summary(&results)?;
    for r in &results {
        println!("[{}] {}: {}", r.status, r.name, r.scope);
    }
    Ok(())
}

fn repo_root() -> Result<PathBuf, String> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "unable to resolve repository root from CARGO_MANIFEST_DIR".into())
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

fn write_step_summary(results: &[CheckResult]) -> Result<(), String> {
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
    writeln!(file, "### HexCore M0 Verification Receipt\n").map_err(|e| e.to_string())?;
    writeln!(file, "| Check | Status | Scope |").map_err(|e| e.to_string())?;
    writeln!(file, "| :--- | :--- | :--- |").map_err(|e| e.to_string())?;
    for r in results {
        writeln!(file, "| `{}` | `{}` | {} |", r.name, r.status, r.scope)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}
