//! Property-based (`proptest`) and bounded model-checking (`Kani`) verification (`cargo xtask prove`).
//!
//! Time complexity: `O(C_prop + C_kani)` where `C_prop` runs property tests and `C_kani`
//! verifies staged inner crates (`hexcore-kernel`, `hexcore-ports`) inside an ephemeral temp tree.
//! Space complexity: `O(B_inner_src)` temporary staged copy removed automatically on `Drop`.

use std::fs;
use std::path::Path;
use std::process::Command;

use crate::arch::TempDirGuard;
use crate::{CheckResult, Status, report_results, run_cargo, tool_available};

/// Executes `proptest` suites and `Kani` bounded model-checking harnesses.
pub(crate) fn run_prove(
    root: &Path,
    args: &mut impl Iterator<Item = String>,
) -> Result<(), String> {
    let mut skip_kani = false;
    for arg in args {
        match arg.as_str() {
            "--skip-kani" => skip_kani = true,
            other => {
                return Err(format!(
                    "unknown argument for prove: `{other}` (expected `--skip-kani`)"
                ));
            }
        }
    }

    let mut results = Vec::new();
    for (name, pkg, target) in [
        (
            "proptest_kernel_and_gates",
            "hexcore-runtime",
            "prop_kernel_and_gates",
        ),
        ("proptest_workspace", "hexcore-workspace", "prop_workspace"),
        ("proptest_arena", "hexcore-arena", "prop_arena"),
    ] {
        run_cargo(root, &["test", "-p", pkg, "--test", target])?;
        results.push(CheckResult {
            name: Box::leak(name.to_owned().into_boxed_str()),
            status: Status::Passed,
            scope: format!("cargo test -p {pkg} --test {target}"),
        });
    }

    if skip_kani {
        results.push(CheckResult {
            name: "kani_bounded_proofs",
            status: Status::Skipped,
            scope: String::from("skipped via --skip-kani"),
        });
    } else if !tool_available("cargo-kani") {
        results.push(CheckResult {
            name: "kani_bounded_proofs",
            status: Status::NotRun,
            scope: String::from("cargo-kani not installed in environment"),
        });
    } else {
        let kani_scope = run_kani_staged(root)?;
        results.push(CheckResult {
            name: "kani_bounded_proofs",
            status: Status::Passed,
            scope: kani_scope,
        });
    }

    report_results("HexCore Formal & Property Verification Receipt", &results)
}

fn run_kani_staged(root: &Path) -> Result<String, String> {
    let stage = TempDirGuard::create("hexcore-kani-stage")?;

    let ws_toml = "\
[workspace]
resolver = \"3\"
members = [\"crates/hexcore-kernel\", \"crates/hexcore-ports\"]

[workspace.package]
edition = \"2024\"
version = \"0.1.0\"
license = \"Apache-2.0\"

[workspace.dependencies]
hexcore-kernel = { path = \"crates/hexcore-kernel\" }
";
    fs::write(stage.path.join("Cargo.toml"), ws_toml)
        .map_err(|e| format!("failed to write staged Cargo.toml: {e}"))?;

    for (pkg, deps) in [
        ("hexcore-kernel", ""),
        (
            "hexcore-ports",
            "[dependencies]\nhexcore-kernel.workspace = true\n",
        ),
    ] {
        let src_dir = root.join("crates").join(pkg).join("src");
        let dst_crate = stage.path.join("crates").join(pkg);
        let dst_src = dst_crate.join("src");
        copy_dir_recursive(&src_dir, &dst_src)?;

        let pkg_toml = format!(
            "[package]\nname = \"{pkg}\"\nversion.workspace = true\nedition.workspace = true\nlicense.workspace = true\n\n{deps}"
        );
        fs::write(dst_crate.join("Cargo.toml"), pkg_toml)
            .map_err(|e| format!("failed to write staged {pkg} Cargo.toml: {e}"))?;

        let lib_rs_path = dst_src.join("lib.rs");
        let existing = fs::read_to_string(&lib_rs_path)
            .map_err(|e| format!("failed to read staged {}: {e}", lib_rs_path.display()))?;
        let patched = format!(
            "#![cfg_attr(kani, feature(allocator_api, drop_guard, never_type))]\n{existing}"
        );
        fs::write(&lib_rs_path, patched)
            .map_err(|e| format!("failed to patch staged {}: {e}", lib_rs_path.display()))?;
    }

    let output = Command::new("cargo")
        .current_dir(&stage.path)
        .env_remove("CARGO_TARGET_DIR")
        .args(["kani", "-p", "hexcore-kernel", "-p", "hexcore-ports"])
        .output()
        .map_err(|e| format!("failed to execute `cargo kani`: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        return Err(format!(
            "cargo kani failed ({}):\n{}\n{}",
            output.status, stdout, stderr
        ));
    }

    let summaries: Vec<&str> = stdout
        .lines()
        .filter(|l| l.contains("successfully verified harnesses"))
        .map(str::trim)
        .collect();
    let scope = if summaries.is_empty() {
        String::from("cargo kani -p hexcore-kernel -p hexcore-ports passed")
    } else {
        summaries.join("; ")
    };
    Ok(scope)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("failed to create {}: {e}", dst.display()))?;
    let entries =
        fs::read_dir(src).map_err(|e| format!("failed to read {}: {e}", src.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        let target = dst.join(entry.file_name());
        let ft = entry.file_type().map_err(|e| e.to_string())?;
        if ft.is_dir() {
            copy_dir_recursive(&path, &target)?;
        } else if ft.is_file() {
            fs::copy(&path, &target).map_err(|e| {
                format!(
                    "failed to copy {} -> {}: {e}",
                    path.display(),
                    target.display()
                )
            })?;
        }
    }
    Ok(())
}
