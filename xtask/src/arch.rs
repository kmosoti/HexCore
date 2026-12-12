//! Architecture fitness checks (`cargo xtask arch`) for HexCore.
//!
//! Enforces:
//! 1. Inward-only hexagonal dependency edge rules + Runtime <-> UI disjointness
//!    via `cargo metadata --format-version 1`.
//! 2. Source-level `#![no_std]` + `alloc` + `#![forbid(unsafe_code)]` invariants.
//! 3. Seeded negative ambient-effect fixture proving `crates/hexcore-kernel/clippy.toml`
//!    fails compilation when disallowed ambient I/O symbols are referenced.
//!
//! Time complexity: O(V + E + B_meta + C_probe), where V is workspace crates,
//! E is dependency edges, B_meta is `cargo metadata` JSON bytes, and C_probe is
//! single-file clippy compilation of the negative fixture.
//! Space complexity: O(V + E + B_meta).

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use hexcore_kernel::json::Json;

/// Hexagonal ring classification of a workspace crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ring {
    Kernel,
    Ports,
    Ui,
    Adapter,
    Runtime,
    Cli,
    Xtask,
}

#[derive(Debug, Clone)]
struct MemberNode {
    name: String,
    ring: Ring,
    workspace_deps: BTreeSet<String>,
    external_normal_deps: BTreeSet<String>,
    dev_deps: BTreeSet<String>,
}

pub(crate) struct TempDirGuard {
    pub(crate) path: PathBuf,
}

impl TempDirGuard {
    pub(crate) fn create(prefix: &str) -> Result<Self, String> {
        let path = env::temp_dir().join(format!("{prefix}-{}", std::process::id()));
        if path.exists() {
            fs::remove_dir_all(&path)
                .map_err(|e| format!("failed to clear probe dir {}: {e}", path.display()))?;
        }
        fs::create_dir_all(&path)
            .map_err(|e| format!("failed to create probe dir {}: {e}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Runs all architecture fitness gates and returns a concise summary scope.
pub fn run_arch(root: &Path) -> Result<String, String> {
    let members_count = verify_workspace_edges(root)?;
    verify_crate_invariants(root)?;
    verify_unsafe_allowlist(root)?;
    verify_single_brain_invariants(root)?;
    verify_negative_ambient_fixture(root)?;
    Ok(format!(
        "6/6 edge & UI-disjointness rules verified across {members_count} workspace crates; inner dev-deps, unsafe allowlist, single-brain boundaries, and negative ambient-effect fixture verified"
    ))
}

fn verify_workspace_edges(root: &Path) -> Result<usize, String> {
    let output = Command::new("cargo")
        .current_dir(root)
        .args(["metadata", "--format-version", "1"])
        .output()
        .map_err(|e| format!("failed to invoke cargo metadata: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let json_text = String::from_utf8(output.stdout)
        .map_err(|e| format!("cargo metadata emitted invalid UTF-8: {e}"))?;
    let meta = Json::parse(&json_text)?;
    let graph = extract_graph(root, &meta)?;
    let count = graph.len();
    validate_edge_rules(&graph)?;
    Ok(count)
}

fn extract_graph(root: &Path, meta: &Json) -> Result<BTreeMap<String, MemberNode>, String> {
    let workspace_ids: BTreeSet<String> = meta
        .field("workspace_members")
        .and_then(Json::as_array)
        .ok_or("missing workspace_members in cargo metadata")?
        .iter()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();

    let packages = meta
        .field("packages")
        .and_then(Json::as_array)
        .ok_or("missing packages in cargo metadata")?;

    let mut id_to_name = BTreeMap::new();
    let mut name_to_manifest = BTreeMap::new();
    let mut non_dev_deps_by_pkg: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut dev_deps_by_pkg: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for pkg in packages {
        let Some(id) = pkg.field("id").and_then(Json::as_str) else {
            continue;
        };
        let Some(name) = pkg.field("name").and_then(Json::as_str) else {
            continue;
        };
        id_to_name.insert(id.to_owned(), name.to_owned());

        if workspace_ids.contains(id) {
            let manifest = pkg
                .field("manifest_path")
                .and_then(Json::as_str)
                .ok_or_else(|| format!("missing manifest_path for {name}"))?;
            name_to_manifest.insert(name.to_owned(), PathBuf::from(manifest));

            let mut direct_non_dev = BTreeSet::new();
            let mut direct_dev = BTreeSet::new();
            if let Some(deps) = pkg.field("dependencies").and_then(Json::as_array) {
                for dep in deps {
                    let kind = dep.field("kind").and_then(Json::as_str);
                    if let Some(dep_name) = dep.field("name").and_then(Json::as_str) {
                        if kind == Some("dev") {
                            direct_dev.insert(dep_name.to_owned());
                        } else {
                            direct_non_dev.insert(dep_name.to_owned());
                        }
                    }
                }
            }
            non_dev_deps_by_pkg.insert(name.to_owned(), direct_non_dev);
            dev_deps_by_pkg.insert(name.to_owned(), direct_dev);
        }
    }

    let nodes = meta
        .field("resolve")
        .and_then(|r| r.field("nodes"))
        .and_then(Json::as_array)
        .ok_or("missing resolve.nodes in cargo metadata")?;

    let mut graph = BTreeMap::new();
    for node in nodes {
        let Some(id) = node.field("id").and_then(Json::as_str) else {
            continue;
        };
        if !workspace_ids.contains(id) {
            continue;
        }
        let name = id_to_name
            .get(id)
            .ok_or_else(|| format!("unknown workspace package id: {id}"))?
            .clone();
        let manifest = name_to_manifest
            .get(&name)
            .ok_or_else(|| format!("missing manifest path for {name}"))?;
        let ring = classify_ring(root, &name, manifest)?;

        let mut workspace_deps = BTreeSet::new();
        let mut external_normal_deps = BTreeSet::new();
        if let Some(deps) = node.field("deps").and_then(Json::as_array) {
            for dep in deps {
                let Some(pkg_id) = dep.field("pkg").and_then(Json::as_str) else {
                    continue;
                };
                let dep_name = id_to_name
                    .get(pkg_id)
                    .ok_or_else(|| format!("unknown dependency id: {pkg_id}"))?
                    .clone();
                let is_non_dev = dep
                    .field("dep_kinds")
                    .and_then(Json::as_array)
                    .map(|kinds| {
                        kinds
                            .iter()
                            .any(|k| k.field("kind").and_then(Json::as_str) != Some("dev"))
                    })
                    .unwrap_or(true);
                if !is_non_dev {
                    continue;
                }
                if workspace_ids.contains(pkg_id) {
                    workspace_deps.insert(dep_name);
                } else {
                    external_normal_deps.insert(dep_name);
                }
            }
        } else if let Some(direct) = non_dev_deps_by_pkg.get(&name) {
            for dep_name in direct {
                if name_to_manifest.contains_key(dep_name) {
                    workspace_deps.insert(dep_name.clone());
                } else {
                    external_normal_deps.insert(dep_name.clone());
                }
            }
        }

        let dev_deps = dev_deps_by_pkg.remove(&name).unwrap_or_default();
        graph.insert(
            name.clone(),
            MemberNode {
                name,
                ring,
                workspace_deps,
                external_normal_deps,
                dev_deps,
            },
        );
    }

    Ok(graph)
}

fn classify_ring(root: &Path, name: &str, manifest: &Path) -> Result<Ring, String> {
    let canon_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let canon_manifest = fs::canonicalize(manifest).unwrap_or_else(|_| manifest.to_path_buf());
    let rel = canon_manifest
        .strip_prefix(&canon_root)
        .unwrap_or(&canon_manifest);
    if rel.starts_with("adapters") {
        return Ok(Ring::Adapter);
    }
    match name {
        "hexcore-kernel" => Ok(Ring::Kernel),
        "hexcore-ports" => Ok(Ring::Ports),
        "hexcore-ui" => Ok(Ring::Ui),
        "hexcore-runtime" => Ok(Ring::Runtime),
        "hexcore-cli" => Ok(Ring::Cli),
        "xtask" => Ok(Ring::Xtask),
        other => Err(format!(
            "unclassified workspace crate '{other}' at {}: assign to adapters/* or update arch rings",
            rel.display()
        )),
    }
}

fn is_surface_adapter(name: &str) -> bool {
    name.starts_with("hexcore-surface-")
}

fn validate_edge_rules(graph: &BTreeMap<String, MemberNode>) -> Result<(), String> {
    for required in [
        "hexcore-kernel",
        "hexcore-ports",
        "hexcore-runtime",
        "hexcore-cli",
        "xtask",
    ] {
        if !graph.contains_key(required) {
            return Err(format!("missing required workspace crate: {required}"));
        }
    }

    for node in graph.values() {
        // Rule 5: xtask must never be depended on by any workspace member.
        if node.workspace_deps.contains("xtask") {
            return Err(format!(
                "rule 5 violation: workspace member '{}' depends on xtask",
                node.name
            ));
        }

        match node.ring {
            Ring::Kernel => {
                // Rule 1: hexcore-kernel declares zero workspace, external, or dev dependencies.
                if !node.workspace_deps.is_empty()
                    || !node.external_normal_deps.is_empty()
                    || !node.dev_deps.is_empty()
                {
                    return Err(format!(
                        "rule 1 violation: hexcore-kernel must have zero dependencies (workspace={:?}, external={:?}, dev={:?})",
                        node.workspace_deps, node.external_normal_deps, node.dev_deps
                    ));
                }
            }
            Ring::Ports => {
                // Rule 2: hexcore-ports depends only on hexcore-kernel (including dev-dependencies).
                let invalid_ws: Vec<&String> = node
                    .workspace_deps
                    .iter()
                    .filter(|d| d.as_str() != "hexcore-kernel")
                    .collect();
                let invalid_dev: Vec<&String> = node
                    .dev_deps
                    .iter()
                    .filter(|d| d.as_str() != "hexcore-kernel")
                    .collect();
                if !invalid_ws.is_empty()
                    || !node.external_normal_deps.is_empty()
                    || !invalid_dev.is_empty()
                {
                    return Err(format!(
                        "rule 2 violation: hexcore-ports may depend only on hexcore-kernel (workspace={:?}, external={:?}, dev={:?})",
                        node.workspace_deps, node.external_normal_deps, node.dev_deps
                    ));
                }
            }
            Ring::Ui => {
                // Rule 6: Disjoint Sans-I/O UI core (`hexcore-ui`) depends strictly on
                // hexcore-kernel and hexcore-ports, with zero external dependencies and zero
                // edge to hexcore-runtime or adapters/*.
                let invalid_ws: Vec<&String> = node
                    .workspace_deps
                    .iter()
                    .filter(|d| !matches!(d.as_str(), "hexcore-kernel" | "hexcore-ports"))
                    .collect();
                let invalid_dev: Vec<&String> = node
                    .dev_deps
                    .iter()
                    .filter(|d| !matches!(d.as_str(), "hexcore-kernel" | "hexcore-ports"))
                    .collect();
                if !invalid_ws.is_empty()
                    || !node.external_normal_deps.is_empty()
                    || !invalid_dev.is_empty()
                {
                    return Err(format!(
                        "rule 6 violation: disjoint UI core '{}' must depend only on hexcore-kernel/hexcore-ports with zero external deps (workspace={:?}, external={:?}, dev={:?})",
                        node.name, node.workspace_deps, node.external_normal_deps, node.dev_deps
                    ));
                }
            }
            Ring::Adapter => {
                // Rule 3: adapters/* depend only inward on hexcore-ports and optionally hexcore-kernel
                // (surface-* adapters may also depend inward on disjoint hexcore-ui), never laterally or on runtime.
                let allow_ui = is_surface_adapter(&node.name);
                for dep in &node.workspace_deps {
                    let ok = matches!(dep.as_str(), "hexcore-ports" | "hexcore-kernel")
                        || (allow_ui && dep == "hexcore-ui");
                    if !ok {
                        return Err(format!(
                            "rule 3 violation: adapter '{}' has forbidden workspace edge to '{}'",
                            node.name, dep
                        ));
                    }
                }
            }
            Ring::Runtime => {
                // Rule 4 & 6: hexcore-runtime may depend inward on kernel, ports, and non-UI adapters,
                // never cli, hexcore-ui, or surface-* adapters (preserves Runtime <-> UI disjointness).
                for dep in &node.workspace_deps {
                    if is_surface_adapter(dep) {
                        return Err(format!(
                            "rule 6 violation: hexcore-runtime must remain disjoint from UI surface adapter '{dep}'"
                        ));
                    }
                    if let Some(target) = graph.get(dep)
                        && !matches!(target.ring, Ring::Kernel | Ring::Ports | Ring::Adapter)
                    {
                        return Err(format!(
                            "rule 4 violation: hexcore-runtime has non-inward or UI-coupled edge to '{}'",
                            dep
                        ));
                    }
                }
            }
            Ring::Cli => {
                // Rule 4: hexcore-cli orchestrates through hexcore-runtime, ports, ui, and adapters,
                // never depending directly on hexcore-kernel (prevents split-brain step/projection loops).
                for dep in &node.workspace_deps {
                    if let Some(target) = graph.get(dep)
                        && matches!(target.ring, Ring::Kernel | Ring::Cli | Ring::Xtask)
                    {
                        return Err(format!(
                            "rule 4 violation: hexcore-cli has forbidden edge to '{}' (must orchestrate via hexcore-runtime)",
                            dep
                        ));
                    }
                }
            }
            Ring::Xtask => {}
        }
    }

    Ok(())
}

fn verify_crate_invariants(root: &Path) -> Result<(), String> {
    let root_toml = fs::read_to_string(root.join("Cargo.toml"))
        .map_err(|e| format!("failed to read Cargo.toml: {e}"))?;
    if !root_toml.contains("unsafe_code = \"deny\"") {
        return Err(
            "root Cargo.toml must set [workspace.lints.rust] unsafe_code = \"deny\"".into(),
        );
    }
    if root_toml.contains("unsafe_code = \"forbid\"") {
        return Err(
            "root Cargo.toml must use unsafe_code = \"deny\" (not forbid) to allow audited outer adapters"
                .into(),
        );
    }

    let kernel_lib = fs::read_to_string(root.join("crates/hexcore-kernel/src/lib.rs"))
        .map_err(|e| format!("failed to read crates/hexcore-kernel/src/lib.rs: {e}"))?;
    for required in [
        "#![no_std]",
        "#![forbid(unsafe_code)]",
        "extern crate alloc;",
    ] {
        if !kernel_lib.contains(required) {
            return Err(format!(
                "crates/hexcore-kernel/src/lib.rs must declare `{required}`"
            ));
        }
    }

    let ports_lib = fs::read_to_string(root.join("crates/hexcore-ports/src/lib.rs"))
        .map_err(|e| format!("failed to read crates/hexcore-ports/src/lib.rs: {e}"))?;
    if !ports_lib.contains("#![forbid(unsafe_code)]") {
        return Err(
            "crates/hexcore-ports/src/lib.rs must declare `#![forbid(unsafe_code)]`".into(),
        );
    }

    let ui_lib_path = root.join("crates/hexcore-ui/src/lib.rs");
    if ui_lib_path.is_file() {
        let ui_lib = fs::read_to_string(&ui_lib_path)
            .map_err(|e| format!("failed to read crates/hexcore-ui/src/lib.rs: {e}"))?;
        if !ui_lib.contains("#![forbid(unsafe_code)]") {
            return Err(
                "crates/hexcore-ui/src/lib.rs must declare `#![forbid(unsafe_code)]`".into(),
            );
        }
    }

    let clippy_toml = fs::read_to_string(root.join("crates/hexcore-kernel/clippy.toml"))
        .map_err(|e| format!("failed to read crates/hexcore-kernel/clippy.toml: {e}"))?;
    if !(clippy_toml.contains("disallowed-types") && clippy_toml.contains("disallowed-methods")) {
        return Err(
            "crates/hexcore-kernel/clippy.toml must configure disallowed-types and disallowed-methods"
                .into(),
        );
    }
    Ok(())
}

fn collect_rs_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let rd = fs::read_dir(dir).map_err(|e| format!("failed to read {}: {e}", dir.display()))?;
    for entry in rd {
        let entry = map_io(entry, dir)?;
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files_recursive(&path, out)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

fn map_io<T>(res: std::io::Result<T>, dir: &Path) -> Result<T, String> {
    res.map_err(|e| format!("failed to read entry in {}: {e}", dir.display()))
}

fn verify_unsafe_allowlist(root: &Path) -> Result<(), String> {
    const ALLOWED_PREFIXES: &[&str] = &[
        "adapters/arena/",
        "adapters/sandbox/",
        "crates/hexcore-cli/",
    ];
    for top in ["crates", "adapters"] {
        let dir = root.join(top);
        if !dir.is_dir() {
            continue;
        }
        let mut files = Vec::new();
        collect_rs_files_recursive(&dir, &mut files)?;
        for path in files {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            if ALLOWED_PREFIXES.iter().any(|p| rel.starts_with(p)) {
                continue;
            }
            let body = fs::read_to_string(&path)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            if body.contains("allow(unsafe_code)") {
                return Err(format!(
                    "unsafe allowlist violation: `{rel}` uses `allow(unsafe_code)` outside audited crates ({ALLOWED_PREFIXES:?})"
                ));
            }
        }
    }
    Ok(())
}

fn verify_single_brain_invariants(root: &Path) -> Result<(), String> {
    let cli_src = root.join("crates/hexcore-cli/src");
    let mut cli_files = Vec::new();
    collect_rs_files_recursive(&cli_src, &mut cli_files)?;
    for path in cli_files {
        let body = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        for forbidden in [
            "hexcore_kernel::step",
            "stream_conversation",
            "StratifiedPrompt::flat",
            "port.stream(",
        ] {
            if body.contains(forbidden) {
                return Err(format!(
                    "single-brain violation: {} references `{forbidden}` outside hexcore-runtime",
                    path.display()
                ));
            }
        }
    }

    let openai_src = root.join("adapters/llm-openai-compat/src");
    let mut openai_files = Vec::new();
    collect_rs_files_recursive(&openai_src, &mut openai_files)?;
    for path in openai_files {
        let body = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        if body.contains("fn stream_conversation") {
            return Err(format!(
                "single-brain violation: {} defines side-door `stream_conversation` bypassing ModelStreamPort::stream",
                path.display()
            ));
        }
    }
    Ok(())
}

/// Proves `crates/hexcore-kernel/clippy.toml` actually rejects ambient I/O paths.
fn verify_negative_ambient_fixture(root: &Path) -> Result<(), String> {
    let guard = TempDirGuard::create("hexcore-arch-negative-probe")?;
    let probe_dir = &guard.path;
    fs::create_dir_all(probe_dir.join("src"))
        .map_err(|e| format!("failed to create probe src dir: {e}"))?;

    fs::copy(
        root.join("crates/hexcore-kernel/clippy.toml"),
        probe_dir.join("clippy.toml"),
    )
    .map_err(|e| format!("failed to copy clippy.toml into negative probe: {e}"))?;

    fs::write(
        probe_dir.join("Cargo.toml"),
        "[workspace]\n\n[package]\nname = \"ambient-effect-negative-probe\"\nversion = \"0.0.0\"\nedition = \"2024\"\n",
    )
    .map_err(|e| format!("failed to write negative probe Cargo.toml: {e}"))?;

    fs::write(
        probe_dir.join("src/lib.rs"),
        r#"#![deny(clippy::disallowed_methods, clippy::disallowed_types)]

pub fn forbidden_clock_and_fs() -> bool {
    let _now = std::time::Instant::now();
    std::fs::read_to_string("forbidden").is_ok()
}
"#,
    )
    .map_err(|e| format!("failed to write negative probe src/lib.rs: {e}"))?;

    let target_dir = env::temp_dir().join("hexcore-xtask-probe-target");
    let output = Command::new("cargo")
        .current_dir(probe_dir)
        .arg("clippy")
        .arg("--offline")
        .arg("--target-dir")
        .arg(&target_dir)
        .args(["--", "-D", "warnings"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to execute negative ambient-effect probe: {e}"))?;

    if output.status.success() {
        return Err(
            "negative ambient-effect fixture compiled unexpectedly; clippy.toml deny list failed to fire"
                .into(),
        );
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    if !(stderr.contains("disallowed_methods") || stderr.contains("disallowed_types")) {
        return Err(format!(
            "negative ambient-effect fixture failed for an unexpected reason instead of Clippy disallowed lints:\n{stderr}"
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(name: &str, ring: Ring, deps: &[&str]) -> (String, MemberNode) {
        (
            name.to_owned(),
            MemberNode {
                name: name.to_owned(),
                ring,
                workspace_deps: deps.iter().map(|s| (*s).to_owned()).collect(),
                external_normal_deps: BTreeSet::new(),
                dev_deps: BTreeSet::new(),
            },
        )
    }

    fn valid_graph() -> BTreeMap<String, MemberNode> {
        BTreeMap::from([
            node("hexcore-kernel", Ring::Kernel, &[]),
            node("hexcore-ports", Ring::Ports, &["hexcore-kernel"]),
            node("hexcore-ui", Ring::Ui, &["hexcore-kernel", "hexcore-ports"]),
            node(
                "hexcore-surface-web",
                Ring::Adapter,
                &["hexcore-ports", "hexcore-ui"],
            ),
            node(
                "llm-fake",
                Ring::Adapter,
                &["hexcore-ports", "hexcore-kernel"],
            ),
            node(
                "hexcore-runtime",
                Ring::Runtime,
                &["hexcore-kernel", "hexcore-ports", "llm-fake"],
            ),
            node(
                "hexcore-cli",
                Ring::Cli,
                &["hexcore-runtime", "hexcore-ui", "hexcore-surface-web"],
            ),
            node("xtask", Ring::Xtask, &[]),
        ])
    }

    #[test]
    fn accepts_valid_inward_and_disjoint_ui_graph() {
        assert!(validate_edge_rules(&valid_graph()).is_ok());
    }

    #[test]
    fn rejects_ui_depending_on_runtime_or_runtime_depending_on_ui() {
        let mut g1 = valid_graph();
        g1.get_mut("hexcore-ui")
            .unwrap()
            .workspace_deps
            .insert("hexcore-runtime".into());
        assert!(validate_edge_rules(&g1).unwrap_err().contains("rule 6"));

        let mut g2 = valid_graph();
        g2.get_mut("hexcore-runtime")
            .unwrap()
            .workspace_deps
            .insert("hexcore-ui".into());
        assert!(validate_edge_rules(&g2).unwrap_err().contains("rule 4"));

        let mut g3 = valid_graph();
        g3.get_mut("hexcore-runtime")
            .unwrap()
            .workspace_deps
            .insert("hexcore-surface-web".into());
        assert!(validate_edge_rules(&g3).unwrap_err().contains("rule 6"));
    }

    #[test]
    fn rejects_kernel_workspace_dependency() {
        let mut g = valid_graph();
        g.get_mut("hexcore-kernel")
            .unwrap()
            .workspace_deps
            .insert("hexcore-ports".into());
        assert!(validate_edge_rules(&g).unwrap_err().contains("rule 1"));
    }

    #[test]
    fn rejects_ports_depending_on_adapter() {
        let mut g = valid_graph();
        g.get_mut("hexcore-ports")
            .unwrap()
            .workspace_deps
            .insert("llm-fake".into());
        assert!(validate_edge_rules(&g).unwrap_err().contains("rule 2"));
    }

    #[test]
    fn rejects_lateral_adapter_edge() {
        let mut g = valid_graph();
        g.insert(
            "arena".into(),
            node("arena", Ring::Adapter, &["hexcore-ports"]).1,
        );
        g.get_mut("llm-fake")
            .unwrap()
            .workspace_deps
            .insert("arena".into());
        assert!(validate_edge_rules(&g).unwrap_err().contains("rule 3"));
    }

    #[test]
    fn rejects_runtime_depending_on_cli() {
        let mut g = valid_graph();
        g.get_mut("hexcore-runtime")
            .unwrap()
            .workspace_deps
            .insert("hexcore-cli".into());
        assert!(validate_edge_rules(&g).unwrap_err().contains("rule 4"));
    }

    #[test]
    fn rejects_cli_depending_directly_on_kernel() {
        let mut g = valid_graph();
        g.get_mut("hexcore-cli")
            .unwrap()
            .workspace_deps
            .insert("hexcore-kernel".into());
        assert!(validate_edge_rules(&g).unwrap_err().contains("rule 4"));
    }

    #[test]
    fn rejects_dependency_on_xtask() {
        let mut g = valid_graph();
        g.get_mut("hexcore-cli")
            .unwrap()
            .workspace_deps
            .insert("xtask".into());
        assert!(validate_edge_rules(&g).unwrap_err().contains("rule 5"));
    }

    #[test]
    fn single_brain_scan_catches_nested_submodules() {
        let guard = TempDirGuard::create("hexcore-nested-scan").unwrap();
        let nested_cli = guard.path.join("crates/hexcore-cli/src/cmd");
        let nested_adp = guard.path.join("adapters/llm-openai-compat/src/wire");
        fs::create_dir_all(&nested_cli).unwrap();
        fs::create_dir_all(&nested_adp).unwrap();
        fs::write(
            nested_cli.join("mod.rs"),
            "pub fn bad() { let _ = \"hexcore_kernel::step\"; }\n",
        )
        .unwrap();
        fs::write(nested_adp.join("mod.rs"), "pub fn ok() {}\n").unwrap();
        let err = verify_single_brain_invariants(&guard.path).unwrap_err();
        assert!(err.contains("single-brain violation"));
    }

    #[test]
    fn rejects_inner_crate_dev_dependencies() {
        let mut g = valid_graph();
        g.get_mut("hexcore-kernel")
            .unwrap()
            .dev_deps
            .insert("tempfile".into());
        assert!(validate_edge_rules(&g).unwrap_err().contains("rule 1"));

        let mut g2 = valid_graph();
        g2.get_mut("hexcore-ports")
            .unwrap()
            .dev_deps
            .insert("proptest".into());
        assert!(validate_edge_rules(&g2).unwrap_err().contains("rule 2"));
    }

    #[test]
    fn rejects_disallowed_unsafe_code_allowlist() {
        let guard = TempDirGuard::create("hexcore-unsafe-allowlist").unwrap();
        let rt_src = guard.path.join("crates/hexcore-runtime/src");
        fs::create_dir_all(&rt_src).unwrap();
        fs::write(rt_src.join("bad.rs"), "#[allow(unsafe_code)]\nfn f() {}\n").unwrap();
        let err = verify_unsafe_allowlist(&guard.path).unwrap_err();
        assert!(err.contains("unsafe allowlist violation"));
    }
}
