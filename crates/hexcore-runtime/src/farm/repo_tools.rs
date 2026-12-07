//! Confined read-only repository inspection tools, Tier 0 policy gate, and citation verifier.
//!
//! Security & memory bounds:
//! - Every file open on Linux uses `hexcore_sandbox::open_beneath_readonly`
//!   (`openat2` with `RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS`).
//! - Directory traversal (`list_directory`, `search_repo`) inspects `fs::symlink_metadata`
//!   and refuses to follow symlinks on all platforms.
//! - `read_bounded_slice` streams line-by-line via `BufReader` (`<= 4 MiB` scan cap)
//!   retaining only the requested `<= 160`-line / `<= 16 KiB` window (`O(B_slice)` memory).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Component, Path, PathBuf};

use hexcore_kernel::json::{Json, push_json_escaped};
use hexcore_ports::containment::{
    EvaluatorTier, InterventionVerdict, PolicyEvaluator, PolicyGate, ResolvedArgs,
};
use hexcore_ports::model::ToolSpec;

use super::catalog::{WorkItemSpec, catalog_tool_specs, execute_catalog_tool};

/// Maximum bytes scanned when streaming line counts on a single repository file (`4 MiB`).
const MAX_SLICE_SCAN_BYTES: u64 = 4 * 1024 * 1024;

/// Returns grounded repository audit tools when `--repo` / `--manifest` are configured,
/// or analytical catalog tools otherwise.
#[must_use]
pub fn farm_tool_specs(grounded: bool) -> Vec<ToolSpec> {
    if grounded {
        vec![
            ToolSpec {
                name: String::from("inspect_work_item"),
                description: String::from(
                    "Returns full structured metadata for the active work item (id, domain, source_ref, target repo alias, seed_paths, and full objective).",
                ),
                parameters_json: String::from(
                    "{\"type\":\"object\",\"properties\":{},\"required\":[]}",
                ),
            },
            ToolSpec {
                name: String::from("list_directory"),
                description: String::from(
                    "Lists directory entries (directories suffixed with `/`, sorted, capped at 200 entries) inside a registered `--repo` alias.",
                ),
                parameters_json: String::from(
                    "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"rel_path\":{\"type\":\"string\",\"description\":\"Relative directory path or '.' for root\"}},\"required\":[\"repo\"]}",
                ),
            },
            ToolSpec {
                name: String::from("read_file_slice"),
                description: String::from(
                    "Reads numbered lines (clamped to <= 160 lines and <= 16 KiB) from a UTF-8 file inside a registered `--repo` alias.",
                ),
                parameters_json: String::from(
                    "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"rel_path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"repo\",\"rel_path\"]}",
                ),
            },
            ToolSpec {
                name: String::from("read_files_batch"),
                description: String::from(
                    "Reads up to 4 file slices in a single call (each <= 120 lines and <= 6 KiB, total <= 16 KiB). Prefer this over sequential single-file reads.",
                ),
                parameters_json: String::from(
                    "{\"type\":\"object\",\"properties\":{\"requests\":{\"type\":\"array\",\"maxItems\":4,\"items\":{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"rel_path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"repo\",\"rel_path\"]}}},\"required\":[\"requests\"]}",
                ),
            },
            ToolSpec {
                name: String::from("search_repo"),
                description: String::from(
                    "Case-insensitive literal substring search (NOT regex; pass plain keywords or '|'-separated terms, up to 50 file:line hits).",
                ),
                parameters_json: String::from(
                    "{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"pattern\":{\"type\":\"string\"},\"subpath\":{\"type\":\"string\"}},\"required\":[\"repo\",\"pattern\"]}",
                ),
            },
        ]
    } else {
        catalog_tool_specs()
    }
}

pub(crate) struct ReadOnlyConfinementEvaluator {
    grounded: bool,
    allowed_repos: BTreeSet<String>,
}

impl ReadOnlyConfinementEvaluator {
    fn deny(reason: impl Into<String>) -> InterventionVerdict {
        InterventionVerdict::Deny {
            rule_id: String::from("tier0-readonly-confinement"),
            reason: reason.into(),
        }
    }

    fn check_repo_and_rel(&self, obj: &Json, require_rel: bool) -> Option<InterventionVerdict> {
        let Some(repo) = obj.field("repo").and_then(Json::as_str) else {
            return Some(Self::deny("missing required `repo` alias"));
        };
        if !self.allowed_repos.contains(repo) {
            return Some(Self::deny(format!("unregistered `--repo` alias `{repo}`")));
        }
        if require_rel && obj.field("rel_path").and_then(Json::as_str).is_none() {
            return Some(Self::deny("missing required `rel_path`"));
        }
        for key in ["rel_path", "subpath"] {
            if let Some(rel) = obj.field(key).and_then(Json::as_str)
                && !is_safe_rel_path(rel)
            {
                return Some(Self::deny(format!(
                    "unsafe relative path `{rel}` in `{key}`"
                )));
            }
        }
        None
    }
}

impl PolicyEvaluator for ReadOnlyConfinementEvaluator {
    fn evaluator_id(&self) -> &'static str {
        "tier0-readonly-confinement"
    }

    fn tier(&self) -> EvaluatorTier {
        EvaluatorTier::Tier0FastPredicate
    }

    fn evaluate(&mut self, args: &ResolvedArgs) -> InterventionVerdict {
        if args.canonical_json.contains('\0') {
            return Self::deny("null byte in arguments");
        }
        let lower = args.canonical_json.to_ascii_lowercase();
        if lower.contains("/etc/shadow")
            || lower.contains("credentials.env")
            || lower.contains("169.254.169.254")
        {
            return Self::deny("forbidden secret/metadata target");
        }
        if !self.grounded {
            return InterventionVerdict::Proceed;
        }
        let Ok(parsed) = Json::parse(&args.canonical_json) else {
            return Self::deny("malformed tool arguments JSON");
        };
        match args.tool_name.as_str() {
            "list_directory" | "read_file_slice" | "search_repo" => {
                if let Some(v) =
                    self.check_repo_and_rel(&parsed, args.tool_name == "read_file_slice")
                {
                    return v;
                }
            }
            "read_files_batch" => {
                let Some(reqs) = parsed.field("requests").and_then(Json::as_array) else {
                    return Self::deny("missing required `requests` array");
                };
                if reqs.is_empty() || reqs.len() > 4 {
                    return Self::deny("`requests` must contain 1..=4 items");
                }
                for req in reqs {
                    if let Some(v) = self.check_repo_and_rel(req, true) {
                        return v;
                    }
                }
            }
            _ => {}
        }
        InterventionVerdict::Proceed
    }
}

pub(crate) fn build_policy_gate(repos: &BTreeMap<String, PathBuf>) -> PolicyGate {
    let mut gate = PolicyGate::new();
    gate.register(Box::new(ReadOnlyConfinementEvaluator {
        grounded: !repos.is_empty(),
        allowed_repos: repos.keys().cloned().collect(),
    }));
    gate
}

pub(crate) fn is_safe_rel_path(rel: &str) -> bool {
    if rel.starts_with('/') || rel.starts_with('\\') || rel.contains('\0') {
        return false;
    }
    for comp in Path::new(rel).components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return false;
        }
    }
    true
}

/// Resolves `rel` strictly beneath `root`, rejecting any symlink component inside the repository.
pub(crate) fn resolve_confined_path(root: &Path, rel: &str) -> Result<PathBuf, String> {
    if !is_safe_rel_path(rel) {
        return Err(format!("unsafe relative path `{rel}`"));
    }
    let canon_root = fs::canonicalize(root).map_err(|e| format!("repo root unavailable: {e}"))?;
    let clean = rel.trim().trim_start_matches("./");
    if clean.is_empty() || clean == "." {
        return Ok(canon_root);
    }

    let mut cursor = canon_root.clone();
    for comp in Path::new(clean).components() {
        let Component::Normal(seg) = comp else {
            continue;
        };
        cursor.push(seg);
        let meta =
            fs::symlink_metadata(&cursor).map_err(|e| format!("path `{rel}` unavailable: {e}"))?;
        if meta.file_type().is_symlink() {
            return Err(format!("symlink traversal denied on `{rel}`"));
        }
    }
    let canon = fs::canonicalize(&cursor).map_err(|e| format!("path `{rel}` unavailable: {e}"))?;
    if !canon.starts_with(&canon_root) {
        return Err(format!("path `{rel}` escapes confined repo root"));
    }
    Ok(canon)
}

pub(crate) fn canonicalize_repos(
    repos: &[(String, String)],
) -> Result<BTreeMap<String, PathBuf>, String> {
    let mut map = BTreeMap::new();
    for (alias, raw_dir) in repos {
        let canon = fs::canonicalize(raw_dir)
            .map_err(|e| format!("failed to resolve --repo `{alias}={raw_dir}`: {e}"))?;
        if !canon.is_dir() {
            return Err(format!(
                "--repo `{alias}={raw_dir}` does not point to a directory"
            ));
        }
        map.insert(alias.clone(), canon);
    }
    Ok(map)
}

fn canonical_cite_key(alias: &str, rel: &str) -> String {
    let clean = rel.trim().trim_start_matches("./").trim_end_matches('/');
    format!("{alias}:{clean}")
}

pub(crate) fn json_error(msg: &str) -> String {
    let mut out = String::from("{\"ok\":false,\"error\":");
    push_json_escaped(&mut out, msg);
    out.push('}');
    out
}

pub(crate) fn execute_grounded_or_catalog_tool(
    name: &str,
    args_json: &str,
    item: &WorkItemSpec,
    repos: &BTreeMap<String, PathBuf>,
    verified_read_paths: &mut BTreeSet<String>,
) -> (String, bool, bool) {
    match name {
        "inspect_work_item" => {
            let mut out = String::from("{\"ok\":true,\"id\":");
            push_json_escaped(&mut out, &item.id);
            out.push_str(",\"domain\":");
            push_json_escaped(&mut out, &item.domain);
            if let Some(src) = &item.source_ref {
                out.push_str(",\"source_ref\":");
                push_json_escaped(&mut out, src);
            }
            if let Some(r) = &item.repo {
                out.push_str(",\"repo\":");
                push_json_escaped(&mut out, r);
            }
            out.push_str(",\"available_repos\":[");
            for (idx, alias) in repos.keys().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                push_json_escaped(&mut out, alias);
            }
            out.push_str("],\"seed_paths\":[");
            for (idx, p) in item.seed_paths.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                push_json_escaped(&mut out, p);
            }
            out.push_str("],\"prompt\":");
            push_json_escaped(&mut out, &item.prompt);
            out.push('}');
            (out, true, false)
        }
        "list_directory" => exec_list_directory(args_json, repos),
        "read_file_slice" => exec_read_file_slice(args_json, repos, verified_read_paths),
        "read_files_batch" => exec_read_files_batch(args_json, repos, verified_read_paths),
        "search_repo" => exec_search_repo(args_json, repos),
        _ => {
            let (body, st) = execute_catalog_tool(name, args_json);
            (body, st == "ok", false)
        }
    }
}

fn open_confined_file(root: &Path, rel: &str) -> Result<fs::File, String> {
    #[cfg(target_os = "linux")]
    {
        hexcore_sandbox::open_beneath_readonly(root, rel)
            .map_err(|e| format!("confined open failed: {e:?}"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let target = resolve_confined_path(root, rel)?;
        fs::File::open(&target).map_err(|e| format!("open failed: {e}"))
    }
}

fn read_bounded_slice(
    root: &Path,
    rel: &str,
    start_line: usize,
    req_end: usize,
    max_lines: usize,
    max_bytes: usize,
) -> Result<(usize, usize, usize, bool, String), String> {
    let file = open_confined_file(root, rel)?;
    let clamped_start = start_line.max(1);
    let clamped_end = req_end
        .max(clamped_start)
        .min(clamped_start + max_lines.saturating_sub(1));

    let mut reader = BufReader::new(file.take(MAX_SLICE_SCAN_BYTES));
    let mut line_buf = String::new();
    let mut rendered = String::with_capacity(max_bytes.min(4096));
    let mut rem_bytes = max_bytes;
    let mut total_lines = 0usize;
    let mut truncated = false;

    loop {
        line_buf.clear();
        let n = reader
            .read_line(&mut line_buf)
            .map_err(|e| format!("read failed: {e}"))?;
        if n == 0 {
            break;
        }
        total_lines += 1;
        if total_lines < clamped_start {
            continue;
        }
        if total_lines > clamped_end {
            truncated = true;
            continue;
        }
        let clean_line = line_buf.trim_end_matches(['\r', '\n']);
        let formatted = format!("{total_lines}: {clean_line}\n");
        if formatted.len() > rem_bytes {
            truncated = true;
            rem_bytes = 0;
            continue;
        }
        rem_bytes -= formatted.len();
        rendered.push_str(&formatted);
    }

    Ok((clamped_start, clamped_end, total_lines, truncated, rendered))
}

fn exec_list_directory(args_json: &str, repos: &BTreeMap<String, PathBuf>) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (
            String::from("{\"ok\":false,\"error\":\"invalid arguments JSON\"}"),
            false,
            true,
        );
    };
    let Some(alias) = parsed.field("repo").and_then(Json::as_str) else {
        return (
            String::from("{\"ok\":false,\"error\":\"missing `repo`\"}"),
            false,
            true,
        );
    };
    let Some(root) = repos.get(alias) else {
        return (
            String::from("{\"ok\":false,\"error\":\"unknown repo alias\"}"),
            false,
            false,
        );
    };
    let rel = parsed
        .field("rel_path")
        .and_then(Json::as_str)
        .unwrap_or(".");
    let target = match resolve_confined_path(root, rel) {
        Ok(p) => p,
        Err(e) => return (json_error(&e), false, false),
    };
    let rd = match fs::read_dir(&target) {
        Ok(rd) => rd,
        Err(e) => return (json_error(&format!("read_dir failed: {e}")), false, false),
    };
    let mut entries = Vec::new();
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let mut label = entry.file_name().to_string_lossy().into_owned();
        if label.starts_with(".git") || label == ".jj" || label == "target" {
            continue;
        }
        if ft.is_dir() {
            label.push('/');
        }
        entries.push(label);
    }
    entries.sort();
    let truncated = entries.len() > 200;
    entries.truncate(200);
    let mut out = String::from("{\"ok\":true,\"repo\":");
    push_json_escaped(&mut out, alias);
    out.push_str(",\"rel_path\":");
    push_json_escaped(&mut out, rel);
    out.push_str(",\"entries\":[");
    for (idx, e) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_escaped(&mut out, e);
    }
    out.push_str(&format!("],\"truncated\":{truncated}}}"));
    (out, true, false)
}

fn exec_read_file_slice(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    verified_read_paths: &mut BTreeSet<String>,
) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (
            String::from("{\"ok\":false,\"error\":\"invalid arguments JSON\"}"),
            false,
            true,
        );
    };
    let Some(alias) = parsed.field("repo").and_then(Json::as_str) else {
        return (
            String::from("{\"ok\":false,\"error\":\"missing `repo`\"}"),
            false,
            true,
        );
    };
    let Some(rel) = parsed.field("rel_path").and_then(Json::as_str) else {
        return (
            String::from("{\"ok\":false,\"error\":\"missing `rel_path`\"}"),
            false,
            true,
        );
    };
    let Some(root) = repos.get(alias) else {
        return (
            String::from("{\"ok\":false,\"error\":\"unknown repo alias\"}"),
            false,
            false,
        );
    };
    let start_line = parsed
        .field("start_line")
        .and_then(Json::as_u64_lenient)
        .unwrap_or(1)
        .max(1) as usize;
    let req_end = parsed
        .field("end_line")
        .and_then(Json::as_u64_lenient)
        .unwrap_or((start_line + 119) as u64) as usize;
    match read_bounded_slice(root, rel, start_line, req_end, 160, 16 * 1024) {
        Ok((s, e, total, trunc, rendered)) => {
            verified_read_paths.insert(canonical_cite_key(alias, rel));
            let mut out = String::from("{\"ok\":true,\"repo\":");
            push_json_escaped(&mut out, alias);
            out.push_str(",\"rel_path\":");
            push_json_escaped(&mut out, rel);
            out.push_str(&format!(
                ",\"start_line\":{s},\"end_line\":{e},\"total_lines\":{total},\"truncated\":{trunc},\"content\":"
            ));
            push_json_escaped(&mut out, &rendered);
            out.push('}');
            (out, true, false)
        }
        Err(err) => (json_error(&err), false, false),
    }
}

fn exec_read_files_batch(
    args_json: &str,
    repos: &BTreeMap<String, PathBuf>,
    verified_read_paths: &mut BTreeSet<String>,
) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (
            String::from("{\"ok\":false,\"error\":\"invalid arguments JSON\"}"),
            false,
            true,
        );
    };
    let Some(reqs) = parsed.field("requests").and_then(Json::as_array) else {
        return (
            String::from("{\"ok\":false,\"error\":\"missing `requests` array\"}"),
            false,
            true,
        );
    };
    let mut rem_total = 16 * 1024usize;
    let mut out = String::from("{\"ok\":true,\"files\":[");
    for (idx, req) in reqs.iter().take(4).enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let alias = req.field("repo").and_then(Json::as_str).unwrap_or("");
        let rel = req.field("rel_path").and_then(Json::as_str).unwrap_or("");
        let Some(root) = repos.get(alias) else {
            out.push_str("{\"ok\":false,\"error\":\"unknown repo\"}");
            continue;
        };
        let start_line = req
            .field("start_line")
            .and_then(Json::as_u64_lenient)
            .unwrap_or(1)
            .max(1) as usize;
        let req_end = req
            .field("end_line")
            .and_then(Json::as_u64_lenient)
            .unwrap_or((start_line + 119) as u64) as usize;
        let per_file_cap = (6 * 1024).min(rem_total);
        match read_bounded_slice(root, rel, start_line, req_end, 120, per_file_cap) {
            Ok((s, e, total, trunc, rendered)) => {
                verified_read_paths.insert(canonical_cite_key(alias, rel));
                rem_total = rem_total.saturating_sub(rendered.len());
                out.push_str("{\"ok\":true,\"repo\":");
                push_json_escaped(&mut out, alias);
                out.push_str(",\"rel_path\":");
                push_json_escaped(&mut out, rel);
                out.push_str(&format!(
                    ",\"start_line\":{s},\"end_line\":{e},\"total_lines\":{total},\"truncated\":{trunc},\"content\":"
                ));
                push_json_escaped(&mut out, &rendered);
                out.push('}');
            }
            Err(err) => {
                out.push_str(&json_error(&err));
            }
        }
    }
    out.push_str("]}");
    (out, true, false)
}

fn exec_search_repo(args_json: &str, repos: &BTreeMap<String, PathBuf>) -> (String, bool, bool) {
    let Ok(parsed) = Json::parse(args_json) else {
        return (
            String::from("{\"ok\":false,\"error\":\"invalid arguments JSON\"}"),
            false,
            true,
        );
    };
    let Some(alias) = parsed.field("repo").and_then(Json::as_str) else {
        return (
            String::from("{\"ok\":false,\"error\":\"missing `repo`\"}"),
            false,
            true,
        );
    };
    let Some(pattern) = parsed.field("pattern").and_then(Json::as_str) else {
        return (
            String::from("{\"ok\":false,\"error\":\"missing `pattern`\"}"),
            false,
            true,
        );
    };
    if pattern.is_empty() {
        return (
            String::from("{\"ok\":false,\"error\":\"`pattern` must be non-empty\"}"),
            false,
            true,
        );
    }
    let Some(root) = repos.get(alias) else {
        return (
            String::from("{\"ok\":false,\"error\":\"unknown repo alias\"}"),
            false,
            false,
        );
    };
    let subpath = parsed
        .field("subpath")
        .and_then(Json::as_str)
        .unwrap_or(".");
    let start_dir = match resolve_confined_path(root, subpath) {
        Ok(p) => p,
        Err(e) => return (json_error(&e), false, false),
    };

    let terms = normalize_search_terms(pattern);
    if terms.is_empty() {
        return (
            String::from("{\"ok\":false,\"error\":\"`pattern` produced no searchable terms\"}"),
            false,
            true,
        );
    }

    let mut hits = Vec::new();
    let mut stack = vec![start_dir];
    while let Some(path) = stack.pop() {
        if hits.len() >= 50 {
            break;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            if let Ok(rd) = fs::read_dir(&path) {
                let mut children: Vec<PathBuf> = rd
                    .flatten()
                    .filter(|e| e.file_type().is_ok_and(|ft| !ft.is_symlink()))
                    .map(|e| e.path())
                    .collect();
                children.sort();
                for child in children.into_iter().rev() {
                    let name = child.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if matches!(name, ".git" | ".jj" | "target" | "node_modules") {
                        continue;
                    }
                    stack.push(child);
                }
            }
            continue;
        }
        if !meta.is_file() || meta.len() > 1_048_576 {
            continue;
        }
        let Ok(rel_path) = path.strip_prefix(root) else {
            continue;
        };
        let Some(rel_str) = rel_path.to_str() else {
            continue;
        };
        let Ok(file) = open_confined_file(root, rel_str) else {
            continue;
        };
        let mut bytes = Vec::new();
        if file.take(1_048_576).read_to_end(&mut bytes).is_err() || bytes.contains(&0) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        for (idx, line) in text.lines().enumerate() {
            let lower = line.to_ascii_lowercase();
            if terms.iter().any(|t| lower.contains(t)) {
                let snippet: String = line.trim().chars().take(160).collect();
                hits.push(format!("{rel_str}:{}: {snippet}", idx + 1));
                if hits.len() >= 50 {
                    break;
                }
            }
        }
    }

    let mut out = String::from("{\"ok\":true,\"repo\":");
    push_json_escaped(&mut out, alias);
    out.push_str(",\"matches\":[");
    for (idx, h) in hits.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_escaped(&mut out, h);
    }
    out.push_str("]}");
    (out, true, false)
}

fn normalize_search_terms(raw: &str) -> Vec<String> {
    let cleaned = raw
        .replace("\\.", ".")
        .replace("\\(", "(")
        .replace("\\)", ")")
        .replace("\\[", "[")
        .replace("\\]", "]")
        .replace("\\?", "?")
        .to_ascii_lowercase();
    cleaned
        .split('|')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Counts `(verified, invalid)` repository path citations across inline tokens and Markdown links.
#[must_use]
pub(crate) fn verify_citations(text: &str, repos: &BTreeMap<String, PathBuf>) -> (u32, u32) {
    if repos.is_empty() {
        return (0, 0);
    }
    let mut seen = BTreeSet::new();
    let mut verified = 0u32;
    let mut invalid = 0u32;

    for raw_tok in text.split(|c: char| {
        c.is_whitespace() || matches!(c, '`' | '(' | ')' | '[' | ']' | ',' | ';' | '\'' | '"')
    }) {
        let trimmed = raw_tok.trim_matches('.');
        if trimmed.is_empty()
            || trimmed.starts_with("http://")
            || trimmed.starts_with("https://")
            || trimmed.starts_with("file://")
        {
            continue;
        }
        let candidate = if let Some((alias, rest)) = trimmed.split_once(':')
            && repos.contains_key(alias)
        {
            let clean = rest
                .split(&[':', '#'][..])
                .next()
                .unwrap_or("")
                .trim_start_matches("./")
                .trim_end_matches('/');
            if clean.is_empty() || (!clean.contains('.') && !clean.contains('/')) {
                None
            } else {
                Some((alias.to_owned(), clean.to_owned()))
            }
        } else {
            let clean = trimmed
                .split(&[':', '#'][..])
                .next()
                .unwrap_or("")
                .trim_start_matches("./")
                .trim_end_matches('/');
            if ["crates/", "adapters/", "docs/", "fabric/", "xtask/"]
                .iter()
                .any(|p| clean.starts_with(p))
            {
                let mut found_alias = None;
                for (alias, root) in repos {
                    if resolve_confined_path(root, clean).is_ok() {
                        found_alias = Some(alias.clone());
                        break;
                    }
                }
                found_alias.map(|a| (a, clean.to_owned()))
            } else {
                None
            }
        };

        if let Some((alias, rel)) = candidate
            && seen.insert((alias.clone(), rel.clone()))
        {
            if repos
                .get(&alias)
                .is_some_and(|root| resolve_confined_path(root, &rel).is_ok())
            {
                verified = verified.saturating_add(1);
            } else {
                invalid = invalid.saturating_add(1);
            }
        }
    }
    (verified, invalid)
}
