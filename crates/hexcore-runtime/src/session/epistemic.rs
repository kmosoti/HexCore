//! Symbolic pre-grounding, confined file digest anchoring, and post-tool blackboard updates.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use hexcore_kernel::epistemic::{DigestAnchor, ObservedLineRange};
use hexcore_kernel::json::{Json, push_json_escaped};
use hexcore_memory::EpistemicBlackboard;
use hexcore_ports::blackboard::{FactBlackboardPort, OracleKind, RelationKind};
use hexcore_ports::containment::{GateDecision, PolicyGate, ResolvedArgs};
use hexcore_ports::verification::sha256_bytes;
use hexcore_verification::extract_counterexample_witness;

use crate::transducer::resolve_observed_symbol_matches;
use crate::workspace_tools::{
    exec_confined_read_slice_raw, exec_confined_read_symbol_raw, is_safe_rel_path, json_error,
    resolve_confined_path,
};

use super::types::SessionConfig;

pub(crate) fn extract_prompt_code_identifiers(prompt: &str) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for raw in prompt.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if raw.len() < 4 {
            continue;
        }
        let has_underscore = raw.contains('_');
        let upper_count = raw.bytes().filter(u8::is_ascii_uppercase).count();
        let lower_count = raw.bytes().filter(u8::is_ascii_lowercase).count();
        let is_pascal =
            raw.as_bytes()[0].is_ascii_uppercase() && upper_count >= 2 && lower_count >= 1;
        if (has_underscore || is_pascal) && seen.insert(raw.to_owned()) {
            out.push(raw.to_owned());
        }
    }
    out
}

/// Deterministic symbolic HTN pre-grounding for `NeurosymbolicArm::GROUNDED_TRANSDUCER`:
/// reads confined `seed_paths` (plus Pass 1 `extra_files`) through `PolicyGate`, populates
/// `EpistemicBlackboard` SPO triples and bottom-up Datalog closure, resolves exact and
/// suffix/substring symbol matches (`verify_milestone` -> `execute_verify_milestone`), and
/// assembles a bounded grounded evidence packet (`O(S * B_file + Q * (|I| + B_sym))`).
pub(crate) fn run_grounded_transducer_pregrounding(
    user_text: &str,
    cfg: &SessionConfig,
    extra_files: &[String],
    extra_symbols: &[String],
    gate: &mut PolicyGate,
    verified_read_paths: &mut BTreeSet<String>,
    blackboard: &mut EpistemicBlackboard,
) -> String {
    let default_alias = cfg
        .repos
        .keys()
        .next()
        .map(String::as_str)
        .unwrap_or("repo");
    let mut target_paths: Vec<String> =
        Vec::with_capacity(cfg.seed_paths.len() + extra_files.len());
    let mut seed_set: BTreeSet<String> = BTreeSet::new();
    for raw in cfg.seed_paths.iter().chain(extra_files.iter()) {
        let cleaned = raw
            .trim()
            .strip_prefix(&format!("{default_alias}:"))
            .unwrap_or(raw.trim());
        if !cleaned.is_empty() && is_safe_rel_path(cleaned) && seed_set.insert(cleaned.to_owned()) {
            target_paths.push(cleaned.to_owned());
        }
    }

    for (idx, rel_path) in target_paths.iter().enumerate() {
        let mut start_line = 1usize;
        for win in 0..3 {
            let end_line = start_line + 159;
            let mut args = String::from("{\"repo\":");
            push_json_escaped(&mut args, default_alias);
            args.push_str(",\"rel_path\":");
            push_json_escaped(&mut args, rel_path);
            args.push_str(&format!(
                ",\"start_line\":{start_line},\"end_line\":{end_line}}}"
            ));

            let decision = gate.evaluate(ResolvedArgs {
                tool_name: String::from("read_slice"),
                call_id: format!("transducer_read_{idx}_{win}"),
                canonical_json: args.clone(),
            });
            if !matches!(decision, GateDecision::Cleared { .. }) {
                break;
            }
            let (mut res, ok, _) =
                exec_confined_read_slice_raw(&args, &cfg.repos, verified_read_paths);
            if !ok {
                break;
            }
            let _ = update_blackboard_after_tool(
                blackboard,
                &cfg.repos,
                "read_slice",
                &args,
                &mut res,
                true,
                false,
            );
            let Ok(parsed) = Json::parse(&res) else {
                break;
            };
            let actual_end = parsed
                .field("end_line")
                .and_then(Json::as_u64_lenient)
                .unwrap_or(0) as usize;
            let total_lines = parsed
                .field("total_lines")
                .and_then(Json::as_u64_lenient)
                .unwrap_or(0) as usize;
            if actual_end == 0 || actual_end >= total_lines {
                break;
            }
            start_line = actual_end + 1;
        }
    }
    let _ = blackboard.derive_fixpoint();

    let evidence_budget =
        ((cfg.usable_input_tokens as usize).saturating_mul(3) / 2).clamp(1_536, 4_200);
    let mut symbol_excerpts = String::new();
    let mut candidate_syms: Vec<String> = Vec::new();
    let mut seen_cand: BTreeSet<String> = BTreeSet::new();
    for sym in extra_symbols
        .iter()
        .cloned()
        .chain(extract_prompt_code_identifiers(user_text))
    {
        if seen_cand.insert(sym.clone()) {
            candidate_syms.push(sym);
        }
    }

    let mut extracted = 0usize;
    let mut resolved_seen: BTreeSet<String> = BTreeSet::new();
    for raw_sym in candidate_syms {
        if extracted >= 6 || symbol_excerpts.len() >= evidence_budget {
            break;
        }
        let mut resolved_syms =
            resolve_observed_symbol_matches(&raw_sym, blackboard.observed_identifiers(), 2);
        if resolved_syms.is_empty() && raw_sym.len() >= 4 {
            // Deep-file fallback: query `read_symbol` directly for symbols defined past
            // the initial bounded slice window (e.g., > 480 lines into a seed file).
            resolved_syms.push(raw_sym.clone());
        }
        for sym in resolved_syms {
            if extracted >= 6 || symbol_excerpts.len() >= evidence_budget {
                break;
            }
            if !resolved_seen.insert(sym.clone()) {
                continue;
            }
            let mut args = String::from("{\"repo\":");
            push_json_escaped(&mut args, default_alias);
            args.push_str(",\"symbol\":");
            push_json_escaped(&mut args, &sym);
            args.push_str(",\"max_matches\":2}");
            let decision = gate.evaluate(ResolvedArgs {
                tool_name: String::from("read_symbol"),
                call_id: format!("transducer_sym_{extracted}"),
                canonical_json: args.clone(),
            });
            if !matches!(decision, GateDecision::Cleared { .. }) {
                continue;
            }
            let (res, ok, _) =
                exec_confined_read_symbol_raw(&args, &cfg.repos, verified_read_paths);
            if !ok {
                continue;
            }
            let Ok(parsed) = Json::parse(&res) else {
                continue;
            };
            let Some(matches) = parsed.field("matches").and_then(Json::as_array) else {
                continue;
            };
            for m in matches {
                let Some(m_path) = m.field("rel_path").and_then(Json::as_str) else {
                    continue;
                };
                if !seed_set.contains(m_path) {
                    continue;
                }
                let Some(content) = m.field("content").and_then(Json::as_str) else {
                    continue;
                };
                // Ingest deep-file symbol excerpt into the blackboard so its identifiers are
                // grounded for Pass 3 verification even when defined past the initial slices.
                let path_hash = sha256_bytes(m_path.as_bytes());
                let pre_image = confined_file_digest(&cfg.repos, Some(default_alias), m_path)
                    .unwrap_or_else(|| sha256_bytes(content.as_bytes()));
                let _ = blackboard.ingest_observed_code(
                    m_path,
                    content,
                    DigestAnchor {
                        repo_hash: 1,
                        path_hash,
                        pre_image,
                    },
                );
                let sl = m
                    .field("start_line")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(1);
                let el = m
                    .field("end_line")
                    .and_then(Json::as_u64_lenient)
                    .unwrap_or(sl);
                let header =
                    format!("\n--- {default_alias}:{m_path} `{sym}` (lines {sl}..={el}) ---\n");
                let rem = evidence_budget.saturating_sub(symbol_excerpts.len() + header.len());
                if rem < 120 {
                    break;
                }
                let take_cap = rem.min(900);
                let mut cut = content.len().min(take_cap);
                while cut > 0 && !content.is_char_boundary(cut) {
                    cut -= 1;
                }
                symbol_excerpts.push_str(&header);
                symbol_excerpts.push_str(&content[..cut]);
                if cut < content.len() {
                    symbol_excerpts.push_str("\n// ...truncated\n");
                }
                extracted += 1;
                break;
            }
        }
    }

    let bb_cap = ((cfg.usable_input_tokens as usize) / 2).clamp(900, 1_400);
    let bb_slice = blackboard.project_zone3_slice(bb_cap);
    let reads: Vec<&str> = verified_read_paths.iter().map(String::as_str).collect();

    let mut out =
        String::with_capacity(user_text.len() + bb_slice.len() + symbol_excerpts.len() + 512);
    out.push_str(user_text);
    out.push_str("\n\n[Symbolic Pre-Grounded Evidence — Grounded Transducer]\n");
    out.push_str(&format!("Verified read files: [{}]\n", reads.join(", ")));
    if !bb_slice.is_empty() {
        out.push_str("\n[Epistemic Blackboard SPO Triples]\n");
        out.push_str(&bb_slice);
    }
    if !symbol_excerpts.is_empty() {
        out.push_str("\n[Grounded Verbatim Symbol Bodies]");
        out.push_str(&symbol_excerpts);
    }
    out.push_str(
        "\n\nSynthesize a direct, grounded technical report answering every question above. Cite ONLY verified `<alias>:<rel_path>` files and ONLY real symbol names present in the grounded evidence above. Never invent functions, fields, or types, and do NOT emit `<tool_call>` tags or `read_batch` pseudocode.",
    );
    out
}

pub(crate) const BLACKBOARD_ROLLOVER_HEADER: &str = "\n\n[Epistemic Blackboard - Verified Ground Truth (cite ONLY symbols, constants, and bounds present below or directly read; never invent constants or telemetry numbers; do NOT re-read files/ranges marked [COVERAGE] COMPLETE or already covered—use read_symbol for specific bodies, read only unread line ranges, or synthesize your final report once all required files are covered)]\n";

pub(crate) fn confined_file_digest(
    repos: &BTreeMap<String, PathBuf>,
    repo_alias: Option<&str>,
    rel_path: &str,
) -> Option<[u8; 32]> {
    let root = if let Some(alias) = repo_alias {
        repos.get(alias)?
    } else if repos.len() == 1 {
        repos.values().next()?
    } else {
        return None;
    };
    let canon = resolve_confined_path(root, rel_path).ok()?;
    let bytes = std::fs::read(&canon).ok()?;
    Some(sha256_bytes(&bytes))
}

pub(crate) fn build_dedup_stub_json(
    repo: &str,
    rel_path: &str,
    start_line: u32,
    end_line: u32,
    total_lines: u32,
    covered: &str,
    unread: &str,
) -> String {
    let mut out = String::from("{\"ok\":true,\"repo\":");
    push_json_escaped(&mut out, repo);
    out.push_str(",\"rel_path\":");
    push_json_escaped(&mut out, rel_path);
    out.push_str(&format!(
        ",\"start_line\":{start_line},\"end_line\":{end_line},\"total_lines\":{total_lines},\"dedup_unchanged\":true,\"covered\":"
    ));
    push_json_escaped(&mut out, covered);
    out.push_str(",\"unread\":");
    push_json_escaped(&mut out, unread);
    out.push_str(",\"note\":\"Already observed unchanged in this session; declarations are in [Epistemic Blackboard]. Read unread line ranges, call read_symbol for a specific body, or synthesize your final report.\"}");
    out
}

pub(crate) fn format_read_item_json(
    repo: &str,
    rel_path: &str,
    start_line: u32,
    end_line: u32,
    total_lines: u32,
    truncated: bool,
    content: &str,
) -> String {
    let mut out = String::from("{\"ok\":true,\"repo\":");
    push_json_escaped(&mut out, repo);
    out.push_str(",\"rel_path\":");
    push_json_escaped(&mut out, rel_path);
    out.push_str(&format!(
        ",\"start_line\":{start_line},\"end_line\":{end_line},\"total_lines\":{total_lines},\"truncated\":{truncated},\"content\":"
    ));
    push_json_escaped(&mut out, content);
    out.push('}');
    out
}

pub(crate) fn update_blackboard_after_tool(
    bb: &mut EpistemicBlackboard,
    repos: &BTreeMap<String, PathBuf>,
    tool_name: &str,
    canonical_args: &str,
    result_json: &mut String,
    ok: bool,
    dedup_enabled: bool,
) -> Option<String> {
    let mut paths: Vec<String> = Vec::new();
    let mut arg_repo: Option<String> = None;
    if let Ok(parsed) = Json::parse(canonical_args) {
        arg_repo = parsed
            .field("repo")
            .and_then(Json::as_str)
            .map(ToOwned::to_owned);
        if let Some(single) = parsed
            .field("rel_path")
            .or_else(|| parsed.field("path"))
            .and_then(Json::as_str)
        {
            paths.push(single.to_owned());
        }
        for arr_key in ["requests", "paths"] {
            if let Some(arr) = parsed.field(arr_key).and_then(Json::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        paths.push(s.to_owned());
                    } else if let Some(s) = item
                        .field("rel_path")
                        .or_else(|| item.field("path"))
                        .and_then(Json::as_str)
                    {
                        paths.push(s.to_owned());
                    }
                }
            }
        }
    }

    if !ok && tool_name == "verify_probe" {
        let witness = extract_counterexample_witness(
            OracleKind::TestSuite,
            result_json.as_bytes(),
            b"",
            None,
            false,
        );
        let delta = format!(
            "[CONTRADICTS] {}: {}",
            witness.error_code, witness.minimal_message
        );
        let subject = paths
            .into_iter()
            .next()
            .unwrap_or_else(|| String::from(tool_name));
        let _ = bb.record_counterexample(subject, witness);
        let _ = bb.derive_fixpoint();
        return Some(delta);
    }

    if ok && !paths.is_empty() {
        let digest = sha256_bytes(result_json.as_bytes());
        if tool_name == "patch_apply" {
            let mut invalidated = 0u32;
            for path in &paths {
                let path_hash = sha256_bytes(path.as_bytes());
                let new_digest =
                    confined_file_digest(repos, arg_repo.as_deref(), path).unwrap_or(digest);
                invalidated = invalidated.saturating_add(
                    bb.invalidate_by_digest(1, path_hash, new_digest)
                        .unwrap_or(0),
                );
            }
            let _ = bb.derive_fixpoint();
            if invalidated > 0 {
                return Some(format!(
                    "[INVALIDATED] {invalidated} stale fact(s) invalidated for {}",
                    paths.join(", ")
                ));
            }
            return None;
        }
        if let Ok(res_json) = Json::parse(result_json) {
            if let Some(content) = res_json.field("content").and_then(Json::as_str)
                && let Some(path) = res_json
                    .field("rel_path")
                    .and_then(Json::as_str)
                    .or_else(|| paths.first().map(String::as_str))
            {
                let repo = res_json
                    .field("repo")
                    .and_then(Json::as_str)
                    .or(arg_repo.as_deref())
                    .unwrap_or("");
                let path_hash = sha256_bytes(path.as_bytes());
                let pre_image =
                    confined_file_digest(repos, (!repo.is_empty()).then_some(repo), path)
                        .unwrap_or_else(|| sha256_bytes(content.as_bytes()));
                let anchor = DigestAnchor {
                    repo_hash: 1,
                    path_hash,
                    pre_image,
                };
                let _ = bb.ingest_observed_code(path, content, anchor);
                if tool_name == "read_slice"
                    && let (Some(sl), Some(el), Some(tl)) = (
                        res_json
                            .field("start_line")
                            .and_then(Json::as_u64_lenient)
                            .and_then(|v| u32::try_from(v).ok()),
                        res_json
                            .field("end_line")
                            .and_then(Json::as_u64_lenient)
                            .and_then(|v| u32::try_from(v).ok()),
                        res_json
                            .field("total_lines")
                            .and_then(Json::as_u64_lenient)
                            .and_then(|v| u32::try_from(v).ok()),
                    )
                    && let Some(range) = ObservedLineRange::new(sl, el)
                {
                    let already_covered = bb
                        .record_read_coverage(path, anchor, range, tl)
                        .unwrap_or(false);
                    if dedup_enabled && already_covered {
                        let (covered, unread) = bb
                            .format_file_coverage(1, path_hash)
                            .unwrap_or_else(|| (format!("{sl}..={el}/{tl}"), String::from("none")));
                        *result_json =
                            build_dedup_stub_json(repo, path, sl, el, tl, &covered, &unread);
                    }
                }
            }
            if let Some(files) = res_json.field("files").and_then(Json::as_array) {
                let mut rebuilt_files = Vec::with_capacity(files.len());
                let mut any_deduped = false;
                for f in files {
                    if let (Some(path), Some(content)) = (
                        f.field("rel_path").and_then(Json::as_str),
                        f.field("content").and_then(Json::as_str),
                    ) {
                        let repo = f
                            .field("repo")
                            .and_then(Json::as_str)
                            .or(arg_repo.as_deref())
                            .unwrap_or("");
                        let path_hash = sha256_bytes(path.as_bytes());
                        let pre_image =
                            confined_file_digest(repos, (!repo.is_empty()).then_some(repo), path)
                                .unwrap_or_else(|| sha256_bytes(content.as_bytes()));
                        let anchor = DigestAnchor {
                            repo_hash: 1,
                            path_hash,
                            pre_image,
                        };
                        let _ = bb.ingest_observed_code(path, content, anchor);
                        if tool_name == "read_batch"
                            && let (Some(sl), Some(el), Some(tl)) = (
                                f.field("start_line")
                                    .and_then(Json::as_u64_lenient)
                                    .and_then(|v| u32::try_from(v).ok()),
                                f.field("end_line")
                                    .and_then(Json::as_u64_lenient)
                                    .and_then(|v| u32::try_from(v).ok()),
                                f.field("total_lines")
                                    .and_then(Json::as_u64_lenient)
                                    .and_then(|v| u32::try_from(v).ok()),
                            )
                            && let Some(range) = ObservedLineRange::new(sl, el)
                        {
                            let already_covered = bb
                                .record_read_coverage(path, anchor, range, tl)
                                .unwrap_or(false);
                            if dedup_enabled && already_covered {
                                any_deduped = true;
                                let (covered, unread) =
                                    bb.format_file_coverage(1, path_hash).unwrap_or_else(|| {
                                        (format!("{sl}..={el}/{tl}"), String::from("none"))
                                    });
                                rebuilt_files.push(build_dedup_stub_json(
                                    repo, path, sl, el, tl, &covered, &unread,
                                ));
                            } else if dedup_enabled {
                                let truncated = f
                                    .field("truncated")
                                    .and_then(Json::as_bool)
                                    .unwrap_or(false);
                                rebuilt_files.push(format_read_item_json(
                                    repo, path, sl, el, tl, truncated, content,
                                ));
                            }
                        } else if dedup_enabled {
                            let sl = f
                                .field("start_line")
                                .and_then(Json::as_u64_lenient)
                                .unwrap_or(1) as u32;
                            let el = f
                                .field("end_line")
                                .and_then(Json::as_u64_lenient)
                                .unwrap_or(0) as u32;
                            let tl = f
                                .field("total_lines")
                                .and_then(Json::as_u64_lenient)
                                .unwrap_or(0) as u32;
                            let truncated = f
                                .field("truncated")
                                .and_then(Json::as_bool)
                                .unwrap_or(false);
                            rebuilt_files.push(format_read_item_json(
                                repo, path, sl, el, tl, truncated, content,
                            ));
                        }
                    } else if dedup_enabled {
                        let err_msg = f
                            .field("error")
                            .and_then(Json::as_str)
                            .unwrap_or("read_batch item error");
                        rebuilt_files.push(json_error(err_msg));
                    }
                }
                if dedup_enabled && any_deduped {
                    *result_json =
                        format!("{{\"ok\":true,\"files\":[{}]}}", rebuilt_files.join(","));
                }
            }
            if let Some(matches) = res_json.field("matches").and_then(Json::as_array) {
                for m in matches {
                    if let (Some(path), Some(body)) = (
                        m.field("rel_path").and_then(Json::as_str),
                        m.field("body").and_then(Json::as_str),
                    ) {
                        let anchor = DigestAnchor {
                            repo_hash: 1,
                            path_hash: sha256_bytes(path.as_bytes()),
                            pre_image: sha256_bytes(body.as_bytes()),
                        };
                        let _ = bb.ingest_observed_code(path, body, anchor);
                    }
                }
            }
            if let Some(hits) = res_json.field("hits").and_then(Json::as_array) {
                for h in hits {
                    if let (Some(path), Some(snippet)) = (
                        h.field("path").and_then(Json::as_str),
                        h.field("snippet").and_then(Json::as_str),
                    ) {
                        let anchor = DigestAnchor {
                            repo_hash: 1,
                            path_hash: sha256_bytes(path.as_bytes()),
                            pre_image: digest,
                        };
                        let _ = bb.ingest_observed_code(path, snippet, anchor);
                    }
                }
            }
        }
        for path in paths {
            let path_hash = sha256_bytes(path.as_bytes());
            let anchor = DigestAnchor {
                repo_hash: 1,
                path_hash,
                pre_image: digest,
            };
            let _ = bb.ingest_observed(String::from(tool_name), RelationKind::Reads, path, anchor);
        }
        let _ = bb.derive_fixpoint();
    }
    None
}
