//! Class B workspace inspection tools: compact `u32` newline-offset slicing, batch reads,
//! and single-pass lexical code outlining (`O(B_file)` build, `O(B_slice)` extract).

use crate::{ConfinedFsPort, WorkspaceError, WorkspaceTools, read_confined_bytes};

/// Default maximum file bytes read by `read::slice`, `read::batch`, and `read::outline` (`16 MiB`).
pub const DEFAULT_READ_MAX_FILE_BYTES: usize = 16 * 1024 * 1024;

/// Default line cap for `read::slice` (`160` lines).
pub const DEFAULT_SLICE_MAX_LINES: usize = 160;
/// Default byte cap for `read::slice` (`16 KiB`).
pub const DEFAULT_SLICE_MAX_BYTES: usize = 16 * 1024;
/// Default per-file line cap for `read::batch` (`120` lines).
pub const DEFAULT_BATCH_PER_FILE_MAX_LINES: usize = 120;
/// Default per-file byte cap for `read::batch` (`6 KiB`).
pub const DEFAULT_BATCH_PER_FILE_MAX_BYTES: usize = 6 * 1024;
/// Default total byte cap for `read::batch` (`16 KiB`).
pub const DEFAULT_BATCH_TOTAL_MAX_BYTES: usize = 16 * 1024;

/// Compact `u32` line-start byte-offset index for `O(B_slice)` slice extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineIndex {
    /// Byte offset of each 1-based line start (`offsets.len() == total_lines`).
    offsets: Vec<u32>,
    total_bytes: usize,
}

impl LineIndex {
    /// Builds a `u32` line-start index in a single pass (`O(B_file)` time and `O(L_lines)` space).
    pub fn build(bytes: &[u8]) -> Result<Self, WorkspaceError> {
        let _total_u32 = u32::try_from(bytes.len()).map_err(|_| {
            WorkspaceError::InvalidArgument(String::from("file exceeds 4 GiB u32 line index limit"))
        })?;
        if bytes.is_empty() {
            return Ok(Self {
                offsets: Vec::new(),
                total_bytes: 0,
            });
        }
        let mut offsets = Vec::with_capacity(1 + bytes.len() / 40);
        offsets.push(0);
        for (idx, &b) in bytes.iter().enumerate() {
            if b == b'\n' && idx + 1 < bytes.len() {
                offsets.push((idx + 1) as u32);
            }
        }
        Ok(Self {
            offsets,
            total_bytes: bytes.len(),
        })
    }

    /// Number of lines indexed (`O(1)`).
    #[must_use]
    pub fn total_lines(&self) -> usize {
        self.offsets.len()
    }

    /// Extracts 1-based inclusive `[start_line, end_line]` clamped by `max_lines` and `max_bytes`
    /// (`O(B_slice)` time and space).
    #[must_use]
    pub fn extract(
        &self,
        text: &str,
        start_line: usize,
        end_line: usize,
        max_lines: usize,
        max_bytes: usize,
    ) -> SliceWindow {
        let total_lines = self.offsets.len();
        if total_lines == 0 {
            return SliceWindow {
                start_line: 1,
                end_line: 0,
                total_lines: 0,
                truncated: false,
                content: String::new(),
            };
        }

        let clamped_start = start_line.max(1).min(total_lines);
        let max_end = clamped_start.saturating_add(max_lines.saturating_sub(1));
        let requested_end = end_line.max(clamped_start);
        let clamped_end = requested_end.min(max_end).min(total_lines);

        let mut truncated = requested_end > clamped_end || end_line > total_lines;
        let mut content = String::with_capacity(max_bytes.min(4096));
        let mut last_line = clamped_start.saturating_sub(1);

        for line_no in clamped_start..=clamped_end {
            let start_off = self.offsets[line_no - 1] as usize;
            let next_off = if line_no < total_lines {
                self.offsets[line_no] as usize
            } else {
                self.total_bytes
            };
            let raw = &text[start_off..next_off];
            let clean = raw.trim_end_matches(['\r', '\n']);
            let formatted = format!("{line_no}: {clean}\n");
            if content.len().saturating_add(formatted.len()) > max_bytes {
                truncated = true;
                break;
            }
            content.push_str(&formatted);
            last_line = line_no;
        }

        SliceWindow {
            start_line: clamped_start,
            end_line: last_line,
            total_lines,
            truncated,
            content,
        }
    }
}

/// Extracted numbered-line window returned by [`slice()`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceWindow {
    pub start_line: usize,
    pub end_line: usize,
    pub total_lines: usize,
    pub truncated: bool,
    pub content: String,
}

/// Result for a single file read via [`slice()`] or [`batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadSliceResult {
    pub path: String,
    pub window: SliceWindow,
}

/// Request entry for [`batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchReadRequest {
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
}

/// Kind of top-level lexical declaration extracted by [`outline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutlineKind {
    Fn,
    Struct,
    Enum,
    Trait,
    Impl,
    Mod,
}

impl OutlineKind {
    /// Canonical lowercase label (`O(1)`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fn => "fn",
            Self::Struct => "struct",
            Self::Enum => "enum",
            Self::Trait => "trait",
            Self::Impl => "impl",
            Self::Mod => "mod",
        }
    }
}

/// Top-level declaration span extracted by [`outline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutlineItem {
    pub name: String,
    pub kind: OutlineKind,
    pub start_line: usize,
    pub end_line: usize,
}

/// Extracted declaration body plus preceding doc/attribute lines returned by [`read_symbol`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolSliceResult {
    pub path: String,
    pub name: String,
    pub kind: OutlineKind,
    pub decl_start_line: usize,
    pub decl_end_line: usize,
    pub window: SliceWindow,
}

/// Extracts numbered implementation bodies for declarations matching `symbol` (`O(B_file)` or `O(B_scanned)`).
pub fn read_symbol<F: ConfinedFsPort>(
    tools: &WorkspaceTools<F>,
    symbol: &str,
    kind_filter: Option<&str>,
    rel_path: Option<&str>,
    subpath: Option<&str>,
    max_matches: usize,
) -> Result<Vec<SymbolSliceResult>, WorkspaceError> {
    let needle = symbol.trim();
    if needle.is_empty() {
        return Err(WorkspaceError::InvalidArgument(String::from(
            "`symbol` must be non-empty",
        )));
    }
    let kind_target = match kind_filter.map(str::trim).filter(|k| !k.is_empty()) {
        Some("fn") => Some(OutlineKind::Fn),
        Some("struct") => Some(OutlineKind::Struct),
        Some("enum") => Some(OutlineKind::Enum),
        Some("trait") => Some(OutlineKind::Trait),
        Some("impl") => Some(OutlineKind::Impl),
        Some("mod") => Some(OutlineKind::Mod),
        Some(other) => {
            return Err(WorkspaceError::InvalidArgument(format!(
                "unsupported `kind` filter `{other}`; expected fn, struct, enum, trait, impl, or mod"
            )));
        }
        None => None,
    };

    let cap_matches = max_matches.clamp(1, 4);
    let candidates: Vec<String> = match rel_path.map(str::trim).filter(|p| !p.is_empty()) {
        Some(p) => vec![p.to_owned()],
        None => crate::search::files(
            tools,
            "**/*",
            &crate::search::SearchOptions {
                subpath: subpath
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(".")
                    .to_owned(),
                max_hits: 512,
                max_file_bytes: DEFAULT_SLICE_MAX_BYTES * 64,
                respect_gitignore: true,
            },
        )?
        .into_iter()
        .filter(|p| {
            p.ends_with(".rs")
                || p.ends_with(".c")
                || p.ends_with(".h")
                || p.ends_with(".py")
                || p.ends_with(".ts")
                || p.ends_with(".js")
        })
        .collect(),
    };

    let mut remaining_bytes = DEFAULT_SLICE_MAX_BYTES;
    let mut matches = Vec::new();
    for path in candidates {
        if matches.len() >= cap_matches || remaining_bytes < 64 {
            break;
        }
        let Ok(bytes) = read_confined_bytes(tools.fs(), &path, DEFAULT_READ_MAX_FILE_BYTES) else {
            continue;
        };
        if bytes.iter().take(8192).any(|&b| b == 0) {
            continue;
        }
        let Ok(text) = core::str::from_utf8(&bytes) else {
            continue;
        };
        let items = outline_source(text);
        let matching_items: Vec<&OutlineItem> = items
            .iter()
            .filter(|item| {
                kind_target.is_none_or(|k| item.kind == k) && symbol_matches(&item.name, needle)
            })
            .collect();
        if matching_items.is_empty() {
            continue;
        }
        let index = LineIndex::build(&bytes)?;
        let lines_vec: Vec<&str> = text.lines().collect();
        for item in matching_items {
            if matches.len() >= cap_matches || remaining_bytes < 64 {
                break;
            }
            let start_with_attrs = expand_doc_and_attr_start(&lines_vec, item.start_line);
            let window = index.extract(
                text,
                start_with_attrs,
                item.end_line,
                DEFAULT_SLICE_MAX_LINES,
                remaining_bytes,
            );
            remaining_bytes = remaining_bytes.saturating_sub(window.content.len());
            matches.push(SymbolSliceResult {
                path: path.clone(),
                name: item.name.clone(),
                kind: item.kind,
                decl_start_line: item.start_line,
                decl_end_line: item.end_line,
                window,
            });
        }
    }
    Ok(matches)
}

fn symbol_matches(decl_name: &str, needle: &str) -> bool {
    if decl_name == needle {
        return true;
    }
    if decl_name
        .rsplit("::")
        .next()
        .is_some_and(|tail| tail == needle)
    {
        return true;
    }
    decl_name
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != ':')
        .any(|tok| tok == needle || tok.rsplit("::").next() == Some(needle))
}

fn expand_doc_and_attr_start(lines: &[&str], decl_start_line: usize) -> usize {
    let mut cur = decl_start_line;
    while cur > 1 {
        let prev = lines.get(cur - 2).copied().unwrap_or("").trim_start();
        if prev.starts_with("///") || prev.starts_with("//!") || prev.starts_with("#[") {
            cur -= 1;
        } else {
            break;
        }
    }
    cur
}

/// Reads and formats a bounded 1-based line slice from `rel_path` (`O(B_file)` index, `O(B_slice)` extract).
pub fn slice<F: ConfinedFsPort>(
    tools: &WorkspaceTools<F>,
    rel_path: &str,
    start_line: usize,
    end_line: usize,
    max_lines: usize,
    max_bytes: usize,
) -> Result<ReadSliceResult, WorkspaceError> {
    let bytes = read_confined_bytes(tools.fs(), rel_path, DEFAULT_READ_MAX_FILE_BYTES)?;
    if bytes.iter().take(8192).any(|&b| b == 0) {
        return Err(WorkspaceError::BinaryFile {
            path: rel_path.to_owned(),
        });
    }
    let text = core::str::from_utf8(&bytes).map_err(|_| WorkspaceError::InvalidUtf8 {
        path: rel_path.to_owned(),
    })?;
    let index = LineIndex::build(&bytes)?;
    let window = index.extract(text, start_line, end_line, max_lines, max_bytes);
    Ok(ReadSliceResult {
        path: rel_path.to_owned(),
        window,
    })
}

/// Reads up to `requests.len()` slices sequentially while enforcing per-file and total byte caps (`O(sum B_file)`).
pub fn batch<F: ConfinedFsPort>(
    tools: &WorkspaceTools<F>,
    requests: &[BatchReadRequest],
    per_file_max_lines: usize,
    per_file_max_bytes: usize,
    total_max_bytes: usize,
) -> Vec<Result<ReadSliceResult, WorkspaceError>> {
    let mut remaining_total = total_max_bytes;
    let mut results = Vec::with_capacity(requests.len());
    for req in requests {
        let cap = per_file_max_bytes.min(remaining_total);
        let res = slice(
            tools,
            &req.path,
            req.start_line,
            req.end_line,
            per_file_max_lines,
            cap,
        );
        if let Ok(ref ok) = res {
            remaining_total = remaining_total.saturating_sub(ok.window.content.len());
        }
        results.push(res);
    }
    results
}

/// Reads `rel_path` via `ConfinedFsPort` and runs single-pass lexical [`outline_source`] (`O(B_file)`).
pub fn outline<F: ConfinedFsPort>(
    tools: &WorkspaceTools<F>,
    rel_path: &str,
) -> Result<Vec<OutlineItem>, WorkspaceError> {
    let bytes = read_confined_bytes(tools.fs(), rel_path, DEFAULT_READ_MAX_FILE_BYTES)?;
    if bytes.iter().take(8192).any(|&b| b == 0) {
        return Err(WorkspaceError::BinaryFile {
            path: rel_path.to_owned(),
        });
    }
    let text = core::str::from_utf8(&bytes).map_err(|_| WorkspaceError::InvalidUtf8 {
        path: rel_path.to_owned(),
    })?;
    Ok(outline_source(text))
}

#[derive(Debug, Clone)]
struct PendingDecl {
    kind: OutlineKind,
    start_line: usize,
    name_tokens: Vec<String>,
    capture_name: bool,
    angle_depth: usize,
    paren_depth: usize,
    body_brace_depth: Option<usize>,
}

/// Single-pass comment, string, char/lifetime, and raw-string-aware lexical outline extractor
/// (`O(B_file)` worst-case time, `O(K_items + D_depth)` space).
#[must_use]
pub fn outline_source(src: &str) -> Vec<OutlineItem> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut brace_depth = 0usize;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut pending: Option<PendingDecl> = None;
    let mut last_top_ident: Option<(String, usize)> = None;
    let mut c_fn_candidate: Option<(String, usize)> = None;
    let mut items = Vec::new();
    let mut prev_was_ident_char = false;

    while i < len {
        let b = bytes[i];

        // 1. Line comments `// ...`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            prev_was_ident_char = false;
            continue;
        }

        // 2. Nested block comments `/* ... */`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < len && depth > 0 {
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                } else if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            prev_was_ident_char = false;
            continue;
        }

        // 3. Raw strings: r"...", r#"..."#, br#"..."#, cr#"..."#
        if !prev_was_ident_char
            && let Some((prefix_len, hashes)) = detect_raw_string_start(bytes, i)
        {
            i += prefix_len;
            while i < len {
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                    continue;
                }
                if bytes[i] == b'"' {
                    let mut matched = 0usize;
                    while matched < hashes
                        && i + 1 + matched < len
                        && bytes[i + 1 + matched] == b'#'
                    {
                        matched += 1;
                    }
                    if matched == hashes {
                        i += 1 + hashes;
                        break;
                    }
                }
                i += 1;
            }
            prev_was_ident_char = false;
            continue;
        }

        // 4. Byte / C string prefix `b"..."` / `c"..."` or normal string `"..."`
        if (!prev_was_ident_char && (b == b'b' || b == b'c') && i + 1 < len && bytes[i + 1] == b'"')
            || b == b'"'
        {
            if b != b'"' {
                i += 2;
            } else {
                i += 1;
            }
            while i < len {
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                } else if bytes[i] == b'\\' && i + 1 < len {
                    if bytes[i + 1] == b'\n' {
                        line += 1;
                    }
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            prev_was_ident_char = false;
            continue;
        }

        // 5. Char literal `'a'` / `'\''` vs lifetime `'a`
        if b == b'\''
            && let Some(char_lit_len) = detect_char_literal_len(bytes, i)
        {
            i += char_lit_len;
            prev_was_ident_char = false;
            continue;
        }

        // 6. Newlines
        if b == b'\n' {
            line += 1;
            i += 1;
            prev_was_ident_char = false;
            continue;
        }

        // 7. Whitespace
        if b.is_ascii_whitespace() {
            i += 1;
            prev_was_ident_char = false;
            continue;
        }

        // 8. Delimiters & braces
        match b {
            b'#' => {
                // Rust attributes `#[...]` / `#![...]` continue normally;
                // C/C++ preprocessor directives (`#include`, `#define`, etc.) skip to EOL.
                if i + 1 < len && (bytes[i + 1] == b'[' || bytes[i + 1] == b'!') {
                    i += 1;
                } else {
                    i += 1;
                    while i < len && bytes[i] != b'\n' {
                        if bytes[i] == b'\\' && i + 1 < len && bytes[i + 1] == b'\n' {
                            line += 1;
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                    last_top_ident = None;
                    c_fn_candidate = None;
                }
                prev_was_ident_char = false;
                continue;
            }
            b'[' => {
                bracket_depth += 1;
                i += 1;
                prev_was_ident_char = false;
                continue;
            }
            b']' => {
                bracket_depth = bracket_depth.saturating_sub(1);
                i += 1;
                prev_was_ident_char = false;
                continue;
            }
            b'(' => {
                if brace_depth == 0
                    && paren_depth == 0
                    && bracket_depth == 0
                    && pending.is_none()
                    && c_fn_candidate.is_none()
                    && let Some((ref name, start_line)) = last_top_ident
                    && !matches!(
                        name.as_str(),
                        "if" | "while"
                            | "for"
                            | "switch"
                            | "return"
                            | "sizeof"
                            | "extern"
                            | "typedef"
                            | "struct"
                            | "enum"
                            | "union"
                            | "macro_rules"
                    )
                {
                    c_fn_candidate = Some((name.clone(), start_line));
                }
                paren_depth += 1;
                if let Some(ref mut decl) = pending
                    && decl.body_brace_depth.is_none()
                {
                    decl.paren_depth += 1;
                    if decl.kind != OutlineKind::Impl {
                        decl.capture_name = false;
                    }
                }
                i += 1;
                prev_was_ident_char = false;
                continue;
            }
            b')' => {
                paren_depth = paren_depth.saturating_sub(1);
                if let Some(ref mut decl) = pending
                    && decl.body_brace_depth.is_none()
                {
                    decl.paren_depth = decl.paren_depth.saturating_sub(1);
                }
                i += 1;
                prev_was_ident_char = false;
                continue;
            }
            b'<' => {
                if let Some(ref mut decl) = pending
                    && decl.body_brace_depth.is_none()
                    && decl.paren_depth == 0
                {
                    decl.angle_depth += 1;
                }
                i += 1;
                prev_was_ident_char = false;
                continue;
            }
            b'>' => {
                if let Some(ref mut decl) = pending
                    && decl.body_brace_depth.is_none()
                    && decl.paren_depth == 0
                {
                    decl.angle_depth = decl.angle_depth.saturating_sub(1);
                }
                i += 1;
                prev_was_ident_char = false;
                continue;
            }
            b'{' => {
                if pending.is_none()
                    && brace_depth == 0
                    && paren_depth == 0
                    && bracket_depth == 0
                    && let Some((name, start_line)) = c_fn_candidate.take()
                {
                    pending = Some(PendingDecl {
                        kind: OutlineKind::Fn,
                        start_line,
                        name_tokens: vec![name],
                        capture_name: false,
                        angle_depth: 0,
                        paren_depth: 0,
                        body_brace_depth: Some(0),
                    });
                    last_top_ident = None;
                } else if let Some(ref mut decl) = pending
                    && decl.body_brace_depth.is_none()
                    && brace_depth == 0
                {
                    decl.body_brace_depth = Some(brace_depth);
                    decl.capture_name = false;
                }
                brace_depth += 1;
                i += 1;
                prev_was_ident_char = false;
                continue;
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                if let Some(decl) = pending.as_ref()
                    && decl.body_brace_depth == Some(brace_depth)
                {
                    let finished = pending.take().unwrap();
                    items.push(finalize_decl(finished, line));
                }
                i += 1;
                prev_was_ident_char = false;
                continue;
            }
            b';' => {
                if let Some(decl) = pending.as_ref()
                    && decl.body_brace_depth.is_none()
                    && brace_depth == 0
                {
                    let finished = pending.take().unwrap();
                    items.push(finalize_decl(finished, line));
                }
                if brace_depth == 0 {
                    last_top_ident = None;
                    c_fn_candidate = None;
                }
                i += 1;
                prev_was_ident_char = false;
                continue;
            }
            b'=' => {
                if brace_depth == 0 && paren_depth == 0 {
                    c_fn_candidate = None;
                }
                i += 1;
                prev_was_ident_char = false;
                continue;
            }
            _ => {}
        }

        // 9. Identifiers / keywords
        if is_ident_start(b) {
            let start = i;
            i += 1;
            while i < len && is_ident_continue(bytes[i]) {
                i += 1;
            }
            let ident = &src[start..i];
            prev_was_ident_char = true;

            if brace_depth == 0 && paren_depth == 0 && bracket_depth == 0 {
                if let Some(ref mut decl) = pending {
                    if decl.body_brace_depth.is_none()
                        && decl.capture_name
                        && decl.angle_depth == 0
                        && decl.paren_depth == 0
                    {
                        if decl.kind == OutlineKind::Impl {
                            if ident == "where" {
                                decl.capture_name = false;
                            } else {
                                decl.name_tokens.push(ident.to_owned());
                            }
                        } else if !matches!(ident, "where") {
                            decl.name_tokens.push(ident.to_owned());
                            decl.capture_name = false;
                        }
                    }
                    continue;
                }

                if let Some(kind) = keyword_to_kind(ident) {
                    last_top_ident = None;
                    c_fn_candidate = None;
                    pending = Some(PendingDecl {
                        kind,
                        start_line: line,
                        name_tokens: Vec::new(),
                        capture_name: true,
                        angle_depth: 0,
                        paren_depth: 0,
                        body_brace_depth: None,
                    });
                } else {
                    last_top_ident = Some((ident.to_owned(), line));
                }
            }
            continue;
        }

        // Capture `::` inside `impl` headers for readable names like `impl fmt::Display for Foo`.
        if b == b':'
            && i + 1 < len
            && bytes[i + 1] == b':'
            && let Some(ref mut decl) = pending
            && decl.body_brace_depth.is_none()
            && decl.kind == OutlineKind::Impl
            && decl.capture_name
            && decl.angle_depth == 0
            && !decl.name_tokens.is_empty()
        {
            if let Some(last) = decl.name_tokens.last_mut() {
                last.push_str("::");
            }
            i += 2;
            prev_was_ident_char = false;
            continue;
        }

        i += 1;
        prev_was_ident_char = false;
    }

    if let Some(unclosed) = pending {
        items.push(finalize_decl(unclosed, line));
    }
    items
}

fn finalize_decl(decl: PendingDecl, end_line: usize) -> OutlineItem {
    let mut name = String::new();
    for tok in decl.name_tokens {
        if !name.is_empty() && !name.ends_with("::") {
            name.push(' ');
        }
        name.push_str(&tok);
    }
    if name.is_empty() {
        name.push_str("<anonymous>");
    }
    OutlineItem {
        name,
        kind: decl.kind,
        start_line: decl.start_line,
        end_line: end_line.max(decl.start_line),
    }
}

fn keyword_to_kind(ident: &str) -> Option<OutlineKind> {
    match ident {
        "fn" => Some(OutlineKind::Fn),
        "struct" => Some(OutlineKind::Struct),
        "enum" => Some(OutlineKind::Enum),
        "trait" => Some(OutlineKind::Trait),
        "impl" => Some(OutlineKind::Impl),
        "mod" => Some(OutlineKind::Mod),
        _ => None,
    }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn detect_raw_string_start(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    let mut idx = i;
    if idx >= bytes.len() {
        return None;
    }
    if (bytes[idx] == b'b' || bytes[idx] == b'c') && idx + 1 < bytes.len() && bytes[idx + 1] == b'r'
    {
        idx += 2;
    } else if bytes[idx] == b'r' {
        idx += 1;
    } else {
        return None;
    }
    let mut hashes = 0usize;
    while idx < bytes.len() && bytes[idx] == b'#' {
        hashes += 1;
        idx += 1;
    }
    if idx < bytes.len() && bytes[idx] == b'"' {
        Some((idx + 1 - i, hashes))
    } else {
        None
    }
}

fn detect_char_literal_len(bytes: &[u8], start: usize) -> Option<usize> {
    if start + 2 >= bytes.len() {
        return None;
    }
    if bytes[start + 1] == b'\\' {
        let mut j = start + 2;
        if j >= bytes.len() || bytes[j] == b'\n' {
            return None;
        }
        j += 1;
        while j < bytes.len() && j - start <= 12 {
            if bytes[j] == b'\n' {
                return None;
            }
            if bytes[j] == b'\'' {
                return Some(j + 1 - start);
            }
            j += 1;
        }
        return None;
    }
    // Single UTF-8 scalar followed by closing `'`.
    let rest = core::str::from_utf8(&bytes[start + 1..]).ok()?;
    let ch = rest.chars().next()?;
    if ch == '\n' || ch == '\'' {
        return None;
    }
    let end = start + 1 + ch.len_utf8();
    (end < bytes.len() && bytes[end] == b'\'').then_some(end + 1 - start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FakeConfinedFs;

    #[test]
    fn line_index_slice_and_batch_respect_bounds_and_caps() {
        let mut fake = FakeConfinedFs::new();
        fake.insert_file("src/a.rs", b"line1\nline2\nline3\nline4\n".to_vec());
        fake.insert_file("src/b.rs", b"alpha\nbeta\ngamma\n".to_vec());
        let tools = WorkspaceTools::new(fake);

        let r = slice(&tools, "src/a.rs", 2, 3, 10, 1024).unwrap();
        assert_eq!(r.window.total_lines, 4);
        assert_eq!(r.window.start_line, 2);
        assert_eq!(r.window.end_line, 3);
        assert!(!r.window.truncated);
        assert_eq!(r.window.content, "2: line2\n3: line3\n");

        let batch_res = batch(
            &tools,
            &[
                BatchReadRequest {
                    path: String::from("src/a.rs"),
                    start_line: 1,
                    end_line: 2,
                },
                BatchReadRequest {
                    path: String::from("src/b.rs"),
                    start_line: 2,
                    end_line: 3,
                },
            ],
            120,
            6 * 1024,
            16 * 1024,
        );
        assert_eq!(batch_res.len(), 2);
        assert_eq!(
            batch_res[0].as_ref().unwrap().window.content,
            "1: line1\n2: line2\n"
        );
        assert_eq!(
            batch_res[1].as_ref().unwrap().window.content,
            "2: beta\n3: gamma\n"
        );
    }

    #[test]
    fn outline_ignores_comments_strings_raw_strings_and_lifetimes() {
        let src = r##"// fn fake_in_line_comment() {}
/* nested /* fn fake_in_block() {} */ struct StillComment {} */
pub mod inner {
    pub fn nested() {}
}

pub struct Widget<'a> {
    label: &'a str,
}

impl<'a> Widget<'a> {
    pub fn method(&self) -> &'static str {
        let s = "fn fake_in_string() {}";
        let raw = r#"
            enum FakeInRaw {}
            struct AlsoFake { x: i32 }
        "#;
        let ch = '}';
        let esc = '\'';
        let _ = (s, raw, ch, esc);
        "ok"
    }
}

pub trait Runner {
    fn run(&mut self);
}

pub enum Mode {
    Fast,
    Safe,
}

pub async fn execute(x: u32) -> u32 {
    x + 1
}
"##;
        let items = outline_source(src);
        assert_eq!(
            items,
            vec![
                OutlineItem {
                    name: String::from("inner"),
                    kind: OutlineKind::Mod,
                    start_line: 3,
                    end_line: 5,
                },
                OutlineItem {
                    name: String::from("Widget"),
                    kind: OutlineKind::Struct,
                    start_line: 7,
                    end_line: 9,
                },
                OutlineItem {
                    name: String::from("Widget"),
                    kind: OutlineKind::Impl,
                    start_line: 11,
                    end_line: 23,
                },
                OutlineItem {
                    name: String::from("Runner"),
                    kind: OutlineKind::Trait,
                    start_line: 25,
                    end_line: 27,
                },
                OutlineItem {
                    name: String::from("Mode"),
                    kind: OutlineKind::Enum,
                    start_line: 29,
                    end_line: 32,
                },
                OutlineItem {
                    name: String::from("execute"),
                    kind: OutlineKind::Fn,
                    start_line: 34,
                    end_line: 36,
                },
            ]
        );
    }

    #[test]
    fn read_symbol_extracts_doc_comments_and_declaration_body() {
        let mut fs = crate::fs_port::FakeConfinedFs::new();
        fs.insert_file(
            "src/lib.rs",
            b"/// Doc line.\n#[must_use]\npub fn alpha(x: u32) -> u32 {\n    x + 1\n}\n\npub struct Beta {\n    pub n: u32,\n}\n",
        );

        let tools = WorkspaceTools::new(fs);
        let syms = read_symbol(&tools, "alpha", Some("fn"), None, Some("src"), 2).expect("sym");
        assert_eq!(syms.len(), 1);
        assert_eq!(syms[0].path, "src/lib.rs");
        assert_eq!(syms[0].decl_start_line, 3);
        assert_eq!(syms[0].decl_end_line, 5);
        assert!(syms[0].window.content.contains("1: /// Doc line."));
        assert!(syms[0].window.content.contains("x + 1"));
    }

    #[test]
    fn outline_and_read_symbol_extract_c_function_definitions() {
        let mut fs = crate::fs_port::FakeConfinedFs::new();
        fs.insert_file(
            "src/wal.c",
            b"#include \"wal.h\"\n#define CAP 256\n\nint proto_only(int x);\n\nstatic uint32_t helper_crc(uint32_t x) {\n    return x ^ 1u;\n}\n\nint wal_ring_append(void *r, int len) {\n    if (!r) { return -1; }\n    return len;\n}\n",
        );

        let tools = WorkspaceTools::new(fs);
        let items = outline(&tools, "src/wal.c").expect("outline");
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].name, "helper_crc");
        assert_eq!(items[0].kind, OutlineKind::Fn);
        assert_eq!(items[0].start_line, 6);
        assert_eq!(items[0].end_line, 8);
        assert_eq!(items[1].name, "wal_ring_append");
        assert_eq!(items[1].start_line, 10);
        assert_eq!(items[1].end_line, 13);

        let syms = read_symbol(
            &tools,
            "wal_ring_append",
            Some("fn"),
            Some("src/wal.c"),
            None,
            1,
        )
        .expect("c sym");
        assert_eq!(syms.len(), 1);
        assert!(syms[0].window.content.contains("if (!r) { return -1; }"));
    }
}
