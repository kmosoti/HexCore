//! Class C workspace search tools: `.gitignore`-pruned confined tree walks skipping
//! NUL-byte binaries, multi-pattern Aho-Corasick DFA literal search (`O(B_scanned + M)`),
//! bounded-state (`S <= 256`) Thompson PikeVM regex search (`O(B_scanned * S)`), and
//! linear glob matching over dentries (`O(E * P)`).

use std::collections::VecDeque;

use crate::{
    ConfinedEntryKind, ConfinedFsPort, WorkspaceError, WorkspaceTools, read_confined_bytes,
};

/// Hard NFA state ceiling for [`PikeVmRegex`] (`S <= 256`).
pub const MAX_REGEX_STATES: usize = 256;
/// Hard DFA state ceiling for [`AhoCorasickDfa`] (`<= 4096` states = `<= 4 MiB`).
pub const MAX_AC_STATES: usize = 4096;
/// Number of leading bytes inspected to classify binary files via NUL-byte detection (`8 KiB`).
pub const BINARY_PROBE_BYTES: usize = 8192;
/// Default maximum file size scanned per file (`1 MiB`).
pub const DEFAULT_MAX_FILE_BYTES: usize = 1024 * 1024;
/// Default maximum search hits returned.
pub const DEFAULT_MAX_HITS: usize = 100;

/// Single line hit emitted by [`literals`] and [`regex`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchHit {
    pub path: String,
    pub line: usize,
    pub snippet: String,
}

/// Options shared across [`literals`], [`regex`], and [`files`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchOptions {
    pub subpath: String,
    pub max_hits: usize,
    pub max_file_bytes: usize,
    pub respect_gitignore: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            subpath: String::from("."),
            max_hits: DEFAULT_MAX_HITS,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            respect_gitignore: true,
        }
    }
}

/// Multi-pattern Aho-Corasick DFA (`O(M)` build, `O(B_scanned)` scan).
#[derive(Debug, Clone)]
pub struct AhoCorasickDfa {
    transitions: Vec<[u32; 256]>,
    outputs: Vec<bool>,
    case_insensitive: bool,
}

impl AhoCorasickDfa {
    /// Builds a byte-level Aho-Corasick DFA for `patterns` (`O(M * alphabet)`).
    pub fn compile(patterns: &[&str], case_insensitive: bool) -> Result<Self, WorkspaceError> {
        if patterns.is_empty() || patterns.iter().all(|p| p.is_empty()) {
            return Err(WorkspaceError::InvalidArgument(String::from(
                "at least one non-empty literal pattern is required",
            )));
        }

        let mut trie: Vec<[u32; 256]> = vec![[u32::MAX; 256]];
        let mut fail: Vec<u32> = vec![0];
        let mut outputs: Vec<bool> = vec![false];

        for &pat in patterns {
            if pat.is_empty() {
                continue;
            }
            let mut state = 0usize;
            for &raw_b in pat.as_bytes() {
                let b = if case_insensitive {
                    raw_b.to_ascii_lowercase()
                } else {
                    raw_b
                };
                if trie[state][usize::from(b)] == u32::MAX {
                    if trie.len() >= MAX_AC_STATES {
                        return Err(WorkspaceError::InvalidArgument(format!(
                            "literal pattern set exceeds {MAX_AC_STATES} DFA states"
                        )));
                    }
                    let next_id = trie.len() as u32;
                    trie.push([u32::MAX; 256]);
                    fail.push(0);
                    outputs.push(false);
                    trie[state][usize::from(b)] = next_id;
                }
                state = trie[state][usize::from(b)] as usize;
            }
            outputs[state] = true;
        }

        // BFS to build failure links and complete dense DFA transitions (`O(states * 256)`).
        let mut queue = VecDeque::new();
        for slot in &mut trie[0] {
            if *slot == u32::MAX {
                *slot = 0;
            } else {
                let next = *slot;
                fail[next as usize] = 0;
                queue.push_back(next as usize);
            }
        }

        while let Some(s) = queue.pop_front() {
            let f = fail[s] as usize;
            outputs[s] |= outputs[f];
            for b in 0..256 {
                let child = trie[s][b];
                if child != u32::MAX {
                    fail[child as usize] = trie[f][b];
                    queue.push_back(child as usize);
                } else {
                    trie[s][b] = trie[f][b];
                }
            }
        }

        Ok(Self {
            transitions: trie,
            outputs,
            case_insensitive,
        })
    }

    /// Returns `true` iff any compiled literal appears in `haystack` (`O(B_haystack)`).
    #[must_use]
    pub fn is_match(&self, haystack: &[u8]) -> bool {
        let mut state = 0usize;
        if self.outputs[0] {
            return true;
        }
        for &raw_b in haystack {
            let b = if self.case_insensitive {
                raw_b.to_ascii_lowercase()
            } else {
                raw_b
            };
            state = self.transitions[state][usize::from(b)] as usize;
            if self.outputs[state] {
                return true;
            }
        }
        false
    }
}

#[derive(Debug, Clone)]
enum RegexInst {
    Byte(u8, usize),
    AnyNonNewline(usize),
    Class {
        table: [u64; 4],
        negated: bool,
        next: usize,
    },
    AnchorStart(usize),
    AnchorEnd(usize),
    Split(usize, usize),
    Match,
}

/// Zero-backtracking bounded-state (`S <= 256`) Thompson PikeVM regex engine.
///
/// Compiles regular expressions to at most [`MAX_REGEX_STATES`] NFA instructions and executes
/// in `O(B_scanned * S)` worst-case time with zero backtracking and zero heap allocations
/// during scanning.
#[derive(Debug, Clone)]
pub struct PikeVmRegex {
    insts: Vec<RegexInst>,
    start: usize,
}

impl PikeVmRegex {
    /// Compiles `pattern`, rejecting expressions exceeding [`MAX_REGEX_STATES`] states.
    pub fn compile(pattern: &str) -> Result<Self, WorkspaceError> {
        if pattern.is_empty() {
            return Err(WorkspaceError::RegexCompileError(String::from(
                "regex pattern must not be empty",
            )));
        }
        let mut parser = RegexParser::new(pattern);
        let ast = parser.parse_alt()?;
        if !parser.is_eof() {
            return Err(WorkspaceError::RegexCompileError(format!(
                "unexpected trailing token at byte {}",
                parser.pos
            )));
        }

        let mut compiler = RegexCompiler { insts: Vec::new() };
        let frag = compiler.compile_ast(&ast)?;
        let match_id = compiler.push_inst(RegexInst::Match)?;
        compiler.patch(frag.exits, match_id);

        Ok(Self {
            insts: compiler.insts,
            start: frag.start,
        })
    }

    /// Number of compiled NFA states (`<= 256`).
    #[must_use]
    pub fn state_count(&self) -> usize {
        self.insts.len()
    }

    /// Executes single-pass Thompson PikeVM across `line` (`O(line.len() * S)` worst-case).
    #[must_use]
    pub fn is_match_line(&self, line: &[u8]) -> bool {
        let mut curr = [0u16; MAX_REGEX_STATES];
        let mut curr_len = 0usize;
        let mut next = [0u16; MAX_REGEX_STATES];
        let mut next_len;
        let mut seen = [0u32; MAX_REGEX_STATES];
        let mut epoch = 1u32;

        for pos in 0..=line.len() {
            epoch = epoch.wrapping_add(1);
            if epoch == 0 {
                seen.fill(0);
                epoch = 1;
            }
            // Start a fresh unanchored thread at `pos`, plus advance existing active threads.
            self.add_thread(
                self.start,
                pos,
                line.len(),
                &mut curr,
                &mut curr_len,
                &mut seen,
                epoch,
            );

            for idx in 0..curr_len {
                if matches!(self.insts[curr[idx] as usize], RegexInst::Match) {
                    return true;
                }
            }

            if pos == line.len() {
                break;
            }

            let byte = line[pos];
            next_len = 0;
            let next_epoch = epoch.wrapping_add(1);
            epoch = if next_epoch == 0 {
                seen.fill(0);
                1
            } else {
                next_epoch
            };

            for &raw_st in curr.iter().take(curr_len) {
                let st = raw_st as usize;
                match self.insts[st] {
                    RegexInst::Byte(expected, target) if byte == expected => {
                        self.add_thread(
                            target,
                            pos + 1,
                            line.len(),
                            &mut next,
                            &mut next_len,
                            &mut seen,
                            epoch,
                        );
                    }
                    RegexInst::AnyNonNewline(target) if byte != b'\n' && byte != b'\r' => {
                        self.add_thread(
                            target,
                            pos + 1,
                            line.len(),
                            &mut next,
                            &mut next_len,
                            &mut seen,
                            epoch,
                        );
                    }
                    RegexInst::Class {
                        table,
                        negated,
                        next: target,
                    } => {
                        let in_set = class_contains(&table, byte);
                        if in_set ^ negated {
                            self.add_thread(
                                target,
                                pos + 1,
                                line.len(),
                                &mut next,
                                &mut next_len,
                                &mut seen,
                                epoch,
                            );
                        }
                    }
                    _ => {}
                }
            }

            curr[..next_len].copy_from_slice(&next[..next_len]);
            curr_len = next_len;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn add_thread(
        &self,
        state: usize,
        pos: usize,
        line_len: usize,
        list: &mut [u16; MAX_REGEX_STATES],
        list_len: &mut usize,
        seen: &mut [u32; MAX_REGEX_STATES],
        epoch: u32,
    ) {
        let mut stack = [0u16; MAX_REGEX_STATES];
        let mut sp = 1usize;
        stack[0] = state as u16;

        while sp > 0 {
            sp -= 1;
            let st = stack[sp] as usize;
            if seen[st] == epoch {
                continue;
            }
            seen[st] = epoch;
            match self.insts[st] {
                RegexInst::Split(a, b) => {
                    if sp + 2 <= MAX_REGEX_STATES {
                        stack[sp] = b as u16;
                        stack[sp + 1] = a as u16;
                        sp += 2;
                    }
                }
                RegexInst::AnchorStart(target) => {
                    if pos == 0 && sp < MAX_REGEX_STATES {
                        stack[sp] = target as u16;
                        sp += 1;
                    }
                }
                RegexInst::AnchorEnd(target) => {
                    if pos == line_len && sp < MAX_REGEX_STATES {
                        stack[sp] = target as u16;
                        sp += 1;
                    }
                }
                _ => {
                    list[*list_len] = st as u16;
                    *list_len += 1;
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
enum RegexAst {
    Empty,
    Literal(Vec<u8>),
    Any,
    Class {
        table: [u64; 4],
        negated: bool,
    },
    AnchorStart,
    AnchorEnd,
    Concat(Vec<RegexAst>),
    Alt(Vec<RegexAst>),
    Repeat {
        inner: Box<RegexAst>,
        min: usize,
        max: Option<usize>,
    },
}

struct RegexParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> RegexParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_alt(&mut self) -> Result<RegexAst, WorkspaceError> {
        let mut branches = vec![self.parse_concat()?];
        while self.peek() == Some(b'|') {
            self.pos += 1;
            branches.push(self.parse_concat()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(RegexAst::Alt(branches))
        }
    }

    fn parse_concat(&mut self) -> Result<RegexAst, WorkspaceError> {
        let mut items = Vec::new();
        while let Some(b) = self.peek() {
            if b == b')' || b == b'|' {
                break;
            }
            items.push(self.parse_repeat()?);
        }
        if items.is_empty() {
            Ok(RegexAst::Empty)
        } else if items.len() == 1 {
            Ok(items.pop().unwrap())
        } else {
            Ok(RegexAst::Concat(items))
        }
    }

    fn parse_repeat(&mut self) -> Result<RegexAst, WorkspaceError> {
        let mut atom = self.parse_atom()?;
        loop {
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = RegexAst::Repeat {
                        inner: Box::new(atom),
                        min: 0,
                        max: None,
                    };
                }
                Some(b'+') => {
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = RegexAst::Repeat {
                        inner: Box::new(atom),
                        min: 1,
                        max: None,
                    };
                }
                Some(b'?') => {
                    self.pos += 1;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = RegexAst::Repeat {
                        inner: Box::new(atom),
                        min: 0,
                        max: Some(1),
                    };
                }
                Some(b'{') => {
                    let (min, max) = self.parse_brace_quantifier()?;
                    if self.peek() == Some(b'?') {
                        self.pos += 1;
                    }
                    atom = RegexAst::Repeat {
                        inner: Box::new(atom),
                        min,
                        max,
                    };
                }
                _ => break,
            }
        }
        Ok(atom)
    }

    fn parse_brace_quantifier(&mut self) -> Result<(usize, Option<usize>), WorkspaceError> {
        self.pos += 1; // consume '{'
        let start = self.pos;
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(WorkspaceError::RegexCompileError(String::from(
                "invalid `{...}` quantifier",
            )));
        }
        let min = self.src[start..self.pos]
            .parse::<usize>()
            .map_err(|_| WorkspaceError::RegexCompileError(String::from("quantifier overflow")))?;
        let max = if self.peek() == Some(b',') {
            self.pos += 1;
            if self.peek() == Some(b'}') {
                None
            } else {
                let m_start = self.pos;
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
                if self.pos == m_start {
                    return Err(WorkspaceError::RegexCompileError(String::from(
                        "invalid upper bound in `{...}` quantifier",
                    )));
                }
                let upper = self.src[m_start..self.pos].parse::<usize>().map_err(|_| {
                    WorkspaceError::RegexCompileError(String::from("quantifier overflow"))
                })?;
                if upper < min {
                    return Err(WorkspaceError::RegexCompileError(String::from(
                        "quantifier max < min",
                    )));
                }
                Some(upper)
            }
        } else {
            Some(min)
        };
        if self.peek() != Some(b'}') {
            return Err(WorkspaceError::RegexCompileError(String::from(
                "unclosed `{...}` quantifier",
            )));
        }
        self.pos += 1;
        Ok((min, max))
    }

    fn parse_atom(&mut self) -> Result<RegexAst, WorkspaceError> {
        let Some(b) = self.peek() else {
            return Err(WorkspaceError::RegexCompileError(String::from(
                "unexpected end of regex",
            )));
        };
        match b {
            b'^' => {
                self.pos += 1;
                Ok(RegexAst::AnchorStart)
            }
            b'$' => {
                self.pos += 1;
                Ok(RegexAst::AnchorEnd)
            }
            b'.' => {
                self.pos += 1;
                Ok(RegexAst::Any)
            }
            b'(' => {
                self.pos += 1;
                if self.bytes[self.pos..].starts_with(b"?:") {
                    self.pos += 2;
                } else if self.peek() == Some(b'?') {
                    return Err(WorkspaceError::RegexCompileError(String::from(
                        "lookaround and inline flags are unsupported",
                    )));
                }
                let inner = self.parse_alt()?;
                if self.peek() != Some(b')') {
                    return Err(WorkspaceError::RegexCompileError(String::from(
                        "unclosed `(` group",
                    )));
                }
                self.pos += 1;
                Ok(inner)
            }
            b'[' => self.parse_char_class(),
            b'\\' => self.parse_escape(),
            b'*' | b'+' | b'?' | b'{' | b')' | b'|' => Err(WorkspaceError::RegexCompileError(
                format!("unexpected metacharacter `{}`", b as char),
            )),
            _ => {
                let ch = self.src[self.pos..].chars().next().ok_or_else(|| {
                    WorkspaceError::RegexCompileError(String::from("invalid UTF-8 in regex"))
                })?;
                let bytes = self.bytes[self.pos..self.pos + ch.len_utf8()].to_vec();
                self.pos += ch.len_utf8();
                Ok(RegexAst::Literal(bytes))
            }
        }
    }

    fn parse_escape(&mut self) -> Result<RegexAst, WorkspaceError> {
        self.pos += 1; // consume '\\'
        let Some(esc) = self.peek() else {
            return Err(WorkspaceError::RegexCompileError(String::from(
                "trailing backslash in regex",
            )));
        };
        self.pos += 1;
        if esc.is_ascii_digit() && esc != b'0' {
            return Err(WorkspaceError::RegexCompileError(String::from(
                "backreferences are unsupported in zero-backtracking PikeVM",
            )));
        }
        let mut table = [0u64; 4];
        match esc {
            b'd' => {
                set_range(&mut table, b'0', b'9');
                Ok(RegexAst::Class {
                    table,
                    negated: false,
                })
            }
            b'D' => {
                set_range(&mut table, b'0', b'9');
                Ok(RegexAst::Class {
                    table,
                    negated: true,
                })
            }
            b'w' => {
                set_word_class(&mut table);
                Ok(RegexAst::Class {
                    table,
                    negated: false,
                })
            }
            b'W' => {
                set_word_class(&mut table);
                Ok(RegexAst::Class {
                    table,
                    negated: true,
                })
            }
            b's' => {
                set_space_class(&mut table);
                Ok(RegexAst::Class {
                    table,
                    negated: false,
                })
            }
            b'S' => {
                set_space_class(&mut table);
                Ok(RegexAst::Class {
                    table,
                    negated: true,
                })
            }
            b'n' => Ok(RegexAst::Literal(vec![b'\n'])),
            b'r' => Ok(RegexAst::Literal(vec![b'\r'])),
            b't' => Ok(RegexAst::Literal(vec![b'\t'])),
            other => Ok(RegexAst::Literal(vec![other])),
        }
    }

    fn parse_char_class(&mut self) -> Result<RegexAst, WorkspaceError> {
        self.pos += 1; // consume '['
        let negated = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut table = [0u64; 4];
        let mut first = true;
        let mut prev_byte: Option<u8> = None;

        while let Some(b) = self.peek() {
            if b == b']' && !first {
                self.pos += 1;
                return Ok(RegexAst::Class { table, negated });
            }
            first = false;
            if b == b'-'
                && let Some(start_b) = prev_byte
                && self.bytes.get(self.pos + 1).is_some_and(|&n| n != b']')
            {
                self.pos += 1;
                let end_b = self.read_class_item(&mut table)?;
                if end_b < start_b {
                    return Err(WorkspaceError::RegexCompileError(String::from(
                        "character class range out of order",
                    )));
                }
                set_range(&mut table, start_b, end_b);
                prev_byte = None;
                continue;
            }
            let item = self.read_class_item(&mut table)?;
            prev_byte = Some(item);
        }

        Err(WorkspaceError::RegexCompileError(String::from(
            "unclosed `[` character class",
        )))
    }

    fn read_class_item(&mut self, table: &mut [u64; 4]) -> Result<u8, WorkspaceError> {
        let Some(b) = self.peek() else {
            return Err(WorkspaceError::RegexCompileError(String::from(
                "unexpected EOF inside character class",
            )));
        };
        self.pos += 1;
        if b == b'\\' {
            let Some(esc) = self.peek() else {
                return Err(WorkspaceError::RegexCompileError(String::from(
                    "trailing backslash inside character class",
                )));
            };
            self.pos += 1;
            match esc {
                b'd' => {
                    set_range(table, b'0', b'9');
                    Ok(b'9')
                }
                b'w' => {
                    set_word_class(table);
                    Ok(b'_')
                }
                b's' => {
                    set_space_class(table);
                    Ok(b' ')
                }
                b'n' => {
                    set_bit(table, b'\n');
                    Ok(b'\n')
                }
                b'r' => {
                    set_bit(table, b'\r');
                    Ok(b'\r')
                }
                b't' => {
                    set_bit(table, b'\t');
                    Ok(b'\t')
                }
                other => {
                    set_bit(table, other);
                    Ok(other)
                }
            }
        } else {
            set_bit(table, b);
            Ok(b)
        }
    }
}

fn set_bit(table: &mut [u64; 4], byte: u8) {
    table[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
}

fn class_contains(table: &[u64; 4], byte: u8) -> bool {
    (table[usize::from(byte >> 6)] & (1u64 << (byte & 63))) != 0
}

fn set_range(table: &mut [u64; 4], start: u8, end: u8) {
    for b in start..=end {
        set_bit(table, b);
    }
}

fn set_word_class(table: &mut [u64; 4]) {
    set_range(table, b'a', b'z');
    set_range(table, b'A', b'Z');
    set_range(table, b'0', b'9');
    set_bit(table, b'_');
}

fn set_space_class(table: &mut [u64; 4]) {
    for b in [b' ', b'\t', b'\n', b'\r', 0x0b, 0x0c] {
        set_bit(table, b);
    }
}

#[derive(Clone, Copy)]
enum ExitPatch {
    Direct(usize),
    SplitLeft(usize),
    SplitRight(usize),
}

struct Fragment {
    start: usize,
    exits: Vec<ExitPatch>,
}

struct RegexCompiler {
    insts: Vec<RegexInst>,
}

impl RegexCompiler {
    fn push_inst(&mut self, inst: RegexInst) -> Result<usize, WorkspaceError> {
        let id = self.insts.len();
        if id + 1 >= MAX_REGEX_STATES {
            return Err(WorkspaceError::RegexTooComplex {
                states: id + 2,
                max_states: MAX_REGEX_STATES,
            });
        }
        self.insts.push(inst);
        Ok(id)
    }

    fn patch(&mut self, exits: Vec<ExitPatch>, target: usize) {
        for exit in exits {
            match exit {
                ExitPatch::Direct(idx) => match &mut self.insts[idx] {
                    RegexInst::Byte(_, next)
                    | RegexInst::AnyNonNewline(next)
                    | RegexInst::Class { next, .. }
                    | RegexInst::AnchorStart(next)
                    | RegexInst::AnchorEnd(next) => *next = target,
                    RegexInst::Split(_, _) | RegexInst::Match => {}
                },
                ExitPatch::SplitLeft(idx) => {
                    if let RegexInst::Split(a, _) = &mut self.insts[idx] {
                        *a = target;
                    }
                }
                ExitPatch::SplitRight(idx) => {
                    if let RegexInst::Split(_, b) = &mut self.insts[idx] {
                        *b = target;
                    }
                }
            }
        }
    }

    fn compile_ast(&mut self, ast: &RegexAst) -> Result<Fragment, WorkspaceError> {
        match ast {
            RegexAst::Empty => {
                let s = self.push_inst(RegexInst::Split(usize::MAX, usize::MAX))?;
                // Single-branch epsilon node: duplicate target so both edges stay valid.
                Ok(Fragment {
                    start: s,
                    exits: vec![ExitPatch::SplitLeft(s), ExitPatch::SplitRight(s)],
                })
            }
            RegexAst::Literal(bytes) => {
                if bytes.is_empty() {
                    return self.compile_ast(&RegexAst::Empty);
                }
                let mut frags = Vec::with_capacity(bytes.len());
                for &b in bytes {
                    let idx = self.push_inst(RegexInst::Byte(b, usize::MAX))?;
                    frags.push(Fragment {
                        start: idx,
                        exits: vec![ExitPatch::Direct(idx)],
                    });
                }
                Ok(self.chain_fragments(frags))
            }
            RegexAst::Any => {
                let idx = self.push_inst(RegexInst::AnyNonNewline(usize::MAX))?;
                Ok(Fragment {
                    start: idx,
                    exits: vec![ExitPatch::Direct(idx)],
                })
            }
            RegexAst::Class { table, negated } => {
                let idx = self.push_inst(RegexInst::Class {
                    table: *table,
                    negated: *negated,
                    next: usize::MAX,
                })?;
                Ok(Fragment {
                    start: idx,
                    exits: vec![ExitPatch::Direct(idx)],
                })
            }
            RegexAst::AnchorStart => {
                let idx = self.push_inst(RegexInst::AnchorStart(usize::MAX))?;
                Ok(Fragment {
                    start: idx,
                    exits: vec![ExitPatch::Direct(idx)],
                })
            }
            RegexAst::AnchorEnd => {
                let idx = self.push_inst(RegexInst::AnchorEnd(usize::MAX))?;
                Ok(Fragment {
                    start: idx,
                    exits: vec![ExitPatch::Direct(idx)],
                })
            }
            RegexAst::Concat(items) => {
                let mut frags = Vec::with_capacity(items.len());
                for item in items {
                    frags.push(self.compile_ast(item)?);
                }
                Ok(self.chain_fragments(frags))
            }
            RegexAst::Alt(branches) => {
                let mut iter = branches.iter();
                let first = iter.next().unwrap();
                let mut combined = self.compile_ast(first)?;
                for branch in iter {
                    let right = self.compile_ast(branch)?;
                    let split = self.push_inst(RegexInst::Split(combined.start, right.start))?;
                    let mut exits = combined.exits;
                    exits.extend(right.exits);
                    combined = Fragment {
                        start: split,
                        exits,
                    };
                }
                Ok(combined)
            }
            RegexAst::Repeat { inner, min, max } => {
                let mut parts = Vec::new();
                for _ in 0..*min {
                    parts.push(self.compile_ast(inner)?);
                }
                match max {
                    None => {
                        let body = self.compile_ast(inner)?;
                        let split = self.push_inst(RegexInst::Split(body.start, usize::MAX))?;
                        self.patch(body.exits, split);
                        parts.push(Fragment {
                            start: split,
                            exits: vec![ExitPatch::SplitRight(split)],
                        });
                    }
                    Some(upper) => {
                        for _ in *min..*upper {
                            let body = self.compile_ast(inner)?;
                            let split = self.push_inst(RegexInst::Split(body.start, usize::MAX))?;
                            let mut exits = body.exits;
                            exits.push(ExitPatch::SplitRight(split));
                            parts.push(Fragment {
                                start: split,
                                exits,
                            });
                        }
                    }
                }
                if parts.is_empty() {
                    self.compile_ast(&RegexAst::Empty)
                } else {
                    Ok(self.chain_fragments(parts))
                }
            }
        }
    }

    fn chain_fragments(&mut self, mut frags: Vec<Fragment>) -> Fragment {
        let mut iter = frags.drain(..);
        let first = iter.next().unwrap();
        let start = first.start;
        let mut prev_exits = first.exits;
        for frag in iter {
            self.patch(prev_exits, frag.start);
            prev_exits = frag.exits;
        }
        Fragment {
            start,
            exits: prev_exits,
        }
    }
}

/// Tokenized glob DFA/DP matcher over workspace paths (`O(E * P)`).
#[derive(Debug, Clone)]
pub struct GlobPattern {
    tokens: Vec<GlobTok>,
}

#[derive(Debug, Clone)]
enum GlobTok {
    Char(u8),
    AnySingleNonSlash,
    AnySegmentChars,
    AnyPathGlobstar,
    Class { table: [u64; 4], negated: bool },
}

impl GlobPattern {
    /// Compiles a glob pattern supporting `*`, `**`, `?`, and `[...]` (`O(P)`).
    pub fn compile(pattern: &str) -> Result<Self, WorkspaceError> {
        let bytes = pattern.as_bytes();
        let mut tokens = Vec::with_capacity(bytes.len());
        let mut i = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'*' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                        while i < bytes.len() && bytes[i] == b'*' {
                            i += 1;
                        }
                        tokens.push(GlobTok::AnyPathGlobstar);
                        if i < bytes.len() && bytes[i] == b'/' {
                            tokens.push(GlobTok::Char(b'/'));
                            i += 1;
                        }
                    } else {
                        i += 1;
                        tokens.push(GlobTok::AnySegmentChars);
                    }
                }
                b'?' => {
                    i += 1;
                    tokens.push(GlobTok::AnySingleNonSlash);
                }
                b'[' => {
                    let start = i + 1;
                    let mut j = start;
                    let negated = if j < bytes.len() && (bytes[j] == b'!' || bytes[j] == b'^') {
                        j += 1;
                        true
                    } else {
                        false
                    };
                    let mut table = [0u64; 4];
                    let mut closed = false;
                    let mut prev: Option<u8> = None;
                    while j < bytes.len() {
                        if bytes[j] == b']' && j > start {
                            closed = true;
                            j += 1;
                            break;
                        }
                        if bytes[j] == b'-'
                            && let Some(lo) = prev
                            && j + 1 < bytes.len()
                            && bytes[j + 1] != b']'
                        {
                            let hi = bytes[j + 1];
                            if lo <= hi {
                                set_range(&mut table, lo, hi);
                            }
                            j += 2;
                            prev = None;
                            continue;
                        }
                        set_bit(&mut table, bytes[j]);
                        prev = Some(bytes[j]);
                        j += 1;
                    }
                    if !closed {
                        return Err(WorkspaceError::InvalidArgument(format!(
                            "unclosed `[` in glob `{pattern}`"
                        )));
                    }
                    tokens.push(GlobTok::Class { table, negated });
                    i = j;
                }
                other => {
                    tokens.push(GlobTok::Char(other));
                    i += 1;
                }
            }
        }
        Ok(Self { tokens })
    }

    /// Matches `path` in `O(path.len() * pattern.len())` time using two-row DP with zero backtracking.
    #[must_use]
    pub fn matches(&self, path: &str) -> bool {
        let p = self.tokens.len();
        let s = path.as_bytes();
        let mut dp = vec![false; p + 1];
        let mut next = vec![false; p + 1];
        dp[0] = true;
        self.propagate_epsilons(&mut dp);

        for &ch in s {
            next.fill(false);
            for ti in 0..p {
                if !dp[ti] {
                    continue;
                }
                match self.tokens[ti] {
                    GlobTok::Char(c) if ch == c => {
                        next[ti + 1] = true;
                    }
                    GlobTok::AnySingleNonSlash if ch != b'/' => {
                        next[ti + 1] = true;
                    }
                    GlobTok::AnySegmentChars if ch != b'/' => {
                        next[ti] = true;
                    }
                    GlobTok::AnyPathGlobstar => {
                        next[ti] = true;
                    }
                    GlobTok::Class { table, negated }
                        if ch != b'/' && (class_contains(&table, ch) ^ negated) =>
                    {
                        next[ti + 1] = true;
                    }
                    _ => {}
                }
            }
            self.propagate_epsilons(&mut next);
            dp.copy_from_slice(&next);
        }

        dp[p]
    }

    fn propagate_epsilons(&self, state: &mut [bool]) {
        for ti in 0..self.tokens.len() {
            if !state[ti] {
                continue;
            }
            match self.tokens[ti] {
                GlobTok::AnySegmentChars => state[ti + 1] = true,
                GlobTok::AnyPathGlobstar => {
                    state[ti + 1] = true;
                    // Allow `**/` (e.g. `**/foo.rs` or `a/**/b.rs`) to match zero directories.
                    if matches!(self.tokens.get(ti + 1), Some(GlobTok::Char(b'/'))) {
                        state[ti + 2] = true;
                    }
                }
                _ => {}
            }
        }
    }
}

#[derive(Debug, Clone)]
struct GitignoreRule {
    pattern: GlobPattern,
    dir_only: bool,
    anchored: bool,
    negated: bool,
}

fn parse_gitignore(content: &str, scope_prefix: &str) -> Vec<GitignoreRule> {
    let mut rules = Vec::new();
    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let (negated, rest) = if let Some(r) = trimmed.strip_prefix('!') {
            (true, r)
        } else {
            (false, trimmed)
        };
        let dir_only = rest.ends_with('/');
        let mut pat = rest.trim_end_matches('/');
        let anchored = pat.starts_with('/') || pat.contains('/');
        pat = pat.trim_start_matches('/');
        if pat.is_empty() {
            continue;
        }
        let full_pat = if anchored {
            if scope_prefix.is_empty() {
                pat.to_owned()
            } else {
                format!("{scope_prefix}/{pat}")
            }
        } else if scope_prefix.is_empty() {
            format!("**/{pat}")
        } else {
            format!("{scope_prefix}/**/{pat}")
        };
        if let Ok(compiled) = GlobPattern::compile(&full_pat) {
            rules.push(GitignoreRule {
                pattern: compiled,
                dir_only,
                anchored,
                negated,
            });
        }
    }
    rules
}

fn is_ignored_by_rules(rules: &[GitignoreRule], rel_path: &str, is_dir: bool) -> bool {
    let mut ignored = false;
    for rule in rules {
        if rule.dir_only && !is_dir {
            continue;
        }
        let _ = rule.anchored;
        if rule.pattern.matches(rel_path) {
            ignored = !rule.negated;
        }
    }
    ignored
}

fn collect_confined_files<F: ConfinedFsPort>(
    tools: &WorkspaceTools<F>,
    opts: &SearchOptions,
) -> Result<Vec<String>, WorkspaceError> {
    let start = opts.subpath.trim().trim_start_matches("./");
    let root_dir = if start.is_empty() { "." } else { start };
    let mut files = Vec::new();
    let mut stack: Vec<(String, Vec<GitignoreRule>)> = vec![(root_dir.to_owned(), Vec::new())];

    while let Some((dir_rel, mut rules)) = stack.pop() {
        let entries = tools.fs().open_dir_beneath(&dir_rel)?;
        let scope_prefix = if dir_rel == "." { "" } else { dir_rel.as_str() };

        if opts.respect_gitignore
            && entries
                .iter()
                .any(|e| e.kind == ConfinedEntryKind::File && e.name == ".gitignore")
        {
            let gi_rel = if scope_prefix.is_empty() {
                String::from(".gitignore")
            } else {
                format!("{scope_prefix}/.gitignore")
            };
            if let Ok(bytes) = read_confined_bytes(tools.fs(), &gi_rel, 256 * 1024)
                && let Ok(text) = core::str::from_utf8(&bytes)
            {
                rules.extend(parse_gitignore(text, scope_prefix));
            }
        }

        let mut children = Vec::new();
        for entry in entries {
            if entry.kind == ConfinedEntryKind::Symlink {
                continue;
            }
            if matches!(
                entry.name.as_str(),
                ".git" | ".jj" | "target" | "node_modules"
            ) {
                continue;
            }
            let child_rel = if scope_prefix.is_empty() {
                entry.name.clone()
            } else {
                format!("{scope_prefix}/{}", entry.name)
            };
            let is_dir = entry.kind == ConfinedEntryKind::Directory;
            let is_file = entry.kind == ConfinedEntryKind::File;
            if opts.respect_gitignore && is_ignored_by_rules(&rules, &child_rel, is_dir) {
                continue;
            }
            children.push((child_rel, is_dir, is_file));
        }

        children.sort_by(|a, b| a.0.cmp(&b.0));
        for (child_rel, is_dir, is_file) in children.into_iter().rev() {
            if is_dir {
                stack.push((child_rel, rules.clone()));
            } else if is_file {
                files.push(child_rel);
            }
        }
    }
    files.sort();
    Ok(files)
}

/// Multi-pattern literal search over `.gitignore`-pruned confined files skipping NUL-byte binaries
/// (`O(B_scanned + M)`).
pub fn literals<F: ConfinedFsPort>(
    tools: &WorkspaceTools<F>,
    patterns: &[&str],
    case_insensitive: bool,
    opts: &SearchOptions,
) -> Result<Vec<SearchHit>, WorkspaceError> {
    let ac = AhoCorasickDfa::compile(patterns, case_insensitive)?;
    scan_text_files(tools, opts, |line| ac.is_match(line.as_bytes()))
}

/// Zero-backtracking bounded-state (`S <= 256`) Thompson PikeVM regex search over `.gitignore`-pruned
/// confined files skipping NUL-byte binaries (`O(B_scanned * S)`).
pub fn regex<F: ConfinedFsPort>(
    tools: &WorkspaceTools<F>,
    pattern: &str,
    opts: &SearchOptions,
) -> Result<Vec<SearchHit>, WorkspaceError> {
    let vm = PikeVmRegex::compile(pattern)?;
    scan_text_files(tools, opts, |line| vm.is_match_line(line.as_bytes()))
}

/// Glob file search over `.gitignore`-pruned `ConfinedFsPort` dentries (`O(E * P)`).
pub fn files<F: ConfinedFsPort>(
    tools: &WorkspaceTools<F>,
    glob: &str,
    opts: &SearchOptions,
) -> Result<Vec<String>, WorkspaceError> {
    let compiled = GlobPattern::compile(glob)?;
    let all_files = collect_confined_files(tools, opts)?;
    let mut matched = Vec::new();
    for path in all_files {
        if compiled.matches(&path) {
            matched.push(path);
            if matched.len() >= opts.max_hits {
                break;
            }
        }
    }
    Ok(matched)
}

fn scan_text_files<F: ConfinedFsPort>(
    tools: &WorkspaceTools<F>,
    opts: &SearchOptions,
    mut line_predicate: impl FnMut(&str) -> bool,
) -> Result<Vec<SearchHit>, WorkspaceError> {
    let candidates = collect_confined_files(tools, opts)?;
    let mut hits = Vec::new();

    for rel in candidates {
        if hits.len() >= opts.max_hits {
            break;
        }
        let Ok(bytes) = read_confined_bytes(tools.fs(), &rel, opts.max_file_bytes) else {
            continue;
        };
        if bytes.iter().take(BINARY_PROBE_BYTES).any(|&b| b == 0) {
            continue;
        }
        let Ok(text) = core::str::from_utf8(&bytes) else {
            continue;
        };
        for (idx, line) in text.lines().enumerate() {
            if line_predicate(line) {
                let snippet: String = line.trim().chars().take(160).collect();
                hits.push(SearchHit {
                    path: rel.clone(),
                    line: idx + 1,
                    snippet,
                });
                if hits.len() >= opts.max_hits {
                    break;
                }
            }
        }
    }
    Ok(hits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FakeConfinedFs;

    #[test]
    fn pike_vm_enforces_256_state_bound_and_handles_pathological_patterns_in_linear_time() {
        let vm = PikeVmRegex::compile(r"^(a+)+b$").expect("simple regex compiles");
        assert!(vm.state_count() <= MAX_REGEX_STATES);
        // Pathological backtracking input on naive backtracking engines finishes immediately here.
        let pathological = format!("{}!", "a".repeat(5_000));
        assert!(!vm.is_match_line(pathological.as_bytes()));
        assert!(vm.is_match_line(b"aaaaab"));

        let err = PikeVmRegex::compile("a{300}").unwrap_err();
        assert!(matches!(err, WorkspaceError::RegexTooComplex { .. }));
    }

    #[test]
    fn glob_aho_corasick_pike_vm_and_gitignore_prune_binaries_work() {
        let mut fake = FakeConfinedFs::new();
        fake.insert_file(".gitignore", b"*.log\nignored_dir/\n".to_vec());
        fake.insert_file("ignored_dir/secret.rs", b"fn hidden() {}\n".to_vec());
        fake.insert_file("debug.log", b"fn hidden() {}\n".to_vec());
        fake.insert_file("src/bin.dat", b"fn hidden()\x00binary".to_vec());
        fake.insert_file(
            "src/lib.rs",
            b"pub fn alpha_one() {}\npub fn beta_two() {}\n".to_vec(),
        );
        fake.insert_file("src/nested/mod.rs", b"pub fn gamma_3() {}\n".to_vec());
        fake.insert_file("root.rs", b"pub fn root_fn() {}\n".to_vec());

        let tools = WorkspaceTools::new(fake);
        let opts = SearchOptions::default();

        // Glob search
        let rs_files = files(&tools, "**/*.rs", &opts).unwrap();
        assert_eq!(rs_files, vec!["root.rs", "src/lib.rs", "src/nested/mod.rs"]);

        let single_seg = files(&tools, "src/**/mod.rs", &opts).unwrap();
        assert_eq!(single_seg, vec!["src/nested/mod.rs"]);

        // Literal search (Aho-Corasick multi-pattern)
        let lit_hits = literals(&tools, &["alpha_one", "gamma_3"], false, &opts).unwrap();
        assert_eq!(lit_hits.len(), 2);
        assert_eq!(lit_hits[0].path, "src/lib.rs");
        assert_eq!(lit_hits[0].line, 1);
        assert_eq!(lit_hits[1].path, "src/nested/mod.rs");

        // Regex search (Thompson PikeVM)
        let rx_hits = regex(&tools, r"fn\s+[a-z]+_[0-9]+", &opts).unwrap();
        assert_eq!(rx_hits.len(), 1);
        assert_eq!(rx_hits[0].path, "src/nested/mod.rs");
        assert_eq!(rx_hits[0].line, 1);
    }
}
