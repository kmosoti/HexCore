//! Pure `#![no_std]` + `alloc` RFC 8259 JSON parser and string escaper.
//!
//! Eliminates duplicate per-crate JSON parsers and string escapers across the
//! workspace while preserving `hexcore-kernel` zero-dependency effect closure.
//!
//! Time complexity: `O(B)` worst-case and amortized over `B` input or output bytes.
//! Space complexity: `O(B + D)` where `D <= MAX_DEPTH` (`64`).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

/// Maximum permitted nested array/object depth (`O(1)` stack ceiling).
pub const MAX_DEPTH: usize = 64;

/// Parsed RFC 8259 JSON value tree using deterministic `BTreeMap` object keys.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Uint(u64),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

impl Json {
    /// Parses a complete UTF-8 JSON document (`O(B)`).
    pub fn parse(input: &str) -> Result<Self, String> {
        let mut parser = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let value = parser.parse_value(0)?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(format!("trailing JSON bytes at offset {}", parser.pos));
        }
        Ok(value)
    }

    #[must_use]
    pub fn field(&self, key: &str) -> Option<&Json> {
        self.as_object().and_then(|map| map.get(key))
    }

    #[must_use]
    pub fn as_object(&self) -> Option<&BTreeMap<String, Json>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str_array(&self) -> Vec<String> {
        self.as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default()
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns an unsigned integer when the JSON token is a non-negative integer.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(n) => Some(*n),
            Self::Int(n) if *n >= 0 => Some(*n as u64),
            _ => None,
        }
    }

    /// Lenient unsigned integer extraction for model tool arguments (accepts `42`, `"42"`, `"L42"`, or `"42.0"`).
    #[must_use]
    pub fn as_u64_lenient(&self) -> Option<u64> {
        self.as_u64().or_else(|| match self {
            Self::Float(f) if *f >= 0.0 && *f < (u64::MAX as f64) && ((*f as u64) as f64) == *f => {
                Some(*f as u64)
            }
            Self::Str(s) => {
                let cleaned = s.trim().trim_start_matches(['L', 'l', '#']);
                let int_part = cleaned.strip_suffix(".0").unwrap_or(cleaned);
                int_part.parse::<u64>().ok()
            }
            _ => None,
        })
    }
}

/// Appends an RFC 8259 JSON-escaped string literal (including surrounding quotes) to `out` (`O(|s|)`).
pub fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Formats `raw` as a standalone JSON string literal (`O(|raw|)`).
#[must_use]
pub fn json_quote(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    push_json_escaped(&mut out, raw);
    out
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > MAX_DEPTH {
            return Err(String::from("JSON nesting depth exceeded"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(Json::Str),
            Some(b't') => self.parse_literal(b"true", Json::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", Json::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b) => Err(format!(
                "unexpected byte '{}' at offset {}",
                b as char, self.pos
            )),
            None => Err(String::from("unexpected EOF in JSON")),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: Json) -> Result<Json, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Json, String> {
        self.bump();
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.bump();
            return Ok(Json::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected object key at offset {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bump() != Some(b':') {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => return Ok(Json::Object(map)),
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<Json, String> {
        self.bump();
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.bump();
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => return Ok(Json::Array(items)),
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.bump();
        let mut out = String::new();
        while let Some(b) = self.bump() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.bump().ok_or("EOF in escape sequence")?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes[self.pos..].starts_with(b"\\u") {
                                    self.pos += 2;
                                    let low = self.parse_hex4()?;
                                    if (0xDC00..=0xDFFF).contains(&low) {
                                        let combined = 0x10000
                                            + (((u32::from(code) - 0xD800) << 10)
                                                | (u32::from(low) - 0xDC00));
                                        let ch = char::from_u32(combined)
                                            .ok_or("invalid surrogate pair")?;
                                        out.push(ch);
                                        continue;
                                    }
                                }
                                out.push(char::REPLACEMENT_CHARACTER);
                            } else {
                                out.push(
                                    char::from_u32(u32::from(code))
                                        .unwrap_or(char::REPLACEMENT_CHARACTER),
                                );
                            }
                        }
                        other => return Err(format!("unknown escape \\{}", other as char)),
                    }
                }
                byte if byte < 0x80 => out.push(byte as char),
                _ => {
                    let start = self.pos - 1;
                    let rest = core::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| String::from("invalid UTF-8 in JSON string"))?;
                    let ch = rest.chars().next().ok_or("empty UTF-8 slice")?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err(String::from("unterminated JSON string"))
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or("truncated \\uXXXX escape")?;
        let s = core::str::from_utf8(slice).map_err(|_| "non-UTF8 \\uXXXX escape")?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex escape \\u{s}"))
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        let mut is_float = false;
        let negative = self.peek() == Some(b'-');
        if negative {
            self.bump();
        }
        let digit_start = self.pos;
        while let Some(b'0'..=b'9') = self.peek() {
            self.bump();
        }
        if self.pos == digit_start {
            return Err(format!("invalid JSON number at offset {start}"));
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.bump();
            while let Some(b'0'..=b'9') = self.peek() {
                self.bump();
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.bump();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.bump();
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.bump();
            }
        }
        let s = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in JSON number")?;
        if is_float {
            s.parse::<f64>()
                .map(Json::Float)
                .map_err(|_| format!("invalid float `{s}`"))
        } else if negative {
            s.parse::<i64>()
                .map(Json::Int)
                .map_err(|_| format!("invalid integer `{s}`"))
        } else {
            s.parse::<u64>()
                .map(Json::Uint)
                .or_else(|_| s.parse::<f64>().map(Json::Float))
                .map_err(|_| format!("invalid unsigned integer `{s}`"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Json, json_quote};
    use alloc::string::String;

    #[test]
    fn decodes_surrogate_pairs_numbers_and_round_trips_escapes() {
        let raw = r#"{"emoji":"\uD83D\uDE80","path":"a\u002fb","u":18446744073709551615,"n":-7,"s":"42","arr":["x","y"]}"#;
        let doc = Json::parse(raw).expect("valid RFC 8259 JSON");
        assert_eq!(doc.field("emoji").and_then(Json::as_str), Some("🚀"));
        assert_eq!(doc.field("path").and_then(Json::as_str), Some("a/b"));
        assert_eq!(doc.field("u").and_then(Json::as_u64), Some(u64::MAX));
        assert_eq!(doc.field("n").and_then(Json::as_u64), None);
        assert_eq!(doc.field("s").and_then(Json::as_u64_lenient), Some(42));
        assert_eq!(
            doc.field("arr").map(Json::as_str_array),
            Some(alloc::vec![String::from("x"), String::from("y")])
        );

        let quoted = json_quote("line1\n\"tab\"\t\u{0007}");
        assert_eq!(quoted, "\"line1\\n\\\"tab\\\"\\t\\u0007\"");
        let reparsed = Json::parse(&quoted).expect("quoted string parses");
        assert_eq!(reparsed.as_str(), Some("line1\n\"tab\"\t\u{0007}"));
    }
}
