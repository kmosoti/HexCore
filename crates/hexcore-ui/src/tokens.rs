#![forbid(unsafe_code)]

//! Single-source `HexCore UI Reference v0.2` color, typography, spacing, and shape
//! design tokens, 4-tier terminal color fallback (`docs/05-terminal-color-mapping.md`),
//! and WCAG 2.2 AA contrast verification (`audit/contrast-audit.csv`).
//!
//! Time complexity: `O(1)` per token lookup, terminal color mapping, or contrast check;
//! `O(T)` (`T = 17`) to emit the complete CSS custom-properties stylesheet.
//! Space complexity: `O(1)` static tables.

use core::fmt::Write as _;

/// Active resolved visual theme.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HxTheme {
    Dark,
    Light,
}

impl HxTheme {
    /// Canonical lowercase theme attribute (`"dark"` or `"light"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }
}

/// All 17 semantic color tokens defined in `HexCore UI Reference v0.2` (`docs/02-color-tokens.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HxToken {
    /// Main application background (`#201A17` dark / `#F4EFE8` light).
    Canvas,
    /// Cards, panels, navigation, app bar (`#29211C` dark / `#FFFDF9` light).
    Surface,
    /// Wells, progress tracks, popover surfaces (`#352920` dark / `#EEE4D9` light).
    Elev,
    /// Decorative dividers only — never a control boundary (`#554438` dark / `#D8C9B9` light).
    Border,
    /// Control boundaries (`>= 3:1` contrast: `#8F7A69` dark / `#8A7664` light).
    BorderStrong,
    /// Primary reading text (`#E9DDD1` dark / `#342820` light).
    Text,
    /// Secondary text, timestamps, labels (`#B9A99A` dark / `#6E5B4C` light).
    Muted,
    /// Primary actions, current selection, progress fill, focus (`#E7A16C` dark / `#A85F32` light).
    Primary,
    /// Text and icons on a primary fill (`#2A1B10` dark / `#FFFDF9` light).
    OnPrimary,
    /// Primary-colored text (`>= 4.5:1`: `#E7A16C` dark / `#9A5329` light).
    PrimaryText,
    /// Tint behind selected nav, approval card, active step (`#3A2A1E` dark / `#F2E1D2` light).
    Soft,
    /// Secondary accent, resource meters (`#D8A45E` dark / `#95652D` light).
    Amber,
    /// Tertiary accent, decorative only (`#B97850` dark / `#955B43` light).
    Copper,
    /// Success, done, healthy (`#83B99A` dark / `#356F4C` light).
    Ok,
    /// Warning, needs attention (`#D9B16D` dark / `#93621E` light).
    Warn,
    /// Critical, error (`#D58B83` dark / `#AD4840` light).
    Crit,
    /// Informational (`#9CAFC1` dark / `#506C85` light).
    Info,
}

/// Ordered list of all 17 `v0.2` tokens.
pub const ALL_TOKENS: [HxToken; 17] = [
    HxToken::Canvas,
    HxToken::Surface,
    HxToken::Elev,
    HxToken::Border,
    HxToken::BorderStrong,
    HxToken::Text,
    HxToken::Muted,
    HxToken::Primary,
    HxToken::OnPrimary,
    HxToken::PrimaryText,
    HxToken::Soft,
    HxToken::Amber,
    HxToken::Copper,
    HxToken::Ok,
    HxToken::Warn,
    HxToken::Crit,
    HxToken::Info,
];

impl HxToken {
    /// Canonical token slug matching `tokens.json` and `--hx-<slug>` in `tokens.css` (`O(1)`).
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Canvas => "canvas",
            Self::Surface => "surface",
            Self::Elev => "elev",
            Self::Border => "border",
            Self::BorderStrong => "border-strong",
            Self::Text => "text",
            Self::Muted => "muted",
            Self::Primary => "primary",
            Self::OnPrimary => "on-primary",
            Self::PrimaryText => "primary-text",
            Self::Soft => "soft",
            Self::Amber => "amber",
            Self::Copper => "copper",
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::Crit => "crit",
            Self::Info => "info",
        }
    }
}

/// 24-bit sRGB color value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rgb(pub u8, pub u8, pub u8);

/// Returns the canonical `#RRGGBB` string for `(theme, token)` from `tokens.json` (`O(1)`).
#[must_use]
pub const fn token_hex(theme: HxTheme, token: HxToken) -> &'static str {
    match (theme, token) {
        (HxTheme::Light, HxToken::Canvas) => "#F4EFE8",
        (HxTheme::Light, HxToken::Surface) => "#FFFDF9",
        (HxTheme::Light, HxToken::Elev) => "#EEE4D9",
        (HxTheme::Light, HxToken::Border) => "#D8C9B9",
        (HxTheme::Light, HxToken::BorderStrong) => "#8A7664",
        (HxTheme::Light, HxToken::Text) => "#342820",
        (HxTheme::Light, HxToken::Muted) => "#6E5B4C",
        (HxTheme::Light, HxToken::Primary) => "#A85F32",
        (HxTheme::Light, HxToken::OnPrimary) => "#FFFDF9",
        (HxTheme::Light, HxToken::PrimaryText) => "#9A5329",
        (HxTheme::Light, HxToken::Soft) => "#F2E1D2",
        (HxTheme::Light, HxToken::Amber) => "#95652D",
        (HxTheme::Light, HxToken::Copper) => "#955B43",
        (HxTheme::Light, HxToken::Ok) => "#356F4C",
        (HxTheme::Light, HxToken::Warn) => "#93621E",
        (HxTheme::Light, HxToken::Crit) => "#AD4840",
        (HxTheme::Light, HxToken::Info) => "#506C85",

        (HxTheme::Dark, HxToken::Canvas) => "#201A17",
        (HxTheme::Dark, HxToken::Surface) => "#29211C",
        (HxTheme::Dark, HxToken::Elev) => "#352920",
        (HxTheme::Dark, HxToken::Border) => "#554438",
        (HxTheme::Dark, HxToken::BorderStrong) => "#8F7A69",
        (HxTheme::Dark, HxToken::Text) => "#E9DDD1",
        (HxTheme::Dark, HxToken::Muted) => "#B9A99A",
        (HxTheme::Dark, HxToken::Primary) => "#E7A16C",
        (HxTheme::Dark, HxToken::OnPrimary) => "#2A1B10",
        (HxTheme::Dark, HxToken::PrimaryText) => "#E7A16C",
        (HxTheme::Dark, HxToken::Soft) => "#3A2A1E",
        (HxTheme::Dark, HxToken::Amber) => "#D8A45E",
        (HxTheme::Dark, HxToken::Copper) => "#B97850",
        (HxTheme::Dark, HxToken::Ok) => "#83B99A",
        (HxTheme::Dark, HxToken::Warn) => "#D9B16D",
        (HxTheme::Dark, HxToken::Crit) => "#D58B83",
        (HxTheme::Dark, HxToken::Info) => "#9CAFC1",
    }
}

/// Returns the 24-bit [`Rgb`] tuple for `(theme, token)` (`O(1)`).
#[must_use]
pub const fn token_rgb(theme: HxTheme, token: HxToken) -> Rgb {
    match (theme, token) {
        (HxTheme::Light, HxToken::Canvas) => Rgb(0xF4, 0xEF, 0xE8),
        (HxTheme::Light, HxToken::Surface) => Rgb(0xFF, 0xFD, 0xF9),
        (HxTheme::Light, HxToken::Elev) => Rgb(0xEE, 0xE4, 0xD9),
        (HxTheme::Light, HxToken::Border) => Rgb(0xD8, 0xC9, 0xB9),
        (HxTheme::Light, HxToken::BorderStrong) => Rgb(0x8A, 0x76, 0x64),
        (HxTheme::Light, HxToken::Text) => Rgb(0x34, 0x28, 0x20),
        (HxTheme::Light, HxToken::Muted) => Rgb(0x6E, 0x5B, 0x4C),
        (HxTheme::Light, HxToken::Primary) => Rgb(0xA8, 0x5F, 0x32),
        (HxTheme::Light, HxToken::OnPrimary) => Rgb(0xFF, 0xFD, 0xF9),
        (HxTheme::Light, HxToken::PrimaryText) => Rgb(0x9A, 0x53, 0x29),
        (HxTheme::Light, HxToken::Soft) => Rgb(0xF2, 0xE1, 0xD2),
        (HxTheme::Light, HxToken::Amber) => Rgb(0x95, 0x65, 0x2D),
        (HxTheme::Light, HxToken::Copper) => Rgb(0x95, 0x5B, 0x43),
        (HxTheme::Light, HxToken::Ok) => Rgb(0x35, 0x6F, 0x4C),
        (HxTheme::Light, HxToken::Warn) => Rgb(0x93, 0x62, 0x1E),
        (HxTheme::Light, HxToken::Crit) => Rgb(0xAD, 0x48, 0x40),
        (HxTheme::Light, HxToken::Info) => Rgb(0x50, 0x6C, 0x85),

        (HxTheme::Dark, HxToken::Canvas) => Rgb(0x20, 0x1A, 0x17),
        (HxTheme::Dark, HxToken::Surface) => Rgb(0x29, 0x21, 0x1C),
        (HxTheme::Dark, HxToken::Elev) => Rgb(0x35, 0x29, 0x20),
        (HxTheme::Dark, HxToken::Border) => Rgb(0x55, 0x44, 0x38),
        (HxTheme::Dark, HxToken::BorderStrong) => Rgb(0x8F, 0x7A, 0x69),
        (HxTheme::Dark, HxToken::Text) => Rgb(0xE9, 0xDD, 0xD1),
        (HxTheme::Dark, HxToken::Muted) => Rgb(0xB9, 0xA9, 0x9A),
        (HxTheme::Dark, HxToken::Primary) => Rgb(0xE7, 0xA1, 0x6C),
        (HxTheme::Dark, HxToken::OnPrimary) => Rgb(0x2A, 0x1B, 0x10),
        (HxTheme::Dark, HxToken::PrimaryText) => Rgb(0xE7, 0xA1, 0x6C),
        (HxTheme::Dark, HxToken::Soft) => Rgb(0x3A, 0x2A, 0x1E),
        (HxTheme::Dark, HxToken::Amber) => Rgb(0xD8, 0xA4, 0x5E),
        (HxTheme::Dark, HxToken::Copper) => Rgb(0xB9, 0x78, 0x50),
        (HxTheme::Dark, HxToken::Ok) => Rgb(0x83, 0xB9, 0x9A),
        (HxTheme::Dark, HxToken::Warn) => Rgb(0xD9, 0xB1, 0x6D),
        (HxTheme::Dark, HxToken::Crit) => Rgb(0xD5, 0x8B, 0x83),
        (HxTheme::Dark, HxToken::Info) => Rgb(0x9C, 0xAF, 0xC1),
    }
}

/// Emits the complete `tokens.css` custom-property block for Light and Dark themes
/// directly from the single Rust token table (`O(T)`).
#[must_use]
pub fn emit_tokens_css() -> String {
    let mut css = String::with_capacity(1152);
    css.push_str("/* HexCore UI tokens v0.2 (generated from hexcore_ui::tokens). */\n");
    for theme in [HxTheme::Light, HxTheme::Dark] {
        let _ = writeln!(css, ":root[data-theme=\"{}\"]{{", theme.as_str());
        for tok in ALL_TOKENS {
            let _ = writeln!(css, "  --hx-{}: {};", tok.slug(), token_hex(theme, tok));
        }
        css.push_str("}\n");
    }
    css
}

/// Terminal color capability ladder (`docs/05-terminal-color-mapping.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalColorCap {
    Truecolor,
    Ansi256,
    Ansi16,
    Monochrome,
}

/// Pure Sans-I/O terminal capability classifier from `NO_COLOR`, `COLORTERM`, and `TERM` (`O(|S|)`).
#[must_use]
pub fn detect_terminal_color_cap(
    no_color: bool,
    colorterm: Option<&str>,
    term: Option<&str>,
) -> TerminalColorCap {
    if no_color {
        return TerminalColorCap::Monochrome;
    }
    if let Some(ct) = colorterm {
        let lower = ct.to_ascii_lowercase();
        if lower.contains("truecolor") || lower.contains("24bit") {
            return TerminalColorCap::Truecolor;
        }
    }
    if let Some(t) = term {
        let lower = t.to_ascii_lowercase();
        if lower == "dumb" {
            return TerminalColorCap::Monochrome;
        }
        if lower.contains("256color") {
            return TerminalColorCap::Ansi256;
        }
        if lower.contains("direct") || lower.contains("truecolor") {
            return TerminalColorCap::Truecolor;
        }
    }
    TerminalColorCap::Ansi16
}

/// Standard 16-color ANSI fallback slots (`docs/05-terminal-color-mapping.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ansi16Color {
    Default,
    Black,
    DarkGray,
    Yellow,
    BrightYellow,
    Green,
    Red,
    Cyan,
}

/// Renderer-neutral terminal color resolved according to [`TerminalColorCap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalResolvedColor {
    Rgb(u8, u8, u8),
    Indexed(u8),
    Ansi16(Ansi16Color),
    MonochromeDefault,
}

/// Nearest `xterm-256` palette index specified in `docs/05-terminal-color-mapping.md` (`O(1)`).
#[must_use]
pub const fn token_xterm256(theme: HxTheme, token: HxToken) -> u8 {
    match (theme, token) {
        (HxTheme::Dark, HxToken::Canvas) => 234,
        (HxTheme::Light, HxToken::Canvas) => 255,
        (HxTheme::Dark, HxToken::Surface) => 235,
        (HxTheme::Light, HxToken::Surface) => 231,
        (HxTheme::Dark, HxToken::Elev) => 235,
        (HxTheme::Light, HxToken::Elev) => 254,
        (HxTheme::Dark | HxTheme::Light, HxToken::Border) => 240,
        (HxTheme::Dark | HxTheme::Light, HxToken::BorderStrong) => 101,
        (HxTheme::Dark, HxToken::Text) => 253,
        (HxTheme::Light, HxToken::Text) => 235,
        (HxTheme::Dark, HxToken::Muted) => 248,
        (HxTheme::Light, HxToken::Muted) => 59,
        (HxTheme::Dark, HxToken::Primary | HxToken::PrimaryText | HxToken::Amber) => 179,
        (HxTheme::Light, HxToken::Primary | HxToken::PrimaryText | HxToken::Amber) => 131,
        (HxTheme::Dark, HxToken::OnPrimary) => 234,
        (HxTheme::Light, HxToken::OnPrimary) => 231,
        (HxTheme::Dark, HxToken::Soft) => 236,
        (HxTheme::Light, HxToken::Soft) => 224,
        (HxTheme::Dark, HxToken::Copper) => 137,
        (HxTheme::Light, HxToken::Copper) => 95,
        (HxTheme::Dark, HxToken::Ok) => 108,
        (HxTheme::Light, HxToken::Ok) => 239,
        (HxTheme::Dark, HxToken::Warn) => 179,
        (HxTheme::Light, HxToken::Warn) => 94,
        (HxTheme::Dark, HxToken::Crit) => 174,
        (HxTheme::Light, HxToken::Crit) => 131,
        (HxTheme::Dark, HxToken::Info) => 145,
        (HxTheme::Light, HxToken::Info) => 60,
    }
}

/// Resolves `(theme, token)` along the 4-tier fallback order (`Truecolor -> 256 -> 16 -> Monochrome`) (`O(1)`).
#[must_use]
pub const fn resolve_terminal_color(
    theme: HxTheme,
    token: HxToken,
    cap: TerminalColorCap,
) -> TerminalResolvedColor {
    match cap {
        TerminalColorCap::Truecolor => {
            let Rgb(r, g, b) = token_rgb(theme, token);
            TerminalResolvedColor::Rgb(r, g, b)
        }
        TerminalColorCap::Ansi256 => TerminalResolvedColor::Indexed(token_xterm256(theme, token)),
        TerminalColorCap::Ansi16 => {
            let c = match token {
                HxToken::Canvas | HxToken::Surface | HxToken::Elev | HxToken::Soft => {
                    Ansi16Color::Default
                }
                HxToken::Text => Ansi16Color::Default,
                HxToken::Muted | HxToken::Border | HxToken::BorderStrong => Ansi16Color::DarkGray,
                HxToken::Primary | HxToken::PrimaryText | HxToken::Amber | HxToken::Copper => {
                    Ansi16Color::Yellow
                }
                HxToken::OnPrimary => Ansi16Color::Black,
                HxToken::Ok => Ansi16Color::Green,
                HxToken::Warn => Ansi16Color::BrightYellow,
                HxToken::Crit => Ansi16Color::Red,
                HxToken::Info => Ansi16Color::Cyan,
            };
            TerminalResolvedColor::Ansi16(c)
        }
        TerminalColorCap::Monochrome => TerminalResolvedColor::MonochromeDefault,
    }
}

fn srgb_channel_luminance(c: u8) -> f64 {
    let v = f64::from(c) / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Computes WCAG 2.2 relative luminance `L in [0.0, 1.0]` for `rgb` (`O(1)`).
#[must_use]
pub fn relative_luminance(rgb: Rgb) -> f64 {
    0.2126 * srgb_channel_luminance(rgb.0)
        + 0.7152 * srgb_channel_luminance(rgb.1)
        + 0.0722 * srgb_channel_luminance(rgb.2)
}

/// Computes WCAG 2.2 contrast ratio `(L_lighter + 0.05) / (L_darker + 0.05)` (`O(1)`).
#[must_use]
pub fn contrast_ratio_f64(fg: Rgb, bg: Rgb) -> f64 {
    let l1 = relative_luminance(fg);
    let l2 = relative_luminance(bg);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (hi + 0.05) / (lo + 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contrast_audit_matches_all_44_v02_pairings() {
        // Every non-exempt pairing from `HexCore-UI-Reference/audit/contrast-audit.csv`.
        let cases: &[(HxTheme, HxToken, HxToken, f64)] = &[
            // Light theme (21 required pass pairs)
            (HxTheme::Light, HxToken::Text, HxToken::Canvas, 4.5),
            (HxTheme::Light, HxToken::Text, HxToken::Surface, 4.5),
            (HxTheme::Light, HxToken::Text, HxToken::Elev, 4.5),
            (HxTheme::Light, HxToken::Text, HxToken::Soft, 4.5),
            (HxTheme::Light, HxToken::Muted, HxToken::Canvas, 4.5),
            (HxTheme::Light, HxToken::Muted, HxToken::Surface, 4.5),
            (HxTheme::Light, HxToken::Muted, HxToken::Soft, 4.5),
            (HxTheme::Light, HxToken::PrimaryText, HxToken::Canvas, 4.5),
            (HxTheme::Light, HxToken::PrimaryText, HxToken::Surface, 4.5),
            (HxTheme::Light, HxToken::PrimaryText, HxToken::Soft, 4.5),
            (HxTheme::Light, HxToken::OnPrimary, HxToken::Primary, 4.5),
            (HxTheme::Light, HxToken::Ok, HxToken::Surface, 4.5),
            (HxTheme::Light, HxToken::Ok, HxToken::Canvas, 4.5),
            (HxTheme::Light, HxToken::Warn, HxToken::Surface, 4.5),
            (HxTheme::Light, HxToken::Crit, HxToken::Surface, 4.5),
            (HxTheme::Light, HxToken::Info, HxToken::Surface, 4.5),
            (HxTheme::Light, HxToken::Primary, HxToken::Surface, 3.0),
            (HxTheme::Light, HxToken::Amber, HxToken::Surface, 3.0),
            (HxTheme::Light, HxToken::Copper, HxToken::Surface, 3.0),
            (HxTheme::Light, HxToken::BorderStrong, HxToken::Surface, 3.0),
            (HxTheme::Light, HxToken::BorderStrong, HxToken::Canvas, 3.0),
            // Dark theme (21 required pass pairs)
            (HxTheme::Dark, HxToken::Text, HxToken::Canvas, 4.5),
            (HxTheme::Dark, HxToken::Text, HxToken::Surface, 4.5),
            (HxTheme::Dark, HxToken::Text, HxToken::Elev, 4.5),
            (HxTheme::Dark, HxToken::Text, HxToken::Soft, 4.5),
            (HxTheme::Dark, HxToken::Muted, HxToken::Canvas, 4.5),
            (HxTheme::Dark, HxToken::Muted, HxToken::Surface, 4.5),
            (HxTheme::Dark, HxToken::Muted, HxToken::Soft, 4.5),
            (HxTheme::Dark, HxToken::PrimaryText, HxToken::Canvas, 4.5),
            (HxTheme::Dark, HxToken::PrimaryText, HxToken::Surface, 4.5),
            (HxTheme::Dark, HxToken::PrimaryText, HxToken::Soft, 4.5),
            (HxTheme::Dark, HxToken::OnPrimary, HxToken::Primary, 4.5),
            (HxTheme::Dark, HxToken::Ok, HxToken::Surface, 4.5),
            (HxTheme::Dark, HxToken::Ok, HxToken::Canvas, 4.5),
            (HxTheme::Dark, HxToken::Warn, HxToken::Surface, 4.5),
            (HxTheme::Dark, HxToken::Crit, HxToken::Surface, 4.5),
            (HxTheme::Dark, HxToken::Info, HxToken::Surface, 4.5),
            (HxTheme::Dark, HxToken::Primary, HxToken::Surface, 3.0),
            (HxTheme::Dark, HxToken::Amber, HxToken::Surface, 3.0),
            (HxTheme::Dark, HxToken::Copper, HxToken::Surface, 3.0),
            (HxTheme::Dark, HxToken::BorderStrong, HxToken::Surface, 3.0),
            (HxTheme::Dark, HxToken::BorderStrong, HxToken::Canvas, 3.0),
        ];

        for &(theme, fg, bg, required) in cases {
            let ratio = contrast_ratio_f64(token_rgb(theme, fg), token_rgb(theme, bg));
            assert!(
                ratio >= required,
                "WCAG contrast regression for {:?} {:?} on {:?}: {:.2} < {:.2}",
                theme,
                fg,
                bg,
                ratio,
                required
            );
        }

        // Exempt decorative dividers (`border` on `canvas`) remain < 3.0 by design (`02-color-tokens.md`).
        let light_div = contrast_ratio_f64(
            token_rgb(HxTheme::Light, HxToken::Border),
            token_rgb(HxTheme::Light, HxToken::Canvas),
        );
        let dark_div = contrast_ratio_f64(
            token_rgb(HxTheme::Dark, HxToken::Border),
            token_rgb(HxTheme::Dark, HxToken::Canvas),
        );
        assert!(light_div > 1.3 && light_div < 2.0);
        assert!(dark_div > 1.7 && dark_div < 2.1);
    }

    #[test]
    fn emitted_css_and_terminal_capability_ladder_match_v02_reference() {
        let css = emit_tokens_css();
        assert!(css.contains(":root[data-theme=\"light\"]{"));
        assert!(css.contains("  --hx-primary-text: #9A5329;"));
        assert!(css.contains(":root[data-theme=\"dark\"]{"));
        assert!(css.contains("  --hx-canvas: #201A17;"));
        assert!(css.contains("  --hx-border-strong: #8F7A69;"));

        assert_eq!(
            detect_terminal_color_cap(true, Some("truecolor"), Some("xterm-256color")),
            TerminalColorCap::Monochrome
        );
        assert_eq!(
            detect_terminal_color_cap(false, Some("truecolor"), Some("xterm")),
            TerminalColorCap::Truecolor
        );
        assert_eq!(
            detect_terminal_color_cap(false, None, Some("xterm-256color")),
            TerminalColorCap::Ansi256
        );
        assert_eq!(
            detect_terminal_color_cap(false, None, Some("vt100")),
            TerminalColorCap::Ansi16
        );
        assert_eq!(
            resolve_terminal_color(HxTheme::Dark, HxToken::Primary, TerminalColorCap::Ansi256),
            TerminalResolvedColor::Indexed(179)
        );
        assert_eq!(
            resolve_terminal_color(HxTheme::Light, HxToken::Primary, TerminalColorCap::Ansi16),
            TerminalResolvedColor::Ansi16(Ansi16Color::Yellow)
        );
    }
}
