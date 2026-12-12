#![forbid(unsafe_code)]

//! Disjoint Sans-I/O Universal Interface (`hexcore-ui`) core.
//!
//! Completely decoupled from `hexcore-runtime` and external UI toolkits:
//! - [`tokens`]: Single-source `v0.2` W3C Design Tokens (`17` semantic tokens across
//!   Light & Dark), CSS custom-property emitter, 4-tier terminal color degradation
//!   (`Truecolor -> xterm-256 -> ANSI-16 -> Monochrome`), and automated WCAG 2.2 AA
//!   contrast verification over all 44 audited foreground/background pairs.
//! - [`fenwick`]: `O(log N)` Fenwick-tree virtualized timeline viewport index for
//!   both terminal character rows and CSS pixel heights.
//! - [`store`]: Pure Sans-I/O [`store::UiWorkspaceStore`] driving all 3 screens
//!   (Desktop `1280x880`, Mobile PWA `390x844`, Terminal TUI `112x25`), 9 interaction
//!   states, comfort preferences, and lane-aware composer strictly over
//!   `hexcore_ports::surface::{SubmissionPort, EventStreamPort}`.
//! - [`view`]: Renderer-agnostic 14-component catalog (`03-components.md`) and
//!   additive [`hexcore_ports::seam::UiViewSeam`] extension projections over
//!   [`hexcore_ports::seam::SeamDirectory`].

pub mod fenwick;
pub mod store;
pub mod tokens;
pub mod view;

pub use fenwick::{FenwickViewport, VisibleRange};
pub use store::{
    ComfortPrefs, ComposerLane, DensityMode, InspectorSheetState, InspectorTab, InteractionState,
    MobileTab, NavSection, RecentEventRow, RuntimeStateSummary, StageTab, StatusTone, ThemePref,
    TimelineCard, UiConfig, UiWorkspaceStore,
};
pub use tokens::{
    Ansi16Color, HxTheme, HxToken, Rgb, TerminalColorCap, TerminalResolvedColor,
    contrast_ratio_f64, detect_terminal_color_cap, emit_tokens_css, resolve_terminal_color,
    token_hex, token_rgb,
};
pub use view::{
    HxComponent, UiProjectionContext, WorkspaceProjection, mount_default_ui_seams,
    project_workspace,
};
