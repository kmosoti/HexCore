#![forbid(unsafe_code)]

//! Native Ratatui driving surface adapter (`hexcore tui`) rendering the
//! `HexCore UI Reference v0.2` 3-column warm-orange terminal layout (`~112x25`)
//! with 4-tier terminal color degradation (`Truecolor -> xterm-256 -> ANSI-16 -> Monochrome`)
//! over the shared Sans-I/O [`UiWorkspaceStore`] (`crates/hexcore-ui`).
//!
//! Zero direct dependencies on `hexcore-kernel`, `hexcore-runtime`, or sibling
//! adapters (`adapters/*`): preserves HexCore's inward-only hexagonal graph and
//! single-brain runtime ownership.
//!
//! Time complexity: `O(B_batch)` per event poll, `O(L_visible)` per frame render.
//! Space complexity: `O(M_cards)` bounded by `hexcore_ui::store::MAX_TIMELINE_CARDS`.

use std::env;
use std::io::{self, Stdout};
use std::time::Duration;

use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use hexcore_ports::surface::{EventStreamPort, SubmissionPort, TurnStatus, WorkflowStepState};
use hexcore_ui::{
    Ansi16Color, ComposerLane, HxTheme, HxToken, InspectorTab, NavSection, StatusTone,
    TerminalColorCap, TerminalResolvedColor, TimelineCard, UiConfig, UiWorkspaceStore,
    detect_terminal_color_cap, resolve_terminal_color,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::{Frame, Terminal};

/// Maximum retained transcript blocks in the TUI scrollback (`O(1)` amortized cap).
pub const MAX_UI_ENTRIES: usize = hexcore_ui::store::MAX_TIMELINE_CARDS;

/// Static header metadata supplied by the composition root (`hexcore-cli`).
#[derive(Debug, Clone)]
pub struct TuiConfig {
    pub work_item_id: u128,
    pub provider_label: String,
    pub model_label: String,
    pub posture_label: String,
    pub show_reasoning: bool,
}

/// Action returned by [`TuiApp::handle_key`] and [`TuiApp::handle_mouse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuiAction {
    Continue,
    Quit,
}

/// Braille spinner frames driven by `TuiApp::tick` when reduced motion is off.
const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Clickable UI hit-target rectangles recorded during `TuiApp::render` (`O(1)` lookup).
#[derive(Debug, Default, Clone, Copy)]
struct UiHitMap {
    transcript: Rect,
    btn_send: Rect,
    btn_abort: Option<Rect>,
    btn_reasoning: Rect,
    btn_quit: Rect,
    inline_approve: Option<Rect>,
    inline_reject: Option<Rect>,
    nav_rows: [Rect; 7],
    inspector_tabs: [Rect; 3],
}

fn rect_contains(r: Rect, col: u16, row: u16) -> bool {
    r.width > 0
        && r.height > 0
        && col >= r.x
        && col < r.x.saturating_add(r.width)
        && row >= r.y
        && row < r.y.saturating_add(r.height)
}

fn to_ratatui_color(theme: HxTheme, token: HxToken, cap: TerminalColorCap) -> Color {
    match resolve_terminal_color(theme, token, cap) {
        TerminalResolvedColor::Rgb(r, g, b) => Color::Rgb(r, g, b),
        TerminalResolvedColor::Indexed(idx) => Color::Indexed(idx),
        TerminalResolvedColor::Ansi16(c) => match c {
            Ansi16Color::Default => Color::Reset,
            Ansi16Color::Black => Color::Black,
            Ansi16Color::DarkGray => Color::DarkGray,
            Ansi16Color::Yellow => Color::Yellow,
            Ansi16Color::BrightYellow => Color::LightYellow,
            Ansi16Color::Green => Color::Green,
            Ansi16Color::Red => Color::Red,
            Ansi16Color::Cyan => Color::Cyan,
        },
        TerminalResolvedColor::MonochromeDefault => Color::Reset,
    }
}

/// Pure, testable Ratatui adapter delegating all state reduction to [`UiWorkspaceStore`].
#[derive(Debug)]
pub struct TuiApp {
    store: UiWorkspaceStore,
    hit_map: UiHitMap,
}

impl TuiApp {
    /// Initializes a 3-column `v0.2` TUI state bound to `cfg` with automatic terminal color detection.
    #[must_use]
    pub fn new(cfg: TuiConfig) -> Self {
        let no_color = env::var_os("NO_COLOR").is_some();
        let colorterm = env::var("COLORTERM").ok();
        let term = env::var("TERM").ok();
        let color_cap = detect_terminal_color_cap(no_color, colorterm.as_deref(), term.as_deref());
        Self::with_color_cap(cfg, color_cap)
    }

    /// Initializes a TUI state with an explicit [`TerminalColorCap`] (useful for deterministic tests).
    #[must_use]
    pub fn with_color_cap(cfg: TuiConfig, color_cap: TerminalColorCap) -> Self {
        let ui_cfg = UiConfig {
            work_item_id: cfg.work_item_id,
            connection_label: String::from("Connected"),
            provider_label: cfg.provider_label,
            model_label: cfg.model_label,
            posture_label: cfg.posture_label,
            vram_label: String::from("2.1 / 4.0 GB"),
            show_reasoning: cfg.show_reasoning,
            color_cap,
        };
        Self {
            store: UiWorkspaceStore::new(ui_cfg),
            hit_map: UiHitMap::default(),
        }
    }

    /// Read-only access to the underlying [`UiWorkspaceStore`] (`O(1)`).
    #[must_use]
    pub const fn store(&self) -> &UiWorkspaceStore {
        &self.store
    }

    /// Mutable access to the underlying [`UiWorkspaceStore`] (`O(1)`).
    pub fn store_mut(&mut self) -> &mut UiWorkspaceStore {
        &mut self.store
    }

    /// Advances the deterministic animation tick counter (`O(1)`).
    pub fn tick(&mut self) {
        self.store.tick();
    }

    /// Drains up to `max_batch` monotonic deltas from `stream` into `UiWorkspaceStore` (`O(max_batch)`).
    pub fn poll_events(&mut self, stream: &mut dyn EventStreamPort, max_batch: usize) {
        self.store.poll_events(stream, max_batch);
    }

    /// Processes a single terminal key event and submits typed requests via `sub` (`O(1)`).
    pub fn handle_key(&mut self, key: KeyEvent, sub: &mut dyn SubmissionPort) -> TuiAction {
        if key.kind != KeyEventKind::Press {
            return TuiAction::Continue;
        }

        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('q') => return TuiAction::Quit,
                KeyCode::Char('r') => {
                    self.store.toggle_reasoning();
                    return TuiAction::Continue;
                }
                KeyCode::Char('c') => {
                    if self.store.turn_status == TurnStatus::Active {
                        self.store.submit_abort(sub);
                        return TuiAction::Continue;
                    }
                    return TuiAction::Quit;
                }
                KeyCode::Char('f') if self.store.turn_status == TurnStatus::Active => {
                    self.store
                        .submit_composer(sub, Some(ComposerLane::FollowUp));
                    return TuiAction::Continue;
                }
                KeyCode::Enter => {
                    self.store.submit_composer(sub, None);
                    return TuiAction::Continue;
                }
                _ => {}
            }
        }

        // Inline Approval Required card shortcuts (`y` / `n`) whencomposer input is empty
        if let Some((turn_id, _, _)) = self.store.active_approval()
            && self.store.composer_input.is_empty()
        {
            match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    self.store.submit_resolve_park(sub, turn_id, true, None);
                    return TuiAction::Continue;
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    self.store.submit_resolve_park(sub, turn_id, false, None);
                    return TuiAction::Continue;
                }
                _ => {}
            }
        }

        match key.code {
            KeyCode::Esc => {
                if self.store.turn_status == TurnStatus::Active {
                    self.store.submit_abort(sub);
                } else {
                    self.store.composer_input.clear();
                }
            }
            KeyCode::Enter => {
                self.store.submit_composer(sub, None);
            }
            KeyCode::Backspace => {
                self.store.composer_input.pop();
            }
            KeyCode::Tab => {
                self.store.inspector_tab = match self.store.inspector_tab {
                    InspectorTab::Execution => InspectorTab::Resources,
                    InspectorTab::Resources => InspectorTab::Events,
                    InspectorTab::Events => InspectorTab::Execution,
                };
            }
            KeyCode::PageUp => {
                self.store.auto_scroll = false;
                self.store.scroll_offset = self.store.scroll_offset.saturating_sub(8);
            }
            KeyCode::PageDown => {
                self.store.scroll_offset = self.store.scroll_offset.saturating_add(8);
            }
            KeyCode::Up => {
                self.store.auto_scroll = false;
                self.store.scroll_offset = self.store.scroll_offset.saturating_sub(1);
            }
            KeyCode::Down => {
                self.store.scroll_offset = self.store.scroll_offset.saturating_add(1);
            }
            KeyCode::End => {
                self.store.auto_scroll = true;
            }
            KeyCode::Char(c) => {
                self.store.composer_input.push(c);
            }
            _ => {}
        }
        TuiAction::Continue
    }

    /// Processes a terminal mouse event (clicks on nav/tabs/buttons/inline approval + wheel scroll) (`O(1)`).
    pub fn handle_mouse(&mut self, mouse: MouseEvent, sub: &mut dyn SubmissionPort) -> TuiAction {
        let col = mouse.column;
        let row = mouse.row;
        match mouse.kind {
            MouseEventKind::ScrollUp => {
                if rect_contains(self.hit_map.transcript, col, row) {
                    self.store.auto_scroll = false;
                    self.store.scroll_offset = self.store.scroll_offset.saturating_sub(3);
                }
            }
            MouseEventKind::ScrollDown => {
                if rect_contains(self.hit_map.transcript, col, row) {
                    self.store.scroll_offset = self.store.scroll_offset.saturating_add(3);
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if rect_contains(self.hit_map.btn_quit, col, row) {
                    return TuiAction::Quit;
                }
                if rect_contains(self.hit_map.btn_reasoning, col, row) {
                    self.store.toggle_reasoning();
                    return TuiAction::Continue;
                }
                if let Some((turn_id, _, _)) = self.store.active_approval() {
                    if self
                        .hit_map
                        .inline_approve
                        .is_some_and(|r| rect_contains(r, col, row))
                    {
                        self.store.submit_resolve_park(sub, turn_id, true, None);
                        return TuiAction::Continue;
                    }
                    if self
                        .hit_map
                        .inline_reject
                        .is_some_and(|r| rect_contains(r, col, row))
                    {
                        self.store.submit_resolve_park(sub, turn_id, false, None);
                        return TuiAction::Continue;
                    }
                }
                if self
                    .hit_map
                    .btn_abort
                    .is_some_and(|r| rect_contains(r, col, row))
                {
                    self.store.submit_abort(sub);
                    return TuiAction::Continue;
                }
                if rect_contains(self.hit_map.btn_send, col, row) {
                    self.store.submit_composer(sub, None);
                    return TuiAction::Continue;
                }
                for (idx, nav_rect) in self.hit_map.nav_rows.iter().enumerate() {
                    if rect_contains(*nav_rect, col, row) {
                        self.store.nav_section = NavSection::ALL[idx];
                        return TuiAction::Continue;
                    }
                }
                for (idx, tab_rect) in self.hit_map.inspector_tabs.iter().enumerate() {
                    if rect_contains(*tab_rect, col, row) {
                        self.store.inspector_tab = InspectorTab::ALL[idx];
                        return TuiAction::Continue;
                    }
                }
            }
            _ => {}
        }
        TuiAction::Continue
    }

    fn style_fg(&self, tok: HxToken) -> Style {
        let fg = to_ratatui_color(
            self.store.prefs.resolved_theme,
            tok,
            self.store.prefs.color_cap,
        );
        Style::default().fg(fg)
    }

    fn style_selected(&self) -> Style {
        if self.store.prefs.color_cap == TerminalColorCap::Monochrome {
            Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
        } else {
            let fg = to_ratatui_color(
                self.store.prefs.resolved_theme,
                HxToken::OnPrimary,
                self.store.prefs.color_cap,
            );
            let bg = to_ratatui_color(
                self.store.prefs.resolved_theme,
                HxToken::Primary,
                self.store.prefs.color_cap,
            );
            Style::default().fg(fg).bg(bg).add_modifier(Modifier::BOLD)
        }
    }

    /// Renders the `HexCore UI Reference v0.2` 3-column layout (`tui-dark.html` / `tui-light.html`),
    /// adapting cleanly to narrow terminals (`< 88` cols) (`O(L_visible)`).
    pub fn render(&mut self, frame: &mut Frame<'_>) {
        let area = frame.area();
        let theme = self.store.prefs.resolved_theme;
        let cap = self.store.prefs.color_cap;

        if cap != TerminalColorCap::Monochrome && cap != TerminalColorCap::Ansi16 {
            let canvas_bg = to_ratatui_color(theme, HxToken::Canvas, cap);
            let text_fg = to_ratatui_color(theme, HxToken::Text, cap);
            frame.render_widget(
                Block::default().style(Style::default().bg(canvas_bg).fg(text_fg)),
                area,
            );
        }

        let outer_rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(2),
                Constraint::Min(8),
                Constraint::Length(1),
            ])
            .split(area);

        self.hit_map = UiHitMap::default();
        self.render_header(frame, outer_rows[0]);

        if outer_rows[1].width >= 88 {
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Length(21),
                    Constraint::Min(40),
                    Constraint::Length(27),
                ])
                .split(outer_rows[1]);
            self.render_left_nav(frame, cols[0]);
            self.render_center_column(frame, cols[1]);
            self.render_right_inspector(frame, cols[2]);
        } else {
            self.render_center_column(frame, outer_rows[1]);
        }

        self.render_footer(frame, outer_rows[2]);
    }

    fn render_header(&mut self, frame: &mut Frame<'_>, rect: Rect) {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Min(28),
                Constraint::Length(12),
                Constraint::Length(8),
            ])
            .split(rect);
        self.hit_map.btn_reasoning = cols[1];
        self.hit_map.btn_quit = cols[2];

        let state_badge = match self.store.turn_status {
            TurnStatus::Active => {
                if self.store.prefs.reduced_motion {
                    Span::styled(" [~] ACTIVE ", self.style_selected())
                } else {
                    let spin =
                        SPINNER_FRAMES[(self.store.tick_count as usize / 2) % SPINNER_FRAMES.len()];
                    Span::styled(format!(" {spin} ACTIVE "), self.style_selected())
                }
            }
            TurnStatus::Parked => Span::styled(
                " (warn) PARKED ",
                self.style_fg(HxToken::Warn).add_modifier(Modifier::BOLD),
            ),
            TurnStatus::Interrupted => Span::styled(
                " (err) STOPPED ",
                self.style_fg(HxToken::Crit).add_modifier(Modifier::BOLD),
            ),
            TurnStatus::Idle | TurnStatus::Sealed => {
                Span::styled(" ● Connected ", self.style_fg(HxToken::Ok))
            }
        };

        let dag_state = if self.store.turn_status == TurnStatus::Active {
            self.store.active_workflow.as_str()
        } else {
            "Idle"
        };

        let line = Line::from(vec![
            Span::styled(
                " HexCore ",
                self.style_fg(HxToken::PrimaryText)
                    .add_modifier(Modifier::BOLD),
            ),
            state_badge,
            Span::styled(
                format!(
                    "| Model: {} | KV Z1 {}% Z2 {}% Z3 {}% | DAG: {dag_state}",
                    self.store.cfg.model_label,
                    self.store.runtime.kv_z1_pct,
                    self.store.runtime.kv_z2_pct,
                    self.store.runtime.kv_z3_pct,
                ),
                self.style_fg(HxToken::Text),
            ),
        ]);
        let divider_style = self.style_fg(HxToken::Border);
        let rule = "─".repeat(cols[0].width as usize);
        let header_para = Paragraph::new(vec![line, Line::from(Span::styled(rule, divider_style))]);
        frame.render_widget(header_para, cols[0]);

        let think_label = if self.store.show_reasoning {
            "[Think: ON]"
        } else {
            "[Think:OFF]"
        };
        let think_style = if self.store.show_reasoning {
            self.style_fg(HxToken::Ok).add_modifier(Modifier::BOLD)
        } else {
            self.style_fg(HxToken::Muted)
        };
        frame.render_widget(
            Paragraph::new(vec![
                Line::from(Span::styled(think_label, think_style)),
                Line::from(Span::styled(
                    "─".repeat(cols[1].width as usize),
                    divider_style,
                )),
            ]),
            cols[1],
        );

        frame.render_widget(
            Paragraph::new(vec![
                Line::from(Span::styled(
                    " [Quit] ",
                    self.style_fg(HxToken::Crit).add_modifier(Modifier::BOLD),
                )),
                Line::from(Span::styled(
                    "─".repeat(cols[2].width as usize),
                    divider_style,
                )),
            ]),
            cols[2],
        );
    }

    fn render_left_nav(&mut self, frame: &mut Frame<'_>, rect: Rect) {
        let block = Block::default()
            .borders(Borders::RIGHT)
            .border_style(self.style_fg(HxToken::Border));
        let inner = block.inner(rect);
        frame.render_widget(block, rect);

        let mut lines = Vec::with_capacity(inner.height as usize);
        for (idx, section) in NavSection::ALL.into_iter().enumerate() {
            if idx < 7 && (idx as u16) < inner.height {
                self.hit_map.nav_rows[idx] = Rect {
                    x: inner.x,
                    y: inner.y + idx as u16,
                    width: inner.width,
                    height: 1,
                };
            }
            let selected = self.store.nav_section == section;
            let prefix = if selected { "> " } else { "  " };
            let suffix = if section == NavSection::Conversations {
                format!(" {:>2}", self.store.conversation_count)
            } else {
                String::new()
            };
            let raw = format!("{prefix}{}{suffix}", section.label());
            let padded = format!("{raw:<width$}", width = inner.width as usize);
            let style = if selected {
                self.style_selected()
            } else {
                self.style_fg(HxToken::Text)
            };
            lines.push(Line::from(Span::styled(padded, style)));
        }

        let used = lines.len();
        let total_rows = inner.height as usize;
        if total_rows > used + 5 {
            for _ in 0..(total_rows - used - 5) {
                lines.push(Line::from(""));
            }
            lines.push(Line::from(Span::styled(
                " System health",
                self.style_fg(HxToken::Text).add_modifier(Modifier::BOLD),
            )));
            let health_line = if self.store.runtime.healthy && self.store.runtime.connected {
                Span::styled(" [ok] Healthy", self.style_fg(HxToken::Ok))
            } else {
                Span::styled(" (warn) Stale", self.style_fg(HxToken::Warn))
            };
            lines.push(Line::from(health_line));
            lines.push(Line::from(Span::styled(
                format!(" KV cache {}%", self.store.runtime.kv_total_pct),
                self.style_fg(HxToken::Muted),
            )));
            lines.push(Line::from(Span::styled(
                format!(" VRAM {}", self.store.runtime.vram_label),
                self.style_fg(HxToken::Muted),
            )));
        }

        frame.render_widget(Paragraph::new(lines), inner);
    }

    fn render_center_column(&mut self, frame: &mut Frame<'_>, rect: Rect) {
        let has_approval = self.store.active_approval().is_some();
        let approval_height = if has_approval { 3 } else { 0 };
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Min(4),
                Constraint::Length(approval_height),
                Constraint::Length(3),
            ])
            .split(rect);

        self.hit_map.transcript = rows[1];

        let ws_header = Line::from(vec![
            Span::styled(
                format!(" Workspace: {} ", self.store.active_workflow.as_str()),
                self.style_fg(HxToken::PrimaryText)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("· Lane: {}", self.store.composer_lane.label()),
                self.style_fg(HxToken::Muted),
            ),
        ]);
        frame.render_widget(Paragraph::new(ws_header), rows[0]);

        // Conversation timeline
        let mut lines: Vec<Line<'_>> = Vec::new();
        let stream_cursor = !self.store.prefs.reduced_motion
            && self.store.turn_status == TurnStatus::Active
            && (self.store.tick_count / 4).is_multiple_of(2);

        for card in &self.store.cards {
            match card {
                TimelineCard::Message {
                    is_user,
                    author_label,
                    age_label,
                    body,
                    reasoning,
                    streaming,
                    ..
                } => {
                    let role_style = if *is_user {
                        self.style_fg(HxToken::Text).add_modifier(Modifier::BOLD)
                    } else {
                        self.style_fg(HxToken::PrimaryText)
                            .add_modifier(Modifier::BOLD)
                    };
                    lines.push(Line::from(vec![
                        Span::styled(format!(" {} ", author_label.to_uppercase()), role_style),
                        Span::styled(age_label.clone(), self.style_fg(HxToken::Muted)),
                    ]));
                    if self.store.show_reasoning
                        && let Some(r) = reasoning
                        && !r.is_empty()
                    {
                        for rl in r.lines() {
                            lines.push(Line::from(Span::styled(
                                format!("   thinking: {rl}"),
                                self.style_fg(HxToken::Muted),
                            )));
                        }
                    }
                    let body_lines: Vec<&str> = body.lines().collect();
                    let last_idx = body_lines.len().saturating_sub(1);
                    for (i, bl) in body_lines.into_iter().enumerate() {
                        let mut spans =
                            vec![Span::styled(format!(" {bl}"), self.style_fg(HxToken::Text))];
                        if *streaming && stream_cursor && i == last_idx {
                            spans.push(Span::styled("▍", self.style_fg(HxToken::Primary)));
                        }
                        lines.push(Line::from(spans));
                    }
                    lines.push(Line::from(""));
                }
                TimelineCard::WorkflowExecution {
                    title,
                    pct,
                    steps,
                    status_line,
                    ..
                } => {
                    lines.push(Line::from(Span::styled(
                        format!("   Workflow DAG · {title} ({pct}%)"),
                        self.style_fg(HxToken::Text).add_modifier(Modifier::BOLD),
                    )));
                    let mut step_spans = vec![Span::raw("   ")];
                    for (i, s) in steps.iter().enumerate() {
                        if i > 0 {
                            step_spans.push(Span::styled(" > ", self.style_fg(HxToken::Muted)));
                        }
                        let (m, st) = match s.state {
                            WorkflowStepState::Done => ("[x]", self.style_fg(HxToken::Ok)),
                            WorkflowStepState::Active => (
                                "[~]",
                                self.style_fg(HxToken::PrimaryText)
                                    .add_modifier(Modifier::BOLD),
                            ),
                            WorkflowStepState::Queued => ("[ ]", self.style_fg(HxToken::Muted)),
                        };
                        step_spans.push(Span::styled(format!("{m} {}", s.label), st));
                    }
                    lines.push(Line::from(step_spans));
                    lines.push(Line::from(Span::styled(
                        format!("   {status_line}"),
                        self.style_fg(HxToken::Muted),
                    )));
                    lines.push(Line::from(""));
                }
                TimelineCard::Evidence { title, summary, .. } => {
                    lines.push(Line::from(vec![
                        Span::styled(
                            " EVIDENCE  ",
                            self.style_fg(HxToken::Info).add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(format!("{title} · {summary}"), self.style_fg(HxToken::Text)),
                    ]));
                    lines.push(Line::from(""));
                }
                TimelineCard::ApprovalRequired {
                    question,
                    consequence,
                    ..
                } => {
                    lines.push(Line::from(Span::styled(
                        " APPROVAL REQUIRED",
                        self.style_fg(HxToken::PrimaryText)
                            .add_modifier(Modifier::BOLD),
                    )));
                    lines.push(Line::from(Span::styled(
                        format!(" {question}"),
                        self.style_fg(HxToken::Text),
                    )));
                    lines.push(Line::from(Span::styled(
                        format!(" {consequence}"),
                        self.style_fg(HxToken::Muted),
                    )));
                }
                TimelineCard::SystemNotice { text, .. } => {
                    lines.push(Line::from(Span::styled(
                        format!(" {text}"),
                        self.style_fg(HxToken::Muted),
                    )));
                    lines.push(Line::from(""));
                }
            }
        }

        let inner_h = rows[1].height as usize;
        let max_scroll = lines.len().saturating_sub(inner_h) as u16;
        let scroll = if self.store.auto_scroll {
            max_scroll
        } else {
            (self.store.scroll_offset as u16).min(max_scroll)
        };
        frame.render_widget(
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .scroll((scroll, 0)),
            rows[1],
        );

        // Inline Approval Action Row (`[y] Approve   [n] Reject` — `tui-dark.html` spec)
        if let Some((_, _, question)) = self.store.active_approval() {
            let q_short = question.to_owned();
            let app_cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
                .split(rows[2]);
            self.hit_map.inline_approve = Some(app_cols[0]);
            self.hit_map.inline_reject = Some(app_cols[1]);

            frame.render_widget(
                Paragraph::new(vec![
                    Line::from(Span::styled(
                        format!(" Approval required: {q_short}"),
                        self.style_fg(HxToken::PrimaryText)
                            .add_modifier(Modifier::BOLD),
                    )),
                    Line::from(Span::styled(" [y] Approve ✓ ", self.style_selected())),
                ]),
                app_cols[0],
            );
            frame.render_widget(
                Paragraph::new(vec![
                    Line::from(Span::styled(
                        " PolicyGate Confirm ",
                        self.style_fg(HxToken::Warn),
                    )),
                    Line::from(Span::styled(
                        " [n] Reject ✕ ",
                        self.style_fg(HxToken::Text).add_modifier(Modifier::BOLD),
                    )),
                ]),
                app_cols[1],
            );
        }

        // Bottom lane-aware prompt & Send/Steer/Stop controls
        let is_active = self.store.turn_status == TurnStatus::Active;
        let input_cols = if is_active {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Min(16),
                    Constraint::Length(10),
                    Constraint::Length(8),
                ])
                .split(rows[3])
        } else {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Min(16), Constraint::Length(10)])
                .split(rows[3])
        };
        self.hit_map.btn_send = input_cols[1];
        if is_active {
            self.hit_map.btn_abort = Some(input_cols[2]);
        }

        let placeholder = if self.store.composer_input.is_empty() {
            "> Ask a follow-up, request a change, or steer…"
        } else {
            ""
        };
        let prompt_text = if self.store.composer_input.is_empty() {
            Line::from(Span::styled(placeholder, self.style_fg(HxToken::Muted)))
        } else {
            Line::from(Span::styled(
                format!("> {}▏", self.store.composer_input),
                self.style_fg(HxToken::Text),
            ))
        };
        frame.render_widget(
            Paragraph::new(prompt_text).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(self.style_fg(HxToken::BorderStrong)),
            ),
            input_cols[0],
        );

        let send_lbl = if is_active { " Steer " } else { " Send " };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(send_lbl, self.style_selected()))).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(self.style_fg(HxToken::Primary)),
            ),
            input_cols[1],
        );
        if is_active {
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    " Stop ",
                    self.style_fg(HxToken::Crit).add_modifier(Modifier::BOLD),
                )))
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(self.style_fg(HxToken::BorderStrong)),
                ),
                input_cols[2],
            );
        }
    }

    fn render_right_inspector(&mut self, frame: &mut Frame<'_>, rect: Rect) {
        let block = Block::default()
            .borders(Borders::LEFT)
            .border_style(self.style_fg(HxToken::Border));
        let inner = block.inner(rect);
        frame.render_widget(block, rect);

        let tab_w = (inner.width / 3).max(1);
        for (i, slot) in self.hit_map.inspector_tabs.iter_mut().enumerate() {
            *slot = Rect {
                x: inner.x + (i as u16) * tab_w,
                y: inner.y,
                width: tab_w,
                height: 1,
            };
        }

        let mut tab_spans = Vec::new();
        for (i, tab) in InspectorTab::ALL.into_iter().enumerate() {
            if i > 0 {
                tab_spans.push(Span::raw(" "));
            }
            let st = if self.store.inspector_tab == tab {
                self.style_fg(HxToken::PrimaryText)
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
            } else {
                self.style_fg(HxToken::Muted)
            };
            tab_spans.push(Span::styled(tab.label(), st));
        }

        let mut lines = vec![Line::from(tab_spans), Line::from("")];
        let pct = self.store.runtime.progress_pct;
        let filled = ((u16::from(pct) * 12) / 100) as usize;
        let bar_str = format!(
            "[{}{}]",
            "#".repeat(filled.min(12)),
            "-".repeat(12usize.saturating_sub(filled.min(12)))
        );

        match self.store.inspector_tab {
            InspectorTab::Execution => {
                let run_lbl = if self.store.turn_status == TurnStatus::Active {
                    format!("Running {pct}%")
                } else {
                    format!("{:?} {pct}%", self.store.turn_status)
                };
                lines.push(Line::from(Span::styled(
                    run_lbl,
                    self.style_fg(HxToken::Text).add_modifier(Modifier::BOLD),
                )));
                lines.push(Line::from(Span::styled(
                    bar_str,
                    self.style_fg(HxToken::PrimaryText),
                )));
                lines.push(Line::from(Span::styled(
                    format!("Started {}", self.store.runtime.started_label),
                    self.style_fg(HxToken::Muted),
                )));
                lines.push(Line::from(Span::styled(
                    format!("ETA     {}", self.store.runtime.eta_label),
                    self.style_fg(HxToken::Muted),
                )));
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "DAG",
                    self.style_fg(HxToken::Text).add_modifier(Modifier::BOLD),
                )));
                let dag_steps = if self.store.active_steps.is_empty() {
                    vec![
                        ("Plan", WorkflowStepState::Done),
                        ("Analyze", WorkflowStepState::Queued),
                        ("Validate", WorkflowStepState::Queued),
                    ]
                } else {
                    self.store
                        .active_steps
                        .iter()
                        .map(|s| (s.label.as_str(), s.state))
                        .collect()
                };
                for (name, st) in dag_steps {
                    let (mark, style) = match st {
                        WorkflowStepState::Done => ("[x]", self.style_fg(HxToken::Ok)),
                        WorkflowStepState::Active => ("[~]", self.style_selected()),
                        WorkflowStepState::Queued => ("[ ]", self.style_fg(HxToken::Muted)),
                    };
                    lines.push(Line::from(Span::styled(format!("{mark} {name}"), style)));
                }
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "Runtime",
                    self.style_fg(HxToken::Text).add_modifier(Modifier::BOLD),
                )));
                lines.push(Line::from(Span::styled(
                    format!("Turn     #{}", self.store.runtime.turn_number),
                    self.style_fg(HxToken::Text),
                )));
                lines.push(Line::from(Span::styled(
                    format!("Tokens   {}", self.store.runtime.total_tokens),
                    self.style_fg(HxToken::Text),
                )));
                lines.push(Line::from(Span::styled(
                    format!("KV cache {}%", self.store.runtime.kv_total_pct),
                    self.style_fg(HxToken::Amber),
                )));
            }
            InspectorTab::Resources => {
                lines.push(Line::from(Span::styled(
                    "Three-Zone KV",
                    self.style_fg(HxToken::Text).add_modifier(Modifier::BOLD),
                )));
                lines.push(Line::from(format!(
                    "Zone 1   {}%",
                    self.store.runtime.kv_z1_pct
                )));
                lines.push(Line::from(format!(
                    "Zone 2   {}%",
                    self.store.runtime.kv_z2_pct
                )));
                lines.push(Line::from(format!(
                    "Zone 3   {}%",
                    self.store.runtime.kv_z3_pct
                )));
                lines.push(Line::from(format!(
                    "VRAM     {}",
                    self.store.runtime.vram_label
                )));
            }
            InspectorTab::Events => {
                lines.push(Line::from(Span::styled(
                    "Events",
                    self.style_fg(HxToken::Text).add_modifier(Modifier::BOLD),
                )));
                for ev in self.store.recent_events.iter().take(10) {
                    let st = match ev.tone {
                        StatusTone::Ok => self.style_fg(HxToken::Ok),
                        StatusTone::Warn | StatusTone::Attention => self.style_fg(HxToken::Warn),
                        StatusTone::Crit => self.style_fg(HxToken::Crit),
                        StatusTone::Running => self.style_fg(HxToken::PrimaryText),
                        _ => self.style_fg(HxToken::Info),
                    };
                    lines.push(Line::from(Span::styled(format!("* {}", ev.text), st)));
                }
            }
        }

        frame.render_widget(Paragraph::new(lines), inner);
    }

    fn render_footer(&self, frame: &mut Frame<'_>, rect: Rect) {
        let default_hints = " Ctrl+Enter Submit | /flow <name> | Tab Inspector | Up/Down Scroll | Esc Cancel | Ctrl+Q Quit";
        let text = self.store.status_notice.as_deref().unwrap_or(default_hints);
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                text,
                self.style_fg(HxToken::Muted),
            ))),
            rect,
        );
    }
}

struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;
        Ok(Self { terminal })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(
            self.terminal.backend_mut(),
            DisableMouseCapture,
            LeaveAlternateScreen
        );
        let _ = self.terminal.show_cursor();
    }
}

/// Runs the interactive Ratatui event loop over `sub` and `stream` until the user quits.
pub fn run_tui<S, E>(cfg: TuiConfig, sub: &mut S, stream: &mut E) -> io::Result<()>
where
    S: SubmissionPort,
    E: EventStreamPort,
{
    let mut guard = TerminalGuard::enter()?;
    let mut app = TuiApp::new(cfg);

    loop {
        app.tick();
        app.poll_events(stream, 32);
        guard.terminal.draw(|frame| app.render(frame))?;

        if event::poll(Duration::from_millis(33))? {
            match event::read()? {
                Event::Key(key) if app.handle_key(key, sub) == TuiAction::Quit => break,
                Event::Mouse(mouse) if app.handle_mouse(mouse, sub) == TuiAction::Quit => break,
                _ => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use hexcore_ports::surface::{
        BoundedSurfaceQueue, SubmissionKind, SurfaceEvent, TurnId, WorkItemId,
    };
    use ratatui::backend::TestBackend;

    use super::*;

    fn sample_cfg() -> TuiConfig {
        TuiConfig {
            work_item_id: 7,
            provider_label: String::from("fireworks"),
            model_label: String::from("nemotron-30b"),
            posture_label: String::from("workspace-readonly"),
            show_reasoning: true,
        }
    }

    #[test]
    fn tui_renders_v02_three_column_layout_and_handles_inline_approval() {
        let wi = WorkItemId(7);
        let mut queue = BoundedSurfaceQueue::new(wi, 8, 32);
        let mut app = TuiApp::with_color_cap(sample_cfg(), TerminalColorCap::Truecolor);

        for c in ['h', 'i'] {
            app.handle_key(KeyEvent::from(KeyCode::Char(c)), &mut queue);
        }
        assert_eq!(
            app.handle_key(KeyEvent::from(KeyCode::Enter), &mut queue),
            TuiAction::Continue
        );
        let sub = queue.pop_immediate_or_control().expect("NewTurn queued");
        assert!(matches!(sub.kind, SubmissionKind::NewTurn { ref text, .. } if text == "hi"));

        queue.push_event(SurfaceEvent::TurnStarted { turn_id: TurnId(1) });
        queue.push_event(SurfaceEvent::ReasoningDelta {
            turn_id: TurnId(1),
            delta: String::from("checking invariants"),
        });
        queue.push_event(SurfaceEvent::TextDelta {
            turn_id: TurnId(1),
            delta: String::from("ready to proceed"),
        });
        app.poll_events(&mut queue, 16);
        assert_eq!(app.store().turn_status, TurnStatus::Active);

        // Render at v0.2 reference width (112 x 25) and verify all 3 columns appear!
        let backend = TestBackend::new(112, 25);
        let mut term = Terminal::new(backend).expect("test terminal");
        term.draw(|f| app.render(f)).expect("render active");
        let active_buf: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(active_buf.contains("HexCore"));
        assert!(active_buf.contains("> Overview"));
        assert!(active_buf.contains("Execution"));
        assert!(active_buf.contains("ready to proceed"));

        // Emit TurnParked with SHA-256 digest and verify inline `[y] Approve` works
        let digest = [0x42u8; 32];
        queue.sync_from_ledger(
            TurnStatus::Parked,
            Some(TurnId(1)),
            &hexcore_ports::surface::SessionLedger::new(wi),
        );
        queue.push_event(SurfaceEvent::TurnParked {
            turn_id: TurnId(1),
            reason_summary: String::from("allow patch_apply on src/lib.rs?"),
            prompt_digest: Some(digest),
        });
        app.poll_events(&mut queue, 16);
        assert_eq!(app.store().turn_status, TurnStatus::Parked);

        term.draw(|f| app.render(f)).expect("render parked");
        let parked_buf: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(parked_buf.contains("APPROVAL REQUIRED"));
        assert!(parked_buf.contains("[y] Approve"));

        app.handle_key(KeyEvent::from(KeyCode::Char('y')), &mut queue);
        let resolve = queue
            .pop_immediate_or_control()
            .expect("ResolvePark queued");
        assert_eq!(
            resolve.kind,
            SubmissionKind::ResolvePark {
                turn_id: TurnId(1),
                approved: true,
                approved_digest: Some(digest),
                note: None,
            }
        );

        queue.push_event(SurfaceEvent::TurnFinished {
            turn_id: TurnId(1),
            status: TurnStatus::Sealed,
        });
        app.poll_events(&mut queue, 16);
        assert_eq!(app.store().turn_status, TurnStatus::Sealed);
    }

    #[test]
    fn tui_mouse_clicks_spinner_and_monochrome_fallback_work() {
        let wi = WorkItemId(7);
        let mut queue = BoundedSurfaceQueue::new(wi, 8, 32);
        let mut app = TuiApp::with_color_cap(sample_cfg(), TerminalColorCap::Monochrome);
        let backend = TestBackend::new(112, 26);
        let mut term = Terminal::new(backend).expect("test terminal");

        term.draw(|f| app.render(f)).expect("initial render");
        assert!(app.store().show_reasoning);

        let click = |r: Rect| MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: r.x + 1,
            row: r.y,
            modifiers: KeyModifiers::NONE,
        };
        assert_eq!(
            app.handle_mouse(click(app.hit_map.btn_reasoning), &mut queue),
            TuiAction::Continue
        );
        assert!(!app.store().show_reasoning);

        for c in "ping".chars() {
            app.handle_key(KeyEvent::from(KeyCode::Char(c)), &mut queue);
        }
        let send_rect = app.hit_map.btn_send;
        let send_click = MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: send_rect.x + 1,
            row: send_rect.y + 1,
            modifiers: KeyModifiers::NONE,
        };
        assert_eq!(
            app.handle_mouse(send_click, &mut queue),
            TuiAction::Continue
        );
        let sub = queue.pop_immediate_or_control().expect("NewTurn via click");
        assert!(matches!(sub.kind, SubmissionKind::NewTurn { ref text, .. } if text == "ping"));

        queue.push_event(SurfaceEvent::TurnStarted { turn_id: TurnId(1) });
        app.poll_events(&mut queue, 8);
        app.tick();
        app.tick();
        term.draw(|f| app.render(f)).expect("active spinner render");
        let active_buf: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(active_buf.contains("ACTIVE"));

        assert_eq!(
            app.handle_mouse(click(app.hit_map.btn_quit), &mut queue),
            TuiAction::Quit
        );
    }
}
