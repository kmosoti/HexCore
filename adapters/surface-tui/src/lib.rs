#![forbid(unsafe_code)]

//! Native Ratatui driving surface adapter (`hexcore tui`) speaking strictly to
//! [`SubmissionPort`] and [`EventStreamPort`].
//!
//! Zero direct dependencies on `hexcore-kernel`, `hexcore-runtime`, or sibling
//! adapters (`adapters/*`): preserves HexCore's inward-only hexagonal graph and
//! single-brain runtime ownership.
//!
//! Time complexity: `O(B_batch)` per event poll, `O(L_visible)` per frame render.
//! Space complexity: `O(M_lines)` bounded by `MAX_UI_ENTRIES`.

use std::io::{self, Stdout};
use std::time::{Duration, Instant};

use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use hexcore_ports::surface::{
    DeltaBatch, EventStreamPort, Submission, SubmissionError, SubmissionKind, SubmissionPort,
    SurfaceEvent,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use ratatui::{Frame, Terminal};

/// Maximum retained transcript blocks in the TUI scrollback (`O(1)` amortized cap).
pub const MAX_UI_ENTRIES: usize = 512;

/// Static header metadata supplied by the composition root (`hexcore-cli`).
#[derive(Debug, Clone)]
pub struct TuiConfig {
    pub work_item_id: u128,
    pub provider_label: String,
    pub model_label: String,
    pub posture_label: String,
    pub show_reasoning: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryRole {
    User,
    Assistant,
    Reasoning,
    Tool,
    System,
}

#[derive(Debug, Clone)]
struct UiEntry {
    role: EntryRole,
    text: String,
}

/// Action returned by [`TuiApp::handle_key`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuiAction {
    Continue,
    Quit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiTurnState {
    Idle,
    Active,
    Parked,
    Interrupted,
}

impl UiTurnState {
    const fn label(self) -> &'static str {
        match self {
            Self::Idle => "IDLE",
            Self::Active => "ACTIVE",
            Self::Parked => "PARKED",
            Self::Interrupted => "INTERRUPTED",
        }
    }

    const fn color(self) -> Color {
        match self {
            Self::Idle => Color::Green,
            Self::Active => Color::Cyan,
            Self::Parked => Color::Yellow,
            Self::Interrupted => Color::Red,
        }
    }
}

/// Braille spinner frames driven by `TuiApp::tick` while a turn is active.
const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Clickable UI hit-target rectangles recorded during `TuiApp::render` (`O(1)` lookup).
#[derive(Debug, Default, Clone, Copy)]
struct UiHitMap {
    transcript: Rect,
    btn_send: Rect,
    btn_abort: Option<Rect>,
    btn_reasoning: Rect,
    btn_quit: Rect,
    modal_approve: Option<Rect>,
    modal_deny: Option<Rect>,
}

fn rect_contains(r: Rect, col: u16, row: u16) -> bool {
    r.width > 0
        && r.height > 0
        && col >= r.x
        && col < r.x.saturating_add(r.width)
        && row >= r.y
        && row < r.y.saturating_add(r.height)
}

/// Pure, testable Ratatui state machine driven solely by [`EventStreamPort`] and [`SubmissionPort`].
#[derive(Debug)]
pub struct TuiApp {
    cfg: TuiConfig,
    entries: Vec<UiEntry>,
    input: String,
    scroll_offset: u16,
    auto_scroll: bool,
    turn_state: UiTurnState,
    active_turn_id: Option<u64>,
    parked_confirm: Option<(u64, String)>,
    cursor_seq: u64,
    next_req_id: u128,
    status_notice: Option<String>,
    show_reasoning: bool,
    tick_count: u64,
    turn_started_at: Option<Instant>,
    hit_map: UiHitMap,
}

impl TuiApp {
    /// Initializes an empty TUI state bound to `cfg` (`O(1)`).
    #[must_use]
    pub fn new(cfg: TuiConfig) -> Self {
        let show_reasoning = cfg.show_reasoning;
        Self {
            cfg,
            entries: vec![UiEntry {
                role: EntryRole::System,
                text: String::from(
                    "HexCore interactive session ready. Type a prompt and press Enter. Ctrl+R toggles reasoning; Esc aborts active turn; Ctrl+Q exits.",
                ),
            }],
            input: String::new(),
            scroll_offset: 0,
            auto_scroll: true,
            turn_state: UiTurnState::Idle,
            active_turn_id: None,
            parked_confirm: None,
            cursor_seq: 0,
            next_req_id: 1,
            status_notice: None,
            show_reasoning,
            tick_count: 0,
            turn_started_at: None,
            hit_map: UiHitMap::default(),
        }
    }

    /// Advances the deterministic animation tick counter (`O(1)`).
    pub fn tick(&mut self) {
        self.tick_count = self.tick_count.wrapping_add(1);
    }

    fn toggle_reasoning(&mut self) {
        self.show_reasoning = !self.show_reasoning;
        self.status_notice = Some(if self.show_reasoning {
            String::from("reasoning display: ON")
        } else {
            String::from("reasoning display: OFF")
        });
    }

    fn work_item_id(&self) -> hexcore_ports::surface::WorkItemId {
        hexcore_ports::surface::WorkItemId(self.cfg.work_item_id)
    }

    fn push_entry(&mut self, role: EntryRole, text: String) {
        if self.entries.len() >= MAX_UI_ENTRIES {
            self.entries.remove(0);
        }
        self.entries.push(UiEntry { role, text });
    }

    fn append_delta(&mut self, role: EntryRole, delta: &str) {
        if let Some(last) = self.entries.last_mut()
            && last.role == role
        {
            last.text.push_str(delta);
            return;
        }
        self.push_entry(role, delta.to_owned());
    }

    /// Drains up to `max_batch` monotonic deltas from `stream`, falling back to
    /// `snapshot()` automatically on [`DeltaBatch::SnapshotRequired`] (`O(max_batch)`).
    pub fn poll_events(&mut self, stream: &mut dyn EventStreamPort, max_batch: usize) {
        let wi = self.work_item_id();
        match stream.poll_deltas(wi, self.cursor_seq, max_batch) {
            Ok(DeltaBatch::Events { events, head_seq }) => {
                self.cursor_seq = head_seq;
                for ev in events {
                    self.apply_surface_event(ev.payload);
                }
            }
            Ok(DeltaBatch::SnapshotRequired { head_seq, .. }) => {
                if let Ok(snap) = stream.snapshot(wi) {
                    self.cursor_seq = snap.snapshot_seq.max(head_seq);
                    self.status_notice = Some(format!(
                        "resynced via snapshot at seq {}",
                        snap.snapshot_seq
                    ));
                }
            }
            Err(err) => {
                self.status_notice = Some(format!("stream poll error: {err:?}"));
            }
        }
    }

    fn apply_surface_event(&mut self, ev: SurfaceEvent) {
        match ev {
            SurfaceEvent::TurnStarted { turn_id } => {
                self.turn_state = UiTurnState::Active;
                self.active_turn_id = Some(turn_id.0);
                self.turn_started_at = Some(Instant::now());
                self.parked_confirm = None;
                self.status_notice = Some(format!("turn #{} running...", turn_id.0));
            }
            SurfaceEvent::ReasoningDelta { delta, .. } => {
                self.append_delta(EntryRole::Reasoning, &delta);
            }
            SurfaceEvent::TextDelta { delta, .. } => {
                self.append_delta(EntryRole::Assistant, &delta);
            }
            SurfaceEvent::ToolProgress { preview, .. } => {
                self.push_entry(EntryRole::Tool, preview);
            }
            SurfaceEvent::TurnParked {
                turn_id,
                reason_summary,
            } => {
                self.turn_state = UiTurnState::Parked;
                self.active_turn_id = Some(turn_id.0);
                self.parked_confirm = Some((turn_id.0, reason_summary));
            }
            SurfaceEvent::TurnFinished { turn_id, status } => {
                self.parked_confirm = None;
                self.active_turn_id = None;
                self.turn_started_at = None;
                self.turn_state = match format!("{status:?}").as_str() {
                    "Interrupted" => UiTurnState::Interrupted,
                    _ => UiTurnState::Idle,
                };
                self.status_notice = Some(format!("turn #{} finished ({status:?})", turn_id.0));
            }
            SurfaceEvent::BackpressureNotice { dropped_or_lagged } => {
                self.status_notice = Some(format!(
                    "surface backpressure: {dropped_or_lagged} event(s) lagged"
                ));
            }
        }
    }

    /// Processes a single terminal key event and submits typed requests via `sub` (`O(1)`).
    pub fn handle_key(&mut self, key: KeyEvent, sub: &mut dyn SubmissionPort) -> TuiAction {
        if key.kind != KeyEventKind::Press {
            return TuiAction::Continue;
        }

        // Global quit / reasoning toggle
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('q') => return TuiAction::Quit,
                KeyCode::Char('r') => {
                    self.toggle_reasoning();
                    return TuiAction::Continue;
                }
                KeyCode::Char('c') => {
                    if self.turn_state == UiTurnState::Active {
                        self.submit_abort(sub);
                        return TuiAction::Continue;
                    }
                    return TuiAction::Quit;
                }
                KeyCode::Char('f') if self.turn_state == UiTurnState::Active => {
                    self.submit_input(sub, true);
                    return TuiAction::Continue;
                }
                _ => {}
            }
        }

        // Parked Confirm approval modal
        if let Some((turn_id, _)) = self.parked_confirm.clone() {
            match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    self.submit_resolve_park(sub, turn_id, true);
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    self.submit_resolve_park(sub, turn_id, false);
                }
                _ => {}
            }
            return TuiAction::Continue;
        }

        match key.code {
            KeyCode::Esc => {
                if self.turn_state == UiTurnState::Active {
                    self.submit_abort(sub);
                }
            }
            KeyCode::Enter => {
                self.submit_input(sub, false);
            }
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::PageUp => {
                self.auto_scroll = false;
                self.scroll_offset = self.scroll_offset.saturating_sub(8);
            }
            KeyCode::PageDown => {
                self.scroll_offset = self.scroll_offset.saturating_add(8);
            }
            KeyCode::Up => {
                self.auto_scroll = false;
                self.scroll_offset = self.scroll_offset.saturating_sub(1);
            }
            KeyCode::Down => {
                self.scroll_offset = self.scroll_offset.saturating_add(1);
            }
            KeyCode::End => {
                self.auto_scroll = true;
            }
            KeyCode::Char(c) => {
                self.input.push(c);
            }
            _ => {}
        }
        TuiAction::Continue
    }

    /// Processes a terminal mouse event (clicks on buttons/modal + wheel scroll) (`O(1)`).
    pub fn handle_mouse(&mut self, mouse: MouseEvent, sub: &mut dyn SubmissionPort) -> TuiAction {
        let col = mouse.column;
        let row = mouse.row;
        match mouse.kind {
            MouseEventKind::ScrollUp => {
                if rect_contains(self.hit_map.transcript, col, row) {
                    self.auto_scroll = false;
                    self.scroll_offset = self.scroll_offset.saturating_sub(3);
                }
            }
            MouseEventKind::ScrollDown => {
                if rect_contains(self.hit_map.transcript, col, row) {
                    self.scroll_offset = self.scroll_offset.saturating_add(3);
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if let Some((turn_id, _)) = self.parked_confirm.clone() {
                    if self
                        .hit_map
                        .modal_approve
                        .is_some_and(|r| rect_contains(r, col, row))
                    {
                        self.submit_resolve_park(sub, turn_id, true);
                    } else if self
                        .hit_map
                        .modal_deny
                        .is_some_and(|r| rect_contains(r, col, row))
                    {
                        self.submit_resolve_park(sub, turn_id, false);
                    }
                    return TuiAction::Continue;
                }

                if rect_contains(self.hit_map.btn_quit, col, row) {
                    return TuiAction::Quit;
                }
                if rect_contains(self.hit_map.btn_reasoning, col, row) {
                    self.toggle_reasoning();
                } else if self
                    .hit_map
                    .btn_abort
                    .is_some_and(|r| rect_contains(r, col, row))
                {
                    self.submit_abort(sub);
                } else if rect_contains(self.hit_map.btn_send, col, row) {
                    self.submit_input(sub, false);
                }
            }
            _ => {}
        }
        TuiAction::Continue
    }

    fn next_request_id(&mut self) -> hexcore_ports::surface::RequestId {
        let id = hexcore_ports::surface::RequestId(self.next_req_id);
        self.next_req_id = self.next_req_id.saturating_add(1);
        id
    }

    fn submit_input(&mut self, sub: &mut dyn SubmissionPort, force_followup: bool) {
        let text = self.input.trim().to_owned();
        if text.is_empty() {
            return;
        }
        let kind = match self.turn_state {
            UiTurnState::Active if force_followup => {
                SubmissionKind::FollowUp { text: text.clone() }
            }
            UiTurnState::Active => SubmissionKind::Steer { text: text.clone() },
            _ => SubmissionKind::NewTurn { text: text.clone() },
        };
        let label = match &kind {
            SubmissionKind::Steer { .. } => "steer queued",
            SubmissionKind::FollowUp { .. } => "follow-up queued",
            _ => "submitted",
        };
        let req = Submission {
            request_id: self.next_request_id(),
            work_item_id: self.work_item_id(),
            kind,
        };
        match sub.submit(req) {
            Ok(_) => {
                self.input.clear();
                self.auto_scroll = true;
                self.push_entry(EntryRole::User, text);
                self.status_notice = Some(String::from(label));
            }
            Err(SubmissionError::QueueFull { lane, capacity }) => {
                self.status_notice = Some(format!("queue full ({lane:?}, cap={capacity})"));
            }
            Err(err) => {
                self.status_notice = Some(format!("submission rejected: {err:?}"));
            }
        }
    }

    fn submit_abort(&mut self, sub: &mut dyn SubmissionPort) {
        let turn_id = hexcore_ports::surface::TurnId(self.active_turn_id.unwrap_or(0));
        let req = Submission {
            request_id: self.next_request_id(),
            work_item_id: self.work_item_id(),
            kind: SubmissionKind::AbortTurn { turn_id },
        };
        let _ = sub.submit(req);
        self.status_notice = Some(String::from("abort requested..."));
    }

    fn submit_resolve_park(&mut self, sub: &mut dyn SubmissionPort, turn_id: u64, approved: bool) {
        let req = Submission {
            request_id: self.next_request_id(),
            work_item_id: self.work_item_id(),
            kind: SubmissionKind::ResolvePark {
                turn_id: hexcore_ports::surface::TurnId(turn_id),
                approved,
                note: None,
            },
        };
        match sub.submit(req) {
            Ok(_) => {
                self.parked_confirm = None;
                self.status_notice = Some(if approved {
                    String::from("approved parked action")
                } else {
                    String::from("denied parked action")
                });
            }
            Err(err) => {
                self.status_notice = Some(format!("confirm failed: {err:?}"));
            }
        }
    }

    /// Renders the 3-pane Ratatui frame (animated header + clickable action pills,
    /// scrollable transcript with streaming cursor, input bar + Send/Stop button,
    /// and clickable `PolicyGate Confirm` modal) (`O(L_visible)`).
    pub fn render(&mut self, frame: &mut Frame<'_>) {
        let area = frame.area();
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),
                Constraint::Min(5),
                Constraint::Length(3),
                Constraint::Length(1),
            ])
            .split(area);

        self.hit_map = UiHitMap {
            transcript: chunks[1],
            ..UiHitMap::default()
        };

        // 1. Header bar with animated spinner + clickable [Think] / [Quit] pills
        let header_cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Min(24),
                Constraint::Length(14),
                Constraint::Length(8),
            ])
            .split(chunks[0]);
        self.hit_map.btn_reasoning = header_cols[1];
        self.hit_map.btn_quit = header_cols[2];

        let spinner_badge = if self.turn_state == UiTurnState::Active {
            let spin = SPINNER_FRAMES[(self.tick_count as usize / 2) % SPINNER_FRAMES.len()];
            let elapsed = self
                .turn_started_at
                .map(|t| format!(" {:.1}s", t.elapsed().as_secs_f32()))
                .unwrap_or_default();
            let pulse_color = if (self.tick_count / 6).is_multiple_of(2) {
                Color::Cyan
            } else {
                Color::LightCyan
            };
            Span::styled(
                format!(" {spin} ACTIVE{elapsed} "),
                Style::default()
                    .fg(Color::Black)
                    .bg(pulse_color)
                    .add_modifier(Modifier::BOLD),
            )
        } else {
            Span::styled(
                format!(" [{}] ", self.turn_state.label()),
                Style::default()
                    .fg(self.turn_state.color())
                    .add_modifier(Modifier::BOLD),
            )
        };

        let header_line = Line::from(vec![
            Span::styled(
                " HEXCORE ",
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(
                " {} | {} | {} ",
                self.cfg.provider_label, self.cfg.model_label, self.cfg.posture_label
            )),
            spinner_badge,
        ]);
        let header = Paragraph::new(header_line)
            .block(Block::default().borders(Borders::ALL).title("Session"));
        frame.render_widget(header, header_cols[0]);

        let think_label = if self.show_reasoning {
            " Think: ON "
        } else {
            " Think: OFF "
        };
        let think_btn = Paragraph::new(Line::from(Span::styled(
            think_label,
            Style::default()
                .fg(if self.show_reasoning {
                    Color::Black
                } else {
                    Color::DarkGray
                })
                .bg(if self.show_reasoning {
                    Color::Green
                } else {
                    Color::Reset
                })
                .add_modifier(Modifier::BOLD),
        )))
        .block(Block::default().borders(Borders::ALL));
        frame.render_widget(think_btn, header_cols[1]);

        let quit_btn = Paragraph::new(Line::from(Span::styled(
            " Quit ",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        )))
        .block(Block::default().borders(Borders::ALL));
        frame.render_widget(quit_btn, header_cols[2]);

        // 2. Transcript pane with live streaming cursor while ACTIVE
        let mut lines: Vec<Line<'_>> = Vec::new();
        let entry_count = self.entries.len();
        let stream_cursor =
            self.turn_state == UiTurnState::Active && (self.tick_count / 4).is_multiple_of(2);
        for (e_idx, entry) in self.entries.iter().enumerate() {
            if entry.role == EntryRole::Reasoning && !self.show_reasoning {
                continue;
            }
            let (prefix, style) = match entry.role {
                EntryRole::User => (
                    "you> ",
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                ),
                EntryRole::Assistant => ("hexcore> ", Style::default().fg(Color::White)),
                EntryRole::Reasoning => ("thinking> ", Style::default().fg(Color::DarkGray)),
                EntryRole::Tool => ("tool> ", Style::default().fg(Color::Magenta)),
                EntryRole::System => ("sys> ", Style::default().fg(Color::Cyan)),
            };
            let is_last_streaming = stream_cursor
                && e_idx + 1 == entry_count
                && matches!(entry.role, EntryRole::Assistant | EntryRole::Reasoning);
            let raw_lines: Vec<&str> = entry.text.lines().collect();
            let last_line_idx = raw_lines.len().saturating_sub(1);
            for (idx, raw_line) in raw_lines.into_iter().enumerate() {
                let mut spans = if idx == 0 {
                    vec![Span::styled(prefix, style), Span::styled(raw_line, style)]
                } else {
                    vec![Span::styled(format!("  {raw_line}"), style)]
                };
                if is_last_streaming && idx == last_line_idx {
                    spans.push(Span::styled("▍", Style::default().fg(Color::Cyan)));
                }
                lines.push(Line::from(spans));
            }
            lines.push(Line::from(""));
        }

        let inner_height = chunks[1].height.saturating_sub(2) as usize;
        let max_scroll = lines.len().saturating_sub(inner_height) as u16;
        let scroll = if self.auto_scroll {
            max_scroll
        } else {
            self.scroll_offset.min(max_scroll)
        };
        let transcript = Paragraph::new(lines)
            .block(Block::default().borders(Borders::ALL).title("Transcript"))
            .wrap(Wrap { trim: false })
            .scroll((scroll, 0));
        frame.render_widget(transcript, chunks[1]);

        // 3. Input bar + clickable [Send]/[Steer] and optional [Stop] buttons
        let input_cols = if self.turn_state == UiTurnState::Active {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Min(16),
                    Constraint::Length(10),
                    Constraint::Length(9),
                ])
                .split(chunks[2])
        } else {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Min(16), Constraint::Length(10)])
                .split(chunks[2])
        };
        self.hit_map.btn_send = input_cols[1];
        if self.turn_state == UiTurnState::Active {
            self.hit_map.btn_abort = Some(input_cols[2]);
        }

        let input_title = match self.turn_state {
            UiTurnState::Active => "Steer (Enter) | FollowUp (Ctrl+F) | Abort (Esc)",
            UiTurnState::Parked => "Approval Required (click or press y / n)",
            _ => "Prompt (Enter or click Send)",
        };
        let cursor_glyph =
            if self.turn_state != UiTurnState::Parked && (self.tick_count / 10).is_multiple_of(2) {
                "▏"
            } else {
                " "
            };
        let input_box = Paragraph::new(format!("{}{cursor_glyph}", self.input))
            .block(Block::default().borders(Borders::ALL).title(input_title));
        frame.render_widget(input_box, input_cols[0]);

        let send_label = if self.turn_state == UiTurnState::Active {
            " Steer "
        } else {
            " Send "
        };
        let send_btn = Paragraph::new(Line::from(Span::styled(
            send_label,
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )))
        .block(Block::default().borders(Borders::ALL));
        frame.render_widget(send_btn, input_cols[1]);

        if self.turn_state == UiTurnState::Active {
            let stop_btn = Paragraph::new(Line::from(Span::styled(
                " Stop ",
                Style::default()
                    .fg(Color::White)
                    .bg(Color::Red)
                    .add_modifier(Modifier::BOLD),
            )))
            .block(Block::default().borders(Borders::ALL));
            frame.render_widget(stop_btn, input_cols[2]);
        }

        // 4. Footer status bar
        let status = self.status_notice.as_deref().unwrap_or(
            "Click buttons or use Ctrl+R: reasoning | Wheel/PgUp/PgDn: scroll | Ctrl+Q: quit",
        );
        let footer = Paragraph::new(Line::from(Span::styled(
            status,
            Style::default().fg(Color::DarkGray),
        )));
        frame.render_widget(footer, chunks[3]);

        // Optional Confirm approval overlay with clickable Approve / Deny buttons
        if let Some((turn_id, reason)) = &self.parked_confirm {
            let modal_area = centered_rect(70, 35, area);
            frame.render_widget(Clear, modal_area);
            let outer = Block::default()
                .borders(Borders::ALL)
                .title("PolicyGate Confirm")
                .style(Style::default().fg(Color::Yellow));
            let inner = outer.inner(modal_area);
            frame.render_widget(outer, modal_area);

            let modal_rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(3), Constraint::Length(3)])
                .split(inner);

            let body = Paragraph::new(vec![
                Line::from(Span::styled(
                    format!("Turn #{turn_id} requires confirmation:"),
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                )),
                Line::from(""),
                Line::from(reason.as_str()),
            ])
            .wrap(Wrap { trim: false });
            frame.render_widget(body, modal_rows[0]);

            let btn_cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Percentage(45),
                    Constraint::Percentage(10),
                    Constraint::Percentage(45),
                ])
                .split(modal_rows[1]);
            self.hit_map.modal_approve = Some(btn_cols[0]);
            self.hit_map.modal_deny = Some(btn_cols[2]);

            let approve_btn = Paragraph::new(Line::from(Span::styled(
                " [y] Approve ",
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Green)
                    .add_modifier(Modifier::BOLD),
            )))
            .block(Block::default().borders(Borders::ALL));
            frame.render_widget(approve_btn, btn_cols[0]);

            let deny_btn = Paragraph::new(Line::from(Span::styled(
                " [n] Deny ",
                Style::default()
                    .fg(Color::White)
                    .bg(Color::Red)
                    .add_modifier(Modifier::BOLD),
            )))
            .block(Block::default().borders(Borders::ALL));
            frame.render_widget(deny_btn, btn_cols[2]);
        }
    }
}

fn centered_rect(percent_x: u16, percent_y: u16, area: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(area);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vert[1])[1]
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
    use hexcore_ports::surface::{BoundedSurfaceQueue, TurnId, TurnStatus, WorkItemId};
    use ratatui::backend::TestBackend;

    use super::*;

    fn sample_cfg() -> TuiConfig {
        TuiConfig {
            work_item_id: 7,
            provider_label: String::from("fireworks"),
            model_label: String::from("deepseek-v4p1-flash"),
            posture_label: String::from("workspace-readonly"),
            show_reasoning: true,
        }
    }

    #[test]
    fn tui_app_submits_multi_turn_renders_deltas_and_handles_confirm_modal() {
        let wi = WorkItemId(7);
        let mut queue = BoundedSurfaceQueue::new(wi, 8, 32);
        let mut app = TuiApp::new(sample_cfg());

        // Type "hi" + Enter -> submits NewTurn
        for c in ['h', 'i'] {
            app.handle_key(KeyEvent::from(KeyCode::Char(c)), &mut queue);
        }
        assert_eq!(
            app.handle_key(KeyEvent::from(KeyCode::Enter), &mut queue),
            TuiAction::Continue
        );
        let sub = queue.pop_immediate_or_control().expect("NewTurn queued");
        assert!(matches!(sub.kind, SubmissionKind::NewTurn { ref text } if text == "hi"));

        // Emit streaming events and verify transcript renders deltas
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
        assert_eq!(app.turn_state, UiTurnState::Active);

        let backend = TestBackend::new(80, 24);
        let mut term = Terminal::new(backend).expect("test terminal");
        term.draw(|f| app.render(f)).expect("render active");
        let active_buf: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(active_buf.contains("HEXCORE"));
        assert!(active_buf.contains("ready to proceed"));

        // Emit TurnParked and verify centered PolicyGate Confirm modal + 'y' approval
        queue.sync_from_ledger(
            TurnStatus::Parked,
            Some(TurnId(1)),
            &hexcore_ports::surface::SessionLedger::new(wi),
        );
        queue.push_event(SurfaceEvent::TurnParked {
            turn_id: TurnId(1),
            reason_summary: String::from("allow patch_apply on src/lib.rs?"),
        });
        app.poll_events(&mut queue, 16);
        assert_eq!(app.turn_state, UiTurnState::Parked);

        term.draw(|f| app.render(f)).expect("render parked");
        let parked_buf: String = term
            .backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(parked_buf.contains("PolicyGate Confirm"));

        app.handle_key(KeyEvent::from(KeyCode::Char('y')), &mut queue);
        let resolve = queue
            .pop_immediate_or_control()
            .expect("ResolvePark queued");
        assert!(matches!(
            resolve.kind,
            SubmissionKind::ResolvePark {
                turn_id: TurnId(1),
                approved: true,
                ..
            }
        ));

        // Finish turn cleanly
        queue.push_event(SurfaceEvent::TurnFinished {
            turn_id: TurnId(1),
            status: TurnStatus::Sealed,
        });
        app.poll_events(&mut queue, 16);
        assert_eq!(app.turn_state, UiTurnState::Idle);
    }

    #[test]
    fn tui_app_mouse_clicks_and_spinner_animation_work() {
        let wi = WorkItemId(7);
        let mut queue = BoundedSurfaceQueue::new(wi, 8, 32);
        let mut app = TuiApp::new(sample_cfg());
        let backend = TestBackend::new(100, 28);
        let mut term = Terminal::new(backend).expect("test terminal");

        // Render once to populate hit_map
        term.draw(|f| app.render(f)).expect("initial render");
        assert!(app.show_reasoning);

        // Click [Think: ON] button -> toggles reasoning OFF
        let think_rect = app.hit_map.btn_reasoning;
        let click = |r: Rect| MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: r.x + 1,
            row: r.y + 1,
            modifiers: KeyModifiers::NONE,
        };
        assert_eq!(
            app.handle_mouse(click(think_rect), &mut queue),
            TuiAction::Continue
        );
        assert!(!app.show_reasoning);

        // Type prompt and click [Send]
        for c in "ping".chars() {
            app.handle_key(KeyEvent::from(KeyCode::Char(c)), &mut queue);
        }
        let send_rect = app.hit_map.btn_send;
        assert_eq!(
            app.handle_mouse(click(send_rect), &mut queue),
            TuiAction::Continue
        );
        let sub = queue.pop_immediate_or_control().expect("NewTurn via click");
        assert!(matches!(sub.kind, SubmissionKind::NewTurn { ref text } if text == "ping"));

        // Start turn + advance tick -> braille spinner renders in header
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
        assert!(active_buf.contains(SPINNER_FRAMES[1]));

        // Click [Quit] -> returns Quit
        let quit_rect = app.hit_map.btn_quit;
        assert_eq!(
            app.handle_mouse(click(quit_rect), &mut queue),
            TuiAction::Quit
        );
    }
}
