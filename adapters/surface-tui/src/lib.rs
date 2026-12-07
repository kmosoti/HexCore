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
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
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
        }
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
                    self.show_reasoning = !self.show_reasoning;
                    self.status_notice = Some(if self.show_reasoning {
                        String::from("reasoning display: ON")
                    } else {
                        String::from("reasoning display: OFF")
                    });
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

    /// Renders the 3-pane Ratatui frame (header, scrollable transcript, input + status) (`O(L_visible)`).
    pub fn render(&self, frame: &mut Frame<'_>) {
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

        // 1. Header bar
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
            Span::styled(
                format!(" [{}] ", self.turn_state.label()),
                Style::default()
                    .fg(self.turn_state.color())
                    .add_modifier(Modifier::BOLD),
            ),
        ]);
        let header = Paragraph::new(header_line)
            .block(Block::default().borders(Borders::ALL).title("Session"));
        frame.render_widget(header, chunks[0]);

        // 2. Transcript pane
        let mut lines: Vec<Line<'_>> = Vec::new();
        for entry in &self.entries {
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
            for (idx, raw_line) in entry.text.lines().enumerate() {
                if idx == 0 {
                    lines.push(Line::from(vec![
                        Span::styled(prefix, style),
                        Span::styled(raw_line, style),
                    ]));
                } else {
                    lines.push(Line::from(Span::styled(format!("  {raw_line}"), style)));
                }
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

        // 3. Input bar
        let input_title = match self.turn_state {
            UiTurnState::Active => "Steer (Enter) | FollowUp (Ctrl+F) | Abort (Esc)",
            UiTurnState::Parked => "Approval Required (press y or n)",
            _ => "Prompt (Enter to send)",
        };
        let input_box = Paragraph::new(self.input.as_str())
            .block(Block::default().borders(Borders::ALL).title(input_title));
        frame.render_widget(input_box, chunks[2]);

        // 4. Footer status bar
        let status = self
            .status_notice
            .as_deref()
            .unwrap_or("Ctrl+R: reasoning | PgUp/PgDn: scroll | Ctrl+Q: quit");
        let footer = Paragraph::new(Line::from(Span::styled(
            status,
            Style::default().fg(Color::DarkGray),
        )));
        frame.render_widget(footer, chunks[3]);

        // Optional Confirm approval overlay
        if let Some((turn_id, reason)) = &self.parked_confirm {
            let modal_area = centered_rect(70, 30, area);
            frame.render_widget(Clear, modal_area);
            let modal = Paragraph::new(vec![
                Line::from(Span::styled(
                    format!("Turn #{turn_id} requires confirmation:"),
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                )),
                Line::from(""),
                Line::from(reason.as_str()),
                Line::from(""),
                Line::from(Span::styled(
                    "[y] Approve   [n / Esc] Deny",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                )),
            ])
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("PolicyGate Confirm")
                    .style(Style::default().fg(Color::Yellow)),
            )
            .wrap(Wrap { trim: false });
            frame.render_widget(modal, modal_area);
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
        execute!(stdout, EnterAlternateScreen)?;
        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;
        Ok(Self { terminal })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen);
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
        app.poll_events(stream, 32);
        guard.terminal.draw(|frame| app.render(frame))?;

        if event::poll(Duration::from_millis(33))?
            && let Event::Key(key) = event::read()?
            && app.handle_key(key, sub) == TuiAction::Quit
        {
            break;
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
}
