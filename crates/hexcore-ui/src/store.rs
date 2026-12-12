#![forbid(unsafe_code)]

//! Pure Sans-I/O workspace UI state machine (`UiWorkspaceStore`) shared across
//! Desktop (`1280x880`), Mobile PWA (`390x844`), and Terminal TUI (`112x25`).
//!
//! Lifts and generalizes `TuiApp`'s event-stream & submission reducer out of
//! `adapters/surface-tui` so every surface shares one authoritative state machine
//! speaking strictly to `SubmissionPort` and `EventStreamPort` with zero clocks,
//! sockets, threads, or `hexcore-runtime` dependencies.
//!
//! Time complexity: `O(min(max_batch, Q_evt))` per delta poll; `O(log N)` Fenwick
//! height maintenance; `O(1)` amortized tail text/reasoning delta append.
//! Space complexity: `O(M_cards)` bounded by `MAX_TIMELINE_CARDS` (`512`) and
//! `MAX_RECENT_EVENTS` (`32`).

use std::collections::VecDeque;

use hexcore_kernel::ledger::{SessionEvent, TurnStatus};
use hexcore_ports::surface::{
    DeltaBatch, EventStreamPort, RequestId, Submission, SubmissionError, SubmissionKind,
    SubmissionPort, SurfaceEvent, SurfaceSnapshot, TurnId, WorkItemId, WorkflowKind,
    WorkflowStepSnapshot, WorkflowStepState, wire,
};

use crate::fenwick::FenwickViewport;
use crate::tokens::{HxTheme, TerminalColorCap};

/// Maximum retained cards in the timeline ring (`O(1)` amortized bound).
pub const MAX_TIMELINE_CARDS: usize = 512;

/// Maximum retained rows in the Inspector `Recent events` feed.
pub const MAX_RECENT_EVENTS: usize = 32;

/// Static workspace configuration passed from any outer shell (`TUI`, `Desktop`, `PWA`).
#[derive(Clone, Debug)]
pub struct UiConfig {
    pub work_item_id: u128,
    pub connection_label: String,
    pub provider_label: String,
    pub model_label: String,
    pub posture_label: String,
    pub vram_label: String,
    pub show_reasoning: bool,
    pub color_cap: TerminalColorCap,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            work_item_id: 1,
            connection_label: String::from("Connected · Local"),
            provider_label: String::from("local"),
            model_label: String::from("Nemotron 30B"),
            posture_label: String::from("workspace-readonly"),
            vram_label: String::from("2.1 / 4.0 GB"),
            show_reasoning: true,
            color_cap: TerminalColorCap::Truecolor,
        }
    }
}

/// Primary left-rail navigation sections (`docs/04-screens.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavSection {
    Overview,
    Conversations,
    Workflows,
    Activity,
    Knowledge,
    Settings,
    Help,
}

impl NavSection {
    pub const ALL: [Self; 7] = [
        Self::Overview,
        Self::Conversations,
        Self::Workflows,
        Self::Activity,
        Self::Knowledge,
        Self::Settings,
        Self::Help,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Conversations => "Conversations",
            Self::Workflows => "Workflows",
            Self::Activity => "Activity",
            Self::Knowledge => "Knowledge",
            Self::Settings => "Settings",
            Self::Help => "Help",
        }
    }
}

/// Center conversation-column sub-tabs (`docs/04-screens.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageTab {
    Conversation,
    Workflow,
    Evidence,
    Metrics,
}

impl StageTab {
    pub const ALL: [Self; 4] = [
        Self::Conversation,
        Self::Workflow,
        Self::Evidence,
        Self::Metrics,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Conversation => "Conversation",
            Self::Workflow => "Workflow",
            Self::Evidence => "Evidence",
            Self::Metrics => "Metrics",
        }
    }
}

/// Right-column / swipe-up sheet Inspector tabs (`docs/04-screens.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InspectorTab {
    Execution,
    Resources,
    Events,
}

impl InspectorTab {
    pub const ALL: [Self; 3] = [Self::Execution, Self::Resources, Self::Events];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Execution => "Execution",
            Self::Resources => "Resources",
            Self::Events => "Events",
        }
    }
}

/// Mobile PWA 4-item bottom navigation (`docs/03-components.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MobileTab {
    Chat,
    Runs,
    System,
    Settings,
}

impl MobileTab {
    pub const ALL: [Self; 4] = [Self::Chat, Self::Runs, Self::System, Self::Settings];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Chat => "Chat",
            Self::Runs => "Runs",
            Self::System => "System",
            Self::Settings => "Settings",
        }
    }
}

/// Swipe-up inspector sheet posture on mobile / narrow (`< 900px`) viewports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InspectorSheetState {
    Closed,
    Peek,
    Expanded,
}

/// Submission lane toggle inside the composer (`Steer`, `Follow-up`, or automatic `NewTurn`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComposerLane {
    Auto,
    Steer,
    FollowUp,
}

impl ComposerLane {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Steer => "Steer",
            Self::FollowUp => "Follow-up",
        }
    }
}

/// Semantic status tone paired with redundant text/icon/marker cues (`docs/02-color-tokens.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatusTone {
    Ok,
    Running,
    Attention,
    Warn,
    Crit,
    Info,
    Queued,
}

impl StatusTone {
    /// Non-color terminal companion marker (`docs/05-terminal-color-mapping.md`).
    #[must_use]
    pub const fn terminal_marker(self) -> &'static str {
        match self {
            Self::Ok => "[x]",
            Self::Running => "[~]",
            Self::Attention | Self::Warn => "(warn)",
            Self::Crit => "(err)",
            Self::Info => "(info)",
            Self::Queued => "[ ]",
        }
    }
}

/// Interaction states specified in `docs/06-states-and-accessibility.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InteractionState {
    Default,
    Hover,
    Focus,
    Pressed,
    Disabled,
    Pending,
    Stale { age_secs: u64 },
    Error,
    Selected,
}

/// User-selected theme preference (`docs/06-states-and-accessibility.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThemePref {
    Dark,
    Light,
    System,
}

/// Layout spacing density preference (`docs/06-states-and-accessibility.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensityMode {
    Comfortable,
    Compact,
}

/// Accessibility and visual-comfort preferences (`docs/01-principles.md`, `06-states-and-accessibility.md`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComfortPrefs {
    pub theme_pref: ThemePref,
    pub resolved_theme: HxTheme,
    /// Percentage text scale (`100..=200`).
    pub text_scale_pct: u16,
    pub density: DensityMode,
    pub reduced_motion: bool,
    pub color_cap: TerminalColorCap,
}

impl Default for ComfortPrefs {
    fn default() -> Self {
        Self {
            theme_pref: ThemePref::Dark,
            resolved_theme: HxTheme::Dark,
            text_scale_pct: 100,
            density: DensityMode::Comfortable,
            reduced_motion: false,
            color_cap: TerminalColorCap::Truecolor,
        }
    }
}

/// Canonical timeline card variants rendered in the conversation stream (`docs/03-components.md`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TimelineCard {
    Message {
        is_user: bool,
        author_label: String,
        age_label: String,
        body: String,
        reasoning: Option<String>,
        artifact_count: u32,
        streaming: bool,
    },
    WorkflowExecution {
        turn_id: u64,
        workflow: WorkflowKind,
        title: String,
        pct: u8,
        steps: Vec<WorkflowStepSnapshot>,
        status_line: String,
    },
    Evidence {
        turn_id: u64,
        title: String,
        summary: String,
        artifact_ref: Option<String>,
    },
    ApprovalRequired {
        turn_id: u64,
        question: String,
        consequence: String,
        digest_hex: Option<String>,
        raw_digest: Option<[u8; 32]>,
        pending: bool,
    },
    SystemNotice {
        tone: StatusTone,
        text: String,
    },
}

/// Live runtime metrics projected into the Right Inspector and Sidebar Health Card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeStateSummary {
    pub healthy: bool,
    pub connected: bool,
    pub turn_number: u64,
    pub total_tokens: u64,
    pub tokens_per_sec: u32,
    pub kv_z1_pct: u8,
    pub kv_z2_pct: u8,
    pub kv_z3_pct: u8,
    pub kv_total_pct: u8,
    pub vram_label: String,
    pub uptime_label: String,
    pub started_label: String,
    pub eta_label: String,
    pub progress_pct: u8,
    pub stale_secs: Option<u64>,
}

impl Default for RuntimeStateSummary {
    fn default() -> Self {
        Self {
            healthy: true,
            connected: true,
            turn_number: 0,
            total_tokens: 0,
            tokens_per_sec: 0,
            kv_z1_pct: 0,
            kv_z2_pct: 0,
            kv_z3_pct: 0,
            kv_total_pct: 0,
            vram_label: String::from("2.1 / 4.0 GB"),
            uptime_label: String::from("0m"),
            started_label: String::from("idle"),
            eta_label: String::from("—"),
            progress_pct: 0,
            stale_secs: None,
        }
    }
}

/// Timestamped entry in the Right Inspector `Recent events` list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecentEventRow {
    pub tone: StatusTone,
    pub text: String,
    pub age_label: String,
}

/// Pure Sans-I/O state container driving TUI, Desktop, and Mobile PWA views.
#[derive(Debug)]
pub struct UiWorkspaceStore {
    pub cfg: UiConfig,
    pub prefs: ComfortPrefs,
    pub nav_section: NavSection,
    pub stage_tab: StageTab,
    pub inspector_tab: InspectorTab,
    pub mobile_tab: MobileTab,
    pub inspector_sheet: InspectorSheetState,
    pub active_workflow: WorkflowKind,
    pub composer_lane: ComposerLane,
    pub composer_input: String,
    pub search_query: String,
    pub task_title: String,
    pub task_subtitle: String,
    pub turn_status: TurnStatus,
    pub active_turn_id: Option<u64>,
    pub cursor_seq: u64,
    next_req_id: u128,
    pub show_reasoning: bool,
    pub tick_count: u64,
    pub scroll_offset: u32,
    pub auto_scroll: bool,
    pub status_notice: Option<String>,
    pub last_error: Option<String>,
    pub conversation_count: u32,
    pub cards: VecDeque<TimelineCard>,
    pub fenwick: FenwickViewport,
    pub active_steps: Vec<WorkflowStepSnapshot>,
    pub runtime: RuntimeStateSummary,
    pub recent_events: VecDeque<RecentEventRow>,
    pub dirty_generation: u64,
}

impl UiWorkspaceStore {
    /// Initializes a clean [`UiWorkspaceStore`] bound to `cfg` (`O(1)`).
    #[must_use]
    pub fn new(cfg: UiConfig) -> Self {
        let prefs = ComfortPrefs {
            color_cap: cfg.color_cap,
            ..ComfortPrefs::default()
        };
        let show_reasoning = cfg.show_reasoning;
        let vram_label = cfg.vram_label.clone();
        let mut store = Self {
            cfg,
            prefs,
            nav_section: NavSection::Overview,
            stage_tab: StageTab::Conversation,
            inspector_tab: InspectorTab::Execution,
            mobile_tab: MobileTab::Chat,
            inspector_sheet: InspectorSheetState::Closed,
            active_workflow: WorkflowKind::Generalist,
            composer_lane: ComposerLane::Auto,
            composer_input: String::new(),
            search_query: String::new(),
            task_title: String::from("Interactive Session"),
            task_subtitle: String::from(
                "Ask a question, select a multi-agent workflow, or steer an active run.",
            ),
            turn_status: TurnStatus::Idle,
            active_turn_id: None,
            cursor_seq: 0,
            next_req_id: 1,
            show_reasoning,
            tick_count: 0,
            scroll_offset: 0,
            auto_scroll: true,
            status_notice: None,
            last_error: None,
            conversation_count: 1,
            cards: VecDeque::new(),
            fenwick: FenwickViewport::new(),
            active_steps: Vec::new(),
            runtime: RuntimeStateSummary {
                vram_label,
                ..RuntimeStateSummary::default()
            },
            recent_events: VecDeque::new(),
            dirty_generation: 1,
        };
        store.push_card(TimelineCard::SystemNotice {
            tone: StatusTone::Info,
            text: String::from(
                "HexCore interactive workspace ready. Enter submits; /flow <name> selects workflow; Ctrl+R toggles reasoning; Esc aborts.",
            ),
        });
        store
    }

    /// WorkItemId bound to this store (`O(1)`).
    #[must_use]
    pub const fn work_item_id(&self) -> WorkItemId {
        WorkItemId(self.cfg.work_item_id)
    }

    /// Advances the deterministic animation tick counter (respecting `prefs.reduced_motion`) (`O(1)`).
    pub fn tick(&mut self) {
        self.tick_count = self.tick_count.wrapping_add(1);
    }

    /// Toggles reasoning visibility (`O(1)`).
    pub fn toggle_reasoning(&mut self) {
        self.show_reasoning = !self.show_reasoning;
        self.status_notice = Some(if self.show_reasoning {
            String::from("Reasoning display: ON")
        } else {
            String::from("Reasoning display: OFF")
        });
        self.bump_dirty();
    }

    /// Switches theme (`Dark`, `Light`, `System`) and updates `resolved_theme` (`O(1)`).
    pub fn set_theme(&mut self, pref: ThemePref, system_prefers_light: bool) {
        self.prefs.theme_pref = pref;
        self.prefs.resolved_theme = match pref {
            ThemePref::Dark => HxTheme::Dark,
            ThemePref::Light => HxTheme::Light,
            ThemePref::System if system_prefers_light => HxTheme::Light,
            ThemePref::System => HxTheme::Dark,
        };
        self.bump_dirty();
    }

    /// Sets text scale clamped to `[100, 200]` (`docs/06-states-and-accessibility.md`) (`O(1)`).
    pub fn set_text_scale_pct(&mut self, pct: u16) {
        self.prefs.text_scale_pct = pct.clamp(100, 200);
        self.bump_dirty();
    }

    /// Returns the active parked `ApprovalRequired` card `(turn_id, raw_digest, question)` if present (`O(K)`).
    #[must_use]
    pub fn active_approval(&self) -> Option<(u64, Option<[u8; 32]>, &str)> {
        self.cards.iter().rev().find_map(|c| match c {
            TimelineCard::ApprovalRequired {
                turn_id,
                raw_digest,
                question,
                pending: false,
                ..
            } => Some((*turn_id, *raw_digest, question.as_str())),
            _ => None,
        })
    }

    fn bump_dirty(&mut self) {
        self.dirty_generation = self.dirty_generation.wrapping_add(1);
    }

    fn estimate_card_height(card: &TimelineCard) -> u32 {
        match card {
            TimelineCard::Message { body, .. } => {
                let lines = (body.len() / 56).max(1) as u32 + body.lines().count() as u32;
                3 + lines
            }
            TimelineCard::WorkflowExecution { .. } => 6,
            TimelineCard::Evidence { .. } => 3,
            TimelineCard::ApprovalRequired { .. } => 5,
            TimelineCard::SystemNotice { .. } => 2,
        }
    }

    pub fn push_card(&mut self, card: TimelineCard) {
        if self.cards.len() >= MAX_TIMELINE_CARDS {
            self.cards.pop_front();
            self.rebuild_fenwick();
        }
        let h = Self::estimate_card_height(&card);
        self.cards.push_back(card);
        self.fenwick.push(h);
        self.bump_dirty();
    }

    fn rebuild_fenwick(&mut self) {
        self.fenwick.clear();
        for c in &self.cards {
            self.fenwick.push(Self::estimate_card_height(c));
        }
    }

    fn push_recent_event(&mut self, tone: StatusTone, text: impl Into<String>, age: &str) {
        if self.recent_events.len() >= MAX_RECENT_EVENTS {
            self.recent_events.pop_back();
        }
        self.recent_events.push_front(RecentEventRow {
            tone,
            text: text.into(),
            age_label: String::from(age),
        });
    }

    fn append_assistant_delta(&mut self, is_reasoning: bool, delta: &str) {
        if let Some(idx) = self.cards.len().checked_sub(1)
            && let Some(TimelineCard::Message {
                is_user: false,
                body,
                reasoning,
                streaming,
                ..
            }) = self.cards.get_mut(idx)
            && *streaming
        {
            if is_reasoning {
                match reasoning {
                    Some(r) => r.push_str(delta),
                    None => *reasoning = Some(String::from(delta)),
                }
            } else {
                body.push_str(delta);
            }
            let new_h = 3 + ((body.len() / 56).max(1) as u32 + body.lines().count() as u32);
            self.fenwick.set_height(idx, new_h);
            self.bump_dirty();
            return;
        }

        let (body, reasoning) = if is_reasoning {
            (String::new(), Some(String::from(delta)))
        } else {
            (String::from(delta), None)
        };
        self.push_card(TimelineCard::Message {
            is_user: false,
            author_label: String::from("HexCore"),
            age_label: String::from("now"),
            body,
            reasoning,
            artifact_count: 0,
            streaming: true,
        });
    }

    fn seal_streaming_messages(&mut self) {
        for card in &mut self.cards {
            if let TimelineCard::Message {
                streaming,
                age_label,
                ..
            } = card
                && *streaming
            {
                *streaming = false;
                if age_label == "now" {
                    *age_label = String::from("just now");
                }
            }
        }
    }

    /// Reconstructs visible history from a stateless [`SurfaceSnapshot`] (`O(D)`).
    pub fn apply_snapshot(&mut self, snap: SurfaceSnapshot) {
        self.cursor_seq = snap.snapshot_seq;
        self.turn_status = snap.turn_status;
        self.cards.clear();
        for rec in snap.visible_records {
            match rec.kind {
                SessionEvent::UserMessage { content } => {
                    self.cards.push_back(TimelineCard::Message {
                        is_user: true,
                        author_label: String::from("You"),
                        age_label: String::from("earlier"),
                        body: content,
                        reasoning: None,
                        artifact_count: 0,
                        streaming: false,
                    });
                }
                SessionEvent::SteerInjected { content, .. } => {
                    self.cards.push_back(TimelineCard::Message {
                        is_user: true,
                        author_label: String::from("You (Steer)"),
                        age_label: String::from("earlier"),
                        body: content,
                        reasoning: None,
                        artifact_count: 0,
                        streaming: false,
                    });
                }
                SessionEvent::AssistantMessage {
                    visible_text,
                    reasoning_content,
                    ..
                } => {
                    self.cards.push_back(TimelineCard::Message {
                        is_user: false,
                        author_label: String::from("HexCore"),
                        age_label: String::from("earlier"),
                        body: visible_text,
                        reasoning: reasoning_content,
                        artifact_count: 0,
                        streaming: false,
                    });
                }
                SessionEvent::ToolCallSettled {
                    inline_preview,
                    is_error,
                    ..
                } => {
                    self.cards.push_back(TimelineCard::Evidence {
                        turn_id: rec.turn_id.map_or(0, |t| t.0),
                        title: if is_error {
                            String::from("Tool diagnostic")
                        } else {
                            String::from("Tool evidence")
                        },
                        summary: inline_preview.lines().next().unwrap_or("").to_owned(),
                        artifact_ref: None,
                    });
                }
                _ => {}
            }
        }
        self.rebuild_fenwick();
        self.runtime.stale_secs = None;
        self.runtime.connected = true;
        self.status_notice = Some(format!("Resynced snapshot at seq {}", snap.snapshot_seq));
        self.bump_dirty();
    }

    /// Polls up to `max_batch` deltas from `stream`, falling back to `snapshot()` on cursor lag (`O(max_batch)`).
    pub fn poll_events(&mut self, stream: &mut dyn EventStreamPort, max_batch: usize) {
        let wi = self.work_item_id();
        match stream.poll_deltas(wi, self.cursor_seq, max_batch) {
            Ok(DeltaBatch::Events { events, head_seq }) => {
                self.cursor_seq = head_seq;
                self.runtime.connected = true;
                self.runtime.stale_secs = None;
                for ev in events {
                    self.apply_surface_event(ev.payload);
                }
            }
            Ok(DeltaBatch::SnapshotRequired { head_seq, .. }) => {
                if let Ok(snap) = stream.snapshot(wi) {
                    let max_seq = snap.snapshot_seq.max(head_seq);
                    self.apply_snapshot(snap);
                    self.cursor_seq = max_seq;
                }
            }
            Err(err) => {
                self.runtime.connected = false;
                self.runtime.stale_secs = Some(self.runtime.stale_secs.unwrap_or(0) + 1);
                self.last_error = Some(format!("Stream disconnected: {err:?}"));
                self.status_notice = self.last_error.clone();
                self.bump_dirty();
            }
        }
    }

    /// Applies one [`SurfaceEvent`] deterministically (`O(1)` amortized).
    pub fn apply_surface_event(&mut self, ev: SurfaceEvent) {
        match ev {
            SurfaceEvent::TurnStarted { turn_id } => {
                self.turn_status = TurnStatus::Active;
                self.active_turn_id = Some(turn_id.0);
                self.runtime.turn_number = turn_id.0;
                self.runtime.started_label = String::from("just now");
                self.runtime.eta_label = String::from("running");
                if self.runtime.progress_pct == 0 || self.runtime.progress_pct == 100 {
                    self.runtime.progress_pct = 20;
                }
                self.last_error = None;
                self.status_notice = Some(format!("Turn #{} running…", turn_id.0));
                self.push_recent_event(
                    StatusTone::Running,
                    format!("Turn #{} started", turn_id.0),
                    "now",
                );
                self.bump_dirty();
            }
            SurfaceEvent::ReasoningDelta { delta, .. } => {
                self.append_assistant_delta(true, &delta);
            }
            SurfaceEvent::TextDelta { delta, .. } => {
                self.append_assistant_delta(false, &delta);
            }
            SurfaceEvent::ToolProgress { preview, .. } => {
                self.push_recent_event(StatusTone::Info, preview.clone(), "now");
                self.status_notice = Some(preview);
                self.bump_dirty();
            }
            SurfaceEvent::WorkflowProgress {
                turn_id,
                workflow,
                label,
                completed_steps,
                total_steps,
                steps,
            } => {
                self.active_workflow = workflow;
                self.active_steps = steps.clone();
                let pct = if total_steps == 0 {
                    100
                } else {
                    ((u16::from(completed_steps) * 100) / u16::from(total_steps)).min(100) as u8
                };
                self.runtime.progress_pct = pct.max(12);
                let active_label = steps
                    .iter()
                    .find(|s| s.state == WorkflowStepState::Active)
                    .map(|s| format!("Step: {}", s.label))
                    .unwrap_or_else(|| format!("Workflow {completed_steps}/{total_steps}"));
                self.push_recent_event(StatusTone::Running, active_label.clone(), "now");

                // Update existing workflow card for `turn_id` in place if present.
                let mut updated = false;
                for card in self.cards.iter_mut().rev() {
                    if let TimelineCard::WorkflowExecution {
                        turn_id: card_tid,
                        pct: card_pct,
                        steps: card_steps,
                        status_line,
                        ..
                    } = card
                        && *card_tid == turn_id.0
                    {
                        *card_pct = pct;
                        *card_steps = steps.clone();
                        *status_line = active_label.clone();
                        updated = true;
                        break;
                    }
                }
                if !updated {
                    self.push_card(TimelineCard::WorkflowExecution {
                        turn_id: turn_id.0,
                        workflow,
                        title: label,
                        pct,
                        steps,
                        status_line: active_label,
                    });
                } else {
                    self.bump_dirty();
                }
            }
            SurfaceEvent::EvidencePublished {
                turn_id,
                title,
                summary,
                artifact_ref,
            } => {
                if let Some(TimelineCard::Message {
                    is_user: false,
                    artifact_count,
                    ..
                }) = self
                    .cards
                    .iter_mut()
                    .rev()
                    .find(|c| matches!(c, TimelineCard::Message { is_user: false, .. }))
                {
                    *artifact_count = artifact_count.saturating_add(1);
                }
                self.push_recent_event(StatusTone::Ok, format!("Evidence: {title}"), "now");
                self.push_card(TimelineCard::Evidence {
                    turn_id: turn_id.0,
                    title,
                    summary,
                    artifact_ref,
                });
            }
            SurfaceEvent::RuntimeTelemetry {
                turn_id,
                total_tokens,
                tokens_per_sec,
                kv_z1_pct,
                kv_z2_pct,
                kv_z3_pct,
                kv_total_pct,
            } => {
                self.runtime.turn_number = turn_id.0;
                self.runtime.total_tokens = total_tokens;
                self.runtime.tokens_per_sec = tokens_per_sec;
                self.runtime.kv_z1_pct = kv_z1_pct;
                self.runtime.kv_z2_pct = kv_z2_pct;
                self.runtime.kv_z3_pct = kv_z3_pct;
                self.runtime.kv_total_pct = kv_total_pct;
                self.bump_dirty();
            }
            SurfaceEvent::TurnParked {
                turn_id,
                reason_summary,
                prompt_digest,
            } => {
                self.seal_streaming_messages();
                self.turn_status = TurnStatus::Parked;
                self.active_turn_id = Some(turn_id.0);
                let digest_hex = prompt_digest.as_ref().map(wire::encode_hex_32);
                let consequence = match &digest_hex {
                    Some(h) => format!(
                        "SHA-256 digest {}…{} must match before sandbox execution.",
                        &h[..8],
                        &h[56..]
                    ),
                    None => String::from("Execution is paused until you approve or reject."),
                };
                self.push_recent_event(
                    StatusTone::Attention,
                    format!("Approval required (turn #{})", turn_id.0),
                    "now",
                );
                self.push_card(TimelineCard::ApprovalRequired {
                    turn_id: turn_id.0,
                    question: reason_summary,
                    consequence,
                    digest_hex,
                    raw_digest: prompt_digest,
                    pending: false,
                });
                self.status_notice = Some(String::from(
                    "Approval required — press y to approve or n to reject",
                ));
            }
            SurfaceEvent::TurnFinished { turn_id, status } => {
                self.seal_streaming_messages();
                self.cards.retain(|c| {
                    !matches!(
                        c,
                        TimelineCard::ApprovalRequired {
                            turn_id: tid,
                            ..
                        } if *tid == turn_id.0
                    )
                });
                self.rebuild_fenwick();
                self.turn_status = status;
                self.active_turn_id = None;
                self.runtime.progress_pct = if status == TurnStatus::Sealed { 100 } else { 0 };
                self.runtime.eta_label = String::from("—");
                let tone = if status == TurnStatus::Interrupted {
                    StatusTone::Warn
                } else {
                    StatusTone::Ok
                };
                self.push_recent_event(
                    tone,
                    format!("Turn #{} {:?}", turn_id.0, status),
                    "just now",
                );
                self.status_notice = Some(format!("Turn #{} finished ({:?})", turn_id.0, status));
                self.bump_dirty();
            }
            SurfaceEvent::BackpressureNotice { dropped_or_lagged } => {
                self.push_recent_event(
                    StatusTone::Warn,
                    format!("Backpressure: {dropped_or_lagged} events lagged"),
                    "now",
                );
                self.status_notice = Some(format!(
                    "Surface backpressure: {dropped_or_lagged} event(s) lagged"
                ));
                self.bump_dirty();
            }
        }
    }

    fn next_request_id(&mut self) -> RequestId {
        let id = RequestId(self.next_req_id);
        self.next_req_id = self.next_req_id.saturating_add(1);
        id
    }

    /// Executes slash commands (`/flow <name>`, `/theme <dark|light>`, `/motion`, `/scale <pct>`)
    /// locally in `O(1)` before hitting `SubmissionPort`, returning `true` if handled locally.
    pub fn try_handle_slash_command(&mut self, raw: &str) -> bool {
        let trimmed = raw.trim();
        if !trimmed.starts_with('/') {
            return false;
        }
        let mut parts = trimmed.split_whitespace();
        let cmd = parts.next().unwrap_or("");
        match cmd {
            "/flow" | "/workflow" => {
                if let Some(arg) = parts.next() {
                    if let Some(wf) = WorkflowKind::parse(arg) {
                        self.active_workflow = wf;
                        self.status_notice = Some(format!("Selected workflow: {}", wf.as_str()));
                    } else {
                        self.status_notice = Some(format!("Unknown workflow `{arg}`"));
                    }
                } else {
                    self.status_notice = Some(format!(
                        "Active workflow: {} (options: generalist, planning, research, engineering, bounded_rsi)",
                        self.active_workflow.as_str()
                    ));
                }
                self.bump_dirty();
                true
            }
            "/theme" => {
                match parts.next() {
                    Some("light") => self.set_theme(ThemePref::Light, true),
                    Some("dark") => self.set_theme(ThemePref::Dark, false),
                    _ => {
                        let next = match self.prefs.resolved_theme {
                            HxTheme::Dark => ThemePref::Light,
                            HxTheme::Light => ThemePref::Dark,
                        };
                        self.set_theme(next, next == ThemePref::Light);
                    }
                }
                self.status_notice = Some(format!("Theme: {}", self.prefs.resolved_theme.as_str()));
                true
            }
            "/motion" => {
                self.prefs.reduced_motion = !self.prefs.reduced_motion;
                self.status_notice = Some(format!("Reduced motion: {}", self.prefs.reduced_motion));
                self.bump_dirty();
                true
            }
            "/scale" => {
                if let Some(pct) = parts.next().and_then(|s| s.parse::<u16>().ok()) {
                    self.set_text_scale_pct(pct);
                    self.status_notice =
                        Some(format!("Text scale: {}%", self.prefs.text_scale_pct));
                }
                true
            }
            _ => false,
        }
    }

    /// Submits the current `composer_input` into `sub` using `lane_override` or `self.composer_lane` (`O(1)`).
    pub fn submit_composer(
        &mut self,
        sub: &mut dyn SubmissionPort,
        lane_override: Option<ComposerLane>,
    ) {
        let text = self.composer_input.trim().to_owned();
        if text.is_empty() {
            return;
        }
        if self.try_handle_slash_command(&text) {
            self.composer_input.clear();
            return;
        }

        let effective_lane = lane_override.unwrap_or(self.composer_lane);
        let is_busy = matches!(self.turn_status, TurnStatus::Active | TurnStatus::Parked);
        let kind = match (is_busy, effective_lane) {
            (true, ComposerLane::FollowUp) => SubmissionKind::FollowUp { text: text.clone() },
            (true, ComposerLane::Auto | ComposerLane::Steer) => {
                SubmissionKind::Steer { text: text.clone() }
            }
            (false, _) => SubmissionKind::NewTurn {
                text: text.clone(),
                workflow: Some(self.active_workflow),
            },
        };
        let label = match &kind {
            SubmissionKind::Steer { .. } => "Steer queued",
            SubmissionKind::FollowUp { .. } => "Follow-up queued",
            _ => "Submitted",
        };
        let author = match &kind {
            SubmissionKind::Steer { .. } => "You · Steer",
            SubmissionKind::FollowUp { .. } => "You · Follow-up",
            _ => "You",
        };
        let req = Submission {
            request_id: self.next_request_id(),
            work_item_id: self.work_item_id(),
            kind,
        };
        match sub.submit(req) {
            Ok(_) => {
                if !is_busy {
                    self.task_title = format!(
                        "{}: {}",
                        capitalize_word(self.active_workflow.as_str()),
                        truncate_chars(&text, 34)
                    );
                    self.task_subtitle = truncate_chars(&text, 88);
                }
                self.composer_input.clear();
                self.auto_scroll = true;
                self.push_card(TimelineCard::Message {
                    is_user: true,
                    author_label: String::from(author),
                    age_label: String::from("just now"),
                    body: text,
                    reasoning: None,
                    artifact_count: 0,
                    streaming: false,
                });
                self.status_notice = Some(String::from(label));
                self.last_error = None;
            }
            Err(SubmissionError::QueueFull { lane, capacity }) => {
                self.last_error = Some(format!("Queue full ({lane:?}, cap={capacity})"));
                self.status_notice = self.last_error.clone();
                self.bump_dirty();
            }
            Err(err) => {
                self.last_error = Some(format!("Submission rejected: {err:?}"));
                self.status_notice = self.last_error.clone();
                self.bump_dirty();
            }
        }
    }

    /// Requests cancellation of the active turn via `SubmissionPort` (`O(1)`).
    pub fn submit_abort(&mut self, sub: &mut dyn SubmissionPort) {
        let turn_id = TurnId(self.active_turn_id.unwrap_or(0));
        let req = Submission {
            request_id: self.next_request_id(),
            work_item_id: self.work_item_id(),
            kind: SubmissionKind::AbortTurn { turn_id },
        };
        let _ = sub.submit(req);
        self.status_notice = Some(String::from("Stop requested…"));
        self.bump_dirty();
    }

    /// Resolves an active `ApprovalRequired` park with SHA-256 digest binding (`O(K)`).
    pub fn submit_resolve_park(
        &mut self,
        sub: &mut dyn SubmissionPort,
        turn_id: u64,
        approved: bool,
        note: Option<String>,
    ) {
        let approved_digest = self.cards.iter().rev().find_map(|c| match c {
            TimelineCard::ApprovalRequired {
                turn_id: tid,
                raw_digest,
                ..
            } if *tid == turn_id => *raw_digest,
            _ => None,
        });
        let req = Submission {
            request_id: self.next_request_id(),
            work_item_id: self.work_item_id(),
            kind: SubmissionKind::ResolvePark {
                turn_id: TurnId(turn_id),
                approved,
                approved_digest,
                note,
            },
        };
        match sub.submit(req) {
            Ok(_) => {
                for card in &mut self.cards {
                    if let TimelineCard::ApprovalRequired {
                        turn_id: tid,
                        pending,
                        ..
                    } = card
                        && *tid == turn_id
                    {
                        *pending = true;
                    }
                }
                self.push_recent_event(
                    if approved {
                        StatusTone::Info
                    } else {
                        StatusTone::Warn
                    },
                    if approved {
                        String::from("You approved changes")
                    } else {
                        String::from("You rejected changes")
                    },
                    "now",
                );
                self.status_notice = Some(if approved {
                    String::from("Approved parked action")
                } else {
                    String::from("Rejected parked action")
                });
                self.bump_dirty();
            }
            Err(err) => {
                self.last_error = Some(format!("Approval failed: {err:?}"));
                self.status_notice = self.last_error.clone();
                self.bump_dirty();
            }
        }
    }
}

fn capitalize_word(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) => {
            let mut out = String::with_capacity(s.len());
            out.extend(c.to_uppercase());
            out.push_str(chars.as_str());
            out
        }
        None => String::new(),
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return String::from(s);
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use hexcore_ports::surface::BoundedSurfaceQueue;

    use super::*;

    #[test]
    fn store_reduces_turns_workflows_approvals_and_slash_commands() {
        let wi = WorkItemId(7);
        let mut queue = BoundedSurfaceQueue::new(wi, 8, 64);
        let mut store = UiWorkspaceStore::new(UiConfig {
            work_item_id: 7,
            ..UiConfig::default()
        });

        // Slash command switches workflow locally without hitting queue.
        store.composer_input = String::from("/flow engineering");
        store.submit_composer(&mut queue, None);
        assert_eq!(store.active_workflow, WorkflowKind::Engineering);
        assert!(queue.pop_immediate_or_control().is_none());

        // Real prompt submits NewTurn with selected workflow.
        store.composer_input = String::from("Investigate scheduler critical path");
        store.submit_composer(&mut queue, None);
        let sub = queue.pop_immediate_or_control().expect("NewTurn queued");
        assert_eq!(
            sub.kind,
            SubmissionKind::NewTurn {
                text: String::from("Investigate scheduler critical path"),
                workflow: Some(WorkflowKind::Engineering),
            }
        );

        // Stream TurnStarted + WorkflowProgress + TextDelta + TurnParked with SHA-256 digest.
        let digest = [0xAB; 32];
        queue.push_event(SurfaceEvent::TurnStarted { turn_id: TurnId(1) });
        queue.push_event(SurfaceEvent::WorkflowProgress {
            turn_id: TurnId(1),
            workflow: WorkflowKind::Engineering,
            label: String::from("analyze_scheduler_path"),
            completed_steps: 2,
            total_steps: 4,
            steps: vec![
                WorkflowStepSnapshot {
                    label: String::from("Plan"),
                    state: WorkflowStepState::Done,
                },
                WorkflowStepSnapshot {
                    label: String::from("Analyze"),
                    state: WorkflowStepState::Done,
                },
                WorkflowStepSnapshot {
                    label: String::from("Optimize"),
                    state: WorkflowStepState::Active,
                },
                WorkflowStepSnapshot {
                    label: String::from("Validate"),
                    state: WorkflowStepState::Queued,
                },
            ],
        });
        queue.push_event(SurfaceEvent::TextDelta {
            turn_id: TurnId(1),
            delta: String::from("Found 27% gain."),
        });
        queue.sync_from_ledger(
            TurnStatus::Parked,
            Some(TurnId(1)),
            &hexcore_ports::surface::SessionLedger::new(wi),
        );
        queue.push_event(SurfaceEvent::TurnParked {
            turn_id: TurnId(1),
            reason_summary: String::from("Apply the proposed scheduler optimizations?"),
            prompt_digest: Some(digest),
        });

        store.poll_events(&mut queue, 16);
        assert_eq!(store.turn_status, TurnStatus::Parked);
        assert_eq!(
            store.active_approval().map(|(id, d, _)| (id, d)),
            Some((1, Some(digest)))
        );

        // Approving carries the exact 32-byte SHA-256 digest across SubmissionPort.
        store.submit_resolve_park(&mut queue, 1, true, None);
        let resolved = queue
            .pop_immediate_or_control()
            .expect("ResolvePark queued");
        assert_eq!(
            resolved.kind,
            SubmissionKind::ResolvePark {
                turn_id: TurnId(1),
                approved: true,
                approved_digest: Some(digest),
                note: None,
            }
        );
    }
}
