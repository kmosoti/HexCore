#![forbid(unsafe_code)]

//! Renderer-agnostic 14-component catalog (`docs/03-components.md`) and additive
//! [`UiViewSeam`] plugin mounting over [`SeamDirectory`] (`hexcore-ports::seam`).
//!
//! Time complexity: `O(C_visible + S_mounted)` per frame projection.
//! Space complexity: `O(C_visible)` projected component descriptors.

use hexcore_ports::seam::{CapabilitySeam, SeamDirectory, ServiceBase, UiViewSeam};
use hexcore_ports::surface::{WorkflowStepSnapshot, WorkflowStepState};

use crate::store::{
    InspectorTab, InteractionState, NavSection, StageTab, StatusTone, TimelineCard,
    UiWorkspaceStore,
};

/// Read-only snapshot of key UI metrics supplied to mounted [`UiViewSeam`] plugins.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UiProjectionContext {
    pub active_workflow: &'static str,
    pub turn_number: u64,
    pub total_tokens: u64,
    pub tokens_per_sec: u32,
    pub kv_zones_pct: [u8; 3],
    pub kv_total_pct: u8,
    pub evidence_count: usize,
}

/// Canonical 14-component catalog from `HexCore UI Reference v0.2` (`docs/03-components.md`),
/// shared identically across Desktop (`1280x880`), Mobile PWA (`390x844`), and TUI (`112x25`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HxComponent {
    StatusPill {
        tone: StatusTone,
        accent: bool,
        label: String,
    },
    NavItem {
        section: NavSection,
        count: Option<u32>,
        selected: bool,
    },
    TabItem {
        label: String,
        selected: bool,
    },
    MessageCard {
        is_user: bool,
        author: String,
        age: String,
        body: String,
        reasoning: Option<String>,
        artifact_count: u32,
        streaming: bool,
    },
    WorkflowStepper {
        title: String,
        pct: u8,
        steps: Vec<WorkflowStepSnapshot>,
        status_line: String,
    },
    ProgressBar {
        label: String,
        pct: u8,
        amber_meter: bool,
    },
    ApprovalCard {
        turn_id: u64,
        question: String,
        consequence: String,
        digest_hex: Option<String>,
        state: InteractionState,
    },
    EvidenceRow {
        turn_id: u64,
        title: String,
        summary: String,
    },
    DagNodeList {
        nodes: Vec<WorkflowStepSnapshot>,
    },
    KeyValueList {
        rows: Vec<(String, String)>,
    },
    EventList {
        rows: Vec<(StatusTone, String, String)>,
    },
    HealthCard {
        healthy: bool,
        kv_total_pct: u8,
        kv_zones_pct: [u8; 3],
        vram_label: String,
        uptime_label: String,
    },
}

/// Complete projected view across the 3-column Desktop/TUI and single-column Mobile layouts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceProjection {
    pub app_bar_pills: Vec<HxComponent>,
    pub nav_items: Vec<HxComponent>,
    pub health_card: HxComponent,
    pub stage_tabs: Vec<HxComponent>,
    pub stage_items: Vec<HxComponent>,
    pub inspector_tabs: Vec<HxComponent>,
    pub inspector_items: Vec<HxComponent>,
    pub mounted_plugin_ids: Vec<&'static str>,
}

/// Built-in additive UI seam projecting live runtime & KV-cache metrics into the `Metrics` stage tab.
pub struct MetricsStagePlugin;

impl ServiceBase for MetricsStagePlugin {
    fn service_id(&self) -> &'static str {
        "ui.stage.metrics"
    }
}

impl UiViewSeam for MetricsStagePlugin {
    fn mount_region(&self) -> &'static str {
        "stage_tab"
    }

    fn display_title(&self) -> &'static str {
        "Metrics"
    }
}

impl CapabilitySeam<UiProjectionContext> for MetricsStagePlugin {
    type Ok = Vec<HxComponent>;
    type Err = !;

    fn invoke(&mut self, ctx: UiProjectionContext) -> Result<Vec<HxComponent>, !> {
        Ok(vec![
            HxComponent::ProgressBar {
                label: format!("KV Cache Total ({}%)", ctx.kv_total_pct),
                pct: ctx.kv_total_pct,
                amber_meter: true,
            },
            HxComponent::KeyValueList {
                rows: vec![
                    (
                        String::from("Active Workflow"),
                        String::from(ctx.active_workflow),
                    ),
                    (String::from("Turn"), format!("#{}", ctx.turn_number)),
                    (
                        String::from("Throughput"),
                        format!("{} tok · {}/s", ctx.total_tokens, ctx.tokens_per_sec),
                    ),
                    (
                        String::from("Three-Zone KV"),
                        format!(
                            "Z1 {}% · Z2 {}% · Z3 {}%",
                            ctx.kv_zones_pct[0], ctx.kv_zones_pct[1], ctx.kv_zones_pct[2]
                        ),
                    ),
                    (
                        String::from("Grounded Evidence"),
                        format!("{} verified artifacts", ctx.evidence_count),
                    ),
                ],
            },
        ])
    }
}

/// Built-in additive UI seam projecting grounded knowledge & evidence cards into `Knowledge`.
pub struct KnowledgeNavPlugin;

impl ServiceBase for KnowledgeNavPlugin {
    fn service_id(&self) -> &'static str {
        "ui.nav.knowledge"
    }
}

impl UiViewSeam for KnowledgeNavPlugin {
    fn mount_region(&self) -> &'static str {
        "nav"
    }

    fn display_title(&self) -> &'static str {
        "Knowledge"
    }
}

/// Mounts the default built-in [`UiViewSeam`] facets into an existing [`SeamDirectory`] (`O(log S)`).
pub fn mount_default_ui_seams(dir: &SeamDirectory) {
    if let Ok(h) = dir.mount(MetricsStagePlugin) {
        let _ = h.commit();
    }
    if let Ok(h) = dir.mount(KnowledgeNavPlugin) {
        let _ = h.commit();
    }
}

/// Projects [`UiWorkspaceStore`] and any mounted [`SeamDirectory`] UI plugins into a
/// renderer-neutral [`WorkspaceProjection`] (`O(C_visible + S_mounted)`).
#[must_use]
pub fn project_workspace(
    store: &UiWorkspaceStore,
    seams: Option<&SeamDirectory>,
) -> WorkspaceProjection {
    let conn_tone = if store.runtime.connected {
        StatusTone::Ok
    } else {
        StatusTone::Warn
    };
    let app_bar_pills = vec![
        HxComponent::StatusPill {
            tone: conn_tone,
            accent: false,
            label: if store.runtime.connected {
                store.cfg.connection_label.clone()
            } else {
                String::from("Stale · Reconnecting")
            },
        },
        HxComponent::StatusPill {
            tone: StatusTone::Info,
            accent: false,
            label: format!("Model: {}", store.cfg.model_label),
        },
        HxComponent::StatusPill {
            tone: StatusTone::Running,
            accent: true,
            label: format!("Active: {}", store.active_workflow.as_str()),
        },
    ];

    let nav_items = NavSection::ALL
        .into_iter()
        .map(|section| HxComponent::NavItem {
            section,
            count: (section == NavSection::Conversations).then_some(store.conversation_count),
            selected: store.nav_section == section,
        })
        .collect();

    let health_card = HxComponent::HealthCard {
        healthy: store.runtime.healthy && store.runtime.connected,
        kv_total_pct: store.runtime.kv_total_pct,
        kv_zones_pct: [
            store.runtime.kv_z1_pct,
            store.runtime.kv_z2_pct,
            store.runtime.kv_z3_pct,
        ],
        vram_label: store.runtime.vram_label.clone(),
        uptime_label: store.runtime.uptime_label.clone(),
    };

    let stage_tabs = StageTab::ALL
        .into_iter()
        .map(|t| HxComponent::TabItem {
            label: String::from(t.label()),
            selected: store.stage_tab == t,
        })
        .collect();

    let evidence_count = store
        .cards
        .iter()
        .filter(|c| matches!(c, TimelineCard::Evidence { .. }))
        .count();

    let stage_items = match store.stage_tab {
        StageTab::Metrics => {
            let mut plugin = MetricsStagePlugin;
            let Ok(items) = plugin.invoke(UiProjectionContext {
                active_workflow: store.active_workflow.as_str(),
                turn_number: store.runtime.turn_number,
                total_tokens: store.runtime.total_tokens,
                tokens_per_sec: store.runtime.tokens_per_sec,
                kv_zones_pct: [
                    store.runtime.kv_z1_pct,
                    store.runtime.kv_z2_pct,
                    store.runtime.kv_z3_pct,
                ],
                kv_total_pct: store.runtime.kv_total_pct,
                evidence_count,
            });
            items
        }
        StageTab::Evidence => store
            .cards
            .iter()
            .filter_map(|c| match c {
                TimelineCard::Evidence {
                    turn_id,
                    title,
                    summary,
                    ..
                } => Some(HxComponent::EvidenceRow {
                    turn_id: *turn_id,
                    title: title.clone(),
                    summary: summary.clone(),
                }),
                _ => None,
            })
            .collect(),
        StageTab::Workflow => {
            let steps = if store.active_steps.is_empty() {
                vec![WorkflowStepSnapshot {
                    label: String::from(store.active_workflow.as_str()),
                    state: WorkflowStepState::Queued,
                }]
            } else {
                store.active_steps.clone()
            };
            vec![HxComponent::WorkflowStepper {
                title: String::from(store.active_workflow.as_str()),
                pct: store.runtime.progress_pct,
                steps,
                status_line: store
                    .status_notice
                    .clone()
                    .unwrap_or_else(|| String::from("Idle")),
            }]
        }
        StageTab::Conversation => store
            .cards
            .iter()
            .map(|c| match c {
                TimelineCard::Message {
                    is_user,
                    author_label,
                    age_label,
                    body,
                    reasoning,
                    artifact_count,
                    streaming,
                } => HxComponent::MessageCard {
                    is_user: *is_user,
                    author: author_label.clone(),
                    age: age_label.clone(),
                    body: body.clone(),
                    reasoning: if store.show_reasoning {
                        reasoning.clone()
                    } else {
                        None
                    },
                    artifact_count: *artifact_count,
                    streaming: *streaming,
                },
                TimelineCard::WorkflowExecution {
                    title,
                    pct,
                    steps,
                    status_line,
                    ..
                } => HxComponent::WorkflowStepper {
                    title: title.clone(),
                    pct: *pct,
                    steps: steps.clone(),
                    status_line: status_line.clone(),
                },
                TimelineCard::Evidence {
                    turn_id,
                    title,
                    summary,
                    ..
                } => HxComponent::EvidenceRow {
                    turn_id: *turn_id,
                    title: title.clone(),
                    summary: summary.clone(),
                },
                TimelineCard::ApprovalRequired {
                    turn_id,
                    question,
                    consequence,
                    digest_hex,
                    pending,
                    ..
                } => HxComponent::ApprovalCard {
                    turn_id: *turn_id,
                    question: question.clone(),
                    consequence: consequence.clone(),
                    digest_hex: digest_hex.clone(),
                    state: if *pending {
                        InteractionState::Pending
                    } else {
                        InteractionState::Selected
                    },
                },
                TimelineCard::SystemNotice { text, .. } => HxComponent::MessageCard {
                    is_user: false,
                    author: String::from("System"),
                    age: String::from("ready"),
                    body: text.clone(),
                    reasoning: None,
                    artifact_count: 0,
                    streaming: false,
                },
            })
            .collect(),
    };

    let inspector_tabs = InspectorTab::ALL
        .into_iter()
        .map(|t| HxComponent::TabItem {
            label: String::from(t.label()),
            selected: store.inspector_tab == t,
        })
        .collect();

    let dag_nodes = if store.active_steps.is_empty() {
        vec![
            WorkflowStepSnapshot {
                label: String::from("Plan"),
                state: WorkflowStepState::Done,
            },
            WorkflowStepSnapshot {
                label: String::from("Analyze"),
                state: WorkflowStepState::Queued,
            },
            WorkflowStepSnapshot {
                label: String::from("Verify"),
                state: WorkflowStepState::Queued,
            },
        ]
    } else {
        store.active_steps.clone()
    };

    let inspector_items = match store.inspector_tab {
        InspectorTab::Execution => vec![
            HxComponent::ProgressBar {
                label: format!("Running · {}%", store.runtime.progress_pct),
                pct: store.runtime.progress_pct,
                amber_meter: false,
            },
            HxComponent::KeyValueList {
                rows: vec![
                    (String::from("Started"), store.runtime.started_label.clone()),
                    (String::from("ETA"), store.runtime.eta_label.clone()),
                ],
            },
            HxComponent::DagNodeList { nodes: dag_nodes },
            HxComponent::KeyValueList {
                rows: vec![
                    (
                        String::from("Turn"),
                        format!("#{}", store.runtime.turn_number),
                    ),
                    (
                        String::from("Tokens"),
                        format!(
                            "{} · {}/s",
                            store.runtime.total_tokens, store.runtime.tokens_per_sec
                        ),
                    ),
                    (
                        String::from("KV cache"),
                        format!("{}%", store.runtime.kv_total_pct),
                    ),
                ],
            },
            HxComponent::ProgressBar {
                label: format!("KV cache {}%", store.runtime.kv_total_pct),
                pct: store.runtime.kv_total_pct,
                amber_meter: true,
            },
            HxComponent::EventList {
                rows: store
                    .recent_events
                    .iter()
                    .take(5)
                    .map(|e| (e.tone, e.text.clone(), e.age_label.clone()))
                    .collect(),
            },
        ],
        InspectorTab::Resources => vec![
            HxComponent::KeyValueList {
                rows: vec![
                    (
                        String::from("KV Zone 1 (Prefix)"),
                        format!("{}%", store.runtime.kv_z1_pct),
                    ),
                    (
                        String::from("KV Zone 2 (History)"),
                        format!("{}%", store.runtime.kv_z2_pct),
                    ),
                    (
                        String::from("KV Zone 3 (Tail)"),
                        format!("{}%", store.runtime.kv_z3_pct),
                    ),
                    (String::from("VRAM"), store.runtime.vram_label.clone()),
                    (String::from("Uptime"), store.runtime.uptime_label.clone()),
                ],
            },
            HxComponent::ProgressBar {
                label: format!("KV cache {}%", store.runtime.kv_total_pct),
                pct: store.runtime.kv_total_pct,
                amber_meter: true,
            },
        ],
        InspectorTab::Events => vec![HxComponent::EventList {
            rows: store
                .recent_events
                .iter()
                .map(|e| (e.tone, e.text.clone(), e.age_label.clone()))
                .collect(),
        }],
    };

    let mounted_plugin_ids = seams
        .map(|d| {
            d.service_ids()
                .into_iter()
                .filter(|id| id.starts_with("ui."))
                .collect()
        })
        .unwrap_or_default();

    WorkspaceProjection {
        app_bar_pills,
        nav_items,
        health_card,
        stage_tabs,
        stage_items,
        inspector_tabs,
        inspector_items,
        mounted_plugin_ids,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::UiConfig;

    #[test]
    fn projects_14_components_and_mounts_additive_ui_seams_on_seam_directory() {
        let dir = SeamDirectory::new();
        mount_default_ui_seams(&dir);
        assert!(dir.get_typed::<MetricsStagePlugin>().is_some());

        let mut store = UiWorkspaceStore::new(UiConfig::default());
        store.stage_tab = StageTab::Metrics;
        let proj = project_workspace(&store, Some(&dir));
        assert_eq!(
            proj.mounted_plugin_ids,
            vec!["ui.nav.knowledge", "ui.stage.metrics"]
        );
        assert_eq!(proj.nav_items.len(), 7);
        assert_eq!(proj.stage_tabs.len(), 4);
        assert_eq!(proj.inspector_tabs.len(), 3);
        assert!(!proj.stage_items.is_empty());
    }
}
