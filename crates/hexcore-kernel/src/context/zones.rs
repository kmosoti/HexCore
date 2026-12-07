//! Three-Zone Stratified Context Assembly and monotonic prefix-cache invariants (`#11`).
//!
//! Time complexity:
//! - `SessionPrefix::new`: `O(R + T log T + M log M + B_1)`.
//! - `StratifiedContext::encode_wire_parts`: `O(B)` where `B = B_1 + B_2 + B_3`.
//! - `PrefixStabilityTracker::verify_step`: `O(B_1 + B_2)` (deterministic byte-prefix check).
//!   Space complexity: `O(min(R, 32_768) + B)`.

use alloc::alloc::Global;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::alloc::Allocator;

use crate::context::reasoning::ProjectedReasoning;
use crate::ledger::{EventId, StepId, ToolCallId, TurnId};

/// Maximum UTF-8 byte length permitted for cascaded `AGENTS.md` rules in Zone 1.
pub const MAX_RULE_BYTES: usize = 32 * 1024;

/// Fixed suffix appended when cascaded rules are clamped under `ClampUtf8Boundary`.
pub const RULE_TRUNCATION_MARKER: &str = "\n[truncated: <=32KiB cap]";

/// Maximum UTF-8 byte length permitted per deferred MCP namespace summary in Zone 1.
pub const MAX_MCP_SUMMARY_BYTES: usize = 128;

/// Default inline tool-output token cap before Arena/Spill preview routing.
pub const DEFAULT_INLINE_TOOL_TOKEN_CAP: u32 = 1_500;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

/// Policy governing cascaded `AGENTS.md` rule inputs exceeding `MAX_RULE_BYTES`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleOverflowPolicy {
    /// Reject session initialization if total rule bytes exceed `32_768`.
    Reject,
    /// Clamp at a UTF-8 code-point boundary and append `RULE_TRUNCATION_MARKER`.
    ClampUtf8Boundary,
}

/// Errors emitted by stratified context projection, reasoning hygiene, and token metering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContextError {
    RuleCapExceeded {
        actual_bytes: usize,
        max_bytes: usize,
    },
    McpDigestTooLarge {
        namespace: String,
        actual_bytes: usize,
    },
    Zone1MutationAttempt {
        event_seq: u64,
    },
    PrefixInvariantViolation {
        expected_hash: u64,
        actual_hash: u64,
    },
    MissingIntraTurnReasoning {
        turn_id: TurnId,
        step_id: StepId,
    },
    SealedReasoningLeak {
        turn_id: TurnId,
    },
    IncompatibleRedactedThinking {
        turn_id: TurnId,
    },
    InvalidBudgetConfig,
    StaleCompactionRejected {
        epoch: u64,
        covered_through_seq: u64,
    },
    BudgetExhausted {
        effective_tokens: u64,
        usable_budget: u64,
    },
    LedgerAppendFailed,
    ArenaExhausted,
}

/// Compact Zone 1 descriptor for deferred MCP servers (zero upfront full tool schemas).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpNamespaceDigest {
    pub namespace: String,
    pub tool_count: u16,
    pub schema_sha256: [u8; 32],
    /// Deterministic compact summary, strictly `<= 128` UTF-8 bytes.
    pub summary: String,
}

/// Core tool descriptor sorted canonically by `name` in Zone 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreToolDescriptor {
    pub name: String,
    pub canonical_schema_json: String,
}

/// Immutable Zone 1 prefix frozen at `SessionInit`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionPrefix {
    pub system_identity: String,
    pub initial_sandbox_posture: String,
    pub cascaded_rules_utf8: String,
    pub rules_truncated: bool,
    pub core_tools: BTreeMap<String, CoreToolDescriptor>,
    pub mcp_digests: BTreeMap<String, McpNamespaceDigest>,
    pub prefix_hash: u64,
}

impl SessionPrefix {
    /// Builds and hashes an immutable Zone 1 prefix with deterministic tool/digest sorting
    /// and strict `<= 32 KiB` cascaded rule enforcement.
    pub fn new(
        system_identity: String,
        initial_sandbox_posture: String,
        rule_layers: &[&str],
        rule_policy: RuleOverflowPolicy,
        tools: Vec<CoreToolDescriptor>,
        mcp_digests: Vec<McpNamespaceDigest>,
    ) -> Result<Self, ContextError> {
        let (cascaded_rules_utf8, rules_truncated) =
            clamp_cascaded_rules(rule_layers, rule_policy)?;

        let mut core_tools = BTreeMap::new();
        for tool in tools {
            core_tools.insert(tool.name.clone(), tool);
        }

        let mut digests = BTreeMap::new();
        for digest in mcp_digests {
            if digest.summary.len() > MAX_MCP_SUMMARY_BYTES {
                return Err(ContextError::McpDigestTooLarge {
                    namespace: digest.namespace,
                    actual_bytes: digest.summary.len(),
                });
            }
            digests.insert(digest.namespace.clone(), digest);
        }

        let mut prefix = Self {
            system_identity,
            initial_sandbox_posture,
            cascaded_rules_utf8,
            rules_truncated,
            core_tools,
            mcp_digests: digests,
            prefix_hash: 0,
        };
        let encoded = encode_zone1_bytes(&prefix);
        prefix.prefix_hash = fnv1a_64(&encoded);
        Ok(prefix)
    }
}

/// Concatenates cascaded `AGENTS.md` rule layers and enforces `MAX_RULE_BYTES`.
pub fn clamp_cascaded_rules(
    layers: &[&str],
    policy: RuleOverflowPolicy,
) -> Result<(String, bool), ContextError> {
    let mut joined = String::new();
    for layer in layers {
        if layer.is_empty() {
            continue;
        }
        if !joined.is_empty() {
            joined.push_str("\n\n");
        }
        joined.push_str(layer);
    }

    if joined.len() <= MAX_RULE_BYTES {
        return Ok((joined, false));
    }

    match policy {
        RuleOverflowPolicy::Reject => Err(ContextError::RuleCapExceeded {
            actual_bytes: joined.len(),
            max_bytes: MAX_RULE_BYTES,
        }),
        RuleOverflowPolicy::ClampUtf8Boundary => {
            let max_prefix = MAX_RULE_BYTES.saturating_sub(RULE_TRUNCATION_MARKER.len());
            let cut = joined.floor_char_boundary(max_prefix);
            joined.truncate(cut);
            joined.push_str(RULE_TRUNCATION_MARKER);
            Ok((joined, true))
        }
    }
}

/// Bounded Zone 2 representation of a tool output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolOutputView {
    Inline {
        utf8: String,
    },
    HandlePreview {
        handle_id: u64,
        head_utf8: String,
        tail_utf8: String,
        total_bytes: u64,
    },
    SpillPreview {
        spill_key: String,
        head_utf8: String,
        tail_utf8: String,
        total_bytes: u64,
    },
}

/// Structured tool invocation metadata projected from `SessionEvent::ToolCallProposed`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectedToolCall {
    pub id: ToolCallId,
    pub name: String,
    pub arguments_json: String,
}

/// Append-only derived Zone 2 entry projected from the `SessionEvent` tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DerivedTurnEntry {
    CompactionSummary {
        epoch: u64,
        covered_through_event: EventId,
        covered_through_seq: u64,
        summary_utf8: String,
    },
    UserMessage {
        turn_id: TurnId,
        text: String,
    },
    AssistantStep {
        turn_id: TurnId,
        step_id: StepId,
        reasoning: ProjectedReasoning,
        visible_text: String,
        tool_call_ids: Vec<ToolCallId>,
        tool_calls: Vec<ProjectedToolCall>,
    },
    ToolResult {
        turn_id: TurnId,
        call_id: ToolCallId,
        tool_name: String,
        view: ToolOutputView,
    },
}

/// Explicit provider cache boundary separating Zones 1-2 from Zone 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheBreakpoint {
    pub compaction_epoch: u64,
    pub anchored_event_seq: u64,
    pub zone12_prefix_hash: u64,
}

/// Volatile per-step entries placed strictly after `CacheBreakpoint`.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct VolatileTail {
    pub graph_memory_edges: Vec<String>,
    pub cwd_delta: Option<String>,
    pub permission_delta: Option<String>,
    pub active_checklist: Option<String>,
    pub steering_feedback: Vec<String>,
    pub remaining_headroom_tokens: u64,
}

/// Structured kernel projection allocated inside step arena `A`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StratifiedContext<A: Allocator = Global> {
    pub zone1: SessionPrefix,
    pub zone2_entries: Vec<DerivedTurnEntry, A>,
    pub cache_breakpoint: CacheBreakpoint,
    pub zone3: VolatileTail,
    pub active_open_turn: Option<TurnId>,
}

/// Canonical serialized byte segments mapped 1-to-1 into `hexcore_ports::model::StratifiedPrompt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StratifiedWireParts {
    pub zone1_immutable_prefix: Vec<u8>,
    pub zone2_event_surface: Vec<u8>,
    pub cache_breakpoint_id: u64,
    pub zone3_volatile_tail: Vec<u8>,
    pub max_output_tokens: u32,
    pub attempt_id: u64,
    pub active_turn_id: Option<u64>,
    pub sealed_zone2_bytes_len: usize,
}

impl<A: Allocator> StratifiedContext<A> {
    /// Serializes structured zones into canonical deterministic byte slices.
    #[must_use]
    pub fn encode_wire_parts(
        &self,
        max_output_tokens: u32,
        attempt_id: u64,
    ) -> StratifiedWireParts {
        let mut zone2_event_surface = Vec::new();
        let mut sealed_zone2_bytes_len: Option<usize> = None;
        for entry in &self.zone2_entries {
            if sealed_zone2_bytes_len.is_none()
                && let (Some(open_tid), DerivedTurnEntry::AssistantStep { turn_id, .. }) =
                    (self.active_open_turn, entry)
                && *turn_id == open_tid
            {
                sealed_zone2_bytes_len = Some(zone2_event_surface.len());
            }
            encode_zone2_entry_into(&mut zone2_event_surface, entry);
        }
        let sealed_len = sealed_zone2_bytes_len.unwrap_or(zone2_event_surface.len());
        StratifiedWireParts {
            zone1_immutable_prefix: encode_zone1_bytes(&self.zone1),
            zone2_event_surface,
            cache_breakpoint_id: self.cache_breakpoint.compaction_epoch,
            zone3_volatile_tail: encode_zone3_bytes(&self.zone3),
            max_output_tokens,
            attempt_id,
            active_turn_id: self.active_open_turn.map(|t| t.0),
            sealed_zone2_bytes_len: sealed_len,
        }
    }
}

/// Verifies that Zone 1 prefix hash matches `expected_hash` before inference dispatch.
pub const fn verify_zone1_immutable(
    expected_hash: u64,
    zone1: &SessionPrefix,
    event_seq: u64,
) -> Result<(), ContextError> {
    if zone1.prefix_hash != expected_hash {
        return Err(ContextError::Zone1MutationAttempt { event_seq });
    }
    Ok(())
}

/// Tracks serialized `[Zone 1 || Zone 2]` prefix bytes across steps and turn seals to catch
/// any prefix-cache invalidation before model dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixStabilityTracker {
    compaction_epoch: u64,
    zone1_hash: u64,
    /// Exact `[Zone 1 || Zone 2]` bytes that must remain a strict prefix of the next step.
    /// Updated when an open turn advances or when a turn seals and freezes its folded view.
    stable_prefix_bytes: Vec<u8>,
}

impl PrefixStabilityTracker {
    /// Initializes the tracker from the session's immutable Zone 1 prefix.
    #[must_use]
    pub fn new(zone1: &SessionPrefix) -> Self {
        Self {
            compaction_epoch: 0,
            zone1_hash: zone1.prefix_hash,
            stable_prefix_bytes: encode_zone1_bytes(zone1),
        }
    }

    /// Advances epoch when a compaction splice or world-state rollover intentionally resets Zone 2.
    pub fn reset_for_compaction_epoch(&mut self, epoch: u64, zone1: &SessionPrefix) {
        self.compaction_epoch = epoch;
        self.zone1_hash = zone1.prefix_hash;
        self.stable_prefix_bytes = encode_zone1_bytes(zone1);
    }

    /// Asserts that `next_parts` preserves `stable_prefix_bytes` byte-for-byte within the same
    /// compaction epoch. Call with `seal_committed_zone2 = true` when a turn seals so the newly
    /// folded prefix becomes the baseline for subsequent turns; call with `false` during open
    /// intra-turn steps so every intra-turn step must extend monotonically.
    pub fn observe_and_verify(
        &mut self,
        next_parts: &StratifiedWireParts,
        zone1_hash: u64,
        epoch: u64,
        event_seq: u64,
        committed_zone2_prefix_len: Option<usize>,
    ) -> Result<(), ContextError> {
        if zone1_hash != self.zone1_hash {
            return Err(ContextError::Zone1MutationAttempt { event_seq });
        }
        if epoch != self.compaction_epoch {
            return Err(ContextError::PrefixInvariantViolation {
                expected_hash: fnv1a_64(&self.stable_prefix_bytes),
                actual_hash: fnv1a_64(&next_parts.zone1_immutable_prefix),
            });
        }

        let mut full_prefix = Vec::with_capacity(
            next_parts.zone1_immutable_prefix.len() + next_parts.zone2_event_surface.len(),
        );
        full_prefix.extend_from_slice(&next_parts.zone1_immutable_prefix);
        full_prefix.extend_from_slice(&next_parts.zone2_event_surface);

        if !full_prefix.starts_with(&self.stable_prefix_bytes) {
            return Err(ContextError::PrefixInvariantViolation {
                expected_hash: fnv1a_64(&self.stable_prefix_bytes),
                actual_hash: fnv1a_64(&full_prefix),
            });
        }

        match committed_zone2_prefix_len {
            // Turn sealed: freeze committed Zone 1 || Zone 2_sealed up to `committed_len`
            // so future turns extend monotonically from this sealed prefix.
            Some(committed_z2_len) => {
                let target_len = next_parts.zone1_immutable_prefix.len() + committed_z2_len;
                full_prefix.truncate(target_len.min(full_prefix.len()));
                self.stable_prefix_bytes = full_prefix;
            }
            // Open intra-turn step: entire Zone 1 || Zone 2 must be preserved by next step.
            None => {
                self.stable_prefix_bytes = full_prefix;
            }
        }
        Ok(())
    }
}

/// Computes canonical deterministic bytes for Zone 1.
#[must_use]
pub fn encode_zone1_bytes(zone1: &SessionPrefix) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"Z1");
    push_len_str(&mut buf, &zone1.system_identity);
    push_len_str(&mut buf, &zone1.initial_sandbox_posture);
    push_len_str(&mut buf, &zone1.cascaded_rules_utf8);
    buf.push(u8::from(zone1.rules_truncated));

    push_u64(&mut buf, zone1.core_tools.len() as u64);
    for (name, tool) in &zone1.core_tools {
        push_len_str(&mut buf, name);
        push_len_str(&mut buf, &tool.canonical_schema_json);
    }

    push_u64(&mut buf, zone1.mcp_digests.len() as u64);
    for (ns, digest) in &zone1.mcp_digests {
        push_len_str(&mut buf, ns);
        buf.extend_from_slice(&digest.tool_count.to_le_bytes());
        buf.extend_from_slice(&digest.schema_sha256);
        push_len_str(&mut buf, &digest.summary);
    }
    buf
}

/// Computes canonical deterministic bytes for Zone 2 entries.
#[must_use]
pub fn encode_zone2_bytes(entries: &[DerivedTurnEntry]) -> Vec<u8> {
    let mut buf = Vec::new();
    for entry in entries {
        encode_zone2_entry_into(&mut buf, entry);
    }
    buf
}

/// Appends one `DerivedTurnEntry` in canonical length-prefixed encoding.
pub fn encode_zone2_entry_into(buf: &mut Vec<u8>, entry: &DerivedTurnEntry) {
    match entry {
        DerivedTurnEntry::CompactionSummary {
            epoch,
            covered_through_event,
            covered_through_seq,
            summary_utf8,
        } => {
            buf.push(0x01);
            push_u64(buf, *epoch);
            push_u64(buf, covered_through_event.0);
            push_u64(buf, *covered_through_seq);
            push_len_str(buf, summary_utf8);
        }
        DerivedTurnEntry::UserMessage { turn_id, text } => {
            buf.push(0x02);
            push_u64(buf, turn_id.0);
            push_len_str(buf, text);
        }
        DerivedTurnEntry::AssistantStep {
            turn_id,
            step_id,
            reasoning,
            visible_text,
            tool_call_ids,
            tool_calls,
        } => {
            buf.push(0x03);
            push_u64(buf, turn_id.0);
            push_u64(buf, step_id.0);
            match reasoning {
                ProjectedReasoning::Verbatim {
                    text,
                    opaque_signature,
                } => {
                    buf.push(0x10);
                    push_len_str(buf, text);
                    match opaque_signature {
                        Some(sig) => {
                            buf.push(1);
                            push_len_str(buf, sig);
                        }
                        None => buf.push(0),
                    }
                }
                ProjectedReasoning::Folded { folded_char_count } => {
                    buf.push(0x11);
                    push_u64(buf, *folded_char_count as u64);
                }
            }
            push_len_str(buf, visible_text);
            push_u64(buf, tool_call_ids.len() as u64);
            for call_id in tool_call_ids {
                push_u64(buf, call_id.0);
            }
            push_u64(buf, tool_calls.len() as u64);
            for tc in tool_calls {
                push_u64(buf, tc.id.0);
                push_len_str(buf, &tc.name);
                push_len_str(buf, &tc.arguments_json);
            }
        }
        DerivedTurnEntry::ToolResult {
            turn_id,
            call_id,
            tool_name,
            view,
        } => {
            buf.push(0x04);
            push_u64(buf, turn_id.0);
            push_u64(buf, call_id.0);
            push_len_str(buf, tool_name);
            match view {
                ToolOutputView::Inline { utf8 } => {
                    buf.push(0x20);
                    push_len_str(buf, utf8);
                }
                ToolOutputView::HandlePreview {
                    handle_id,
                    head_utf8,
                    tail_utf8,
                    total_bytes,
                } => {
                    buf.push(0x21);
                    push_u64(buf, *handle_id);
                    push_len_str(buf, head_utf8);
                    push_len_str(buf, tail_utf8);
                    push_u64(buf, *total_bytes);
                }
                ToolOutputView::SpillPreview {
                    spill_key,
                    head_utf8,
                    tail_utf8,
                    total_bytes,
                } => {
                    buf.push(0x22);
                    push_len_str(buf, spill_key);
                    push_len_str(buf, head_utf8);
                    push_len_str(buf, tail_utf8);
                    push_u64(buf, *total_bytes);
                }
            }
        }
    }
}

/// Computes canonical deterministic bytes for Zone 3 volatile tail.
#[must_use]
pub fn encode_zone3_bytes(zone3: &VolatileTail) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"Z3");
    push_u64(&mut buf, zone3.graph_memory_edges.len() as u64);
    for edge in &zone3.graph_memory_edges {
        push_len_str(&mut buf, edge);
    }
    push_opt_str(&mut buf, zone3.cwd_delta.as_deref());
    push_opt_str(&mut buf, zone3.permission_delta.as_deref());
    push_opt_str(&mut buf, zone3.active_checklist.as_deref());
    push_u64(&mut buf, zone3.steering_feedback.len() as u64);
    for note in &zone3.steering_feedback {
        push_len_str(&mut buf, note);
    }
    push_u64(&mut buf, zone3.remaining_headroom_tokens);
    buf
}

/// Computes FNV-1a 64-bit digest over `bytes` in `O(bytes.len())`.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_update(FNV1A_OFFSET_BASIS, bytes)
}

/// Updates a running FNV-1a 64-bit digest with `bytes`.
#[must_use]
pub fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

fn push_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn push_len_str(buf: &mut Vec<u8>, text: &str) {
    push_u64(buf, text.len() as u64);
    buf.extend_from_slice(text.as_bytes());
}

fn push_opt_str(buf: &mut Vec<u8>, text: Option<&str>) {
    match text {
        Some(s) => {
            buf.push(1);
            push_len_str(buf, s);
        }
        None => buf.push(0),
    }
}
