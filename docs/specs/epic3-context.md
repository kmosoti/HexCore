# Epic #10 Specification: Stratified Context Physics, Dual-Horizon Reasoning Hygiene, and Token Metering

This specification defines the normative contracts, Rust `1.100.1` type signatures, failure conditions, and asymptotic bounds for Epic `#10` (`#11`, `#12`, and `#13`). It applies the architecture in [01-sans-io-hexagonal-architecture.md](../architecture/01-sans-io-hexagonal-architecture.md) to `crates/hexcore-kernel/src/context/` and `crates/hexcore-ports/src/compaction.rs`.

## Scope, Crate Placement, and Epistemic Status

Pure projection, reasoning-horizon filtering, and deterministic token metering belong inside `hexcore-kernel` (`#![no_std]`, `extern crate alloc`, `#![forbid(unsafe_code)]`, zero workspace or external dependencies, zero ambient I/O). References to `hexcore-core` in earlier M0 planning documents map to `hexcore-kernel` following the crate topology defined in `#2`. Driven compaction execution belongs in `crates/hexcore-ports/src/compaction.rs`, reusing `ModelStreamDelta::UsageTelemetry` and `StratifiedPrompt` from `crates/hexcore-ports/src/model.rs` (owned by Epic `#14`).

Two epistemic regimes apply to this document:

- **Upstream empirical figures (unverified locally).** Practitioner numbers from [00-rust-native-agentic-harness-synthesis.md](../research/00-rust-native-agentic-harness-synthesis.md) (including 13,000–18,000-token upfront Model Context Protocol (MCP) schema dumps, 30,000–50,000-token reasoning growth across six tool calls, and reported cache-hit cost reductions) motivate the thresholds below. They are external hypotheses until measured locally.
- **Normative invariants (locally falsifiable).** Byte-prefix stability across turns, the `32_768`-byte rule cap, intra-turn reasoning passback, turn-sealed reasoning folding, `O(1)` shadow-pricing, and fail-closed `90%` budget clamping are enforceable HexCore contracts verified by compiler checks, unit tests, and offline `adapters/llm-fake` fixtures.

## Module Layout

The Phase B implementation occupies four modules inside `crates/hexcore-kernel/src/context/` plus one driven port module in `crates/hexcore-ports`:

```text
crates/hexcore-kernel/src/context/
  mod.rs        -- Public projection entry points, StratifiedContext, StratifiedWireParts, ContextError
  zones.rs      -- Zone 1/2/3 structures, 32 KiB rule clamp, CacheBreakpoint, FNV-1a prefix hash
  reasoning.rs  -- Dual-Horizon filter and PortableThinking normalization model
  meter.rs      -- TokenBudgetConfig, TokenMeterState, AtomicTokenMeter, WatermarkDecision
crates/hexcore-ports/src/
  compaction.rs -- CompactionPort driven trait (consumes UsageTelemetry and StratifiedPrompt from model.rs)
```

---

## 1. Three-Zone Stratified Context Assembly (`#11`)

Provider key-value (KV) prompt caches reuse prefill state only when serialized input bytes match identically from index `0` up to a cache boundary. Mutating system prompts mid-session, iterating hash maps in random order, or rewriting historical tool results invalidates the entire prefix. HexCore prevents mid-session prefix churn by separating immutable session setup, append-only history, and volatile per-step state across an explicit breakpoint marker.

### 1.1 Canonical Zone Ordering

Every inference payload emitted by Phase 3 of the step machine has four ordered segments:

1. **Zone 1 (`SessionPrefix`, immutable after `SessionInit`).** Contains system identity, initial sandbox posture, cascaded `AGENTS.md` project rules clamped to `<= 32_768` bytes (`32 KiB`), lexicographically sorted core tool descriptors, and compact deferred MCP namespace digests. Mid-session directory changes, permission escalations, and full MCP schemas never enter Zone 1.
2. **Zone 2 (`DerivedEventSurface`, append-only per compaction epoch).** Projects active-branch `SessionEvent` records starting either from the root or from the active lease-locked `CompactionNode` (and bounded by any fork `end_seed_event_id`). Tool results exceeding the inline token threshold (default `1_500` tokens) are represented by opaque `HandleId` or Spill locators paired with bounded head/tail previews.
3. **`CacheBreakpoint`.** An explicit boundary marker emitted immediately after Zone 2. Providers supporting prefix caching (or `adapters/llm-fake`) anchor cache-hit checks up to this marker.
4. **Zone 3 (`VolatileTail`, post-cache per-step state).** Placed strictly after `CacheBreakpoint` and ahead of model generation. Contains surfaced Knowledge Graph edges, mid-session working-directory (`cwd`) and permission deltas, active checklists, mid-turn *Steer* feedback, and remaining token-headroom telemetry.

### 1.2 Rust `1.100.1` Types and Contracts

All collections inside `hexcore-kernel` use deterministic ordering (`alloc::collections::BTreeMap` or sorted `alloc::vec::Vec`) rather than randomized hash maps, guaranteeing identical byte serialization across runs and architectures.

```rust
#![no_std]
extern crate alloc;

use alloc::alloc::Global;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::alloc::Allocator;

use crate::ledger::{EventId, StepId, ToolCallId, TurnId};

/// Maximum UTF-8 byte length permitted for cascaded AGENTS.md rules in Zone 1.
pub const MAX_RULE_BYTES: usize = 32 * 1024; // 32_768 bytes

/// Maximum UTF-8 byte length permitted per deferred MCP namespace summary in Zone 1.
pub const MAX_MCP_SUMMARY_BYTES: usize = 128;

/// Default inline tool-output cap before Arena/Spill routing replaces raw text with previews.
pub const DEFAULT_INLINE_TOOL_TOKEN_CAP: u32 = 1_500;

/// Policy when cascaded AGENTS.md inputs exceed MAX_RULE_BYTES at session birth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleOverflowPolicy {
    /// Fail session initialization if cascaded rules exceed 32_768 bytes.
    Reject,
    /// Clamp deterministically at a UTF-8 boundary and append a fixed truncation marker.
    ClampUtf8Boundary,
}

/// Errors returned by context projection, reasoning hygiene, and budget clamping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContextError {
    RuleCapExceeded { actual_bytes: usize, max_bytes: usize },
    McpDigestTooLarge { namespace: String, actual_bytes: usize },
    Zone1MutationAttempt { event_seq: u64 },
    PrefixInvariantViolation { expected_hash: u64, actual_hash: u64 },
    MissingIntraTurnReasoning { turn_id: TurnId, step_id: StepId },
    SealedReasoningLeak { turn_id: TurnId },
    IncompatibleRedactedThinking { turn_id: TurnId },
    InvalidBudgetConfig,
    StaleCompactionRejected { epoch: u64, covered_through_seq: u64 },
    BudgetExhausted { effective_tokens: u64, usable_budget: u64 },
}

/// Compact Zone 1 descriptor for deferred MCP servers (never full tool schemas).
/// Matches `hexcore_ports::memory::McpNamespaceDigest`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpNamespaceDigest {
    pub namespace: String,
    pub tool_count: u16,
    pub schema_sha256: [u8; 32],
    /// Deterministic compact summary, strictly <= 128 UTF-8 bytes.
    pub summary: String,
}

/// Core tool descriptor sorted canonically by `name` in Zone 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreToolDescriptor {
    pub name: String,
    pub canonical_schema_json: String,
}

/// Immutable Zone 1 prefix frozen in the SessionInit ledger event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionPrefix {
    pub system_identity: String,
    pub initial_sandbox_posture: String,
    pub cascaded_rules_utf8: String,
    pub rules_truncated: bool,
    /// Deterministically sorted by tool name (`BTreeMap` guarantees canonical order).
    pub core_tools: BTreeMap<String, CoreToolDescriptor>,
    /// Deterministically sorted by namespace (`BTreeMap` guarantees canonical order).
    pub mcp_digests: BTreeMap<String, McpNamespaceDigest>,
    /// FNV-1a 64-bit digest computed over canonical Zone 1 bytes at SessionInit
    /// (matches `CoreInput::ContextProjected::zone1_prefix_hash`).
    pub prefix_hash: u64,
}

/// Bounded Zone 2 representation of a tool result exceeding the inline token cap.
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

/// Append-only derived Zone 2 entry projected from the SessionEvent tree.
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
    },
    ToolResult {
        turn_id: TurnId,
        call_id: ToolCallId,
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
}

impl<A: Allocator> StratifiedContext<A> {
    /// Serializes structured zones into canonical wire-ready byte slices without provider I/O.
    pub fn encode_wire_parts(
        &self,
        max_output_tokens: u32,
        attempt_id: u64,
    ) -> StratifiedWireParts {
        let _ = (max_output_tokens, attempt_id);
        todo!("Canonical deterministic serializer implemented in Phase B")
    }
}
```

### 1.3 Monotonic Prefix-Cache Invariants

Let `encode(x)` be the canonical deterministic byte serializer over Zone 1 and Zone 2 entries, and let `Z1` denote `encode(zone1)`. Let `Z2(e, t, k)` denote `encode(zone2_entries)` for compaction epoch `e`, active turn `t`, and intra-turn step `k`. Two prefix invariants govern every step:

1. **Intra-turn monotonicity.** Within an active turn `t` in epoch `e`, for steps `k < k'`, the byte string `Z1 || Z2(e, t, k)` is a strict byte-for-byte prefix of `Z1 || Z2(e, t, k')`. Appending a tool call, tool result preview, or verbatim `reasoning_content` block never rewrites prior bytes in `Z2`.
2. **Post-seal stability.** When turn `t` seals at Phase 9, Dual-Horizon Reasoning Hygiene removes raw `reasoning_content` belonging to turn `t` once, yielding `Z2_sealed(e, t)`. For every subsequent turn `t' > t` in the same compaction epoch `e`, `Z1 || Z2_sealed(e, t)` remains a strict byte-for-byte prefix of `Z1 || Z2(e, t', k)`. No edit to Zone 1 or committed turns `< t'` occurs until an explicit compaction splice or rollover advances `e` to `e + 1`.

Any divergence detected against the prior step's `(zone1.prefix_hash, zone12_prefix_hash)` within the same compaction epoch fails closed with `ContextError::PrefixInvariantViolation` rather than silently breaking KV-cache reuse.

### 1.4 Failure Conditions (`#11`)

| Failure Condition | Trigger | Kernel Behavior |
| :--- | :--- | :--- |
| `ContextError::RuleCapExceeded` | Cascaded `AGENTS.md` exceeds `32_768` bytes under `RuleOverflowPolicy::Reject`. | Rejects `SessionInit` before turn 1 starts. Under `ClampUtf8Boundary`, truncates at the last valid UTF-8 code-point boundary within `32_768 - marker.len()`, appends `[truncated: <=32KiB cap]`, and sets `rules_truncated = true`. |
| `ContextError::McpDigestTooLarge` | An MCP digest `summary` exceeds `MAX_MCP_SUMMARY_BYTES` (`128` bytes) or embeds full parameter schemas in Zone 1. | Rejects Zone 1 construction; full schemas must route via on-demand discovery into Zone 3 or WASM script mode. |
| `ContextError::Zone1MutationAttempt` | An event after `SessionInit` attempts to modify identity, initial posture, rules, or core tool definitions. | Rejects projection with `Zone1MutationAttempt`; dynamic posture updates belong in Zone 3 `VolatileTail`. |
| `ContextError::PrefixInvariantViolation` | Serialized `Zone 1` or committed `Zone 2` bytes differ from the previous step's prefix inside the same `compaction_epoch`. | Fails projection before model dispatch so broken prefix invariants surface immediately in tests and `adapters/llm-fake`. |

---

## 2. Dual-Horizon Reasoning Hygiene (`#12`)

Reasoning models emitted into multi-step tool loops rely on prior step `reasoning_content` to sustain intermediate hypotheses, and some provider APIs return HTTP 400 if `reasoning_content` is omitted on assistant tool-call messages inside an active turn. Retaining every raw thinking chain across all subsequent turns wastes tens of thousands of context tokens. HexCore resolves both constraints by separating projection behavior at the turn-seal boundary without altering the append-only event ledger.

### 2.1 Intra-Turn vs. Cross-Turn Projection Rule

Each turn in the `SessionEvent` ledger carries an explicit `TurnStatus` (`Active`, `Parked`, or `Sealed`) and a monotonic `TurnId`:

- **Intra-turn horizon (`turn_id == active_turn_id`, status `Active` or `Parked`).** Every assistant step's `reasoning_content` block within the open turn is projected **verbatim** into `DerivedTurnEntry::AssistantStep` ahead of its `tool_calls`. When a parked turn resumes after human `Confirm` or child completion, its earlier intra-turn `reasoning_content` remains verbatim until that turn seals.
- **Cross-turn horizon (`turn_id < active_turn_id`, status `Sealed`).** Once Phase 9 commits and seals turn `t` (`SessionEvent::TurnSealed`), the projector folds raw `reasoning_content` out of `DerivedTurnEntry` for turn `t` across all turns `t' > t`. Only visible assistant text, tool call declarations, and bounded Arena/Spill tool-result previews remain in Zone 2.
- **Ledger immutability.** Folding is strictly a read-side projection rule. Every `SessionEvent::AssistantMessage { reasoning_content, .. }` stays intact in plaintext inside `SessionLedger` so deterministic replay, local audit inspection, and historical tree forks (`branch_from`) never lose reasoning provenance. If a user branches from an unsealed step inside turn `t`, resuming that branch keeps turn `t`'s intra-turn reasoning verbatim until the branched turn seals.

### 2.2 Portable Thinking Normalization for Model Switching

Mid-session model switching (for example, Planner-to-Executor handoff or provider failover) breaks if one provider's opaque reasoning metadata or cryptographic signature is forwarded verbatim to an incompatible provider. HexCore separates canonical text stored in `SessionEvent::AssistantMessage` from provider-specific signatures normalized at `hexcore-ports`:

```rust
/// Provider family tag governing whether opaque thinking signatures may be reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderFamily {
    OpenAiCompatible,
    Anthropic,
    Gemini,
    LocalGguf,
    Fake,
}

/// Normalized intra-turn reasoning block projected from ledger records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortableThinking {
    pub origin_family: ProviderFamily,
    /// Plaintext reasoning content normalized from `reasoning_content`, `thinking`, or `<think>` tags.
    pub text: String,
    /// Optional provider-scoped opaque signature (never sent to a different ProviderFamily).
    pub opaque_signature: Option<String>,
    /// True if the provider returned a redacted thinking block requiring same-family passback.
    pub redacted: bool,
}

/// Projection output for a single assistant step after applying Dual-Horizon Hygiene.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectedReasoning {
    /// Intra-turn verbatim passback (same provider preserves signature; cross-provider drops signature).
    Verbatim {
        text: String,
        opaque_signature: Option<String>,
    },
    /// Turn-sealed cross-turn projection: raw thinking removed from active prompt window.
    Folded { folded_char_count: usize },
}
```

When projecting an active turn's `PortableThinking` for target `target_family`:
1. If `target_family == origin_family`, emit `ProjectedReasoning::Verbatim { text, opaque_signature }` unchanged.
2. If `target_family != origin_family`, strip `opaque_signature` (set to `None`) and project `text` wrapped in portable `<thinking>...</thinking>` tags (or drop empty `redacted` blocks with no plaintext) so the target adapter never sends foreign signatures.

### 2.3 Failure Conditions (`#12`)

- `ContextError::MissingIntraTurnReasoning`: An open turn's assistant tool-call step lacks required `reasoning_content` when `require_intra_turn_reasoning` is enabled for the active model profile. Fails before model dispatch rather than triggering a remote HTTP 400 or silent confabulation.
- `ContextError::SealedReasoningLeak`: A verification check or test detects non-`Folded` reasoning emitted for a `TurnStatus::Sealed` turn in Zone 2.
- `ContextError::IncompatibleRedactedThinking`: Mid-turn provider switch occurs while an open turn holds a `redacted == true` thinking block with empty `text` that cannot be represented portably; fails closed or forces turn seal before switching provider family.

---

## 3. Provider-Anchored Token Meter, Dual-Watermark Compaction, and Rollover (`#13`)

Client-side tokenizers diverge across models, whereas running a full BPE tokenizer on every step adds allocation overhead inside `#![no_std]` `hexcore-kernel`. HexCore anchors token accounting on authoritative `pressure_tokens` reported via `hexcore_ports::model::ModelStreamDelta::UsageTelemetry` and bridges unmeasured deltas in `O(1)` time using integer shadow-pricing.

### 3.1 Anchoring and `O(1)` Shadow-Pricing

Let `anchor_seq` be the latest `SessionEvent` sequence covered by a `ModelStreamDelta::UsageTelemetry` event reporting `pressure_tokens` (`input_tokens` plus `cached_input_tokens` counted toward the context window). For any subsequent unmeasured bytes `pending_delta_bytes` appended after `anchor_seq`, shadow-pricing computes a conservative upper-bound token increment using integer ceiling division:

```rust
use core::sync::atomic::{AtomicU64, Ordering};

use crate::step::TokenBudgetSnapshot;

/// Configuration governing usable context headroom and compaction watermarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenBudgetConfig {
    pub context_window_tokens: u64,
    pub output_reserve_tokens: u64,
    pub safety_margin_tokens: u64,
    /// Soft watermark percentage in [80, 85] (default 80).
    pub soft_watermark_pct: u8,
    /// Hard clamp percentage (default 90).
    pub hard_clamp_pct: u8,
    /// Conservative UTF-8 bytes per token divisor for shadow-pricing (default 3).
    pub shadow_bytes_per_token: u32,
}

impl TokenBudgetConfig {
    /// Computes usable input budget in tokens.
    pub const fn usable_input_tokens(&self) -> u64 {
        self.context_window_tokens
            .saturating_sub(self.output_reserve_tokens)
            .saturating_sub(self.safety_margin_tokens)
    }

    pub const fn validate(&self) -> Result<(), ContextError> {
        if self.usable_input_tokens() == 0
            || self.soft_watermark_pct < 80
            || self.soft_watermark_pct > 85
            || self.hard_clamp_pct <= self.soft_watermark_pct
            || self.hard_clamp_pct > 100
            || self.shadow_bytes_per_token == 0
        {
            return Err(ContextError::InvalidBudgetConfig);
        }
        Ok(())
    }
}

/// Pure Sans-I/O meter state held inside CoreState.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenMeterState {
    pub compaction_epoch: u64,
    pub anchor_seq: u64,
    pub anchored_pressure_tokens: u64,
    pub pending_delta_bytes: u64,
}

impl TokenMeterState {
    /// Constant-time O(1) shadow-priced token delta over unmeasured bytes.
    pub const fn shadow_delta_tokens(&self, shadow_bytes_per_token: u32) -> u64 {
        let divisor = if shadow_bytes_per_token == 0 {
            1
        } else {
            shadow_bytes_per_token as u64
        };
        self.pending_delta_bytes.div_ceil(divisor)
    }

    /// Constant-time O(1) effective token estimate from anchored pressure + shadow-priced bytes.
    pub const fn effective_tokens(&self, shadow_bytes_per_token: u32) -> u64 {
        self.anchored_pressure_tokens
            .saturating_add(self.shadow_delta_tokens(shadow_bytes_per_token))
    }

    /// Projects `TokenBudgetSnapshot` for `CoreInput::LeaseReady`.
    pub const fn to_budget_snapshot(&self, config: &TokenBudgetConfig) -> TokenBudgetSnapshot {
        TokenBudgetSnapshot {
            usable_input_tokens: config.usable_input_tokens(),
            pressure_tokens: self.anchored_pressure_tokens,
            shadow_delta_tokens: self.shadow_delta_tokens(config.shadow_bytes_per_token),
        }
    }

    /// Anchors on provider-reported `pressure_tokens` at `response_seq`, clearing covered delta bytes.
    pub fn record_provider_anchor(
        &mut self,
        response_seq: u64,
        pressure_tokens: u64,
        uncovered_delta_bytes: u64,
    ) {
        if response_seq >= self.anchor_seq {
            self.anchor_seq = response_seq;
            self.anchored_pressure_tokens = pressure_tokens;
            self.pending_delta_bytes = uncovered_delta_bytes;
        }
    }

    /// Accumulates unmeasured bytes in O(1) time.
    pub const fn add_delta_bytes(&mut self, delta_bytes: u64) {
        self.pending_delta_bytes = self.pending_delta_bytes.saturating_add(delta_bytes);
    }
}

/// Lock-free atomic snapshot mirror for surface telemetry and soft-watermark polling.
pub struct AtomicTokenMeter {
    packed: AtomicU64,
}

impl Default for AtomicTokenMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicTokenMeter {
    pub const fn new() -> Self {
        Self { packed: AtomicU64::new(0) }
    }

    pub fn publish(&self, epoch: u64, anchored: u64, shadow_delta: u64) {
        let e = (epoch & 0xFFFF) << 48;
        let a = (anchored.min(0xFF_FFFF) & 0xFF_FFFF) << 24;
        let s = shadow_delta.min(0xFF_FFFF) & 0xFF_FFFF;
        self.packed.store(e | a | s, Ordering::Release);
    }

    pub fn load(&self) -> (u16, u32, u32) {
        let v = self.packed.load(Ordering::Acquire);
        let epoch = ((v >> 48) & 0xFFFF) as u16;
        let anchored = ((v >> 24) & 0xFF_FFFF) as u32;
        let shadow = (v & 0xFF_FFFF) as u32;
        (epoch, anchored, shadow)
    }
}
```

### 3.2 Dual-Watermark Compaction and Rollover State Machine

Phase 2 of the step machine (`Phase2AuditTokenPressure`) evaluates `effective_tokens` against `usable = config.usable_input_tokens()`:

```text
effective_tokens < soft_threshold (80%–85% usable)
   └──> WatermarkDecision::Proceed

soft_threshold <= effective_tokens < hard_threshold (90% usable)
   └──> WatermarkDecision::ScheduleAsyncCompaction { anchor_seq, epoch }
        (Current step proceeds non-blockingly; worker runs CompactionPort
         and returns CoreInput::CompactionSettled with lease-locked CompactionNode)

effective_tokens >= hard_threshold (90% usable)
   └──> WatermarkDecision::EnforceHardClamp
        1. If cached/synchronous CompactionNode brings projected effective_tokens < hard_threshold:
           Splice summary directly above the active turn's last user message (preserving
           active turn's intra-turn reasoning_content) and re-check budget.
        2. Else if rollover allowed:
           Emit RolloverWorldState { seed: RolloverSeed }, sealing current branch and
           re-evaluating projected effective_tokens on the fresh branch.
        3. Post-recovery check:
           If effective_tokens >= hard_threshold or effective_tokens > usable:
           FAIL CLOSED with ContextError::BudgetExhausted (never dispatch unbudgeted history).
```

#### Lease-Locked In-Place Compaction Node

Background compaction can finish after the active branch has moved on, or a stale worker can race a newer lease holder. Persisting a `CompactionNode` therefore requires an unforgeable `&ActiveLeaseProof` reference and advances monotonically:

```rust
use crate::lease::ActiveLeaseProof;
use crate::ledger::SessionLedger;

/// Lease-locked compaction artifact persisted as `CompactionCommitted` + `CompactionSummary`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactionNode {
    pub epoch: u64,
    pub covered_through_event: EventId,
    pub covered_through_seq: u64,
    pub summary_utf8: String,
    pub summary_tokens_estimate: u64,
}

/// Structured handoff seed emitted when 90% hard clamp triggers a clean world-state rollover.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RolloverSeed {
    pub parent_branch_tip_seq: u64,
    pub active_objective: String,
    pub modified_paths: Vec<String>,
    pub open_handle_ids: Vec<u64>,
    pub pending_checks: Vec<String>,
}

/// Commits a monotonic compaction node into `SessionLedger` under an active writer lease.
pub fn commit_compaction(
    ledger: &mut SessionLedger,
    node: CompactionNode,
    current_covered_seq: u64,
    lease: &ActiveLeaseProof,
) -> Result<(), ContextError> {
    if node.covered_through_seq <= current_covered_seq {
        return Err(ContextError::StaleCompactionRejected {
            epoch: node.epoch,
            covered_through_seq: node.covered_through_seq,
        });
    }
    ledger.commit_compaction_node(node, lease)
}
```

When a `CompactionNode` commits in place, subsequent compactions only summarize `(prior_compaction_summary + events > prior_covered_through_seq)` rather than re-reading and re-summarizing historical events from sequence `0`.

### 3.3 `hexcore-ports` Contract for Compaction (`crates/hexcore-ports/src/compaction.rs`)

`crates/hexcore-ports/src/compaction.rs` defines the driven `CompactionPort` seam without touching `model.rs` (owned by Epic `#14`) and consumes `ModelStreamDelta::UsageTelemetry` from `model.rs` for provider pressure anchoring:

```rust
#![no_std]
#![forbid(unsafe_code)]
extern crate alloc;

use hexcore_kernel::context::{CompactionNode, DerivedTurnEntry};

/// Driven port implemented by cache-preserving or auxiliary-model compaction adapters.
pub trait CompactionPort {
    type Err;

    fn summarize_span(
        &mut self,
        prior_summary: Option<&str>,
        events_to_fold: &[DerivedTurnEntry],
        target_max_tokens: u64,
    ) -> Result<CompactionNode, Self::Err>;
}
```

### 3.4 Failure Conditions (`#13`)

- `ContextError::InvalidBudgetConfig`: `usable_input_tokens() == 0`, `soft_watermark_pct` outside `80..=85`, `hard_clamp_pct <= soft_watermark_pct`, or `shadow_bytes_per_token == 0`.
- `ContextError::StaleCompactionRejected`: A compaction payload targets `covered_through_seq <= current_covered_seq` or arrives with a mismatched `epoch` or missing `ActiveLeaseProof`.
- `ContextError::BudgetExhausted`: After mid-turn summary splicing or world-state rollover, `effective_tokens >= hard_threshold` or `effective_tokens > usable_input_tokens()`. Execution fails closed and refuses `EffectCommand::StreamModel`.

---

## 4. Rust `1.100.1` Compile-Time Enforcement

Four stabilized Rust `1.100.1` features eliminate runtime guard boilerplate in this subsystem:

1. **Universal Never type (`!`).** Once Phase 2 clears the token budget, pure `SessionEvent` projection into `StratifiedContext` (over validated `SessionInit` and bounded events) implements `CapabilitySeam<ProjectionInput, Ok = StratifiedContext, Err = !>` (or infallible total helper paths), allowing the compiler to erase unreachable error branches in the steady-state projection path.
2. **Transactional `DropGuard` with `DropGuard::dismiss`.** Staging an in-place `CompactionNode` update wraps the pending epoch transition in `let guard = DropGuard::new(staged_compaction, |s| s.rollback_epoch());`; only after `SessionLedger` append and `ActiveLeaseProof` verification succeeds does the step call `DropGuard::dismiss(guard)`. Cancellation or lease loss rolls back automatically in LIFO order.
3. **Unconstructible ZST proof tokens (`ActiveLeaseProof`).** `commit_compaction(&mut SessionLedger, node, current_covered_seq, &ActiveLeaseProof)` requires a reference to the private-constructor `ActiveLeaseProof` token owned by `hexcore-kernel::lease`. Background compaction adapters cannot mutate ledger compaction state directly without routing through the active lease-holding step transition.
4. **Custom `Allocator` parameter on `StratifiedContext<A>`.** Projection buffers use `Vec::new_in(alloc)` so outer runtime drivers can bind an ephemeral step arena that bulk-resets in `O(1)` when Phase 9 seals the step.

---

## 5. Time and Space Complexity

Let:
- `R` = input rule bytes across cascaded `AGENTS.md` layers (clamped to `<= 32_768` bytes).
- `T` = number of registered core tools in Zone 1.
- `M` = number of deferred MCP namespaces in Zone 1 (`<= 128` bytes per digest `summary`).
- `N_e` = number of active-branch `SessionEvent` entries after the latest `CompactionNode` (`events > covered_through_seq`).
- `K` = number of steps inside the active open turn.
- `B` = total serialized output bytes across Zones 1, 2, and 3 (`B = B_1 + B_2 + B_3`).
- `G` = number of volatile items in Zone 3.

| Operation | Worst-Case Time | Amortized Time | Space | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Zone 1 initialization & `32 KiB` rule clamp | `O(R + T log T + M log M + B_1)` | `O(R + T log T + M log M + B_1)` (once per session) | `O(min(R, 32_768) + B_1)` | Executed once at `SessionInit`; `BTreeMap` inserts sort tools and MCP digests deterministically without subsequent per-turn re-sorting. |
| Stratified projection (Phase 3) | `O(N_e + G + B)` | `O(N_e + G + B)` | `O(B)` in step arena `A` | Single linear pass over events `> covered_through_seq`; skips events prior to active `CompactionNode`. |
| Dual-Horizon reasoning filter | `O(N_e + U_active)` | `O(N_e + U_active)` | `O(U_active)` | `U_active` is active-turn reasoning byte length; sealed turns emit `Folded` in `O(1)` without copying historical thinking strings. |
| Provider usage anchor & shadow-price check | `O(1)` | `O(1)` | `O(1)` | Integer arithmetic on cumulative `pending_delta_bytes`; zero ledger re-scan. |
| Prefix hash & byte-prefix verification | `O(B_1 + B_2)` | `O(delta_B_2)` incremental | `O(B_1 + B_2)` in test fixture, `O(1)` rolling hash in kernel | Kernel stores `u64` prefix hash and byte length per committed step; `adapters/llm-fake` retains full byte slices for exact byte-prefix diffing. |
| Incremental compaction span selection | `O(N_e)` | `O(N_e)` | `O(summary + N_e)` | Summarizes only events after `prior_compaction.covered_through_seq`, bounding compaction work to one watermark window rather than total session history. |

---

## 6. Offline Verification Matrix (`$0` Live LLM Spend)

Phase B unit tests in `crates/hexcore-kernel/src/context/` and integration fixtures in `adapters/llm-fake` verify every contract offline:

1. **Zone 1 rule cap & deterministic ordering (`#11`).** Verify `32_768`-byte exact boundary acceptance, `32_769`-byte UTF-8 multi-byte safe clamping (`ClampUtf8Boundary`) vs `RuleCapExceeded` (`Reject`), and identical serialized Zone 1 bytes regardless of tool/MCP insertion order.
2. **Byte-prefix stability across turns (`#11`).** Project a 4-step tool loop inside turn 1, seal turn 1, then project turn 2 with changing Zone 3 (`cwd_delta`, `graph_memory_edges`, `steering_feedback`). Assert `Z1 || Z2` of turn 1 step `k` is a byte-identical prefix of turn 1 step `k+1`, and `Z1 || Z2_sealed(turn 1)` is a byte-identical prefix of turn 2 ahead of `CacheBreakpoint`.
3. **Negative prefix mutation test (`#11`).** Inject a post-init rule change or historical Zone 2 mutation and verify `ContextError::Zone1MutationAttempt` / `ContextError::PrefixInvariantViolation` triggers before model dispatch.
4. **Dual-Horizon reasoning passback and fold (`#12`).** Across a 3-tool-call open turn, assert all three steps retain `ProjectedReasoning::Verbatim`. After `TurnStatus::Sealed`, assert turn 2's projection emits `ProjectedReasoning::Folded` for turn 1 while the underlying `SessionLedger` retains every original `ReasoningDelta`, and verify `opaque_signature` strips cleanly when switching `ProviderFamily`.
5. **Token Meter and dual-watermark clamp (`#13`).** Feed provider `pressure_tokens` from `ModelStreamDelta::UsageTelemetry` plus incremental `add_delta_bytes` in `O(1)` steps: verify `<80%` returns `Proceed`, `80%–85%` emits `ScheduleAsyncCompaction`, `90%` invokes mid-turn summary splice or `RolloverWorldState`, and an irreducible oversized prompt fails closed with `ContextError::BudgetExhausted`.
