# Epic #14 Specification: Tripartite Capability Seams, Precedence Interventions, Bounded Arenas, and LLM Adapters

This specification defines the normative Rust `1.100.1` (`2024` edition) contracts for Epic [#14](https://github.com/kmosoti/HexCore/issues/14) across child issues [#15](https://github.com/kmosoti/HexCore/issues/15), [#16](https://github.com/kmosoti/HexCore/issues/16), [#17](https://github.com/kmosoti/HexCore/issues/17), [#18](https://github.com/kmosoti/HexCore/issues/18), and [#29](https://github.com/kmosoti/HexCore/issues/29). Every interface enforces inward-only hexagonal dependencies (`hexcore-cli` / `hexcore-runtime` -> `adapters/*` -> `hexcore-ports` -> `hexcore-kernel`), Sans-I/O effect closure inside `hexcore-kernel`, and zero live LLM token expenditure during continuous integration.

## Epistemic Scope and Crate Boundaries

- **Upstream empirical inputs (unverified locally).** Practitioner observations from [00-rust-native-agentic-harness-synthesis.md](../research/00-rust-native-agentic-harness-synthesis.md) motivate these contracts, including upfront Model Context Protocol (MCP) schema overhead (reported as 13,000 to 18,000 tokens), AWS Strands output truncation above roughly 1,500 tokens, and DeepSeek intra-turn `reasoning_content` passback failures when omitted. HexCore treats those vendor figures as hypotheses to validate locally rather than guaranteed runtime metrics.
- **Normative HexCore contracts (locally falsifiable).** Type signatures, `#![forbid(unsafe_code)]` placement, proof-token visibility, precedence resolution rules, arena quota errors, and prefix-cache mutation assertions are binding invariants verified via `rustc 1.100.1`, `cargo xtask arch`, and deterministic offline tests.

| Crate / Module | Safety Lint Policy | Allowed Dependencies | Owned Epic #14 Contracts |
| :--- | :--- | :--- | :--- |
| `crates/hexcore-ports/src/seam.rs` | `#![forbid(unsafe_code)]` | `hexcore-kernel` only | `#15` `CapabilitySeam`, `ServiceBase`, `SeamDirectory`, `SeamHandle` |
| `crates/hexcore-ports/src/intervention.rs` | `#![forbid(unsafe_code)]` | `hexcore-kernel` only | `#16` Lifecycle hooks, precedence lattice, `RuntimeGatedProof` |
| `crates/hexcore-ports/src/arena.rs` | `#![forbid(unsafe_code)]` | `hexcore-kernel` only | `#17` `ArenaSpillPort`, `HandleId`, `SplitOutput`, `ArenaError` |
| `crates/hexcore-ports/src/memory.rs` | `#![forbid(unsafe_code)]` | `hexcore-kernel` only | `#18` `McpCatalogPort`, `McpNamespaceDigest`, `MemoryGraphPort` |
| `crates/hexcore-ports/src/model.rs` | `#![forbid(unsafe_code)]` | `hexcore-kernel` only | `#29` `ModelStreamPort`, `StratifiedPrompt`, `ModelStreamDelta` |
| `adapters/arena` | Workspace `unsafe_code = "deny"` | `hexcore-ports`, `hexcore-kernel` | `#17` `StepArena` implementing `core::alloc::Allocator` (isolated `#[allow(unsafe_code)]`) |
| `adapters/spill` | Workspace `unsafe_code = "deny"` | `hexcore-ports`, `hexcore-kernel` | `#17` Session-hashed disk Spill store |
| `adapters/memory` | Workspace `unsafe_code = "deny"` | `hexcore-ports`, `hexcore-kernel` | `#18` SQLite Knowledge Graph and deferred MCP catalog loader |
| `adapters/llm-fake` | `#![forbid(unsafe_code)]` | `hexcore-ports`, `hexcore-kernel` | `#29` Stateful deterministic protocol fake (`$0` live spend) |
| `adapters/llm-local` | Workspace `unsafe_code = "deny"` | `hexcore-ports`, `hexcore-kernel` | `#29` OpenAI-compatible local inference adapter |
| `adapters/llm-external` | Workspace `unsafe_code = "deny"` | `hexcore-ports`, `hexcore-kernel` | `#29` Cloud wire translators emitting placeholder credential headers |

Zero lateral adapter-to-adapter dependencies are permitted; `hexcore-runtime` wires adapters to ports at startup.

---

## 1. Cordis-Style Tripartite Seams (`#15`)

Hardcoding planners, storage engines, or tool registries into `hexcore-kernel` forces invasive edits whenever capabilities change. HexCore isolates replaceable capabilities in `crates/hexcore-ports/src/seam.rs` using Cordis-style Tripartite Seams backed by three Rust `1.100.1` standard-library primitives: the universal Never type (`!`), trait-object supertrait upcasting (`1.86.0`+), and `core::mem::DropGuard` with `DropGuard::dismiss`.

### 1.1 Tripartite Separation and `!` Error Unification

Every capability splits across three explicit roles:

- **Service Definition.** A pure trait or request-response contract in `hexcore-ports` defining capability semantics with zero provider or I/O types.
- **Service Provider.** An outer adapter struct implementing the definition and registering under a typed `ServiceKey` inside the spatial `SeamDirectory`.
- **Model-Facing Consumer.** A tool descriptor, Zone 1 digest, or event projection that queries the registry by `ServiceKey` without naming the concrete adapter type.

Infallible projections (such as prompt formatters or token estimators) and fallible external adapters (such as LLM streams or sandboxes) share one trait via Rust `1.100.1` stabilized `!`:

```rust
#![no_std]
extern crate alloc;

use alloc::string::String;
use core::any::{Any, TypeId};
use core::mem::DropGuard;

/// Unified seam contract across fallible adapters (`Err = DomainError`)
/// and infallible projections (`Err = !`).
pub trait CapabilitySeam<Req> {
    type Ok;
    type Err;

    fn invoke(&mut self, req: Req) -> Result<Self::Ok, Self::Err>;
}

/// Diverging control seam (for example, emergency kill-switch or parked exit)
/// where normal return is uninhabited.
pub trait DivergingSeam<Req> {
    type Err;

    fn diverge(&mut self, req: Req) -> Result<!, Self::Err>;
}
```

When an implementation sets `type Err = !`, the compiler proves the `Err` arm uninhabited and eliminates retry, error-formatting, and rollback branches at monomorphization time without wrapper enums.

### 1.2 Spatial Registry and Supertrait Upcasting

Plugins and adapters mount into a shared `SeamDirectory` keyed by `TypeId` and logical `service_id` without fixed boot ordering. Supertrait upcasting lets the directory store heterogeneous providers behind `&dyn ServiceBase` and expose `dyn Any` downcasting or lifecycle inspection without adapter boilerplate:

```rust
pub trait ServiceBase: Any + Send + Sync {
    fn service_id(&self) -> &'static str;
    fn schema_digest(&self) -> Option<&str> {
        None
    }
}

pub trait ModelConsumerSeam: ServiceBase {
    fn tool_name(&self) -> &'static str;
    fn namespace(&self) -> &'static str;
}

/// Upcasts a specialized model-facing seam into base lifecycle or Any handles
/// using native Rust supertrait coercion (no manual `as_any` shim methods).
pub fn as_service_base(seam: &dyn ModelConsumerSeam) -> &dyn ServiceBase {
    seam
}

pub fn as_any(seam: &dyn ServiceBase) -> &dyn Any {
    seam
}
```

### 1.3 Temporal Composability and LIFO `DropGuard` Unwinding

Every dynamic runtime registration (prompt section, tool schema, lifecycle hook, or event listener) must bind its active lifetime to a `SeamHandle` backed by `core::mem::DropGuard`.

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegistrationId(pub u64);

pub struct SeamHandle<F: FnOnce(RegistrationId)> {
    guard: DropGuard<RegistrationId, F>,
}

impl<F: FnOnce(RegistrationId)> SeamHandle<F> {
    pub fn new(id: RegistrationId, unmount: F) -> Self {
        Self {
            guard: DropGuard::new(id, unmount),
        }
    }

    /// Permanently commits the registration at a sealed boundary, disarming rollback.
    pub fn commit(self) -> RegistrationId {
        DropGuard::dismiss(self.guard)
    }
}
```

- **LIFO Unmount Invariant.** Within any lexical scope or stacked vector of `SeamHandle` values, dropping on normal exit, early error return (`?`), async task cancellation, or plugin unload invokes unmount closures in strict last-in, first-out (LIFO) order.
- **External Side-Effect Boundary.** `DropGuard` guarantees deterministic unwinding of in-process registrations, staged step claims, and local leases. External world mutations (such as committed filesystem edits or remote API writes) remain outside `DropGuard` undo scope and require compensating records tied to the step trace ID.
- **Failure Condition.** Registering a capability listener, prompt section, or tool schema without returning a tracked `SeamHandle`, or leaking registration entries after handle drop, fails verification and violates temporal composability.

---

## 2. Stack-Unwound Hooks and Precedence Interventions (`#16`)

`crates/hexcore-ports/src/intervention.rs` governs lifecycle hooks and concrete argument gating for Phase 4 (`BeforeModelCall`), Phase 6 (tool and WebAssembly (WASM) host-bridge arguments), and Phase 8 (`AfterToolCall`).

### 2.1 Forward `Before*` and Reverse `After*` Stack Discipline

Given `H` registered hooks `h[0], h[1], ..., h[H - 1]`:

1. **Forward Entry.** `BeforeModelCall` and `BeforeToolCall` execute strictly in registration order `0, 1, ..., H - 1`.
2. **Short-Circuit and Partial Unwind.** If hook `k` returns `Deny` or times out, hooks `k + 1 .. H` do not execute. Only already-entered frames `k - 1 ..= 0` unwind their `After*` handlers in reverse order.
3. **Reverse Exit.** On completion, tool error, timeout, or mid-tool `Steer` cancellation, `AfterModelCall` and `AfterToolCall` execute strictly in reverse registration order `(0..entered).rev()`. Mounting each entered hook frame inside a `DropGuard` enforces this stack symmetry structurally even when an async future cancels mid-step.

### 2.2 Strict Precedence Lattice (`Deny > Confirm > Guide > Transform > Proceed`)

Every tool call from the model or from an inner WASM script host bridge must resolve concrete JSON argument literals (`ResolvedArgs`) before evaluation. Static abstract-syntax-tree (AST) inspection is never treated as sufficient because scripts can construct paths or URLs dynamically inside loops.

```rust
use alloc::vec::Vec;

pub mod gate {
    use super::*;

    /// Unforgeable zero-sized proof token required by sandbox dispatch ports.
    /// Constructible exclusively inside `intervention::gate` after all handlers pass.
    #[derive(Debug)]
    pub struct RuntimeGatedProof {
        _private: (),
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ResolvedArgs {
        pub tool_name: String,
        pub call_id: String,
        pub canonical_json: String,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct GuideNote {
        pub handler_id: String,
        pub message: String,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum InterventionVerdict {
        Deny { rule_id: String, reason: String },
        Confirm { rule_id: String, prompt: String },
        Guide(GuideNote),
        Transform(ResolvedArgs),
        Proceed,
    }

    #[derive(Debug)]
    pub enum GateDecision {
        Denied {
            rule_id: String,
            reason: String,
        },
        ConfirmPending {
            rule_id: String,
            prompt: String,
            guides: Vec<GuideNote>,
        },
        Guided {
            notes: Vec<GuideNote>,
        },
        Cleared {
            args: ResolvedArgs,
            proof: RuntimeGatedProof,
        },
    }
}
```

Handlers register in two ordered tiers:

1. **Tier 0 (Fast Deterministic Predicates).** Declarative identity policies (such as Cedar-style capability rules) and temporal sliding-window rate checks (such as Dogwood rules) run first in `O(1)` to `O(M_0)` time without LLM calls.
2. **Tier 1 (Contextual / Dynamic Evaluators).** Transform normalizers, dynamic steering guides, and judge evaluators run only if Tier 0 emitted no `Deny`.

#### Precedence Truth Table and Post-Transform Re-Check

| Observed Handler Verdicts Across `0..M` | Short-Circuit? | Winning Resolution | `RuntimeGatedProof` Minted? | Runtime Side Effect |
| :--- | :--- | :--- | :--- | :--- |
| Any `Deny` | Yes, immediately | `Denied` | No | Aborts call; triggers LIFO `DropGuard` unwind; surfaces denial to model. |
| No `Deny`; at least one `Confirm` | No (runs remaining Tier 0/1 unless configured fast-park, checking for `Deny`) | `ConfirmPending` (first `Confirm` + accumulated `Guide` context) | No | Phase 7 writes pending checkpoint and parks turn with zero resident threads. |
| No `Deny`, no `Confirm`; `>= 1` `Guide` | No | `Guided` (all `GuideNote` items concatenated in order) | No | Blocks raw dispatch; injects steering feedback block into Zone 3. |
| Only `Transform` and/or `Proceed` | No | `Cleared` (sequentially transformed `ResolvedArgs`) | **Yes** | Runs Tier 0 `Deny`/`Confirm` re-check on final transformed args before minting proof. |
| Empty handler set or all `Proceed` | No | `Cleared` (original `ResolvedArgs`) | **Yes** | Dispatches `OsSandboxPort` or WASM host call with `RuntimeGatedProof`. |

- **Post-Transform Safety Re-Check Invariant.** If any handler emits `Transform(new_args)`, the gate re-evaluates Tier 0 fast predicates over `new_args` before minting `RuntimeGatedProof`. A transform handler can never rewrite a benign argument into a forbidden path and bypass an earlier authorization check.
- **Failure Conditions.** Dispatching any sandboxed process or WASM host tool without consuming a `RuntimeGatedProof` by value, mutating arguments after proof minting, or invoking an LLM evaluator after a Tier 0 `Deny` constitutes a security contract failure.

---

## 3. Pass-by-Reference Host Handle Arena and Spill Store (`#17`)

Passing large tool outputs (files, logs, diffs, search results) verbatim through model turns wastes context budget and invalidates prompt efficiency. HexCore splits large payloads between UI streams, a quota-bounded in-memory Host Handle Arena (`adapters/arena`), and a session-hashed disk Spill store (`adapters/spill`).

### 3.1 Custom `Allocator` Arena Contract (`Rust 1.100.1`)

Note on Rust `1.100.1` stabilization surface: `core::alloc::{Allocator, AllocError, Layout}`, `Vec::new_in`, `Box::new_in`, and `core::mem::size_of_val_raw` / `Layout::for_value_raw` are stable, whereas `Box::try_new_in` and `Arc<T, A>` remain behind unstable `allocator_ext`. `adapters/arena` therefore allocates the small `Arc<ArenaInner>` control block on the global allocator and passes `StepArena` (wrapping `Arc<ArenaInner>`) as the custom `A: Allocator + Clone` parameter to `Vec<u8, StepArena>` and `Box<[u8], StepArena>`.

```rust
use core::alloc::{AllocError, Allocator, Layout};

pub struct ArenaQuota {
    pub step_limit_bytes: usize,
    pub session_limit_bytes: usize,
}
```

- **Fallible Quota Enforcement.** Before reserving memory, `StepArena` checks `used_bytes + layout.size() <= step_limit_bytes` and the parent session ceiling via lock-free atomic compare-and-swap (`AtomicUsize`). Allocation calls (`Vec::try_reserve` or `Allocator::allocate`) return `Err(AllocError)` on ceiling exhaustion rather than calling `Box::new_in` directly on unvalidated sizes or crashing the daemon.
- **Unsized Payload Accounting.** Dynamic handles (`Box<[u8], StepArena>` or trait handles) measure exact byte footprint via `core::mem::size_of_val_raw` and `Layout::for_value_raw` inside the single audited `#[allow(unsafe_code)]` module in `adapters/arena`.
- **Constant-Time `O(1)` Step Reclamation.** Each `StepArena` backs ephemeral per-step buffers with a fixed-capacity bump slab. At Phase 9 step seal, once ephemeral step handle references reach zero, `reset()` resets the slab cursor to `0` in `O(1)` time without per-allocation free lists. Handles promoted for cross-step pass-by-reference move into the session-scoped `SessionArena` (bounded by `session_limit_bytes`).
- **Quota Exhaustion Handling.** `AllocError` maps into `ArenaError::QuotaExceeded { requested_bytes, remaining_bytes }`, which Phase 8 surfaces to the model as a structured tool-budget error (or spills to disk if Spill fallback is enabled for that tool class) rather than panicking.

### 3.2 Dual-Split Output Routing (`> 1,500` Token Threshold)

`crates/hexcore-ports/src/arena.rs` defines the `ArenaSpillPort` threshold contract:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HandleId(pub u128);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PayloadLocation {
    Inline,
    HostArena(HandleId),
    SessionSpill { handle: HandleId, relative_locator: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DualSplitOutput {
    pub ui_artifact_payload: Option<String>,
    pub model_preview: String,
    pub location: PayloadLocation,
    pub total_bytes: usize,
    pub estimated_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArenaError {
    QuotaExceeded { requested_bytes: usize, remaining_bytes: usize },
    HandleNotFound(HandleId),
    InvalidSliceRange { offset: usize, len: usize, total_bytes: usize },
    SpillIo(String),
}

pub trait ArenaSpillPort {
    fn store_split(
        &mut self,
        session_id: &str,
        raw_payload: &[u8],
        ui_artifact_payload: Option<String>,
        inline_token_cap: usize,
    ) -> Result<DualSplitOutput, ArenaError>;

    fn read_slice(
        &self,
        handle: HandleId,
        offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, ArenaError>;

    fn seal_step(&mut self) -> usize;
}
```

1. **UI Channel Split.** Rich formatting payloads, full ANSI diffs, and visual artifacts route immediately to the Event Queue (`ui_artifact_payload`) without entering LLM message history.
2. **Inline vs. Offload Split.** Outputs with `estimated_tokens <= 1500` (configurable `inline_token_cap`, default `1500`) remain `PayloadLocation::Inline`. Outputs exceeding `1,500` tokens route either to `HostArena(HandleId)` (for hot structured slicing by WASM scripts or targeted slice queries) or to `SessionSpill` on disk.
3. **Bounded Previews and Opaque Locators.** Only `HandleId` (or opaque `relative_locator`), `total_bytes`, `estimated_tokens`, and bounded head/tail excerpts (`preview_head_bytes` + `preview_tail_bytes`, capped well below `1,500` tokens) enter Zone 2 of `StratifiedPrompt`.
4. **Spill Directory Isolation.** `adapters/spill` stores spilled objects under `<spill_root>/<sha256(session_id)>/<handle_hex>.dat` with `0o600` file permissions, validating handle IDs strictly as fixed-width hexadecimal strings so path traversal (`..`, `/`) is structurally impossible. Spill files store plaintext audit data with zero raw secrets.

---

## 4. Deferred MCP Namespace Discovery and Knowledge Graph Memory (`#18`)

`crates/hexcore-ports/src/memory.rs` defines two mechanisms that prevent upfront prompt bloat while preserving cross-step recall without breaking Zone 1/Zone 2 KV-cache prefixes.

### 4.1 Deferred MCP Namespace Digests

Loading full JSON schemas for external MCP servers at session start consumes roughly 13,000 to 18,000 tokens in practitioner measurements and degrades tool choice. HexCore forbids dumping unrequested MCP schemas into Zone 1.

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpNamespaceDigest {
    pub namespace: String,
    pub tool_count: u16,
    pub schema_sha256: [u8; 32],
    /// Deterministic compact summary, strictly <= 128 UTF-8 bytes.
    pub summary: String,
}

pub trait McpCatalogPort {
    type Err;

    /// Deterministic lexicographically sorted digests for Zone 1 inclusion.
    fn list_digests(&self) -> Result<Vec<McpNamespaceDigest>, Self::Err>;

    /// Loads one concrete tool schema on demand into Zone 3 or WASM bridge.
    fn describe_tool(&self, namespace: &str, tool_name: &str) -> Result<String, Self::Err>;
}
```

- **Zone 1 Stability Invariant.** `list_digests()` returns entries sorted lexicographically by `namespace`, with `summary.len() <= 128` bytes. Zone 1 receives only these digests and never mutates when a tool schema is inspected later.
- **On-Demand Loading.** Calling `describe_tool` appends the requested JSON schema into Zone 3 (post-cache volatile tail) for the active turn or exposes typed bindings directly inside the WASM script sandbox (#20).
- **Confinement Invariant.** External MCP server subprocesses run inside the same OS kernel sandbox (#22) as built-in shell tools; launching an unconfined MCP server fails closed.

### 4.2 Agent-Curated Knowledge Graph (`MemoryGraphPort`)

Instead of passive lossy background summarization, the model curates persistent typed nodes and directed semantic edges stored by `adapters/memory` in SQLite (Write-Ahead Logging (WAL) mode with composite indexes on `(src_id, kind)` and `(dst_id, kind)`).

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeKind {
    Fact,
    Hypothesis,
    Constraint,
    ArtifactRef,
    FailureLesson,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeKind {
    Supports,
    Contradicts,
    DerivedFrom,
    Supersedes,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphNode {
    pub id: NodeId,
    pub kind: NodeKind,
    pub content: String,
    pub source_step_seq: u64,
    pub confidence_bps: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphEdge {
    pub src: NodeId,
    pub dst: NodeId,
    pub kind: EdgeKind,
    pub weight_bps: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphQuery {
    pub anchor: NodeId,
    pub max_depth: u8,
    pub max_nodes: u16,
}

pub trait MemoryGraphPort {
    type Err;

    fn upsert_node(&mut self, node: GraphNode) -> Result<NodeId, Self::Err>;
    fn link_edge(&mut self, edge: GraphEdge) -> Result<(), Self::Err>;
    fn query_neighborhood(&self, query: GraphQuery) -> Result<(Vec<GraphNode>, Vec<GraphEdge>), Self::Err>;
    fn surface_for_zone3(&self, max_bytes: usize) -> Result<String, Self::Err>;
}
```

- **Bounded Traversal Invariant.** `query_neighborhood` enforces hard ceilings (`max_depth <= 4`, `max_nodes <= 64`) and visited-set deduplication so cyclic `DerivedFrom` or `Contradicts` graphs terminate deterministically without quadratic blowup.
- **Zone 3 Placement Invariant.** `surface_for_zone3` formats recalled edges strictly after the provider cache breakpoint marker inside Zone 3, leaving Zone 1 and committed Zone 2 bytes untouched.

---

## 5. `ModelStreamPort` and Three-Tier LLM Adapters (`#29`)

`crates/hexcore-ports/src/model.rs` decouples inference streaming from HTTP clients, SSE framers, and vendor JSON dialects.

### 5.1 `ModelStreamPort` Contract

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StratifiedPrompt {
    /// Zone 1: Immutable system identity, sandbox policy, <=32 KiB rules,
    /// sorted core tool declarations, and deferred MCP namespace digests.
    pub zone1_immutable_prefix: Vec<u8>,
    /// Zone 2: Append-only committed turns, <=1,500-token previews,
    /// and verbatim intra-turn `reasoning_content` prior to turn seal.
    pub zone2_event_surface: Vec<u8>,
    /// Explicit provider prompt-cache boundary emitted between Zone 2 and Zone 3.
    pub cache_breakpoint_id: u64,
    /// Zone 3: Volatile knowledge-graph recalls, cwd/permission deltas,
    /// steering notes, and remaining token-headroom telemetry.
    pub zone3_volatile_tail: Vec<u8>,
    pub max_output_tokens: u32,
    pub attempt_id: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    UserAborted,
    Fault(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelStreamDelta {
    ReasoningDelta(String),
    VisibleTextDelta(String),
    ToolCallFragment {
        index: u16,
        call_id: String,
        tool_name: String,
        json_args_fragment: String,
    },
    UsageTelemetry {
        input_tokens: u64,
        cached_input_tokens: u64,
        output_tokens: u64,
        reasoning_tokens: u64,
        pressure_tokens: u64,
    },
    Terminal(StopReason),
}

pub trait ModelStreamPort {
    type Err;
    type Stream: Iterator<Item = Result<ModelStreamDelta, Self::Err>>;

    fn stream(&mut self, prompt: &StratifiedPrompt) -> Result<Self::Stream, Self::Err>;
}
```

- **Wire Isolation Invariant.** Zero `reqwest`, `hyper`, `tokio`, TLS, or provider JSON wire types appear in `hexcore-ports` or `hexcore-kernel`.
- **Dual-Channel Separation.** `ReasoningDelta` and `VisibleTextDelta` stream into independent kernel buffers. Intra-turn `reasoning_content` stays verbatim inside `zone2_event_surface` across active tool-call loops and folds out once the turn seals (Dual-Horizon Reasoning Hygiene).

### 5.2 Tier 1: `adapters/llm-fake` (Zero-Quota Stateful Protocol Fake)

`adapters/llm-fake` is a first-class deterministic protocol engine executing the full 9-phase kernel step loop with `$0` live LLM spend and `0` network sockets. Unlike trivial canned-string mocks, it maintains session state across turns:

1. **Unified `!` and Fallible Profiles.** `DeterministicFakeAdapter` implements `CapabilitySeam<StratifiedPrompt, Err = !>` for infallible replay cassettes, while `FaultInjectingFakeAdapter` implements `ModelStreamPort<Err = ModelStreamError>` for retry, timeout, and abort suites.
2. **Byte-Exact Prefix-Cache Assertion.** For each `session_key`, `adapters/llm-fake` records the `sha256` digest and exact byte length of `zone1_immutable_prefix` on Turn 1 and the cumulative prefix of `zone2_event_surface` at each committed turn. If any subsequent turn mutates or reorders previously committed Zone 1 or Zone 2 bytes (except explicit lease-locked compaction markers), the fake emits an explicit `PrefixCacheMutationViolation` failure rather than silently counting a miss.
3. **Chunked SSE and Multi-Tool Simulation.** Splits scripted `ReasoningDelta`, `VisibleTextDelta`, and `ToolCallFragment` payloads across arbitrary UTF-8-safe chunk boundaries to stress partial JSON assembly and mid-stream `Steer` cancellation.
4. **Compaction Watermark Pressure Driver.** Emits configurable `pressure_tokens` telemetry driving the kernel through soft thresholds (`80%` to `85%` async compaction) and hard thresholds (`90%` mid-turn summary splice or rollover).
5. **Programmable Fault Schedule.** Injects HTTP `429` rate-limit errors, mid-stream disconnects (preserving partial prefix flagged `interrupted`), and malformed tool-argument JSON fragments at deterministic step/attempt indices.
6. **Latency Target.** Full multi-turn 9-phase integration suites execute offline in under `50 ms`.

### 5.3 Tier 2: `adapters/llm-local`

Targets local OpenAI-compatible inference servers (`mistral.rs`, `llama.cpp`, `vLLM`) with explicit dialect normalization:

- **Token Limit Field Mapping.** Selects `max_tokens` vs. `max_completion_tokens` per server profile (`TokenLimitField`), preventing 1-token truncation bugs observed on strict local backends.
- **Non-Null Assistant Content.** When `requires_non_null_assistant_content` is enabled, serializes `""` instead of JSON `null` on assistant messages containing only `tool_calls`.
- **Bidirectional Think-Tag Normalization.** Parses inline `<think>...</think>` streams into `ModelStreamDelta::ReasoningDelta` and re-emits intra-turn `reasoning_content` in the server's configured format without dropping active reasoning blocks.
- **Cache-Preserving Prefix Layout.** Maintains exact Zone 1/Zone 2 message ordering and supports auxiliary-model compaction so long runs avoid triggering uncached full-prompt KV re-prefills.

### 5.4 Tier 3: `adapters/llm-external`

Translates `StratifiedPrompt` and SSE delta streams for OpenAI, Anthropic, Gemini, and DeepSeek HTTP protocols, emitting native cache breakpoint markers (such as Anthropic `cache_control`) and intra-turn `reasoning_content` passback fields.

- **Split-Trust Secret Invariant.** `adapters/llm-external` holds zero raw API keys, OAuth tokens, or signing secrets in memory, configuration structs, or logs. Requests carry only a placeholder route token (`Authorization: Bearer hexcore-cred://<route-id>`) directed to the Split-Trust Supervisor's Layer 7 (L7) egress proxy (#21), which injects real credentials solely on policy-approved endpoints.
- **Failure Conditions.** Requiring a live network call inside `cargo xtask ci` or `cargo xtask verify`, storing a raw credential in `adapters/llm-*`, mutating Zone 1/Zone 2 prefixes silently, or dropping intra-turn `reasoning_content` fails conformance.

---

## 6. Time and Space Complexity

Concrete dimensions: `S` registered services, `H` active hooks, `M` intervention handlers (`M_0` Tier 0 fast predicates), `B` payload bytes, `K` active arena/spill handles, `N` Knowledge Graph nodes, `E` Knowledge Graph edges, `D` BFS query depth (`D <= 4`), `P` prompt bytes (`P = |Z_1| + |Z_2| + |Z_3|`), and `C` streamed SSE chunks.

| Subsystem / Operation | Time Complexity (Worst-Case & Amortized) | Space Complexity & Allocation / Eviction Behavior |
| :--- | :--- | :--- |
| **Seam lookup (`SeamDirectory`, `#15`)** | `O(1)` amortized (`TypeId` hash lookup + supertrait upcast pointer adjustment); `O(S)` worst-case on hash resize | `O(S)` heap entries; `0` bytes overhead per `CapabilitySeam<Err = !>` error branch (erased at compile time). |
| **`SeamHandle` LIFO unwind (`#15`)** | `O(1)` per handle unmount; `O(K_r)` for `K_r` stacked registrations in scope | `O(K_r)` inline `DropGuard` frames; zero orphaned listeners after scope drop. |
| **Hook stack (`Before*` / `After*`, `#16`)** | `O(H)` forward + `O(H)` reverse unwind | `O(H)` stack frames; bounded by entered hook count on early short-circuit. |
| **Precedence lattice (`evaluate_lattice`, `#16`)** | `O(M_0)` best-case on Tier 0 `Deny` short-circuit; `O(M + M_0)` worst-case (with post-`Transform` Tier 0 re-check) | `O(G)` for `G <= M` accumulated `GuideNote` items; `0` bytes for `RuntimeGatedProof` (ZST). |
| **Host Handle Arena (`StepArena`, `#17`)** | `O(1)` atomic bump allocation and `O(1)` step slab reset at Phase 9 | Strictly bounded by `<= step_limit_bytes` and `<= session_limit_bytes`; `AllocError` rejects overflow without host OOM. |
| **Dual-split & Spill (`> 1,500` tokens, `#17`)** | `O(B)` single-pass UTF-8 split / disk write for payload of `B` bytes | `O(1)` inline prompt footprint (`<= preview_head + preview_tail`); `O(B)` in Spill dir or Session Arena, reclaimed on session close. |
| **Deferred MCP digests (`#18`)** | `O(S_m log S_m)` on initial deterministic sort of `S_m` namespaces; `O(1)` lookup per `describe_tool` | `O(S_m)` compact Zone 1 digests (`<= 128` bytes summary each), avoiding 13K–18K upfront schema tokens. |
| **Knowledge Graph query (`MemoryGraphPort`, `#18`)** | `O(min(N + E, max_nodes * avg_degree^D))` bounded by `D <= 4`, `max_nodes <= 64` | `O(max_nodes)` transient BFS visited set + `O(max_bytes)` Zone 3 output buffer. |
| **`ModelStreamPort` & `llm-fake` (`#29`)** | `O(P)` Zone 1/2 prefix-hash verification + `O(C)` chunk emission (`< 50 ms` per suite) | `O(P)` prompt buffer (read-only borrow across stream) + `O(max_chunk_bytes)` per emitted delta; `O(turns)` recorded prefix hashes in `llm-fake`. |
