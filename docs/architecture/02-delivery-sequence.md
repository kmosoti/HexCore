# Delivery Sequence: M0 Initiate (Experimental)

This document sequences the HexCore Sans-I/O hexagonal architecture into an experimental initiation milestone ([M0: Initiate (Experimental)](https://github.com/kmosoti/HexCore/milestone/1), target `2026-12-31`), tracked in the [HexCore — M0: Initiate Project](https://github.com/users/kmosoti/projects/11) across seven Epics and twenty-three child issues. Every task maps directly to a boundary and verification gate in [01-sans-io-hexagonal-architecture.md](01-sans-io-hexagonal-architecture.md).

## Phase Dependency Graph

```mermaid
flowchart TD
    E1["Epic #1: Governance, Sans-I/O Laws & Fitness Gates"] --> E2["Epic #5: Pure Core Event Ledger & Step Machine"]
    E2 --> E3["Epic #10: Stratified Context, Reasoning Hygiene & Token Meter"]
    E2 --> E4["Epic #14: Tripartite Seams, Interventions & Handle Arenas"]
    E3 --> E4
    E4 --> E5["Epic #19: Split-Trust Supervisor, WASM Bridge & OS Sandbox"]
    E2 --> E6["Epic #23: Progressive Topologies & Anti-Mocking Gates"]
    E5 --> E6
    E2 --> E7["Epic #55: Sans-I/O Observability, Token Conservation & Custody"]
    E3 --> E7
    E4 --> E7
```

## Milestone and Epics Overview

| Epic | Phase | Target Ring / Layer | Objective |
| :--- | :--- | :--- | :--- |
| **[Epic #1](https://github.com/kmosoti/HexCore/issues/1)** | `phase:0-initiate` | Workspace & Governance | Establish Rust `1.100.1` crate topology, ambient-effect deny list, `cargo xtask arch`, and logo workshop ratification. |
| **[Epic #5](https://github.com/kmosoti/HexCore/issues/5)** | `phase:1-core` | `hexcore-kernel`, `hexcore-ports` | Define `WorkItem -> Turn -> Step -> Attempt`, branchable `SessionEvent` tree, nine-phase step machine, lease fencing, and SQ/EQ ports. |
| **[Epic #10](https://github.com/kmosoti/HexCore/issues/10)** | `phase:2-context` | `hexcore-kernel`, `hexcore-ports` | Define Three-Zone Stratified Context Assembly, Dual-Horizon Reasoning Hygiene, and provider-anchored Token Meter compaction. |
| **[Epic #14](https://github.com/kmosoti/HexCore/issues/14)** | `phase:3-seams` | `hexcore-ports`, Adapters | Define Cordis-style Tripartite Seams (`!` and `DropGuard`), precedence interventions, custom-`Allocator` Handle Arena, and deferred MCP/Knowledge Graph ports. |
| **[Epic #19](https://github.com/kmosoti/HexCore/issues/19)** | `phase:4-containment` | Supervisor & Sandbox | Define zero-syscall WASM script sandbox with runtime-value gating, Split-Trust Supervisor egress proxy, and OS kernel confinement. |
| **[Epic #23](https://github.com/kmosoti/HexCore/issues/23)** | `phase:5-topologies` | Topology Adapters & Auditors | Define opt-in topologies (Single-Thread through Teamwork) with Git worktree isolation and `floor(log2(b))` anti-mocking gates. |
| **[Epic #55](https://github.com/kmosoti/HexCore/issues/55)** | `phase:6-observability` | `hexcore-kernel`, `hexcore-ports`, Adapters | Enforce token conservation, orthogonal model-vs-harness inefficiency attribution, non-blocking FabricO11y pipelines, and grounded full-trajectory custody. |

## Sequenced Child Issues

### Epic #1: Workspace Governance, Sans-I/O Laws, and Architecture Fitness Gates

| Issue | Title | Target Boundary | Exit Evidence |
| :--- | :--- | :--- | :--- |
| [#2](https://github.com/kmosoti/HexCore/issues/2) | Define Rust `1.100.1` workspace crate topology, dependency laws, and Cargo supply-chain hardening | Workspace root, `Cargo.toml` | Approved crate dependency matrix and `min-publish-age` / unused-dep lint configuration. |
| [#3](https://github.com/kmosoti/HexCore/issues/3) | Establish ambient-effect deny list for `hexcore-kernel` and `cargo xtask arch` conformance checker | `hexcore-kernel`, `xtask` | Negative fixture crate demonstrating build failure on disallowed I/O paths plus `cargo xtask arch` spec. |
| [#4](https://github.com/kmosoti/HexCore/issues/4) | Workshop and ratify preliminary HexCore logo, visual identity, and repository metadata | `assets/logo/`, `.github/` | Ratified preliminary mark selected from Concepts A, B, and C or refined SVG lockup. |

### Epic #5: Pure Sans-I/O Core: Event-Sourced Tree Ledger and Lease-Fenced Step Machine

| Issue | Title | Target Boundary | Exit Evidence |
| :--- | :--- | :--- | :--- |
| [#6](https://github.com/kmosoti/HexCore/issues/6) | Specify `WorkItem -> Turn -> Step -> Attempt` domain model and branchable `SessionEvent` tree ledger | `hexcore-kernel` | Schema invariants for parent-ID branching, surface vs. non-surface events, and fork seed boundaries. |
| [#7](https://github.com/kmosoti/HexCore/issues/7) | Specify canonical 9-phase Sans-I/O Step state machine and deterministic replay contract | `hexcore-kernel` | Exact `CoreInput`, `CoreState`, `EffectCommand` transition table and replay determinism invariants. |
| [#8](https://github.com/kmosoti/HexCore/issues/8) | Specify idempotency keys, single-writer lease fencing, parked-turn checkpoints, and `ActiveLeaseProof` ZST | `hexcore-kernel` | Compile-time ZST proof signature and crash-recovery rules refusing blind re-execution of mutating calls. |
| [#9](https://github.com/kmosoti/HexCore/issues/9) | Specify Submission/Event bounded queue ports, Steering vs. Follow-up inbox rules, and snapshot-delta resync | `hexcore-ports` | Port trait signatures covering backpressure, mid-tool Steer cancellation, and monotonic sequence resync. |

### Epic #10: Stratified Context Physics, Dual-Horizon Reasoning Hygiene, and Token Metering

| Issue | Title | Target Boundary | Exit Evidence |
| :--- | :--- | :--- | :--- |
| [#11](https://github.com/kmosoti/HexCore/issues/11) | Specify Three-Zone Stratified Context Assembly and monotonic prefix-cache invariants | `hexcore-kernel` | Exact Zone 1/2/3 projection layout, `<= 32 KiB` rule cap, and cache-marker placement rules. |
| [#12](https://github.com/kmosoti/HexCore/issues/12) | Specify Dual-Horizon Reasoning Hygiene (intra-turn `reasoning_content` passback vs. turn-sealed folding) | `hexcore-kernel` | Projection tests verifying verbatim intra-turn passback and post-seal exclusion from active windows. |
| [#13](https://github.com/kmosoti/HexCore/issues/13) | Specify provider-anchored Token Meter, dual-watermark compaction (80-85% async / 90% clamp), and rollover | `hexcore-kernel`, `hexcore-ports` | Shadow-pricing formula, lease-locked in-place summary update rules, and fail-closed budget clamp spec. |

### Epic #14: Tripartite Capability Seams, Precedence Interventions, and Bounded Handle Arenas

| Issue | Title | Target Boundary | Exit Evidence |
| :--- | :--- | :--- | :--- |
| [#15](https://github.com/kmosoti/HexCore/issues/15) | Specify Cordis-style Tripartite Seams unified with Rust `1.100.x` Never type (`!`) and `DropGuard` reversible effects | `hexcore-ports` | Generic seam trait signature using `!` plus LIFO `DropGuard` registration/unmount lifecycle spec. |
| [#16](https://github.com/kmosoti/HexCore/issues/16) | Specify stack-unwound lifecycle hooks and `Deny > Confirm > Guide > Transform > Proceed` intervention lattice | `hexcore-ports` | Precedence matrix, short-circuit rules, non-destructive `Guide` accumulation, and `RuntimeGatedProof` minting. |
| [#17](https://github.com/kmosoti/HexCore/issues/17) | Design Pass-by-Reference Host Handle Arena (Rust `1.100.x` `Allocator` trait) and Spill store (>1,500-token split) | `adapters/arena`, `adapters/spill` | Quota-bounded `Allocator` error contract, constant-time step reset, and dual-split UI/LLM output spec. |
| [#18](https://github.com/kmosoti/HexCore/issues/18) | Specify deferred MCP namespace discovery and Agent-Curated Knowledge Graph memory port | `hexcore-ports`, `adapters/memory` | Zone 1 digest contract preventing upfront schema dumps plus typed SQLite edge semantics (`supports`, `contradicts`, `derived-from`). |

### Epic #19: Zero-Trust Containment: Split-Trust Supervisor, WASM Script Bridge, and OS Sandboxing

| Issue | Title | Target Boundary | Exit Evidence |
| :--- | :--- | :--- | :--- |
| [#20](https://github.com/kmosoti/HexCore/issues/20) | Specify zero-syscall WASM Script Sandbox with serialized concrete runtime-value host gating | `adapters/wasm` | Host-bridge protocol proving dynamically constructed script arguments still require `RuntimeGatedProof`. |
| [#21](https://github.com/kmosoti/HexCore/issues/21) | Specify Split-Trust Supervisor and L7 egress credential-substitution proxy | `supervisor` | Process/credential isolation boundary ensuring zero raw tokens inside script or OS sandboxes. |
| [#22](https://github.com/kmosoti/HexCore/issues/22) | Specify kernel deny-by-default OS sandboxing, anonymous OS pipes, and MCP subprocess confinement | `supervisor`, `adapters/sandbox` | Linux/macOS/Windows backend parity matrix and fail-closed rule refusing unsandboxed fallback. |

### Epic #23: Progressive Multi-Agent Topologies and Anti-Mocking Verification Gates

| Issue | Title | Target Boundary | Exit Evidence |
| :--- | :--- | :--- | :--- |
| [#24](https://github.com/kmosoti/HexCore/issues/24) | Specify progressive opt-in topologies (Single-Thread, Planner/Executor, Swarm, Teamwork) with worktree isolation | `adapters/topology` | Escalation criteria, zero-token Swarm sleep board rules, Git worktree binding, and milestone successor rotation spec. |
| [#25](https://github.com/kmosoti/HexCore/issues/25) | Specify Critic, Challenger, and Anti-Mocking Auditor gates with `floor(log2(b))` budget-halving bound | `adapters/verification` | Anti-mocking terminal proof checks and mathematical retry-budget halving termination invariant. |

### Epic #55: Sans-I/O Observability, Token Conservation, and Trajectory Custody

| Issue | Title | Target Boundary | Exit Evidence |
| :--- | :--- | :--- | :--- |
| [#56](https://github.com/kmosoti/HexCore/issues/56) | Define TokenBreakdown conservation laws and orthogonal Model vs. Harness inefficiency taxonomy in hexcore-kernel | `hexcore-kernel` | Conserved integer token accounting and pure `ClassificationInput` tests under `#![no_std]` and `wasm32-unknown-unknown`. |
| [#57](https://github.com/kmosoti/HexCore/issues/57) | Define TelemetryPort in hexcore-ports and add intra-turn reasoning passback plus SSE timing in llm-openai-compat | `hexcore-ports`, `adapters/llm-openai-compat` | `TelemetryPort` trait contracts, intra-turn `reasoning_content` serialization, and SSE frame/TTFT timing tests. |
| [#58](https://github.com/kmosoti/HexCore/issues/58) | Extract non-blocking FabricSpindlePipeline and InMemoryTelemetrySink into adapters/telemetry-fabrico11y | `adapters/telemetry-fabrico11y` | Bounded-channel backpressure, `<= 64` flat `json_log` keys, finite `metric` checks, and `xtask verify` inward-only compliance. |
| [#59](https://github.com/kmosoti/HexCore/issues/59) | Route hexcore farm through kernel::step + PolicyGate with grounded repo tools and lossless full-trajectory JSONL | `hexcore-cli`, `hexcore-runtime` | Offline manifest and repo-confined fake test asserting `InMemoryTelemetrySink` records, citation verification, and JSONL schema. |
