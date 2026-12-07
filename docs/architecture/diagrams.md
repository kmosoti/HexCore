# HexCore Architecture Diagram Suite

Every diagram in this suite follows the agent-agnostic [human-architecture-diagrams](../../.agents/skills/human-architecture-diagrams/SKILL.md) specification: one architectural concept per canvas, generous whitespace, zero crossing arrows, and automatic light/dark SVG theming.

## 1. Hexagonal Layers and Boundaries

Dependencies point strictly inward from the thin CLI shell (`hexcore-cli`) and `xtask eval` runner through `hexcore-runtime` (`SessionDriver`), capability ports (`hexcore-ports`), and outer adapters (`hexcore-arena`, `hexcore-sandbox`, `hexcore-workspace`, `llm-openai-compat`, `llm-fake`, `telemetry-fabrico11y`, `hexcore-verification`) into the pure `#![no_std]` kernel. Solid green dots mark built subsystems; the WebAssembly (WASM) script bridge remains planned for the next milestone.

![HexCore Hexagonal Layers and Boundaries](../../assets/diagrams/01-hexagonal-layers.svg)

## 2. Single-Brain Execution Loop

Every session executes inside `SessionDriver` over a single authoritative `SessionLedger`, projecting `StepArena` and `SessionSpillStore`-backed stratified context through `ModelRouter` (five capability ports emitting `StochasticReceipt<T>`), `PolicyGate` (`RuntimeGatedProof`), and confined `adapters/workspace` tools (`ConfinedFsPort` over Linux `openat2` and Bubblewrap), with conserved token custody streamed to FabricO11y.

![HexCore Single-Brain Execution Loop](../../assets/diagrams/02-single-brain-loop.svg)

## 3. Nine-Phase Sans-I/O Kernel Lifecycle

`hexcore_kernel::step` advances deterministically through nine pure synchronous phases with zero ambient input or output, supporting synchronous compaction on hard token clamps and lease-fenced park/resume across worker epochs.

![HexCore Nine-Phase Kernel Lifecycle](../../assets/diagrams/03-kernel-lifecycle.svg)

## 4. Dialect Custody, Fidelity, and Two-Stage Convergence

`ModelDialect::resolve` separates serving custody (`ServingCustody`), checkpoint fidelity (`WeightFidelity`), and capability flags (`CapabilityMask`). `TwoStageEscalation` preserves warm key-value (KV) prefixes across exploration turns with factual budget counters, then detaches tools for a clean synthesis turn when endpoints ignore `"tool_choice": "none"`.

![HexCore Three-Factor Dialect and Two-Stage Convergence](../../assets/diagrams/04-dialect-convergence.svg)
