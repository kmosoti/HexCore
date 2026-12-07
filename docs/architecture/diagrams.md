# HexCore Architecture Diagram Suite

Every diagram in this suite follows the agent-agnostic [human-architecture-diagrams](../../.agents/skills/human-architecture-diagrams/SKILL.md) specification: one architectural concept per canvas, generous whitespace, zero crossing arrows, and automatic light/dark SVG theming.

## 1. Hexagonal Layers and Boundaries

Dependencies point strictly downward from the thin CLI shell through runtime, ports, and outer adapters (`hexcore-arena` and `hexcore-sandbox`) into the pure `#![no_std]` kernel. Solid green dots mark built and passing subsystems; the WASM script bridge remains planned for the next milestone.

![HexCore Hexagonal Layers and Boundaries](../../assets/diagrams/01-hexagonal-layers.svg)

## 2. Single-Brain Execution Loop

Every session executes inside `hexcore-runtime` over a single authoritative `SessionLedger`, projecting `StepArena`-backed stratified context and vendor-aware dialects through `ModelStreamPort`, `PolicyGate`, and Linux `openat2`/`bwrap` confinement, with conserved token custody streamed to FabricO11y.

![HexCore Single-Brain Execution Loop](../../assets/diagrams/02-single-brain-loop.svg)

## 3. Nine-Phase Sans-I/O Kernel Lifecycle

`hexcore_kernel::step` advances deterministically through nine pure synchronous phases with zero ambient I/O, supporting synchronous compaction on hard token clamps and lease-fenced park/resume across worker epochs.

![HexCore Nine-Phase Kernel Lifecycle](../../assets/diagrams/03-kernel-lifecycle.svg)

## 4. Three-Factor Dialect and Two-Stage Convergence

`ModelDialect::resolve` separates wire transport, base model family, and vendor post-training profiles. `TwoStageEscalation` preserves warm KV prefixes across exploration turns with factual budget counters, then detaches tools for a clean synthesis turn when endpoints ignore `"tool_choice": "none"`.

![HexCore Three-Factor Dialect and Two-Stage Convergence](../../assets/diagrams/04-dialect-convergence.svg)
