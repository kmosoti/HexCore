<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/hexcore-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo/hexcore-wordmark-light.svg">
    <img alt="HexCore Sans-I/O Hexagonal Runtime" src="assets/logo/hexcore-wordmark-light.svg" width="480">
  </picture>
</p>

# HexCore

HexCore is an architectural specification and experimental Rust `1.100.1` workspace for a Sans-I/O, hexagonal agentic runtime. It models every agent invocation as a lease-fenced, event-sourced discrete unit of work (`WorkItem -> Turn -> Step -> Attempt`) executed by a pure state-machine kernel surrounded by reversible capability seams and split-trust containment boundaries.

## Architectural Thesis

HexCore enforces two structural laws:

- **Strict inward dependencies.** Outer adapters (UI surfaces, ledger stores, custom memory arenas, WASM script runners, OS sandboxes, and multi-agent topologies) depend on port traits in `hexcore-ports`, which depend solely on `hexcore-core`.
- **Effect closure in the core.** `hexcore-core::step` accepts `CoreInput` values and produces `EffectCommand` descriptors with zero filesystem, network, clock, randomness, environment, or async-runtime access.

## Repository Sequence

1. [Research Provenance](docs/research/00-rust-native-agentic-harness-synthesis.md): Upstream synthesis across NVIDIA NOOA/OpenShell, AWS Strands, OpenAI Codex CLI, Google Antigravity, DeepSeek Harness/Cordis, Pi (`1.0` and Durable), and discrete unit-of-work execution.
2. [Sans-I/O Hexagonal Architecture](docs/architecture/01-sans-io-hexagonal-architecture.md): Normative Rust `1.100.1` architectural specification, nine-phase step lifecycle, Three-Zone Stratified Context physics, Day-Zero anti-patterns, and compile-time proof-token invariants.
3. [Delivery Sequence (M0 Initiate)](docs/architecture/02-delivery-sequence.md): Ordered phase DAG mapping six Epics and nineteen child issues onto [M0: Initiate (Experimental)](https://github.com/kmosoti/HexCore/milestone/1) (target `2026-12-31`) and the [HexCore — M0: Initiate Project](https://github.com/users/kmosoti/projects/11).
4. [Preliminary Logo Workshop](assets/logo/README.md): Three preliminary logo concepts and dark/light vector SVG marks awaiting ratification in [#4](https://github.com/kmosoti/HexCore/issues/4).

## Repository Layout

- `docs/research/`: Upstream research synthesis imported with explicit provenance.
- `docs/architecture/`: Normative Sans-I/O hexagonal specification and milestone delivery sequence.
- `assets/logo/`: Working SVG marks and preliminary workshop concepts (`concepts/`).
- `.github/`: Issue forms for Epics, architecture tasks, and ADRs, PR boundary checklists, and code ownership.
- `rust-toolchain.toml`: Pinned Rust `1.100.1` toolchain with `rustfmt` and `clippy`.

## Licensing

HexCore is licensed under the [Apache License, Version 2.0](LICENSE).
