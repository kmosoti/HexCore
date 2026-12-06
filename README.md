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

- **Strict inward dependencies.** Outer adapters (UI surfaces, LLM adapters and protocol fakes, ledger stores, custom memory arenas, WASM script runners, OS sandboxes, and multi-agent topologies) depend on port traits in `hexcore-ports`, which depend solely on `hexcore-kernel`.
- **Effect closure in the kernel.** `hexcore-kernel::step` accepts `CoreInput` values and produces `EffectCommand` descriptors with zero filesystem, network, clock, randomness, environment, or async-runtime access.

## Repository Sequence

1. [Engineering and Design Philosophy](docs/philosophy.md): Eight foundational engineering commitments governing units of work, Sans-I/O boundaries, reversible seams, context physics, zero-quota protocol fakes, physical containment, five-state epistemic honesty, and asymptotic complexity with minimal readable craft.
2. [Research Provenance](docs/research/00-rust-native-agentic-harness-synthesis.md): Upstream synthesis across NVIDIA NOOA/OpenShell, AWS Strands, OpenAI Codex CLI, Google Antigravity, DeepSeek Harness/Cordis, Pi (`1.0` and Durable), and discrete unit-of-work execution.
3. [Sans-I/O Hexagonal Architecture](docs/architecture/01-sans-io-hexagonal-architecture.md): Normative Rust `1.100.1` architectural specification, nine-phase step lifecycle, Three-Zone Stratified Context physics, Day-Zero anti-patterns, and compile-time proof-token invariants.
4. [Delivery Sequence (M0 Initiate)](docs/architecture/02-delivery-sequence.md): Ordered phase DAG mapping six Epics and child issues onto [M0: Initiate (Experimental)](https://github.com/kmosoti/HexCore/milestone/1) (target `2026-12-31`) and the [HexCore — M0: Initiate Project](https://github.com/users/kmosoti/projects/11).
5. [Agent Entry Point (`AGENTS.md`)](AGENTS.md) and [Agent-Agnostic Skills (`.agents/`)](.agents/README.md): Compact Zone 1 operating contract paired with progressive-disclosure workspace skills.
6. [Visual Identity (Canonical Port-Gate Hexagon)](assets/logo/README.md): Canonical copper-and-cyan hexagonal port-gate vector marks and archived exploration concepts ([#4](https://github.com/kmosoti/HexCore/issues/4)).

## Repository Layout

- `docs/philosophy.md`: Core engineering and design philosophy.
- `docs/research/`: Upstream research synthesis imported with explicit provenance.
- `docs/architecture/`: Normative Sans-I/O hexagonal specification and milestone delivery sequence.
- `AGENTS.md` and `.agents/`: Compact root agent contract and vendor-neutral progressive-disclosure skills.
- `assets/logo/`: Working SVG marks and preliminary workshop concepts (`concepts/`).
- `.github/`: Issue forms for Epics, architecture tasks, and ADRs, PR boundary checklists, and code ownership.
- `rust-toolchain.toml`: Pinned Rust `1.100.1` toolchain with `rustfmt` and `clippy`.

## Licensing

HexCore is licensed under the [Apache License, Version 2.0](LICENSE).
