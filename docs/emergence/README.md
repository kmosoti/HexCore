# HexCore Emergence Observation Log

HexCore records empirical interactions between live reasoning models and the Sans-I/O harness in this directory. Each log entry anchors an observation run to an exact `develop` commit SHA, classifies individual claims using HexCore's five-state epistemic vocabulary (`passed`, `failed`, `not_run`, `skipped`, `inconclusive`), and filters model output against source-verified invariants before adopting architectural changes.

## Attribution Model: Base Model Priors vs. Harness Physics

Live sweeps using `accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b` on `develop` commit `6d008a9c` demonstrate an asymmetric division of responsibility between weights and runtime structure. Neither component alone explains the observed outputs.

- **Base model contribution (`nemotron-lightning-3p5-30b-a3b`).** Long reasoning chains (`25,237` reasoning tokens on a single formal-logic prompt, `1,166` to `1,318` reasoning tokens across multi-turn workspace sweeps) supply cross-domain abductive mapping: translating First-Order Logic paradoxes, linear type systems, deontic lattices, and epistemic Gettier failures onto distributed-ledger and capability boundaries. Left ungrounded, the same weights also confabulate unverified Rust implementations (`const fn` over dynamic runtime values, procedural macro attributes, and lock-free compare-exchange loops extrapolated from outline signatures).
- **Harness contribution (`SessionDriver`, `ModelDialect`, `PolicyGate`, and `LinuxConfinedFs`).** HexCore shapes how and whether those priors become grounded software evidence. `SessionDriver` ([session.rs](../../crates/hexcore-runtime/src/session.rs)) stabilizes Zone 1, Zone 2, and Zone 3 KV-cache prefixes across tool turns (`0` -> `36,681` `cache_hit_bytes`), enforces `ModelDialect` `ToolCallPrior::SerialPrior` batching hints toward `read_batch`, binds path citations to confined workspace reads, and interposes deterministic failure gates (`verify_milestone`, compiler `-Werror`, and `PolicyGate`) that reject flawed patches before acceptance.

## Verification Protocol

Every claim extracted from an emergence run must clear three manual gates prior to promotion into `develop` specifications or code changes.

- **Direct source verification.** Every cited module path, symbol, line span, and execution flow must match observed source files read directly rather than `read_outline` extrapolations.
- **Rust and hexagonal legality check.** Proposed tightening vectors must preserve `#![no_std]` plus `alloc` in `hexcore-kernel`, `#![forbid(unsafe_code)]` across inner crates, inward-only hexagonal edges verified by `cargo xtask arch`, and zero procedural macros.
- **Documentation hygiene.** Working observation logs cite `develop` commit SHAs, contain zero host-specific filesystem paths or temporary directories, and pass the repository Kennedy prose lint checks (`KEN001` through `KEN024`).

## Observation Index

| Log Entry | `develop` Commit | Subsystems Audited | Primary Findings | Verification State |
| :--- | :--- | :--- | :--- | :--- |
| [001-theseus-ledger-and-gettier-gate.md](001-theseus-ledger-and-gettier-gate.md) | `6d008a9c` | `.hexcore/` hierarchy, `CompletionProof`, `SessionLedger` | Weak-test Gettier gap (`interval_add`), scope vs. exec visibility gap, Ship of Theseus `EventLedger` bijection | `passed` (logs, C sources, and ledger specs verified) |
| [002-workspace-formal-isomorphism-sweep.md](002-workspace-formal-isomorphism-sweep.md) | `6d008a9c` | `hexcore-kernel`, `hexcore-ports`, `adapters/*`, `hexcore-runtime`, `hexcore-cli` | Multi-ring formal-logic sweeps, audited hallucination failure taxonomy, `--repo` alias blindness trace, and bounded tool roadmap | `passed` (cross-checked against workspace crates) |
| [003-adversarial-game-theory-and-rules-audit.md](003-adversarial-game-theory-and-rules-audit.md) | `7dd93b1c` | `lease.rs`, `verification.rs`, `hierarchy.rs`, `probes.rs`, `arch.rs`, governance docs | Live `bwrap` `Out of Scope:` tmpfs proof, `verify_probe` scope gap, `AuditedOutputProof` port gap, and deontic rules reconciliation | `passed` (cross-checked against manifests and sources) |
