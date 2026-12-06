# Contributing to HexCore

HexCore uses colocated Jujutsu (`jj`) over Git, targets Rust `1.100.1` (`rust-toolchain.toml`), and licenses all contributions under the [Apache License, Version 2.0](LICENSE).

## Branching and Release-Candidate Workflow

HexCore protects `main` as an immutable history of verified releases and promotes changes through three tiers:

1. **Feature development (`feature/*` or `fix/*` -> `develop`).** Rapid feature iteration and experimental testing land on `develop`. Force-pushes and branch deletion are blocked on `develop` so history stays intact, while direct pushes without blocking review gates keep iteration fast.
2. **Alpha and Beta pre-releases (`vX.Y.Z-alpha.N`, `vX.Y.Z-beta.N`).** Cut alpha tags from `develop` for rapid experimental snapshots and beta tags from `develop` or `release/vX.Y-*` for milestone soak. Pushing an immutable `v*` tag triggers [release.yml](.github/workflows/release.yml), which runs `cargo xtask preflight-tag`, `cargo xtask verify`, `cargo xtask package` (fat-LTO stripped `hexcore-cli`, host-path leak scan, `SHA256SUMS`, `RELEASE-MANIFEST.json`), SLSA provenance attestation, and publishes a GitHub Pre-release.
3. **Release candidates (`develop` -> `release/vX.Y-rc.N`).** When a milestone or release slice stabilizes, branch `release/vX.Y-rc.N` from `develop`, tag pre-releases as `vX.Y.Z-rc.N`, and run full verification evidence. Release branches require passing `ci` checks and `@kmosoti` code-owner approval.
4. **Formalization (`release/vX.Y-rc.N` -> `main`).** Promote verified release candidates into `main` via pull request requiring linear history, resolved conversations, passing `ci`, and `@kmosoti` approval, then publish an immutable `vX.Y.Z` tag (verified against `origin/main` ancestry).

Use `jj --no-pager` for automated and scriptable commands:

```bash
jj --no-pager status
jj --no-pager new develop -m "scope: concise change description"
jj --no-pager git push --bookmark <feature-bookmark>
```

Keep commits scoped to a single architectural boundary or specification deliverable.

## Architectural Laws

Contributions must preserve two foundational invariants:

1. **Inward dependency direction.** Pure inner crates (`hexcore-kernel`, `hexcore-core` in M0 docs prior to `#2`) have zero I/O dependencies and zero workspace dependencies on ports or adapters. Adapters depend on `hexcore-ports`; only the composition root wires adapters together.
2. **Effect closure in the kernel.** State transitions inside the Sans-I/O kernel accept inputs and return deterministic `EffectCommand` values without touching clocks, filesystems, sockets, environment variables, randomness, or async executors.

## Complexity, Minimalism, and Code Craft

Every pull request (human or agentic) must include a `## Time and Space Complexity` analysis (enforced by CI on pull requests):

- **Time and space complexity.** State worst-case and amortized time and memory bounds in terms of concrete input dimensions (for example, events `N`, payload bytes `B`, active handles `H`), including allocation, cloning, and eviction behavior. Documentation-only changes must explicitly record `N/A (documentation-only)`.
- **Minimal, readable footprint.** Keep line and type counts small. Prefer direct Rust `1.100.1` primitives (`!`, `Allocator`, `DropGuard`, ZST proof tokens), explicit data layouts, and straight-line control flow over macros, speculative abstractions, or deep wrapper stacks.
- **Novel, secure-by-construction solutions.** Pursue stronger algorithms and compile-time safety proofs where they reduce asymptotic cost, shrink attack surface, or eliminate runtime error states while remaining easy to read and audit line by line.

## Documentation and Evidence Standards

- Write technical documentation in direct, mechanism-first prose: define explicit contracts, invariants, state ownership, and failure conditions rather than high-level labels.
- Distinguish observed vendor claims from locally verified HexCore measurements.
- Report verification honestly using explicit states (`passed`, `failed`, `not_run`, `skipped`, `inconclusive`). Never report an unrun check as passing.

## Licensing

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in HexCore is licensed under the Apache License, Version 2.0, without additional terms or conditions.
