---
name: boundary-review
description: Audit pull requests, commit stacks, and architecture proposals against HexCore's hexagonal dependency laws, Sans-I/O effect closure, context-prefix physics, split-trust containment, and Kennedy prose standards. Use when reviewing PRs, ADRs, or multi-crate changes.
---

# Hexagonal Boundary & Security Review

Judge changes by concrete failure mechanisms on the reviewed revision rather than superficial style badges.

## 1. Crate Graph & Sans-I/O Audit
- Verify `cargo metadata --format-version 1` obeys all five edge laws: `hexcore-kernel` has zero workspace deps; `hexcore-ports` depends only on `hexcore-kernel`; `adapters/*` depend only inward with zero sibling adapter edges; nothing depends on `hexcore-runtime` or `hexcore-cli`; nothing depends on `xtask`.
- Verify zero provider wire types, HTTP clients, async executors, clocks, or OS handles cross `hexcore-ports` or `hexcore-kernel`.
- Verify zero new `.py` or `.sh` scripts were added to the repository.

## 2. Context Physics & Reasoning Hygiene Audit
- Confirm Zone 1 (Immutable Session Prefix) and committed Zone 2 bytes never mutate or reorder mid-session (preserving KV-cache hits), and volatile per-step state lands strictly in Zone 3 after the cache marker.
- Confirm external MCP integrations expose only compact namespace digests in Zone 1 (no upfront full-schema dumps).
- Confirm intra-turn `reasoning_content` passes back verbatim across active tool loops and folds out of cross-turn prompts once the turn seals, while local logs remain plaintext without secrets.

## 3. Zero-Trust Containment Audit
- Reject any design treating static AST inspection or human approval prompts as a substitute for runtime-value gating (`RuntimeGatedProof`) or OS kernel sandboxing.
- Confirm raw API keys, OAuth tokens, and signing credentials stay strictly outside `hexcore-kernel`, WASM script sandboxes, and OS tool sandboxes (substituted only at the Supervisor's L7 egress proxy).
- Confirm interrupted mutating tools cannot blindly re-execute on crash recovery and stale workers lacking `ActiveLeaseProof` cannot append to transcripts.

## 4. Asymptotic Complexity, Minimalism & Craft Audit
- Reject any PR missing an explicit `## Time and Space Complexity` section naming worst-case and amortized time/memory bounds (`O(...)` over concrete dimensions such as events `N`, handles `H`, bytes `B`), or hiding `O(N^2)` scans / unbounded cloning behind nominal caps.
- Challenge unnecessary line count, pass-through wrappers, procedural macros, or speculative trait indirection when straight-line control flow and Rust `1.100.1` stdlib primitives (`!`, `Allocator`, `DropGuard`, ZST proof tokens) solve the contract directly.
- Reward novel algorithmic or compile-time security designs that tighten asymptotic bounds or shrink the trusted computing base without sacrificing line-by-line readability.

## 5. Prose & Provenance Check
- Verify modified documentation states concrete mechanisms, invariants, and failure conditions without empty evaluators, and tags claims honestly (`[confirmed by probe]`, `[verified in source]`, `[inferred / unverified]`).
- Run `cargo run --manifest-path xtask/Cargo.toml --locked -- ci` (or `cargo xtask ci` once the root workspace lands) to verify automated governance checks.
