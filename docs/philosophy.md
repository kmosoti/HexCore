# Engineering and Design Philosophy

HexCore is built on eight engineering commitments. Every architectural boundary, crate dependency, test harness, and repository rule derives from these mechanisms rather than framework conventions.

## 1. Discrete Units of Work Over Open-Ended Transcripts

Chat transcripts conflate durable truth, working memory, and ambient credentials inside one unbounded loop. HexCore models execution as `WorkItem -> Turn -> Step -> Attempt`. Each `Step` claims a single-writer lease (`ActiveLeaseProof`), derives a fresh bounded context view from an append-only `SessionEvent` tree, records pre-execution claims so crashes never blindly re-run mutating tools, and parks with zero resident threads whenever human confirmation or child-agent completion is pending.

## 2. Sans-I/O Kernel and Strict Hexagonal Boundaries

Probabilistic model output must never hold ambient authority over clocks, filesystems, sockets, environment variables, randomness, or async executors. `hexcore-kernel` compiles with `#![no_std]` plus `alloc`, `#![forbid(unsafe_code)]`, and zero workspace or external dependencies. All state transitions are synchronous value transformations (`(&mut CoreState, CoreInput) -> Result<StepOutcome, StepError>`) emitting declarative `EffectCommand` values.

Dependencies point strictly inward (`hexcore-cli` / `hexcore-runtime` -> `adapters/*` -> `hexcore-ports` -> `hexcore-kernel`). Workspace lints set `unsafe_code = "deny"` while keeping `#![forbid(unsafe_code)]` on `hexcore-kernel` and `hexcore-ports`, reserving narrowly audited `#[allow(unsafe_code)]` blocks for outer arena and OS-sandbox crates that interface directly with hardware layouts or kernel syscalls.

## 3. Scaffolding Depreciates; Reversible Seams Endure

Foundation models steadily absorb prompt choreography that previously required external harness code, while post-training context layouts continue to shift. Hardcoding planners, compaction heuristics, or multi-agent graphs inside the kernel guarantees churn. HexCore keeps its inner spine unopinionated and isolates replaceable capabilities behind Cordis-style Tripartite Seams (*Service Definition*, *Service Provider*, *Model-Facing Consumer*). Fallible external adapters and infallible in-memory projections share one trait via Rust `1.100.1`'s universal Never type (`!`), and every mounted capability returns a `DropGuard` handle that unwinds in deterministic last-in, first-out (LIFO) order on cancellation or unload.

## 4. Context Physics and Progressive Disclosure

Provider KV-cache hits depend on byte-identical prefixes across turns, whereas raw tool outputs, upfront Model Context Protocol (MCP) schemas, and unbounded historical thinking traces saturate context windows. HexCore enforces Three-Zone Stratified Context Assembly (Immutable Session Prefix, Append-Only Event Surface with Dual-Horizon Reasoning Hygiene, and Post-Cache Volatile Tail after an explicit cache marker) and routes outputs exceeding ~1,500 inline tokens into quota-bounded custom-`Allocator` arenas or session Spill storage.

This repository applies the same physics to its own agent instructions: root [AGENTS.md](../AGENTS.md) stays compact and stable so it never bloats Zone 1 prefixes, while task-specific workflows live under [.agents/skills/](../.agents/skills/) for on-demand loading.

## 5. Realistic Fakes Over Burned LLM Quota

Routine development, deterministic replay, and continuous integration must never depend on live paid model APIs or flaky network calls. HexCore treats stateful, protocol-faithful fakes (`adapters/llm-fake`) as first-class production engineering: simulating chunked Server-Sent Events (SSE) streams, interleaved `reasoning_content` and multi-tool loops, byte-exact Zone 1/Zone 2 prefix-cache assertions, compaction watermarks, and rate-limit or disconnect faults in milliseconds for zero token spend. External and local model adapters (`adapters/llm-external`, `adapters/llm-local`) are verified offline against golden wire fixtures before opt-in live smoke runs.

## 6. Physical Containment Over Prompt Politeness

System-prompt instructions, static abstract-syntax-tree (AST) checks, and interactive confirmation dialogs are not security boundaries; prompt injection, dynamic string concatenation inside loops, and headless runners bypass them. HexCore enforces physical and compile-time containment:

- **Concrete runtime-value gating.** Every direct tool call and inner WebAssembly (WASM) script bridge call evaluates resolved JSON arguments through `Deny > Confirm > Guide > Transform > Proceed` before minting an unforgeable `RuntimeGatedProof` token.
- **Kernel deny-by-default sandboxing.** Subprocesses and external MCP servers run inside OS kernel confinement (Linux Bubblewrap, Landlock, and `seccomp-bpf`; macOS Seatbelt; Windows restricted tokens). Execution fails closed if sandboxing cannot initialize.
- **Split-trust credential custody.** Raw API keys, OAuth tokens, and signing secrets never enter `hexcore-kernel`, the WASM script sandbox, or the OS tool sandbox; the external Supervisor injects real credentials only at the Layer 7 (L7) egress boundary on policy-approved routes.

## 7. Pure-Rust Tooling and Five-State Epistemic Honesty

HexCore is a Rust-first workspace. Repository automation, architecture fitness checks (`cargo xtask arch`), fast-lane checks (`cargo xtask ci`), and slow-lane release verification (`cargo xtask verify`) belong in `xtask` rather than ad-hoc Python or shell scripts (any pre-workspace bootstrap step in CI is strictly temporary until `#2` and `#3` land).

Every architectural claim and verification check reports one of five explicit states (`passed`, `failed`, `not_run`, `skipped`, `inconclusive`) in which `not_run` is never silently promoted to `passed`. Upstream vendor benchmarks remain labeled as unverified external hypotheses until reproduced locally, and code-review findings are judged by concrete failure mechanisms on the reviewed revision rather than superficial style checklists.

## 8. Asymptotic Complexity, Minimal Footprint, and Readable Craft

Agent-authored patches fail in production when they hide quadratic scans, unbounded per-session allocations, or three layers of trait indirection behind green happy-path tests. HexCore enforces four craft constraints on every contribution:

- **Explicit time and space complexity bounds.** Every pull request that adds or modifies data structures, state transitions, projections, arenas, or graph queries must state worst-case and amortized time and space complexity (`O(...)`) in terms of concrete dimensions (for example, event count `N`, active handles `H`, tool calls `K`, payload bytes `B`), including eviction and cloning multipliers.
- **Minimal code and abstraction count.** Solve each contract with the smallest direct surface that preserves boundary invariants. Prefer concrete types, exhaustive `match` transitions, and straight-line control flow over procedural macros, speculative trait hierarchies, or pass-through wrapper structs.
- **Readable, auditable control flow.** A reviewer must be able to trace state ownership, error propagation, and security preconditions line by line without jumping across macro expansions or hidden side channels.
- **Novel, secure-by-construction mechanisms.** Favor algorithmic and Rust `1.100.1` type-level designs (such as `!` seam unification, quota-bounded `Allocator` arenas with `O(1)` step reset, `DropGuard` LIFO rollback, and zero-byte proof tokens) whenever they tighten asymptotic bounds, shrink trusted computing base, or turn runtime security checks into compile-time guarantees.
