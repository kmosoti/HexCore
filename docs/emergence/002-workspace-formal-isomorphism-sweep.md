# E-002: Multi-Ring Formal Isomorphism Sweep and Tool-Surface Audit

Against `develop` commit `6d008a9c`, we executed two read-only `hexcore run` workspace sweeps (`max_turns=14`, `budget_usd=0.75`, `nemotron-lightning-3p5-30b-a3b`) plus an earlier unguided 4-subsystem philosophy probe, then checked every emitted line citation and Rust proposal against source files.

## Telemetry and Epistemic Audit Ledger

| Probe Scope | Turns Used | Final `cache_hit_bytes` | Observed Reasoning / Output Tokens | Source Verification Verdict |
| :--- | :--- | :--- | :--- | :--- |
| Initial `--repo` discovery failure (`--repo` alias omitted in prompt) | `8` (aborted `EndTurn`) | `7,790` | `257` final visible (`1,089` cumulative output) | `passed` (exposed Zone 1 `--repo` alias blindness bug) |
| 4-port formal sweep (`compaction`, `verification`, `dialect`, `model`) | Multi-turn (`read_batch`) | `22,276` | `295` final reasoning / `2,969` final output | `mixed` (`4` valid paradox mappings; `3` invalid Rust proposals rejected) |
| Inner-ring sweep (`hexcore-kernel` and `hexcore-ports`) | `7` (`read_batch` + `search_files`) | `33,181` | `1,166` final reasoning / `4,195` final output | `mixed` (accurate `step`/`lease`/`reasoning` citations; `3` code-reading drifts filtered) |
| Outer-ring & tool self-audit (`adapters/*`, `hexcore-runtime`, `hexcore-cli`) | `9` (`read_batch`, `read_outline`, `read_slice`) | `36,681` | `1,318` final reasoning / `3,731` final output | `mixed` (accurate `StepArena`/`LinuxOsSandbox` links; `3` outline-extrapolation drifts rejected) |

## Verified vs. Falsified Model Outputs (Harness Diagnostics)

Explicitly auditing model output against actual Rust sources isolates where inductive reasoning succeeds versus where unverified generation hallucinates contracts.

- **Verified structural mechanisms (`passed`).** `ActiveLeaseProof` ([lease.rs](../../crates/hexcore-kernel/src/lease.rs)) instantiates affine single-writer ownership paired with `DropGuard` rollback; `SessionPrefix` ([zones.rs](../../crates/hexcore-kernel/src/context/zones.rs)) enforces prefix-monotonic stability for cache reuse; `PortableThinking` and `SignatureDomain` ([reasoning.rs](../../crates/hexcore-kernel/src/context/reasoning.rs)) partition open vs. sealed reasoning horizons; `PolicyGate` ([intervention.rs](../../crates/hexcore-ports/src/intervention.rs)) implements a five-level deterministic deontic lattice (`Deny > Confirm > Guide > Transform > Proceed`) with post-`Transform` Tier 0 re-evaluation; `StepArena` and `ArenaHandle` ([arena/src/lib.rs](../../adapters/arena/src/lib.rs)) enforce borrow-checked per-step region lifetimes decoupled from cross-step `SessionSpillStore` handles; `LinuxConfinedFs` ([confined_fs.rs](../../adapters/sandbox/src/confined_fs.rs)) eliminates lookup TOCTOU windows via `openat2(RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS)`.
- **Rejected model confabulations (`failed`, filtered out).** Because the inner sweep used coarse slices and the outer sweep relied heavily on `read_outline` (signatures without function bodies), `nemotron-lightning-3p5-30b-a3b` fabricated non-existent details: proposing `const fn` post-conditions on dynamic runtime strings and a `#[schema_obligation]` procedural macro, claiming `CompactionNode` was zero-sized, asserting `SessionPrefix` hashes drift under post-seal rule mutation when clamping precedes hashing in `SessionPrefix::new`, claiming `project_reasoning` errors on folded redacted blocks when `!turn_is_open && fold_sealed_reasoning` returns early, extrapolating lock-free `compare_exchange` arena cursor bumps inside `exec_patch_apply` instead of SHA-256 `PreImageDigest` verification plus `renameat2`, and describing `pricing.rs` ([pricing.rs](../../crates/hexcore-runtime/src/pricing.rs)) as `Cell<usize>`-backed and user-confirmed rather than `AtomicU64::compare_exchange_weak` pessimistic reservation.

## Observation E-002A: Root Cause of `--repo` Alias Blindness

When invoked without explicitly naming `--repo` aliases in the user prompt, `hexcore run` burned 7 turns failing `read_batch` lookups on `"hexcore"`, `"workspace"`, and crate paths. Inspecting the runtime path exposes three interacting mechanisms across two crates.

- **Prompt demands an unlisted `<alias>` token.** `WORKSPACE_SYSTEM_PROMPT` in [main.rs](../../crates/hexcore-cli/src/main.rs) (`#L39-L42`) instructs the model to cite `<alias>:<relative_path>` strings, yet Zone 1 receives zero mounted repository aliases unless supplied dynamically by callers.
- **Schemas omit single-repo omission semantics.** `workspace_tool_specs` in [workspace_tools.rs](../../crates/hexcore-runtime/src/workspace_tools.rs) (`#L75-L171`) lists `repo` as an optional string field across tool schemas without documenting that omitting `repo` auto-resolves when `repos.len() == 1`.
- **Policy denial hides valid candidates.** `WorkspacePolicyEvaluator::check_repo_and_paths` in [workspace_tools.rs](../../crates/hexcore-runtime/src/workspace_tools.rs) (`#L206-L222`) accepts `repo: None` for single-repo sessions (`allowed_repos.len() == 1`), but rejects unknown `Some(repo)` strings with `"unregistered --repo alias ..."` while omitting `self.allowed_repos` from the error message. When multiple aliases exist or a model guesses a name to obey `<alias>`, recovery degrades into blind trial and error.

## Prioritized Tool Surface and Tightening Vectors

The combined sweeps motivate two classes of bounded-complexity runtime additions that preserve Zone 1 byte budgets and Sans-I/O separation.

### Standard Workspace and Confinement Tools

- **Inject mounted aliases deterministically (`O(R)` Zone 1 bytes).** Append mounted alias keys (not host paths) to `SessionPrefix` posture context and list `self.allowed_repos` inside `WorkspacePolicyEvaluator` deny messages, turning blind alias guessing into `O(1)` resolution.
- **Read-only `workspace_manifest` tool (`O(R + M)`).** Return registered `--repo` aliases, `.hexcore/` active initiative bounds (`Out of Scope:` and `Allowed Paths:`), and milestone states in `< 2 KiB` structured JSON so sessions never infer tool scope empirically.
- **Body-enforced `read_outline` pairing or `read_symbol` (`O(B_file)`).** Add cross-file symbol body extraction (`read_symbol`) returning exact implementation spans bounded by `DEFAULT_SLICE_MAX_BYTES` (`16 KiB`), reducing `read_outline`-only hallucination failures observed in Sweep 2.
- **Subprocess `Out of Scope` masking (`LinuxOsSandbox`).** Pass `Out of Scope:` prefixes into `bwrap` tmpfs over-mounts inside [adapters/sandbox/src/lib.rs](../../adapters/sandbox/src/lib.rs) so shell subprocesses observe the identical confinement boundary as `LinuxConfinedFs`.

### Emergence-Amplifying Formal and Verification Tools

- **Ephemeral `compile_probe` (`O(B_patch + T_check)`).** Before promoting model-proposed Rust tightening suggestions or edits, validate candidate in-memory `patch_validate` hunks inside a temporary `jj` or copy-on-write sandbox via confined `cargo check --message-format=short` without mutating tracked working copies, eliminating `const fn` and missing-trait hallucinations prior to end-turn summaries.
- **Wired `ModelRouter.decider` (`DynDecisionPort` + `CanonicalJsonSchema`).** Connect the optional `decider` slot already declared on `ModelRouter` in [session.rs](../../crates/hexcore-runtime/src/session.rs) (`#L60-L65`) to run adversarial premise-contradiction checks and verify cited `<alias>:<rel_path>` evidence against `verified_read_paths` before closing high-reasoning sessions.
- **Sensitivity probes for `CompletionProof`.** Pair deterministic subprocess runs in [hierarchy.rs](../../crates/hexcore-runtime/src/hierarchy.rs) with seeded negative or boundary test vectors so `seal_verification` rejects Gettier-passing weak test suites.
