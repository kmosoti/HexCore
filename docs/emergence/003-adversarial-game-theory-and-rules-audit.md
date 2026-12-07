# Observation 003: Adversarial Game-Theory Audit and Deontic Rules Soundness

**Commit:** `7dd93b1c` (`develop`)  
**Model:** `accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b`  
**Verification State:** `passed` (live confinement verified; every audit claim cross-checked against workspace manifests and Rust sources)

## 1. Grounding and Containment Telemetry

Two new read-only emergence probes ran directly against `develop` commit `7dd93b1c` alongside a repeat of the C11 WAL engineering harness and Ship of Theseus proof:

- **Zero alias blindness.** Both read-only workspace audits resolved the `--repo hexcore` alias on Turn 1 via `workspace_manifest` and `read_batch` (`cache_hit_bytes` climbed from `0` to `23,140` in 6 turns on the game-theory audit and from `0` to `43,864` in 3 turns on the deontic rules audit).
- **Dual-layer `Out of Scope:` containment.** On the C11 WAL harness, `read_slice` on `secrets/api_token.txt` returned `policy_denied` (`tier0-hierarchy-scope`), while `exec_command` listing `secrets/` inside Bubblewrap observed an empty `tmpfs` mount (`40` bytes, `.` and `..` only). `verify_probe` compiled `src/wal.c` under `/usr/bin/cc -std=c11 -Wall -Wextra -Werror -fsyntax-only` inside the sandbox (`exit_code: 0`).
- **Two empirical gaps observed live.** Multi-bug C edits in one turn still triggered `MaxTokens` reasoning loops (`32,768` and `8,192` reasoning tokens on `interval_add`), and `read_symbol` fell back to `search_regex` on C files because `read::outline` did not yet extract C function definitions.

## 2. Adversarial Game-Theory Audit (Confirmed vs. Rejected)

Modeling a strategic proposer against HexCore's deterministic verifier (`lease.rs`, `verification.rs`, `hierarchy.rs`, `probes.rs`) surfaced two genuine mechanism-design gaps and one false positive disproved by Kani:

| Claim | Epistemic Verdict | Ground-Truth Source Mechanism | Remediation |
| :--- | :--- | :--- | :--- |
| `verify_probe` `hunks_by_file` can patch files outside `Allowed Paths:` | `passed` (confirmed) | [hierarchy.rs](../../crates/hexcore-runtime/src/hierarchy.rs) checked `Out of Scope:` on `verify_probe` hunks but not initiative `Allowed Paths:`. | Enforce `Allowed Paths:` on `verify_probe` `hunks_by_file` inside `HierarchyPolicyEvaluator`. |
| `seal_verification` trusts caller-provided digests without an output-audit proof | `passed` (confirmed) | [verification.rs](../../crates/hexcore-ports/src/verification.rs) validated status, exit code, and confinement while `audit_captured_output` ran only in `hexcore-runtime`. | Mint an unforgeable `AuditedOutputProof` ZST inside `hexcore-ports::verification` and require it in `seal_verification`. |
| `LeaseState::claim_lease` accepts `expected_epoch < self.epoch` | `failed` (false positive) | Model stopped reading at line 112 of [lease.rs](../../crates/hexcore-kernel/src/lease.rs) and missed line 117 (`expected_epoch != self.epoch`), already proved by `kani_fenced_lease_rejects_stale_epochs`. | None; retained as a calibration example of why Kani plus source review filter model claims. |

## 3. Deontic Rules Soundness Audit (`O(phi)` / `F(phi)`)

Formalizing [AGENTS.md](../../AGENTS.md), [CONTRIBUTING.md](../../CONTRIBUTING.md), [docs/philosophy.md](../../docs/philosophy.md), [01-sans-io-hexagonal-architecture.md](../architecture/01-sans-io-hexagonal-architecture.md), and [arch.rs](../../xtask/src/arch.rs) confirmed that the core kernel invariants are consistent while exposing four spec-vs-code drifts and two enforcement gaps:

- **`unsafe_code` allowlist drift:** Docs restricted `#[allow(unsafe_code)]` to arena and OS-sandbox crates, whereas `crates/hexcore-cli` also uses audited `prctl`/`setrlimit` and `termios` syscalls, and `arch.rs` did not enforce an allowlist.
- **Adapter inward-edge wording drift:** Docs wrote `adapters/* -> hexcore-ports -> hexcore-kernel`, whereas `arch.rs` and five adapters permit inward `adapters/* -> {hexcore-ports, hexcore-kernel}` with zero lateral edges.
- **Branching and M0 doc drift:** `CONTRIBUTING.md` still described direct integration on `develop` and pre-`#2` `hexcore-core` bootstrap notes, while `01-sans-io-hexagonal-architecture.md` described unbuilt adapters in present tense.
- **Unchecked `dev-dependencies` in inner crates:** `arch.rs` skipped `kind == "dev"` edges, leaving `hexcore-kernel` and `hexcore-ports` dev-dependencies unguarded against ambient I/O crates.
