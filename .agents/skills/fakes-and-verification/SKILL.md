---
name: fakes-and-verification
description: Verify HexCore behavior offline with zero live LLM spend using stateful protocol fakes (adapters/llm-fake), negative compiler/config/sandbox probes, and five-state xtask evidence receipts. Use when writing tests, implementing adapters, or validating changes locally and in CI.
---

# Zero-Quota Fakes & Adversarial Verification

## 1. Zero Live LLM Quota in Tests and CI
- Never couple unit, integration, or CI tests (`cargo xtask ci` / `cargo xtask verify`) to live paid LLM endpoints.
- Exercise the 9-phase `hexcore-kernel` step loop against stateful `adapters/llm-fake` profiles covering chunked SSE delivery, interleaved `reasoning_content` + multi-tool calls, byte-exact Zone 1/Zone 2 prefix-cache hit assertions, 80–85% / 90% compaction watermarks, and `429` / mid-stream disconnect / malformed-JSON faults.
- Validate `adapters/llm-local` (`mistral.rs`, `llama.cpp`, `vLLM`) and `adapters/llm-external` (OpenAI, Anthropic, Gemini, DeepSeek) offline against golden wire-serialization and SSE-parser fixtures.

## 2. Negative Invariant Probing
Green happy-path tests are insufficient; prove guardrails actually fire in an isolated scratch directory:
1. **Effect-closure & `#![no_std]` probe:** Confirm `hexcore-kernel` compiles for `wasm32-unknown-unknown` and that a seeded negative fixture calling disallowed I/O (`std::fs`, `std::net`, `std::time::Instant`) fails compilation.
2. **Config-key probe:** Inject invalid values into `.cargo/config.toml` or manifest settings in scratch to verify Cargo/tooling parses and rejects them rather than ignoring decorative keys.
3. **Lint blast-radius probe:** Confirm `[workspace.lints.rust] unsafe_code = "deny"` allows an audited `#[allow(unsafe_code)]` in an outer sandbox/arena crate while crate-level `#![forbid(unsafe_code)]` rejects it in `hexcore-kernel` and `hexcore-ports`.
4. **Runtime-value gate probe:** Construct file paths or URLs dynamically inside a WASM script loop and verify host-bridge evaluation blocks unauthorized values before minting `RuntimeGatedProof`.

## 3. Five-State Evidence Reporting
- Record exact commands executed and report every check as `passed`, `failed`, `not_run`, `skipped`, or `inconclusive`.
- Never infer `passed` for a check that was `not_run`.
