# Single-Brain Execution and Orthogonal Model Dialect Architecture

Every workflow loop in HexCore executes strictly inside `hexcore-runtime` over a single authoritative `SessionLedger` (`CoreState`), projected by `hexcore-kernel` and transmitted through `hexcore-ports::model::ModelStreamPort`. CLI binaries and platform transport crates remain thin rings with zero independent state, parallel message lists, or side-door inference methods.

## Structural Root Cause of Split-Brain Divergence

Two independent seams allow split-brain regressions if left unguarded:

1. **Direct CLI-to-Kernel Dependency (`hexcore-cli -> hexcore-kernel`).** When the CLI binary links `hexcore-kernel` directly, multi-turn loops in CLI modules (`crates/hexcore-cli`) call `hexcore_kernel::step` locally while bypassing `hexcore_kernel::context::project_context`, `to_structured_wire_prompt`, and `ModelStreamPort`.
2. **Side-Door Wire Methods on Platform Adapters (`stream_conversation`).** Exposing an unstratified `Vec<ChatMessage>` method on `adapters/llm-openai-compat` lets callers skip `enforce_prefix_immutability`, omit `SessionPrefix` validation, and silently drift between `SessionLedger` events and actual HTTP payloads.

## Enforcement Controls

`xtask arch` enforces two non-negotiable workspace checks on every CI run:

- **Strict Layer 4 CLI Graph:** `hexcore-cli` may depend inward on `hexcore-runtime`, `hexcore-ports`, and outer `adapters/*`, and fails the architecture gate (`rule 4 violation`) if it depends directly on `hexcore-kernel`.
- **Single-Brain Symbol Ban:** `verify_single_brain_invariants` fails the build if `crates/hexcore-cli/src` contains `hexcore_kernel::step` or `stream_conversation`, or if `adapters/llm-openai-compat/src` re-introduces a `stream_conversation` side door outside `ModelStreamPort::stream`.

## Orthogonal `ModelDialect` vs. API Platform Transport

Platform adapters (`adapters/llm-openai-compat`, future Anthropic and Gemini adapters) own TLS, credential boundary injection, capacity retry (`429`/`503`), sticky routing headers (`x-session-affinity`), and pre-send Time-to-First-Token (`ttft_ns`) measurement. Behavior determined by model weights and server-side Jinja chat templates lives orthogonally in pure `#![no_std]` data inside `hexcore-kernel::context::dialect::ModelDialect`:

| Property | Why Platform Transport Cannot Infer It | Empirical Signal |
| :--- | :--- | :--- |
| `user_msg_folds_prior_reasoning` | OpenAI-compatible servers (Fireworks, vLLM) run DeepSeek/Nemotron/Qwen Jinja templates that strip prior `reasoning_content` once a new `user` role enters history, resetting KV prefix caches back to Turn 0. | Turn 9 cache hit collapsed from `86.27%` to `16.73%` (`302,612` uncached tokens wasted across `59/59` sessions) on trailing `User` synthesis notices. |
| `convergence_policy` | Selects between `ToolResultNotice` (injecting synthesis guidance inside the final `Tool` output), `ToolChoiceNone` (`"tool_choice": "none"` while keeping Zone 1 `tools` unchanged), or `ProseUserNotice` (only when safe). | Avoids mid-turn `user` role breaks while enforcing synthesis convergence. |
| `tool_call_prior` | Separates models that natively emit parallel read batches (`NativeParallel`) from `SerialPrior` weights that default to one tool call per turn. | Enables `read_files_batch` guidance specifically for serial-prior weights (`544/572` single-call turns observed under serial prompts). |
| `reasoning_wire_mode` | Governs whether intra-turn traces map to `"reasoning_content"`, `"reasoning"`, `<think>` tags, or opaque signatures (`thought_signature`). | Prevents silent intra-turn reasoning drops across heterogeneous open-weight and proprietary endpoints. |
| `require_sticky_session_affinity` | Directs adapters to send `x-session-affinity` headers keyed by `session_affinity_key` (`run_id`) on serverless GPU clusters. | Stabilizes prefix-cache routing across turns without changing prompt bytes. |

## Verification Criteria

- `[verified by xtask arch]` Attempting to add `hexcore-kernel` to `crates/hexcore-cli/Cargo.toml` or `stream_conversation` triggers a deterministic failure.
- `[verified by unit tests]` `SessionLedger -> project_context -> to_structured_wire_prompt -> ModelStreamPort::stream` preserves intra-turn `reasoning_content`, places Zone 3 steering inside `Tool` outputs when `user_msg_folds_prior_reasoning` is `true`, and measures pre-send HTTP dispatch `ttft_ns`.
