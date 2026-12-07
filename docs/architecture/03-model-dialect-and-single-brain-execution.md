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

Platform adapters (`adapters/llm-openai-compat`, future Anthropic and Gemini adapters) own TLS, credential boundary injection, capacity retry (`429`/`503`), sticky routing headers (`x-session-affinity`), and pre-send Time-to-First-Token (`ttft_ns`) measurement. Behavior determined by model weights, vendor serving stacks, and server-side Jinja chat templates lives orthogonally in pure `#![no_std]` data inside `hexcore-kernel::context::dialect::ModelDialect`, resolved across both vendor context and model identifier via `ModelDialect::resolve(provider, model_id)`.

| Property | Why Platform Transport Cannot Infer It | Empirical Signal |
| :--- | :--- | :--- |
| `vendor_tuning` | Separates `CanonicalWeights` (unmodified local checkpoints or first-party endpoints) from `QuantizedOrDistilled` (FP8/NVFP4/W4A16 Quantization-Aware Distillation or speculative checkpoints), `FunctionPostTrained` SFT models, and `UnknownVendorStack` hosts. | Fireworks `nemotron-lightning-3p5-30b-a3b` ignores `"tool_choice": "none"` (`9/10` sessions) and mutates KV token `0` when `"tool_choice"` changes. |
| `user_msg_folds_prior_reasoning` | OpenAI-compatible servers (Fireworks, vLLM) run DeepSeek/Nemotron/Qwen Jinja templates that strip prior `reasoning_content` once a new `user` role enters history, resetting KV prefix caches back to Turn 0. | Turn 9 cache hit collapsed from `86.27%` to `16.73%` (`302,612` uncached tokens wasted across `59/59` sessions) on trailing `User` synthesis notices. |
| `convergence_policy` | Selects between `TwoStageEscalation`, `ToolResultNotice`, `ToolChoiceNone`, or `ProseUserNotice` based on prefix folding, instruction hierarchy, and vendor tool-parser compliance. | `TwoStageEscalation` raised 10-item completion from `1/10` (`Arm A`/`Arm B`) and `5/10` (`Baseline`) to `10/10` (`37` verified citations). |
| `honors_tool_choice_none` & `tool_choice_mutates_prefix` | Records empirically falsifiable vendor parser behavior: switching `"tool_choice"` to `"none"` both invalidates token `0` in tool preambles and fails to suppress grammar decoders on certain hosted endpoints. | `Arm B` suffered `0.00%` Turn 9 cache (`56,060` wasted tokens) while emitting Turn 9 tool calls on `9/10` tasks (`VendorToolChoiceIgnored`). |
| `supports_toolless_synthesis_turn` | Indicates whether detaching `tools` on a terminal escalation turn cleanly suppresses upstream grammar decoders without causing HTTP `400` validation rejections against prior `role: "tool"` turns. | Detaching `tools` plus terminal `User` escalation eliminated `9/9` spurious Turn 9 tool calls (`0` calls emitted on Turn 9 across `10/10` sessions). |
| `tool_call_prior` | Separates models that natively emit parallel read batches (`NativeParallel`) from `SerialPrior` weights that default to one tool call per turn. | Enables `read_files_batch` guidance specifically for serial-prior weights (`544/572` single-call turns observed under serial prompts). |
| `reasoning_wire_mode` | Governs whether intra-turn traces map to `"reasoning_content"`, `"reasoning"`, `<think>` tags, or opaque signatures (`thought_signature`). | Prevents silent intra-turn reasoning drops across heterogeneous open-weight and proprietary endpoints. |
| `require_sticky_session_affinity` | Directs adapters to send `x-session-affinity` headers keyed by `session_affinity_key` (`run_id`) on serverless GPU clusters. | Stabilizes prefix-cache routing across turns without changing prompt bytes. |

## Three-Factor Serving Contract and Vendor Post-Training Drift

Open-weights inference endpoints are not fungible mirrors of HuggingFace BF16 weights. Runtime behavior depends on a three-factor cross product:

$$\text{Endpoint Behavior} = \text{Wire Transport} \times \text{Base Model Family} \times \text{Vendor Serving Profile}$$

Open-weights providers alter open checkpoints and serving paths across four mechanisms:

1. **Quantization-Aware Training, Distillation, and Speculative Drafts (`VendorTuningClass::QuantizedOrDistilled`).** Hosts ship FP8, W4A16, and Blackwell NVFP4 checkpoints distilled from BF16 teachers alongside traffic-adapted speculative draft heads (`FireOptimizer`, `Together Turbo`, Multi-Token Prediction). Router tie-breaks in Mixture-of-Experts layers and quantization noise perturb logprobs near stop-vs-tool boundaries.
2. **Function-Calling SFT and Instruction-Hierarchy Post-Training (`VendorTuningClass::FunctionPostTrained`).** Post-training enforces strict trust ordering (`System > User > Assistant > Tool`). Directives injected inside `role: "tool"` JSON (`ToolResultNotice`) inherit untrusted data salience and are ignored under instruction-hierarchy compliance (`1/10` converged in `Arm A`).
3. **Proprietary Grammar Decoders and Tool Parsers.** Cloud servers wrap decoding inside FSM/CFG grammar constraints and custom output parsers. When `"tool_choice"` toggles between `"auto"` and `"none"`, rewritten tool preambles invalidate KV token `0` (`0.00%` Turn 9 cache in `Arm B`) while broken parser shims still emit `tool_calls` (`HarnessInefficiencyClass::VendorToolChoiceIgnored`).
4. **Silent `chat_template.jinja` Forks.** Hosting clusters patch Jinja templates independently of upstream releases, shifting reasoning folding boundaries, tool-trigger calibration (`Kimi-Vendor-Verifier` trigger similarity), and parallel-call formatting.

Because a bare HuggingFace model name cannot distinguish unmodified local weights (`CanonicalWeights`) from hosted QAD or custom-parser stacks (`QuantizedOrDistilled`, `UnknownVendorStack`), `ModelDialect::resolve` takes both provider context and model identifier. When an endpoint fails `"tool_choice": "none"` (`!honors_tool_choice_none`) or mutates token `0` (`tool_choice_mutates_prefix`), `ConvergencePolicy::TwoStageEscalation` keeps Zone 1 `tools` and `ToolChoiceMode::Auto` untouched across turns `0 .. max_turns - 2` with factual `turn_budget` JSON counters, then detaches `tools` alongside one authoritative `User` synthesis notice on the terminal turn.

### Four-Arm Controlled Comparison (`10` Grounded Audit Tasks, `max_turns=10`)

| Metric | Baseline (`ProseUserNotice`) | Arm A (`ToolResultNotice`) | Arm B (`ToolChoiceNone`) | Arm C (`TwoStageEscalation`) |
| :--- | :--- | :--- | :--- | :--- |
| Completed (`status=ok`) | `5/10` | `1/10` | `1/10` | `10/10` |
| Overall KV Cache Hit | `67.30%` | `79.11%` | `70.04%` | `62.86%` |
| Turn 9 KV Cache Hit | `12.55%` | `86.28%` | `0.00%` | `0.00%` |
| Prefix Cache Break Turns | `9` | `0` | `11` | `10` |
| Verified / Invalid Citations | `22 / 1` | `0 / 1` | `0 / 3` | `37 / 5` |
| Total Output / Reasoning Tokens | `21,862 / 5,647` | `10,709 / 2,787` | `11,003 / 3,245` | `35,338 / 11,313` |
| Batch Tool Reads (`read_files_batch`) | `0` | `4` | `7` | `14` |
| Total Cost (`USD`) | `\$0.012709` | `\$0.009181` | `\$0.010873` | `\$0.017260` |

*Empirical trade-off:* `Arm A` achieved peak caching (`86.28%` on Turn 9) at `$0.000918/item` yet delivered only `1` report (`0` verified citations) because instruction-hierarchy training demoted `Tool` notices. `Arm B` suffered both total cache collapse (`0.00%` Turn 9) and spurious tool calls (`9/10`). `Arm C` preserved warm caching through all exploration turns (`0..8`) and traded one deliberate Turn 9 prefix reset (detaching `tools` + `User` escalation) for `10/10` complete reports and `37` verified file citations (`$0.001726/item`).

### Dialect-Gated Reasoning Closure and `N = 50` Read-Manifest Replication (`Arm D`)

Three hardening updates closed kernel-to-wire edge cases after the four-arm probe:

- **Dialect-Gated Sealed Reasoning:** `ProjectionConfig::fold_sealed_reasoning` derives from `ModelDialect::user_msg_folds_prior_reasoning`, preventing premature Zone 2 byte mutation on endpoints whose Jinja templates retain prior reasoning traces.
- **Synthetic `ToolCallSettled` Closure:** `InterventionVerdict::Deny`, `Guide`, sibling `Steer` cancellation, and rejected park resumes emit synthetic error settlements into `SessionLedger`, eliminating orphaned `ToolCallProposed` upstream HTTP `400` failures while scoping adapter prefix immutability checks by `(session, compaction_epoch, active_turn_id, sealed_zone2_bytes_len)`.
- **Verified Read-Set Citation Manifest (`Arm D`, `50` Tasks):** Injecting the sorted `<alias>:<rel_path>` read manifest into the Turn 9 synthesis notice raised matched `10`-item verified citations from `37 / 5` (`88.10%` precision) in `Arm C` to `45 / 5` (`90.00%` precision). Across all `50` tasks (`concurrency=5`, `max_turns=10`), `48/50` (`96%`) reached `status=ok`, `2/50` ended `status=partial` when the endpoint emitted terminal tool calls despite detached `tools`, `0` sessions aborted, total verified/invalid citations reached `197 / 20` (`90.78%` precision), total spend closed at `$0.090269` (`$0.001805/item`), and FabricO11y accepted `4,070` canonical records (`50/50` `spindle_error=null`, `80,839` cumulative records).

## Verification Criteria

- `[verified by xtask arch]` Attempting to add `hexcore-kernel` to `crates/hexcore-cli/Cargo.toml` or `stream_conversation` triggers a deterministic failure.
- `[verified by unit tests]` `ModelDialect::resolve` separates `(provider, model_id)` vendor profiles (`CanonicalWeights`, `QuantizedOrDistilled`, `FunctionPostTrained`, `UnknownVendorStack`), `classify_turn_inefficiencies` emits `VendorToolChoiceIgnored` when `tool_choice_none_requested` is violated, `TwoStageEscalation` detaches `tools` on the terminal turn while preserving mid-episode KV prefixes, `project_context_in` respects `fold_sealed_reasoning`, non-executing tool paths emit synthetic `ToolCallSettled` records without HTTP `400` orphans, and `ModelStreamPort::stream` preserves intra-turn `reasoning_content` and pre-send `ttft_ns`.
- `[verified by empirical A/B runs]` `10`-task controlled comparison across `Baseline`, `Arm A`, `Arm B`, and `Arm C` established `10/10` convergence and `37/5` citation accuracy under `TwoStageEscalation`, and the `50`-task `Arm D` read-manifest replication achieved `48/50` `status=ok`, `197/20` citations (`90.78%` precision), and `0` aborts at `$0.090269` total spend.
