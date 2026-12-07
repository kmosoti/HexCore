# Single-Brain Execution and Orthogonal Model Dialect Architecture

Every workflow loop in HexCore executes strictly inside `hexcore-runtime::session::SessionDriver` over a single authoritative `SessionLedger` (`CoreState`), projected by `hexcore-kernel` and routed through the five capability ports in `hexcore-ports::model` and `hexcore-ports::compaction`. The user-facing CLI binary (`hexcore-cli`), offline evaluation runner (`xtask eval`), and platform transport crates remain thin rings with zero independent conversation state, parallel message lists, or side-door inference methods.

## Structural Root Cause of Split-Brain Divergence

Two independent seams allow split-brain regressions if left unguarded:

1. **Direct CLI-to-Kernel Dependency (`hexcore-cli -> hexcore-kernel`).** When the CLI binary links `hexcore-kernel` directly, multi-turn loops in `crates/hexcore-cli` can call `hexcore_kernel::step` locally while bypassing `hexcore_kernel::context::project_context_in`, `to_structured_wire_prompt`, and `SessionDriver`.
2. **Side-Door Wire Methods on Platform Adapters (`stream_conversation`).** Exposing an unstratified `Vec<ChatMessage>` method on `adapters/llm-openai-compat` lets callers skip prefix immutability checks, omit `SessionPrefix` validation, and silently drift between `SessionLedger` events and actual HTTP payloads.

## Enforcement Controls

`xtask arch` enforces two non-negotiable workspace checks on every continuous integration (CI) run:

- **Strict Layer 4 CLI Graph.** `hexcore-cli` may depend inward on `hexcore-runtime`, `hexcore-ports`, and outer `adapters/*`, and fails the architecture gate (`rule 4 violation`) if it depends directly on `hexcore-kernel`. Evaluation harnesses (`suite`, `soak`, and `verify-cohort`) live in `xtask eval` rather than shipping inside the `hexcore` user binary.
- **Single-Brain Symbol Ban.** `verify_single_brain_invariants` fails the build if `crates/hexcore-cli/src` contains `hexcore_kernel::step`, `stream_conversation`, `StratifiedPrompt::flat`, or `port.stream(`, or if `adapters/llm-openai-compat/src` re-introduces a `stream_conversation` side door outside `ModelStreamPort::stream`.

## Orthogonal `ModelDialect` and Five Capability Ports

Platform adapters (`adapters/llm-openai-compat`, `adapters/llm-fake`) own TLS, credential boundary injection, capacity retry (`429`/`503`), sticky routing headers (`x-session-affinity`), and pre-send Time-to-First-Token (`ttft_ns`) measurement. Behavior determined by model weights, serving custody, and server-side Jinja chat templates lives orthogonally in pure `#![no_std]` data inside `hexcore-kernel::context::dialect` (`ModelDescriptor` and `ModelDialect`) and `hexcore-kernel::context::reasoning::SignatureDomain` (`None`, `AnthropicSigned`, `GeminiThought`), keeping wire-protocol names out of `hexcore-kernel`.

| Property | Why Platform Transport Cannot Infer It | Mechanism and Failure Boundary |
| :--- | :--- | :--- |
| `ServingCustody` | Separates `PinnedEngine { non_folding_template }` (local vLLM, llama.cpp, or Ollama engines), `ManagedOpenWeights` (third-party hosted open weights), and `OpaqueVendorApi` (proprietary first-party endpoints). | Prevents local quantized checkpoints on `PinnedEngine` from being misclassified as degraded cloud tool parsers (`!honors_tool_choice_none`). |
| `WeightFidelity` | Separates `ReferencePrecision`, `CompressedOrDistilled` (FP8/NVFP4/W4A16 quantization or speculative distillation), `ToolSpecializedSft`, and `UndisclosedVendorStack`. | Quantization noise and speculative drafts perturb stop-vs-tool boundary logprobs independently of hosting custody. |
| `CapabilityMask` | Bitflags (`DELIBERATION`, `TOOL_PROPOSAL`, `DECISION`, `COMPRESSION`, `EMBEDDING`) describe which capability ports a checkpoint supports. | Allows `ModelRouter` to dispatch streaming, structured decisions, span compaction, and embeddings without trial-and-error HTTP 400 probes. |
| `supports_logit_tool_subset` | Records whether the endpoint enforces `ToolGrammarMode::AllowedSubset` at logit-mask time rather than rewriting Zone 1 tool schemas. | When `false`, adapters never mutate Zone 1 `tools` for `AllowedSubset`, protecting KV cache prefix stability. |
| `user_msg_folds_prior_reasoning` | OpenAI-compatible servers run DeepSeek/Nemotron/Qwen Jinja templates that strip prior `reasoning_content` once a new `user` role enters history. | Orthogonal to `ServingCustody`; governs whether trailing `user` notices break Turn 0 KV prefixes. |
| `convergence_policy` | Selects between `TwoStageEscalation`, `ToolResultNotice`, `ToolChoiceNone`, or `ProseUserNotice` based on prefix folding, instruction hierarchy, and parser compliance. | `TwoStageEscalation` preserves warm KV caches across exploration turns and detaches `tools` on the terminal synthesis turn. |
| `honors_tool_choice_none` & `tool_choice_mutates_prefix` | Records empirically falsifiable parser behavior when `"tool_choice"` switches from `"auto"` to `"none"`. | Prevents token `0` KV invalidation and `VendorToolChoiceIgnored` loops on hosted parsers. |
| `tool_call_prior` | Separates `NativeParallel` checkpoints from `SerialPrior` weights that default to one tool call per turn. | Guides batch-read prompt phrasing only when the model exhibits serial tool-call habits. |

### Stochastic Receipts, Capability Ports, and `SessionDriver`

Every model interaction returns typed telemetry anchored in `StochasticReceipt<T>` (`output`, `usage: TokenBreakdown`, `timing: DispatchTiming`, `cache_hit_bytes`, and `model_fingerprint`) across five capability traits in `hexcore-ports`:

- **`StochasticModelPort` and `DeliberativeStreamPort`.** Stream normalized dual-channel reasoning and visible text deltas ending in `ModelStreamDelta::TurnSealed(StochasticReceipt<StopReason>)`.
- **`StructuredDecisionPort`.** Evaluates constrained `CanonicalJsonSchema` decisions returning `StochasticReceipt<DecisionOutcome>`.
- **`SpanCompressionPort`.** Compresses overflowing ledger spans during Phase 2 `RunSyncCompactionOrRollover` (`CompactionRequest`), with deterministic rollover fallback inside `SessionDriver` when no compressor port is wired.
- **`EmbeddingPort`.** Writes dense vectors directly into caller-allocated `out_slab: &mut [f32]` slices.
- **Object-Safe `Dyn*Port` Views.** Blanket implementations (`DynDeliberativePort`, `DynDecisionPort`, `DynCompressionPort`, `DynEmbeddingPort` with `Err = ModelPortError`) back `ModelRouter<'a>` inside `SessionDriver` while preserving zero-overhead `Err = !` on `DeterministicFakeSeam`.

### Confined Workspace Tools and Cross-Step Spill Custody

`SessionDriver` wires `adapters/workspace` (`WorkspaceTools<LinuxConfinedFs>`) behind `PolicyGate` and `ConfinedFsPort` (`hexcore-ports::containment`) without introducing lateral adapter-to-adapter edges:

- **Per-Step `StepArena` and Cross-Step `SessionSpillStore`.** `StepArena` allocates temporary projection buffers and resets in constant time at step seal, while `SessionSpillStore` (`ArenaHandle`) retains oversized command and read outputs across turns so `arena::slice` pages results within the `<= 1,500`-token inline window.
- **Four Complexity-Bounded Tool Classes.** `read::slice` / `read::batch` / `read::outline` (`u32` newline index plus single-pass lexical spans), `search::literals` / `search::regex` / `search::files` (non-backtracking `S <= 256` Thompson PikeVM and `.gitignore`-pruned `ConfinedFsPort` walks), `patch::validate` / `patch::apply` / `patch::rollback` (pre-image digest verification plus `&ActiveLeaseProof` and `RuntimeGatedProof` atomic swaps), and `exec::command` / `arena::slice` (`OsSandboxPort` confinement with spill handles).

## Custody × Fidelity Matrix and Vendor Post-Training Drift

Open-weights inference endpoints are not fungible mirrors of upstream BF16 weights. Runtime behavior depends on the orthogonal product of serving custody, checkpoint fidelity, and base model family:

$$\text{Endpoint Behavior} = \text{ServingCustody} \times \text{WeightFidelity} \times \text{Base Model Family}$$

Hosted and local stacks diverge across four concrete mechanisms:

1. **Quantization-Aware Training, Distillation, and Speculative Drafts (`WeightFidelity::CompressedOrDistilled`).** Hosts ship FP8, W4A16, and Blackwell NVFP4 checkpoints distilled from BF16 teachers alongside traffic-adapted speculative draft heads. Router tie-breaks in Mixture-of-Experts layers and quantization noise perturb logprobs near stop-vs-tool boundaries.
2. **Function-Calling SFT and Instruction-Hierarchy Post-Training (`WeightFidelity::ToolSpecializedSft`).** Post-training enforces strict trust ordering (`System > User > Assistant > Tool`). Directives injected inside `role: "tool"` JSON (`ToolResultNotice`) inherit untrusted data salience and are ignored under instruction-hierarchy compliance (`1/10` converged in `Arm A`).
3. **Proprietary Grammar Decoders and Tool Parsers (`ServingCustody::ManagedOpenWeights` and `OpaqueVendorApi`).** Cloud servers wrap decoding inside FSM/CFG grammar constraints and custom output parsers. When `"tool_choice"` toggles between `"auto"` and `"none"`, rewritten tool preambles invalidate KV token `0` (`0.00%` Turn 9 cache in `Arm B`) while broken parser shims still emit `tool_calls` (`HarnessInefficiencyClass::VendorToolChoiceIgnored`).
4. **Silent `chat_template.jinja` Forks.** Hosting clusters patch Jinja templates independently of upstream releases, shifting reasoning folding boundaries, tool-trigger calibration, and parallel-call formatting, whereas `PinnedEngine { non_folding_template }` distinguishes controlled local templates from unverified vendor stacks.

### Historical Four-Arm Controlled Comparison (`10` Grounded Audit Tasks, `max_turns=10`)

The measurements below record the observed baseline comparison on Fireworks `nemotron-lightning-3p5-30b-a3b` that established `TwoStageEscalation` as the default convergence policy for endpoints where `honors_tool_choice_none` is false or `tool_choice_mutates_prefix` is true:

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

*Empirical trade-off:* `Arm A` achieved peak caching (`86.28%` on Turn 9) at `$0.000918/item` yet delivered only `1` report (`0` verified citations) because instruction-hierarchy training demoted `Tool` notices. `Arm B` suffered both total cache collapse (`0.00%` Turn 9) and spurious tool calls (`9/10`). `Arm C` preserved warm caching through all exploration turns (`0..8`) and traded one deliberate Turn 9 prefix reset (detaching `tools` plus `User` escalation) for `10/10` complete reports and `37` verified file citations (`$0.001726/item`).

### Historical `N = 50` Read-Manifest Replication (`Arm D`)

This replication tested all `50` tasks (`concurrency=5`, `max_turns=10`) with dialect-gated `fold_sealed_reasoning`, synthetic `ToolCallSettled` closure on non-executing tool paths, and verified `<alias>:<rel_path>` read-manifest injection at Turn 9. `48/50` (`96%`) reached `status=ok`, and `2/50` ended `status=partial` when the endpoint emitted terminal tool calls despite detached `tools`. Zero sessions aborted. Verified and invalid citations reached `197 / 20` (`90.78%` precision) at `$0.090269` total spend (`$0.001805/item`), and FabricO11y accepted `4,070` canonical records.

## Evaluation and Verification Surface (`xtask eval`)

Repository-wide benchmarks, 50-task A/B soak runs, and adversarial verification cohort sweeps live in `xtask/src/eval` rather than the shipping `hexcore` CLI binary:

- **`cargo xtask eval suite [--llm-fake] [--bench-iters <n>]`.** Runs the offline 7-scenario state-machine suite (`S1`–`S7`), and backs `cargo xtask bench [iters]` in optimized `--release` profile.
- **`cargo xtask eval soak`.** Drives `FARM_TASKS` and JSONL manifests concurrently through `hexcore_runtime::SessionDriver` and shared `0600` credential loading without duplicating the `kernel::step` loop.
- **`cargo xtask eval verify-cohort`.** Runs the offline `hexcore-verification` (`floor(log2(b))` Critic, Challenger, and Anti-Mocking Auditor) sweep at zero live LLM spend.
