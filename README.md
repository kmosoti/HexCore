<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/hexcore-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo/hexcore-wordmark-light.svg">
    <img alt="HexCore" src="assets/logo/hexcore-wordmark-light.svg" width="480">
  </picture>
</p>

# HexCore

I built a `#![no_std]`, zero-dependency, Kani-checked Rust state machine to negotiate with a text predictor that will happily invent a function called `is_valid()` if you leave it unsupervised for four turns. That sounds slightly ridiculous, and it is, which is half the fun.

HexCore is a Sans-I/O hexagonal neurosymbolic runtime. Every agent run executes as a lease-fenced `WorkItem -> Turn -> Step -> Attempt` inside an append-only event ledger. The neural model proposes guesses and parses messy intent; deterministic Rust owns state transitions, memory, budgets, and proof.

## How the Hexagon Works

`hexcore-kernel` has no clock, no filesystem, no sockets, no randomness, and no `unsafe`. It takes a `CoreInput`, steps through nine phases, and returns `EffectCommand` descriptors for outer adapters to run. Every boundary points inward (`hexcore-runtime -> adapters/* -> hexcore-ports -> hexcore-kernel`), so swapping a cloud API for a local 4B model or an offline protocol fake changes zero kernel code.

<p align="center">
  <img alt="HexCore inward hexagonal layers" src="assets/diagrams/01-hexagonal-layers.svg" width="760">
</p>

Claims stay marked as conjectures until an oracle settles them. Promoting an obligation to `EpistemicStatus::Verified` requires an `OracleWarrantProof`, a zero-sized private token minted only when an unpatched pre-image fails (`exit_code != 0`) and a patched candidate passes (`exit_code == 0`) inside OS confinement. A self-satisfying test cannot mint a warrant.

Observations live on a digest-anchored relational blackboard (`EpistemicBlackboard`) with line-range coverage tracking and bottom-up Datalog derivation. When a file digest changes, derived facts invalidate automatically. Older turns compact around verified facts and covered ranges instead of lossy prose summaries.

<p align="center">
  <img alt="HexCore neurosymbolic grounded transducer loop" src="assets/diagrams/05-neurosymbolic-transducer.svg" width="760">
</p>

## A Turn in the CLI

Everything runs offline first against stateful protocol fakes (`adapters/llm-fake`) before a single live token leaves the machine:

```console
$ cargo run -q -p hexcore-cli -- run --llm-fake --repo hexcore=. --no-fabric "inspect workspace"
[reasoning] Listing workspace files via search_files.
[tool_call #0 id=fake_search_0 name=search_files] {"repo":"hexcore","glob":"*","max_hits":10}
[usage] input=803 cached=0 output=22 reasoning=11 cache_hit_bytes=0 stop=ToolUse

[hexcore llm-fake] echoed prompt: inspect workspace
[usage] input=901 cached=796 output=13 reasoning=0 cache_hit_bytes=3183 stop=EndTurn
```

Notice `cached=796` and `cache_hit_bytes=3183` on turn two: Zone 1 and committed Zone 2 stay byte-identical across turns so prefix caches survive tool dispatch and compaction.

## The Experiment

What happens when a small quantized model on a 4 GiB laptop GPU and a 1M-token cloud model run under the exact same deterministic harness?

In `GROUNDED_TRANSDUCER` mode, the runtime strips tool schemas out of Zone 1, grounds confined file excerpts and symbols up front, and runs the model as a schema-constrained semantic transducer. If a draft cites an unread file, invents a symbol, or leaks tool markup, the runtime hands back a minimal counterexample and asks again under a halving retry budget. Under those constraints, even a 4B local model stops guessing and starts declaring *"not observed"* when evidence is missing.

## Further Reading

- [Philosophy](docs/philosophy.md): Engineering commitments governing units of work, reversible seams, context physics, and epistemic honesty.
- [Sans-I/O Hexagonal Architecture](docs/architecture/01-sans-io-hexagonal-architecture.md): Nine-phase step lifecycle, three-zone context projection, and compile-time proof tokens.
- [Agent Operating Contract](AGENTS.md): Workspace invariants and entry points.
- [Emergence Log](docs/emergence/README.md): Empirical notes from running symbolic constraints against live models.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
