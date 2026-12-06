## Change Scope

State the architectural change, specification update, or implementation contract in this pull request.

## Time and Space Complexity

- **Time complexity:** State worst-case and amortized bounds over concrete dimensions (for example, events `N`, active handles `H`, payload bytes `B`), or `N/A (documentation-only)`.
- **Space complexity:** State worst-case resident memory, arena/heap allocation multipliers, and eviction or reclamation bounds, or `N/A (documentation-only)`.

## Boundary and Invariant Checks

- [ ] **Hexagonal dependency direction preserved**: Dependencies point inward (`hexcore-cli` / `hexcore-runtime` -> `adapters/*` -> `hexcore-ports` -> `hexcore-kernel`).
- [ ] **Sans-I/O effect closure preserved**: No filesystem, network, clock, randomness, environment, or async runtime calls enter `hexcore-kernel`.
- [ ] **Time and space complexity documented**: Worst-case and amortized time/memory bounds (including allocation and eviction behavior) are stated above.
- [ ] **Minimal, readable, secure-by-construction craft**: Solves the contract with minimal line/abstraction count, straight-line auditable control flow, and Rust `1.100.1` compile-time safety primitives.
- [ ] **Day-Zero anti-patterns rejected**: No upfront full MCP schema dumps, no static-only script safety checks, no secret leakage into sandboxes, no opaque ciphertext local logs, and no shared worktree swarms without anti-mocking verification.
- [ ] **Honest evidence recorded**: Commands executed, exit statuses, and exact scope are documented (mark unchecked items `not_run`, never infer success).

## Verification Output

```text
# Paste exact commands run and observed results here.
```

## Licensing

By submitting this pull request, you agree that your contributions are licensed under the [Apache License, Version 2.0](LICENSE).
