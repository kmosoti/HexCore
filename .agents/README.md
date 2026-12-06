# Agent-Agnostic Workspace Customizations (`.agents/`)

This directory follows HexCore's own **progressive-disclosure** principle: always-on context in [../AGENTS.md](../AGENTS.md) stays compact and immutable to preserve Zone 1 KV-cache budgets, while specialized procedures live in vendor-neutral `SKILL.md` packages loaded only when relevant.

Every file under `.agents/` uses plain Markdown and standard `name` / `description` YAML frontmatter so any coding agent (Pi, Codex CLI, Claude Code, DeepSeek Harness, Antigravity, Cursor, or HexCore itself) can read it without proprietary plugin schemas or `.py`/`.sh` wrapper scripts.

## Available Workspace Skills

- [jj-stack-and-pr](skills/jj-stack-and-pr/SKILL.md): Non-interactive `jj --no-pager` commands, isolated `jj` workspaces for parallel swarm workers with push-and-clean teardown, stacked PRs into `develop`, and `release/* -> main` promotion.
- [fakes-and-verification](skills/fakes-and-verification/SKILL.md): Offline zero-quota verification with stateful `adapters/llm-fake` profiles, negative config/lint/containment probes, and fast/slow `cargo xtask` CI lanes.
- [boundary-review](skills/boundary-review/SKILL.md): Consequence-driven code and architecture review checking hexagonal crate edges, Sans-I/O effect closure, Zone 1/2 prefix byte stability, and Day-Zero anti-patterns.
- [human-architecture-diagrams](skills/human-architecture-diagrams/SKILL.md): Reproducible rules for minimalist, human-readable SVG architecture diagrams with generous whitespace, zero crossing arrows, and honest build/test status indicators.
