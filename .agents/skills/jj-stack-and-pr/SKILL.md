---
name: jj-stack-and-pr
description: Manage colocated Jujutsu (jj) commits, isolated parallel worker workspaces with push-and-clean teardown, stacked pull requests targeting develop, and release-candidate promotion into main. Use when branching, stacking PRs, running parallel agents, or landing changes in HexCore.
---

# Jujutsu Stack, Swarm, and PR Workflow

## 1. Non-Interactive `jj` Discipline
- Always pass `--no-pager` (`jj --no-pager status`, `jj --no-pager log -r 'all()' --limit 10`) so non-interactive terminals never block on a pager.
- Keep `origin` on SSH (`git@github.com:<owner>/<repo>.git`) when pushing `.github/workflows/*.yml`.

## 2. Feature & Stacked PRs Into `develop`
1. Start from `develop`: `jj --no-pager git fetch && jj --no-pager new develop@origin -m "scope: concise mechanism summary"`.
2. For stacked work, create one bookmark per issue layer (`feat/issue-2` -> `feat/issue-3`), targeting PR #1 at `develop` and PR #2 at `feat/issue-2`.
3. Push and enable auto-squash on `develop` PRs:
   ```bash
   jj --no-pager bookmark set feat/issue-<N> -r @-
   jj --no-pager git push --bookmark feat/issue-<N>
   gh pr create --base develop --head feat/issue-<N> --title "..." --body "..."
   gh pr merge --auto --squash --delete-branch
   ```
4. When the bottom PR squash-merges into `develop`, GitHub retargets the child PR to `develop`; restack cleanly with `jj --no-pager git fetch && jj --no-pager rebase -s <child-rev> -d develop@origin && jj --no-pager git push --tracked`.

## 3. Parallel Swarm Workspaces (Push-and-Clean)
- Never use `git worktree` directly on a colocated `jj` checkout.
- Create one isolated `jj` workspace per concurrent writer with disjoint file ownership:
  ```bash
  jj --no-pager workspace add <scratch-dir>/hexcore-ws-<issue> -r develop@origin
  ```
- As soon as the worker's bookmark is pushed and its PR is opened, run `jj --no-pager workspace forget hexcore-ws-<issue>` and delete `<scratch-dir>/hexcore-ws-<issue>` so zero local branch or directory residue remains.

## 4. Release Formalization (`develop` -> `release/vX.Y-rc.N` -> `main`)
- Squash-merge `feat/* -> develop`, but **rebase-merge** `release/vX.Y-rc.N -> main` after `@kmosoti` CODEOWNER approval so `main` stays linear and shares commit ancestry with `develop` without requiring force-pushes.
