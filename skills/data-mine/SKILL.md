---
name: data/mine
description: How coding tasks are mined from the person's sessions, proved (certified) and sealed, and what to do with the mining report. Read before repairing tasks, when the yield is low, or when tasks_lint reports broken verifiers.
tools: coding
---

# data/mine

A task is only as good as its verifier. Never accept one whose controls did not hold, and never
invent an instruction, a test or an answer. (Commits without a session: `data/history`.)

## What `tasks_mine` does, per session

Sessions come from every coding agent on the machine: Claude Code, Codex, Cursor, opencode, Gemini
CLI, Cline, Aider, pi and Copilot (the same readers as `traces_import`). OpenTrain's own runs are left
out. A log that records no folder, no test run or no timestamps still counts; the report names what
it lacked.

- `instruction.md`: the prompts the person typed before the agent's first file change, in order and
  verbatim (harness notices left out; agent replies never go in). Later prompts react to the work in
  progress ("no, the bug is in X") and can carry the answer, so they never go in. A task stored before
  this rule keeps its old instruction until it is re-mined.
- Environment: the repo at the last commit before the session. Reference: the first commit after it
  that touches an edited file. The test files changed between them are the verifier; the rest is the
  solution patch.
- Test command: the session's last passing run, cleaned to run from the repo root, or inferred
  (pytest, `npm test`, `go test ./...`, `cargo test`).
- `include_repairable=true` also takes sessions whose tests never went green: the miner runs them.
- Re-mining is cheap: a task already stored is kept, not rebuilt.

## Certify: three controls, each in a fresh copy at the base commit

| Control | Answer | Must |
| --- | --- | --- |
| reference | the solution patch | pass |
| noop | no change | fail because tests fail |
| wrong | the reference minus its largest code file (or largest hunk) | fail because tests fail |

If doing nothing passes, the command is narrowed to the changed test files once and certified again.
A run that cannot start (timeout, exit 126/127, a missing module the repo does not provide, "no tests
ran") is `environment`, never a valid failure. `tasks_lint` reruns the controls on every stored task;
environments drift, so lint before trusting an eval.

## Seal

The newest ~30% of each repo's tasks (by when the work happened, never at random) go to the sealed
set the evaluator alone reads. Once sealed, always sealed. Judged tasks (no tests) are training only.
Under ~15 sealed tasks the score is a rough read: mine more before trusting a promotion. Never open
sealed tasks; you see only their ids and pass/fail.

## More tasks, and tasks that run anywhere

- `tasks_generate` (a repo path): bugs generated in the repo's own functions, kept only when its tests
  fail with the bug and pass without it. The instruction is the failing tests, the answer the reverse of
  the bug. Training only: the sealed set stays real work.
- `tasks_prove`: builds each task's container (the repo's toolchain detected, dependencies installed, the
  tests' folder for a monorepo) and proves it there through Harbor. A task that passes on the laptop but
  not in a clean container depended on the laptop; drop it.

## Read the report

Group the skips by reason and fix the biggest group first. Then `task_show` two or three new tasks:
does the instruction ask for what the patch does, and is the test command sane?

| Reason | Do |
| --- | --- |
| `no instruction` / `no code changed` / `patch empty` | nothing: a chat, or tests only |
| `no repo state` | the folder is gone or not git; `tasks_from_history` on the clone instead |
| `no reference` | nothing: uncommitted work cannot be replayed |
| `no test command` | nothing, or note the repo's command for later |
| `environment` | fix the machine (install deps), lint again; never accept |
| `controls failed: noop passes` / `wrong passes` | nothing: the tests do not check the change |
| `controls failed: reference fails` | lint twice; a task that flips is flaky, drop it; never edit the tests |
| `error` | a miner bug: report it with the session id |

Local runs execute the repo's code as the person; say so if they ask how isolated it is.
