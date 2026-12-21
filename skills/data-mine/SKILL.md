---
name: data/mine
description: How coding tasks are mined from the person's sessions, proved (certified) and sealed, and what to do with the mining report. Read before repairing tasks, when the yield is low, or when tasks_lint reports broken verifiers.
---

# data/mine

A task is only as good as its verifier. Never accept one whose controls did not hold, and never
invent an instruction, a test or an answer. (Commits without a session: `data/history`.)

## What `tasks mine` does, per session

Sessions come from every coding agent on the machine: Claude Code, Codex, Cursor, opencode, Gemini
CLI, Cline, Aider, pi and Copilot (the same readers as `traces import`). OpenTrain's own runs are left
out. A log that records no folder, no test run or no timestamps still counts; the report names what
it lacked.

- `instruction.md`: the prompts the person typed before the agent's first file change, in order and
  verbatim (harness notices left out; agent replies never go in). Later prompts react to the work in
  progress ("no, the bug is in X") and can carry the answer, so they never go in. A task already stored
  keeps the instruction it was mined with: mining again does not rebuild it. task.toml records
  instruction_source "session"; a task from a commit whose session request is linked takes that request as
  its instruction (a follow-up that leans on the chat is not used), else the commit message ("commit").
- Environment: the repo at the last commit before the session. Reference: the first commit after it
  that touches an edited file. The test files changed between them are the verifier; the rest is the
  solution patch.
- Test command: the session's last passing run, cleaned to run from the repo root. Commits (and
  sessions that never ran tests) use the runner the person's own sessions used in that repo or folder
  (`uv run pytest`, `pnpm vitest run`; see `tasks repo_env`), else one inferred from the repo (its venv, uv,
  a venv the box builds from the project's manifests, `npm test`, `go test ./...`, `cargo test`).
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
ran") is `environment`, never a valid failure. The reference runs 3 times; runs that disagree reject the
task as `flaky`.

For pytest the controls also record per-test outcomes (SWE-bench style): fail-to-pass tests (fail with no
change, pass with the reference) and pass-to-pass tests (pass with both). Answers are then graded on those
tests: every fail-to-pass test passes and no pass-to-pass test breaks. Other runners are graded by exit
code (the controls detail says so). When no fail-to-pass test fails on an assertion with no change (the
test file only fails to import a name that does not exist yet), the verifier is `weak`: the task trains
but is never sealed. The controls detail and the summary line give F2P/P2P counts, weak and flaky.

Each repo's environment is made once per repo and lockfile (uv: `uv sync --frozen` with the extras that
hold pytest; node: the lockfile's install), cached, and cloned into every box; what was run is kept in the
task's `meta.json` (`environment`) and the container's Dockerfile runs the same sync. `tasks lint` reruns
the controls on every stored task (environments drift, so lint before trusting an eval) and gives older
tasks their per-test fields.

## Seal

The newest ~30% of each repo's tasks (by when the work happened, never at random) go to the sealed
set the evaluator alone reads. Once sealed, always sealed. Judged tasks (no tests) are training only.
With few sealed tasks the score is a rough read: one task is a large share, so the interval is wide (at 15
tasks, one task moves the score by about 7 points); more tasks narrow it. Never open
sealed tasks; you see only their ids and pass/fail.

## More tasks, and tasks that run anywhere

- `tasks generate` (a repo path, levels "1,2"): short tasks at one commit, kept only when its tests pass
  without the change and fail with it. Level 1: bugs generated in the repo's own functions (instruction: the
  failing tests). Level 2: small real commits undone at HEAD (instruction: the session request or commit
  message, plus the tests that check it). In the default tier pick they train only; `tasks pick` with
  levels "1,2" seals from them.
- `tasks prove` (optional): proves each task again, in its own container when Docker or a cloud
  environment is available, else in a fresh local box. Not needed before training or scoring on this
  machine: mining already certified every task here.

## Read the report

The result groups rejections by repo and reason, each with examples carrying the command that ran and
the end of its output; every rejection is also logged (the result names the file). Read the output before
deciding anything: it says whether the machine or the task is at fault. The biggest group is usually where a
fix recovers the most tasks. `tasks show` on new tasks shows
whether the instruction asks for what the patch does and the test command is sane.

| Reason | Do |
| --- | --- |
| `no instruction` / `no code changed` / `patch empty` | nothing: a chat, or tests only |
| `no repo state` | the folder is gone or not git; `tasks from_history` on the clone instead |
| `no reference` | nothing: uncommitted work cannot be replayed |
| `no test command` | nothing, or note the repo's command for later |
| `environment` | the detail ends with "To fix:" when the piece is known (the extra that declares a missing module, the compose service to start, a sync that failed and its error); run that, or set the runner with `tasks repo_env`; then mine again (these are retried). Never accept |
| `flaky` | nothing: the reference's own runs disagreed |
| `controls failed: noop passes` / `wrong passes` | nothing: the tests do not check the change |
| `controls failed: reference fails` | read the output: a wrong command or a missing service is the environment (fix it as above); never edit the tests |
| `reference patch does not apply` | nothing: the recorded change does not fit its own base (a rebase, binary files) |
| `error` | a miner bug: report it with the session id |

Local runs execute the repo's code as the person; say so if they ask how isolated it is.
