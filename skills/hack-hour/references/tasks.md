# The tasks

Read when the first generation result comes in, or when the person asks why a task looks the way it does.

## Levels

The hour uses levels 1 and 2 only. Both start from the repo at HEAD (one environment per repo), give the agent
300 s, and are kept only when the tests the task names pass on clean code three times and fail with the change
(`data/synth.py`, `data/replay.py`):
- **Level 1, a generated bug**: one small edit to a function the tests cover (flip a comparison, drop a line,
  return None ...). The instruction lists the failing tests; about half also show the failure output. About a
  quarter hold two bugs in one file, each caught on its own, so fixing one is not enough. Dropped: a bug that
  fails more than 10 tests (a crash) or fails only at collection or import.
- **Level 2, a small commit undone**: a commit from the last 300 whose code change is at most 3 non-test Python
  files and 60 added lines, reverse-applied at HEAD. The answer is the commit's change. The instruction is their
  own request from the session that made it when one links, else the commit message, then "The tests that
  check it:" with the test names (no error output). Its tests are the test files the commit touched, else the
  ones naming the functions it changed; at least one must fail on an assertion without the change.
- **Level 3, a mined commit**: the repo at the commit's parent. Not used in the hour.

## Languages

Level 1 and 2 tasks come from Python (pytest on the host), and from TypeScript/JavaScript (vitest, jest), Go, Rust
(cargo) and Java (Maven, Gradle), checked inside the task's own Docker image (`data/lang/`). The same bug kinds
apply in every language. A bug that does not compile, or stops the suite from loading, is dropped like a Python
import error. The grader restores the test files, the test configuration and the manifests from the reference, so
an attempt cannot pass by editing them.

## Keep evaluation separate

Use `tasks pick` with levels "1,2" and n 12. The picker favors different files and one task per function, sets aside training tasks that share a file with an evaluation task and excludes previously attempted tasks. Only the evaluator sees the sealed examples. Reuse an existing split without adding or replacing tasks.

## Practice

`run rl` round 1 tries up to 16 verified training tasks 4 times each with the base model. Tasks it solves every time or never teach nothing (the weight is reward less the task's mean); later rounds draw only from the tasks that came out both passed and failed. Each round samples with the newest adapter (on-policy) and makes one update.

What sets difficulty for Qwen3.5-4B (measured on a real Python repo, 4 attempts per task): a returned value replaced with None, or any bug whose failure output is shown, is solved 85-100% of the time; a negated condition, a swapped and/or, or a dropped line with only the test names given, and two bugs in one file, 25-50%. Failures are mostly the 300 s cap, not wrong fixes.

The reference fix must pass and the unchanged task must fail. Exclude weak checks and judge-only answers. A verified test failure after a model timeout is a zero. Infrastructure failures are ungraded. Only fresh Qwen attempts enter the update. If no complete group contains both passes and failures there is no update to train.
