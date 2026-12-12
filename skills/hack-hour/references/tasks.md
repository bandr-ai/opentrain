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

## Keep evaluation separate

Use `tasks pick` with levels "1,2" and n 4. The picker favors different files and one task per function, sets aside training tasks that share a file with an evaluation task and excludes previously attempted tasks. Only the evaluator sees the sealed examples. Reuse an existing split without adding or replacing tasks.

## Practice

Start with up to two verified training tasks, each attempted twice. The sampler estimates difficulty from failure hints, bug count and commit size. It prefers session-linked requests among otherwise equivalent candidates. A clean sweep shifts the next choice harder, two failures shift it easier and mixed results keep it nearby. If two tasks with the same estimated difficulty have opposite unanimous verdicts, spend the remaining four attempts on those tasks and keep all four attempts per task. Stop after eight attempts at most. Never adjust evaluation difficulty from scores.

The reference fix must pass and the unchanged task must fail. Exclude weak checks and judge-only answers. A verified test failure after a model timeout is a zero. Infrastructure failures are ungraded. Only these fresh Qwen attempts can enter this chat's update. If no complete group contains both passes and failures there is no update to train.
