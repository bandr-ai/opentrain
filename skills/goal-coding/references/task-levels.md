# Coding task levels

Read when the first `tasks generate` or `tasks pick` result comes in, or when the person asks why a task looks
the way it does.

## Levels

Tasks at levels 1 and 2 start from the repo at HEAD (one environment per repo), give the agent 300 s, and are kept only
when the tests the task names pass on clean code three times and fail with the change (`data/synth.py`,
`data/replay.py`):
- **Level 1, a generated bug**: one small edit to a function the tests cover (flip a comparison, drop a line,
  return None ...). The instruction lists the failing tests; about half also show the failure output. About a
  quarter hold two bugs in one file, each caught on its own, so fixing one is not enough. Dropped: a bug that
  fails more than 10 tests (a crash) or fails only at collection or import.
- **Level 2, a small commit undone**: a commit from the last 300 whose code change is at most 3 non-test
  files and 60 added lines, reverse-applied at HEAD. The answer is the commit's change. The instruction is their
  own request from the session that made it when one links, else the commit message, then "The tests that
  check it:" with the test names (no error output). Its tests are the test files the commit touched, else the
  ones naming the functions it changed; at least one must fail on an assertion without the change.
- **Level 3, a mined commit**: the repo at the commit's parent.

## Languages

Level 1 and 2 tasks come from Python (pytest on the host), and from TypeScript/JavaScript (vitest, jest), Go, Rust
(cargo) and Java (Maven, Gradle), checked inside the task's own Docker image (`data/lang/`), so a non-Python repo
needs Docker running. The same bug kinds apply in every language. A bug that does not compile, or stops the suite
from loading, is dropped like a Python import error. The grader restores the test files, the test configuration
and the manifests from the reference, so an attempt cannot pass by editing them.

## Keep evaluation separate

`tasks pick` (for example levels "1,2", n 12) favors different files and one task per function, sets aside
training tasks that share a file with an evaluation task and excludes previously attempted tasks. Only the
evaluator sees the sealed tasks. Reuse an existing split without adding or replacing tasks.
