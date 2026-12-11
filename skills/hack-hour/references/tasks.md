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
- **Level 3, a mined commit** (the rest of this file): the repo at the commit's parent. Not used in the hour.

The eval (`tasks pick` levels "1,2", n 15): about 7 level 2 and 8 level 1, one task per function, files
spread, never chosen by any model's score. Once picked, the split is file-disjoint: training tasks that target
a sealed task's file are set aside, and later generation leaves those files alone. Tasks whose tests fail
only at import, or that no teacher solved, are never sealed.

## Where a task comes from

A commit in their repo that changed code and its tests, or a merged pull request small enough to be a short
task. The box is the repo at the commit's parent (the PR's base); the answer is the commit (the merged PR); the
check is its tests, which must fail before it and pass after it. The tests are put back in place at grading, so
a model that edits them gains nothing.

The instruction is people's words only, never a model's. When the session that made the commit is linked, it is
the person's own request from that session, verbatim and scrubbed (`instruction_source = "session"` in
task.toml): the commit message was written for reviewers, the request is what they asked an agent to do. A
request that only makes sense with the chat before it ("no so why was it slow?", "yes make the pr") is not used.
Otherwise (`instruction_source = "commit"`) it is built in this order (`data/history.py`):
1. the whole commit message, subject and body (a merged PR: its title and description), without hashes, links,
   lines narrating the testing ("Adds a regression test...", "Verified on ...") and any line quoting the answer;
2. what GitHub holds for it, read with their own `gh` login (`data/github.py`): for "Address PR 127 review
   findings", the review comments on that PR made before the commit on the files it changes; for "#N" (an issue), the
   issue's text; otherwise the description of the PR it shipped in, if that PR is small (a big PR's description
   is about other work);
3. what the hidden tests need (added to a session request too) that no description says (`recipes/data/interfaces.py`): new names the tests
   call, patch (`monkeypatch.setattr("pkg.store._id_of", ...)`) or pass as a new keyword, with signatures; and
   exact text the tests compare against that only the answer introduces ("The tests check for this exact
   text"). Test inputs and text already in the code are never listed.

No model writes or rewrites an instruction in this hour.

## Proved before it counts

Run on their Mac, in a temporary copy of the repo at the parent commit (Docker is only used for scoring):
- the person's change passes the check,
- doing nothing fails it,
- a partial answer fails it.

Tests that already fail with their own change (a macOS permission, a missing extra, a test broken at that
commit) are left out of grading (`--deselect`), as SWE-bench does; the three controls then run on the rest.
A run where no test ran (all skipped here: GPU, API keys) is the machine, not the task.

Rejected before any test runs:
- the answer only adds `export`, imports or comments (it tests guessing a name, not changing behaviour);
- the answer adds a binary file, or a long data file the tests read (made outside the repo: a lab export).

## The instruction check (code, no model)

A path that matches exactly one file is made the full path. A task is rejected, with the reason, when its
instruction (without the GitHub and session parts it could not get):
- names a file that is not in the repo,
- leans on something outside the box and says nothing more: "Address PR 127 review findings" with no PR text
  to add, "like u said",
- is cut off mid-sentence or under 3 words.

A detailed message (25 words or more besides the pointer) is kept: "per review on #N: ..." followed by the
request, or "same rule as faa_grpo/muse/build.py" inside a full description, are context.

## Solvable by a teacher

`tasks teach` runs a teacher (Claude through pi on the person's own key, their own signed-in Claude Code on
this machine, or an open model on their Modal account) k times (default 2) on each task, graded by the task's
tests. On training
tasks its passes are kept as training traces. On eval candidates (before `tasks pick`) it only grades: their
attempts are deleted, never kept. A task with no passing graded attempt is `unsolvable`, and `tasks pick` leaves
it out of the eval (it tests the task, not the model). The teacher never touches a sealed task.

## The eval never holds two tasks with one answer

A merged PR and a commit inside it are two tasks with mostly the same added lines; `tasks pick` keeps the first
(newest) and reports the other under `duplicates`.

## Seen in training: never in the eval

SFT trains on every session, so a commit an agent wrote in one of those sessions has its answer in the training
data. `tasks pick` leaves such a task in the training pool when its session (or a session linked to its commit)
is in a training file, or when at least half of the distinctive lines it adds appear there. Commits written by
hand, or by an agent whose logs were not imported, are what the eval is made of.

## Tiers

From the change itself (tests and docs left out), with no model run. Each task gets a difficulty score fitted on
public data: 500 SWE-bench Verified tasks solved or not by 174 agent submissions.

    difficulty = -3.56 + 2.29*log(1+files) + 0.12*log(1+gap) - 0.79*named + 1.00*log(1+added lines)

- files: code files changed; gap: the largest gap in lines between two changed regions of one file;
  named: a test names a changed function; added lines: lines the change adds.
- Easy: difficulty at most -1.30. Hard: at least 1.40. Medium: between. These are the easiest and hardest 15%
  of Verified; public agents that solve 20-50% of Verified pass 58% / 40% / 10% of tasks in these tiers.
- Size and the number of files matter most; a test naming the function makes a task easier.

The score ranks tasks, it does not promise a pass rate: held out, it correlates 0.47 with true difficulty.
Hints such as naming the file would make the *finding* part easier; no tier gets one, so a tier means the same
thing everywhere.

The target mix for the sealed set is about 15% easy, 70% medium, 15% hard. A short tier is reported, never
filled with generated bugs.

## Rejection reasons, and what to say

| Reason | Meaning | What to tell the person |
|---|---|---|
| `instruction` | the check above failed | their commit messages are terse or point elsewhere, and GitHub had nothing to add |
| `environment` | the tests cannot run on this machine (including "no tests ran here") | which repo, what to install |
| `controls failed: noop passes` | the tests pass without the change | the commit's tests do not test it |
| `controls failed: reference fails` | their own change fails its tests, after leaving out tests that already failed | flaky or machine-specific tests |
| `controls failed: wrong passes` | a partial answer passes too | the tests miss part of the change |
| `answer changes no behaviour` | only exports, imports or comments | nothing to do |
| `answer needs data from outside the repo` | a binary or long data file the tests read | nothing to do |
| `reference patch does not apply` | the commit cannot be replayed on its parent | nothing to do |
| `too big for a short task` | over 150 lines or 5 code files | normal; large commits are left out |
