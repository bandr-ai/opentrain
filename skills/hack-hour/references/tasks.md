# The tasks in Hack Hour

Read when the first mining result comes in, or when the person asks why a task is easy, hard or rejected.

## Where a task comes from

A commit in their repo that changed code and its tests. The box is the repo at the commit's parent; the answer
is the commit; the check is the commit's tests, which must fail before it and pass after it. The tests are put
back in place at grading, so a model that edits them gains nothing.

The instruction, in this order of preference:
1. their own session messages that led to the commit (any agent: Claude Code, Codex, Cursor, pi),
2. the commit message, if it passes the instruction check.

No model writes or rewrites an instruction in this hour.

## Proved before it counts

- the person's change passes the check,
- doing nothing fails it,
- a partial answer fails it.

## The instruction check (code, no model)

A path that matches exactly one file is made the full path. A task is rejected, with the reason, when its
instruction:
- names a file that is not in the repo,
- leans on something outside the box and says nothing more: "Address PR 127 review findings", "like u said"
  (a long message that mentions "per review on #47" and then says what to do is kept),
- is cut off mid-sentence or under 3 words.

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
| `instruction` | the check above failed | their commit messages are terse or point elsewhere; nothing to do now |
| `environment` | the tests cannot run on this machine | which repo, what to install |
| `controls failed: noop passes` | the tests pass without the change | the commit's tests do not test it |
| `controls failed: reference fails` | their own change fails its tests | flaky or machine-specific tests |
| `controls failed: wrong passes` | a partial answer passes too | the tests miss part of the change |
| `reference patch does not apply` | the commit cannot be replayed on its parent | usually a merge; nothing to do |
| `too big for a short task` | over 100 lines or 4 files | normal; large commits are left out |
