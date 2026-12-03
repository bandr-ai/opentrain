---
name: goal/coding
description: The playbook for "make my own coding model", "train on my coding", "build my own Claude Code", "Hack Hour", "my agent keeps doing X". Mine verified tasks from the person's own sessions and commits, score the base Qwen on the sealed ones, train it on their history, score it again on the same tasks, report.
tools: coding, train
---

# goal/coding

The arc is the product: **tasks from their own work → the base model on the sealed tasks (low) → train
on their history → the same sealed tasks again (higher)**. Every number comes from real tests on tasks
from their own sessions and commits. Decide everything that is not theirs and keep going; say where you
are in a line. Their one stop is the plan (step 4).

**Never run Claude or Codex on the tasks** unless the person asked for that in their own words. It costs
no dollars but eats their Claude plan's limits, and it is not needed: their history already is the
frontier at work (step 1 gives its number).

## 1. Read the history (free, local)
`status` (no Trainfile → `init`). `traces_scan`, then `traces_import`: one line with sessions, how many
changed code, in how many repos. Its result also gives **how their agent did on this work, from their
history** (requests that ended well, of those with a known end). That is the frontier reference for every
comparison later: call it exactly that, never a measured score. If almost nothing changed code, say so:
the repos' commits (step 2) carry the work.

## 2. Mine tasks (free, local)
`tasks_from_history` (every repo their sessions worked in; commits that changed code and tests, answer at
most 100 lines) and `tasks_mine` (`include_repairable=true`, sessions that ended in a commit with tests),
as jobs, one after the other. The tests decide every task: the reference passes, doing nothing fails (how, and what each skip reason means: `data/mine`).
Judged tasks (no tests) are training only, never sealed. The sealed set is the newest ~30% of each
repo's tasks. Do not pass `rewrite: true` unless they agreed to send commit diffs to Claude.
One line: tasks per repo, how many sealed. Under ~15 sealed tasks the score is a rough read: mine more
(`limit` higher, `max_lines` 150) before carrying on.

Then volume: `tasks_generate` on each repo with tests (Python today) breaks functions its tests cover and
keeps the bugs the tests catch, up to `limit` (100 is a good start). Free, local, training only. Then
`tasks_prove` (`where` docker, or the person's cloud) checks every task builds and proves in its own
container, so it scores the same wherever attempts run.

Each attempt runs in a copy of the repo at the task's start with no git history, its own venv /
node_modules linked in, on this machine as the person (say so if they ask how isolated it is).

While mining runs, read `moments` (skill data/diagnose): a trainable theme seen in 5+ sessions goes in
(`themes_choose`, one line saying so). Rules that are not training (commit trailers, a setting) get a
one-line fix, not a theme.

## 3. The model and the recipes
The student is a Qwen from `students`, by its exact id, unless they named another: Qwen3.8-27B (one H200
on Modal, or Tinker), Qwen3.5-9B / 4B for a cheap first run. Pick the one `ready_on` a trainer they have
connected and say why in a line; ask only what to connect when none is. `trainer_set`.

`recipe_set`: data recipe (their sessions that ended well, the chosen themes, what is left out and why:
the sealed tasks' files, sessions that did not end well), training recipe (SFT first, then a
keep-what-passes round; base model; epochs, rank, learning rate and why).

## 4. One plan, one go-ahead
`plan_set`, one step per paid or long job with its estimate (`train_estimate`), in order:
1. `sample_base` "Smoke test: base on 3 tasks" (cents; proves the model serves, the boxes build, the tests grade),
2. `eval` "Score the base" (the number training has to beat),
3. `train` "SFT",
4. `sample_version` + `train` "Keep-what-passes round",
5. `eval` "Score again".
Add `rewrite` only if they agreed to it. No `sample_frontier` step unless they asked for Claude runs.
After they approve, run every step without asking again.

## 5. Run it
- **Smoke test**: `sample_run` teacher `base`, n 1, 3 training tasks from different repos. If no attempt
  edited a file, or all ended `out_of_tokens`/`model_error`, it is setup: `attempt_show` one, say the
  cause and the fix, and stop. 0/3 with real edits is fine for an untrained base.
- **Base score**: `eval_request` `version="base"`. Report pass rate, time and cost per task, next to the
  history reference. If the base is already good enough, say so and stop.
- **SFT**: `data_build` (traces auto, plus the themes), `job_start`. One line when it ends: steps, loss, cost.
- **Keep-what-passes**: `sample_run` teacher = the SFT version (`v1`), n 4, training tasks; `data_build`
  keeps the shortest pass per task; `job_start` again. Call it "a reinforcement round (keep what passes)",
  not GRPO. Tasks it sometimes passes are the best data; always-passed ones still teach a shorter path;
  never-passed ones teach nothing: `attempt_show` one before blaming the model (`tasks_lint` if every
  attempt fails the same way: the verifier may have broken).

## 6. Prove and report
`eval_request` the trained version on the same sealed tasks, then `eval_comparison` (before = base).
End with one line: base X% → yours Y% on N sealed tasks (your agent's record on this work: Z%), cost $C,
and whether the gap is bigger than chance at this N. Show regressed tasks next to fixed ones.
`version_propose` if they want it live; the gate decides.

If it did not beat the base: say so plainly, then follow `research/after-failure` (it rules out a broken
setup first, then brings back at most three ideas with their evidence; the person picks one). One change per run: more tasks, more
keep-what-passes samples, the themes-only data, or a bigger student.

## Never
- Train on sealed tasks or read them. Never report a gain the sealed tasks did not show.
- Run Claude or Codex on the tasks for a reference number.
- Ask anything the steps above already decide.
