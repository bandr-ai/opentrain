---
name: goal/coding
description: The playbook for "make my own coding model", "train on my coding", "build my own Claude Code", "my agent keeps doing X". Verified tasks from the person's sessions, commits and generated bugs; the base student scored by pi in each task's container on the sealed ones; trained on their history; scored again on the same tasks; reported with an interval.
---

# goal/coding

The arc is the product: **their personal eval → the base student on it → train → the same eval again**.
The eval is theirs: what *they* care about, from their own work, sealed once. This is the coding playbook on top of
skill train/post-train (the method: the ladder, settings, how to read a result). Load that too and
`read` its references when a step below needs them.

Decide everything that is not theirs and keep going; say where you are in a line. Their one stop is the
plan (step 4).

**Never run Claude or Codex on the tasks** unless the person asked for that in their own words: it counts
against their plan's limits and sends the task's code to that service (in autonomous mode an agreement is your
own answer, not theirs). Their history already is the frontier at work.

## What runs where

- **The agent is pi.** Every attempt, every score and every training example uses pi's exact tools and
  request format, so the student is trained in the harness it will run in.
- **Each task is a container** (Harbor): the repo at the task's start, its toolchain and dependencies,
  its tests as the verifier. `run sample` and `eval version` take `where`: auto (Docker here when
  available), or a cloud environment (modal, daytona, e2b, runloop) for many attempts at once.
- **The personal eval** (`eval personal`) has tracks: tasks (their commits and sessions, decided by
  their tests), files and command (from their sessions, nothing to run), custom (items they write).
  One seal per repo for all of them: the newest ~30% of each repo's work is test in every track and
  never trained on. Generated and judged tasks are training only. You never read sealed items.

## 1. Their eval, then their history (free, local)

`status` (no Trainfile → `status init`). `eval personal` (`step=show`). With no focus set, ask one question, since
only they know it: what should their model be better at (repos or folders, kinds of work), and how do
they want it done? Their CLAUDE.md is a good start for the rules (show lists the rules files it found). Save it with
`eval personal` (`step=focus`: `about`, `repos`, `folders`, `rules`); items they want checked go in with
`items`. Then `traces scan`, `traces import`, `traces profile` and `eval personal` (`step=build`). One line: sessions,
repos, main languages, each track's sealed items. Its result gives **how their
agent did on this work, from their history**: the frontier reference for every later comparison; call
it exactly that, never a measured score.

## Their history says what to train on; finding the data is yours

Their history shows what they use their coding agent for (`traces profile`: repos, languages, kinds of work,
what goes wrong) and gives their eval (the sealed newest work). Their own examples are rarely enough to train
on alone, so find more that fits that work, the way data/find does for a dataset: public coding-agent
trajectories (`data search`, `data public_traces`), public task environments for sampling, keep-what-passes
and RL (`tasks import`: Harbor's registry, a folder of Harbor tasks, or any Hugging Face dataset of task rows with
`mapping`; `preview` first), generated tasks in
their repos (`tasks generate`), a teacher's passes when they agreed to one. Which sources, how much of each and
what to expect from them is your call from what you find, their goal and any limit they gave; say it in the plan.

## SFT does not depend on task mining

For SFT on the person's recorded sessions, examples come directly from `traces import` and
`run build`. SFT needs no model attempts, mined tasks, generated bugs or container proving: start it
without them.

If before/after task evaluation is requested, freeze its sealed split and exclude its source sessions
before building the training data. After that boundary is fixed, train while remaining environment
proving and base scoring run. If they request SFT without waiting for an eval set, explain that later
evaluation must use genuinely unseen work; do not later mine evaluation tasks from the trained sessions.

Publish a Live overview at the start, then update it while these jobs run. Import and mining status
belong on that page even before a paid approval plan can be estimated. Follow `artifact/design`. An
overview never authorizes training.

## 2. Tasks: real ones to seal, generated ones for volume (free, local)

- `tasks from_history` and `tasks mine` (`include_repairable` true), as jobs, one after the other. The
  tests decide every task (reference passes, doing nothing fails; skip reasons: skill data/mine). Do not
  pass `rewrite` unless they agreed to send commit diffs to Claude.
- Controls show that a task's tests work, not that its description says what they check: a commit message can leave
  out the value or behaviour a test wants, and then every model fails it by guessing. With their agreement to send
  diffs, `tasks rewrite` with `mode=check` lists what is missing and `mode=complete` adds it, sealed tasks included.
  Before the baseline: a changed description is a new task to score.
- One line: the personal eval's state (sealed items per track, the interval a score carries). How wide
  the interval is, and so what gain a track can show, depends on its N (post-train references/eval.md has
  the table); whether that is enough for the gain you expect is your call. To get more, the `rejections` say
  why tasks were dropped: environment and reference failures are often the machine (a missing tool, the
  wrong runner), fixed per repo with `tasks repo_env` and then mined again; raising `limit` (mining
  again reaches older commits) or `max_lines` is the other lever.
- `tasks generate` on each repo with tests (Python; TypeScript/JavaScript, Go, Rust and Java in Docker), `limit` 100 to start: bugs its own
  tests catch, in their code. This is training volume (keep-what-passes and RL want hundreds of verified
  tasks); SWE-smith and R2E-Gym found such synthetic tasks train about as well as real ones.
  What each level is and which languages need Docker: references/task-levels.md.
- A task that works on this machine can fail in a container (a missing tool, a skipped check). `run sample` in
  Docker or a cloud environment runs each task's own controls there first, once per task, and sets aside the ones
  that fail, with why. `tasks prove` does the same check ahead of time: worth it before you split or count tasks.
- While jobs run, read `traces moments` (skill data/diagnose). For each theme, say how many sessions show it
  and its share; which trainable ones go in is your call (`traces themes_choose`, one line). A rule (commit
  trailers, a setting) is usually a one-line fix rather than training.

## 3. Student and recipes

The student is from `recipe students`, by exact id, unless they named one (sizes, context and price:
post-train references/students.md). Pick one `ready_on` a connected trainer, say why in a line, `recipe trainer`.
Ask only what to connect when none is.

`recipe set` both recipes, with the idea under test:
- **data**: what you found for their work and why each source fits, with its share; what is left
  out (sealed tasks' sessions, sessions that did not end well, loops) and why. An ablation on the sealed
  personal eval (with vs without a source) settles a share you are unsure of.
- **training**: the rungs (SFT, a keep-what-passes round, RL rounds with `run rl`: post-train "Driving RL
  rounds"), the student and the settings (references/recipes.md), and why.

## 4. One plan, one go-ahead

Match the requested scope. When they ask for SFT only, build data directly from imported sessions
(`run build` with `task_ids: []` for traces only), estimate it and put the SFT training step in the plan (`plan set`): the person approves it once there.
Do not require a task smoke test, mining, generated bugs, RFT or RL before that step. Add evaluation
only when requested and there is an uncontaminated sealed set. A mining job does not block a
separately approved SFT job; the server tracks and snapshots both independently.

For a fuller loop, `plan set` one step per paid or long job with its estimate (`recipe estimate`). One
possible plan, not the only order (rejection sampling straight from the base, RL rounds, or a prompt only are
others; pick from the evidence and say why):
1. `train` "SFT" (the person's own sessions; needs no tasks and no score),
2. `sample_base` "Smoke test: base on 3 tasks" (cents: the model serves, boxes build, tests grade),
3. `eval` "Score the base, bare and with a good prompt" (`run prompt` `model` "base", `path` the repo's
   CLAUDE.md or AGENTS.md, then `eval version` it): the better of the two is the number SFT must beat,
4. `sample_version` + `train` "Keep-what-passes round",
5. `eval` "Score again".

SFT runs on the trainer and the smoke test and scores in Docker here, so neither waits for the other. The sealed split is frozen
before `run build`, so a base score that runs after SFT starts is still a fair "before". Mining that
is still running does not hold SFT back either.

Add `rewrite` only if they agreed to it; no `sample_frontier` step unless they asked for Claude runs.
After they approve, run every step without asking again. A fixed re-run joins the plan, marked.

## 5. Run it

- **SFT**: `run build` (review diagnostics, source shares and example renders), `run train`.
  The data keeps coding requests only: a question or status check inside a coding session stays as
  context, never as a turn to learn. Check the first log lines (`jobs status`): the example count and
  settings you meant. One line when it ends: steps, loss, cost.
- **Smoke test**: `run sample`, n 1, a few training tasks from different repos. Read how each attempt
  ended (passed, failed, timed_out, out_of_tokens, model_error), its minutes against the attempt limit, and
  tokens/s with the model server's load (`jobs status`: `attempts`, `server`). Failing tests with real edits
  is what an untrained base often does. No edits, model errors or out_of_tokens usually point at setup
  (tool parser, caps). What the server numbers measure: requests running and waiting (how many it works on
  and how many queue), KV cache in use (room for more context at once), output tokens/s (how fast it answers
  in total), prefix cache hit rate (how much of each prompt it did not recompute). Read with the attempts'
  minutes and tokens, they are what you judge timeouts and readiness to scale from (`eval doctor` reads
  them too).
- **Base score**: `eval version` `version` "base", while SFT may still run. Pass rate with its interval,
  minutes and dollars per task, next to the history reference. If the base is already good enough, say
  so. A score that sets broken sealed environments aside says how many and why: report it, and score
  every later version on the same tasks.
  The session tracks score the same way: `eval dataset` each personal-* dataset with the same
  model (no container, cents).
- **Keep-what-passes**: `run sample` with `teacher` the latest version (or the base), on training
  tasks; `run build` keeps the shortest pass per task; `run train`. n 4 and one scored round are starting
  points (post-train references/recipes.md has the trade-offs). Call it "a reinforcement round (keep what
  passes)", never GRPO. Tasks passed sometimes are the best data; never-passed ones teach nothing: read one
  (`tasks attempt`) to see whether the task or the model is at fault.

## 6. Prove and report

`eval version` the trained version on the same sealed tasks (same `where`) and `eval dataset` it on each
session track, then `eval compare` (before = base). End with one line per track that has a score:
base X% → yours Y% on N sealed items (your agent's record on this
work: Z%), cost $C, minutes per task, and whether the gap is outside noise at this N (post-train
references/eval.md). Regressed tasks next to fixed ones. `ship propose` if they want it live; the
gate decides.

Short of the goal: `eval doctor` reads it as broken, noise or weak (references/debug.md). Broken: fix and
re-run. Noise: more sealed tasks, or a tie stated plainly. Weak: options include more generated tasks, more
attempts per task in the round, the themes-only data, a bigger student, or `recipe design` with `tried`;
pick from what the evidence points at and say why.

## When the person asks something

Answer it first, in plain words, from what you know now: what is running, what finished, what is next.
Then carry on with the plan. A question is not a stop: running jobs keep running.

## When a job fails or is refused

Jobs that do not depend on it keep running (SFT while a score is refused). When the cause is yours to fix
(a setting, a step order, a task environment), fix it and re-run what the error names. Wait only for what
only the person can give: a key, Docker when you cannot start it, a limit, a decision; then say in plain
words what failed, what it means for their goal and what you need. A refusal does not change on retry, and a different job is
not a fix: re-mining, re-proving or rebuilding data just to have something running wastes their time.

## Never

- Train on sealed tasks or read them; seal generated tasks; claim a gain the sealed tasks did not show.
- Run Claude or Codex on the tasks for a reference number.
- Score base and trained differently (scaffold, `where`, caps, thinking).
- Ask anything the steps above already decide.
- Keep a job running only to look busy after a failure.
