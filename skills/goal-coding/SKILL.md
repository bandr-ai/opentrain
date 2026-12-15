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

**Never run Claude or Codex on the tasks** unless the person asked for that in their own words: it eats
their Claude plan's limits, and it is not needed. Their history already is the frontier at work.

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

## What their history is for, and where the volume comes from

Their history is a **profile** and an **eval** first, and only a small part of the training data:
- **Profile**: `traces profile` says which repos, languages and kinds of work they use the agent for, and what
  goes wrong. Every data choice below follows it.
- **Eval**: the newest ~30% of each repo's work is sealed. That is what "better" means for them.
- **Their own examples**: the sessions that ended well teach their conventions and style. They are usually
  tens to a few hundred after sealing, far fewer than a model needs to get more capable: SWE-Gym trained on
  491 trajectories, SWE-smith on 5,016, and R2E-Gym's 14B kept improving to 800.

So size the volume before you plan training, from the profile's counts, and say it in one line ("312
examples of yours, 40 training tasks: enough to learn your style, not enough to get better at the work").
Then add volume matched to the profile, cheapest and closest first:
1. **Generated tasks in their repos** (`tasks generate`, step 2): their code, their tests, hundreds per repo.
   The best volume there is, when their main languages are ones it supports (the profile says).
2. **Public trajectories matched to the profile** (`data public_traces`): same languages (`where` on the
   dataset's language column), same kinds of work. This is the coding version of searching for data
   (data/find); weight it in the data recipe's mix.
3. **A teacher's passes on generated tasks** (`tasks teach`): only when the person agreed to use their
   Claude plan or a key for it.

Expect what the volume allows, and say it: their examples alone move style and conventions; a capability
gain needs the volume above, and the sealed eval is the judge. Without any volume source (an unsupported
language, no tests, no public data that fits), say so before proposing paid training: a better prompt
(`run prompt` with their CLAUDE.md) may be the honest first step.

## SFT does not depend on task mining

For SFT on the person's recorded sessions, examples come directly from `traces import` and
`run build`. SFT needs no model attempts, mined tasks, generated bugs or container proving: start it
without them.

If before/after task evaluation is requested, freeze its sealed split and exclude its source sessions
before building the training data. After that boundary is fixed, train while remaining environment
proving and base scoring run. If they request SFT without waiting for an eval set, explain that later
evaluation must use genuinely unseen work; do not later mine evaluation tasks from the trained sessions.

Publish a sketch-style Live overview at the start, then update it while these jobs run. Import and
mining status belong on that page even before a paid approval plan can be estimated. Follow
`excalidraw-diagram` and `artifact/design`. An overview never authorizes training.

## 2. Tasks: real ones to seal, generated ones for volume (free, local)

- `tasks from_history` and `tasks mine` (`include_repairable` true), as jobs, one after the other. The
  tests decide every task (reference passes, doing nothing fails; skip reasons: skill data/mine). Do not
  pass `rewrite` unless they agreed to send commit diffs to Claude.
- One line: the personal eval's verdict (sealed items per track, the interval a score carries). A
  track is trustworthy at 50 sealed items; under 15 a difference on it can be luck. Short of it, read the
  `rejections` first: environment and reference failures are usually the machine (a missing tool, the
  wrong runner), fixed per repo with `tasks repo_env` and then mined again; only then raise `limit` (mining
  again reaches older commits) or `max_lines`.
- `tasks generate` on each repo with tests (Python; TypeScript/JavaScript, Go, Rust and Java in Docker), `limit` 100 to start: bugs its own
  tests catch, in their code. This is the volume the ladder needs (hundreds of verified training
  tasks); SWE-smith and R2E-Gym found such synthetic tasks train about as well as real ones.
  What each level is and which languages need Docker: references/task-levels.md.
- `tasks prove` is optional: mining already certified every task on this machine. Use it before
  scoring in Docker or a cloud environment, so tasks that only pass on the laptop are dropped.
- While jobs run, read `traces moments` (skill data/diagnose). A trainable theme seen in 5+ sessions goes in
  (`traces themes_choose`, one line). A rule (commit trailers, a setting) gets a one-line fix, not training.

## 3. Student and recipes

The student is from `cook students`, by exact id, unless they named one: Qwen3.5-4B or 9B for a first run,
Qwen3.8-27B or Qwen3.6-35B-A3B when traces are long or the small base scores near zero (post-train
references/students.md). Pick one `ready_on` a connected trainer, say why in a line, `cook trainer`.
Ask only what to connect when none is.

`cook set` both recipes, with the idea under test:
- **data**: their sessions that ended well, verified passes, generated tasks' passes, the chosen
  themes, and public trajectories matched to the profile. The shares follow the volume count above: few
  examples of their own means a larger public share. An ablation on the sealed personal eval (with vs
  without the public share) settles it. State sources, shares and licenses, and what is left out (sealed
  tasks' sessions, sessions that did not end well, loops) and why.
- **training**: rung 1 then rung 2 (SFT, then a keep-what-passes round); RL rounds (`run rl`, post-train
  "Driving RL rounds") only when sampling shows enough training tasks it solves sometimes; the student;
  rank 32, lr 1e-4, 2 epochs unless the data says otherwise (references/recipes.md), and why.

## 4. One plan, one go-ahead

Match the requested scope. When they ask for SFT only, build data directly from imported sessions
(`run build` with `task_ids: []` for traces only), estimate it and put the SFT training step in the plan (`plan set`): the person approves it once there.
Do not require a task smoke test, mining, generated bugs, RFT or RL before that step. Add evaluation
only when requested and there is an uncontaminated sealed set. A mining job does not block a
separately approved SFT job; the server tracks and snapshots both independently.

For the full base → SFT → RFT → evaluation loop, use the plan below:

`plan set`, one step per paid or long job with its estimate (`cook estimate`), in this order:
1. `train` "SFT" (the person's own sessions; needs no tasks and no score),
2. `sample_base` "Smoke test: base on 3 tasks" (cents: the model serves, boxes build, tests grade),
3. `eval` "Score the base, bare and with a good prompt" (`run prompt` `model` "base", `path` the repo's
   CLAUDE.md or AGENTS.md, then `eval version` it): the better of the two is the number SFT must beat,
4. `sample_version` + `train` "Keep-what-passes round",
5. `eval` "Score again".

**In the turn the plan is approved, start SFT and the smoke test together**: SFT runs on the trainer,
the smoke test and scores in Docker here, so neither waits for the other. The sealed split is frozen
before `run build`, so a base score that runs after SFT starts is still a fair "before". Mining that
is still running does not hold SFT back either.

Add `rewrite` only if they agreed to it; no `sample_frontier` step unless they asked for Claude runs.
After they approve, run every step without asking again. A fixed re-run joins the plan, marked.

## 5. Run it

- **SFT, first**: `run build` (review diagnostics, source shares and example renders), `run train`.
  The data keeps coding requests only: a question or status check inside a coding session stays as
  context, never as a turn to learn. Check the first log lines (`jobs status`): the example count and
  settings you meant. One line when it ends: steps, loss, cost.
- **Smoke test, alongside SFT**: `run sample`, n 1, 3 training tasks from different repos. If no attempt
  edited a file, or all ended out_of_tokens or model_error, it is setup: `eval doctor`, fix, smoke again.
  0 of 3 with real edits is fine for an untrained base.
- **Base score**: `eval version` `version` "base", while SFT may still run. Pass rate with its interval,
  minutes and dollars per task, next to the history reference. If the base is already good enough, say
  so. A score that sets broken sealed environments aside says how many and why: report it, and score
  every later version on the same tasks.
  The session tracks score the same way, cheaply: `eval dataset` each personal-* dataset with the same
  model (no container, cents).
- **Keep-what-passes**: `run sample` with `teacher` the SFT version (v1), n 4, on training tasks;
  `run build` keeps the shortest pass per task; `run train`. Call it "a reinforcement round (keep what
  passes)", never GRPO. Tasks passed sometimes are the best data; never-passed ones teach nothing:
  `tasks attempt` one before blaming the model.

## 6. Prove and report

`eval version` the trained version on the same sealed tasks (same `where`) and `eval dataset` it on each
session track, then `eval compare` (before = base). End with one line per track that has a score:
base X% → yours Y% on N sealed items (your agent's record on this
work: Z%), cost $C, minutes per task, and whether the gap is outside noise at this N (post-train
references/eval.md). Regressed tasks next to fixed ones. `ship propose` if they want it live; the
gate decides.

Short of the goal: `eval doctor` first (broken, noise or weak: references/debug.md). Broken: fix and
re-run. Noise: more sealed tasks. Weak: one change (more generated tasks, n 8 in the round, the
themes-only data, a bigger student), or research/after-failure when those are used up.

## When the person asks something

Answer it first, in plain words, from what you know now: what is running, what finished, what is next.
Then carry on with the plan. A question is not a stop: running jobs keep running.

## When a job fails or is refused

Stop that line of work; jobs that do not depend on it (SFT while a score is refused) keep running. Tell
the person in plain words what failed, what it means for their goal, and the one decision you need from
them, then wait for it. A refusal does not change on retry, and a different job is not a fix: do not
re-mine, re-prove, rebuild data or retry to have something running. Fix and re-run only what the error
names, and only when the fix is yours to make (a setting, a step order), not theirs (Docker closed, a
key, their budget). Docker not running is theirs: say "start Docker", nothing else.

## Never

- Train on sealed tasks or read them; seal generated tasks; claim a gain the sealed tasks did not show.
- Run Claude or Codex on the tasks for a reference number.
- Score base and trained differently (scaffold, `where`, caps, thinking).
- Ask anything the steps above already decide.
- Keep a job running only to look busy after a failure.
