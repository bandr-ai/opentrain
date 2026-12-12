---
name: goal/hack-hour
description: Hack Hour, or any "my own coding model in an hour". One fixed path on the person's laptop: mine verified tasks from their own repos and commits (linked to their sessions), seal an eval of real work, cut the rest into repair pieces (find the file, find the function, fix it), RL Qwen3.5-4B on those pieces in that order, score before and after on the held-out pieces and on the sealed tasks with pi, and connect the model to pi. Use when they ask for their own coding model from their coding history, say Hack Hour, or started with `opentrain web --hack`.
---

# goal/hack-hour

To the person this is "your coding model": never call it Hack Hour in what you say or write.

A fixed path, not a plan to invent. One go-ahead, then run it to the end, one line per step with the clock.
The model is Qwen/Qwen3.5-4B. Where it trains and serves is the person's choice, not this skill's: the Trainfile
from `opentrain web --hack` proposes the GPU account already set up on their machine (Modal or RunPod) and an
L40S to serve on. Those are defaults: this chat picks them first with `cook trainer` (base_model, trainer,
serve_gpu, train_gpu), the plan states them with their price, and `cook trainer` again switches them for this
chat only. Billed to their own account.
A server that scaled to zero takes a few minutes to start (a cold start, not a hang). Their sessions link their
requests to their commits; tasks from their own repos are what the model practises on and is scored on; pi is the
agent for every full-task score, always with thinking off.

What the tasks are, how a tier is decided, and why a task is rejected: `references/tasks.md`. Read it before
the first mining result, and whenever the person asks why a task looks the way it does.

## Why pieces, not whole tasks

A whole task is minutes of tool calls per attempt in Docker; RL on that gets a few steps in an hour, too few to
move. So the training tasks are cut into **repair pieces** (`data/pieces.py`), each a short **pi episode** on the
training GPU (`recipes/backends/pi_env.py`): pi's own system prompt and tools (read, bash, edit, write) on a copy
of their repo with the bug in it, several turns, no Docker, no tests run, checked exactly against the task's own
answer:

1. **find the file**: the task as written; scored on the files it opens (F1 against the file with the bug),
2. **find the function**: told the file; scored on an edit inside the right function, or naming it,
3. **fix it**: told the file and function; scored on the file afterwards (the bug gone, the clean code back).

Each is the whole task in pi, with more given away at each stage; the reward reads what the model did, so
nothing trains it to stop early or not to edit. The repo shows as `/app`, and the prompt says its tests
cannot run there (no dependencies installed).

They train in that order (localize before patching: SWE-Ladder, SoRFT), in the same harness the model will be
used in, so it practises tool calls, not plain answers. Only the model's own tokens train; tool results are
context. Fix pieces exist only for
generated bugs, the one kind with a single exact answer.

## Rules

- **The sealed eval is real work and never trains.** `tasks pick` seals it and writes the dataset `pieces` at
  once: the pool's pieces train, the sealed tasks' pieces are held out, and a pool task with a held-out task's
  file and function is left out.
- **The eval is frozen once the base is scored.** Tasks proved later go to the training pool.
- **Do not run Claude or Codex on the tasks** (it uses the person's Claude plan limits), **and do not read
  sealed tasks or held-out pieces** (the score would mean nothing). No model writes or rewrites a task in this
  hour: tasks, tiers, pieces and checks are decided by code, from git and the tests.
- **A pass counts if the tests pass and the tests were not touched.** A different fix from the person's is fine.
- **Add no steps beyond the ones below** (the hour has no room).

## 0:00 Ready (1 min)
`status`. Needed: a GPU account (Modal or RunPod), Docker running, at least one repo with a test suite among the repos their
sessions worked in. Missing → say the one fix, wait.
Then `cook trainer` with the Trainfile's proposal (base_model Qwen/Qwen3.5-4B, its trainer and serve gpu): nothing
paid runs until this chat has picked.

## 0:01 Their sessions (4 min, free)
`traces scan`, then `traces import`. One line: sessions, requests that changed code, which repos. The sessions
are not trained on in this path: they give each commit its request in the person's own words.

## 0:05 The plan and one go-ahead
`plan set`, each step with its estimate (`cook recipe` `pieces` method rl gives the training price once the
pieces exist; before that, say "about $1–3 of GPU"):
1. `tasks` "Tasks from your commits and bugs planted in your code; the eval sealed from your real work" (Docker, free),
2. `eval` "Score the base on the held-out pieces and on your eval" (Modal batch; pi in Docker),
3. `run` "RL on the pieces: find the file, then the function, then the fix" (GPU, about 25 minutes),
4. `eval` "Score yours on the same pieces and the same eval".

Wait for the go-ahead. After it, run every step without asking again.

## 0:06 Tasks (both at once, as jobs)
- `tasks from_history` on every repo their sessions worked in, with `seal=false`: newest commits and small
  merged PRs first, each certified in a temporary copy of the repo on this Mac.
- `tasks generate` on each of those repos (limit 60): bugs planted in functions their tests cover, kept only
  when the tests catch them. These are the bulk of the training pool and the only fix pieces.

One line each when they end: tasks by tier, rejections by reason; generated kept of tried.

## Pick the eval and cut the pieces (as soon as both jobs are done)
`tasks pick` (n 30). One line: sealed tasks by tier against the target (15% easy, 70% medium, 15% hard), which
tier is short (say it; never fill a tier with generated bugs). Under 15 sealed tasks: say the score will be a
rough read. Its result holds `pieces`: one line with training and held-out pieces per stage. No training pieces
in a stage → leave that stage out of the run. A `pieces.error` → say it and stop: there is nothing to train.

## Base scores (three at once)
- `eval dataset` `pieces` split=train limit 90, model `<trainer>/Qwen/Qwen3.5-4B`: a quick single-answer read of
  the base **per stage** (row ids end in `-file`, `-function`, `-fix`; `evals` with its eval_id shows them). It is
  a proxy (the pieces train as pi episodes), cheap and readable: it decides the stages, next.
- `eval dataset` `pieces` (held-out), same model: the before number on pieces, same single-answer form.
- `eval version` version "base": the before number on the sealed tasks (pi, Docker). If more than a third are
  ungraded, stop and `eval doctor`: that is setup.

## RL (as soon as the per-stage base is in)
Keep a stage when the base passes it **under 90%** (above that there is nothing to learn); a stage the base
passes **under 5%** gives GRPO no signal: keep it only if another stage is left, last, and say it is likely flat.
`run dataset` name `pieces`, method `rl`, skip_reason "Hack Hour: RL on repair pieces is the fixed path",
settings `{"stages": [["file", 6], ["function", 5], ["fix", 6]], "prompts_per_step": 8, "samples": 4,
"max_new_tokens": 2048, "max_model_len": 16384, "micro_batch": 1, "gpu": "H100"}` with only the kept stages, in
that order (a read of a long file is ~8k tokens: the context and one sequence per pass keep it in memory). First
the same call with `smoke: true` (a few cents): it shows seconds per step; if a step takes over 2 minutes, halve
the stages' steps before the real run. The budget may shrink the steps; every stage shrinks with it. While it
runs: one line per stage change. Each step logs its episodes (turns, tool calls, why they scored); the reward
at a stage's first step is the model's rate as it enters the stage, its last step is where it climbed to.

## 0:45 Score theirs
`eval dataset` `pieces` (held-out) with the new version, then `eval version` the new version on the same sealed
tasks (same `where`). The evaluator rechecks container controls, runs the five-task behavior check and stops on
collapse before spending on the rest. Then `eval compare` (before = base).

## 0:55 Result
Two lines:
- pieces: base X% → theirs Y% on N held-out pieces (what it practised),
- tasks: base X% → theirs Y% on N sealed tasks, cost $C (whether the practice carried over to whole tasks).

Say whether each gap is bigger than chance at its N (train/post-train references/eval.md), then the tasks by
tier, fixed tasks next to regressed ones. Then `opentrain model connect pi` so they can use it now. If it did
not beat the base: `eval doctor`, name the one change most likely to help, and stop. The hour is up.

## Check before you say it
Before the hour's final result (the compare of base and your model), a score that surprises you, and any
diagnosis of a failed or stopped run, `subagent` `check` with that claim and its job ids; a routine progress
number needs no check. Say what it returns: its corrected line when it says
wrong, "can't tell yet" and why when it can't tell. Never stop a scoring run while its controls run: the
reference answer and doing-nothing checks show as passes and fails before any model attempt.

## When something is off

| Sign | Say and do |
|---|---|
| Under 15 sealed tasks | The score is a rough read; keep going, and say mining more commits is the first step after the hour |
| A tier is empty or short | Name it; the overall score still stands, the tier line says "too few to tell" |
| Most rejections are `instruction` | Their commit messages are terse; the session link fills most. Say it, do not rewrite with a model |
| Most rejections are `environment` | The tests cannot run here: name the repo and what to install |
| No generated tasks kept | Their tests do not catch planted bugs (or do not run here): no fix pieces; train file and function only |
| Base passes every stage at 90%+ | Nothing for RL to learn on these pieces: say it, skip training, report the base score |
| Reward flat through a stage | Every group scored the same (all right or all wrong): the stage gave no signal; say it |
| Episodes "named no file" or out of turns | The model kept calling tools and never answered: say it; the find steps need a shorter task |
| Pieces up, tasks flat | It learned the pieces, not yet the whole task in pi: say both, that is the honest result |
| Attempts end with no edit | The model stopped early: count them in the result, they are model failures, not setup |

## After the hour (not in it)
SFT on their sessions, RL on whole tasks in pi, a teacher on the failed pieces, mining more repos.
