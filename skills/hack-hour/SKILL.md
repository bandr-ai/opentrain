---
name: goal/hack-hour
description: Hack Hour, or any "my own coding model in an hour". One fixed path on the person's laptop: make short verified tasks from their repos (generated bugs, small commits undone at HEAD), let a teacher solve the training ones, SFT Qwen3.5-4B on the teacher's passes and their own verified requests, seal an eval of tasks the training data has not seen, score before and after with pi, and connect the model to pi. Use when they ask for their own coding model from their coding history, say Hack Hour, or started with `opentrain web --hack`.
---

# goal/hack-hour

To the person this is Hack Hour, their own coding model in an hour.

A fixed path, not a plan to invent. One go-ahead, then run it to the end, one line per step with the clock.
The model is Qwen/Qwen3.5-4B. Where it trains and serves is the person's choice, not this skill's: the Trainfile
from `opentrain web --hack` proposes the GPU account already set up on their machine (Modal or RunPod) and an
L40S to serve on. Those are defaults: this chat picks them first with `cook trainer` (base_model, trainer,
serve_gpu, train_gpu), the plan states them with their price, and `cook trainer` again switches them for this
chat only. Billed to their own account.
A server that scaled to zero takes a few minutes to start (a cold start, not a hang). The teacher's passing attempts on training tasks and their own requests that changed code and were seen to work
are the training data; short tasks from their own repos that training has not seen are the score; pi is the agent everywhere (practice, score, use), always
with thinking off.

What the tasks are (levels 1 and 2), and why a candidate is dropped: `references/tasks.md`. Read it before
the first generation result, and whenever the person asks why a task looks the way it does.

## Rules

- **Train on verified work; protect the eval instead.** SFT uses the teacher's passes and every request of
  theirs that stands alone, changed code and was seen to work (checks passed, committed, or ended well with no
  pushback), one request per example, cut at its last edit or passing check. A follow-up like "ok now do the
  same for X" that passes the same rule comes in with the requests it follows as untrained context; chat and
  investigation never do. Their requests are at most half the examples and loss tokens beside the teacher's
  passes (`traces.max_share`). A task whose answer
  the training data already holds (its session, or most of the lines it adds) never goes in the eval: scoring
  on it would measure memory. `tasks pick` decides this, after the training data is built.
- **The eval is frozen once the base is scored.** Tasks proved later go to the training pool.
- **The only model on the tasks is the teacher, through `tasks teach`**: Claude, never on a sealed task. The
  default teacher is `auto`: their own signed-in Claude Code on this machine (`claude-local`: no token, nothing
  to ask, about 25 s a task), else Claude through pi when an Anthropic API key is stored (billed per token), else
  Claude Code on a stored subscription token (in a container: minutes a task). Both Claude Code ways cost no API charge; they use their plan's
  limits, 3 attempts at a time, and stop at the limit. An open model on their Modal account (`modal:<id>`) is the other choice. Never Codex.
  **Do not read sealed tasks** (the score would mean nothing). No model writes or rewrites a task in this hour:
  tasks, levels and checks are decided by code, from git and the tests.
- **A pass counts if the tests pass and the tests were not touched.** A different fix from the person's is fine.
- **Add no steps beyond the ones below** (the hour has no room).

## 0:00 Ready (1 min)
`status`. Needed: a GPU account (Modal or RunPod), Docker running, at least one repo with a test suite among the repos their
sessions worked in. Missing → say the one fix, wait.
Teacher, before any price: Claude Code installed here (`claude` on PATH, signed in) → nothing to ask: `auto` runs
their own Claude Code on their plan. Only when there is no Claude Code, no Anthropic key and no subscription token
(`tasks teach estimate=true` says "No teacher can run yet") → ask in one line "Install Claude Code and sign in (no
extra cost), or an Anthropic API key?", then wait, or `ask key` service anthropic. Never drop the teacher over the
budget: on their plan it costs nothing.
Then `cook trainer` with the Trainfile's proposal (base_model Qwen/Qwen3.5-4B, its trainer and serve gpu): nothing
paid runs until this chat has picked.

## 0:01 Their sessions (4 min, free)
`traces scan`, then `traces import`. One line: sessions, requests that changed code, which repos.
`traces score` (no judge). One line: how many go in, how many out and the top reason; they can flip any row in
the Data tab.

## 0:05 The plan and one go-ahead
`cook estimate` for SFT on the proposed trainer, then `plan set`, each step with its estimate. Say where it
trains and serves and what that costs as a proposal; if they want another provider or GPU, `cook trainer` and
estimate again before the go-ahead:
1. `train` "v1: SFT on your verified requests, started now" (LoRA rank 32, lr 1e-4, 2 epochs, unless they asked
   for another number),
2. `tasks` "Short tasks from your repos; the eval is chosen from ones v1's data has not seen" (free),
3. `eval` "Score the base on your eval" (pi, Docker, the model served on their GPU account),
4. `teach` "Your Claude Code solves the other tasks, beside the rest" (their plan, no charge),
5. `train` "v2: the same, plus the teacher's passes",
6. `eval` "Score v1, then v2, on the same tasks".

Wait for the go-ahead. After it, run every step without asking again. Nothing waits for a step it does not need,
and no running job is paused or stopped to add data: more data goes into the next version.

## 0:06 v1 trains first (Lane A)
`run build` with traces only (default filters), then `run train` at once. Their verified requests are all v1 has;
it starts before any task exists, so it trains while the tasks are made. One line of the build's diagnostics:
examples, the share ending in a verified edit, trained edit and write calls, what was left out, by reason. The
build freezes v1's data: the eval is picked around it (`tasks pick` reads what training holds), so no task whose
answer v1 saw is ever sealed.

## 0:06 Tasks (Lane B, beside v1)
`tasks generate` on every repo with a pytest suite their sessions worked in, all started at once, one job per repo
(levels "1,2", about 12 min, the repos side by side). One
line when each ends: tasks by level, drops by reason. Not commit mining: mined commits (level 3) are too big for a
4B model in a few minutes.
When generation ends:
1. `tasks teach` levels "1,2" limit 0: the teacher only grades the eval candidates (about 3 min on their own Claude
   Code), so a task no one can solve is never sealed.
2. `tasks pick` levels "1,2" (n 15). One line: sealed by level, how many were left out because v1's data holds
   their answer, and how many training tasks were set aside for sharing a file with a sealed task. Under 10
   sealed: say the score will be a rough read.
3. Then, at once and without waiting on each other: the teacher (Lane C), and the score. v1 already trained:
   `eval version` v1, which scores the base beside it on the same containers (one run, both numbers). v1 still
   training: `eval version` version "base" now, and v1 the moment its training ends.

## Teacher (Lane C, beside the base score)
`tasks teach` levels "1,2" k 1 limit 200: every remaining training task, one try each, on their own Claude Code
(about 20 s a task, 3 at a time). It never touches a sealed task. One line when it ends: solved of taught, time.
"plan limit reached": go on with the passes so far. A pass whose every change was made through the shell
(`sed -i`, a script) is not training data (the build says how many it left out).

## v2 (when the teacher ends)
`run build` again: their verified requests and the teacher's passes. One line of its diagnostics, the same as
v1's, plus the mix by source. Then `run train` for v2. If v1 is still training, v2 starts when it ends; never stop
v1 for it.

## Score v1, then v2
`eval version` each new version as soon as it is trained, on the same sealed tasks (same `where`). First a canary:
the version and the base on five training tasks (never sealed), edit rate and tool calls compared. If the version
edits less than half as often or takes less than half the steps, the sealed eval is not started (no eval is
used): say the canary's numbers and the build's trained edit and write calls, and go on with the next version.
Otherwise the evaluator rechecks container controls and scores: 1 attempt per task, every task started at once;
inside the sealed run a five-task behavior check against the base stops the attempts not yet done only if it
flags. If the base has no score yet, it is scored beside the version on the same containers. Then `eval compare`
(before = base).

## Result
One line per version: base X% → v1 Y% → v2 Z% on N sealed tasks, cost $C, and whether each gap is bigger than
chance at this N (train/post-train references/eval.md). Then the same by level. Fixed tasks next to regressed
ones. Then `opentrain model connect pi` with the better version. If neither beat the base: `eval doctor`, name
the one change most likely to help, and stop.


## Check before you say it
Before the hour's final result (the compare of base and your model), a score that surprises you, and any
diagnosis of a failed or stopped run, `subagent` `check` with that claim and its job ids; a routine progress
number needs no check. Say what it returns: its corrected line when it says
wrong, "can't tell yet" and why when it can't tell. Never stop a scoring run while its controls run: the
reference answer and doing-nothing checks show as passes and fails before any model attempt.

## When something is off

| Sign | Say and do |
|---|---|
| Under 10 sealed tasks | The score is a rough read; keep going, and say generating on more repos is the first step after the hour |
| Most tasks left out as seen in training | Their commits were written by the agents we trained on; say it, the eval is what is left |
| A level is empty or short | Name it; the overall score still stands, the level line says "too few to tell" |
| Most drops are `tests fail on clean code` | The tests cannot run here (or are flaky): name the repo and what to install |
| Few level 2 tasks | Their commits are big or their tests do not cover them; level 1 fills the eval, say so |
| Teacher solves few training tasks | The instructions are too thin or the tests too strict: say the count; more level 1 tasks with the error shown is the fix |
| Few examples or a low verified share | Say verified share and count; teaching more tasks or generating on another repo helps; training still runs |
| Attempts end with no edit | The model stopped early: count them in the result, they are model failures, not setup |

## After the hour (not in it)
RFT on the pool (keep what passes), RL on the pool, generating on more repos, level 3 (mined commits), web search in the box.
