---
name: goal/hack-hour
description: Hack Hour, or any "my own coding model in an hour". One fixed path on the person's laptop: SFT Qwen3.5-4B on their own coding requests while mining verified tasks from their commits, seal an eval of tasks the training data has not seen (easy, medium, hard), score before and after with pi, and connect the model to pi. Use when they ask for their own coding model from their coding history, say Hack Hour, or started with `opentrain web --hack`.
---

# goal/hack-hour

To the person this is "your coding model": never call it Hack Hour in what you say or write.

A fixed path, not a plan to invent. One go-ahead, then run it to the end, one line per step with the clock.
The model is Qwen/Qwen3.5-4B. Where it trains and serves is the person's choice, not this skill's: the Trainfile
from `opentrain web --hack` proposes the GPU account already set up on their machine (Modal or RunPod) and an
L40S to serve on. Those are defaults: this chat picks them first with `cook trainer` (base_model, trainer,
serve_gpu, train_gpu), the plan states them with their price, and `cook trainer` again switches them for this
chat only. Billed to their own account.
A server that scaled to zero takes a few minutes to start (a cold start, not a hang). Their own requests that changed
code and were seen to work are the training data; tasks from their
own commits that training has not seen are the score; pi is the agent everywhere (practice, score, use), always
with thinking off.

What the tasks are, how a tier is decided, and why a task is rejected: `references/tasks.md`. Read it before
the first mining result, and whenever the person asks why a task looks the way it does.

## Rules

- **Train on their verified requests; protect the eval instead.** SFT uses every request of theirs that stands
  alone, changed code and was seen to work (checks passed, committed, or ended well with no pushback), one
  request per example, cut at its last edit or passing check. Chat, investigation and follow-ups like "ok now do
  the same for X" are left out. A mined task whose answer
  the training data already holds (its session, or most of the lines it adds) never goes in the eval: scoring
  on it would measure memory. `tasks pick` decides this, after the training data is built.
- **The eval is frozen once the base is scored.** Tasks proved later go to the training pool.
- **Do not run Claude or Codex on the tasks** (it uses the person's Claude plan limits), **and do not read
  sealed tasks** (the score would mean nothing). No model writes or rewrites a task in this hour: tasks, tiers
  and checks are decided by code, from git and the tests.
- **A pass counts if the tests pass and the tests were not touched.** A different fix from the person's is fine.
- **Add no steps beyond the ones below** (the hour has no room).

## 0:00 Ready (1 min)
`status`. Needed: a GPU account (Modal or RunPod), Docker running, at least one repo with a test suite among the repos their
sessions worked in. Missing → say the one fix, wait.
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
1. `train` "SFT on your coding requests" (LoRA rank 32, lr 1e-4, 1 epoch),
2. `tasks` "Tasks from your commits, the eval chosen from ones the training data has not seen" (Docker, free),
3. `eval` "Score the base on your eval" (pi, Docker, the model served on their GPU account),
4. `eval` "Score yours on the same tasks".

Wait for the go-ahead. After it, run every step without asking again.

## 0:06 Two lanes at once
Start both; they do not wait on each other until the pick.

**Lane A, SFT.** `run build` with traces only (default filters). Inspect its diagnostics: examples, the share
ending in a verified edit (verified_edit_share), median assistant turns, loss tokens on edits vs tool work vs
talk, sources (session, teacher, other), how many are windowed, and what was left out, by reason. One line of it.
Then `run train`. Training refuses a set under 30 examples or under 60% ending in a verified edit, before any GPU:
say the numbers and the fix (teacher passes on training tasks, or more of their verified requests); train anyway
only if the person agrees, with `override_data_check` and their reason. When the job ends: steps, loss, cost.

**Lane B, tasks.** `tasks from_history` on every repo their sessions worked in, with `seal=false`, as a job:
newest commits and small merged PRs first, each certified in a temporary copy of the repo on this Mac. One line when it ends: tasks by tier, rejections by reason, how many are graded per test (F2P/P2P), weak (train only, never sealed) and flaky.

## Pick the eval (as soon as both the build and the mining are done)
`tasks pick` (n 30). One line: sealed tasks by tier against the target (15% easy, 70% medium, 15% hard), how
many were left out because the training data holds their answer, and which tier is short (say it; never fill a
tier with generated bugs). Under 15 sealed tasks: say the score will be a rough read.

## Base score (while SFT trains)
`eval version` version "base". When it ends: base X of N, by tier, with how many were ungraded
(infrastructure, not the model). If more than a third are ungraded, stop and `eval doctor`: that is setup.

## 0:40 Score theirs
`eval version` the new version on the same sealed tasks (same `where`). First a canary: the new version and the
base on five training tasks (never sealed), edit rate and tool calls compared. If the new version edits less
than half as often or takes less than half the steps, the sealed eval is not started (no eval is used): say the
canary's numbers and go back to the data check. Otherwise the evaluator rechecks container controls and scores. Then
`eval compare` (before = base).

## 0:50 Result
One line: base X% → theirs Y% on N sealed tasks, cost $C, and whether the gap is bigger than chance at this N
(train/post-train references/eval.md). Then the same by tier: easy, medium, hard. Fixed tasks next to
regressed ones. Then `opentrain model connect pi` so they can use it now. If it did not beat the base:
`eval doctor`, name the one change most likely to help, and stop. The hour is up.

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
| Most tasks left out as seen in training | Their commits were written by the agents we trained on; say it, the eval is what is left |
| A tier is empty or short | Name it; the overall score still stands, the tier line says "too few to tell" |
| Most rejections are `instruction` | Their commit messages are terse; the session link fills most. Say it, do not rewrite with a model |
| Most rejections are `environment` | The tests cannot run here: name the repo and the "To fix" command the detail gives (a service to start, an extra to install) |
| Attempts end with no edit | The model stopped early: count them in the result, they are model failures, not setup |
| `run train` refuses the data check | Too few verified edits in their requests: say the share, then sample teacher passes on training tasks and build again, or train anyway only with their agreement |
| The canary stops the sealed eval | The trained model quits before editing: the data taught talk or stopping; look at the build's loss split |

## After the hour (not in it)
RFT on the pool (keep what passes), RL on the pool, mining more repos, web search in the box.
