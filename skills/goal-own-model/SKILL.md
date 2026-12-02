---
name: goal/own-model
description: The recipe for "build my own coding model": a base open model scored on the person's own sealed coding tasks, post-trained with SFT then RL on their history, and scored again on the same tasks. Load it for "build my own Claude Code", "my own coding model", "Hack Hour", or any base → train → prove run on their coding work.
---

# goal/own-model

The arc is the product: **the base model on their sealed tasks (low) → SFT on their history → RL
on their tasks → the same sealed tasks again (higher)**. Every number comes from real tests on
tasks from their own sessions and commits. Keep the person watching the live panel; say where you
are in a line, decide everything that is not theirs.

## 0. Setup (free)
`status`. No Trainfile → `init`. `trainer_set` trainer `modal`, base model `Qwen/Qwen3.8-27B`
unless they named another. Budget: what they said, else $30.

## 1. Read the history (free, local)
`traces_scan`, then `traces_import`. One line: sessions, how many changed code, in how many repos.
OpenTrain's own logs are left out automatically.

## 2. Mint short tasks (free, local)
`tasks_from_history` (every repo their sessions worked in, each once; commits that changed code and
tests, answer at most 100 lines) and `tasks_mine` (sessions), as jobs, one after the other. Both stay on
this machine. Do not pass `rewrite: true` unless the person agreed to send their commit diffs to Claude. The tests decide
every task: the reference passes, doing nothing fails. The sealed set is the newest ~30% of each
repo's tasks, so training and test share codebases; judged tasks are training only, never sealed.
One line: tasks per repo, how many sealed. Under ~15 sealed tasks: say the score will be a rough read
and offer `tasks_from_history` with a larger `limit` or `max_lines` 150 before carrying on.

## 3. Boxes
Each attempt runs in a copy of the repo at the task's start with no git history (the answer cannot be
read from `git log`), with the repo's own venv / node_modules linked in. It still runs on this machine
as the person; say so if they ask how isolated it is.

## 3c. The run's recipes
`recipe_set` before the plan. Data recipe: a short name, the sources (their own sessions: their
agent's real work on their code, kept only when the session ended well), what is left out and why (sealed tasks' files, sessions
that did not end well), the size you aim for. Training recipe: the method (SFT first; then a
keep-what-passes round), the base model, the settings that matter (epochs, rank, learning rate) and
why. Change them with `recipe_set` when the evidence says to, and say why.

## 4. The plan (their one money stop), before anything runs on a GPU
Every paid or long job is a plan step, the smoke test included: a `sample_run` or `eval_request` before
the plan is approved is refused. `plan_set` recipe `own-model`, one step per job, each with its estimate
from `train_estimate`, in this order: `sample_base` "Smoke test: base on 3 tasks" (minutes, cents: it
proves the setup before the big steps), `rewrite` "Clearer task instructions" (only if the instructions
read like commit messages; it sends commit diffs to Claude, say so in its note), `eval` "Score the base",
`train` "SFT", `sample_version` + `train` "Keep-what-passes round", `eval` "Score again". They drop what
they don't want and approve once.

No Claude (or Codex) runs on the tasks by default. Their history already is the frontier at work: every
task came from a session where their agent did the job on their code, and those sessions are the
training examples. The reference for "how good is the frontier here" comes from that same history: of
the sessions behind these tasks, how many ended well (kept, not pushed back or stopped). Call it "how
your agent did on this work, from your history", never a measured score, and never run a frontier
baseline on the sealed tasks. Rerunning Claude on dozens of tasks costs no dollars but eats the user's
Claude plan limits (a full task set can use up hours of them). Add a `sample_frontier` step only when
they ask for more examples than their traces give, or the traces are too few to train on (say how few):
then a handful of tasks (10 at most), n 1, and its note says it uses their Claude plan's limits.

## 4b. The smoke test, the plan's first step
`sample_run` teacher `base`, n 1, on 3 training tasks from different repos. It proves the model serves,
the loop runs, the boxes build and the tests grade. Read the result, not only the count: if no attempt
edited a file, or they all ended `out_of_tokens`/`model_error`, it is a setup problem: `attempt_show`
one, say what you found and the fix, and stop there. A 0/3 with real edits is fine for an untrained base.
Then, in order: `tasks_rewrite` if that step is kept (before anything is scored, so every model sees the
same instructions), `eval_request` the untrained base on the sealed tasks (the number training has to
beat), and `sample_run` the teacher on a few training tasks only if they added that step.

## 5. SFT
`data_build` (their trace examples, plus Claude's shortest verified passes if they added that step), then
`job_start` method `sft`. One line when it ends: steps, loss, cost.

## 6. Reinforcement round (keep what passes), if it is in the approved plan
`sample_run` teacher = the SFT version (e.g. `v1`), n 4, on the training tasks: the trained model's own
attempts, each checked by the tests. `data_build` keeps, per task, the shortest pass from each model
(the model's own, and Claude's if any), then `job_start` trains the next version from the base on that larger set. Call it "a reinforcement
round (keep what passes)". Multi-turn GRPO in boxes is not built yet; do not call this GRPO.

## 7. Prove
`eval_request` the trained version on the same sealed tasks, then `eval_comparison` (before =
the base). The page is the answer: base vs trained, pass rate, cost per task, time.
`version_propose` if they want it live; the gate decides. End with one line: base X% → yours Y%
on N sealed tasks, cost $Z, and whether the difference is bigger than chance at this N.

## Never
- Train on sealed tasks or read them. Never report a gain the sealed tasks did not show.
- Ask anything the steps above already decide.
