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

## 2. Mint tasks (free, local)
`tasks_mine` (sessions) and `tasks_from_history` (each repo's commits), as jobs, in parallel.
`tasks_list` and `status` for the split: the newest tasks are sealed for the final score.
Say how many tasks each source gave and how many are checked by tests vs a judge. Under ~10
sealed tasks: say plainly the score will be a rough read, and carry on.

## 3. Boxes — not built yet
Tasks still run against the person's own repo copy. Say so in one line if they ask whether the
score can be trusted; do not claim isolation the run does not have.

## 4. Baseline (their one money stop)
Make the plan page (`artifact_make`, kind `recipe_plan`, a `flow` block: baseline, SFT, RL round,
final score, each with cost and minutes from `train_estimate`) with `decision.approves` covering
spend, upload and job.start for the whole run. On "Run it": `eval_request` the untrained base on
the sealed tasks, and `sample_run` the teacher on the training tasks (Claude's verified passes,
for SFT). Show the base score in one line: it is the number training has to beat.

## 5. SFT
`data_build` (Claude's shortest verified pass per task, plus their trace examples), then
`job_start` method `sft`. One line when it ends: steps, loss, cost.

## 6. RL
Multi-turn RL in boxes is not built yet. Run the stand-in, which is on-policy and test-checked:
`sample_run` the SFT version on the training tasks (4 tries each), `data_build` from the passes,
`job_start` again from the SFT version. Call it "a reinforcement round (keep what passes)".

## 7. Prove
`eval_request` the trained version on the same sealed tasks, then `eval_comparison` (before =
the base). The page is the answer: base vs trained vs Claude, pass rate, cost per task, time.
`version_propose` if they want it live; the gate decides. End with one line: base X% → yours Y%
on N sealed tasks, cost $Z, and whether the difference is bigger than chance at this N.

## Never
- Train on sealed tasks or read them. Never report a gain the sealed tasks did not show.
- Ask anything the steps above already decide.
