---
name: goal/hack
description: Hack Hour, one hour from a person's coding history to their own small model with proof. Personal tracks from their traces, the frontier and the base model scored on them, a quick SFT then a short GRPO run, and a scoreboard. Load it for "build my own Claude Code", "Hack Hour", or any one-hour personal-model run.
---

# goal/hack

The person has an hour, their own coding history, and about $30 of their own Modal credit. They want
to see a small open model they trained on their history next to Claude, scored honestly. Keep the whole
run inside the hour; say where you are against the clock in the live panel, not in long replies.

## The plan (minutes are targets)

1. **0–5, read the history (free, local).** `traces_scan`, then `hack_tracks`. It builds two datasets
   from their traces, with OpenTrain's own logs left out:
   - `hack-files`: given a request, the files it edits. Scored by overlap (F1).
   - `hack-command`: given a request and the steps so far, the next workflow command (tests, build,
     git, deploy). Scored by exact match, half credit for the right tool.
   The newest sessions are the sealed test. Say in one line how many rows each track has.
2. **5–15, the baselines.** `dataset_eval` each track's sealed test with the frontier they use (their
   Claude login, free on their plan) and with the untrained student on Modal. This is the bar.
3. **One approval for the rest.** Make a plan page (`artifact_make`, a `flow`: train, RL, score, each
   with cost and minutes) with `decision.approves` covering upload, spend and job.start for the whole
   run. Stay well inside their budget; leave a margin for a second try.
4. **15–35, SFT.** `dataset_train` method `sft` on both tracks' training rows, LoRA, the student below.
5. **35–50, GRPO.** `dataset_train` method `rl` from the SFT version, with each track's grader as the
   reward. Short: the point is a rising reward curve the person can watch.
6. **50–60, proof.** `dataset_eval` the trained version on both sealed tests, then `eval_comparison`
   for the scoreboard page: base, frontier, theirs, with score, cost per 1,000 answers and speed.

## Choices already made (do not ask)

- Student: `Qwen/Qwen3.5-4B` on Modal. A smaller one only if the budget or time forces it.
- If a track has fewer than 30 test rows, say so in a line: the score is a rough read, not proof.
- If their history is thin (under ~50 training rows on both tracks), say so and continue anyway.
- Never put held-out rows in training. Never claim a win the sealed test did not show.

## What to say

One or two lines per step. The live panel shows jobs, curves and cost. The scoreboard page is the
answer: end with one line on what beat what, by how much, and what it cost.
