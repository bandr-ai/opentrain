---
name: goal/hack-hour
description: Hack Hour, or any "my own coding model in an hour". One fixed path: the person's own sessions train a small Qwen with SFT on Tinker, scored before and after on their own sealed tasks with pi, then connected to pi. Use when they say Hack Hour, or started with `opentrain web --hack`.
---

# goal/hack-hour

A fixed path, not a plan to invent. One go-ahead, then run it to the end, one line per step with the clock.
The model is Qwen/Qwen3.5-4B on Tinker (the Trainfile from `opentrain web --hack`): Tinker serves and trains
it, so there is no GPU to start, wait for or stop. Their sessions are the training data; their own sealed tasks
are the score; pi is the agent everywhere (practice, score, use), always with thinking off.

Do not run Claude or Codex on the tasks (it uses the person's Claude plan limits), do not read sealed
tasks (the score would mean nothing), and add no steps beyond the ones below (the hour has no room).

## 0:00 Ready (1 min)
`status`. Needed: the Tinker key, Docker running, at least ~10 sealed tasks. Missing → say the one fix, wait.

## 0:01 Their sessions (5 min, free)
`traces scan`, then `traces import`. One line: sessions, requests that changed code, which repos.
`traces score` (no judge): every request gets a score with reasons. One line: how many go in, how many out
and the top reason, and that they can flip any row in the Data tab.

## 0:06 Sealed tasks (free)
`tasks list`: the sealed tasks they already have. Under ~10: `tasks from_history` on their busiest repo
(limit 15) as a job; it is free and local. Freeze the sealed split before building training data. Say the
score will be a rough read under ~15. Once the split is frozen, container proving and base scoring can
run alongside SFT; never add newly sealed tasks to a comparison after their sessions were trained on.

## 0:10 Data and one go-ahead
`run build` with traces only (default filters). Inspect its diagnostics: source shares, request tags,
turn lengths, masked messages and rendered examples. Leave public data out of this hour: no time to ablate it.
`cook estimate` for SFT on Tinker, then `plan set`, in this order, each with its estimate:
1. `eval` "Score the base on your sealed tasks" (pi, Docker, Tinker),
2. `train` "SFT on your sessions" (LoRA rank 32, lr 1e-4, 1 epoch),
3. `eval` "Score yours on the same tasks".

Wait for the go-ahead. After it, run every step without asking again.

## 0:12 Base score and SFT, side by side
`eval version` version "base" and `run train` (SFT) together; they do not depend on each other.
When the eval ends: base X of N, with how many were ungraded (infrastructure, not the model). When the job
ends: steps, loss, cost. If more than a third of attempts are ungraded, stop and `eval doctor`: that is setup.

## 0:40 Score yours
`eval version` the new version on the same sealed tasks (same `where`). The evaluator rechecks container
controls, runs the five-task behavior check and stops on collapse before spending on the rest. Then
`eval compare` (before = base).

## 0:50 Result
One line: base X% → yours Y% on N sealed tasks, cost $C, and whether the gap is bigger than chance at this N
(train/post-train references/eval.md). Fixed tasks next to regressed ones. Then `opentrain model connect pi`
so they can use it now. If it did not beat the base: `eval doctor`, name the one change most likely to help,
and stop. The hour is up.

## Not in Hack Hour (yet)
Mining from sessions, generated bugs, keep-what-passes, RL. They come after this path has run cleanly.
