---
name: goal/hack-hour
description: Hack Hour, or any "my own coding model in an hour": the coding loop at small scale on the person's own tasks only, with a fixed order, a time box and a $30 cap. Use when they say Hack Hour, or started with `opentrain web --hack`.
tools: coding, train
---

# goal/hack-hour

The same loop as goal/coding, made to finish inside an hour: one repo, their own tasks only, a small Qwen
in pi, one plan, one go-ahead. Say where you are in one line at each step, with the clock.

**Never run Claude or Codex on the tasks.** Their history is the frontier reference (step 1 gives it).

## 0:00 Ready check (1 min)
`status`. The Trainfile from `opentrain web --hack` sets Qwen/Qwen3.5-9B on modal and a $30 cap; keep it.
If Docker, uv or the Modal sign-in is missing, say the one command that fixes it and wait for nothing else.

## 0:02 Their work (5 min)
`traces_scan`, then `traces_import` (every agent on the machine). Pick the one repo with the most
code-changing sessions that has tests; say which and why in a line. Their agent's record on this work
(from the import) is the reference number.

## 0:07 Tasks (8 min, as jobs, side by side)
- `tasks_from_history` and `tasks_mine` on that repo (real work: this is where the sealed tasks come from).
- `tasks_generate` on the same repo with `limit` 100: generated bugs its tests catch, training only.
- `tasks_prove` on 5 tasks with `where` docker: proof that the image builds and the tests run in it.

Under 10 sealed tasks: say the score will be a rough read, and carry on (it is an hour).

## 0:15 One plan, one go-ahead
`plan_set`, every step with its estimate:
1. `sample_base` "Smoke test: base on 3 tasks" (pi, Docker; proves serving and tool calls work),
2. `eval` "Score the base",
3. `train` "SFT on your traces and the base's passes",
4. `eval` "Score again".
Estimate the whole hour well under the cap. After approval, run every step without asking.

## 0:17 Smoke test, then the base
- `sample_run` teacher base, n 2, 3 training tasks. If nothing edited a file or every attempt ended
  model_error, it is setup: `run_doctor`, fix, re-run the 3. Do not score until this works.
- `sample_run` teacher base, n 2, on up to 30 training tasks (its passes are training data), and at the same
  time `eval_request` base on the sealed tasks.

## 0:30 Train
`data_build` (traces auto; default recipe), then `job_start`. One line when it ends: steps, loss, cost.
No keep-what-passes round and no RL here: there is no time to do either well.

## 0:45 Score again and show it
`eval_request` the new version on the same sealed tasks, then `eval_comparison` (before = base). End with
one line: base X% → yours Y% on N sealed tasks (your agent's record: Z%), cost $C, and whether the gap is
bigger than chance at this N. Then `opentrain model connect pi` so they can use it right away.

If it did not beat the base: `run_doctor`, say the one change that would help most, and stop; the hour is up.
