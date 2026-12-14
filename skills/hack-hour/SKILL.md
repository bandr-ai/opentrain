---
name: goal/hack-hour
description: Hack Hour and requests for a personal coding model in an hour. Use OpenTrain to build a small test-verified gym from the person's own repo (Python, TypeScript/JavaScript, Go, Rust or Java), run rounds of group-relative RL on Qwen3.5-4B on Modal and compare it with the original model on sealed tasks.
---

# Hack Hour

Use one approved plan. Show elapsed time and one line per completed step. The model learns from its own attempts, rewarded by the repo's tests. Skip teacher generation, supervised training on sessions, the dataset ladder and the generic data builder. This path needs Modal; making tasks from a non-Python repo also needs local Docker. Leave other training workflows alone.

## Prepare the gym

Read references/tasks.md for task provenance. Run `status`, check uv and Modal, and Docker when the repo is not Python. Select `recipe trainer` with base_model Qwen/Qwen3.5-4B, trainer modal, train_gpu H100 and serve_gpu H100. Start a fresh chat for each experiment. Tell the person that prompts, code and tool outputs go to their Modal account. Use only repositories they authorize.

Use `traces scan` and `traces import` to find a repo they worked on with Claude Code that has tests: Python (pytest), TypeScript/JavaScript (vitest or jest), Go, Rust (cargo) or Java (Maven or Gradle). Requests linked to commits make the best tasks. If no history is available, use the repo they choose. Check `tasks list` first. When needed, run `tasks generate` with repo, levels "1,2", limit 40 and minutes 10. Distinguish generated bugs from reversed commits and requests recovered from sessions. Say how many survived controls and the language. If no usable repo exists (no tests, another language, or too few tasks), offer a bundled synthetic project in their language: have them run `opentrain-workshop-sample ./workshop-sample --language <python|typescript|go|rust|java>` in a fresh directory and choose that repo in a separate project. Label all sample results synthetic, including replayed sample commits. Never mix sample tasks into a personal benchmark.

Before any sampling, use `tasks pick` with levels "1,2", n 12, dry_run true. It must leave at least 16 training tasks; if not, generate more or reduce n (never below 8). Then pick once without dry_run. Preserve an existing sealed split. Never inspect sealed contents. Report the actual split.

## Approve one experiment

Use `plan set` with recipe "Hack Hour RL" and three steps in this order. Explain costs using the configured GPU rates and the budget. Separate serving and training estimates. Do not quote a fixed total or promise a score gain.

1. train — `run rl`: 2 rounds (each round of training takes 4 to 17 minutes on Modal, so more do not fit the hour). Round 1 tries up to 16 training tasks 4 times each; this finds the tasks Qwen sometimes solves and makes the first update. Round 2 tries 8 of those tasks 4 times each with the new adapter. One LoRA update per round on an H100.
2. eval — score base on the sealed tasks.
3. eval — score the trained version on the same sealed tasks, at the same time as base.

Wait for plan approval. Honor spending, upload, cancellation and job checks. Start `run rl` with where="modal" and let it finish. Score base only when RL has finished, at the same time as the trained version: attempts share one server and are capped at 300 s, so a model scored while the server is busier passes less, and scoring the two apart would make that look like learning.

## Show the learning signal

Read the RL job log as rounds finish. For each round show: the adapter that sampled it, the pass rate, how many tasks were mixed, all passed or all failed, and one example group with test verdicts, rewards and advantages. Passing attempts earn 1, failures with valid test results (timeouts included) earn 0, and each attempt's weight is its reward less its task's mean, so a task always or never solved teaches nothing. Infrastructure failures are left out. If round 1 finds no mixed task, explain why (the tasks are too easy or too hard for Qwen), stop and suggest generating different tasks. Never substitute a teacher or train on the evaluation.

The per-round pass rate is on training tasks the model is practising, sampled with a changing adapter: show it as the learning curve, never as the result.

## Compare

When RL registers its version, start `eval version` with version="base" and `eval version` with that version, both where="modal", at the same time. Keep canary and control checks. Use `eval compare` to show passes, regressions, ungraded attempts, timeouts and cost. Compare only tasks graded for both versions. Report the paired denominator, gains, losses and ties. Attempts are capped at 300 s, so a model that solves the same bugs in fewer turns passes more: say so when timeouts drop. A dozen sealed tasks is a small sample: describe a change as a result from this run, not a guarantee. Consistency requires repeats with fresh seeds and fixed evaluation tasks. Never pick the best run or tune on the sealed set. Do not promote automatically or claim continued improvement. If the hour ends early, show what completed and how to find the running job.
