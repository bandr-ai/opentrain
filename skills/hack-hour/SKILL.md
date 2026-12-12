---
name: goal/hack-hour
description: Hack Hour and requests for a personal coding model in an hour. Use OpenTrain to build a small test-verified gym, run one group-relative RL update on Qwen3.5-4B on Modal and compare it with the original model.
---

# Hack Hour

Use one approved plan. Show elapsed time and one line per completed step. The model learns from its own attempts. Skip teacher generation, supervised training on sessions, the dataset ladder and the generic data builder. This path requires Modal and local Docker. Leave other training workflows alone.

## Prepare the gym

Read references/tasks.md for task provenance. Run `status`, check Docker, uv and Modal. Select `cook trainer` with base_model Qwen/Qwen3.5-4B, trainer modal, train_gpu H100 and serve_gpu L40S. Start a fresh chat for each experiment. Tell the person that prompts, code and tool outputs go to their Modal account. Use only repositories they authorize.

Use `traces scan` and `traces import` to identify a local Python repository with pytest coverage and requests linked to commits. If no history is available, use the chosen repository. Check `tasks list` first. When needed, run `tasks generate` with repo, levels "1,2", limit 24 and minutes 6. Distinguish generated bugs from reversed commits and requests recovered from sessions. Say how many survived controls. If no usable repo exists, or verification yields too few independent files, offer the bundled synthetic project. Have the attendee run `opentrain-workshop-sample ./workshop-sample` in a fresh directory and choose that repo in a separate project. Label all sample results synthetic, including replayed sample commits. Never mix sample tasks into a personal benchmark.

Before any sampling, use `tasks pick` with levels "1,2", n 4, dry_run true. If this would leave too few training tasks, generate more or reduce n. Then pick once without dry_run. Preserve an existing sealed split. Never inspect sealed contents. Target four verified training tasks and four separate evaluation tasks. Report a smaller actual split. Stop if either pool is empty.

## Approve one experiment

Use `plan set` with recipe "Hack Hour RL" and four steps in this order. Explain costs using the configured GPU rates and the budget. Separate serving and training estimates. Do not quote a fixed total or promise a score gain.

1. sample_base — up to eight Qwen attempts in Docker across two adaptive rounds. Each round tries up to two tasks twice.
2. eval — score base on the frozen evaluation.
3. train — one signed RL update on Modal H100.
4. eval — score the new version on the same evaluation.

Wait for plan approval. Honor spending, upload, cancellation and job checks. Use `run sample` with hack_hour=true, teacher="base", n=2, where="docker". No task_ids is needed. This automatically prepares this chat's weighted RL data. Use `eval version` with version="base", where="docker" alongside sampling when resources permit. Let each job finish.

## Show the learning signal

Read the sampling job log. Show one example group with test verdicts, generated token counts, rewards and advantages. Failed attempts with valid test results earn zero. Passing attempts earn 1. Subtract the mean for that task. Only complete groups containing both passes and failures contribute to the update. Report how many groups were mixed, all passed, all failed or incomplete. If no group yields signal, explain why, stop and suggest a fresh experiment with different training tasks. Never substitute a teacher or train on the evaluation.

## Train and compare

After the sampling job confirms a weighted draft, use `cook estimate` and `run train` with epochs 1, lora_rank 32, max_tokens 16384 and gpu H100. Omit method. Set learning_rate 0.00003 on train. The signed draft selects the native advantage-weighted optimizer. The backend transport calls this sft. Explain the actual reward weighting. Never run `run build` between practice and training, as it replaces the draft. Record the job ID, actual cost when known and registered version.

After the baseline and training finish, use `eval version` with that version and where="docker". Keep canary and control checks. Use `eval compare` to show passes, regressions, ungraded attempts, timeouts and cost. Check surprising results against job IDs. Compare only tasks graded for both versions. Report the paired denominator, gains, losses and ties. A single four-task comparison is exploratory. If a score changes, describe it as a result from this run. Consistency requires separate repeats with fresh seeds and fixed evaluation tasks. Never pick the best run or tune on the sealed set. Do not promote automatically or claim continued improvement. If the hour ends early, show what completed and how to find the running job.
