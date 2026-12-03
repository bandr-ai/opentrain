# Debug: a broken run, a weak run, or noise

Read from skill train/post-train when a run ends short. `run_doctor` reads what was recorded and
returns findings, most likely cause first. A broken setup explains every number after it, so fix it
before reading anything else. Structure after the tinker-cookbook research and debug skills.

## Three verdicts

| Verdict | What it means | What you do |
| --- | --- | --- |
| **Broken** | nothing about the model was measured: it could not act, the job died, the reward lied | fix the cause; re-run the same step on the same tasks; spend nothing new until it works |
| **Noise** | the gap is inside the interval at this many sealed tasks | grow the sealed set; do not research, promote or change the recipe on this gap |
| **Weak** | the run worked and the score did not move (or fell) beyond noise | one change, written down; research/after-failure if the obvious one is used up |

## Doctor findings, what they look like, the fix

| Finding (kind) | Looks like | Fix |
| --- | --- | --- |
| setup_broken (setup) | no attempt edited a file, or every one ended in a model error or crash | read one attempt (`attempt_show`), curl the endpoint, check the tool parser; 3-task smoke (`sample_run` with 3 `task_ids`, n 1) until attempts edit files |
| format_mismatch (format) | many calls to unknown tools, arguments that are not JSON, calls written as text | train and serve in pi's format (`data_build` renders it); check the server's tool parser matches the student |
| out_of_tokens (budget) | a third or more of attempts hit the per-turn token cap, often while thinking | raise the turn cap or turn thinking off; trim long tool outputs in the data recipe (max_chars) |
| max_steps (budget) | attempts use every step without finishing | read two: looping is a trajectory problem; steady progress means raise the step limit before training |
| timeouts (infrastructure) | half or more of the attempts time out together | lower concurrency or a faster GPU; check the server's KV cache; re-run the same tasks |
| job_failed (infrastructure) | the training job failed, was cancelled, or cost over 1.5x its estimate | read `job_logs`; resume or relaunch the same recipe after fixing the cause |
| flaky_tests (verifier) | the same patch, or the reference, both passes and fails a task | `tasks_prove` those task ids; drop what stays flaky before building data or scoring |
| within_noise (noise) | base vs trained interval includes zero | the eval.md tables: how many sealed tasks the gap needs |
| regressed (overfit) | the trained version lost sealed tasks the base passed | fewer epochs or a lower rate; decontaminate; check pass-to-pass tests still run (`tasks_lint`) |
| flat_after_training (data) | loss fell, the sealed score did not move | more and more varied training tasks (`tasks_generate`), a mix closer to the sealed tasks, then keep-what-passes |
| trajectory_patterns (data or verifier) | loops, long runs with no edits, re-edits, own happy-path tests, passes that edited tests | skill train/trajectory-audit on the example ids; keep such attempts out of training data |

## Reading the training curve (SFT)

- **Loss NaN or exploding in the first steps**: learning rate too high or broken examples. Halve the
  rate; decode three examples and read them.
- **Loss flat from step one**: rate far too low, or the loss mask covers nothing (every assistant turn
  past max tokens is refused outright; a partial cut silently drops late turns). Check examples and
  their lengths against the cap.
- **Loss near zero within the first epoch** on a few hundred examples: memorising. Expect regressions;
  fewer epochs or more data. (Support tickets: 0.41 → 0.001 on 54 rows, and it still generalised
  because the task was tiny; agent traces will not be so forgiving.)
- **Loss falls, sealed score flat**: the data does not teach what the sealed tasks test. See
  flat_after_training.
- Exact loss values depend on the tokenizer and the mix; compare a curve with the previous run's on
  the same data, not with a fixed number (starting point, sweep it).

## Reading a keep-what-passes or RL round

- **No passes on most training tasks**: the student is too weak for its tasks. Bigger student, easier
  (generated) tasks, or more SFT first; a round with nothing kept teaches nothing.
- **Every task passed n of n**: the tasks are too easy; the round only teaches shorter paths.
- **Reward rises, sealed score does not**: reward hacking or overfitting the training tasks. Look for
  passes that edited tests (passed_after_editing_tests) and read the patches.
- **Length grows while reward is flat**: looping or over-checking. Audit the long ones; DeepSWE masks
  episodes that hit the caps rather than training on them.
- **Accuracy drops after several good iterations**: check the sampler first. Golubev et al. traced
  such a drop to top_k / min_p turned on in vLLM, which biases the policy gradient; sample at
  temperature 1.0 with no extra filters.
- **A group where every rollout gets the same reward has zero advantage**: filter those tasks (DAPO's
  dynamic sampling) instead of spending compute on them.

## Before calling a run weak

1. `run_doctor` shows no setup, format, budget, infrastructure or verifier finding.
2. The smoke test passed: attempts edit files and reach the tests.
3. The gap is outside noise (eval.md), or a tie is the honest result at this N.
4. You read at least two failed attempts and one passing one.

Only then change the recipe, and only one thing. When the obvious changes are used up (more data,
keep-what-passes, a bigger student, one rate sweep), follow research/after-failure.

## Sources

- src/opentrain/doctor.py: the rules, thresholds and next steps quoted above.
- tinker-cookbook skills/research/SKILL.md (monitoring) and skills/debug.
- Golubev et al. (2025), arXiv:2508.03501; Agentica and Together AI, DeepSWE (2025);
  Yu et al., DAPO (2025), arXiv:2503.14476.
- docs/RECIPES.md: the support-ticket and MedQA runs.
