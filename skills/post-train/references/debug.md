# Debug: a broken run, a weak run, or noise

Read from skill train/post-train when a run ends short. `eval doctor` reads what was recorded and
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
| setup_broken (setup) | no attempt edited a file, or every one ended in a model error or crash | read one attempt (`tasks attempt`), curl the endpoint, check the tool parser; 3-task smoke (`run sample` with 3 `task_ids`, n 1) until attempts edit files |
| format_mismatch (format) | many calls to unknown tools, arguments that are not JSON, calls written as text | train and serve in pi's format (`run build` renders it); check the server's tool parser matches the student |
| out_of_tokens (budget) | a third or more of attempts hit the per-turn token cap, often while thinking | raise the turn cap or turn thinking off; trim long tool outputs in the data recipe (max_chars) |
| max_steps (budget) | attempts use every step without finishing | read two: looping is a trajectory problem; steady progress means raise the step limit before training |
| timeouts (infrastructure) | half or more of the attempts time out together | lower concurrency or a faster GPU; check the server's KV cache; re-run the same tasks |
| job_failed (infrastructure) | the training job failed, was cancelled, or cost over 1.5x its estimate | read `jobs logs`; resume or relaunch the same recipe after fixing the cause |
| failed_oom_device (setup) | CUDA's allocator ran out (`torch.OutOfMemoryError`, CUBLAS alloc failed, no memory for the KV cache) | the GPU ladder below, one rung per smoke run |
| failed_oom_host (setup) | the machine's RAM ran out (exit 137, `Killed`, a container memory limit, `Cannot allocate memory`) | the RAM ladder below; a smaller batch on the GPU will not help |
| failed_oom (setup, cause unknown) | "out of memory" or "OOM" with nothing saying which memory | find out which before changing anything: the full error, the trainer's peak GPU memory, the container's limit |
| failed_import, failed_data, failed_auth, failed_timeout (setup) | the job's failing line names packages, a column or format, a refused key, the time cap | the fix the job's failure note gives; then a smoke run (`smoke=true`) before the full run |
| failed_cold_start, failed_refused (infrastructure) | the model server never answered; the server refused (budget, plan, sealed) | read the server's own log and retry once warm; a refusal does not change on retry: explain it |
| needs_smoke_run (setup) | two full training runs failed in a row and no smoke run passed since | `run train` or `run dataset` with `smoke=true`; the full run is refused until one passes |
| flaky_tests (verifier) | the same patch, or the reference, both passes and fails a task | `tasks prove` those task ids; drop what stays flaky before building data or scoring |
| within_noise (noise) | base vs trained interval includes zero | the eval.md tables: how many sealed tasks the gap needs |
| regressed (overfit) | the trained version lost sealed tasks the base passed | fewer epochs or a lower rate; decontaminate; check pass-to-pass tests still run (`tasks lint`) |
| flat_after_training (data) | loss fell, the sealed score did not move | more and more varied training tasks (`tasks generate`), a mix closer to the sealed tasks, then keep-what-passes |
| trajectory_patterns (data or verifier) | loops, long runs with no edits, re-edits, own happy-path tests, passes that edited tests | skill train/trajectory-audit on the example ids; keep such attempts out of training data |

## Out of memory: which memory, then the ladder

First, which memory. CUDA's allocator naming the GPU means GPU memory (the ladder just below). The process killed
(exit 137, `Killed`, a container memory limit) means the machine's RAM: fewer data-loading workers
(`num_workers` 0-2, TOKENIZERS_PARALLELISM=false), stream or shard the dataset instead of loading it whole,
load weights straight to the GPU (`device_map`, `low_cpu_mem_usage`), then more RAM for the container (Modal
`memory=`, a RunPod pod with more RAM). If nothing says which, the cause is unknown: say so, and look before
changing a setting.

GPU memory, in order, one rung per smoke run (`smoke=true`: a few steps on the same GPU, batch and sequence length),
and stop at the first that fits:
1. Halve `device_batch` in the run's settings (4, then 2, then 1). Accumulation keeps the effective batch,
   so the recipe is unchanged.
2. Keep gradient checkpointing on (OpenTrain's loops turn it on; a custom `run command` script must too).
3. Rejection, OPD and RL: lower the sampler's share of the GPU, `vllm_memory` (0.3, 0.25, 0.2), and
   `max_model_len` only down to the longest prompt plus the answer cap (it defaults to `max_tokens`; prompts
   longer than it less `max_new_tokens` are left out, and the job log says how many).
4. The next GPU up in the trainer's list (`gpu` in the settings: L40S, A100-80GB, H100, H200).

Never shorten the inputs or `max_tokens`, and never switch the method to make it fit: the run that then
succeeds is a run of something else. If the ladder runs out, say so with the numbers.

## Which GPU: cost to finish

`cook estimate` on modal lists minutes and dollars to finish on each GPU the run may use, from a passed
smoke run's seconds per step when there is one. A GPU twice the price per hour that trains three times
faster is cheaper and sooner. For a run over about 30 minutes, put its `preflight` line (cheapest and
fastest) in the plan step's note, so the person can pick; otherwise take the pick and say which.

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

1. `eval doctor` shows no setup, format, budget, infrastructure or verifier finding.
2. The smoke test passed: attempts edit files and reach the tests.
3. The gap is outside noise (eval.md), or a tie is the honest result at this N.
4. You read at least two failed attempts and one passing one.

Only then change the recipe, and only one thing. When the obvious changes are used up (more data,
keep-what-passes, a bigger student, one rate sweep), follow research/after-failure.

## Sources

- src/opentrain/recipes/doctor.py: the rules, thresholds and next steps quoted above.
- tinker-cookbook skills/research/SKILL.md (monitoring) and skills/debug.
- Golubev et al. (2025), arXiv:2508.03501; Agentica and Together AI, DeepSWE (2025);
  Yu et al., DAPO (2025), arXiv:2503.14476.
- docs/RECIPES.md: the support-ticket and MedQA runs.
