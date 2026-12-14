# Micro RL rehearsals (`recipes/backends/modal_rl.py`)

In the app, RL on the model's own attempts at verified coding tasks is the `run rl` step: one recipe (`recipes/backends/agent_rl.py`) on Modal or Tinker, whichever the project trains on. It goes through the plan, the approvals and the optional GPU budget. Each round is a few small updates (one per task by default, `updates_per_round`), the learning rate warming up over the first round (`warmup_rounds`); an attempt that ran out of time counts as a fail (`timeouts: fail`, as evals count it) or is left out (`skip`), for every task or per task. Check its log for rewards and advantages. Zero variation means no update.

The standalone engineering commands below are for isolated rehearsals. They bypass the chat budget and have a different evaluation path.

## Modal rehearsal with Qwen3.5-4B

Use this branch in a clean virtual environment with Docker, uvx and Modal configured. The example assumes a **dedicated** OpenTrain project state with four training folders under tasks/ and four separate validation folders under validation/. Choose tasks with passing reference and failing no-op controls, different target files across the two sets and no overlap with sealed tasks. Never move sealed tasks to training. Use only project data you may send to Modal.

This starts paid compute on your account outside the chat budget. The commands below use a separate Modal app for serving. One rehearsal at a time per account with this app name. The scoring script reports one attempt per validation task. It does not promote a model.

```sh
uv sync --extra dev --extra modal
source .venv/bin/activate
export OPENTRAIN_TRACE_CAPTURE=0 OPENTRAIN_MICRO_SERVE=1
export OPENTRAIN_MODAL_STATE="${STATE:?absolute path to dedicated project state}/deployments.json"
docker info >/dev/null && modal app list
python -m opentrain.recipes.backends.modal_rl --state "$STATE" \
  --rounds 1 --tasks-per-round 4 --attempts 2 --efficiency 0.2 --workers 2 --learning-rate 0.00003 \
  --lora-rank 32 --train-gpu H100 --where docker
```

This command is the short live preset. In the rehearsal, the first two graded attempts per task were taken from a four-attempt base run. A fresh two-attempt run can sample different trajectories. Use --attempts 4 --efficiency 0 for the binary test-reward variant. Both presets start from the unmodified base. The output length penalty only applies to passing attempts.

Start the base score during rollouts in a second shell with the same virtual environment and exports. Once training registers an adapter, use its Modal job ID for the second score. Check that both scored four tasks.

```sh
python scripts/micro_score.py "$STATE"
python scripts/micro_score.py "$STATE" "${ADAPTER:?Modal job ID}"
```

If every group is flat, the command exits nonzero. To reuse the same base rollouts after a failed update, select the matching ot-* directory name from "$STATE/tmp/harbor". Verify this is the Qwen3.5-4B base job, with no adapter. Inspect the dry run first. Adding --train starts a paid update. No new sampling is done.

```sh
python scripts/micro_update.py "$STATE" "${JOB:?ot-* folder name}" --k 4 --bonus 0
```

The efficiency experiment uses --k 2 --bonus 0.2. This takes the first two graded attempts in start order per task. Failure receives zero. A pass earns 1 minus 0.2 times the output length divided by 8192, capped at a deduction of 0.2. The policy update centers rewards per task. Training logs call the underlying optimizer sft because the signed, masked loss uses that backend. The signed weights come from model samples scored by tests.

After all jobs finish, stop only your dedicated serving app using the exact ID shown by modal app list. Serving is billed separately. Keep adapters on the Modal volume.

## Rehearsal on 12 December 2026

Four generated bugs for training and four different generated bugs for validation, all from one Python repo. Mutations changed comparisons, removed statements or replaced return values. The unchanged implementation passed and the broken version failed the checks. These were repo tasks, without Claude session reconstruction or teacher data.

| Policy | First validation pass | Output tokens across four attempts | Sum of agent seconds |
|---|---:|---:|---:|
| Qwen3.5-4B | 3/4 | 20,021 | 423 |
| v1 with efficiency 0.2 | 4/4 | 19,463 | 467 |
| v2 with binary rewards | 4/4 | 27,995 | 669 |

Both adapters were independently trained from the same base. On two additional attempts at the task that changed, the base passed once and v1 passed neither. Including the initial attempt, each passed 1/3. V2 was only scored once per task. Concurrent jobs shared resources and a 300-second agent cap. The scores demonstrate the workflow. No reliable gain has been established.

The full four-attempt sampling job took 26 minutes including startup with two local workers. Three tasks passed 4/4. The fourth passed 1/4 with three test-confirmed zeros after agent timeouts. An early runner incorrectly discarded the timeouts. Replaying the saved trials with corrected handling produced the binary update. V1 used six traces from three pairs of passes. V2 used the four attempts on the single mixed task. The H100 updates took about 2.5 and 1.8 minutes with estimated update costs of $0.17 and $0.13 respectively. Serving, validation and a failed L40S update are additional. The new CLI reward code reproduced both saved training inputs offline. The two-attempt preset has not been timed independently end to end.
