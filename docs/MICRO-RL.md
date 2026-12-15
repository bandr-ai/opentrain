# RL on coding tasks, one update at a time (`rl_update`)

RL on the model's own attempts at verified coding tasks is two building blocks the agent drives, through the
plan, the approvals and the optional GPU budget:

- `run sample` (`sample_run`): pi attempts training tasks in each task's own container with the base or a
  trained version; the task's tests score each attempt. Its result names the tasks that came out both passing
  and failing, the only ones RL learns from, and the job id of the batch.
- `run rl sample=<job>` (`rl_update`): one update from that batch, starting from the weights that made it (the
  base, or that version with its optimizer), on Modal (OpenTrain's own loop, `gpu_train`) or Tinker
  (`harbor_rl.run_update`). Registers a version.

The agent decides how many rounds, which tasks, how many attempts, how timeouts count and when to stop, from
what each round showed (`skills/post-train/references/recipes.md`, "Driving RL rounds"). A batch with no
mixed task trains nothing and says so.

## A rehearsal with Qwen3.5-4B

Use a dedicated OpenTrain project with four training tasks and four separate validation folders. Choose tasks
whose reference passes and whose no-op fails, different target files across the two sets and no overlap with
sealed tasks. In the chat: sample the base (n 4), update from that batch, sample the new version on the same
tasks, and score both on the validation folders:

```sh
python scripts/micro_score.py "$STATE"
python scripts/micro_score.py "$STATE" "${ADAPTER:?Modal job ID}"
```

To rehearse an update on a past batch without sampling again, give `rl_update` that batch's sampling job id:
each saved attempt records the job that made it.

## Rehearsal on 12 December 2026

Four generated bugs for training and four different generated bugs for validation, all from one Python repo. Mutations changed comparisons, removed statements or replaced return values. The unchanged implementation passed and the broken version failed the checks. These were repo tasks, without Claude session reconstruction or teacher data.

| Policy | First validation pass | Output tokens across four attempts | Sum of agent seconds |
|---|---:|---:|---:|
| Qwen3.5-4B | 3/4 | 20,021 | 423 |
| v1 with efficiency 0.2 | 4/4 | 19,463 | 467 |
| v2 with binary rewards | 4/4 | 27,995 | 669 |

Both adapters were independently trained from the same base. On two additional attempts at the task that changed, the base passed once and v1 passed neither. Including the initial attempt, each passed 1/3. V2 was only scored once per task. Concurrent jobs shared resources and a 300-second agent cap. The scores demonstrate the workflow. No reliable gain has been established.

The full four-attempt sampling job took 26 minutes including startup with two local workers. Three tasks passed 4/4. The fourth passed 1/4 with three test-confirmed zeros after agent timeouts. An early runner incorrectly discarded the timeouts; how a timeout counts is now the update's `timeouts` setting. V1 used six traces from three pairs of passes. V2 used the four attempts on the single mixed task. The H100 updates took about 2.5 and 1.8 minutes with estimated update costs of $0.17 and $0.13 respectively. Serving, validation and a failed L40S update are additional. The rehearsal ran under the older fixed-rounds runner, since replaced by `rl_update`.
