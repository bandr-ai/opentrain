# RunPod

OpenTrain trains and serves on GPU pods in your RunPod account. Code:
`src/opentrain/recipes/backends/runpod_backend.py` (the worker and the client) and `runpod_agent.py` (runs
inside the pod).

## Auth

Any of:
- `/connect runpod`, or `opentrain login runpod` (sign in through the browser)
- `RUNPOD_API_KEY`
- the key RunPod's own CLI keeps in `~/.runpod/config.toml`

The pod is given your key in its environment, visible only to your account, so it can delete itself.

## What OpenTrain starts

| Thing | Pod name | GPU |
| --- | --- | --- |
| A training job | `opentrain-<job id>` | community cloud first, then secure; the GPUs that hold the run, by published peak until two are measured, then by measured $ x minutes, unless one is chosen |
| A model server | `opentrain-serve-<model>`, or the training pod kept after success | the GPUs that hold the model, highest published peak first, unless `serve gpu` is set |

Image: `vllm/vllm-openai:v<SERVE_VLLM>` (the vLLM in `recipes/models.py`, the one Modal serves with), 80 GB
disk, no network volume. peft and transformers are pinned at boot to the Modal images' versions.

## Lifecycle

**Training.**
- **Create:** the pod id goes into the job file (`pod`) and `gpus.json`.
- **While training:** the worker follows the agent's events.
- **Failure, cancel, a stop the person asked for, or SIGTERM to the worker:** the pod is **terminated**
  (`DELETE /v2/pods/{id}`), not stopped. A stopped pod still bills for its disk.
- **Success:** the adapter is downloaded and the same pod starts serving it. It is recorded as a
  serving pod and deletes itself when idle.
- **Termination is checked:** 204 means deleted, 404 means already gone. Anything else is retried
  twice, then logged as possibly still billing.
- **Worker dead:** the next status check, or a cancel, terminates the pod from the server.

**Serving.** RunPod pods do not scale to zero.
- **Agent watchdog:** the agent in the pod deletes its own pod after `OPENTRAIN_RUNPOD_IDLE` seconds
  with no request while not training (default 900), and after `OPENTRAIN_RUNPOD_MAX_HOURS` (default
  12) in any case.
- **Failed start:** if a new serving pod fails to start, is cancelled or is stopped, it is deleted.
- **What OpenTrain tells you:** a job that used the pod ends its log with how long it stays up and
  its price per hour.

## Saves and resuming

- **Where:** in the pod's work folder, `/work/adapters/<job>/checkpoints/step-<n>`, every 50 steps or 15
  minutes (newest 2 kept; `extra.checkpoint_*` changes it). They live as long as the pod does.
- **The time limit:** a pod ends itself after `OT_MAX_HOURS` (12). Training is told the hours left and
  saves and stops before then, so the adapter is downloaded rather than lost. A run estimated at over 80%
  of the limit is refused at launch.
- **No resuming:** a failed or cancelled job's pod is deleted, and its saves with it, so RunPod jobs are not
  offered as something to resume and `extra.resume_from` is refused. Train on Modal to keep saves on a volume.

## Billing

From RunPod's [pricing](https://docs.runpod.io/pods/pricing) and [manage pods](https://docs.runpod.io/pods/manage-pods) docs:
- Pods bill per second for compute and storage.
- Stopping a pod releases the GPU but keeps billing its volume disk. Terminating ends all billing.
- Pods stop automatically when the account balance reaches $0. Pods without a network volume are
  terminated, and their data is lost.

OpenTrain's estimates use `HOURLY` (community-cloud list prices). The pod's own `cost` from RunPod is
what the job records.

## Check that nothing is running

```bash
opentrain gpus                            # OpenTrain's view, with $/hour
runpodctl pod list                        # RunPod's CLI
curl -H "Authorization: Bearer $RUNPOD_API_KEY" https://api.runpod.io/v2/pods    # the API (GET /v2/pods)
runpodctl pod delete <pod-id>             # terminate one
```

## Known failure modes

| What happens | What OpenTrain does |
| --- | --- |
| A DELETE fails (network, 5xx) and the error used to be swallowed | Retries twice, checks for 204/404, and logs a failure with `opentrain gpus --stop` |
| The worker dies after the pod is created | The status check or cancel terminates it; the agent also deletes an idle pod after 15 minutes |
| No capacity for a GPU | Tries each GPU type in community, then secure cloud; reports every refusal |
| Balance too low (402) | Fails at once with the reason; nothing is created |
| The pod exits while starting | Detected through `GET /v2/pods/{id}`; the job fails and the pod is deleted |
