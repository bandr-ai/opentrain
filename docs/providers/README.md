# GPU providers and training APIs

What OpenTrain starts on each provider, how it stops it, what bills while it runs, and how to check
that nothing is left running.

| Provider | What OpenTrain starts | Bills | Stops by itself | Page |
| --- | --- | --- | --- | --- |
| Modal | a training app per job; one serving app per base model | GPU-seconds while a container is up | training: when the job ends; serving: 3 idle minutes after the last request | [modal.md](modal.md) |
| RunPod | a pod per training job; a pod per served base model | per second from creation to termination | training: when the job ends; serving: after 15 idle minutes, 12 hours at most | [runpod.md](runpod.md) |
| Tinker | a training or sampling session (no machine) | per token | when the worker exits | [tinker.md](tinker.md) |
| Fireworks | a serverless training session and a sampler (no machine) | per token | on exit; the session expires after 10 idle minutes | [fireworks.md](fireworks.md) |
| Local | a worker process on this machine; `opentrain model serve` | nothing (your hardware) | when the job ends | [local.md](local.md) |

## Rules every provider follows

1. **Every way out stops the GPU.** Success, failure, cancel, a stop asked by the person, and a worker told to stop
   (SIGTERM) all run the same teardown. The job log ends with `GPU released: ...`, or says the GPU
   may still be billing and how to stop it.
2. **What OpenTrain starts, it records.** `~/.local/share/opentrain/gpus.json` lists each Modal
   training app and RunPod pod it starts, with its job, until OpenTrain has stopped it.
3. **A dead worker cannot leak.** When a worker dies (laptop asleep, killed), the next status check
   stops its Modal app or RunPod pod and says so in the job. Cancelling such a job stops the GPU
   directly, without waiting for the worker.
4. **The server cleans up when it starts.** It stops any recorded training GPU whose job is over, and
   logs every OpenTrain app or pod that is still up, with its price per hour. It never stops a
   serving app on its own.
5. **A job never ends silent about a server still up.** A job that used a model server ends its log
   with how long that server stays up and what it costs per hour.

## Check and stop

```bash
opentrain gpus          # everything OpenTrain has up, on every connected provider, with $/hour
opentrain gpus --stop   # stop all of it: training apps, serving apps, pods, local workers
opentrain gpus --json   # the same list for scripts
```

`opentrain gpus` only uses free listing calls (`modal app list`, RunPod's `GET /v2/pods`). Each
provider page also gives that provider's own command, for when OpenTrain is not installed.

## Knobs

| Variable | Default | Effect |
| --- | --- | --- |
| `OT_SERVE_SCALEDOWN` | `180` | seconds a Modal serving container stays up after its last request |
| `OPENTRAIN_RUNPOD_IDLE` | `900` | seconds a RunPod pod waits with no request before deleting itself |
| `OPENTRAIN_RUNPOD_MAX_HOURS` | `12` | hours after which a RunPod pod deletes itself anyway |
| `OPENTRAIN_GPUS_FILE` | `~/.local/share/opentrain/gpus.json` | where started GPUs are recorded |
| `OPENTRAIN_GPU_RECONCILE` | `1` | `0` skips the cleanup when the server starts |
