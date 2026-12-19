# Modal

OpenTrain trains and serves on your own Modal account. Code: `src/opentrain/recipes/backends/modal_backend.py`
(the worker and the client) and `opentrain_modal.py` (the app that runs on Modal).

## Auth

Modal's own login: `modal setup` writes `~/.modal.toml`, or set `MODAL_TOKEN_ID` and
`MODAL_TOKEN_SECRET`. Serving requests also carry a key OpenTrain generates and keeps in its auth
store (`OPENTRAIN_MODAL_KEY`).

## What OpenTrain starts

| Thing | Modal app name | Kind | GPU |
| --- | --- | --- | --- |
| A training job | `opentrain-train` (one per job, started with `detach=True`) | ephemeral app | the GPUs that hold the run, by published peak until two are measured, then by measured $ x minutes, unless one is chosen |
| A model server | `opentrain-serve-<base model>` (one per base model; adapters added to it) | deployed app | the GPUs that hold the model, highest published peak first, unless `serve gpu` is set |

Training also writes the adapter to the `opentrain` volume and events to the `opentrain-events` Dict.
Neither bills for compute.

## Lifecycle

**Training.** A detached worker runs the app and follows its events.
- **Start:** the app id is recorded in the job file (`modal_app`) and in `gpus.json` before the first step.
- **Success:** the adapter is saved, then `modal app stop -y <app>` runs, then the job log says `GPU released`.
- **Failure, cancel, a stop the person asked for, or the worker getting SIGTERM:** the same stop runs from a `finally`.
- **Dropped connection:** the app keeps going on Modal. The worker follows the Dict, and stops the app
  when the job ends, or after 3 hours with no news.
- **Worker dead** (laptop asleep, process killed): the next status check, or a cancel, stops the app
  from the server.
- **Hard limits:** the function times out after 6 hours (SFT) or 12 hours (rejection sampling,
  distillation, RL), in `opentrain_modal.py`.

**Serving.**
- **Deploy:** `modal deploy` runs once per base model, and again when an adapter is added (rolling,
  no downtime).
- **Startup:** the first request starts a container. The first time on an account, the image builds
  and the weights download: 10+ minutes for a 27B model. After that, about a minute.
- **Idle:** the container stays up for `OT_SERVE_SCALEDOWN` seconds (default 180) after its last
  request, then scales to zero. A deployed app at zero containers costs nothing.
- **What OpenTrain tells you:** a job that used the server ends its log with how long the server
  stays up and its price per hour. `min_containers` is not set, so nothing is kept warm.

## Saves and resuming

- **Where:** on the `opentrain` volume, next to where the adapter lands: `/vol/adapters/<job>/checkpoints/`
  (`checkpoint-<n>` for SFT, `step-<n>` for the other methods), committed to the volume after each save.
- **When:** every 50 steps or 15 minutes, whichever comes first; the newest 2 are kept. Change it per run
  with `extra.checkpoint_every_steps`, `checkpoint_every_minutes`, `checkpoint_keep`.
- **The time limit:** SFT runs under a 6 h limit, the other methods under 12 h (`OT_TRAIN_TIMEOUT_S`,
  `OT_LOOP_TIMEOUT_S`; Modal allows up to 24 h). A run saves and stops about 5% (at least 10 minutes)
  before it, and ends "stopped at the time cap, adapter saved at step N". A run estimated at over 80% of
  its limit is refused at launch, with how to make it fit.
- **After a failure:** the error names the last save. Training again in the same chat, with the same
  data and recipe, goes on from it; `extra.resume_from=<job>` names a job explicitly. Nothing from a
  failed run becomes a version unless you train on from it.
- **Images:** every package in the training images is pinned to an exact version (`TRAIN_PACKAGES`,
  `LOOP_PACKAGES` in `opentrain_modal.py`); the job log's first line shows what loaded.

## Billing

From Modal's [billing guide](https://modal.com/docs/guide/billing):
- Modal bills per second for what a container uses or requests, with no minimum increment.
- An idle container inside its scaledown window still bills for its GPU ([cold-start guide](https://modal.com/docs/guide/cold-start)).
- A deployed app persists until stopped, but with zero containers it costs nothing ([apps guide](https://modal.com/docs/guide/apps)).

OpenTrain's estimates use the list prices in `RATES` (read 2026-11-26). Modal's bill is the truth,
and the server reconciles finished jobs against it every 10 minutes.

## Check that nothing is running

```bash
opentrain gpus                 # OpenTrain's view, with $/hour
modal app list                 # Modal's: Tasks > 0 means containers are up and billing
modal app stop -y <app-id>     # stop one (-y matters, see below)
```

## Known failure modes

| What happens | What OpenTrain does |
| --- | --- |
| `modal app stop` without `-y` asks for confirmation, and with no terminal (a detached worker) it aborts and stops nothing. Before Dec 2026, OpenTrain's stop did exactly this. | Always passes `-y` with stdin closed. Checks the result, counts "already stopped" as stopped, retries twice, and logs a failure with the command to run by hand. |
| A cancel during a cold start was not seen until the server answered | The wait loop checks for a cancel every second and stops polling (each poll keeps the GPU starting) |
| The worker dies mid-run | The status check or cancel stops the app; the server-start cleanup catches anything left |
| A first cold start on a big model looks like a hang | The job log streams the server's own startup lines (download, load, ready) |
| A stale serving URL from another workspace or profile | Answers 401/403/404 after 90 s: the job fails fast and the next run redeploys |
