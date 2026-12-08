# Local

Training and serving on this machine: an NVIDIA GPU, Apple silicon (MPS/MLX) or the CPU. It costs
nothing, but a stray process still holds memory and the GPU. Code: `src/opentrain/recipes/backends/local.py`
and `serving.py` (`start_local_server`).

## What OpenTrain starts

- **A training worker:** `python -m opentrain.recipes.backends.local <job.json>`. It runs TRL + PEFT, in its
  own process group, detached from the server.
- **`opentrain model serve`:** a local OpenAI-compatible server (vLLM, or `mlx_lm.server` on a Mac).
  It runs detached, and its pid is kept in the version's record.

## Lifecycle

- **Success or failure:** the worker exits.
- **Cancel:** the trainer sees the cancel flag at the end of a step. Before the first step (while the
  model loads, which can take minutes) nobody would look at the flag, so the worker's process group
  is stopped at once: SIGTERM, then SIGKILL after 10 s.
- **`opentrain gpus --stop`:** stops every local worker and local server it lists, the same way.
- **The server restarting:** workers keep running, because they are detached. Their job files say
  how they ended.

## Saves and resuming

Saves go next to the adapter, in `.opentrain/models/<job>/checkpoints/checkpoint-<n>`, every 50 steps or
15 minutes (newest 2 kept; `extra.checkpoint_*` changes it). A cancelled run keeps its newest save, and
training again in the same chat with the same data and recipe goes on from it (`extra.resume_from=<job>`
names a job). This machine has no time limit to stop before.

## Check that nothing is running

```bash
opentrain gpus                          # local workers and servers
nvidia-smi                              # what holds the GPU (NVIDIA)
ps -ax | grep opentrain.recipes.backends        # the workers themselves
```

## Known failure modes

| What happens | What OpenTrain does |
| --- | --- |
| A worker the server started exits, but stays a zombie, so it looked "alive" | Its status check reaps it first, so a dead worker is seen as dead |
| A cancel before the first step went unnoticed | The worker's process group is stopped at once |
