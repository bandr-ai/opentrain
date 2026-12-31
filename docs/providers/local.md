# Local

Training and serving on this machine: an NVIDIA GPU, Apple silicon (MPS/MLX) or the CPU. It costs
nothing, but a stray process still holds memory and the GPU. Code: `src/opentrain/recipes/backends/local.py`
and `serving.py` (`start_local_server`).

## What OpenTrain starts

- **A training worker:** `python -m opentrain.recipes.backends.local <job.json>`. It runs Unsloth (an NVIDIA, AMD
  or Intel GPU with `unsloth` installed) or TRL + PEFT, in its own process group, detached from the server.
- **On Apple silicon, an Unsloth MLX worker:** `uv run ... python -m opentrain.recipes.backends.unsloth_mlx
  <job.json>`, in its own environment (unsloth-zoo pinned, a CPU torch); uv must be installed. It runs SFT,
  rejection sampling and RL (GRPO) with Unsloth's MLX trainers.
- **Rejection sampling, OPD and RL on any other GPU:** the training worker runs `gpu_train`, the loop Modal and
  RunPod run (vLLM sampling when it is installed).
- A python grader runs sandboxed on this machine, as in evals.
- **`opentrain model run <version>`:** a local OpenAI-compatible server for any version with weights, wherever it
  was trained (Modal, RunPod, this machine). It runs detached, and its pid is kept in the version's record
  (`serving.local`). See [Running a version here](#running-a-version-here).
- **While an eval runs:** the server of the model it scores, `local/<hugging face id>` (an untrained model) or a
  version trained here, on a free port. Evals of the same model share it. It stops after the last of them, or when
  OpenTrain itself stops or is killed (`serve/tied.py`); one you started yourself is never stopped. An untrained
  model needs MLX or vLLM, and its first start downloads the weights. A model that does not exist or cannot be loaded
  ends the eval at once, with the reason.

## Running a version here

```bash
opentrain model run v3                     # MLX on Apple silicon; elsewhere vLLM, Ollama or llama.cpp
opentrain model run v3 --runtime ollama --quant q4_K_M
opentrain model export v3 --as gguf        # one file for Ollama, LM Studio, llama.cpp
opentrain model export v3 --as mlx --quant 4
opentrain model stop v3
```

Each step is built from the one before and kept in `.opentrain/models/local/<version>/`, so the second run starts
in seconds:

1. **adapter:** the PEFT files, downloaded from the Modal volume (or copied, for a local run).
2. **merged:** the base model's safetensors with the adapter added in (`serve/merge_lora.py`, `W += scale * B @ A`
   on the stored tensors, so any architecture merges, vision-language checkpoints included). The adapter's
   tokenizer and chat template replace the base's: they are what training rendered with. DoRA adapters and
   adapters on raw parameters (MoE experts) are refused with the reason.
3. **mlx** (`mlx_lm.convert`, `mlx-lm` 0.32.2) or **gguf** (llama.cpp's converter at release `b13565`, the chat
   template embedded; `q8_0` by default, `bf16`/`f16` on request; Ollama makes K-quants such as `q4_K_M` itself
   from a `bf16` file).

The merge and the converters run under `uv run --no-project --with ...`, so OpenTrain's own environment installs
nothing for them; uv must be on PATH. The base model comes from the Hugging Face cache (downloaded once).
Every server is started with the thinking setting the version was trained with (`--chat-template-args` for MLX,
`--chat-template-kwargs` for llama.cpp, vLLM's defaults); Ollama takes `think` per request.

Hosted trainers (Tinker, River, Fireworks) keep the weights on their side: download the adapter with their own
tools, then register the folder (the agent's `version register`) to run it here.

## Lifecycle

- **Success or failure:** the worker exits.
- **Cancel:** the trainer sees the cancel flag at the end of a step. Before the first step (while the
  model loads, which can take minutes) nobody would look at the flag, so the worker's process group
  is stopped at once: SIGTERM, then SIGKILL after 10 s.
- **`opentrain gpus --stop`:** stops every local worker and local server it lists, the same way.
- **The server restarting:** workers keep running, because they are detached. Their run files say
  how they ended.

## Saves and resuming

Saves go next to the adapter, in `.opentrain/models/<job>/checkpoints/checkpoint-<n>`, every 50 steps or
15 minutes (newest 2 kept; `extra.checkpoint_*` changes it). A cancelled run keeps its newest save, and
training again in the same chat with the same data and recipe goes on from it (`extra.resume_from=<job>`
names a run). This machine has no time limit to stop before.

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
