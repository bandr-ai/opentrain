# Tinker

Tinker is a training API, not a GPU you hold. OpenTrain drives a client loop
(`forward_backward`, `optim_step`, `save_weights_for_sampler`) from a local worker. Code:
`src/opentrain/recipes/backends/tinker.py` and `tinker_worker.py`.

## Auth

`TINKER_API_KEY`: set it in the environment, or paste it into OpenTrain's Settings (Tinker), which
keeps it in OpenTrain's auth store. The worker gets it from the environment. Install the SDK with
`pip install 'opentrain-cli[tinker]'`.

## What OpenTrain starts

- A local worker process: `python -m opentrain.recipes.backends.tinker_worker <job.json>`.
- A Tinker **session**, which the SDK creates lazily when the worker makes its training or sampling
  client ([manage sessions](https://tinker-docs.thinkingmachines.ai/tinker/howto/manage_sessions/)).
- **Checkpoints:** sampler weights saved at the end, which become the trained version.

No machine is reserved for you, so there is nothing to scale down.

## Lifecycle

- **Start:** the worker opens the session and checks the base model is available.
- **Steps:** each step is a call, and cost accrues per token.
- **Cancel:** seen at the next step. The worker stops and records what it spent.
- **SIGTERM to the worker** (`opentrain gpus --stop`): the worker exits through its cleanup.
- **The worker dying:** nothing keeps billing, because nothing more is sent.

## Saves and resuming

- **Where:** on Tinker, as resumable state (weights and optimizer, `save_state`), every 50 steps or 15
  minutes (`extra.checkpoint_*` changes it). Checkpoints are billed for storage, so only the newest 2
  stay; older ones are deleted. The job record's `resume` names the newest.
- **No time limit:** nothing is held between calls, so there is no cap to stop before.
- **Resuming:** training again in the same chat, with the same data and recipe, after a failed or
  cancelled run goes on from its newest save (weights and optimizer); `extra.resume_from=<job>` names a job.
  SFT skips the steps already trained (the same seed gives the same order); RL and OPD run the steps left.

## Billing

Per million tokens, by model, split into prefill, sample and train, with a discount on cached
prefill ([models and pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)).
- **Example:** Qwen/Qwen3.5-4B (64K context) costs $0.33 prefill ($0.066 cached), $1.005 sample and
  $0.737 train (read 2026-12-04).
- **Storage:** checkpoints are billed separately for storage.
- **No idle charge:** there is no GPU idle time to pay for.

## Check that nothing is running

```bash
opentrain gpus        # local Tinker workers (billed per token while they run)
tinker session list   # Tinker's own CLI; the console's Sessions page shows the same
```

## Known failure modes

| What happens | What OpenTrain does |
| --- | --- |
| The SDK isn't installed | `available()` says what to install; nothing starts |
| The model is retired (e.g. Qwen3-8B, 14 Dec 2026) | The preflight check fails before any spend; pick a listed model |
| The worker dies mid-run | The job is marked failed at the next status check; nothing keeps billing |
