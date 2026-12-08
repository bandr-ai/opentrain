# Fireworks

OpenTrain trains LoRA adapters through Fireworks' serverless Training API. It is a client-driven loop
like Tinker's, billed per token. Code: `src/opentrain/recipes/backends/fireworks.py`, `fireworks_worker.py`
and `fireworks_sampler.py`.

## Auth

`FIREWORKS_API_KEY`, or `/connect fireworks`. That one key does two jobs. The model menu lists
Fireworks models that accept tool calls, and a chat on one of them runs the agent loop through the
inference API. The training SDK runs under `uv run --python 3.12 --with fireworks-ai[training]`.
Nothing is installed into OpenTrain's own environment. Coding traces (rows with tool calls) are
still refused before training: a Fireworks snapshot is sampled as text, so those traces train on
Modal, RunPod, or Tinker.

## What OpenTrain starts

- **Training:** a local worker process and one serverless training session per job.
- **Answers from a trained snapshot:** a local `fireworks_sampler` process that holds one serverless
  session per snapshot, used by evals.
- **Not started:** dedicated deployments (GPU-hours, $8/h and up). If you create one yourself, it is
  yours to stop.

## Lifecycle

- **Training session:** closed in a `finally` (`delete_training_session`) after success, failure or
  cancel, and on SIGTERM to the worker. If the close fails (offline), the session expires after 10
  idle minutes.
- **Sampler:** exits after 5 idle minutes, closing its session. `opentrain gpus` lists samplers, and
  `--stop` ends them.
- **Cancel:** seen between steps; the job records the tokens it spent.

## Billing

- Serverless training and sampling bill per token, at the prices in `MODELS` (read 2026-11-26). The
  [pricing page](https://fireworks.ai/pricing) is current.
- An open session with no calls costs nothing.
- Dedicated deployments, if you make one, scale to zero after `--scale-to-zero-window` (default 1
  hour, minimum 5 minutes) when `--min-replica-count` is 0 ([autoscaling](https://docs.fireworks.ai/deployments/autoscaling)).

## Check that nothing is running

```bash
opentrain gpus                 # local Fireworks workers and samplers
firectl list deployments       # dedicated deployments in your account (none are OpenTrain's)
```

## Known failure modes

| What happens | What OpenTrain does |
| --- | --- |
| Small models aren't open to serverless training (qwen3-4b, qwen3-8b) | Refused before launch, with the models that are accepted |
| Closing the session fails | Logged; the session expires after 10 idle minutes |
| A sampler is left after the server stops | It exits after 5 idle minutes; `opentrain gpus --stop` ends it sooner |
