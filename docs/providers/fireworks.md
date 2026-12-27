# Fireworks

OpenTrain trains LoRA adapters through Fireworks' serverless Training API. It is a client-driven loop
like Tinker's, billed per token. Code: `src/opentrain/recipes/backends/fireworks.py`, `fireworks_worker.py`,
`fireworks_chat.py` and `fireworks_sampler.py`.

## Auth

`FIREWORKS_API_KEY`, or `/connect fireworks`. That one key does two jobs. The model menu lists
Fireworks models that accept tool calls, and a chat on one of them runs the agent loop through the
inference API. The training SDK and Fireworks' cookbook run under `uv run --python 3.12 --with ...` (about
1 GB the first time, more on Linux, where PyTorch brings CUDA). Nothing is installed into OpenTrain's own environment.

## Models and the free tier

| Model | Tier by default | Coding traces |
| --- | --- | --- |
| `zai-org/GLM-5.3-Flash` | free | yes |
| `thinkingmachines/Inkling-2-Small` | free | yes |
| `Qwen/Qwen3.6-35B-A3B` | paid | yes |
| `meta-models/Muse-Glimmer-30B` | paid | no: its renderer drops the text beside a tool call |

- [Free training](https://docs.fireworks.ai/fine-tuning/training-api/free-training) has no token or dollar cap. It takes
  one run per model at a time and waits behind paid work. Fireworks says it lasts through January 7.
- The setting `training_tier` (`free` or `paid`) picks another tier. OpenTrain always sends the tier. A free run that
  Fireworks refuses fails, says why and what a paid run would cost, and is never started again as a paid one.
- **Testing is billed, on either tier.** Only the run and the sampling inside it are free. Evals ask the snapshot after
  the run, at the sampler's price: GLM $2.96 per million tokens in and $7.41 out, Inkling $0.30 and $1.00.

## Coding traces

SFT takes sessions whole: tool specs, calls and results, with turns marked `train: false` as context only. A session
longer than `max_tokens` is split between turns, never cut. Fireworks' own renderers write the tokens, for training and
for answers alike. Rejection sampling and RL are still for single-turn answers.

## What OpenTrain starts

- **Training:** a local worker process and one serverless training session per job.
- **Answers from a trained snapshot, or from the untrained model:** a local `fireworks_sampler` process that holds one
  serverless session, used by evals. It serves chat completions with tools on 127.0.0.1, behind a token. Coding tasks
  reach it from this machine and from Docker on a Mac, not from a cloud sandbox.
- **Not started:** dedicated deployments (GPU-hours, $8/h and up). If you create one yourself, it is
  yours to stop.

## Getting the weights

- After training, the worker promotes the last snapshot to a model in your Fireworks account, named
  `opentrain-<job>`. If that fails, the job still succeeds and the export tries again. Do it soon after training:
  Fireworks does not keep a closed session's snapshots for ever.
- `opentrain model export <version> --as adapter` downloads the adapter with Fireworks' own command line,
  [`firectl`](https://docs.fireworks.ai/tools-sdks/firectl/firectl). Run `firectl signin` first: Fireworks gives weights
  only to a browser sign-in, which lasts 7 days, and refuses an API key.
- Fireworks must also open downloads for your account: email support@fireworks.ai with your account ID and model ID.
  Until then it answers "model downloading is restricted".
- An adapter needs the exact base it was trained on, which Fireworks says may differ from the one on Hugging Face.
- Fireworks trains the experts of GLM 5.3 Flash and Inkling 2 Small in its
  [shared-outer layout](https://docs.fireworks.ai/models/serving-compatibility). PEFT does not read it, so OpenTrain
  refuses to merge such an adapter. vLLM 0.36 has `enable_moe_shared_loras` for that layout; not tried yet.

## Lifecycle

- **Training session:** closed in a `finally` (`delete_training_session`) after success, failure or
  cancel, and on SIGTERM to the worker. If the close fails (offline), the session expires after 10
  idle minutes.
- **Sampler:** exits with the process that started it, or after 30 idle minutes, closing its session. `opentrain gpus` lists samplers, and
  `--stop` ends them.
- **Cancel:** seen between steps; the job records the tokens it spent.

## Billing

- Serverless training and sampling bill per token, at the prices in `MODELS` (read 2026-12-26). The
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
| A sampler is left after the server stops | It exits after 30 idle minutes; `opentrain gpus --stop` ends it sooner |
| A free run of the same model is already going, or the offer ended | The job fails with Fireworks' reason and the paid price |
| Attempts in a cloud sandbox with a Fireworks model | Refused before they start: the sampler answers on this machine only |
