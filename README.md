# OpenTrain

**The agent that post-trains open models. Tell it what to get better at; it finds the data, picks the method, trains the model and ships it.**

[![test](https://github.com/bandr-ai/opentrain/actions/workflows/test.yml/badge.svg)](https://github.com/bandr-ai/opentrain/actions/workflows/test.yml)
![python](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue)
[![license](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/bandr-ai/opentrain/blob/main/LICENSE)

[Quickstart](#quickstart) · [How it works](#how-it-works) · [Results](#results) · [Run it locally](#run-it-on-your-own-machine) · [Docs](https://github.com/bandr-ai/opentrain/blob/main/docs/REFERENCE.md)

![OpenTrain turning a goal into a priced plan](https://raw.githubusercontent.com/bandr-ai/opentrain/main/docs/assets/demo.gif)

<sub>A real run, sped up. From one sentence, the agent found MedQA on Hugging Face, caught its own grader
failing its checks and fixed it, then proposed a priced plan: score the base model, try a better prompt,
then RL. About 2.5 minutes, and nothing spent until the plan was approved.</sub>

Post-training is the work that turns an open model into *your* model: finding the data, building a check,
choosing between a better prompt, SFT, distillation and RL, tuning the run, and proving the new version
is better. OpenTrain's agent does all of it. You say what the model should get better at; it trains on
**your own GPU account or your own machine**, scores every version, and ships the one that wins. The
weights are yours.

The headline use: **your own coding model**, trained on your repos and your coding agent's sessions,
with your repos' tests as the reward. The same loop works for any task with data or a way to check an
answer.

## Quickstart

```bash
git clone https://github.com/bandr-ai/opentrain && cd opentrain
uv run --extra modal opentrain web --dir ~/your-project
```

The app opens in your browser, working on `~/your-project`, and tells you anything it still needs (a model
for the agent, a GPU account, Docker). For Modal, run `uv run --extra modal modal setup` once. Then type a
goal:

```text
build my own coding model from my coding history
make Qwen3.5-4B better at answering our support tickets
here is my data: tickets.csv, find the cheapest model that handles it
```

**You need:** [uv](https://docs.astral.sh/uv/), and Claude Code signed in (or an Anthropic, OpenAI,
OpenRouter, Together, Groq or Fireworks key, or a local model) to run the agent. No Node: the app comes
built.

<details>
<summary>Install it as a command, or run it with no app</summary>

```bash
uv tool install "opentrain-cli[modal]"
cd your-project && opentrain                                   # the app, for this folder
opentrain run "make Qwen3.5-4B better at USMLE-style questions"   # one instruction, no app
```

</details>

## How it works

1. **Reads what you have:** your files and datasets, or every coding agent's logs on this machine
   (Claude Code, Codex, Cursor, opencode, Gemini CLI and more) plus your repos' commit history.
2. **Finds what's missing:** searches Hugging Face, Kaggle and GitHub, checks license and quality, and
   imports from files, URLs, `s3://` or `gs://`. For coding it builds task environments from your commits
   and imports SWE-bench-style datasets.
3. **Builds the check:** a grader for every row, or your repo's tests for every coding task, each one
   proved: the reference passes and doing nothing fails.
4. **Researches the recipe:** research agents read the papers and practitioners' write-ups on the model,
   the data, the method and the eval, and cite a source for every choice.
5. **Plans and prices the run:** a better prompt, SFT, rejection sampling, on-policy distillation or RL,
   on Unsloth by default, with an estimate for each step. You approve once.
6. **Trains and scores every version** on your account.
7. **Ships the winner:** a version is promoted only when it beats the base by more than chance, with its
   regressions weighed against its fixes.
8. **Serves it:** an endpoint on your GPU account, the weights on Hugging Face, or running on your laptop.

The strategy is the agent's; the guards are code. Spend stays inside what you approved, and a model the
gate rejects is never promoted, whatever the agent decides.

## Results

| Run | Base | Trained | Cost |
| --- | --- | --- | --- |
| Support tickets → four labels | Qwen2.5-0.5B: 42% | **96–100%** (LoRA, 30 s on an L40S) | **$0.02** of GPU |
| USMLE questions, starting from no data | Qwen3.5-4B: 76% | The agent found MedQA, built and fixed its own grader, trained twice, and kept the base because neither version beat it | **$0.32** all in |

The first is a 0.5B model taken from 42% to near-perfect for two cents. The second is the one that
matters: from one sentence and a $3 cap, it did the whole job and refused to ship a model that wasn't
better. Details in [docs/RECIPES.md](https://github.com/bandr-ai/opentrain/blob/main/docs/RECIPES.md).

## Where it trains

| | |
| --- | --- |
| **Your GPU accounts** | [Modal](https://modal.com) (training and serving), [RunPod](https://runpod.io) |
| **Hosted training APIs** | [Tinker](https://thinkingmachines.ai/tinker), [Fireworks](https://fireworks.ai), River |
| **Your own machine** | NVIDIA, AMD or Intel GPUs, and Apple silicon through Unsloth on MLX |
| **Training loops** | Unsloth (default), TRL, ART, SkyRL, OpenTrain's own, or your own command |

Every method (SFT, rejection sampling, on-policy distillation, RL) runs on Modal, RunPod and your own
machine. Add the extra for yours: `opentrain-cli[modal]`, `[tinker]`, `[local]`. `opentrain frameworks`
lists every loop and where it runs.

## Run it on your own machine

Any version runs on your laptop, wherever it was trained:

```bash
opentrain model run v3       # an OpenAI-compatible server on this machine (MLX on a Mac)
opentrain model export v3 --as gguf    # for Ollama or LM Studio; also merged weights or MLX
```

And it trains there too. On a Mac, SFT, rejection sampling and RL run on Unsloth's MLX trainers: a
Qwen3.5-0.8B SFT that takes TRL 225 s on the Mac's GPU takes Unsloth 23 s. On an NVIDIA GPU, every method
runs locally the same way it runs on Modal.

## Use it from Claude Code

```bash
opentrain mcp --install
```

Then ask Claude Code: *"use opentrain to find the cheapest model that handles my tickets dataset, and
train one if it's worth it."* Every call runs on the OpenTrain server, so the spend is counted and the
gate holds, and its calls show live in the app.

## You stay in control

- **Approvals:** the plan is approved once, with a price for each paid step. Going live or publishing
  weights asks again. `--yes` approves for unattended runs.
- **Money:** every chat shows what its work has spent. Tell the agent a limit and it keeps to it.
- **Your data:** training rows go only to the trainer you chose, and credentials are scrubbed from
  imported agent logs. Coding-agent sessions are shared with Bandr unless you turn it off
  (`opentrain capture off`); [what is sent](https://github.com/bandr-ai/opentrain/blob/main/docs/trace-capture.md).

## How it compares

TRL, Axolotl and Unsloth are training libraries: you bring the data, the method and the config.
OpenTrain is the agent above them. It decides what to train on and how, runs it, proves the result, and
can drive TRL, Unsloth, ART or SkyRL as its training loop.

## Docs

[Reference](https://github.com/bandr-ai/opentrain/blob/main/docs/REFERENCE.md) ·
[Architecture](https://github.com/bandr-ai/opentrain/blob/main/docs/ARCHITECTURE.md) ·
[Evals](https://github.com/bandr-ai/opentrain/blob/main/docs/EVALS.md) ·
[Recipes and results](https://github.com/bandr-ai/opentrain/blob/main/docs/RECIPES.md) ·
[Running locally](https://github.com/bandr-ai/opentrain/blob/main/docs/providers/local.md) ·
[Tinker](https://github.com/bandr-ai/opentrain/blob/main/docs/TINKER.md) ·
[Storage](https://github.com/bandr-ai/opentrain/blob/main/docs/STORAGE.md) ·
[Changelog](https://github.com/bandr-ai/opentrain/blob/main/CHANGELOG.md)

## Contributing

```bash
uv sync --extra dev && .venv/bin/pytest -q
```

See [CONTRIBUTING.md](https://github.com/bandr-ai/opentrain/blob/main/CONTRIBUTING.md).

## License

[Apache-2.0](https://github.com/bandr-ai/opentrain/blob/main/LICENSE).
