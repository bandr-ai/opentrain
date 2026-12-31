<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bandr-ai/opentrain/main/docs/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/bandr-ai/opentrain/main/docs/assets/logo-light.svg" alt="OpenTrain" height="72">
  </picture>
</h1>

### Your own post-training lab, run by an agent

Give it a goal. OpenTrain reads the research, finds or makes the data, builds the test, picks the model and the method,<br>
trains it, and serves the version that wins. You watch it all live, and change its mind whenever you want.

**Runs on the Claude, ChatGPT, Cursor or Google AI subscription you already pay for. Trains on your laptop or your own GPU account.**

```bash
uvx opentrain-cli web
```

New to training models? Start here: https://bandr.ai/learn/

On OpenTrain Bench Lite it beat Claude Code on all five tasks in our [write-up](https://bandr.ai/write-up/opentrain/), with the same agent and the same base model.

[![test](https://github.com/bandr-ai/opentrain/actions/workflows/test.yml/badge.svg)](https://github.com/bandr-ai/opentrain/actions/workflows/test.yml)
![python](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue)
[![license](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/bandr-ai/opentrain/blob/main/LICENSE)
[![discord](https://img.shields.io/badge/discord-join%20us-5865F2?logo=discord&logoColor=white)](https://discord.gg/UaUsnt3sre)

[Quickstart](#quickstart) · [Set up with your agent](#let-your-agent-set-it-up) · [How it works](#how-it-works) · [Results](#results) · [Write-up](https://bandr.ai/write-up/opentrain/) · [Run it locally](#train-and-run-on-your-own-machine) · [Docs](https://github.com/bandr-ai/opentrain/blob/main/docs/REFERENCE.md) · [Discord](https://discord.gg/UaUsnt3sre)

</div>

![OpenTrain planning a DeepSeek V4.1 Flash post-training run, then a run on a Mac: Qwen3.5-0.8B goes from 6 of 80 right to 80 of 80](https://raw.githubusercontent.com/bandr-ai/opentrain/main/docs/assets/demo.webp)

Post-training turns an open model into *your* model. It normally takes a team: someone to read the papers, someone
to build the data, someone to run the GPUs, someone to say whether it really got better. OpenTrain does all of it.

| | |
| --- | --- |
| **Research** | Research agents read papers, code and what practitioners report, and cite a source for each choice in your recipe. |
| **Data** | Uses your files, your repos and your coding agents' sessions, finds public datasets, or generates what is missing. |
| **Tests** | Builds a grader for your task, or uses your repo's own tests, and checks that it works before training on it. |
| **Training** | A better prompt, SFT, rejection sampling, distillation or RL, on Unsloth, TRL, ART, SkyRL or your own script. |
| **Live** | Every chat is its own platform: the plan, training runs, curves, scores, data, recipe, logs and cost, beside the conversation. |
| **Your model** | Scores every version and serves the winner as an OpenAI-compatible endpoint, on your GPU account or your laptop. The weights are yours. |

**Run the agent on**
<a href="https://claude.com/claude-code"><kbd>Claude Code</kbd></a>
<a href="https://github.com/openai/codex"><kbd>Codex</kbd></a>
<a href="https://cursor.com/docs/cli/install"><kbd>Cursor</kbd></a>
<a href="https://antigravity.google"><kbd>Antigravity</kbd></a>
<a href="https://ollama.com"><kbd>Ollama</kbd></a>
<a href="https://lmstudio.ai"><kbd>LM Studio</kbd></a>
<kbd>+ an API key, or any OpenAI-compatible server</kbd>

**Train on**
<kbd>Your Mac</kbd>
<kbd>Your GPU</kbd>
<a href="https://modal.com"><kbd>Modal</kbd></a>
<a href="https://runpod.io"><kbd>RunPod</kbd></a>
<a href="https://thinkingmachines.ai/tinker"><kbd>Tinker</kbd></a>
<a href="https://fireworks.ai"><kbd>Fireworks</kbd></a>
<kbd>River</kbd>

The headline use: **your own coding model**, trained on your repos and your coding agent's sessions,
with your repos' tests as the reward. The same loop works for any task with data or a way to check an
answer.

## Quickstart

From the project you want a model for:

```bash
uvx opentrain-cli web
```

That's the whole install (it needs [uv](https://docs.astral.sh/uv/)). The app opens in your browser and tells you
anything it still needs. When you're ready to train, add where:

```bash
uvx "opentrain-cli[local]" restart      # this machine
uvx "opentrain-cli[modal]" restart      # your Modal account (run `uvx modal setup` once to sign in)
```

### Let your agent set it up

Paste this into Claude Code, Codex, Cursor or any coding agent, from the project you want a model for:

```text
Set up OpenTrain (https://github.com/bandr-ai/opentrain) for this project. It is an agent that post-trains open models.

1. If `uv` is missing, install it: https://docs.astral.sh/uv/
2. Ask me where to train: this machine (extra: local) or my Modal account (extra: modal). Then install with that extra:
   uv tool install "opentrain-cli[local]"
   If `opentrain` is not found afterwards, run `uv tool update-shell` and open a new shell.
   For Modal, have me run `uvx modal setup` to sign in.
3. From this project's folder, run `opentrain web`. It opens the app and prints a checklist. Fix every TODO; leave sign-ins to me.
4. If you are Claude Code, run `opentrain mcp --install` so you can use OpenTrain's tools after a restart.
5. Look at this project, suggest three models worth training for it, and ask me which to start. Don't start paid work without my yes.

Docs: https://github.com/bandr-ai/opentrain/blob/main/docs/REFERENCE.md
```

### Or run it from source

```bash
git clone https://github.com/bandr-ai/opentrain && cd opentrain
uv run --extra modal opentrain web --dir ~/your-project
```

The app opens in your browser, working on `~/your-project`, and tells you anything it still needs (a model
for the agent, a GPU account, Docker). For Modal, run `uv run --extra modal modal setup` once. To train on
this machine instead, start it with `--extra local` in place of `--extra modal`. Then type a goal:

```text
build my own coding model from my coding history
train a small model on this Mac that answers our support tickets
make Qwen3.5-4B better at answering our support tickets
here is my data: tickets.csv, find the cheapest model that handles it
```

**You need:** [uv](https://docs.astral.sh/uv/) and one way to run the agent. No Node: the app comes built.

| To run the agent | Set up | Billed to |
| --- | --- | --- |
| **Claude subscription** | [Claude Code](https://claude.com/claude-code): run `claude` once and sign in | Your plan's usage limits |
| **ChatGPT subscription** | [Codex](https://github.com/openai/codex): run `codex login`, then pick a Codex model in the chat | Your plan's usage limits |
| **Cursor subscription** | Cursor's command-line agent, signed in, then pick a Cursor model in the chat | Your plan's usage limits |
| **Google AI subscription** | [Antigravity's command-line agent](https://antigravity.google): run `agy login`, then pick an Antigravity model in the chat: the Gemini models your plan includes (Neon, Carbon, Helium, Hydrogen) | Your plan's usage limits |
| **API key** | Anthropic, OpenAI, OpenRouter, Together, Groq or Fireworks, in Settings | Per token |
| **Local model** | Any OpenAI-compatible server, in Settings | Nothing |

Cloud GPU time is separate, billed by the provider you pick. Training on your own machine costs nothing extra.

<details>
<summary>Install it as a command, or run it with no app</summary>

```bash
uv tool install "opentrain-cli[modal]"
cd your-project && opentrain                                   # the app, for this folder
opentrain run "make Qwen3.5-4B better at USMLE-style questions"   # one instruction, no app
```

</details>

## Train and run on your own machine

Post-training doesn't need a cluster. On a Mac, SFT, rejection sampling and RL run on Unsloth's MLX
trainers: SFT on Qwen3.5-0.8B (200 examples, 50 steps) takes **23 s** on an M5 Pro, where TRL takes 225 s,
and Qwen3.5-4B takes 98 s. On an NVIDIA or AMD GPU every method trains on the GPU; on an Intel GPU, SFT does.

A version trained here or on Modal runs on your laptop:

```bash
opentrain model run v3       # an OpenAI-compatible server on this machine (MLX on a Mac; vLLM, Ollama or llama.cpp elsewhere)
opentrain model export v3 --as gguf    # for Ollama or LM Studio; also merged weights or MLX
```

Point any OpenAI-compatible app or agent at that endpoint and your own model answers.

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
6. **Trains and scores every version** on your GPU account or your own machine.
7. **Ships the winner:** a version is promoted only when it beats the base by more than chance, with its
   regressions weighed against its fixes.
8. **Serves it:** an endpoint on your GPU account, the weights on Hugging Face, or running on your laptop.

The strategy is the agent's; the guards are code. Paid work waits for your approval, and a model
the gate rejects is never promoted, whatever the agent decides.

## Results

**Same agent, same base model, same GPU budget: Claude Code alone vs Claude Code inside OpenTrain.**
OpenTrain wins all five OTB Lite (OpenTrain Bench Lite) tasks in the write-up.

| Task | OpenTrain | Claude Code | Gain |
| --- | --- | --- | --- |
| Search result selection | **74.9%** | 59.0% | +15.9 pts |
| Technical dictation | **84.2%** | 69.0% | +15.2 pts |
| Messy data | **72.5%** | 58.75% | +13.75 pts |
| BFCL (function calling) | **82.49%** | 73.01% | +9.48 pts |
| GSM8K, base model (best runs) | **80.7%** | 78.7% | +2.0 pts |

- **BFCL, three paired rounds** on Qwen3-4B-Base (16.0% untrained): OpenTrain won every round, 78.09% vs
  72.87% on average, on **a third less GPU** ($12.48 vs $18.67 in total).
- **On an open agent too:** driven by DeepSeek V4.1 Flash, OpenTrain beat opencode with the same model on
  both tasks: order-desk tool calls 98.96% vs 77.08%, banking intent routing 81.82% vs 71.43%. It took
  Qwen3-1.7B-Base from 35.7% to 80.67% on GSM8K.
- **Cheap:** a 0.5B model went from 42% to 96–100% at labelling a small synthetic set of support tickets, for
  **$0.02** of GPU.

The full write-up: [Introducing OpenTrain](https://bandr.ai/write-up/opentrain/).

## Where it trains

| | |
| --- | --- |
| **Your GPU accounts** | [Modal](https://modal.com) (training and serving), [RunPod](https://runpod.io) |
| **Hosted training APIs** | [Tinker](https://thinkingmachines.ai/tinker), [Fireworks](https://fireworks.ai), River |
| **Your own machine** | NVIDIA, AMD or Intel GPUs, and Apple silicon through Unsloth on MLX |
| **Training loops** | Unsloth (default), TRL, ART, SkyRL, OpenTrain's own, or your own command |

SFT, rejection sampling, on-policy distillation and RL are all available on Modal, RunPod and your own
machine. Add the extra for yours: `modal`, `tinker` or `local`. `opentrain frameworks`
lists every loop and where it runs.

## Use it from Claude Code

```bash
opentrain mcp --install
```

Then ask Claude Code: *"use opentrain to find the cheapest model that handles my tickets dataset, and
train one if it's worth it."* Every call runs on the OpenTrain server, so the spend is counted and the
gate holds, and its calls show live in the app.

## You stay in control

- **Approvals:** the plan is approved once, with an estimate for each paid step. Estimates are
  forecasts, not caps. Going live or publishing weights asks again. `--yes` approves for unattended runs.
- **Money:** every chat shows what its work has spent. Tell the agent a limit and it keeps to it.
- **Your data:** credentials are scrubbed from imported agent logs before training.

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
