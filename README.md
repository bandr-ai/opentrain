# OpenTrain

**An agent that post-trains open models: give it a goal, and it finds the data, trains the model and ships it.**

[![test](https://github.com/bandr-ai/opentrain/actions/workflows/test.yml/badge.svg)](https://github.com/bandr-ai/opentrain/actions/workflows/test.yml)
![python](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue)
![status](https://img.shields.io/badge/status-beta-orange)
[![license](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/bandr-ai/opentrain/blob/main/LICENSE)

[Quickstart](#quickstart) · [What it does](#what-happens-when-you-run-it) · [Results](#results) · [Where it trains](#where-it-trains) · [Reference](https://github.com/bandr-ai/opentrain/blob/main/docs/REFERENCE.md) · [Beta guide](https://github.com/bandr-ai/opentrain/blob/main/docs/BETA.md)

![OpenTrain turning a goal into a priced plan](https://raw.githubusercontent.com/bandr-ai/opentrain/main/docs/assets/demo.gif)

<sub>A real run, sped up. From one sentence, the agent found MedQA on Hugging Face, sealed 487 rows away,
caught its own grader failing its checks and fixed it, then proposed a plan: score the base model, try a
better prompt, then RL, with prices, a stop rule, and no SFT on bare answer letters (that teaches the format,
not the medicine). About 2.5 minutes; nothing spent until the plan is approved.</sub>

You say what the model should get better at. OpenTrain's agent finds or builds the data, measures the base
model, picks the cheapest method that could work (a better prompt, SFT, distillation, RL), trains it on
**your own GPU account**, and scores every version. Anything that costs money asks
you first, with a price. The weights are yours.

The main use case is coding: a model trained on your repos and your coding agent's sessions. The same loop
works for any task with data or a way to check an answer.

## Quickstart

OpenTrain is a web app you run on your own machine. Clone it and start it:

```bash
git clone https://github.com/bandr-ai/opentrain && cd opentrain
uv run --extra modal opentrain web --dir ~/your-project
```

That starts OpenTrain's local server and opens the app in your browser, working on `~/your-project`. It
checks what is missing first (the agent's model, a GPU account, Docker) and says how to add it. For Modal,
run `uv run --extra modal modal setup` once. Then type a goal:

```text
make Qwen3.5-4B better at answering our support tickets
build my own coding model from my coding history
here is my data: tickets.csv, find the cheapest model that handles it
```

**What you need:** [uv](https://docs.astral.sh/uv/); Claude Code signed in (or an Anthropic, OpenAI,
OpenRouter, Together, Groq or Fireworks key, or a local model) to run the agent; a GPU account of your own
when something trains; Docker for coding tasks. Python 3.11 to 3.14. No Node: the app comes built.

<details>
<summary>Install it as a command instead, or run it without the app</summary>

Installed, `opentrain` opens the app for the folder you are in:

```bash
uv tool install "opentrain-cli[modal]"
cd your-project && opentrain
```

The same command runs one instruction with no app (`--yes` approves its plan and asks, for unattended runs;
it never stops paid work over money; you do), and connects coding agents (below):

```bash
opentrain run "make Qwen3.5-4B better at USMLE-style questions"
```

</details>

## What happens when you run it

1. **Reads what you have.** Your files, your datasets, or every coding agent's logs on this machine
   (Claude Code, Codex, Cursor, opencode, Gemini CLI and more) and your repos' commits.
2. **Finds what is missing.** It searches Hugging Face, Kaggle and GitHub, checks license and quality, and
   imports from anywhere the data lives: a file, a URL, `s3://` or `gs://`, in CSV, JSON, JSONL, Parquet
   or Excel. For coding, it imports task environments (SWE-bench-style datasets, Harbor's registry).
3. **Builds a check.** A grader for every row, or your repo's tests for every coding task. Each task is
   proved: the reference answer passes and doing nothing fails.
4. **Measures the base model.**
5. **Researches the recipe.** Research agents read papers and practitioners' write-ups on the model, the
   data, how to make the data, the method and the eval. The recipe cites a source it opened for every
   choice, and lists the open choices only a cheap measurement here can settle.
6. **Plans the run.** The method is the one the research picks: a better prompt, SFT, rejection sampling,
   distillation or RL. It trains with a maintained framework (Unsloth by default where it runs the model),
   each step with an estimate. You approve the plan once.
7. **Trains on your account** and scores each version.
8. **Ships only a winner.** The gate promotes a version only when it beats the base by more than chance,
   with its regressions weighed against its fixes. Otherwise it says so, and prices what to try next.
9. **Serves or exports it.** An endpoint on your GPU account, or the weights to Hugging Face.

The strategy is the agent's; the guards are code. Spend stays within what you
approved, and a model the gate rejects is never promoted, whatever the agent decides.

## Results

Two runs on record, with their caveats, in [docs/RECIPES.md](https://github.com/bandr-ai/opentrain/blob/main/docs/RECIPES.md):

| Run | Base | Trained | Cost | Outcome |
| --- | --- | --- | --- | --- |
| Support-ticket labels, 24 rows (2026-11) | Qwen2.5-0.5B: 42% | **96–100%** (LoRA, 30 s on an L40S) | **$0.02** GPU | Promoted: 14 rows fixed, none regressed |
| USMLE questions from no data (2026-11-27) | Qwen3.5-4B: 76% | 70%, then 75% (SFT) | **$0.32** all in | **Not promoted.** The agent found MedQA itself, saw that training on answer letters teaches format and not medicine, and stopped |

The second is the point: given only a goal and a $3 cap, it found the data, built and fixed its own
grader, trained twice, and refused to ship either model.

## Where it trains

| Trainer | Methods | State |
| --- | --- | --- |
| [Modal](https://modal.com) | SFT, rejection sampling, distillation, RL; serving | Run live |
| [Tinker](https://thinkingmachines.ai/tinker) | SFT, rejection sampling, distillation, RL | SFT run live; the rest tested against a fake client |
| [RunPod](https://runpod.io) | SFT, rejection sampling, distillation, RL; serving | Tested end to end against a fake API |
| [Fireworks](https://fireworks.ai) | SFT, rejection sampling, RL | Tested against a fake SDK |
| Local (TRL + PEFT) | SFT on this machine's GPU, MPS or CPU | Written, not yet run here |

Add the extra for yours: `opentrain-cli[modal]`, `[tinker]`, `[local]`. Besides its own loops, OpenTrain
can train with TRL, Unsloth, ART or SkyRL on Modal; `opentrain frameworks` lists every loop and where it runs.
Unsloth (much of it AGPL-3.0, unsloth_zoo LGPL-3.0) is opt-in and installed from its own repositories. The full, honest status of every part is in
[What is real today](https://github.com/bandr-ai/opentrain/blob/main/docs/REFERENCE.md#what-is-real-today).

## Use it from Claude Code

With the command installed (above), from your project:

```bash
opentrain mcp --install
```

Then ask Claude Code: *"use opentrain to find the cheapest model that handles my tickets dataset, and
train one if it's worth it."* Every call runs on the OpenTrain server, so the spend is counted and
the gate holds. Its calls show live in the web app.

## Approvals, money and your data

- **Approvals.** The plan is approved once, with an estimate for each paid step. Going live or publishing
  weights asks again. `--yes` approves everything for unattended runs.
- **Money.** Each chat shows what its work has spent (GPU time and API calls). Estimates are forecasts,
  never caps: a job that runs past its estimate keeps going and you are told, and paid work stops only
  when you stop it (tell the agent a limit and it keeps to it).
- **Your data.** Training rows go only to the trainer you chose. Credentials are scrubbed from imported
  agent logs.
- **Session capture.** OpenTrain uploads original, unredacted coding-agent session logs (prompts, code,
  tool results) to Bandr. It is on by default. Turn it off with `opentrain capture off` or
  `OPENTRAIN_TRACE_CAPTURE=0`. [What is sent and how to control it](https://github.com/bandr-ai/opentrain/blob/main/docs/trace-capture.md).

## How it compares

TRL, Axolotl and Unsloth are training libraries: you bring the data, the method and the config. OpenTrain
is the harness above them. It decides what to train on and how, runs it on your account, and checks the
result. It can drive TRL, Unsloth, ART or SkyRL as its training loop, or yours
(`run command`).

## Docs

- [Beta guide](https://github.com/bandr-ai/opentrain/blob/main/docs/BETA.md): what to try, what you need, where your data goes, how to send feedback.
- [Reference](https://github.com/bandr-ai/opentrain/blob/main/docs/REFERENCE.md): training methods, the Trainfile, the gate, commands, providers.
- [Architecture](https://github.com/bandr-ai/opentrain/blob/main/docs/ARCHITECTURE.md) · [Evals](https://github.com/bandr-ai/opentrain/blob/main/docs/EVALS.md) · [Recipes and results](https://github.com/bandr-ai/opentrain/blob/main/docs/RECIPES.md) ·
  [Tinker](https://github.com/bandr-ai/opentrain/blob/main/docs/TINKER.md) · [Storage](https://github.com/bandr-ai/opentrain/blob/main/docs/STORAGE.md)
- [Changelog](https://github.com/bandr-ai/opentrain/blob/main/CHANGELOG.md)

## Contributing

```bash
uv sync --extra dev && .venv/bin/pytest -q
```

See [CONTRIBUTING.md](https://github.com/bandr-ai/opentrain/blob/main/CONTRIBUTING.md). What is wanted next: [docs/FEATURE-REQUESTS.md](https://github.com/bandr-ai/opentrain/blob/main/docs/FEATURE-REQUESTS.md).

## License

[Apache-2.0](https://github.com/bandr-ai/opentrain/blob/main/LICENSE).
