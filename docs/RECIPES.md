# Recipes: what they are and what they measured

A recipe is the settings for one training run (`src/opentrain/recipes/defaults.py`). A run cannot start
without a value for each setting, so each method has one plain default, the same for every model size and
dataset size: common LoRA values, not measured on your data. The recipe lists every setting it filled from
these defaults as `defaulted`, so nobody takes them for a choice.

| Method | Defaults |
| --- | --- |
| sft | rank 32, lr 1e-4, 2 epochs, batch 8 |
| rejection | rank 32, lr 5e-5, batch 16; 2 rounds, 8 samples per prompt, keep up to 2 distinct passing answers |
| opd | rank 32, lr 1e-4; per-token reverse KL to a same-family teacher on the student's own samples, 16 prompts × 2 samples per step |
| rl | rank 32, lr 4e-5; GRPO with a group-mean baseline (no std), token-mean loss, 16 prompts × 8 samples per step, steps = rows / 8 (two passes over the prompts), 20 to 100 when you set none; an answer cut off at max_new_tokens scores 0 and the step log says how many were |
| agent rl | Harbor tasks, pi in each task's container (Modal or Tinker): `run sample` a batch, then `run rl sample=<job>` for one update from it (lr 4e-5 by default, rank 32); the agent decides each next round; errored attempts are left out, timeouts count as fails by default (`timeouts`); token mean over each small update; the optimizer carries from update to update |

OPD steps are two passes over the training prompts too, within the same 20 to 100. The plan lists the methods this data and
model can run, not a ranking: `prompt` when the base model can be called, `sft`, `opd` when a same-family
teacher is known, and `rejection` and `rl` when the grader runs inside the training loop (exact, contains,
regex, json, number, or a `python` reward). `dataset_recipe` also prices the run on your trainer.

Every run is judged on its dataset's sealed held-out rows, so a recipe that does not fit a task shows up
as a score, not a surprise.

## Measured

Each row is a real run, end to end, through OpenTrain (data, recipe, training, serving, eval, gate).

### Support tickets → four labels (2026-11-26)

78 synthetic support tickets labelled billing, bug, account or feature: 54 to train on, 24 sealed.
Recipe `label`: rank 16, lr 2e-4, 4 epochs, batch 8. Trained on Modal, driven from Claude Code over
MCP.

| Model | Held-out (24 rows) | Cost per 1k answers | Median latency |
| --- | --- | --- | --- |
| claude-code/sonnet | 100% | $0 (subscription) | 2.4 s |
| claude-code/haiku | 100% | $0.21 | 2.3 s |
| Qwen2.5-0.5B-Instruct, untrained (Modal, L4) | 42% | $0.08 | 0.9 s |
| **v1: Qwen2.5-0.5B-Instruct + LoRA** (Modal, L4) | **96–100%** (two evals) | $0.07 | 0.9 s |

Training: 28 steps in 30 s on an L40S, loss 0.41 → 0.001, **$0.02** of GPU time. The gate promoted
v1 over the untrained base: 14 rows fixed, none regressed. The two evals of v1 differ by one row
(23/24, then 24/24): with 24 held-out rows each row is about 4 points, so this proves the direction,
not the decimal.

Caveats, honestly: the dataset is small and synthetic, and easy for frontier models, so this shows
the loop works and a 0.5B model can learn a narrow task cheaply, not that it beats a frontier model
on real traffic. The serving cost is the GPU time each answer used at 8 concurrent requests; at real
traffic, batched, it is much lower, and cold starts (about two minutes after idle) are not counted.

### USMLE-style medical questions, from no data (2026-11-27)

An end-to-end run through the agent (`opentrain run --yes`, a $3 Trainfile budget, trainer Modal,
base model Qwen3.5-4B). Asked only "make this model better at USMLE-style multiple-choice questions",
the agent searched Hugging Face and Kaggle, chose GBaker/MedQA-USMLE-4-options (CC-BY-4.0), imported
400 rows with the options in the prompt and the letter as the answer (270 to train, 130 sealed), and
evaluated on 100 held-out rows.

| Model | Held-out (100 rows) | Training cost |
| --- | --- | --- |
| Qwen3.5-4B, untrained (Modal) | **76%** | — |
| v1: SFT, rank 32, lr 1e-4, 3 epochs | 70% | $0.19 (4.7 min, L40S) |
| v2: SFT, rank 32, lr 5e-5, 1 epoch | 75% (one row lost to a rollout 404, since fixed) | $0.07 (1.9 min) |

Nothing was promoted. Training on letter-only answers teaches the format, which a 4B instruct
model already has, and not the medicine; three epochs overfit and lost six points. The agent said
so, stopped, and priced the next options (on-policy distillation from Qwen3.5-9B, about $2.40, or
training on worked explanations instead of letters). Total spend: $0.32, evals included.

The run also caught its own grader: a first regex accepted any option letter and scored the base
model 100%; the agent noticed the score was implausible, wrote a `reward.py` that compares letters,
and re-ran the baseline before training. (A regex with a capture group now compares what it
captures with the reference.)

### GSM8K with RL on Qwen3.5-0.8B, the whiteboard's first experiment (2026-11-27)

The agent, asked to improve Qwen3.5-0.8B on GSM8K with RL under a $2 budget, imported 330 rows
(241 to train, 89 sealed), checked the number grader on controls before spending, and measured
the base model: **55.1% (49/89)** for $0.11. RL did not finish inside the budget, and the run is
recorded here for what it taught the harness, not as a result:

- the first RL launch failed at model load (Qwen3.5 is a vision-language checkpoint; the RL loop
  now loads it the way SFT does);
- the second was killed by a DNS drop on the laptop after $0.49 (Modal jobs now run detached and
  are followed through a log on Modal);
- the third ran on an A100 instead of the planned L40S and cost 1.7x its estimate, so the budget
  guard stopped it at step 22 of 30 with the adapter lost (estimates now price the dearest GPU
  Modal may pick; since then OpenTrain never stops a run over money: a job past its estimate warns and keeps going, and a stop the person asks for ends at the next step and keeps the adapter).

Training reward over the 22 steps moved between 30% and 60% without a clear trend. A three-step
RL smoke on the same model afterwards, with the fixes, ran end to end: reward 19% → 25%, $0.23.
