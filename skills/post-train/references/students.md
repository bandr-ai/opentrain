# Students: which model to train

Read from skill train/post-train. The catalog is src/opentrain/recipes/models.py; the `recipe students` tool prints
it live, with which trainers are connected here (`ready_on`). Vendor coding scores are the vendors' own,
on their own harnesses: they say what is worth trying, not what wins on the person's repos.

## The catalog

| Student | Params | Trains on | Context served/trained | Train price (Tinker, per M tokens) | Notes |
| --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3.5-4B | 4B dense | modal, runpod, tinker | 32,768 | $0.737 | |
| Qwen/Qwen3.5-9B | 9B dense | modal, runpod, tinker | 32,768 | $1.463 | |
| google/gemma-4-E4B-it | 8B total, 4.5B active | modal, runpod | 32,768 | not on Tinker | its tool parser needs a newer vLLM than OpenTrain pins |
| Qwen/Qwen3.8-27B | 27B dense | tinker, modal, runpod | 65,536 | $4.103 | vendor: SWE-bench Pro 61.7, Terminal-Bench 2.1 73.0 (Claude Code harness); LoRA fits one H200 |
| Qwen/Qwen3.6-35B-A3B | 35B total, 3B active | tinker, modal, runpod | 65,536 | $1.177 | MoE: fast and cheap to serve for its size; Verified 73.4% (secondary source) |
| google/gemma-4-31B-it | 31B dense | modal, runpod | 32,768 | not on Tinker | needs an 80 GB GPU to serve |
| thinkingmachines/Inkling-2-Mini | 26.4B total, 5.4B active | tinker | 65,536 | $0.75; free tier (rate-limited, 64K) | vendor: Verified 79.2% (bash only), Terminal-Bench 2.1 71.6%; trained and served on Tinker |
| thinkingmachines/Inkling-Small | 276B total, 12B active | tinker | 65,536 | $1.73 | vendor: Verified 80.2% (bash only) |
| thinkingmachines/Inkling-2-Small | 594B total, 17B active | tinker | 65,536 | $1.50 | Tinker only |

Prices are from TRAIN_USD_PER_MTOK in src/opentrain/recipes/backends/tinker.py (as of 2026-11-27); longer
context variants cost more (Qwen3.5-4B at 262K: $1.34; Qwen3.8-27B at 262K: $7.46). Modal and RunPod
bill GPU time: see `recipe estimate`, never a guess.

## How to pick

1. **The one they named**, by exact id. A concern gets one line, not a question.
2. Otherwise your call, from the facts: price each candidate with `recipe estimate` / `research price`
   (every GPU that holds it, minutes and dollars), and weigh what the evidence says about the work:
   - the R2E-Gym curve: a 14B plateaued near 800 trajectories while a 32B kept improving;
   - keep-what-passes and RL learn only from passes, so a base that scores near zero gives them nothing;
   - agent traces run long: a 32K context truncates many of them (the 65K students are listed above);
   - an MoE with few active parameters serves cheaply for its size (Tinker prices training by active size too).
3. Say the choice and the reason in one line; ask only what to connect when no trainer can run it.

## Facts that bite

- **Thinking: off by default, the same on both sides.** `request_extra` serves reasoning models with
  thinking off because trace data has no thinking blocks to train on. On is a valid choice to measure; a
  version is served with the setting it was trained and scored with. A comparison with thinking on for one
  side only measures the setting, not the training.
- **Tool calls need the right parser.** Each catalog entry carries its vLLM tool parser (qwen3_coder
  for Qwen3.5+, gemma4, inkling). A model outside the catalog serves through its family's parser, or
  without tool calling; then every attempt edits nothing (`eval doctor`: setup_broken).
- **Same family for distillation.** On-policy distillation needs the teacher's tokenizer to match.
  Known pairs are `TEACHERS` in src/opentrain/recipes/defaults.py (Qwen3.5 0.8/2/4B → Qwen3.5-9B).
  Qwen3.5-9B → Qwen3.8-27B is unverified: check the tokenizers match first.
- **One GPU on Modal.** OpenTrain's own loop runs on one GPU, so what fits is set by memory (`loop_gpu`:
  the policy, for the sampling methods a sampler, for distillation the teacher); past that, a multi-GPU
  framework.
- **Learning-rate multipliers** per student are in recipes.md.

## Sources

- src/opentrain/recipes/models.py: each entry's `source` (model cards and vLLM recipes, read 2026-11-27).
- Tinker models and pricing: tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/
- Jain et al., R2E-Gym (2025), arXiv:2504.07164: the data-scaling curve by model size.
