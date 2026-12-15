# Students: which model to train

Read from skill train/post-train. The catalog is src/opentrain/recipes/models.py; the `recipe students` tool prints
it live, with which trainers are connected here (`ready_on`). Vendor coding scores are the vendors' own,
on their own harnesses: they say what is worth trying, not what wins on the person's repos.

## The catalog

| Student | Params | Trains on | Context served/trained | Train price (Tinker, per M tokens) | Notes |
| --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3.5-4B | 4B dense | modal, runpod, tinker | 32,768 | $0.737 | cheapest self-hosted student; one L40S on Modal |
| Qwen/Qwen3.5-9B | 9B dense | modal, runpod, tinker | 32,768 | $1.463 | more headroom on real repos at about twice the cost; H100 on Modal |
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
2. Otherwise the cheapest student `ready_on` a connected trainer that can plausibly do the work:
   - a first run, or under ~100 verified tasks: Qwen3.5-4B or 9B. Cheap to train, cheap to score, and
     the R2E-Gym curve suggests small students saturate early (a 14B plateaued near 800 trajectories
     while a 32B kept improving), so a small one shows quickly whether the data helps;
   - the base scores near zero on the sealed set: a bigger student, not more training. Keep-what-passes
     and RL need some passes to learn from;
   - real repos with long traces: a 65K-context student (Qwen3.8-27B, Qwen3.6-35B-A3B, Inkling-2-Mini).
     Agent traces run long; 32K truncates many of them;
   - serving cost matters most: an MoE with few active parameters (Qwen3.6-35B-A3B at 3B active; Tinker
     prices training by active size too).
3. Say the choice and the reason in one line; ask only what to connect when no trainer can run it.

## Facts that bite

- **Thinking is off for coding students.** `request_extra` serves reasoning models with thinking off:
  the student is trained on transcripts without a thinking block, so it is served and scored the
  same way, before and after. Turning thinking on for one side of a comparison breaks it.
- **Tool calls need the right parser.** Each catalog entry carries its vLLM tool parser (qwen3_coder
  for Qwen3.5+, gemma4, inkling). A model outside the catalog serves through its family's parser, or
  without tool calling; then every attempt edits nothing (`eval doctor`: setup_broken).
- **Same family for distillation.** On-policy distillation needs the teacher's tokenizer to match.
  Known pairs are `TEACHERS` in src/opentrain/recipes/defaults.py (Qwen3.5 0.8/2/4B → Qwen3.5-9B).
  Qwen3.5-9B → Qwen3.8-27B is unverified: check the tokenizers match first (starting point, sweep it).
- **One GPU on Modal.** LoRA there goes up to about 40B (H200); loops that hold a policy, a sampler
  and a teacher on one GPU go up to about 30B combined (`loop_gpu`).
- **Learning-rate multipliers** per student are in recipes.md.

## Sources

- src/opentrain/recipes/models.py: each entry's `source` (model cards and vLLM recipes, read 2026-11-27).
- Tinker models and pricing: tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/
- Jain et al., R2E-Gym (2025), arXiv:2504.07164: the data-scaling curve by model size.
