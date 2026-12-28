# Recipes: settings per method, and what our own runs measured

Read from skill train/post-train. Every number here is a starting point for a sweep, not an optimum for
the person's task: the sealed score decides. Where a number has no source it says "starting point,
sweep it". Sources are listed at the end and cited inline as [n].

## Where the defaults live in the code

| What | Default | Where |
| --- | --- | --- |
| Coding training job (`run train`) | SFT, LoRA rank 32, 2 epochs, lr 1e-4, batch 8, max 16,384 tokens per example | `TrainSpec` in src/opentrain/kernel/plugs.py |
| Dataset recipes (`recipe defaults`) | one plain value per method, the same for every model and dataset size (SFT: rank 32, 2 epochs, lr 1e-4, batch 8); the result lists every setting it defaulted | `DEFAULTS` in src/opentrain/recipes/defaults.py |
| Training-set filters (`run build`) | dedup, decontaminate, drop_tool_loops, max_turns:80, in_repo, edits_only, ended_well | src/opentrain/recipes/data/recipe.py |
| GPU (Modal, RunPod) | none by size and no guessed speed table: every GPU that holds the run, priced. Nothing measured: by published peak compute, highest first, each with a range from no speed-up to the peak ratio (held at the safe end). Two or more measured: those first by measured $ x minutes, with the trade-off between them; a measured GPU both slower and dearer than another measured one after those. With no `gpu` the run starts on the first and says why; a measured run shows its utilization (share of the GPU's peak used) | `quote` in src/opentrain/recipes/backends/modal_backend.py |

`run train` takes `epochs`, `lora_rank` and `learning_rate`; the coding path trains SFT only. The data
recipe (`run build` with `recipe`: filters and a mix of attempts, traces and public) is the other half.

## Learning rate

**The LoRA multiplier idea.** The best LoRA learning rate is about 10x the best full fine-tuning rate,
consistently across SFT and RL, and about 15x for short runs under ~100 steps [1]. So never copy a
full-fine-tune paper's rate onto a LoRA run without that factor, and never the reverse.

**Calibrated starting points by model** [2][3]. Tinker's table gives one AdamW LoRA rate per model:
`reference_lr` 7.5e-4 for Qwen3-8B (rank 32, about 128 examples per update, several hundred steps,
linear decay to zero), times a per-model multiplier measured on short sweeps:

| Student | Multiplier [3] | Rate at batch 128 | Scaled to batch 8 (x0.25) |
| --- | --- | --- | --- |
| Qwen/Qwen3.5-4B | 0.45 | 3.4e-4 | ~8e-5 |
| Qwen/Qwen3.5-9B | 0.55 | 4.1e-4 | ~1.0e-4 |
| Qwen/Qwen3.8-27B | 0.57 | 4.3e-4 | ~1.1e-4 |
| Qwen/Qwen3.6-35B-A3B | 0.50 | 3.75e-4 | ~9e-5 |
| thinkingmachines/Inkling-2-Mini | 0.72 | 5.4e-4 | ~1.4e-4 |

The batch-8 column applies the square-root batch rule from [2] (rate x (B_new / B_tuned)^0.5 =
(8/128)^0.5 = 0.25). That rule holds in the small-batch regime and ignores the token-budget term
(rate falls roughly as total tokens^-0.25), so treat the column as a starting point, sweep it. It
agrees with our coding default of 1e-4 at batch 8, which is why that default stands.

**Moving a rate.** A rate tuned on one model transfers to another as rate x mult(new) / mult(old),
everything else fixed [2]. Do not apply a factor twice: a tuned rate already contains its objective,
batch and schedule.

**By objective** [2]: RL about 0.1x the SFT rate (limited MATH evidence, the conservative end of a
measured 0.1-0.4x); on-policy distillation 0.25x (a heuristic, not measured). Our dataset recipes default
to RL 4e-5 and OPD 1e-4 for every model size.

## LoRA rank and layers

- Rank 32 is the default for SFT [2]. 64-128 adds capacity for large, varied data; 8-16 is enough for a
  narrow adaptation. Very low ranks sometimes prefer a slightly lower rate (0.85-0.96x at rank 8) [2].
- All linear layers, MLP included. Attention-only LoRA underperforms even at matched parameter count [1].
  (goal/efficient uses attention-only on purpose, to leave knowledge untouched.)
- RL needs very little capacity: LoRA matched full fine-tuning at rank 1 [1]. Rank is not the lever
  for RL; data and reward are.
- LoRA tolerates large batches worse than full fine-tuning, and more rank does not fix it [1]. Keep
  batches small (8 to 32 examples) unless a sweep says otherwise.
- SFT capacity: on large datasets LoRA falls behind full fine-tuning gradually, with no sharp floor [1].
  At thousands of long agent traces, try rank 64 before concluding the data does not help.

## SFT (rung 1)

| Setting | Start | Why |
| --- | --- | --- |
| epochs | 2; 1 above a few thousand examples; at most 3 | MedQA run below: 3 epochs on 270 rows lost 6 points, 1 epoch held. Golubev et al. trained RFT for 1 epoch [6] |
| steps | aim for 100+ optimizer steps [2] | 300 examples at batch 8 is ~38 steps per epoch: fine for a narrow set, few for a broad one |
| batch | 8 | LoRA prefers small batches [1] |
| max tokens | 16,384, up to the student's context (32,768 for 4B/9B, 65,536 for 27B and 35B-A3B) | assistant turns past the cap are cut, and an example whose every assistant turn starts after it is rejected (gpu_train) |
| data mix | person's traces + verified passes; public trajectories (`data public_traces`) when own passes number under a few hundred | SWE-Gym 491 trajectories, R2E-Gym 3,321, SWE-smith 5,016 [7][8][9] |
| per task | at most 3 trajectories per task | SWE-smith's cap [9]; one task should not dominate |

Signs it is working: training loss falls through the first epoch and flattens; the sealed score
moves. Loss near zero within one epoch on a few hundred rows is memorisation (fewer epochs or more data).

## Keep-what-passes (rung 2: rejection sampling, RFT)

| Setting | Coding (here) | Datasets (here) | Papers |
| --- | --- | --- | --- |
| attempts per task | `run sample` n 4 | 8 samples per prompt | Golubev et al.: 10 [6]; DeepSWE-style RL groups 8-16 |
| kept per task | the shortest pass (`run build`) | up to 2 distinct passes | all passes, 6,548 from 7,249 tasks [6] |
| rounds | 1, scored | 2 | SWE-Gym iterated 2 rounds: +0 to +3 points [7] |
| learning rate | the SFT rate | half the SFT rate, batch 16 | 5e-6, batch 64, 1 epoch, 50 steps, 65k context (Golubev et al.; a full-weight setting, so x10 for LoRA per [1]: starting point, sweep it) [6] |

Tasks passed 0 of n teach nothing; n of n still teach a shorter path. When few tasks yield a pass,
first see how the attempts ended (`jobs status` `attempts`): failed tests, timeouts and out_of_tokens call
for different things. The options, each with a cost: more attempts per task (more chances on hard tasks; n times the
attempts and the time, at the same number running at once); more time per attempt (`eval_agent_seconds`, the same
for before and after); easier or generated tasks; SFT first so the student passes more.

## On-policy distillation (rung 3)

The student answers; a bigger model of the same family scores every token it wrote (per-token reverse KL,
discount 0) [4]. Dense signal, no verifier and no reference answers needed: the cheapest route when tasks are
few but prompts are many. Teacher and student must share a tokenizer (`TEACHERS`, or any `teacher` you name).
Single-turn here (`run dataset method=opd`); for a coding agent, an external harness through `run command`.

**Decide from the match, not from the teacher's size.** A smoke run (`smoke=true`) measures it on the student's
own answers before the real run is priced, one smoke run per teacher you consider:

| It says | What it means |
| --- | --- |
| top 64 next tokens shared (overlap) | how close the two models are. In Semi-OPD's 17 pairs [12] fixed answers won most where overlap was low (about 57-64%), and the two came out about level where it was high (about 72-89%) |
| the teacher would also end where the student ends | low: the teacher thinks the answers stop too early or too late, so lengths will move |
| cut off | above a few percent, raise `max_new_tokens` first: a cut answer teaches no ending |
| repeating | the student already loops at this temperature: fix that before distilling |

The match does not say the teacher is better at the task. Score the teacher on the dev rows (`eval`) too: a
stronger but more distant teacher did worse than a closer one in MOPD [13].

**`rollouts`.** `fixed` (default): the starting student answers every prompt once, the teacher scores once, then
the student trains. One model has the GPU at a time, so a bigger teacher fits, and the scored answers are kept:
`rollouts_from=<that run>` tries another learning rate, rank or step count without paying for them again. It
beat fresh answers on 14 of 17 pairs [12]. `fresh`: sampled and scored again at every step. Better when the
student is a base model [12], and worth a comparison when overlap is high. These results are full fine-tuning at
lr about 1e-6; with LoRA they are not measured, so compare on dev rows when the time allows.

**Warm start.** SFT on the same teacher's answers first helps a base student and can hurt an instruct one [12].

**Learning rate.** 1e-4 with LoRA (Tinker's recipe: rank 64, 1,024 prompts x 4 a step [5]) at 64 prompts a step
here. Rank 32 LoRA trailed full fine-tuning by 13% after SFT but only 6% after distillation [4].

**Reading the run.** The loss says nothing: SWE-OPD saw it fall while the model collapsed into repetition [14].
Read `kl` (fresh) or `gap` (fixed: how far apart the two models' log-probabilities are on the same answers), both
falling, and the health checks: cut off, repeating, length. When the share of broken answers rises 30 points over
the start, a second batch confirms it, and the run stops at the last healthy step. After a collapse: lower the
learning rate (with `rollouts_from`, for the price of training alone), or take a closer teacher. Choose between
saves with `eval pick` on dev rows, not by gap.

## Multi-turn GRPO (rung 4)

Our single-turn `rl`: GRPO with a group-mean baseline and no std normalisation, token-mean loss, one
on-policy step per batch, lr 4e-5, 16 prompts x 8 samples, temperature 1.0. For agent RL the papers add:

- **DAPO** [10]: clip-higher, dynamic sampling (drop groups whose rollouts all pass or all fail: zero
  advantage), token-level loss, overlong shaping. Golubev et al. used it with 10 rollouts per task,
  up to 40 then 80 turns, 65k then 131k context, and removed tasks always or never solved [6].
- **DeepSWE** [11]: Qwen3-32B, 4.5k R2E-Gym tasks, 64 tasks x 8 rollouts per step (512 containers),
  200 steps, 64 H100s for 6 days. Their GRPO variant: clip-higher, no KL term, no entropy term (it
  destabilised training), no std normalisation, leave-one-out advantages, and "compact filtering":
  episodes that hit the context cap, the step cap or a 20-minute timeout are masked from the loss.
- **Sampler settings are part of the algorithm.** Golubev et al. lost accuracy after 5-10 iterations
  when a vLLM upgrade turned on top_k / min_p: a truncated sampling distribution biases the
  importance ratio. Sample at temperature 1.0 with no extra filters [6].

## Driving RL rounds on coding tasks (`run sample`, `run rl`)

There is no fixed number of rounds, tasks or attempts: they depend on the person's tasks, the student and the
goal, so you choose them each round and say why.

1. **Find the signal.** `run sample` on training tasks with the current model (the base, or the latest
   version), n 4 to 8 as a start. Training tasks are theirs, generated in their repos, or public task environments that
   fit their work (`tasks import`). Only tasks it passes sometimes teach anything; the result lists them. If none are
   mixed, the options above apply (more or easier tasks, SFT first, more attempts or time per attempt).
2. **Update once.** `run rl sample=<job>`. Decide per update:
   - `timeouts`: `fail` when stalling to the cap is the model's own fault (the default, as evals count it);
     `skip` for a task whose cap is tight for honest work. Per task: `{"slow-task": "skip", "*": "fail"}`.
   - `updates`: small optimizer steps, one per task by default. Fewer with many small groups.
   - `learning_rate`: 4e-5 unless set (reported as defaulted).
   - `warmup`: a fresh optimizer ramps up over the update by default; set 0 to run at the rate.
   - `efficiency`: a little less reward for long passes, when the person cares about speed.
3. **Look before the next round.** Sample the new version on the same mixed tasks: did their pass rate move?
   Tasks it now always passes drop out; tasks that turned mixed come in. Every few rounds score it on sealed
   tasks (`eval version`) beside base.
4. **Another round or not** is your call from what each round reports: the mixed tasks' pass rate, the
   sealed score when you scored it, how many tasks are still mixed, and the round's cost (a sampling job plus
   a short GPU update; say so in the plan step). The person saying stop ends it.

Guards that hold whatever you choose: attempts come from training tasks only; an update learns only from the
model that made them (never a frontier teacher's attempts: those are SFT data); it goes on from that model's
own weights and optimizer, so a version trained elsewhere is refused; a batch with no signal trains nothing.

## What our own runs measured (docs/RECIPES.md)

| Run | Setting | Result |
| --- | --- | --- |
| Support tickets → 4 labels, Qwen2.5-0.5B, 54 train / 24 sealed | SFT rank 16, lr 2e-4, 4 epochs, batch 8 | 42% → 96-100%, $0.02 of training; two evals of the same version differ by one row |
| MedQA (USMLE MCQ), Qwen3.5-4B, 270 train / 100 sealed | SFT rank 32, lr 1e-4, 3 epochs | 76% → 70%: letter-only answers teach format, not medicine; 3 epochs overfit |
| same | SFT rank 32, lr 5e-5, 1 epoch | 75%: no gain, not promoted |
| GSM8K RL, Qwen3.5-0.8B, 241 train / 89 sealed | GRPO | base 55.1%; RL did not finish within its budget; a 3-step smoke moved reward 19% → 25% |
| Coding, one laptop, 39 sessions | mining | 12 coding sessions, 1 task accepted after certification: sessions alone yield few tasks, so add commit history and generated tasks |

No coding training run has been measured here yet, so every coding setting above is a starting point,
sweep it.

## Sources

1. Schulman et al., "LoRA Without Regret", Thinking Machines (2025). thinkingmachines.ai/blog/lora
2. tinker-cookbook, skills/research/references/hyperparams.md (read 2026-12-03).
3. tinker-cookbook, tinker_cookbook/lr_multipliers.json (read 2026-12-03).
4. Lu et al., "On-Policy Distillation", Thinking Machines (2025). thinkingmachines.ai/blog/on-policy-distillation
5. tinker-cookbook, skills/research/references/distillation.md.
6. Golubev et al., "Training Long-Context, Multi-Turn Software Engineering Agents with Reinforcement Learning" (2025). arXiv:2508.03501
7. Pan et al., "Training Software Engineering Agents and Verifiers with SWE-Gym" (2024). arXiv:2412.21139
8. Jain et al., "R2E-Gym: Procedural Environments and Hybrid Verifiers for Scaling Open-Weights SWE Agents" (2025). arXiv:2504.07164
9. Yang et al., "SWE-smith: Scaling Data for Software Engineering Agents" (2025). arXiv:2504.21798
10. Yu et al., "DAPO: An Open-Source LLM Reinforcement Learning System at Scale" (2025). arXiv:2503.14476
11. Agentica and Together AI, "DeepSWE" (2025). together.ai/blog/deepswe
12. Zhao, Fu et al., "When Do We Need On-Policy Distillation? Distilling on Offline Student Rollouts Is Often Better" (Semi-OPD, NVIDIA, 2026). arXiv:2610.11291
13. Ma et al., "MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training" (2026). arXiv:2606.30406
14. He, Chen, Guo et al., "SWE-OPD: On-Policy Distillation for Agentic Coding" (2026). arXiv:2611.21020
