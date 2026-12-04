# Smoke tests: TRL, ART and SkyRL on Modal

Goal: prove each framework integration runs for real, end to end, on the smallest job that can still fail in
the ways that matter. A pass means the job starts on a Modal GPU, trains a few steps, leaves a LoRA adapter,
reports its cost, and the numbers look sane. These runs say nothing about quality.

Written 2026-12-04 against PR #39 (`claude/frameworks-shared-layer`), from the runner code in
`src/opentrain/frameworks/` and the GPU and price tables in `backends/modal_backend.py`.

Tinker and River come later (phase 2, at the end): they cost cents, but Modal credits come first.

## The model and the data

**Model: `Qwen/Qwen2.5-0.5B-Instruct`** for every run. Small, ungated, a chat template, and the model the
earlier Modal smoke tests used.

**Data: GSM8K** (`openai/gsm8k`, config `main`, train split): grade-school maths word problems with a worked
answer ending in `#### <number>`. One file serves every method:

`smoke/gsm8k.jsonl`: the first 32 rows of the train split, each one chat example:

```json
{"messages": [
  {"role": "system", "content": "Solve the problem. Show your working, then give the final answer as a number on the last line."},
  {"role": "user", "content": "Natalia sold clips to 48 of her friends in April, ..."},
  {"role": "assistant", "content": "In May she sold 48/2 = 24 clips.\nAltogether she sold 48+24 = 72 clips.\n72"}
]}
```

- The assistant answer is GSM8K's worked answer with the `<<48/2=24>>` calculator notes removed and
  `#### 72` turned into a last line `72`.
- **SFT** trains on that answer.
- **RL and distillation** use the user's question as the prompt. The assistant answer is only the reference
  the grader checks against.
- **Grader:** `{"type": "number", "tolerance": 0.01}`, which checks that the last number in the model's
  answer equals the last number in the reference. It runs on the GPU, so TRL, ART and SkyRL can all use it.

The file is built once by a script (`smoke/make_data.py`, through Hugging Face's dataset viewer API, no
download of the full set) and committed, so every run trains on the same 32 rows.

## The five runs

All use LoRA rank 32 (`lora_rank` default) and seed 0.

| # | Framework | Method | Exactly what runs | Settings | GPU | Est. GPU time | Est. cost |
|---|---|---|---|---|---|---|---|
| **M1** | TRL | SFT | `SFTTrainer`, loss on the answer only | 32 rows, 1 epoch, batch 8 → **4 steps**, lr 2e-4, max 1024 tokens | L40S | ~4 min | ~$0.15 |
| **M2** | TRL | RL | `GRPOTrainer`, vLLM inside the job, Dr. GRPO advantages, token-mean loss, no KL | **3 steps** × 4 prompts × 4 samples, 256 new tokens, temp 1.0, lr 2e-5 | L40S | ~10 min | ~$0.35 |
| **M3** | TRL | Distillation (OPD) | `GKDTrainer`, student samples (`lmbda=1`), reverse KL to the teacher (`beta=1`) | Teacher **Qwen2.5-1.5B-Instruct**, **3 steps** × 4 prompts, 256 new tokens, lr 5e-5 | L40S | ~8 min | ~$0.30 |
| **M4** | ART | RL | ART's `LocalBackend`: its own vLLM server, our grader, `backend.train` (ART's GRPO-style loss) | **3 steps** × 4 prompts × 4 samples, 256 new tokens, lr 2e-5 | L40S | ~12 min | ~$0.45 |
| **M5** | SkyRL | RL | Ray + FSDP2 + vLLM colocated, GRPO advantages, our grader as a SkyRL env | 16 prompts, 4 per step × 4 samples → **4 steps** (SkyRL runs whole epochs), 256 new tokens, lr 2e-5 | L40S | ~15 min | ~$0.55 |

**Total: about $1.80 of GPU time**, plus a few cents of CPU for building the three images. **Budget to
approve: $5. Set a Modal spending limit of $10** as a backstop.

Why these choices:

- **3–4 steps:** enough to see a loss change and the step events stream; few enough to stay cheap.
- **256 new tokens:** a GSM8K answer from a 0.5B model fits; longer just costs time.
- **1.5B teacher, not 7B:** OpenTrain sizes the GPU from student + teacher. 0.5B + 7B asks for an
  A100-80GB (~$2.70/h); 0.5B + 1.5B fits an L40S (~$2.17/h). For a smoke test any teacher with the same
  tokenizer works. (The default map, `recipes.TEACHERS`, would pick 7B, so M3 sets `teacher` itself.)
- **RL learning rate 2e-5:** a normal LoRA RL value. With 3 steps the reward is not expected to move; we only
  check it is a real number.

## Prices

From Modal's per-second list (`modal_backend.RATES`), plus ~$0.22/h for the container's CPU and memory:

| GPU | Per second | Per hour, with CPU |
|---|---|---|
| L40S (48 GB) | $0.000542 | ~$2.17 |
| A100-80GB (fallback) | $0.000694 | ~$2.72 |
| H100 (fallback) | $0.001097 | ~$4.17 |

Every run asks for an L40S first and falls back to an A100-80GB, then an H100, if Modal has none free. A
fallback costs up to 2× the estimate.

Time is the cost, and startup dominates: pulling the model (~1 GB), starting vLLM (M2, M4, M5) and Ray (M5).
The **first run of each framework builds its image**, 5–15 minutes on CPU, cents, then cached; that time
isn't GPU time.

## The biggest money risk: a hung job

A framework job on Modal may run up to **12 hours** before Modal stops it (`opentrain_modal.py`,
`timeout=12 * 3600`). A hung job on an L40S would cost ~$26. Three guards:

1. The smoke runner **cancels any job that runs 3× past its estimated minutes** (cancel stops the Modal app).
2. A **Modal spending limit of $10**, set in the Modal dashboard before the first run.
3. Watch the Modal dashboard during M4 and M5, the runs with the most moving parts.

## What the smoke test looks like

### Step 0: build the runner (free)

No command today launches one job with a chosen framework and method (jobs go through the agent or the MCP
`train` tool). So: `scripts/smoke.py`, about 150 lines, run as:

```bash
uv run python scripts/smoke.py M2
uv run python scripts/smoke.py M2 --dry-run
uv run python scripts/smoke.py all
```

For one test ID it:

1. Builds the `TrainSpec` from the table above (model, method, `framework`, `extra` settings, grader).
2. Checks Modal is set up (`available()`) and stops with the reason if not.
3. Prints the estimate (`estimate()`); refuses if it is above the run's cap ($1.50 each).
4. Launches (`launch()`), prints each event as it arrives, and polls `status()`.
5. Cancels if the run passes 3× its estimated minutes.
6. Checks the result against the pass rules below.
7. Prints one result line and appends it to `smoke/results.jsonl`.

`all` runs M1 → M5 in order and **stops at the first failure**.

`--dry-run` builds and checks everything up to launch, so it costs nothing.

### What you see while it runs

```text
M2  TRL rl on Qwen/Qwen2.5-0.5B-Instruct (modal, L40S)  est. $0.35, ~10 min, cap $1.50
  log   building image trl[vllm,peft]==1.18.2 vllm==0.33.0 ...
  log   TRL rl: GRPOTrainer on Qwen/Qwen2.5-0.5B-Instruct
  step  1/3  loss 0.0123  reward 0.19   41s
  step  2/3  loss -0.0041 reward 0.25   63s
  step  3/3  loss 0.0087  reward 0.19   85s
  done  adapter saved
PASS  M2  3 steps  reward 0.19→0.19  $0.31  9.4 min  adapter ok
```

### What "pass" means

Every run:

- The job reaches `succeeded`, and its step events arrive while it runs, not all at the end.
- The step count is what was asked for (3, or 4 for SkyRL).
- Loss is a real number (not NaN, not missing). For RL, reward is a real number between 0 and 1.
- The adapter exists and has `adapter_config.json` (the runner already refuses to finish without one).
- The cost OpenTrain reports is within 2× of what Modal's dashboard shows for that app.
- Nothing is left running on Modal afterwards (`modal app list`).

Specific to each:

| Run | Also check | What it proves |
|---|---|---|
| M1 | Loss goes down across the 4 steps | SFT trains on the answer only, through TRL's prompt-completion format |
| M2 | vLLM starts inside the job; reward is logged each step | The TRL 1.18.2 + vLLM 0.33.0 pin works, and our grader runs as TRL's reward |
| M3 | Both models load on one L40S; the loss (the KL) is logged | GKD runs on-policy with our teacher setting |
| M4 | ART's server starts; `backend.train` returns; the adapter is copied from ART's checkpoint folder | The ART calls read from its source match the real 0.5.24 |
| M5 | Ray starts and shuts down; the adapter comes from `global_step_*/policy/lora_adapter` | The SkyRL overrides are accepted by 0.3.1's config, and the env registers |

Then one cancel test, on the cheapest run that fails safe: start **M1 again and cancel it after its first
step**. It must end `cancelled`, with no adapter, and the Modal app must be stopped. (~$0.05)

### The order

1. **Step 0:** write `smoke/make_data.py` and `scripts/smoke.py`; `--dry-run` all five. Free.
2. **M1, TRL SFT.** Cheapest; proves the Modal account, the image build and the adapter path.
3. **Cancel test** on M1.
4. **M2, TRL RL.** First vLLM-in-the-job run.
5. **M3, TRL distillation.**
6. **M4, ART.**
7. **M5, SkyRL.** Last: the most moving parts.

Stop after any failure. Read the log, fix the integration in its own commit, rerun only that test.

## What you need

- A Modal login on this machine (`modal token new`) with your credits on it, and a **$10 spending limit**.
- Nothing else: the model and GSM8K are public on Hugging Face.

## After the runs

- Update the README status table: "TRL, ART, SkyRL on Modal" goes from "no GPU run yet" to **Run live**, with
  steps, minutes and cost per framework.
- Record anything surprising in `docs/FINDINGS.md`.
- Commit `smoke/gsm8k.jsonl`, the two scripts and `smoke/results.jsonl`, so the runs can be repeated after
  any framework upgrade (the weekly update issue's "one tiny real run" step).

## Phase 2: Tinker and River (later)

Same idea, through each provider's API. Per-token prices, so each run costs cents:

- **Tinker:** Qwen3.5-4B; rejection, RL and distillation (SFT already ran). ~$0.15, plus ~$0.30 for one Harbor
  RL run.
- **River:** Qwen3.6-35B-A3B for SFT, rejection and RL; Qwen3.5-9B for distillation. ~$0.20.

Both add one alignment check: distillation with the teacher set to the student itself must score a KL of
about 0. Anything else means the per-token scores are off by one position, which is River's open unknown.
