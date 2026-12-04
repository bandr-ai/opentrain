# Training frameworks in OpenTrain: everything in one place

Status as of 2026-12-04. Covers PR [bandr-ai/opentrain#39](https://github.com/bandr-ai/opentrain/pull/39),
branch `claude/frameworks-shared-layer`: what was built, how each integration works, what was checked
against which docs, what is still unproven, the decisions taken and put off, and the plan to test it.

---

## 1. Where things stand

| Item | State |
|---|---|
| PR #39 | Open, pushed, **not to be merged until real test runs pass**. Up to date with `main` as of 2026-12-04 (merged in, see 1a) and mergeable |
| Unit tests | 886 pass with only the `dev` extra (as CI installs it); ruff clean |
| Real runs | **Only Tinker SFT** has run against a real key (before this PR). Nothing else in the PR has run on a real GPU or account |
| Next step | Smoke tests on Modal (TRL, ART, SkyRL), plan in section 9. Step 0 (free) not started yet |

### Commits in the PR (oldest first)

1. `b57267e` One copy of the RL math, and every trainer says what its loop runs
2. `b6affd2` Rejection sampling, on-policy distillation and RL on Tinker
3. `8e9286c` TRL, ART and SkyRL on Modal; RL on Harbor tasks on Tinker
4. `dedfbf3` TRL pinned to a vLLM it supports; checked every framework against its docs
5. `59dd914` River as a trainer: SFT, rejection sampling, OPD and RL on River AI's hosted training
6. `88cb71d` Weekly check that opens an issue when a framework has a newer release
7. `7ece0b4` River extra only on Python 3.12+, so the lockfile resolves

---

### 1a. Merging main (2026-12-04)

Main had moved 67 commits. Some of this PR's early work had already landed on main in its own form: the
shared recipes, Tinker's rejection/OPD/RL, and Harbor RL on Tinker (now run with **pi** working each task in
its own container). Main also added durable runs (saves along the way, resume, a stop before the time
limit, pinned images), **smoke runs** (a real run cut short), failure explanations, `opentrain gpus`, the
post-train skills, telemetry, and renamed `recipes.py` to `dataset_recipes.py`.

Resolution: main's version wins wherever main already had the feature. On top of it this branch adds TRL,
ART, SkyRL, River, the framework choice in the tools and CLI, and the weekly version check. Fixes the merge
needed:

- Framework images now ship `checkpoints.py`: main's `gpu_train.py` imports it at the top, so every TRL,
  ART and SkyRL runner would have failed to import on the GPU.
- River's teacher table moved to `dataset_recipes.py`.
- The framework tests now fake `datasets`, `peft` and `transformers`. They had passed only because this
  machine had those installed (transformers came in through river-client); in CI they would have failed.
- This branch's old Harbor test was dropped; main's `tests/test_harbor_rl.py` covers main's Harbor loop.

## 2. The model: trainer vs framework

Two separate ideas:

- **Trainer** = where the compute runs and who bills it: `modal`, `runpod`, `tinker`, `river`, `fireworks`,
  `local`. Each is a backend in `src/opentrain/backends/` with `available()`, `estimate()`, `launch()`,
  `status()`, `cancel()`.
- **Framework** = whose training loop runs on that compute: `own` (OpenTrain's loop), `tinker`, `river`,
  `fireworks`, `trl`, `art`, `skyrl`. Lives in `src/opentrain/frameworks/`.

Rules:

- `frameworks.NATIVE` maps each trainer to its default framework (modal → own, tinker → tinker, river → river,
  fireworks → fireworks). `framework_of(spec, trainer)` picks `spec.framework`, else `extra["framework"]`,
  else the native one.
- Every framework declares `Capabilities`: which methods it runs (sft, rejection, opd, rl) and, per method,
  which recipe options it applies (`thinking`, `prefer`, `length_penalty`, `lora_target`). `check()` refuses a
  job that asks for something the loop does not do, instead of silently dropping it. Menus, refusals and the
  agent's tool descriptions all read the same capabilities.
- The Trainfile has a `framework` line (left out = trainer's own; on modal also `trl`, `art` or `skyrl`).
- `opentrain frameworks` is a dry run that shows what each framework runs on each trainer.
- The package is called `frameworks/`, not `engines/`, because `engine.py` already means "one run of a goal".

### Who runs what

| Framework | Trainer | SFT | Rejection | OPD | RL | Harbor (multi-turn RL) |
|---|---|---|---|---|---|---|
| own | modal, runpod | ✓ | ✓ | ✓ | ✓ | |
| own | local | ✓ | | | | |
| tinker | tinker | ✓ | ✓ | ✓ | ✓ | ✓ (RL) |
| river | river | ✓ | ✓ | ✓ | ✓ | |
| fireworks | fireworks | ✓ | ✓ | | ✓ | |
| trl | modal | ✓ | | ✓ (GKD) | ✓ (GRPO) | |
| art | modal | | | | ✓ | |
| skyrl | modal | | | | ✓ | |

---

## 3. The shared recipes (`backends/algorithm.py`)

One copy of the method logic, used by every loop that runs inside OpenTrain's workers (own, Tinker, River):

- `DEFAULTS` per method:
  - rejection: `rounds 2, samples 8, keep 2, temperature 1.0, max_new_tokens 512`
  - opd: `steps 40, prompts_per_step 16, samples 2, temperature 1.0, max_new_tokens 512`
  - rl: `steps 40, prompts_per_step 16, samples 8, temperature 1.0, max_new_tokens 512`
  - `settings(spec)` = defaults overlaid with `spec.extra`.
- `final_answer()` grades what comes after `</think>`.
- `shaped()` applies `length_penalty` to the reward (same for every loop, including the TRL/ART/SkyRL
  runners, which ship `algorithm.py` as a loose file to the GPU).
- `cosine()` LR schedule.
- RL is Dr. GRPO-style advantages (no std scaling) with a token-mean loss, no KL term.

The recipes drive a **policy** object, so each trainer only implements:

- methods: `sample`, `decode`, `token_logprobs`, `load_teacher`, `drop_teacher`, `set_lr`, `step`;
- attributes: `s` (settings), `spec`, `usage` (token counts for billing); `stop()` for cancel.

Teacher defaults (`dataset_recipes.py`, `teacher_for(base, trainer)`):

- Modal / own: Qwen3.5-0.8/2/4B → Qwen3.5-9B; Qwen3-0.6/1.7/4B → Qwen3-8B; Qwen3-8B → Qwen3-14B;
  Qwen2.5-0.5/1.5/3B-Instruct → Qwen2.5-7B-Instruct.
- Tinker: Qwen3.5-4/9B and Qwen3.6-35B-A3B → Qwen3.5-397B-A17B; Inkling-2-Mini → Inkling-2-Small;
  Inkling-Small → Inkling.
- River: Qwen3.5-9B and Qwen3.5-122B-A10B-FP8 → Qwen3.5-397B-A17B-FP8. (A Kimi pair was dropped: teacher and
  student were the same model.)

---

## 4. Each integration, how it works

### 4.1 Tinker (Thinking Machines' hosted training)

- Files: `backends/tinker.py`, `backends/tinker_worker.py`, `backends/harbor_rl.py`, `frameworks/tinker.py`.
- SDK: `tinker` 0.40.0, `tinker-cookbook` 0.7.1 (renderers). Key: `TINKER_API_KEY`.
- SFT: tinker-cookbook renderers build the training examples; Tinker's `cross_entropy` loss. **Already run
  against a real key.**
- Rejection, OPD, RL: through the shared recipes, with a Tinker policy (sampling client for samples,
  `importance_sampling` loss for RL, the teacher's per-token logprobs for OPD).
- Harbor RL (`extra["environment"] = "harbor"`, method `rl`): multi-turn RL on Harbor task folders. Defaults
  `max_turns 30, task_timeout 900, test_timeout 900, workers 8, context_tokens 16000`. Each step runs
  `prompts_per_step` tasks × `samples` attempts; the model acts through Tinker's OpenAI-compatible endpoint;
  the task's own tests give the reward.
- Prices in `tinker.py` (per million tokens; training / sampling output / prompt input), e.g. Qwen3.5-4B
  $0.737 / $1.005 / $0.33; Qwen3-8B $0.44 / $0.60 / $0.195; teacher Qwen3.5-397B-A17B input $1.65.
- **Qwen3-8B, Qwen3.5-9B-Base and Qwen3.5-35B-A3B-Base retire on Tinker on Dec 14 2026.**
- Docs check: Tinker's docs matched the code; nothing to fix.

### 4.2 River (River AI, Tinker-like hosted training)

- Files: `backends/river.py`, `backends/river_worker.py`, `frameworks/river.py`. Extra:
  `river = ["river-client>=0.24; python_version >= '3.12'"]`. **river-client needs Python 3.12+**; on 3.11
  `available()` says so. Key: `RIVER_API_KEY` (console: API Keys).
- Docs: https://docs.river.ai/, site https://river.ai/. Written against river-client 0.24.0.
- Client flow: `Client(api_key)` → `client.session(**tags)` (context manager) →
  `session.create_model(base_model, lora=LoraConfig(rank, train_attn, train_mlp, train_unembed), tokenizer)`.
- Training: `model.forward_backward(data, loss_fn)` (`.metrics["loss"]`), `model.optim_step(lr, beta1, beta2,
  grad_clip_norm)`; OpenTrain uses `beta1 0.9, beta2 0.99, grad_clip_norm 1.0`.
- Sampling: `model.sample(prompt_token_ids, num_samples, max_tokens, temperature, stop,
  return_prompt_logprobs)` → `list[list[Sample(tokens, logprobs, prompt_logprobs)]]`. Teacher scoring through
  `session.sample(base_model=teacher, ..., return_prompt_logprobs=True)`, aligned from the end.
- **Data layout is "pre-shifted"**: per-token fields are as long as `input_ids`; completion token j sits at
  index j−1; the last position is 0. Losses: `cross_entropy` takes `input_ids + weights`;
  `importance_sampling` takes `input_ids + old_logprobs + advantages`.
- Renderers: `river_client.renderers.get_renderer(model)`, `build_training_example(...).to_dict()`,
  `build_prompt_str`, `get_stop_strings`, `TrainOnWhat.ALL_ASSISTANT`. OPD refuses a teacher whose tokenizer
  differs.
- Saving: `save_weights(name, mode="inference")` → `river://run/sampler_weights/<name>`. **No API to download
  an adapter**; the console offers an HF export script. Serving is OpenAI-compatible at
  `https://api.river.ai/v1` with `RIVER_API_KEY` (`serving.py` maps `river://` checkpoints there).
- Prices: `https://console.river.ai/api/public/pricing`, copied into `PRICES` (as of 2026-12-03), per million
  tokens train / input / output, e.g. Qwen3.6-35B-A3B-FP8 $1.00 / $0.33 / $0.82 (cheapest), Qwen3.5-9B
  $1.46 / $0.66 / $1.99, Qwen3.5-397B-A17B-FP8 $10.0 / $3.32 / $8.30. A model not in the table is refused, no
  guessing.
- Registered everywhere: `frameworks/__init__` (FRAMEWORKS, NATIVE), `backends/__init__` (BACKENDS),
  `serving.py`, `service.py` (base-model scoring), `core/integrations.py`, `core/tools/train.py`,
  `trainfile.py` EXPLAIN, `agents/train.md`, README.
- Tests: `tests/test_river.py`, 8 tests against a fake `river_client` that follows 0.24.0's signatures.

### 4.3 TRL, ART, SkyRL on Modal (external frameworks)

How every external framework runs (`frameworks/remote.py`, `backends/opentrain_modal.py`):

- `External(name, runner, pins, methods, options, docs, note, ...)` describes the framework: an exact-pinned
  image and a runner script.
- Modal runs it in `OT_MODAL_MODE=framework`: the runner is `python <runner> spec.json rows.jsonl <adapter
  dir>`, shipped with `common.py`, `gpu_train.py`, `algorithm.py`, `graders.py` as loose files (OpenTrain
  itself is not installed on the GPU).
- The runner prints `OT_EVENT {json}` lines (`step`, `log`, `summary`, `error`) and must leave a PEFT adapter
  (`adapter_config.json`); otherwise it fails.
- Stop-early is a file (`OT_STOP_FILE`) Modal's side creates; cancel stops the Modal app.
- The reward is always the dataset's grader run on the GPU (exact, contains, regex, number, json, python),
  shaped by `length_penalty`. Judge and command graders are refused for these loops.
- GPU choice: `loop_gpu`/`train_gpu` by model size; ≤6B (student + teacher) → `L40S, A100-80GB, H100`
  (Modal takes the first free). `extra["gpu"]` or `extra["gpus"]` override.
- **Modal function timeout for framework jobs is 12 hours** (`timeout=12 * 3600`). A hung job can bill a lot.

**TRL** (`frameworks/trl.py`, `runners/trl_run.py`)

- Pins: `trl[vllm,peft]==1.18.2`, `vllm==0.33.0`, `datasets`. (Was vllm 0.21, outside TRL's supported range
  `>=0.23,<0.34`: fixed after reading the docs.) `VLLM_ENABLE_V1_MULTIPROCESSING=0`.
- SFT: `SFTTrainer`, prompt-completion rows (loss on the answer only), cosine schedule, batch via
  `device_batch` (default 4) × gradient accumulation.
- RL: `GRPOTrainer`, vLLM colocated (`vllm_gpu_memory_utilization` 0.3 by default),
  `scale_rewards="none"`, `loss_type="dapo"`, `beta=0` (Dr. GRPO advantages, token-mean loss, no KL), one
  optimizer step = `prompts_per_step` groups of `samples`.
- OPD: `trl.experimental.gkd.GKDTrainer` with `lmbda=1` (always the student's own samples) and `beta=1`
  (reverse KL). Teacher loads on the same GPU and must share the tokenizer.
- Reporter fires on `loss` or `reward` in TRL's logs.

**ART** (`frameworks/art.py`, `runners/art_run.py`)

- Pin: `openpipe-art[backend]==0.5.24`. RL only. ART picks LoRA layers itself (`lora_target` refused).
- `LocalBackend` serves the model with vLLM; the runner samples `samples` answers per prompt through
  `model.openai_client()`, scores them, builds `art.Trajectory`/`TrajectoryGroup`, and calls
  `backend.train(model, groups, learning_rate)`. ART's loss is its default **GRPO-style** loss (not CISPO, as an
  early note wrongly said). The adapter is copied from the last step's checkpoint folder.

**SkyRL** (`frameworks/skyrl.py`, `runners/skyrl_run.py`, `runners/skyrl_env.py`)

- Pins: `skyrl-train[vllm]==0.3.1`, `skyrl-gym==0.4.0`, base image
  `novaskyai/skyrl-train-ray-2.51.1-py3.12-cu12.8` (exists). RL only.
- Prompts become a SkyRL JSONL dataset whose env (`opentrain`, registered with `skyrl_gym`) scores with the
  dataset's grader. Config is SkyRL's `ppo_base_config` plus overrides: fsdp2, colocate all, GRPO advantages,
  no KL loss, LoRA rank/alpha/targets, vLLM generator. Runs in Ray via `BasePPOExp` with a tracker that
  reports steps.
- SkyRL runs whole epochs, so the step count is `epochs × (prompts / prompts_per_step)`; the last epoch may run
  past `steps`. Stop-early is not honoured (cancel is).
- Adapter: final checkpoint's `global_step_*/policy/lora_adapter`.
- Docs note: docs.skyrl.ai describes a newer SkyRL than 0.3.1; the config keys used were checked against the
  0.3.1 source and are correct for it.

---

## 5. How the code was written and checked

- Each framework was written against its **pinned version**, then four agents read the current docs and
  source for TRL, ART, SkyRL and Tinker and the code was fixed against them (commit `dedfbf3`). Findings:
  the TRL vLLM pin bug (fixed), the TRL reporter only firing on `loss` (now also `reward`), ART's loss
  description (fixed), SkyRL docs newer than our version (code correct for 0.3.1), Tinker matched.
- River was written from docs.river.ai and the river-client 0.24.0 package.
- Every integration is tested only against **fakes** of the library, built to its signatures. What the
  library computes is faked, so a real run is still the only proof.

### Open unknowns (only a real run settles them)

1. **River per-token alignment**: whether `prompt_logprobs` from the teacher line up with our pre-shifted
   positions (OPD) and whether old logprobs line up for RL. Test: OPD with teacher = student must give a KL
   of about 0.
2. River adapters can't be downloaded through the API (console export only).
3. How Tinker bills its OpenAI-compatible endpoint (used by Harbor RL and serving).
4. Whether the TRL/ART/SkyRL images build and run at all on Modal ("the pinned images are unproven").

---

## 6. Keeping up with library releases

Discussion summary:

- When a library releases, nobody upgrades in lockstep. Teams stay on a version that works and move when
  they need something (most often a new model).
- First-time users should just work; existing users shouldn't be broken by our upgrades; a new model may
  need a newer library.
- Considered and **put off (not P0, per the user on 2026-12-03)**: frozen per-version "stacks", per-project
  version locks, opt-in untested versions, side-by-side upgrade runs, prebuilt images.

What shipped instead (`88cb71d`):

- `src/opentrain/frameworks/tracked.py`: `tracked()` lists every library an integration was written against:
  tinker 0.40.0, tinker-cookbook 0.7.1, river-client 0.24.0, and trl / openpipe-art / skyrl-train /
  skyrl-gym read from the Modal image pins (one place to change a version). vLLM is not tracked on its own
  because TRL decides which vLLM it supports.
- `latest()` asks PyPI for the newest final, non-yanked release (pre-releases ignored).
- `--open-issues` (via `gh`): one issue per package, title "Framework update: <package>", label
  `framework-update`; opened if none, commented when a still newer release appears, left alone otherwise.
  The issue body has both versions, release history and docs links, the files to update, and a checklist
  (read docs first → update code → update `tracked.py` → tests → one tiny real run).
- `.github/workflows/framework-versions.yml`: Mondays 09:00 UTC + manual (`workflow_dispatch`); permissions
  `contents: read, issues: write`. **Scheduled workflows only run from `main`, so it starts after merge.**
- CONTRIBUTING.md "Framework integrations": read the new version's docs and source before changing an
  integration; one tiny real run before merging.
- Run locally: `uv run python -m opentrain.frameworks.tracked`. On 2026-12-04: **tinker 0.40.0 → 0.41.0 and
  trl 1.18.2 → 1.19.0 are behind**; the rest are current.

### Gap noticed, not built

Users get the exact versions we pinned for TRL/ART/SkyRL (Modal images), but Tinker and River are installed
with only a minimum version (`>=`), so a new user today gets tinker 0.41.0, which we never checked. Proposed
fix (a warning, not pinning): when a job starts, if the installed SDK differs from `tracked.py`, print one line
saying which version OpenTrain was checked against and how to install it. Not built; awaiting a decision.

---

## 7. Fixes made along the way

- River extra broke `uv sync`: river-client needs Python ≥3.12, the project allows ≥3.11, and uv locks every
  extra for every allowed Python. Fixed with a `python_version >= '3.12'` marker; `uv.lock` now includes
  river-client 0.24.0 (`7ece0b4`).
- River tests: cost rounded to 0 (assert tokens instead), `Version` needed every field, a `stop` callable was
  missing on `RiverPolicy`, registry test needed `river`.
- vLLM pin outside TRL's range (above).

---

## 8. Working rules for this repo

- **Never merge PR #39.** Commit and push are fine.
- **No paid or real runs without an explicit go**, with an amount.
- **No Claude attribution** anywhere: no `Co-Authored-By: Claude`, no "Generated with Claude Code", in
  commits, PRs or files. (Earlier commits were rewritten to remove it.)
- **Read the docs first** before writing or changing an integration.
- Version pinning / stacks: deferred, don't start it unless asked.
- GitHub: pushes to `bandr-ai/opentrain` need the `Alex-Hunterz` account active (`gh auth switch -u
  Alex-Hunterz`); `Manit-Testsigma` has no write access.
- Deferred engines: verl and miles (slime) come later. Not built: checkpoint/resume; Muse Glimmer and Gemma 4
  catalog entries (HF ids unverified).
- Harbor task folders are the environment format for multi-turn RL (no custom env.py).

---

## 9. Smoke test plan: TRL, ART, SkyRL on Modal

Decided order: Modal first (Modal credits available, these are the least proven), Tinker and River later.

### Model and data

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` for every run.
- **Data:** `smoke/gsm8k.jsonl`, the first 32 rows of GSM8K (`openai/gsm8k`, `main`, train), built by
  `smoke/make_data.py` through Hugging Face's dataset viewer API and committed. Each row:

  ```json
  {"messages": [
    {"role": "system", "content": "Solve the problem. Show your working, then give the final answer as a number on the last line."},
    {"role": "user", "content": "Natalia sold clips to 48 of her friends in April, ..."},
    {"role": "assistant", "content": "In May she sold 48/2 = 24 clips.\nAltogether she sold 48+24 = 72 clips.\n72"}
  ]}
  ```

  Calculator notes `<<48/2=24>>` removed; `#### 72` becomes a last line `72`. SFT trains on the answer; RL and
  OPD use the question as the prompt and the answer as the grader's reference.
- **Grader:** `{"type": "number", "tolerance": 0.01}`: the last number in the answer equals the reference's.

### The five runs (LoRA rank 32, seed 0, all on one L40S)

| # | Framework | Method | What runs | Settings | Time | Cost |
|---|---|---|---|---|---|---|
| M1 | TRL | SFT | `SFTTrainer` | 32 rows, 1 epoch, batch 8 → 4 steps, lr 2e-4, max 1024 tokens | ~4 min | ~$0.15 |
| M2 | TRL | RL | `GRPOTrainer` + vLLM in the job | 3 steps × 4 prompts × 4 samples, 256 new tokens, temp 1.0, lr 2e-5 | ~10 min | ~$0.35 |
| M3 | TRL | OPD | `GKDTrainer`, teacher **Qwen2.5-1.5B-Instruct** | 3 steps × 4 prompts, 256 new tokens, lr 5e-5 | ~8 min | ~$0.30 |
| M4 | ART | RL | `LocalBackend` + `backend.train` | 3 steps × 4 prompts × 4 samples, 256 new tokens, lr 2e-5 | ~12 min | ~$0.45 |
| M5 | SkyRL | RL | Ray + FSDP2 + vLLM | 16 prompts, 4 per step × 4 samples → 4 steps, 256 new tokens, lr 2e-5 | ~15 min | ~$0.55 |

- **Total ≈ $1.80** GPU, plus cents of CPU for three image builds (5–15 min each, first time only).
  Budget to approve: **$5**. Modal spending limit: **$10**.
- Why a 1.5B teacher: 0.5B + 7B (the default teacher) makes OpenTrain ask for an A100-80GB; 0.5B + 1.5B fits
  an L40S. M3 sets `teacher` explicitly.
- Modal prices (`modal_backend.RATES`, plus ~$0.22/h CPU and memory): L40S $0.000542/s ≈ $2.17/h;
  A100-80GB $0.000694/s ≈ $2.72/h; H100 $0.001097/s ≈ $4.17/h. A fallback GPU can double a run's cost.

### Guards against a hung job

1. The runner cancels any job 3× past its estimated minutes (cancel stops the Modal app).
2. Modal spending limit of $10.
3. Watch the Modal dashboard during M4 and M5.

### The smoke runner (`scripts/smoke.py`, to build in step 0)

There's no command to launch one job with a chosen framework and method from the shell. Main's own smoke mode
(a real run cut to 5 steps, through the `train` tool inside a chat) exists too; this script differs by running
the five tests back to back from the shell, with a cost cap and auto-cancel per run. Usage:

```bash
uv run python scripts/smoke.py M2
uv run python scripts/smoke.py M2 --dry-run
uv run python scripts/smoke.py all
```

For a test ID it:

1. Builds the `TrainSpec` (model, method, `framework`, `extra`, grader).
2. Checks `available()`.
3. Prints `estimate()` and refuses if it's above $1.50.
4. Calls `launch()` and streams events.
5. Polls `status()` and cancels the job at 3× its estimated time.
6. Checks the pass rules.
7. Prints one line and appends it to `smoke/results.jsonl`.

`all` runs M1→M5 and stops at the first failure. `--dry-run` stops before launch (free).

Expected output:

```text
M2  TRL rl on Qwen/Qwen2.5-0.5B-Instruct (modal, L40S)  est. $0.35, ~10 min, cap $1.50
  log   TRL rl: GRPOTrainer on Qwen/Qwen2.5-0.5B-Instruct
  step  1/3  loss 0.0123  reward 0.19   41s
  step  2/3  loss -0.0041 reward 0.25   63s
  step  3/3  loss 0.0087  reward 0.19   85s
  done  adapter saved
PASS  M2  3 steps  reward 0.19→0.19  $0.31  9.4 min  adapter ok
```

### Pass rules

Every run:

- reaches `succeeded`, with step events arriving live;
- runs the asked number of steps;
- loss is a real number, and for RL the reward is between 0 and 1;
- leaves an adapter with `adapter_config.json`;
- the reported cost is within 2× of Modal's bill;
- nothing is left running (`modal app list`).

Per run:

| Run | Check | Proves |
|---|---|---|
| M1 | loss goes down over 4 steps | TRL prompt-completion SFT works |
| M2 | vLLM starts in the job; reward logged each step | TRL 1.18.2 + vLLM 0.33.0 pin; our grader as TRL's reward |
| M3 | both models load on one L40S; KL loss logged | GKD on-policy with our teacher |
| M4 | ART server starts; `backend.train` returns; adapter copied from ART's checkpoint | ART calls match the real 0.5.24 |
| M5 | Ray starts and stops; adapter from `global_step_*/policy/lora_adapter` | SkyRL 0.3.1 accepts our overrides; env registers |

Plus one **cancel test**: rerun M1 and cancel after step 1. It must end `cancelled`, with no adapter, and the
app stopped (~$0.05).

### Order

1. Step 0 (free): `smoke/make_data.py`, `scripts/smoke.py`, `--dry-run` all five.
2. M1, then the cancel test.
3. M2, M3, M4, M5.

Stop after any failure; fix in its own commit; rerun only that test.

Needed: the Modal login on this machine (`~/.modal.toml` exists) and `uv sync --extra modal --extra dev`
(the `modal` package is not in the project env yet). Model and GSM8K are public.

After: update the README status row "TRL, ART, SkyRL on Modal" to **Run live** with steps, minutes and cost;
note surprises in `docs/FINDINGS.md`; commit the data, scripts and results so the runs can be repeated after
any framework upgrade.

### Phase 2 (later): Tinker and River

- Tinker, Qwen3.5-4B: rejection, RL, OPD (SFT already ran) ≈ $0.15; one Harbor RL run ≈ $0.30 (needs Harbor,
  its sandbox and 2 tasks).
- River (Python 3.12+): Qwen3.6-35B-A3B for SFT, rejection, RL; Qwen3.5-9B for OPD with the 397B teacher
  ≈ $0.20.
- Both add the alignment check: OPD with teacher = student must give KL ≈ 0; RL's first step must show old and
  new logprobs agreeing.
- Keys: `TINKER_API_KEY`, `RIVER_API_KEY`.

---

## 10. Where the code is

| Area | Files |
|---|---|
| Framework registry, capabilities | `src/opentrain/frameworks/__init__.py`, `own.py`, `tinker.py`, `river.py`, `fireworks.py` |
| External frameworks | `src/opentrain/frameworks/remote.py`, `trl.py`, `art.py`, `skyrl.py`, `runners/` |
| Version tracking | `src/opentrain/frameworks/tracked.py`, `.github/workflows/framework-versions.yml` |
| Shared recipes | `src/opentrain/backends/algorithm.py`, `src/opentrain/recipes.py` |
| Modal | `src/opentrain/backends/modal_backend.py`, `opentrain_modal.py`, `gpu_train.py` |
| Tinker | `src/opentrain/backends/tinker.py`, `tinker_worker.py`, `harbor_rl.py` |
| River | `src/opentrain/backends/river.py`, `river_worker.py` |
| Graders | `src/opentrain/graders.py` |
| Tests | `tests/test_external_frameworks.py`, `tests/test_river.py`, `tests/test_tracked.py`, `tests/test_backends.py` |
| Docs | `README.md` (status table), `CONTRIBUTING.md`, `docs/SMOKE-TESTS.md`, `agents/train.md` |
