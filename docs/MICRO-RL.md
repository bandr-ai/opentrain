# Hack Hour micro RL rehearsal

## Reproduced locally

From a fresh checkout with uv and sufficient disk for PyTorch, run

```sh
uv sync --extra dev
uv pip install torch==2.15.0 transformers==5.27.1 peft==0.22.0
OPENTRAIN_TRACE_CAPTURE=0 .venv/bin/python scripts/micro_rl.py ./micro-results
```

Use a new output directory. The first run needs the tiny Qwen2 test checkpoint from Hugging Face. The script saves five LoRA adapters and results.json. For an offline rerun with cached weights set HF_HUB_OFFLINE=1.

The model selects + or - to complete x _ 1 from an example assertion. It sees four training prompts with two function names, two signs and four samples per prompt. Three Python checks supply binary reward. OpenTrain's harbor_rl.advantages centers rewards within each group. Policy.step trains rank 4 LoRA at 0.01 for 60 rounds. The constrained sampler and balanced advantages give a two-action experiment. Do not transfer this learning rate to 4B.

See micro-rl-results.json. On eight development prompts the five runs scored 20/40 before, 24/40 at round 20 and 28/40 at round 60. After choosing the length, another 16 prompts per seed with new function names scored 40/80 before and 44/80 after. All five saved models were reloaded and checked against the development score. These are repeated tests of the same operator rule, not independent repo tasks. They establish a working CPU demo only.

## Candidate paid rehearsal, still unverified

From this branch with Modal and Docker configured, use a dedicated project state, four distinct verified training task IDs, and separate held-out tasks. The project needs Harbor, pi and a working Modal setup. Check for other users of the same serving app first. The standalone command can incur charges outside the interactive approval flow.

```sh
uv sync --extra dev --extra modal
OPENTRAIN_TRACE_CAPTURE=0 .venv/bin/python -m opentrain.recipes.backends.modal_rl \
  --state "${STATE:?project state directory}" --tasks "${TRAIN_IDS:?comma-separated training IDs}" \
  --base-model Qwen/Qwen3.5-4B --steps 1 --per-step 4 --k 4 --workers 4 \
  --learning-rate 0.00003 --lora-rank 32 --where docker
```

Pilot short train tasks only. Prefer groups with 1–3 passes from four attempts. Check rg, pytest, Python and tool schemas in the rollout image. The runner registers an adapter only when at least one group has signal and training succeeds. A flat run exits nonzero. The command does not automatically benchmark, enforce a total dollar cap or shut down serving. Score the base and registered version on the same frozen tasks with eval_request, record errors separately, and stop serving. Verify the complete flow before offering it live.
