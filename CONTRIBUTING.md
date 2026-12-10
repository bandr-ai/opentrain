# Contributing to OpenTrain

## Backend (Python)

```bash
uv sync --extra dev                 # the dev extra brings pytest and ruff
uv run --extra dev pytest -q        # plain `uv run pytest` lacks the dev extra and fails
uv run --extra dev ruff check src tests
opentrain stop; opentrain web       # restart the local server after changing Python code
```

Tests run without GPUs, keys or network: training backends have fakes, model calls use scripted
providers (`kernel/engines/scripted.py`), and servers run in-process (the `live` fixture in
`tests/conftest.py`). Recipes that need torch are skipped unless it is installed
(`uv run --with torch --with transformers --with peft pytest tests/test_recipes_cpu.py`).

## Web app (`web/`)

The frontend uses **pnpm 10.12.1** (pinned in `web/package.json`; `npm ci` will not work, there is
only a pnpm lockfile).

```bash
cd web
npx pnpm@10.12.1 install --frozen-lockfile
npx pnpm@10.12.1 run dev         # Vite on :5173, proxying /api to the server on :7477 (OPENTRAIN_URL)
npx pnpm@10.12.1 run typecheck && npx pnpm@10.12.1 run lint
npx pnpm@10.12.1 run build       # writes src/opentrain/web/app/; commit the result
```

The built bundle is committed so the Python package needs no Node. CI rebuilds it and fails if the
committed files differ from the source, so always commit the output of `pnpm run build`.

## Framework integrations

Tinker, River, TRL, ART and SkyRL are written against one version each, listed in
`src/opentrain/recipes/frameworks/tracked.py`. To add one or move one to a new version:

1. **Read the docs first.** Read that version's docs and changelog, and the parts of its source OpenTrain
   calls. The docs often describe a newer version than the one on PyPI, so check names against the source
   of the exact version you pin.
2. Write down what changed: renamed settings, removed calls, new defaults.
3. Update the integration and its version in `tracked.py` (and the image pin or module docstring that names
   it, with the date you read the docs).
4. Run the tests, then one tiny real run (a couple of steps) before merging.

A weekly workflow (`.github/workflows/framework-versions.yml`) opens a `framework-update` issue when one of
these has a newer release. It changes no code. Upgrade when a user needs something only the new version
has (most often a new model), not just because a release exists. Run the check locally with
`python -m opentrain.recipes.frameworks.tracked`.

## Commits and PRs

Small PRs, one concern each, with a description that matches the code and names any behaviour change.

## Environment variables

| Variable | What it does |
|---|---|
| `OPENTRAIN_SIGN_IN=1` | Require a sign-in link even on this machine (a shared computer) |
| `OPENTRAIN_SANDBOX=0` | Turn off the sandbox around the agent's shell, the verifier and Codex (not recommended) |
| `OPENTRAIN_EVAL_WORKERS` | Sealed tasks scored (and training tasks sampled) at once; default 6 |
| `OPENTRAIN_EVAL_CONCURRENCY` | Dataset-eval rows sent to a model at once when it is asked one request per row; default by provider |
| `OPENTRAIN_EVAL_STALL` | Seconds a dataset eval waits with no row answered before it fails; default 600 (more for long answers) |
| `OPENTRAIN_EVAL_DEADLINE` | Seconds a whole dataset eval may take; default a cold start plus each round of rows |
| `OPENTRAIN_AGENT_USD_CAP` | Most a chat may spend on the agent's own model (API billing); `0` or `off` for no cap. Default: `agent_usd_cap` in `opentrain.jsonc`, else the larger of $50 and the Trainfile budget |
| `OPENTRAIN_TURN_TOKENS` | Most tokens one model turn may produce in the agent loop; default 8192 |
| `OPENTRAIN_QUESTION_WINDOW` | Seconds before a question marked safe (`auto_ok`) goes with its recommendation; default 600 |
| `OPENTRAIN_MIN_HELDOUT` | Fewest sealed tasks (or held-out rows graded for both sides) a promotion may be decided on; default 30 |
| `OPENTRAIN_HELDOUT_EVALS` | Held-out evals one model may have on one dataset as it is now; default 3 |
| `OPENTRAIN_JUDGE_MODEL` | Model behind judged tasks and judge graders; default `claude-code/sonnet` |
| `OPENTRAIN_CONFIG` / `OPENTRAIN_CONFIG_CONTENT` | Config file path, or its JSON content inline (permissions, providers, model) |
| `OPENTRAIN_FAKE_BACKEND=1` | Enable the simulated trainer (tests and demos; trains nothing) |
| `OPENTRAIN_SERVER`, `OPENTRAIN_SERVER_PASSWORD` | Which server a client talks to (set by `opentrain` for its own tools) |
| `OPENTRAIN_SERVICE_FILE`, `OPENTRAIN_COOKIE_KEY_FILE`, `OPENTRAIN_AUTH_FILE` | Where the server registration, cookie key and saved credentials live |
| `OPENTRAIN_MODAL_STATE`, `OPENTRAIN_RUNPOD_STATE` | Where serving deployments are remembered |
| `OPENTRAIN_RUNPOD_IDLE`, `OPENTRAIN_RUNPOD_MAX_HOURS` | When an idle or long-running RunPod pod is stopped |
| `OT_SERVE_EAGER=1` | Start vLLM on Modal in eager mode (faster start, much slower generation) |
| `OT_TRAIN_GPU`, `OT_LOOP_GPU`, `OT_SERVE_GPU` | Override the Modal GPU for training, RL loops and serving |
| `OT_SERVE_SCALEDOWN` | Seconds an idle Modal server stays up; default 180 |

Variables starting `OT_` other than these are set by OpenTrain for its own Modal and RunPod workers.
