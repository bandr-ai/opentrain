# Contributing to OpenTrain

## Backend (Python)

```bash
uv sync --extra dev                 # the dev extra brings pytest and ruff
uv run --extra dev pytest -q        # plain `uv run pytest` lacks the dev extra and fails
uv run --extra dev ruff check src tests
opentrain stop; opentrain web       # restart the local server after changing Python code
```

Tests run without GPUs, keys or network: training backends have fakes, model calls use scripted
providers (`core/providers/scripted.py`), and servers run in-process (the `live` fixture in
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

## Commits and PRs

Small PRs, one concern each, with a description that matches the code and names any behaviour change.

## Environment variables

| Variable | What it does |
|---|---|
| `OPENTRAIN_SIGN_IN=1` | Require a sign-in link even on this machine (a shared computer) |
| `OPENTRAIN_SANDBOX=0` | Turn off the sandbox around the agent's shell, the verifier and Codex (not recommended) |
| `OPENTRAIN_EVAL_WORKERS` | Sealed tasks scored (and training tasks sampled) at once; default 6 |
| `OPENTRAIN_TURN_TOKENS` | Most tokens one model turn may produce in the agent loop; default 8192 |
| `OPENTRAIN_QUESTION_WINDOW` | Seconds before a question marked safe (`auto_ok`) goes with its recommendation; default 600 |
| `OPENTRAIN_MIN_HELDOUT` | Fewest sealed tasks a promotion may be decided on |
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
