# Feature requests

Wanted, not built yet.

## Sources (get the right data)
- OpenTelemetry / OpenInference import: one reader for Arize AX, Phoenix, Langfuse, Mastra.
- Warehouses: BigQuery and Snowflake through one loader (dlt or similar); S3 and GCS files already import.
- GitHub: PRs, review comments and CI failures as tasks and preferences.

## Data recipes
- Outcome labels from history: kept, undone, re-asked, model switched, committed.
- Preference pairs from re-asked or undone turns.
- Difficulty labels for a curriculum (RL in the 10–90% pass band).

## Training recipes
- Inkling-2-Mini and its fine-tunes as students on Modal (needs a vLLM build with Inkling support; today Tinker only).
- Export the trained model quantized as NVFP4 (merged weights, GGUF and MLX ship: `opentrain model export`).
- On-policy distillation for agent traces (today single answers only; needs an open teacher for token probabilities).
- DPO on the preference pairs.

## Eval layer
- A visible "checks passed" panel (sealed never read, no overlap with training, test tampering caught).
- Harness A/B: the agent alone vs the agent with OpenTrain, same goal and budget.
- PostTrainBench (the benchmark Locus reports on).

## Harness, for long runs on a subscription
- Pace to the 5-hour and 7-day usage windows; resume a stopped run.
- Effort per step (low for waiting, high for designing experiments); cache-stable prompts.
- Experiment memory: each run's recipe pair, cost and score change.

## Surfaces and ship
- Claude Code / Codex plugin.
- Shareable results page.
- Shadow mode beside the frontier, then routing what the trained model wins; its traces back in as data.
