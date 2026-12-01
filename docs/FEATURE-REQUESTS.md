# Feature requests (written down, not being built)

The one priority right now is a single loop working end to end on a real model:
**data → baseline → train → the same sealed tasks again.** Everything below is wanted, kept here so the
roadmap isn't lost, and is not being built until that loop has produced a real before/after.

Product shape: https://claude.ai/artifact/BaTFKJX7hy1GbAcHF9575J

## Sources (get the right data)
- Session repair moments: a test failed, the agent edited, the same test passed (45 in the first user's history).
- OpenTelemetry / OpenInference import: one reader for Arize AX, Phoenix, Langfuse, Mastra.
- Warehouses: S3, BigQuery, Snowflake through one loader (dlt or similar).
- GitHub: PRs, review comments and CI failures as tasks and preferences.

## Data recipes
- Outcome labels from history: kept, undone, re-asked, model switched, committed.
- Preference pairs from re-asked or undone turns.
- Difficulty labels for a curriculum (RL in the 10–90% pass band).
- Injected bugs for volume (a flag, off by default).

## Training recipes
- Inkling-2-Mini and Caveling-2-Mini as students on Modal (needs a vLLM build with Inkling support; today Tinker only).
- Export the trained model the way Caveling ships: merged weights, quantized (NVFP4, GGUF) to run on a Mac.
- On-policy distillation for agent traces (today single answers only; needs an open teacher for token probabilities).
- Multi-turn RL (GRPO) inside boxes with a test reward.
- DPO on the preference pairs.

## Eval layer
- A "base + good prompt" control arm.
- Interval and paired comparison; losing tasks shown.
- A visible "checks passed" panel (sealed never read, no overlap with training, test tampering caught).
- Harness A/B: the agent alone vs the agent with OpenTrain, same goal and budget.
- PostTrainBench (the benchmark Locus reports on).

## Harness, for long runs on a subscription (from caveman)
- Pace to the 5-hour and 7-day usage windows; resume a stopped run.
- Short logs and eval output for the agent, with a tool to fetch the full text.
- Effort per step (low for waiting, high for designing experiments); cache-stable prompts.
- Experiment memory: each run's recipe pair, cost and score change.

## Surfaces and ship
- Claude Code / Codex plugin.
- Shareable results page.
- Event mode for Hack Hour: boxes on Modal, everything parallel, under an hour on $30; fallback for thin history.
- Shadow mode beside the frontier, then routing what the trained model wins; its traces back in as data.
