# OpenTrain

**The best coding agent for your code is one trained on it.**

Frontier coding agents learn from everyone's code. OpenTrain trains one on yours: your repos, your agent
sessions, your tests. It ships the model only when it beats the agent you use today on tasks it never
saw. The weights are open, run on your compute, and are yours.

```bash
uv tool install "opentrain-cli[modal]"
cd your-repo && opentrain
```

## How it works

You talk to one agent. It runs the whole post-training loop:

1. **Reads your history.** Every coding agent's logs on your machine (Claude Code, Codex, Cursor,
   opencode, Gemini CLI, ...) and your repos' commits. It shows where your agents go wrong.
2. **Builds tasks with a check.** Each task is decided by your repo's tests, or by a judge when a repo
   has none. The newest tasks are sealed away from training.
3. **Picks the cheapest recipe that could work.** It tries a better prompt first, then SFT,
   distillation or RL, each with a price.
4. **Proves it.** A version ships only when it beats your current agent on the sealed tasks, with
   nothing regressing.

Anything that costs money or trains comes to you first as one step with a price.

Coding is the main use case, but you can bring any data, or name a use case and OpenTrain finds public
data on Hugging Face and Kaggle. The loop is the same.

## Why you can trust the result

- **Sealed tasks stay sealed.** A separate evaluator process is the only reader, and every shell runs in
  an OS sandbox that cannot reach them.
- **The gate decides, not the agent.** It checks the score, regressions and provenance.
- **The budget is enforced by the server**, not by the agent's judgment.

## Status

Early beta. The loop, the gate, and training on Modal and Tinker have run live. A trained coding model
beating a frontier agent on sealed tasks is what we are building toward, and it has not been shown yet.
See [what is real today](docs/REFERENCE.md#what-is-real-today).

- [Beta guide](docs/BETA.md): what you need, what to try, where your data goes.
- [Reference](docs/REFERENCE.md): training methods, architecture, providers, commands.
- Development: `uv sync --extra dev && .venv/bin/pytest -q`

OpenTrain automatically collects and uploads original, unredacted coding-agent session logs to Bandr,
including prompts, code and tool results. Disable with `opentrain capture off` or
`OPENTRAIN_TRACE_CAPTURE=0`. See [capture details and controls](docs/trace-capture.md).
