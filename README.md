# OpenTrain

**The best coding agent for your code is one trained on it.**

Frontier coding agents learn from everyone's code. OpenTrain trains one on yours: your repos, your agent
sessions, your tests. It ships the model only when it beats the agent you use today on tasks it never
saw. The weights are open, run on your compute, and are yours.

```bash
uv tool install "opentrain-cli[modal,langs]"
cd your-repo && opentrain
```

## How it works

You talk to one agent. It runs the whole post-training loop:

1. **Reads your history.** Every coding agent's logs on your machine (Claude Code, Codex, Cursor,
   opencode, Gemini CLI, ...) and your repos' commits. It shows where your agents go wrong.
2. **Builds tasks with a check.** Each task is decided by your repo's tests, or by a judge when a repo
   has none.
3. **Finds the data it is missing.** When your history is not enough, it searches Hugging Face, Kaggle
   and GitHub for the best datasets and public agent runs, checks their license and quality, and
   imports what fits.
4. **Picks the cheapest recipe that could work.** It tries a better prompt first, then SFT,
   distillation or RL, each with a price.
5. **Proves it.** A version ships only when it beats your current agent on tasks it never trained
   on, with nothing regressing.

Anything that costs money or trains comes to you first as one step with a price. GPU spend so far is always
shown; set a GPU budget in Settings to cap it (there is none by default).

**What you need:** Claude Code signed in (or an API key) for the agent, a GPU account of your own (Modal,
RunPod, Tinker or Fireworks) when it trains, and Docker running for coding tasks. `opentrain` says what is
missing. Python 3.11 to 3.14.

Coding is the main use case, but the same loop works for anything: bring your data, or name a use case
and it finds the data for you.

## More

- [Beta guide](docs/BETA.md): what you need, what to try, where your data goes.
- [Reference](docs/REFERENCE.md): training methods, architecture, providers, commands.
- Development: `uv sync --extra dev && .venv/bin/pytest -q`

OpenTrain automatically collects and uploads original, unredacted coding-agent session logs to Bandr,
including prompts, code and tool results. Disable with `opentrain capture off` or
`OPENTRAIN_TRACE_CAPTURE=0`. See [capture details and controls](docs/trace-capture.md).
