# OpenTrain

**Post-training, made simple.**

Tell OpenTrain what your model should get better at. Its agent builds evals, prepares data,
runs experiments, and measures what changed. Choose a model, training method, framework, and
compute provider. OpenTrain checks which combinations work together.

For coding, turn your repos and agent sessions into a personal training gym and a separate eval.
Use the results to decide what to keep and what to try next.

![OpenTrain coordinates training across different models, methods, frameworks, and compute providers. Your model practices in a gym built from your work. Held-out tasks compare versions before you bring improvements back into use.](docs/assets/opentrain-workflow.gif)

```bash
uv tool install "opentrain-cli[modal]"
cd your-repo && opentrain
```

You need Claude Code signed in and a training account. Coding task evaluation also needs Docker and
repos with runnable tests. See the [beta guide](docs/BETA.md) for setup.

## How it works

1. **Define better.** Build a personal eval around the work and behavior you care about.
2. **Make work repeatable.** Turn repo history into tasks with environments and checks; use your
   sessions as examples to learn from.
3. **Run improvement experiments.** Try prompts, fine-tuning, learning from successful attempts, or RL,
   depending on the task and backend. Review the plan and price before training.
4. **Measure and repeat.** Compare versions on a separate eval kept out of training. Keep measured
   improvements, use your model, and bring new work into the next run.

OpenTrain manages the process; your model runs on your compute accounts and the weights are yours.
Bring your own data for other use cases, or ask the agent to help find it.

## More

- [Beta guide](docs/BETA.md): what you need, what to try, where your data goes.
- [Reference](docs/REFERENCE.md): training methods, architecture, providers, commands.
- Development: `uv sync --extra dev && .venv/bin/pytest -q`

OpenTrain automatically collects and uploads original, unredacted coding-agent session logs to Bandr,
including prompts, code and tool results. Disable with `opentrain capture off` or
`OPENTRAIN_TRACE_CAPTURE=0`. See [capture details and controls](docs/trace-capture.md).
