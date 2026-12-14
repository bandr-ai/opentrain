# Tinker: train and serve on one API

Tinker trains the LoRA and serves both the base model and every trained version through its
OpenAI-compatible endpoint, so a coding run has no GPU to start and nothing on Modal. pi works each task
in its own container (Harbor, Docker) against that endpoint, for the eval, for sampling and for RL rollouts:
the model is trained in the harness it is scored in.

## Models on the account (checked 2026-12-04, free call)

`uv run --extra tinker python scripts/tinker_models.py qwen3.5` lists what the key can use. Relevant rows:

| Model id | Context | Trainable | Sampleable |
| --- | --- | --- | --- |
| `Qwen/Qwen3.5-4B` | 65,536 | yes | yes |
| `Qwen/Qwen3.5-4B:peft:262144` | 262,144 | yes | yes |
| `Qwen/Qwen3.5-9B` | 65,536 | yes | yes |
| `Qwen/Qwen3.5-35B-A3B-Base` | 65,536 | yes | yes |
| `Qwen/Qwen3-8B` | 32,768 | yes | yes |

List prices used for estimates (USD per million tokens, `recipes/backends/tinker.py`): Qwen3.5-4B prefill 0.33,
sample 1.005, train 0.737. Tinker's own billing is authoritative.

## SFT rendering

Qwen3.5 is served with thinking off, so it is trained with `qwen3_5_disable_thinking`: training and inference
render the same tokens. A renderer without the extension property is checked per conversation: when every
per-turn render is a prefix of the whole render, the conversation trains once; otherwise once per assistant
turn. On a real 140-row pi training set this is 1.06M tokens per epoch (about $0.78) instead of 12.2M (about
$9) with the thinking renderer rendered per turn. The estimate counts the rendered tokens.

## RL with pi on Harbor tasks (`run rl`)

The coding-task RL recipe (`recipes/backends/agent_rl.py`), the same as on Modal: start it with `run rl` (the
`rl_run` tool) and it runs as a Tinker job (`extra.environment = "harbor"`, method `rl`). Each round saves the
weights for sampling, pi attempts `tasks_per_round` training tasks `attempts` times each in their containers, the
tasks' tests are the reward, errored or ungraded attempts are left out (never scored 0), a timeout counts as a
fail or is left out as `timeouts` says, tasks whose attempts all agree are skipped, and Tinker trains the model's
own turns with `importance_sampling` in a few small warmed-up updates. A run where no round had signal registers
no adapter. `dry_run: true` plans the run and bills nothing.

## Not yet verified (needs a paid smoke run)

- That Tinker's OpenAI-compatible endpoint returns pi's tool calls in a form pi parses, for the base and for a
  trained sampler path.
- Whether the endpoint accepts a base model name, or only a `tinker://` sampler path. `save_base_sampler`
  saves one for the base (a fresh LoRA, nothing trained) and `base_endpoint` uses it once saved.
- Whether thinking is off on Tinker's endpoint for pi's requests (it decides the length of each turn).
- Seconds and dollars per RL step with pi in Docker.
