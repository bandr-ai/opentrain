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

## One RL update from scored attempts (`rl_update`, `extra.environment = "attempts"`, method `rl`)

The agent samples (`sample_run`: pi in each task's container, the task's tests the reward) and asks for one
update from that batch. Errored or ungraded attempts are left out (never scored 0), timeouts count as a fail or
are left out as the update says, and tasks whose attempts all agree are skipped. The worker (`run_update`)
starts from the version that sampled them (its `save_state` save, with the optimizer) or a fresh LoRA for the
base, trains the model's own turns with `importance_sampling` against the sampler's logprobs, a task's attempts
in one small step, and saves its state so the next update goes on from it. A version with no training save on
Tinker is refused: a fresh LoRA would not be the weights that made the attempts.

## Not yet verified (needs a paid smoke run)

- That Tinker's OpenAI-compatible endpoint returns pi's tool calls in a form pi parses, for the base and for a
  trained sampler path.
- Whether the endpoint accepts a base model name, or only a `tinker://` sampler path. `save_base_sampler`
  saves one for the base (a fresh LoRA, nothing trained) and `base_endpoint` uses it once saved.
- Whether thinking is off on Tinker's endpoint for pi's requests (it decides the length of each turn).
- Seconds and dollars per RL step with pi in Docker.
