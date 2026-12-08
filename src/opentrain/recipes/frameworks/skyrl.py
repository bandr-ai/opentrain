"""SkyRL (NovaSky, ``skyrl-train``) on one or more Modal GPUs: Ray, FSDP2 and vLLM colocated, GRPO
advantages. The prompts become a SkyRL dataset whose environment (``runners/skyrl_env.py``, registered
with ``skyrl_gym``) scores an answer with the dataset's grader; steps reach OpenTrain through a tracker the
runner plugs into ``BasePPOExp``; the LoRA adapter is the final checkpoint's ``policy/lora_adapter``.

Written against skyrl-train 0.3.1 and skyrl-gym 0.4.0, read from their source (``ppo_base_config.yaml``,
``entrypoints/main_base.py``, ``distributed/fsdp_strategy._save_lora_adapters``). ``extra["gpus"]`` spreads
it over several GPUs (``H100:N``)."""

from __future__ import annotations

from opentrain.recipes.frameworks.remote import External

FRAMEWORK = External(
    name="skyrl", runner="skyrl_run.py",
    pins=("skyrl-train[vllm]==0.3.1", "skyrl-gym==0.4.0"),
    methods=("rl",),
    options={"rl": ("length_penalty", "lora_target")},
    docs="skyrl-train 0.3.1 / skyrl-gym 0.4.0: BasePPOExp, ppo_base_config, skyrl_gym.envs.register",
    base="novaskyai/skyrl-train-ray-2.51.1-py3.12-cu12.8", python=None,
    note="steps are SkyRL's: epochs over the prompts at prompts_per_step a step, so the last epoch may run "
         "past `steps`; stop-early is not honoured (cancel stops it)",
)
capabilities = FRAMEWORK.capabilities
