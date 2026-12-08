"""TRL (Hugging Face) on a Modal GPU: ``SFTTrainer`` for SFT, ``GRPOTrainer`` with vLLM colocated for RL,
``GKDTrainer`` with ``lmbda=1, beta=1`` (on-policy samples, reverse KL to the teacher) for OPD.

Written against trl 1.18.2 (``GRPOConfig``: ``num_generations``, ``generation_batch_size``,
``scale_rewards``, ``loss_type``, ``use_vllm``/``vllm_mode="colocate"``; ``trl.experimental.gkd``).
RL runs Dr. GRPO advantages (``scale_rewards="none"``) with DAPO's token-mean loss, as OpenTrain's own loop
does; the reward is the dataset's grader with ``length_penalty``, shared with every other loop."""

from __future__ import annotations

from opentrain.recipes.frameworks.remote import External

FRAMEWORK = External(
    name="trl", runner="trl_run.py",
    pins=("trl[vllm,peft]==1.18.2", "vllm==0.33.0", "datasets"),  # trl 1.18.2 supports vllm >=0.23,<0.34; vllm picks transformers
    methods=("sft", "rl", "opd"),
    options={"sft": ("lora_target",), "rl": ("length_penalty", "lora_target"), "opd": ("lora_target",)},
    docs="trl 1.18.2: SFTTrainer, GRPOTrainer(reward_funcs, peft_config), trl.experimental.gkd.GKDTrainer",
    env={"VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
    note="OPD is GKD: the teacher loads next to the student on the same GPU and must share its tokenizer",
)
capabilities = FRAMEWORK.capabilities
