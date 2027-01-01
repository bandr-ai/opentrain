"""TRL (Hugging Face) on a Modal GPU: ``SFTTrainer`` for SFT, ``GRPOTrainer`` with vLLM colocated for RL,
``GKDTrainer`` with ``lmbda=1, beta=1`` (on-policy samples, reverse KL to the teacher) for OPD.

Written against trl 1.19.0 (``GRPOConfig``: ``num_generations``, ``generation_batch_size``,
``scale_rewards``, ``loss_type``, ``use_vllm``/``vllm_mode="colocate"``; ``trl.experimental.gkd``; ``SFTTrainer``
on pre-tokenized ``input_ids`` + ``labels`` rows). RL runs Dr. GRPO advantages (``scale_rewards="none"``) with
DAPO's token-mean loss, as OpenTrain's own loop does; the reward is the dataset's grader with
``length_penalty``, shared with every other loop. SFT takes agent traces whole: tool specs, tool calls and tool
results go through the model's chat template, with the loss on every assistant turn (``runners/trl_run.py``)."""

from __future__ import annotations

from opentrain.recipes.backends.runtime import TUNING
from opentrain.recipes.frameworks.remote import External
from opentrain.recipes.models import SERVE_VLLM

FRAMEWORK = External(
    name="trl", runner="trl_run.py",
    # trl 1.19.0 supports vllm >=0.23,<0.35 (its PyPI metadata); vllm pins torch and the transformers range
    pins=("trl[vllm,peft]==1.19.0", f"vllm=={SERVE_VLLM}", "datasets==5.2.0"),
    methods=("sft", "rl", "opd"),
    # thinking: the host stamps it on every row (``modal_backend.template_rows``) and the runner renders with it
    # SFT applies every tuning setting (``runtime.tuning``); RL and OPD the LoRA ones
    options={"sft": ("thinking", "lora_target", "validation_fraction", *TUNING),
             "rl": ("thinking", "length_penalty", "lora_target", "lora_alpha", "lora_dropout"),
             "opd": ("thinking", "lora_target", "lora_alpha", "lora_dropout")},
    docs="trl 1.19.0: SFTTrainer, GRPOTrainer(reward_funcs, peft_config), trl.experimental.gkd.GKDTrainer",
    env={"VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
    traces=True,
    resumes=True,
    note="OPD is GKD: the teacher loads next to the student on the same GPU and must share its tokenizer",
)
capabilities = FRAMEWORK.capabilities
