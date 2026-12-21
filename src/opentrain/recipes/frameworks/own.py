"""OpenTrain's own loop: ``backends/gpu_train.py`` (vLLM sampler + PEFT trainer on one GPU) with the shared
``backends/algorithm.py`` recipes. On Modal, SFT goes through TRL's ``SFTTrainer``; the other methods, and
every method on RunPod, run ``gpu_train``. On this machine (``local``) only SFT, through TRL."""

from __future__ import annotations

from opentrain.kernel.plugs import Capabilities

_SAMPLING = {"rejection": ("thinking", "prefer", "lora_target"),
             "opd": ("thinking", "lora_target"),
             "rl": ("thinking", "length_penalty", "lora_target")}


def capabilities(trainer: str) -> Capabilities | None:
    if trainer == "modal":  # SFT is TRL's SFTTrainer here: the chosen layers, the run's thinking switch per row
        from opentrain.recipes.backends.runtime import TUNING

        return Capabilities("own", "modal", ("sft", "rejection", "opd", "rl"),
                            {"sft": ("thinking", "lora_target", *TUNING), **_SAMPLING}, traces=True, attempts=("rl",),
                            note="rl also learns from a batch of scored attempts at coding tasks (rl_update: pi's "
                                 "transcripts, each task's tests the reward; the optimizer carries from update to "
                                 "update)")
    if trainer == "runpod":
        return Capabilities("own", "runpod", ("sft", "rejection", "opd", "rl"),
                            {"sft": ("thinking", "lora_target"), **_SAMPLING}, traces=True)
    if trainer == "local":
        return Capabilities("own", "local", ("sft",), {"sft": ("thinking",)}, traces=True,
                            note="TRL SFT on this machine's GPU, MPS or CPU")
    return None
