"""Tinker's hosted training: the loop runs on this machine (``backends/tinker_worker.py``), each step on
Tinker's GPUs. SFT with tinker-cookbook's renderers; rejection sampling, OPD and RL through the shared
recipes (``backends/algorithm.py``) on Tinker's sampling and training clients. An RL update from a batch of
scored attempts at coding tasks (``extra["environment"] = "attempts"``, ``rl_update``): ``backends/harbor_rl.py``."""

from __future__ import annotations

from opentrain.kernel.plugs import Capabilities


def capabilities(trainer: str) -> Capabilities | None:
    if trainer != "tinker":
        return None
    return Capabilities("tinker", "tinker", ("sft", "rejection", "opd", "rl"),
                        {"sft": ("thinking", "lora_target", "validation_fraction"),
                         "rejection": ("thinking", "prefer", "lora_target"),
                         "opd": ("thinking", "lora_target"), "rl": ("thinking", "length_penalty", "lora_target")},
                        traces=True, attempts=("rl",),
                        note="thinking picks the renderer (qwen3_5 or qwen3_5_disable_thinking) for training and "
                             "sampling alike; Inkling keeps its own renderer's; rl also learns from a batch of scored "
                             "attempts at coding tasks (rl_update: pi's transcripts, each task's tests the reward)")
