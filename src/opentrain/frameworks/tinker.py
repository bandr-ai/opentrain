"""Tinker's hosted training: the loop runs on this machine (``backends/tinker_worker.py``), each step on
Tinker's GPUs. SFT with tinker-cookbook's renderers; rejection sampling, OPD and RL through the shared
recipes (``backends/algorithm.py``) on Tinker's sampling and training clients."""

from __future__ import annotations

from ..plugs import Capabilities


def capabilities(trainer: str) -> Capabilities | None:
    if trainer != "tinker":
        return None
    return Capabilities("tinker", "tinker", ("sft", "rejection", "opd", "rl"),
                        {"sft": ("lora_target",), "rejection": ("prefer", "lora_target"),
                         "opd": ("lora_target",), "rl": ("length_penalty", "lora_target")},
                        traces=True, note="thinking stays as each model's Tinker renderer has it")
