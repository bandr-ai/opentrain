"""Tinker's hosted training: the loop runs on this machine (``backends/tinker_worker.py``), each step on
Tinker's GPUs. SFT with tinker-cookbook's renderers; rejection sampling, OPD and RL through the shared
recipes (``backends/algorithm.py``) on Tinker's sampling and training clients. RL on Harbor task folders
(``extra["environment"] = "harbor"``): ``backends/harbor_rl.py``, with pi working each task in its own
container against Tinker's sampling endpoint, the same harness the evaluator scores with."""

from __future__ import annotations

from opentrain.kernel.plugs import Capabilities


def capabilities(trainer: str) -> Capabilities | None:
    if trainer != "tinker":
        return None
    return Capabilities("tinker", "tinker", ("sft", "rejection", "opd", "rl"),
                        {"sft": ("lora_target",), "rejection": ("prefer", "lora_target"),
                         "opd": ("lora_target",), "rl": ("length_penalty", "lora_target")},
                        traces=True, harbor=("rl",),
                        note="thinking stays as each model's Tinker renderer has it; rl also runs on Harbor tasks "
                             "(pi in each task's container, multi-turn, the verifier is the reward)")
