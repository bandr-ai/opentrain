"""River's hosted training (River AI): the loop runs on this machine (``backends/river_worker.py``), each step on
River's GPUs. SFT with River's renderers; rejection sampling, OPD and RL through the shared recipes
(``backends/algorithm.py``) on one River LoRA model, sampling its in-memory weights between steps."""

from __future__ import annotations

from opentrain.kernel.plugs import Capabilities


def capabilities(trainer: str) -> Capabilities | None:
    if trainer != "river":
        return None
    return Capabilities("river", "river", ("sft", "rejection", "opd", "rl"),
                        {"sft": ("lora_target",), "rejection": ("prefer", "lora_target"),
                         "opd": ("lora_target",), "rl": ("length_penalty", "lora_target")},
                        traces=True,
                        note="thinking stays as each model's River renderer has it; LoRA rank 1-32; the adapter "
                             "serves at River's OpenAI-compatible API")
