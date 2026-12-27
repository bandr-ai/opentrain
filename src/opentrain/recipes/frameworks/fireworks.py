"""Fireworks' own fine-tuning: SFT, and rejection sampling and RL driven from this machine
(``backends/fireworks_worker.py``) against Fireworks' training API. SFT takes
agent traces whole, with the cookbook's renderers (``backends/fireworks_chat.py``)."""

from __future__ import annotations

from opentrain.kernel.plugs import Capabilities


def capabilities(trainer: str) -> Capabilities | None:
    if trainer != "fireworks":
        return None
    return Capabilities("fireworks", "fireworks", ("sft", "rejection", "rl"), traces=True,
                        note="zai-org/GLM-5.3-Flash and thinkingmachines/Inkling-2-Small train on Fireworks' free tier "
                             "by default ($0; one run per model at a time, behind paid work; a limited offer); "
                             "training_tier paid is faster and billed. Scoring afterwards is billed on either. Agent "
                             "traces: every model but Muse Glimmer")
