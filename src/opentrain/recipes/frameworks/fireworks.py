"""Fireworks' own fine-tuning: SFT, and rejection sampling and RL driven from this machine
(``backends/fireworks_worker.py``) against Fireworks' training API. Text answers only: no agent traces."""

from __future__ import annotations

from opentrain.kernel.plugs import Capabilities


def capabilities(trainer: str) -> Capabilities | None:
    if trainer != "fireworks":
        return None
    return Capabilities("fireworks", "fireworks", ("sft", "rejection", "rl"), traces=False)
