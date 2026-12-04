"""Tinker's hosted training: the loop runs on this machine (``backends/tinker_worker.py``), each step on
Tinker's GPUs. SFT today, rendered with tinker-cookbook's renderers."""

from __future__ import annotations

from ..plugs import Capabilities


def capabilities(trainer: str) -> Capabilities | None:
    if trainer != "tinker":
        return None
    return Capabilities("tinker", "tinker", ("sft",), traces=True)
