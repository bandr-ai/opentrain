"""Score names: one place that says where a model's held-out scores live.

The evaluator writes a score file per scored model under ``heldout/scores/``; the comparison page, the
board and the gate read them. They must agree on the name. ``base`` (the untrained student) is scored
as ``base:<base model>`` and ``frontier`` as ``frontier:<runtime>``, so a project that changes its base
model keeps the old score under its own name. Every reader resolves the short names through here.
"""

from __future__ import annotations

import re
from pathlib import Path

ALIASES = ("base", "frontier")


def file_stem(name: str) -> str:
    """The score file's name for a full score name (``base:Qwen/Qwen3.8-27B`` -> ``base_Qwen_Qwen3.8-27B``)."""
    safe = re.sub(r"[^A-Za-z0-9._@+-]", "_", name).lstrip(".")
    if not safe:
        raise ValueError(f"bad score name {name!r}")
    return safe


def full_name(state: Path, name: str) -> str:
    """``base`` and ``frontier`` as the evaluator names them for this project; anything else unchanged."""
    if name not in ALIASES:
        return name
    from opentrain.kernel.home import repo_of
    from opentrain.kernel.trainfile import for_project

    tf = for_project(repo_of(state))
    return f"base:{tf.base_model}" if name == "base" else f"frontier:{tf.runtime}"


def path(state: Path, name: str) -> Path:
    return state / "heldout" / "scores" / f"{file_stem(full_name(state, name))}.json"
