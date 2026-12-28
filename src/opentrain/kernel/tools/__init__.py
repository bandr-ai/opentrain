"""OpenTrain's operations: the harness tools (shell, files, search, todo, skill, subagent, webfetch) and every
typed post-training operation (data, traces, tasks, recipes, jobs, evals, the gate, GPUs). The model sees the
harness tools and the verbs that reach the operations (``opentrain.ot``); the API and tests may call an
operation by its own name."""

from __future__ import annotations

from typing import Any


def register_all(project: Any) -> None:
    add_all(project.services["tools"])


def add_all(reg: Any) -> Any:
    """Every operation and the verbs over them, added to ``reg`` (the server's registry, or a fresh one for
    ``ot help``: one list, so the two never differ)."""
    from opentrain.kernel.tools import (
        artifacts,
        coding,
        compare,
        data,
        framework_design,
        general,
        ladder,
        ops,
        recipe_design,
        recipe_run,
        research,
        review,
        train,
    )

    reg.add(*general.tools())
    reg.add(*ops.tools())
    reg.add(*data.tools())
    reg.add(*ladder.tools())
    reg.add(*recipe_run.tools())
    reg.add(*compare.tools())
    reg.add(*train.tools())
    reg.add(*coding.tools())
    reg.add(*artifacts.tools())
    reg.add(*research.tools())
    reg.add(*recipe_design.tools())
    reg.add(*framework_design.tools())
    reg.add(*review.tools())
    from opentrain import ot
    from opentrain.kernel import worklist

    worklist.bind_tools(reg)
    ot.register(reg)
    return reg
