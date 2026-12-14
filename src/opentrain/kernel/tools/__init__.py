"""OpenTrain's operations: the harness tools (shell, files, search, todo, skill, subagent, webfetch) and every
typed post-training operation (data, traces, tasks, recipes, jobs, evals, the gate, GPUs). The model sees the
harness tools and the verbs that reach the operations (``opentrain.ot``); the API and tests may call an
operation by its own name."""

from __future__ import annotations

from typing import Any


def register_all(project: Any) -> None:
    from opentrain.kernel.tools import artifacts, coding, data, general, ladder, ops, recipe_design, research, train

    reg = project.services["tools"]
    reg.add(*general.tools())
    reg.add(*ops.tools())
    reg.add(*data.tools())
    reg.add(*ladder.tools())
    reg.add(*train.tools())
    reg.add(*coding.tools())
    reg.add(*artifacts.tools())
    reg.add(*research.tools())
    reg.add(*recipe_design.tools())
    from opentrain import ot

    ot.register(reg)
