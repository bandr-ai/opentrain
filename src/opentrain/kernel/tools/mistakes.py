"""The error-analysis tool: where a model fails on a visible eval and what training data would help
(``opentrain.evals.mistakes``). Its own module so the data tools' registration stays as it is."""

from __future__ import annotations

from typing import Any

from opentrain.kernel.tool import Tool, ToolContext, ToolError, ToolResult, schema


def eval_mistakes(ctx: ToolContext, eval_id: str) -> Any:
    from opentrain.data.datasets import DatasetError
    from opentrain.evals.mistakes import analyse, said

    try:
        report = analyse(ctx.project.state, eval_id)
    except DatasetError as e:
        raise ToolError(str(e)) from e
    return ToolResult(said(report), title=f"mistakes in {eval_id}", metadata={"report": report})


def tools() -> list[Tool]:
    return [Tool("eval_mistakes", "Show where a model fails on a visible eval (split=train), grouped by pattern, "
                 "with counts and what training data to add. Patterns: empty answers, answers at the token limit, "
                 "far too long or short, a wrong final number, prompt length, each category field the rows carry; "
                 "each has failed/of counts, its rate against the eval's and example row ids. Held-out evals are "
                 "refused (sealed). Use it to decide which data to add or fix before the next training run.",
                 schema({"eval_id": {"type": "string"}}, ["eval_id"]), eval_mistakes, group="data")]
