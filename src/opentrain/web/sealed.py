"""Sealed coding tasks in full, for the person's own browser and nothing else.

Outside the evaluator, this is the one module that opens a sealed task's folder. Only the person-only routes
(``server/sealed_routes.py``) call it: never the agent's tools, and what it returns is never logged, recorded
as an event or written anywhere. A sealed dataset's rows are read by ``app.board.grid(reveal=True)`` under the
same rule.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from opentrain.web import api

VERIFIER_CHARS = 20_000
PATCH_CHARS = 20_000
ERROR_CHARS = 1_000


def _text(path: Path, cap: int) -> str | None:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    return text if len(text) <= cap else text[:cap] + "\n… (cut)"


def _attempts(root: Path, task_id: str) -> list[dict[str, Any]]:
    """Every scored attempt on one sealed task, oldest first: who made it, how it went, and the diff it left.
    The transcript stays out (a summary, not the whole attempt)."""
    out = []
    for p in sorted((root / "attempts").glob("*/attempt.json"), key=lambda p: p.stat().st_mtime):
        try:
            a = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(a, dict) or a.get("task_id") != task_id:
            continue
        patch = a.get("patch") or ""
        out.append({"model": a.get("model"), "passed": a.get("passed"), "seconds": a.get("seconds"),
                    "tool_calls": a.get("tool_calls"), "steps": sum(1 for m in a.get("messages") or []
                                                                    if isinstance(m, dict) and m.get("role") == "assistant"),
                    "end_reason": a.get("end_reason") or None, "error": (a.get("error") or "")[:ERROR_CHARS] or None,
                    "patch": patch[:PATCH_CHARS] + ("\n… (cut)" if len(patch) > PATCH_CHARS else "")})
    return out


def task(state: Path, task_id: str) -> dict[str, Any]:
    """One sealed coding task: what it asks, where it starts, how it is checked, and how the base model and each
    version scored on it, attempt by attempt."""
    root = state / "heldout"
    folder = root / task_id
    if not api.RUN_ID.match(task_id or "") or not (folder / "task.toml").is_file():
        raise api.NotFound(task_id)
    try:
        ot = tomllib.loads((folder / "task.toml").read_text()).get("opentrain", {})
    except (OSError, ValueError):
        ot = {}
    ctl = api._read_json(folder / "controls.json")
    vs = api._versions(state)
    columns = api.sealed_tasks(state, "coding")["columns"]
    results = {}
    for c in columns:
        row = api.version_scores(state, c, vs).get(task_id)
        results[c] = {"passed": row["passed"], "seconds": row["seconds"], "tokens": row["tokens"]} if row else None
    return {
        "task_id": task_id, "repo": ot.get("repo"), "base_commit": ot.get("base_commit"),
        "reference_commit": ot.get("reference_commit"), "created_at": ot.get("created_at") or None,
        "family": ot.get("family") or None, "test_command": ot.get("test_command"),
        "test_files": list(ot.get("test_files") or []),
        "instruction": _text(folder / "instruction.md", 200_000) or "",
        "verifier": _text(folder / "tests" / "test.sh", VERIFIER_CHARS),
        "controls": {"reference": ctl.get("reference"), "noop": ctl.get("noop"), "wrong": ctl.get("wrong"),
                     "seconds": api._num(ctl.get("seconds"))} if isinstance(ctl, dict) else None,
        "columns": columns, "results": results, "attempts": _attempts(root, task_id),
    }
