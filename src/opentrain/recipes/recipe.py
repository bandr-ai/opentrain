"""A run's two recipes. Every chat is a run, and every improvement is a data recipe plus a training recipe:

- the data recipe: what the training set is made of and why (which examples, from where, what was held
  back, how many);
- the training recipe: how the model learns from it (method, base model, settings, where it trains).

Each part has what the agent intends (a name, the reason, the choices it made: ``recipe_set``) and what
was actually used, recorded by the tools themselves when the set is built and the job starts, so the
recipe shown is never a claim the run did not make. Every change is kept in the run's history: that is
how two runs compare, and how the next run starts from what worked.
"""

from __future__ import annotations

import time
from typing import Any

PARTS = ("data", "training")


def _root(project: Any, sid: str) -> str:
    from opentrain.kernel.plan import root_session

    return root_session(project, sid)


def get(project: Any, sid: str) -> dict[str, Any]:
    """The run's recipes: ``{"data": {...}, "training": {...}, "history": [...]}`` (empty parts when unset)."""
    try:
        meta = (project.session(_root(project, sid)) or {}).get("metadata") or {}
    except KeyError:
        return {"data": {}, "training": {}, "history": []}
    r = meta.get("recipes") or {}
    return {"data": r.get("data") or {}, "training": r.get("training") or {}, "history": r.get("history") or []}


def declared_data(project: Any, sid: str | None) -> dict[str, Any] | None:
    """The data recipe's steps this run declared (``recipe_set`` ``data.recipe``), or None."""
    if not sid:
        return None
    try:
        return get(project, sid)["data"].get("recipe") or None
    except Exception:  # noqa: BLE001 - no chat behind this call: nothing was declared
        return None


def _save(project: Any, sid: str, part: str, change: dict[str, Any], by: str) -> dict[str, Any]:
    if part not in PARTS:
        raise ValueError(f"a recipe part is data or training, not {part!r}")
    root = _root(project, sid)
    session = project.session(root)
    meta = dict(session.get("metadata") or {})
    cur = get(project, root)
    merged = {**cur[part], **change}
    history = [*cur["history"], {"part": part, "by": by, "time": time.time(), "change": change}][-40:]
    meta["recipes"] = {**{p: cur[p] for p in PARTS}, part: merged, "history": history}
    project.store.update("session", root, {"metadata": meta})
    return get(project, root)


def intend(project: Any, sid: str, part: str, fields: dict[str, Any]) -> dict[str, Any]:
    """The agent's side: the recipe's name, why, and the choices it made (free-form, short)."""
    clean = {str(k)[:40]: v for k, v in (fields or {}).items() if k != "used" and v not in (None, "")}
    return _save(project, sid, part, clean, "agent")


def used(project: Any, sid: str | None, part: str, fields: dict[str, Any]) -> None:
    """The tools' side: what was actually built or launched. Never fails the tool that calls it."""
    if not sid:
        return
    try:
        cur = get(project, sid)[part].get("used") or {}
        _save(project, sid, part, {"used": {**cur, **{k: v for k, v in fields.items() if v is not None},
                                            "at": time.time()}}, "tool")
    except Exception:  # noqa: BLE001 - recording the recipe must never break building or training
        pass
