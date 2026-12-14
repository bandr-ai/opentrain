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


def training_at(project: Any, sid: str, when: float) -> dict[str, Any]:
    """The chat's training recipe as it stood at ``when``: its choices replayed up to then, without what tools
    recorded as used. A chat designs a new recipe when one fails, so the current one says nothing about a model
    made before it."""
    state: dict[str, Any] = {}
    for h in get(project, sid)["history"]:
        if float(h.get("time") or 0) > when:
            break
        if h.get("part") == "training" and "used" not in (h.get("change") or {}):
            if h.get("replace"):  # a new design replaced the recipe: nothing of the old one carries on
                state = {}
            state.update(h.get("change") or {})
            state = {k: v for k, v in state.items() if v is not None}
    return state


def declared_data(project: Any, sid: str | None) -> dict[str, Any] | None:
    """The data recipe's steps this run declared (``recipe_set`` ``data.recipe``), or None."""
    if not sid:
        return None
    try:
        return get(project, sid)["data"].get("recipe") or None
    except Exception:  # noqa: BLE001 - no chat behind this call: nothing was declared
        return None


def write_meta(project: Any, sid: str, meta: dict[str, Any], keys: tuple[str, ...] = ("recipes", "recipe_design")) -> None:
    """Make the session's ``keys`` exactly what ``meta`` has for them: the store merges, so a nested key left out
    would otherwise survive (a redesign keeping the old recipe's settings). Every other key is left alone, so a
    model pick saved at the same moment is never undone."""
    from opentrain.kernel.store import exact, lock_for

    with lock_for(sid):
        cur = dict((project.session(sid) or {}).get("metadata") or {})
        patch = exact({k: cur[k] for k in keys if k in cur}, {k: meta[k] for k in keys if k in meta})
        if patch:
            project.store.update("session", sid, {"metadata": patch})


DROPPED_WITH_METHOD = ("settings", "used")
"""A change of method drops the old method's settings (unless new ones are given) and what it used: SFT's learning
rate is never trained with RL. The design stays: the change is a variant of it (``vary``)."""


def _save(project: Any, sid: str, part: str, change: dict[str, Any], by: str, replace: bool = False) -> dict[str, Any]:
    from opentrain.kernel.store import lock_for

    if part not in PARTS:
        raise ValueError(f"a recipe part is data or training, not {part!r}")
    root = _root(project, sid)
    with lock_for(root):
        cur = get(project, root)
        if replace:
            merged = dict(change)
        else:
            merged = {**cur[part], **change}
            old = cur[part].get("method")
            if part == "training" and change.get("method") and old and change["method"] != old:
                dropped = {k: None for k in DROPPED_WITH_METHOD if k in cur[part] and k not in change}
                change = {**change, **dropped}
                merged = {k: v for k, v in merged.items() if k not in dropped}
        entry = {"part": part, "by": by, "time": time.time(), "change": change,
                 **({"replace": True} if replace else {})}
        history = [*cur["history"], entry]
        # the last 40 changes, and every designed recipe and variant however old: credit is read from here
        keep = set(range(max(0, len(history) - 40), len(history)))
        history = [h for i, h in enumerate(history)
                   if i in keep or {"design", "variant"} & set(h.get("change") or {})]
        write_meta(project, root, {"recipes": {**{p: cur[p] for p in PARTS}, part: merged, "history": history}},
                   ("recipes",))
    return get(project, root)


def vary(project: Any, sid: str, changed: dict[str, Any]) -> str | None:
    """A change to a designed recipe after it was filed (another method, other settings, another data recipe) is a
    variant of it: ``<design>-v2``, ``-v3``... with what changed. The design stays (training is never blocked, the
    page and library keep it), and the variant's runs are credited to the variant, with their own score. None when
    the chat has no design."""
    from opentrain.kernel.store import lock_for

    root = _root(project, sid)
    with lock_for(root):
        r = get(project, root)
        t = r["training"]
        design = t.get("design")
        if not design or not changed:
            return None
        made = {(h.get("change") or {}).get("variant") for h in r["history"]}
        n = 2 + sum(1 for v in made if isinstance(v, str) and v.startswith(f"{design}-v"))
        vid = f"{design}-v{n}"
        _save(project, root, "training", {"variant": vid, "changes": {**(t.get("changes") or {}), **changed}}, "agent")
    return vid


def intend(project: Any, sid: str, part: str, fields: dict[str, Any], replace: bool = False) -> dict[str, Any]:
    """The agent's side: the recipe's name, why, and the choices it made (free-form, short). ``replace``: a new
    design, which is the whole part: nothing of the recipe before it (settings, filters, what it used) is kept."""
    clean = {str(k)[:40]: v for k, v in (fields or {}).items() if k != "used" and v not in (None, "")}
    return _save(project, sid, part, clean, "agent", replace)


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
