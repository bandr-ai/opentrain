"""Recipes that already exist, read before any new one is designed.

Three places hold them:

- ``MEASURED``: OpenTrain's own measured runs (docs/RECIPES.md), each a task kind, a model size and whether
  it gained;
- past runs on this machine: the ledger (``ledger.priors``), each run's recipe and its held-out gain;
- saved recipes: every recipe designed here, kept under ``~/.opentrain/recipes/library`` so the next project
  with the same kind of goal starts from it.

``existing`` gathers all three for one goal, so a good match is reused and research only fills the gaps.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Measured:
    kind: str
    """A dataset task kind (``defaults.KINDS``) or ``coding`` for agent work in repos."""
    family: str
    """A regex over the base model's id."""
    min_b: float
    max_b: float
    method: str
    gained: bool
    note: str


MEASURED = (
    Measured("label", r"(?i)qwen", 0.3, 1.0, "sft", True,
             "support tickets to 4 labels, Qwen2.5-0.5B: 42% to 96-100% on 24 sealed rows"),
    Measured("label", r"(?i)qwen", 2.0, 6.0, "sft", False,
             "medical multiple choice, Qwen3.5-4B: 76% to 70% (letters teach format, not medicine)"),
    Measured("reason", r"(?i)qwen", 0.5, 1.0, "rl", False,
             "GSM8K GRPO, Qwen3.5-0.8B: did not finish in budget; a 3-step smoke moved reward 19% to 25%"),
)
"""OpenTrain's own measured runs (docs/RECIPES.md)."""


def size_b(model: str) -> float | None:
    """The model's size in billions of parameters, from its id (``Qwen/Qwen3.5-4B`` is 4.0), or None."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", (model or "").split("/")[-1])
    return float(m.group(1)) if m else None


def measured(kind: str, base_model: str) -> dict[str, Any]:
    """OpenTrain's measured runs for this task kind on this model family: ``{"measured": bool, "nearby": [...]}``,
    ``measured`` true only when one of them gained at this size."""
    size = size_b(base_model)
    nearby = [m for m in MEASURED if m.kind == kind and re.search(m.family, base_model or "")]
    hit = [m for m in nearby if m.gained and size is not None and m.min_b <= size <= m.max_b]
    return {"measured": bool(hit), "nearby": [m.note for m in nearby], "size_b": size, "kind": kind}


# ------------------------------------------------------------------ saved recipes


def library_dir() -> Path:
    from opentrain.kernel.home import home

    return home() / "recipes" / "library"


def save(recipe: dict[str, Any]) -> Path:
    """Keep a designed recipe in the library (one file per recipe id; a redesign replaces it)."""
    d = library_dir()
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{recipe['id']}.json"
    p.write_text(json.dumps({**recipe, "saved_at": time.time()}, indent=1, default=str))
    return p


def saved() -> list[dict[str, Any]]:
    """Every saved recipe, newest first. A file that does not parse is skipped, never fatal."""
    out = []
    d = library_dir()
    for p in d.glob("*.json") if d.is_dir() else []:
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda r: r.get("saved_at") or 0, reverse=True)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2}


def _match(goal: str, kind: str, r: dict[str, Any]) -> float:
    """How close a saved recipe is to this goal: same kind counts most, then shared words in the goal."""
    a, b = _words(goal), _words(r.get("goal", ""))
    overlap = len(a & b) / max(1, len(a | b))
    return (1.0 if kind and r.get("kind") == kind else 0.0) + overlap


def _brief_saved(r: dict[str, Any]) -> dict[str, Any]:
    t = r.get("training") or {}
    return {"id": r.get("id"), "goal": r.get("goal"), "kind": r.get("kind"), "base_model": r.get("base_model"),
            "method": t.get("method"), "datasets": [d.get("name") for d in r.get("datasets") or []],
            "result": r.get("result") or "not run yet"}


def _brief_run(r: dict[str, Any]) -> dict[str, Any]:
    keep = ("method", "recipe", "delta", "ci", "cost_usd", "minutes", "model", "dataset", "goal")
    return {k: r[k] for k in keep if r.get(k) not in (None, "", {})}


def existing(goal: str, kind: str, base_model: str, limit: int = 5) -> dict[str, Any]:
    """What already exists for this goal: OpenTrain's measured runs, past runs here (same kind, similar size)
    with their gain, and the closest saved recipes."""
    from opentrain.recipes.ledger import priors

    try:
        runs = [_brief_run(r) for r in priors(kind, size_b(base_model))[:limit]]
    except Exception:  # noqa: BLE001 - no ledger yet: nothing ran here
        runs = []
    lib = [r for r in saved() if _match(goal, kind, r) > 0.15]
    lib.sort(key=lambda r: _match(goal, kind, r), reverse=True)
    return {"measured": measured(kind, base_model), "past_runs": runs,
            "saved": [_brief_saved(r) for r in lib[:limit]]}
