"""Recipes that already exist, compared with what a new search finds before a recipe is picked.

Three places hold them:

- ``MEASURED``: OpenTrain's own measured runs (docs/RECIPES.md), each a task kind, a model size and whether
  it gained;
- past runs on this machine: the ledger (``ledger.priors``), each run's recipe and its held-out gain;
- saved recipes: every recipe designed here, kept under ``~/.opentrain/recipes/library`` so the next project
  with the same kind of goal starts from it.

``existing`` gathers all three for one goal, each saved recipe with how it did when it ran (``results``):
candidates the recipe agent compares with what it finds, never a shortcut past searching.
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


SHIPPED = (
    {
        "id": "jev-decision-model",
        "goal": "Jev-style decision model: a small model that reads a state, a question and 2 to 26 options and "
                "returns a calibrated probability for every option in one forward pass, with no generated text "
                "(choose, pick the best, route, judge or verify, rank options)",
        "kind": "label",
        "terms": ("decision model", "system one", "system 1", "jev", "rlcd"),
        "base_model": "Qwen/Qwen3.5-4B-Base",
        "training": {
            "method": "custom",
            "how": "Prompt: the state, the question, and the options as single-token letters A to Z. Read the "
                   "last position's logits for those letters only and softmax over them (no generate). Loss: "
                   "cross-entropy over the option-letter logits, not the full-vocabulary LM loss. LoRA rank 16, "
                   "alpha 32, dropout 0.05 on all linear layers, lr 5e-5, batch 8, 1 epoch, best checkpoint "
                   "picked on dev. Position bias: shuffle option order in training and average two orders at "
                   "inference. Confidence: one temperature fitted on its own calibration split (1.05 here). "
                   "Rows split by group (task or trace), about 70/10/10/10 train/dev/calibration/test.",
        },
        "datasets": [{"name": "AgentProcessBench human step labels",
                      "url": "https://arxiv.org/abs/2603.14465"}],
        "result": "79.1% vs TypeSafe Jev 66.8% on 1,920 held-out AgentProcessBench steps (+12.3, 95% CI +7.3 to "
                  "+17.3); ECE 0.012 vs 0.073; 0.135 s p50 on one L40S; untrained base 60.7%. One seed, "
                  "in-distribution training.",
        "source": "https://github.com/bandr-ai/bandits/tree/main/recipes/jev",
        "built_from": "Nimble's core (Bespoke Labs) with AutoJev's calibration and discipline; research notes in "
                      "recipes/jev/docs/decision-models-learnings.md",
        "shipped": True,
        "saved_at": 0,
    },
)
"""Recipes OpenTrain ships, each built and measured before: candidates like saved ones, found by their terms."""


def size_b(model: str) -> float | None:
    """The model's size in billions of parameters, from its id (``Qwen/Qwen3.5-4B`` is 4.0), or None."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", (model or "").split("/")[-1])
    return float(m.group(1)) if m else None


def measured(kind: str, base_model: str) -> dict[str, Any]:
    """OpenTrain's measured runs for this task kind on this model family: ``{"measured": bool, "nearby": [...]}``,
    ``measured`` true only when one of them gained at this size."""
    size = size_b(base_model)
    nearby = [m for m in MEASURED if m.kind == kind and (not base_model or re.search(m.family, base_model))]
    hit = [m for m in nearby if m.gained and size is not None and m.min_b <= size <= m.max_b]
    return {"measured": bool(hit), "nearby": [m.note for m in nearby], "size_b": size, "kind": kind}


# ------------------------------------------------------------------ saved recipes


def library_dir() -> Path:
    from opentrain.kernel.home import home

    return home() / "recipes" / "library"


def save(recipe: dict[str, Any]) -> Path:
    """Keep a designed recipe in the library, one file per recipe id. Filing the same recipe again (from another
    project, or "Use this recipe") never overwrites the first: it adds where it was used to ``uses``."""
    d = library_dir()
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{recipe['id']}.json"
    use = {k: recipe.get(k) for k in ("project", "state", "page", "version") if recipe.get(k)}
    use["at"] = time.time()
    try:
        cur = json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        cur = None
    if cur:
        cur["uses"] = [*(cur.get("uses") or []), use][-50:]
        p.write_text(json.dumps(cur, indent=1, default=str))
        return p
    p.write_text(json.dumps({**recipe, "uses": [use], "saved_at": time.time()}, indent=1, default=str))
    return p


def add_variant(recipe_id: str, variant: dict[str, Any]) -> None:
    """Record a variant of a saved recipe (another method, settings or data recipe, made after it was designed),
    so the library shows each variant with its own score."""
    p = library_dir() / f"{recipe_id}.json"
    try:
        cur = json.loads(p.read_text())
    except (OSError, ValueError):
        return
    vs = [v for v in cur.get("variants") or [] if v.get("id") != variant.get("id")]
    cur["variants"] = [*vs, {**variant, "at": time.time()}]
    p.write_text(json.dumps(cur, indent=1, default=str))


def saved() -> list[dict[str, Any]]:
    """Every saved recipe, newest first. A file that does not parse is skipped, never fatal."""
    out = []
    d = library_dir()
    for p in d.glob("*.json") if d.is_dir() else []:
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, ValueError):
            continue
    mine = {r.get("id") for r in out}
    out += [dict(r) for r in SHIPPED if r["id"] not in mine]
    return sorted(out, key=lambda r: r.get("saved_at") or 0, reverse=True)


def listing(state: Any = None) -> list[dict[str, Any]]:
    """Every saved recipe for the Recipes page, newest first: what it trains, how it did when it ran (``result``,
    None until a scored run trained from it), what it replaced and what replaced it, and whether its page is in
    this project (``here``)."""
    done = results()
    rows = saved()
    replaced_by = {r.get("replaces"): r.get("id") for r in rows if r.get("replaces")}
    out = []
    for r in rows:
        t = r.get("training") or {}
        uses = r.get("uses") or [{k: r.get(k) for k in ("project", "state", "page", "version")}]
        mine = [u for u in uses if state and _same_dir(u.get("state"), state)]
        use = (mine or uses)[-1]
        variants = [{"id": v.get("id"), "changes": v.get("changes") or {}, "result": done.get(v.get("id") or ""),
                     "page": v.get("page") if mine and _same_dir(v.get("state"), state) else None, "version": v.get("version")}
                    for v in r.get("variants") or []]
        out.append({"id": r.get("id"), "goal": r.get("goal"), "kind": r.get("kind"), "base_model": r.get("base_model"),
                    "size_b": size_b(r.get("base_model") or ""), "method": t.get("method") or r.get("method"),
                    "settings": t.get("settings") or r.get("settings") or {},
                    "datasets": [d.get("name") for d in r.get("datasets") or []],
                    "sources": len(r.get("sources") or []), "result": done.get(r.get("id")) or r.get("result"),
                    "replaces": r.get("replaces") or None, "replaced_by": replaced_by.get(r.get("id")),
                    "project": use.get("project"), "page": use.get("page"), "version": use.get("version"), "here": bool(mine),
                    "projects": sorted({u.get("project") for u in uses if u.get("project")}),
                    "variants": variants, "saved_at": r.get("saved_at")})
    return out


def _same_dir(a: Any, b: Any) -> bool:
    """One folder however it was written (a symlink, /tmp and /private/tmp, a `..` in the path)."""
    if not a or not b:
        return False
    try:
        return Path(a).resolve() == Path(b).resolve()
    except (OSError, ValueError):
        return str(a) == str(b)


def find(recipe_id: str) -> dict[str, Any] | None:
    return next((r for r in saved() if r.get("id") == recipe_id), None)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2}


def _match(goal: str, kind: str, r: dict[str, Any]) -> float:
    """How close a saved recipe is to this goal: same kind counts most, then shared words in the goal. A shipped
    recipe counts only when the goal names one of its terms as whole words (its own names, never a task word like
    "classifier" that ordinary requests use)."""
    a, b = _words(goal), _words(r.get("goal", ""))
    overlap = len(a & b) / max(1, len(a | b))
    named = any(re.search(rf"\b{re.escape(t)}(?:s|es)?\b", (goal or "").lower()) for t in r.get("terms") or ())
    if r.get("shipped"):  # found by what the person names, never by the task kind alone
        return 1.0 + overlap if named else 0.0
    return (1.0 if kind and r.get("kind") == kind else 0.0) + overlap


def results() -> dict[str, str]:
    """How each designed recipe did when it ran: recipe id -> its latest held-out gain on each model it trained,
    from the ledger rows whose run trained from it. A recipe is not one model's: it says where it was measured."""
    from opentrain.recipes.ledger import _home_path, read_jsonl

    out: dict[str, dict[str, tuple[float, str]]] = {}
    try:
        rows = read_jsonl(_home_path(), tolerant=True)
    except Exception:  # noqa: BLE001 - no ledger yet
        return {}
    for r in rows:
        d = r.get("design")
        if not d or r.get("delta") is None:
            continue
        at = float(r.get("at") or 0)
        model = str(r.get("base_model") or "").split("/")[-1] or "?"
        per = out.setdefault(d, {})
        if model not in per or at >= per[model][0]:
            ci = r.get("ci")
            per[model] = (at, f"{float(r['delta']):+.3f} vs {r.get('baseline') or 'baseline'}"
                              + (f" (95% CI {ci[0]:+.3f} to {ci[1]:+.3f})" if isinstance(ci, list | tuple)
                                 and len(ci) == 2 else "") + f" on {model}")
    return {k: "; ".join(v for _, v in sorted(per.values(), reverse=True)) for k, per in out.items()}


def _brief_saved(r: dict[str, Any], done: dict[str, str]) -> dict[str, Any]:
    t = r.get("training") or {}
    out = {"id": r.get("id"), "goal": r.get("goal"), "kind": r.get("kind"), "base_model": r.get("base_model"),
           "method": t.get("method"), "datasets": [d.get("name") for d in r.get("datasets") or []],
           "result": done.get(r.get("id") or "") or r.get("result") or "not run yet"}
    if r.get("shipped"):  # built and measured before: how it was trained and where its code is
        out.update({"how": t.get("how"), "source": r.get("source"), "built_from": r.get("built_from")})
    return out


def _brief_run(r: dict[str, Any]) -> dict[str, Any]:
    keep = ("method", "recipe", "delta", "ci", "cost_usd", "minutes", "base_model", "model_b", "dataset", "goal")
    out = {k: r[k] for k in keep if r.get(k) not in (None, "", {})}
    name = "/".join(str(r[k]) for k in ("dataset", "method", "base_model") if r.get(k))
    return {**out, **({"cite": f"run:{name}"} if name else {})}


def existing(goal: str, kind: str, base_model: str, limit: int = 5) -> dict[str, Any]:
    """What already exists for this goal: OpenTrain's measured runs, past runs here (same kind, similar size)
    with their gain, and the closest saved recipes."""
    from opentrain.recipes.ledger import priors

    try:
        runs = [_brief_run(r) for r in priors(kind, size_b(base_model))[:limit]]
    except Exception:  # noqa: BLE001 - no ledger yet: nothing ran here
        runs = []
    done = results()
    lib = [r for r in saved() if _match(goal, kind, r) > 0.15]
    lib.sort(key=lambda r: _match(goal, kind, r), reverse=True)
    return {"measured": measured(kind, base_model), "past_runs": runs,
            "saved": [_brief_saved(r, done) for r in lib[:limit]]}
