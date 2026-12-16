"""How many of an eval's rows the chat's training set already holds: a fact recorded with the eval, never a gate.

A row overlaps when its prompt equals a training prompt (case and spacing ignored), or when half or more of its
6-word runs appear in training prompts (the runs most prompts share, a template's, left out)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from opentrain.data.datasets import Datasets, norm_text, prompt_text


def _training_prompts(training_file: Path) -> list[str]:
    out = []
    for line in training_file.read_text(errors="replace").splitlines():
        try:
            msgs = json.loads(line).get("messages") or []
        except (ValueError, AttributeError):
            continue
        out.append(prompt_text({"messages": msgs}))
    return out


def overlap(prompts: list[str], training_file: Path, against: str | None = None) -> dict[str, Any] | None:
    """``{rows, of, exact, near, against}`` for these eval prompts, or None without a training set."""
    from opentrain.kernel.integrity import OVERLAP
    from opentrain.recipes.data.recipe import _common_grams
    from opentrain.recipes.research import _shingles

    if not training_file.is_file() or not prompts:
        return None
    train = _training_prompts(training_file)
    if not train:
        return None
    seen = {norm_text(t) for t in train}
    template = _common_grams(prompts) | _common_grams(train)
    grams = set().union(*(_shingles(t) for t in train)) - template
    exact = near = 0
    for p in prompts:
        if norm_text(p) in seen:
            exact += 1
            continue
        g = _shingles(p) - template
        if g and len(g & grams) / len(g) >= OVERLAP:
            near += 1
    sha = hashlib.sha256(training_file.read_bytes()).hexdigest()[:12]
    return {"rows": exact + near, "of": len(prompts), "exact": exact, "near": near,
            "against": f"{against or training_file.name} {sha}"}


def for_eval(state: Path, rec: dict[str, Any], training_file: Path) -> dict[str, Any] | None:
    """The overlap of a finished eval's rows with ``training_file``, saved on its record (None, nothing saved,
    without a training set). The training set is named by the dataset its manifest says it was built from."""
    from opentrain.evals.datasets import _dir

    try:
        built = json.loads((training_file.parent / "manifest.json").read_text()).get("dataset")
    except (OSError, ValueError, AttributeError):
        built = None
    against = f"training set from {built}" if built else None
    ds = Datasets(state)
    pool = ds.heldout_rows(rec["dataset"]) if rec["split"] == "heldout" else ds.rows(rec["dataset"])
    want = {r["id"] for r in rec.get("rows") or []}
    ov = overlap([prompt_text(r) for r in pool if r["id"] in want], training_file, against)
    if ov is None:
        return None
    rec["overlap"] = ov
    p = _dir(state) / f"{rec['id']}.json"
    if p.is_file():
        p.write_text(json.dumps({**json.loads(p.read_text()), "overlap": ov}, indent=1))
    return ov


def said(ov: dict[str, Any] | None) -> str:
    """The overlap in one plain sentence (empty without one)."""
    if not ov:
        return ""
    if not ov["rows"]:
        return f" None of the {ov['of']} rows overlap this chat's training set ({ov['against']})."
    return (f" {ov['rows']} of the {ov['of']} rows overlap this chat's training set ({ov['against']}): {ov['exact']} "
            f"with the same prompt, {ov['near']} near-duplicates; the score on them is not a score on unseen inputs.")
