"""How many of an eval's rows a trained version's training set already holds: a fact recorded with the eval, never
a gate. The set is the one frozen when the version's training launched; a base model or a prompt version was
trained on none of this chat's data, so its eval gets no overlap.

A row overlaps when its prompt equals a training prompt (case and spacing ignored), or when half or more of its
6-word runs appear in training prompts (the runs most prompts share, a template's, left out). The training set is
read a line at a time, keeping only the eval prompts' runs, so a large set never sits in memory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from opentrain.data.datasets import Datasets, norm_text, prompt_text


def trained_on(state: Path, model: str) -> Path | None:
    """The training set ``model`` was trained on, as frozen at its launch; None for a base model, a prompt
    version, or a version with no snapshot (trained before snapshots, or brought in from outside)."""
    from opentrain.evals.registry import Registry, RegistryError
    from opentrain.kernel.complete import VERSION
    from opentrain.kernel.integrity import _snapshot

    m = VERSION.match(model or "")
    if not m:
        return None
    try:
        v = Registry(state).get(m.group(1))
    except RegistryError:
        return None
    snap = None if v.is_prompt else _snapshot(state, v.run_id, v.training_job_id, v.checkpoint)
    return Path(snap["data"]) if snap else None


def overlap(prompts: list[str], training_file: Path, against: str | None = None) -> dict[str, Any] | None:
    """``{rows, of, exact, near, against}`` for these eval prompts, or None without a training set."""
    from opentrain.kernel.integrity import OVERLAP
    from opentrain.recipes.data.recipe import _common_grams
    from opentrain.recipes.research import _shingles

    if not training_file.is_file() or not prompts:
        return None
    asked = [_shingles(p) for p in prompts]
    wanted, every = {norm_text(p) for p in prompts}, set().union(*asked)
    rows, same, held = 0, set(), {}  # training rows; eval prompts one equals; an eval run -> training rows with it
    sha = hashlib.sha256()
    with training_file.open("rb") as f:
        for line in f:
            sha.update(line)
            try:
                msgs = json.loads(line.decode(errors="replace")).get("messages") or []
            except (ValueError, AttributeError):
                continue
            text = prompt_text({"messages": msgs})
            rows += 1
            if (n := norm_text(text)) in wanted:
                same.add(n)
            for g in _shingles(text) & every:
                held[g] = held.get(g, 0) + 1
    if not rows:
        return None
    # the runs half or more of three or more eval prompts share (``_common_grams``), or half or more of three or more
    # training prompts when two or more eval prompts have them too: training rows wrapping one eval prompt never
    # make its words a template (``integrity.template_of``)
    shared: dict[str, int] = {}
    for grams in {frozenset(a) for a in asked}:
        for g in grams:
            shared[g] = shared.get(g, 0) + 1
    template = _common_grams(prompts) | ({g for g, c in held.items() if c * 2 >= rows and shared[g] >= 2}
                                         if rows >= 3 else set())
    exact = near = 0
    for p, grams in zip(prompts, asked):
        if norm_text(p) in same:
            exact += 1
            continue
        g = grams - template
        if g and sum(x in held for x in g) / len(g) >= OVERLAP:
            near += 1
    return {"rows": exact + near, "of": len(prompts), "exact": exact, "near": near,
            "against": f"{against or training_file.name} {sha.hexdigest()[:12]}"}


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
    where = f"the training set it was trained on ({ov['against']})"
    if not ov["rows"]:
        return f" None of the {ov['of']} rows overlap {where}."
    return (f" {ov['rows']} of the {ov['of']} rows overlap {where}: {ov['exact']} with the same prompt, "
            f"{ov['near']} near-duplicates; the score on them is not a score on unseen inputs.")
