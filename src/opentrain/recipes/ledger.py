"""The recipe ledger: how good was each recipe, measured, so recipe choice itself can be scored.

    .opentrain/recipes/ledger.jsonl   one row per version scored against its baseline (the newest wins)

A row is written whenever a version goes through a gate (``dataset_promote``, ``version_propose``): the
dataset or goal, the task kind, the method (``prompt``, ``sft``, ``rl``...), the base model, the baseline
it was scored against, the held-out score difference with its paired 95% bootstrap interval, and what the
version cost to make (dollars, minutes).

``scoreboard`` reads it back per dataset: the best recipe by gain per dollar, and each run's regret (the
best gain minus its gain), with whether that regret is within noise (its interval reaches the best gain).
A recipe ladder (``run ladder``) also writes a row per rung scored on its dev slice (``split: "dev"``, training
rows kept out of training): those show how each rung did, and the scoreboard leaves them out.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from opentrain.kernel.state import read_jsonl, write_jsonl

MIN_USD = 0.01
"""Gain per dollar treats anything cheaper as a cent, so a free run does not divide by zero."""


def _path(state: Path) -> Path:
    return state / "recipes" / "ledger.jsonl"


def paired(candidate: dict[str, float], baseline: dict[str, float]) -> dict[str, Any]:
    """Mean score difference over the rows (or tasks) both were scored on, with its 95% bootstrap interval."""
    from opentrain.evals.harness.decisions.stats import bootstrap

    common = sorted(set(candidate) & set(baseline))
    diffs = [float(candidate[i]) - float(baseline[i]) for i in common]
    delta = sum(diffs) / len(diffs) if diffs else 0.0
    return {"rows": len(common), "delta": round(delta, 4), "ci": list(bootstrap(diffs))}


def record(state: Path, row: dict[str, Any]) -> dict[str, Any]:
    """Add or replace the row for (version, baseline)."""
    row = {"at": time.time(), **row}
    rows = [r for r in rows_of(state) if (r.get("version"), r.get("baseline")) != (row.get("version"), row.get("baseline"))]
    rows.append(row)
    write_jsonl(_path(state), rows)
    return row


def rows_of(state: Path) -> list[dict[str, Any]]:
    return read_jsonl(_path(state), tolerant=True)


def scoreboard(state: Path) -> dict[str, Any]:
    """Per dataset (or goal): the best recipe by gain per dollar and each run's regret."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows_of(state):
        if r.get("split") == "dev":  # a ladder rung's dev-slice score, not a held-out result
            continue
        groups.setdefault(r.get("dataset") or r.get("goal") or "coding", []).append(r)
    out: dict[str, Any] = {}
    for key, rs in groups.items():
        best_gain = max(r["delta"] for r in rs)
        gains = [r for r in rs if r["delta"] > 0]
        best = max(gains, key=lambda r: r["delta"] / max(r.get("cost_usd") or 0.0, MIN_USD)) if gains else None
        runs = []
        for r in sorted(rs, key=lambda r: r.get("at") or 0):
            regret = round(best_gain - r["delta"], 4)
            runs.append({"version": r.get("version"), "method": r.get("method"), "baseline": r.get("baseline"),
                         "delta": r["delta"], "ci": r.get("ci"), "cost_usd": r.get("cost_usd"),
                         "minutes": r.get("minutes"), "regret": regret,
                         "regret_within_noise": regret == 0 or (r.get("ci") or [0, 0])[1] >= best_gain})
        out[key] = {"best_by_gain_per_dollar": None if best is None else {
                        "version": best.get("version"), "method": best.get("method"), "delta": best["delta"],
                        "cost_usd": best.get("cost_usd"),
                        "gain_per_dollar": round(best["delta"] / max(best.get("cost_usd") or 0.0, MIN_USD), 4)},
                    "best_gain": best_gain, "runs": runs}
    return out
