"""The recipe ledger: how good was each recipe, measured, so recipe choice itself can be scored and learned.

    .opentrain/recipes/ledger.jsonl        one row per version scored against its baseline (the newest wins)
    <OpenTrain home>/recipes/ledger.jsonl  the same rows from every project on this machine, so what one
                                           project learned picks the next project's recipe

A row is written whenever a version goes through a gate (``dataset_promote``, ``version_propose``): the
dataset or goal, the task kind, the method (``prompt``, ``sft``, ``rl``...), the base model and its size, the
trainer, the full recipe it trained with (``recipe``: epochs, LoRA rank, learning rate, batch size, max length,
seed, and the loop's steps and samples), the training data (``data``: its hash, the data recipe's hash, rows),
the baseline it was scored against, the held-out score difference with its paired test (``paired``), and
what the version cost to make (dollars, minutes).

``scoreboard`` reads it back per dataset: the best recipe by gain per dollar, and each run's regret (the
best gain minus its gain), with whether that regret is within noise (its interval reaches the best gain).
A recipe ladder (``run ladder``) also writes a row per rung scored on its dev slice (``split: "dev"``, training
rows kept out of training): those show how each rung did, and the scoreboard leaves them out.
``priors(task_kind, model_size, method)`` reads the machine-wide copy: past results for similar work, which
``defaults.recipe`` starts from when they beat its defaults.
"""

from __future__ import annotations

import ast
import time
from pathlib import Path
from typing import Any

from opentrain import jsonl
from opentrain.evals.rule import CHANCE, Rule
from opentrain.kernel.state import read_jsonl, write_jsonl

MIN_USD = 0.01
"""Gain per dollar treats anything cheaper as a cent, so a free run does not divide by zero."""


def _path(state: Path) -> Path:
    return state / "recipes" / "ledger.jsonl"


def paired(candidate: dict[str, float], baseline: dict[str, float], chance: float = CHANCE,
           rule: Rule | None = None) -> dict[str, Any]:
    """Mean score difference over the rows (or tasks) both were scored on, by the gate's paired test
    (``stats.paired_test``): ``ci`` its interval (two-sided at ``level``), ``p`` the one-sided chance of a gain this
    size, ``better`` whether ``p`` clears ``chance``, ``decided`` False when the rows cannot tell a gain the gate
    would promote from none (better beyond chance, or ruled out: anything else is undecided and teaches nothing).
    The gain the gate would promote is the size floor the person set (``rule.Rule.floor`` of ``rule``), else none:
    a gain beyond chance. An interval whose top is at or under that floor rules the gain out."""
    from opentrain.evals.harness.decisions.stats import paired_test

    common = sorted(set(candidate) & set(baseline))
    base = [float(baseline[i]) for i in common]
    t = paired_test([float(candidate[i]) for i in common], base, chance=chance)
    need = (rule or Rule()).floor(sum(base) / len(base) if base else None)
    return {"rows": len(common), "delta": t["gain"], "ci": list(t["interval"]), "level": t["level"], "p": t["p"],
            "better": t["better"], "decided": t["better"] or t["interval"][1] <= need}


def _home_path() -> Path:
    from opentrain.kernel.home import home

    return home() / "recipes" / "ledger.jsonl"


def record(state: Path, row: dict[str, Any]) -> dict[str, Any]:
    """Add or replace the row for (version, baseline), here and in the machine-wide copy (keyed by project too)."""
    row = {"at": time.time(), "project": str(Path(state).resolve()), **row}
    for path, keys in ((_path(state), ("version", "baseline")), (_home_path(), ("project", "version", "baseline"))):
        rows = [r for r in read_jsonl(path, tolerant=True) if any(r.get(k) != row.get(k) for k in keys)]
        write_jsonl(path, [*rows, row])
    return row


def rows_of(state: Path) -> list[dict[str, Any]]:
    return read_jsonl(_path(state), tolerant=True)


def priors(task_kind: str, model_size: float | None, method: str | None = None) -> list[dict[str, Any]]:
    """Past results from every project on this machine for the same task kind and method on a base model of
    similar size (half to twice ``model_size`` billions of parameters), newest first. Each row has the recipe it
    trained with (``recipe``), its held-out gain (``delta`` with its 95% ``ci``), ``cost_usd`` and ``minutes``."""
    out = []
    for r in read_jsonl(_home_path(), tolerant=True):
        if r.get("task_kind") != task_kind or (method and str(r.get("method") or "").split(":")[0] != method):
            continue
        size = r.get("model_b")
        if model_size and (not size or not 0.5 <= float(size) / model_size <= 2):
            continue
        out.append(r)
    return sorted(out, key=lambda r: r.get("at") or 0, reverse=True)


LOOP_KEYS = ("steps", "prompts_per_step", "samples", "max_new_tokens", "rounds", "keep", "temperature", "teacher",
             "seed")


def recipe_of(spec: dict[str, Any], recipe: dict[str, Any] | None = None) -> dict[str, Any]:
    """The settings a job trained with, from the spec its launch recorded (values as text) and the recipe the
    tool chose (real values, preferred)."""
    def num(v: Any) -> Any:
        if isinstance(v, str):
            try:
                return ast.literal_eval(v)
            except (ValueError, SyntaxError):
                return v
        return v

    r = {**{k: num(v) for k, v in spec.items()}, **(recipe or {})}
    extra = r.get("extra") if isinstance(r.get("extra"), dict) else {}
    out = {k: r[k] for k in ("method", "epochs", "lora_rank", "learning_rate", "batch_size", "max_tokens")
           if r.get(k) is not None}
    out.update({k: extra[k] for k in LOOP_KEYS if extra.get(k) is not None})
    out.setdefault("seed", 0)
    return out


def trained_with(state: Path, version: Any) -> dict[str, Any]:
    """For a ledger row: what a trained version trained with (``recipe``), where (``trainer``), on what data
    (``data``: its sha256, the data recipe's hash, rows), and the base model's size (``model_b``). Read from the
    run's record: the training job whose checkpoint the version is, else the last one launched before it."""
    import json

    from opentrain.kernel.record import RunRecord
    from opentrain.recipes.models import size_b

    out: dict[str, Any] = {"model_b": size_b(version.base_model)}
    if version.is_prompt or not version.run_id:
        return out
    events = RunRecord(state).get(version.run_id).events()
    launched = [e["data"] for e in events if e["kind"] == "job" and e["data"].get("state") == "launched"]
    job = next((j for j in reversed(launched) if j.get("job_id") and str(j["job_id"]) in (version.checkpoint or "")),
               launched[-1] if launched else None)
    if not job:
        return out
    snap = job.get("data_snapshot") or {}
    data = {"sha256": snap.get("data_sha256")}
    if snap.get("data"):
        try:
            frozen = Path(snap["data"])
            data["rows"] = sum(1 for ln in jsonl.lines(frozen.read_text()) if ln.strip())
            data["recipe_hash"] = json.loads((frozen.parent / "manifest.json").read_text()).get("recipe_hash")
        except (OSError, ValueError):
            pass
    return {**out, "trainer": job.get("backend"), "recipe": recipe_of(job.get("spec") or {}),
            "data": {k: v for k, v in data.items() if v is not None}}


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
            runs.append({"version": r.get("version"), "method": r.get("method"), "recipe": r.get("recipe"),
                         "baseline": r.get("baseline"),
                         "delta": r["delta"], "ci": r.get("ci"), "cost_usd": r.get("cost_usd"),
                         "minutes": r.get("minutes"), "recipe_hash": r.get("recipe_hash"), "regret": regret,
                         "regret_within_noise": regret == 0 or (r.get("ci") or [0, 0])[1] >= best_gain})
        out[key] = {"best_by_gain_per_dollar": None if best is None else {
                        "version": best.get("version"), "method": best.get("method"), "delta": best["delta"],
                        "cost_usd": best.get("cost_usd"),
                        "gain_per_dollar": round(best["delta"] / max(best.get("cost_usd") or 0.0, MIN_USD), 4)},
                    "best_gain": best_gain, "runs": runs}
    return out
