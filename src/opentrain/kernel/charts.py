"""The curves a job keeps on its record, and the loss or reward chart a built-in trainer's job starts with.

The graphs the agent designs are ``kernel.views``: they are drawn from everything the job printed (``kernel.rows``) and
replace the chart recommended here. This recommends nothing for a script's own numbers: which of them matter, and
against what, is the agent's to say.

A job's series by name: ``loss`` (its ``curve``), ``reward`` (its ``reward_curve``), and each name in its
``series`` (val_loss, kl, signal, length, solved, kept, best, candidate, or anything a script reports with an
``OPENTRAIN_METRIC name=value`` log line).

Each point is ``[progress, value, at]``: ``at`` says where in the run it was measured (step, epoch, round,
candidate, seconds since the start), so a chart's x axis can be any of those, not only progress.
"""

from __future__ import annotations

import re
from typing import Any

from opentrain.kernel.failures import STEP

MAIN = {"sft": ["loss"], "rl": ["reward"], "rejection": ["solved"], "opd": ["kl", "gap"], "prompt": ["best"],
        "gepa": ["best"]}
"""The chart that answers "is it working?" first, per method."""

MORE = {"sft": [], "rl": ["signal", "kl", "length"], "rejection": ["reward", "kept"], "opd": ["reward", "unfinished", "repeats", "length"],
        "prompt": [], "gepa": []}
"""Charts worth having in Live's scores for that method."""

CURVE_MAX = 200
"""Readings a job's record keeps per curve, spread over the whole run (``keep``)."""

AXIS_KEYS = ("step", "epoch", "round", "candidate")
"""Numbers a run reports that say where it is rather than how it is doing: x axes, never charts of their own."""

AXES = ("progress", "step", "epoch", "round", "candidate", "time")

X_FIRST = {"sft": ["epoch", "step"], "rl": ["step"], "rejection": ["round", "step"], "opd": ["step"],
           "prompt": ["candidate"], "gepa": ["candidate"]}
"""The x axis that reads best per method, in order of preference; progress when none was reported."""

ROUND = re.compile(r"\bround (\d+)\b", re.IGNORECASE)


def where(job: dict[str, Any], detail: str = "", reported: dict[str, Any] | None = None,
          now: float | None = None) -> dict[str, float]:
    """Where in the run a reading was taken: step (from "step 3/40" or reported), epoch, round, seconds in."""
    at: dict[str, float] = {}
    m = STEP.search(detail or "")
    if m:
        at["step"] = int(m.group(1))
    r = ROUND.search(detail or "")
    if r:
        at["round"] = int(r.group(1))
    for k in AXIS_KEYS:
        v = (reported or {}).get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            at[k] = v
    epochs = job.get("epochs")
    if "epoch" not in at and m and isinstance(epochs, (int, float)) and epochs > 0 and int(m.group(2)) > 0 \
            and (job.get("method") or "sft") == "sft":  # every epoch is the same number of steps
        at["epoch"] = round(int(m.group(1)) / int(m.group(2)) * epochs, 3)
    started = (job.get("time") or {}).get("started")
    if isinstance(started, (int, float)) and now:
        at["t"] = round(now - started, 1)
    return at


def point(progress: Any, value: float, at: dict[str, float]) -> list[Any]:
    return [float(progress or 0.0), value, at] if at else [float(progress or 0.0), value]


def keep(points: list[Any], new: list[Any]) -> list[Any]:
    """The curve with a new reading. Past ``CURVE_MAX`` the reading closest to its neighbours in time (else in step)
    goes, never the first or the newest: the record shows the whole run, not its last stretch."""
    out = [*points, new]
    if len(out) <= CURVE_MAX:
        return out

    def at(p: list[Any]) -> tuple[Any, Any]:
        w = p[2] if len(p) > 2 and isinstance(p[2], dict) else {}
        return w.get("t"), w.get("step")

    spots = [at(p) for p in out]
    axis = next((k for k in (0, 1) if all(s[k] is not None for s in spots)), None)
    xs = [s[axis] for s in spots] if axis is not None else [p[0] for p in out]
    del out[min(range(1, len(out) - 1), key=lambda i: (abs(xs[i + 1] - xs[i - 1]), i))]
    return out


def axes_of(job: dict[str, Any]) -> list[str]:
    """The x axes every reading of the job's charts can be drawn on."""
    have = series_of(job)
    found = None
    for pts in have.values():
        for p in pts:
            keys = {"time" if k == "t" else k for k in (p[2] if len(p) > 2 and isinstance(p[2], dict) else {})}
            found = keys if found is None else found & keys
    return ["progress"] + [a for a in AXES[1:] if found and a in found]


def recommend_x(job: dict[str, Any]) -> str:
    axes = axes_of(job)
    for a in X_FIRST.get(method_of(job), ["step"]):
        if a not in axes:
            continue
        if a == "epoch" and max((p[2].get("epoch", 0) for p in series_of(job).get("loss", [])
                                 if len(p) > 2 and isinstance(p[2], dict)), default=0) <= 1:
            continue  # a single epoch reads better in steps
        return a
    return "progress"


def series_of(job: dict[str, Any]) -> dict[str, list[list[float]]]:
    out: dict[str, list[list[float]]] = {}
    if job.get("curve"):
        out["loss"] = job["curve"]
    if job.get("reward_curve"):
        out["reward"] = job["reward_curve"]
    for k, v in (job.get("series") or {}).items():
        if isinstance(v, list) and v:
            out[k] = v
    return out


def method_of(job: dict[str, Any]) -> str:
    return str(job.get("method") or ("prompt" if (job.get("series") or {}).get("best") else ""))


def _ys(pts: list[list[float]]) -> list[float]:
    return [float(p[1]) for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2]


def recommend(job: dict[str, Any]) -> dict[str, Any]:
    """What to show by default: the method's main chart. No chart is added for a curve "going wrong": which way is
    wrong depends on the method's objective, and the agent sees every series' trend (``for_agent``) and chooses."""
    have = series_of(job)
    m = method_of(job)
    main = [c for c in MAIN.get(m, ["loss", "reward"]) if c in have]
    live = list(main)
    metrics = list(dict.fromkeys(main + [c for c in MORE.get(m, []) if c in have] + list(have)))
    if "candidate" in metrics and "best" in metrics:
        metrics.remove("candidate")  # drawn as dots on the best-so-far chart
    if "val_loss" in metrics and "loss" in metrics:
        metrics.remove("val_loss")  # drawn dashed on the loss chart
    return {"live": live, "metrics": metrics, "x": recommend_x(job)}


def for_agent(job: dict[str, Any]) -> dict[str, Any] | None:
    """Every series with its first, latest and range, and its trend (``failures.trend``: the mean of its first and
    last readings and the change between them, as numbers with no verdict)."""
    from opentrain.kernel.failures import trend

    have = series_of(job)
    if not have:
        return None
    rows = {}
    for k, pts in have.items():
        ys = _ys(pts)
        if ys:
            rows[k] = {"points": len(ys), "first": round(ys[0], 5), "latest": round(ys[-1], 5),
                       "min": round(min(ys), 5), "max": round(max(ys), 5)}
            if t := trend(ys):
                rows[k].update({f"trend_{x}": t[x] for x in ("window", "first_mean", "recent_mean", "change",
                                                             "change_share")})
    return {"series": rows, "shown": job["views"] if job.get("views") else recommend(job)["live"]}
