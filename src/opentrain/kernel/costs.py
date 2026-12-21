"""What work has measured to cost in this project, and what the chat's room buys at those rates.

Estimates are guesses made before anything ran; the jobs that finished are the real numbers. Each finished job
carries its cost (``cost_usd``), when it started and ended, and the counts it reports (rows written, rows
labelled). From them come per-unit rates (a training run, an eval, 1k generated rows), and from the rates three
short lines the agent sees in a job's result, only when they apply:

- ``buys_line``: the measured rates and what is left buys at them (or, with no limit, what the next run costs),
  and whether the best of a one-setting sweep is at the edge of the values tried. A training run's rate, and a
  command job's, is per method (``defaults.canonical``: grpo is rl), base model and GPU: a run of another method,
  model or GPU is "not measured", never averaged in. A command job that states no method is kept with reruns of
  the same command only. A job held at its estimate because nothing measured it (``pending``) is no rate.
- ``batch_line``: after the first small batch of a data job, its rate and what the recipe's full size would cost
  and take at it; after a smoke run, its measured pace.
- ``measured``: the rates themselves, for `research price`.

Information only: nothing here refuses, stops or starts work, and the budget is room, never a target.
"""

from __future__ import annotations

import statistics
from typing import Any

RECENT = 5
"""The newest finished jobs of a unit whose median is its rate, so one odd job does not set it."""

RUN_KINDS = ("train",)
SCORED_KINDS = ("eval", "sample")
DATA_KINDS = ("label",)
MARK = "Measured: "
"""How ``buys_line`` starts: a job result already queued for the chat's next turn with it is not given it again."""


def _minutes(j: dict[str, Any]) -> float | None:
    t = j.get("time") or {}
    a, b = t.get("started") or t.get("created"), t.get("ended")
    if not a or not b or b < a:
        return None
    return (b - a) / 60


def _rows(j: dict[str, Any]) -> tuple[str, int] | None:
    """(what, count) for a job that wrote or labelled rows."""
    r = j.get("result") if isinstance(j.get("result"), dict) else {}
    if isinstance(r.get("rows_added"), int):
        return "generated", r["rows_added"]
    if isinstance(r.get("labelled"), int):
        return "labelled", r["labelled"]
    return None


def _gpu(j: dict[str, Any]) -> str:
    from opentrain.recipes.hardware import gpu_key

    if j.get("metered_gpu"):  # what Modal said its containers ran on (kernel.metering)
        return str(j["metered_gpu"])
    rt = j.get("runtime") if isinstance(j.get("runtime"), dict) else {}
    g = rt.get("device") or rt.get("gpu") or j.get("gpu")
    g = g[0] if isinstance(g, list) and g else g
    return gpu_key(str(g)) or str(g) if g else "?"


SEP = "|"


def _method(j: dict[str, Any]) -> str | None:
    from opentrain.recipes.defaults import canonical

    m = j.get("method") or (j.get("settings") or {}).get("method") if isinstance(j.get("settings"), dict) \
        else j.get("method")
    return canonical(m) if m else None


def run_unit(base_model: str | None, gpu: str | None, method: str | None = None) -> str:
    """The unit a training run's rate is kept under: one per method, base model and GPU."""
    from opentrain.recipes.defaults import canonical

    return SEP.join(("run", canonical(method) or "sft", base_model or "?", gpu or "?"))


def command_unit(method: str | None, base_model: str | None, gpu: str | None, same: str | None = None) -> str:
    """A command job's unit: per method, base model and GPU when it states a method; else reruns of the same
    command (``same``: its fingerprint) only."""
    from opentrain.recipes.defaults import canonical

    if method:
        return SEP.join(("command", canonical(method), base_model or "?", gpu or "?"))
    return SEP.join(("command", "", same or "?", gpu or "?"))


def _unit(j: dict[str, Any]) -> str | None:
    if j.get("state") != "succeeded" or j.get("cost_source") in ("pending", "accrued", "quote"):
        return None  # its run time at a rate it was given, or its quote: nothing measured it, so not a rate
    kind = j.get("kind")
    if kind in RUN_KINDS:
        return "smoke" if j.get("smoke") else run_unit(j.get("base_model"), _gpu(j), _method(j) or "sft")
    if kind in SCORED_KINDS:
        return "eval"
    if kind in DATA_KINDS and (rows := _rows(j)) and rows[1] > 0:
        return f"rows:{rows[0]}"
    if kind == "command" and (j.get("cost_usd") or 0) > 0:
        return command_unit(_method(j), j.get("base_model") or j.get("design_base_model"), _gpu(j),
                            j.get("fingerprint") or j.get("title"))
    return None


def measured(project: Any) -> dict[str, dict[str, Any]]:
    """Per unit (``run|<method>|<base model>|<GPU>``, ``command|<method>|<base model>|<GPU>``, ``smoke``,
    ``eval``, ``rows:generated``, ``rows:labelled``) the median cost and minutes of the newest ``RECENT`` finished
    jobs of this project, and how many there were. Rows are per 1k."""
    out: dict[str, list[tuple[float, float | None]]] = {}
    titles: dict[str, str] = {}
    for j in project.store.find("job", newest_first=True):
        u = _unit(j)
        if not u or len(out.get(u, [])) >= RECENT:
            continue
        if u.startswith("command" + SEP + SEP):
            titles.setdefault(u, str(j.get("title") or "")[:60])
        usd, mins = float(j.get("cost_usd") or 0.0), _minutes(j)
        if u.startswith("rows:"):
            n = _rows(j)[1]  # type: ignore[index]
            usd, mins = usd * 1000 / n, (mins * 1000 / n if mins is not None else None)
        out.setdefault(u, []).append((usd, mins))
    rates = {}
    for u, xs in out.items():
        ms = [m for _, m in xs if m is not None]
        rates[u] = {"usd": round(statistics.median(x for x, _ in xs), 4),
                    "minutes": round(statistics.median(ms), 1) if ms else None, "jobs": len(xs),
                    **({"title": titles[u]} if u in titles else {})}
    return rates


def measured_for(project: Any, method: str | None, base_model: str | None, gpu: str | None = None
                 ) -> dict[str, dict[str, Any]]:
    """The measured rates of training runs and command jobs of ``method`` on ``base_model`` (on ``gpu``, or on
    each GPU measured), by unit name: what a quote for that work can stand on. Empty when none ran here."""
    from opentrain.recipes.defaults import canonical

    m = canonical(method)
    out = {}
    for u, r in measured(project).items():
        parts = u.split(SEP)
        if len(parts) == 4 and parts[0] in ("run", "command") and parts[1] == m and parts[2] == base_model \
                and (gpu is None or parts[3] == gpu):
            out[u] = r
    return out


NAMES = {"eval": "an eval", "rows:generated": "1k generated rows", "rows:labelled": "1k labelled rows",
         "smoke": "a smoke run"}
ORDER = ("eval", "rows:generated", "rows:labelled")


def name(u: str, title: str | None = None) -> str:
    parts = u.split(SEP)
    if len(parts) == 4 and parts[0] == "run":
        return f"a training run ({parts[1]}) of {parts[2]} on {parts[3]}"
    if len(parts) == 4 and parts[0] == "command":
        if parts[1]:
            return f"a command job ({parts[1]}) of {parts[2]} on {parts[3]}"
        return f"a rerun of the command job \"{title or parts[2]}\" on {parts[3]}"
    return NAMES.get(u, u)


def _gpu_of(u: str) -> str:
    return u.split(SEP)[3]


def _usd(x: float) -> str:
    return f"${x:.2f}" if x >= 0.01 or x == 0 else "<$0.01"


def _mins(m: float | None) -> str:
    if m is None:
        return ""
    return f", {m:.0f} min" if m >= 1 else f", {m * 60:.0f} s"


def _rate_text(u: str, r: dict[str, Any]) -> str:
    return (f"{name(u, r.get('title'))} ≈ {_usd(r['usd'])}{_mins(r['minutes'])} "
            f"({r['jobs']} job{'s' if r['jobs'] != 1 else ''})")


def _chat(project: Any, sid: str) -> str:
    try:
        from opentrain.kernel.plan import root_session

        return root_session(project, sid)
    except Exception:  # noqa: BLE001 - a chat that cannot be read is its own root
        return sid


def _chat_model(project: Any, sid: str) -> str | None:
    try:
        from opentrain.kernel import trainfile

        tf = trainfile.for_chat(project, sid)
        return tf.base_model if tf.chosen else None
    except Exception:  # noqa: BLE001 - no Trainfile: no model to price
        return None


def buys_line(project: Any, sid: str) -> str:
    """One line: what work measured to cost here, and what the chat's room buys at those rates: more training
    runs counted only from runs of the chat's base model on the same GPU, each GPU on its own ("not measured"
    when there are none). With no spend limit, what the next run costs. Then a sweep whose best is at the edge of
    what was tried, when there is one. Empty when nothing finished has a measured cost."""
    from opentrain.kernel.spend import chat_run_id, chat_summary, limit

    rates = measured(project)
    runs = sorted(u for u in rates if u.startswith("run" + SEP))
    shown = runs + sorted(u for u in rates if u.startswith("command" + SEP)) + [u for u in ORDER if u in rates]
    if not shown:
        return ""
    parts = [MARK + "; ".join(_rate_text(u, rates[u]) for u in shown)]
    cap = limit(project.state, chat_run_id(project, sid))
    spent = chat_summary(project, sid)["total_usd"]
    model = _chat_model(project, sid)
    mine = [u for u in runs if model and u.split(SEP)[2] == model]
    if cap is None:
        if mine:
            parts.append("No spend limit; the next " + "; ".join(
                f"{name(u).removeprefix('a ')} ≈ {_usd(rates[u]['usd'])}" for u in mine))
        else:
            parts.append("No spend limit")
    else:
        left = max(0.0, cap - spent)
        more = [f"{int(left // rates[u]['usd'])} more ({u.split(SEP)[1]}) on {_gpu_of(u)}" for u in mine
                if rates[u]["usd"] > 0]
        parts.append(f"${left:.2f} left" + (f" ≈ {', '.join(more)} (runs of {model})" if more else
                                            f"; a run of {model}: not measured here" if model else ""))
    if edge := edge_note(project, sid):
        parts.append(edge)
    return ". ".join(parts) + "."


# ---------------------------------------------------------------------- a one-setting sweep

SETTING_FIELDS = ("epochs", "lora_rank", "learning_rate", "batch_size", "steps", "max_tokens")


def settings_of(project: Any, j: dict[str, Any]) -> dict[str, float]:
    """The numeric settings a job records in its own structured fields and ``settings`` (never read from its
    title), and for an eval of a trained version, the training job's."""
    out: dict[str, float] = {}

    def take(x: dict[str, Any]) -> None:
        for k in SETTING_FIELDS:
            if isinstance(x.get(k), (int, float)) and not isinstance(x.get(k), bool):
                out[k] = float(x[k])
        for k, v in (x.get("settings") or {}).items() if isinstance(x.get("settings"), dict) else ():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[str(k)] = float(v)

    if j.get("kind") in SCORED_KINDS and j.get("target"):
        try:
            from opentrain.evals.registry import Registry

            tid = Registry(project.state).get(str(j["target"]).removeprefix("opentrain/")).training_job_id
            if tid:
                train = project.store.get("job", tid) or next(
                    (x for x in project.store.find("job") if x.get("backend_job") == tid), None)
                if train:
                    take(train)
        except Exception:  # noqa: BLE001 - not a registered version: only the eval's own settings
            pass
    take(j)
    return out


def _record(j: dict[str, Any]) -> dict[str, Any]:
    """A scored job as the eval record ``metric`` reads: its result as the summary, and its grader."""
    r = j.get("result") if isinstance(j.get("result"), dict) else {}
    return {"summary": r, **{k: j[k] for k in ("grader", "direction", "higher_is_better", "lower_is_better")
                             if k in j}}


def edge_note(project: Any, sid: str) -> str:
    """"best is at the edge (lr 3e-4 tried; higher untested)" when the chat's last scored jobs of one kind on one
    test differ in exactly one numeric setting (from structured job settings), over at least three values, and
    the best score (by the metric's own direction, ``kernel.metric``) came from the highest or the lowest value.
    Empty otherwise, and when the direction is unknown: only what the jobs record shows it, never a guess."""
    from opentrain.kernel import metric

    jobs = [j for j in project.store.find("job", session_id=_chat(project, sid), newest_first=True)
            if j.get("kind") in SCORED_KINDS and j.get("state") == "succeeded"
            and metric.value(_record(j)) is not None]
    if len(jobs) < 3:
        return ""
    test = (jobs[0].get("kind"), jobs[0].get("dataset"), jobs[0].get("split"))
    same = [j for j in jobs if (j.get("kind"), j.get("dataset"), j.get("split")) == test][:RECENT]
    if len(same) < 3:
        return ""
    ways = {metric.higher_better(_record(j)) for j in same}
    if len(ways) != 1 or None in ways:
        return ""
    higher = ways.pop()
    sets = [settings_of(project, j) for j in same]
    keys = set.intersection(*(set(s) for s in sets))
    varying = [k for k in keys if len({s[k] for s in sets}) > 1]
    if len(varying) != 1:
        return ""
    k = varying[0]
    values = sorted({s[k] for s in sets})
    if len(values) < 3:
        return ""
    scores = [metric.value(_record(j)) for j in same]
    best = (max if higher else min)(range(len(same)), key=lambda i: scores[i])  # type: ignore[arg-type,return-value]
    v = sets[best][k]
    side = "higher" if v == values[-1] else "lower" if v == values[0] else None
    if not side:
        return ""
    return f"best is at the edge ({k} {v:g} tried; {side} untested)"


# ---------------------------------------------------------------------- the first batch

def planned_rows(project: Any, sid: str, name: str | None) -> int | None:
    """The full size, in rows, the chat's filed recipe gives the dataset ``name``, when it states one as a number
    (text such as "5-10k rows" is not read: it says nothing exact)."""
    if not name:
        return None
    try:
        meta = (project.session(_chat(project, sid)) or {}).get("metadata") or {}
    except KeyError:
        return None
    for d in ((meta.get("recipe_design") or {}).get("recipe") or {}).get("datasets") or []:
        if not isinstance(d, dict) or str(d.get("name") or "").lower() != name.lower():
            continue
        size = d.get("rows", d.get("size"))
        if isinstance(size, (int, float)) and not isinstance(size, bool):
            return int(size)
    return None


def _count(n: float) -> str:
    return f"{n / 1000:.1f}k".replace(".0k", "k") if n >= 1000 else f"{n:.0f}"


def batch_line(project: Any, j: dict[str, Any]) -> str:
    """After a data job's first batch in the chat: "4.4k rows: 3 min, $0.20 → the planned 50k ≈ 34 min, $2.30",
    when the recipe states the dataset's full size and this batch was smaller; else the rate alone. After a smoke
    run: its measured pace. Empty for anything else, and for a data job after the chat's first."""
    if j.get("state") != "succeeded":
        return ""
    if j.get("kind") in RUN_KINDS and j.get("smoke"):
        s = j.get("smoke_result") if isinstance(j.get("smoke_result"), dict) else {}
        pace = f"{s['seconds_per_step']} s/step" + (f" on {s['gpu']}" if s.get("gpu") else "") \
            if s.get("seconds_per_step") else None
        mins = _minutes(j)
        if not pace and mins is None:
            return ""
        return (f"Smoke run measured {pace or 'its pace'}{_mins(mins)}, {_usd(float(j.get('cost_usd') or 0))}: "
                "`recipe estimate` now prices the full run from it.")
    rows = _rows(j) if j.get("kind") in DATA_KINDS else None
    if not rows or rows[1] <= 0:
        return ""
    sid = j.get("session_id") or ""
    earlier = [x for x in project.store.find("job", session_id=sid)
               if x.get("id") != j.get("id") and x.get("kind") in DATA_KINDS and x.get("state") == "succeeded"
               and (x.get("time") or {}).get("created", 0) <= (j.get("time") or {}).get("created", 0)]
    if earlier:
        return ""
    n, usd, mins = rows[1], float(j.get("cost_usd") or 0.0), _minutes(j)
    r = j.get("result") or {}
    into = r.get("into") or j.get("dataset")
    head = f"{_count(n)} rows: {_mins(mins).lstrip(', ') or 'time unknown'}, {_usd(usd)}"
    full = planned_rows(project, sid, into)
    if not full or full <= n:
        return f"Measured rate: {head}."
    k = full / n
    at = f"{_mins(mins * k).lstrip(', ')}, " if mins is not None else ""
    return f"Measured rate: {head} → the planned {_count(full)} ≈ {at}{_usd(usd * k)}."


# ---------------------------------------------------------------------- the job's result

def job_lines(project: Any, j: dict[str, Any], queued: list[str] | None = None) -> list[str]:
    """The lines a finished job's result gets: its first batch's rate (``batch_line``) and, for a scored or
    training job, ``buys_line``, unless a message already queued for the chat's next turn (``queued``) carries
    one."""
    out = []
    if b := batch_line(project, j):
        out.append(b)
    sid = j.get("session_id")
    if not sid or j.get("state") != "succeeded" or j.get("smoke") or j.get("kind") not in (*RUN_KINDS, *SCORED_KINDS, "ladder"):
        return out
    if any(MARK in t for t in queued or []):
        return out
    if line := buys_line(project, sid):
        out.append(line)
    return out
