"""The graphs a person sees for a job, as the agent designed them.

The agent writes each graph (``view``): what it asks, what kind of marks, which printed fields go on x and y, what
splits the colours, what lies over what. Nothing here chooses any of that. This module checks that a graph can be
drawn (``check``), draws it onto the job's rows (``resolve``: the same points go to Live and to the picture the agent
gets), and says what the numbers show as facts (a field never printed, a line broken where its x went back). It never
joins points that do not follow each other: a line breaks where the job, the start or the direction of x changes.
"""

from __future__ import annotations

import bisect
import json
import logging
import math
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from opentrain.kernel import rows as rowlog
from opentrain.kernel.tool import ToolError, mismatch

KINDS = ("line", "area", "points", "bars", "spread", "histogram", "table")
AGGS = ("mean", "median", "sum", "min", "max", "count", "last")
VIEWS_MAX, LAYERS_MAX, SERIES_MAX, PANELS_MAX = 12, 8, 24, 12
PIECES_MAX = 300  # stretches of broken line drawn on one panel
POINTS_MAX = 3000  # drawn per graph; every row stays in the job's rows
COLOURS_MAX = 7  # series told apart by a colour of their own; later ones are grey unless the agent gives one
TABLE_MAX = 200
CATS_MAX = 60

_STR = {"type": "string"}
_NAMES = {"type": ["string", "array"], "items": _STR}
_RANGE = {"type": "array", "items": {"type": "number"}}
_LAYER: dict[str, Any] = {
    "kind": {"type": "string", "enum": [*KINDS, "none"]},
    "x": {**_STR, "description": "a printed field, number or text; or t (seconds in), n (order), start, job"},
    "y": {**_NAMES, "description": "one field or several"},
    "color_by": {**_STR, "description": "one colour per value of this field"},
    "where": {"type": "object", "description": "only rows where field = value (or one of a list)"},
    "agg": {"type": "string", "enum": list(AGGS), "description": "one value per x and colour"},
    "smooth": {"type": "boolean", "description": "the trend, with the readings faint behind it"},
    "jobs": {"type": "array", "items": _STR,
             "description": "ids of other jobs whose rows join this one's (an earlier or failed run)"},
}
SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "object", "required": ["kind"], "additionalProperties": False, "properties": {
        "title": {**_STR, "description": "the question it answers"},
        **_LAYER,
        "layers": {"type": "array", "description": "drawn over each other on the same axes; each takes from the "
                   "graph what it leaves out. axis right: its own scale",
                   "items": {"type": "object", "additionalProperties": False, "properties": {
                       **_LAYER, "label": _STR, "axis": {"type": "string", "enum": ["left", "right"]}}}},
        "split_by": {**_STR, "description": "one small graph per value, same scales"},
        "stack": {"type": "boolean"},
        "sort": {"type": "string", "enum": ["printed", "name", "value"], "description": "order of text on x"},
        "marks": {"type": "array", "description": "reference lines: {x or y, label}",
                  "items": {"type": "object", "additionalProperties": False, "properties": {
                      "x": {"type": ["number", "string"]}, "y": {"type": "number"}, "label": _STR}}},
        "x_label": _STR, "y_label": _STR, "y2_label": _STR,
        "x_range": _RANGE, "y_range": _RANGE, "x_log": {"type": "boolean"}, "y_log": {"type": "boolean"},
        "colors": {"type": "object", "description": "{value: \"#rrggbb\"}"},
        "columns": {"type": "array", "items": _STR, "description": "for a table"},
        "open": {**_STR, "description": "the field holding the path of the file a row is about, "
                 "saved under $OT_OUT: clicking the row's mark plays or shows it in Live"},
        "wide": {"type": "boolean", "description": "the full width; else graphs sit side by side when there is room"},
        "note": {**_STR, "description": "a line under it; for kind none, why there is no graph"},
    }}}
"""One graph per item. Shown to the model with ``run command`` and ``jobs charts``."""


# ------------------------------------------------------------------------------------------------ the design

def names(v: Any) -> list[str]:
    return [str(x) for x in v] if isinstance(v, list) else [str(v)] if v not in (None, "") else []


def layers_of(view: dict[str, Any]) -> list[dict[str, Any]]:
    """The graph's layers, each filled in with what it takes from the graph itself."""
    base = {k: view[k] for k in _LAYER if view.get(k) is not None}
    return [{**base, **{k: v for k, v in (layer or {}).items() if v is not None}} for layer in view.get("layers") or [{}]]


def check(views: Any, known: Any = None) -> list[dict[str, Any]]:
    """The agent's graphs, or a ToolError naming what cannot be drawn and why. A field is never refused for not
    having been printed yet: the agent is told once rows come in. ``known(job id)``: whether that job exists."""
    if isinstance(views, dict):
        views = [views]
    if not isinstance(views, list) or not views:
        raise ToolError("view: at least one graph, or [{\"kind\": \"none\", \"note\": why}] when this job has "
                        "nothing to draw")
    if len(views) > VIEWS_MAX:
        raise ToolError(f"view: at most {VIEWS_MAX} graphs on one job")
    return [_check(v, f"view[{i}]", known) for i, v in enumerate(views)]


def drawable(views: Any, known: Any = None) -> tuple[list[dict[str, Any]], list[str]]:
    """The graphs of a job about to start that can be drawn, and what is wrong with the others: how a job is drawn
    never keeps it from starting."""
    if views is None:
        return [], ["no `view` was given, so none is drawn"]
    views = [views] if isinstance(views, dict) else views
    if not isinstance(views, list):
        what = "a string" if isinstance(views, str) else f"of type {type(views).__name__}"
        return [], [f"`view` is {what}, so none is drawn: give a list of graphs, each an object with a `kind`"]
    if not views:
        return [], ["`view` holds no graph"]
    out, notes = [], []
    for i, v in enumerate(views[:VIEWS_MAX]):
        at = f"view[{i}]"
        if isinstance(v, dict) and v.get("kind") == "none" and not str(v.get("note") or "").strip():
            out.append({"kind": "none"})
            notes.append(f"{at}: kind none has no `note` saying why there is no graph")
            continue
        try:
            if wrong := mismatch(v, SCHEMA["items"], at):
                raise ToolError(wrong)
            out.append(_check(v, at, known))
        except ToolError as exc:
            notes.append(f"not drawn: {exc}")
    if len(views) > VIEWS_MAX:
        notes.append(f"only the first {VIEWS_MAX} graphs are drawn")
    return out, notes


def notes_text(notes: list[str], whose: str = "Its") -> str:
    """What the agent reads about them when the job has started."""
    return f" {whose} graphs: " + "; ".join(n.rstrip(".") for n in notes) + ". `jobs charts` with `view` draws them at any " \
        "time, also from the rows already printed." if notes else ""


def _check(view: dict[str, Any], at: str, known: Any) -> dict[str, Any]:
    view = {k: v for k, v in view.items() if v is not None}
    if view.get("kind") == "none":
        if not str(view.get("note") or "").strip():
            raise ToolError(f"{at}: kind none needs `note`, why this job has no graph")
        return view
    if len(view.get("layers") or []) > LAYERS_MAX:
        raise ToolError(f"{at}: at most {LAYERS_MAX} layers")
    layers = layers_of(view)
    kinds = {la["kind"] for la in layers}
    for alone in ("table", "histogram"):
        if alone in kinds and len(kinds) > 1:
            raise ToolError(f"{at}: a {alone} is a graph of its own, not a layer over another kind")
    for la in layers:
        kind = la["kind"]
        if kind == "none":
            raise ToolError(f"{at}: a layer cannot be kind none")
        if kind in ("line", "area", "points") and not (la.get("x") and names(la.get("y"))):
            raise ToolError(f"{at}: {kind} needs x and y, each the name of a field the script prints")
        if kind in ("spread", "histogram") and not names(la.get("y")):
            raise ToolError(f"{at}: {kind} needs y, the field whose values it spreads out")
        for other in la.get("jobs") or []:
            if known is not None and not known(other):
                raise ToolError(f"{at}: no job {other}")
    for k in ("x_range", "y_range"):
        r = view.get(k)
        if r is not None and not (len(r) == 2 and r[0] < r[1]):
            raise ToolError(f"{at}: {k} is [low, high]")
        if r is not None and view.get(k.replace("range", "log")) and r[0] <= 0:
            raise ToolError(f"{at}: {k} starts at {r[0]:g}, which has no place on a log scale")
    if view.get("stack") and (view.get("y_log") or not kinds & {"bars"}):
        raise ToolError(f"{at}: stack puts bars on top of each other, on a scale that is not log")
    for name, colour in (view.get("colors") or {}).items():
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", str(colour)):
            raise ToolError(f"{at}: colors.{name} is \"#rrggbb\"")
    return view


def fields_in(view: dict[str, Any]) -> list[str]:
    """Every field a graph reads."""
    if view.get("kind") == "none":
        return []
    got = [*names(view.get("split_by")), *names(view.get("open")), *names(view.get("columns"))]
    for la in layers_of(view):
        got += [*names(la.get("x")), *names(la.get("y")), *names(la.get("color_by")), *(la.get("where") or {})]
    return list(dict.fromkeys(got))


# ------------------------------------------------------------------------------------------------ the rows

def _joined(project: Any, job: dict[str, Any], others: list[str]) -> dict[str, tuple[str, dict[str, Any]]]:
    """The jobs a graph draws, oldest first and the job itself last, each with its own name: reruns often keep their
    title."""
    jobs = [j for o in dict.fromkeys(others) if o != job["id"] and (j := project.store.get("job", o))]
    jobs.sort(key=lambda j: (j.get("time") or {}).get("created") or 0)
    out: dict[str, tuple[str, dict[str, Any]]] = {}
    titles: dict[str, int] = {}
    for j in [*jobs, job]:
        title = str(j.get("title") or j["id"])
        titles[title] = titles.get(title, 0) + 1
        out[j["id"]] = (title if titles[title] == 1 else f"{title} ({titles[title]})", j)
    return out


def _flat(jid: str, name: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A job's rows as flat fields. The fields OpenTrain adds never replace one the script printed."""
    return [{"t": r.get("t"), "at": r.get("at"), "n": n, "start": r.get("start", 1), "job": name, **r["f"],
             "_from": (jid, r.get("start", 1))} for n, r in enumerate(rows, 1)]


_LEAD = re.compile(r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(%|[A-Za-z/]{1,8})?$")
_NO_NUMBER = {"", "nan", "inf", "+inf", "-inf", "infinity", "-infinity", "none", "null"}
"""How a script prints a number it did not have."""


def number(v: Any) -> float | None:
    """A y value as a number: the number itself, or one printed with its unit (``14.4s``, ``45%``)."""
    if isinstance(v, bool) or v is None:
        return None
    if not isinstance(v, (int, float)):
        m = _LEAD.match(str(v))
        if not m:
            return None
        v = float(m.group(1))
    return float(v) if abs(v) < 1e300 else None  # past it a sum or a margin is no number any more


def say(v: Any) -> str:
    return f"{v:.15g}" if isinstance(v, float) else rowlog.say_bool(v) if isinstance(v, bool) else str(v)


def _keep(row: dict[str, Any], where: dict[str, Any] | None) -> bool:
    for k, want in (where or {}).items():
        have = row.get(k)
        if not any(have == w or (have is not None and say(have) == say(w))
                   for w in (want if isinstance(want, list) else [want])):
            return False
    return True


def _place(row: dict[str, Any], field: str | None) -> Any:
    """Where a row stands on x, None for nowhere: a number the script did not have is no place. Without an x, every
    row stands on the one there is."""
    v = row.get(field) if field else ""
    return None if field and isinstance(v, str) and v.strip().lower() in _NO_NUMBER else v


def _split_by(view: dict[str, Any], la: dict[str, Any], rows: list[dict[str, Any]]) -> list[str]:
    """The fields a row has to have to be drawn: that of its colour, and that of its panel once any row has one."""
    part = view.get("split_by")
    return [*names(la.get("color_by")), *([part] if part and any(r.get(part) is not None for r in rows) else [])]


def _standing(view: dict[str, Any], la: dict[str, Any], rows: list[dict[str, Any]],
              own_start: bool) -> tuple[list[dict[str, Any]], list[str]]:
    """The rows a layer draws, and which runs of the work its marks are made of, where that has to be said.

    A provider that runs a job again repeats its work. So a mark that stands for many rows counts, at each place on x,
    only the latest start of a job that printed anything there. That is settled before `where` and the colours: what
    the work said of itself may have changed. A start that went on from where the last one ended has printed nothing on
    the places before it, so those stay. ``own_start``: `start` is OpenTrain's, not a field of the script."""
    x, where = la.get("x") if la["kind"] != "histogram" else None, la.get("where")
    if la["kind"] not in ("bars", "spread", "histogram") and not la.get("agg"):
        return [r for r in rows if _keep(r, where)], []
    starts: dict[str, set[int]] = {}
    for jid, start in {r["_from"] for r in rows}:
        starts.setdefault(jid, set()).add(start)
    by = (x, la.get("color_by"), view.get("split_by"))
    apart, chosen = own_start and "start" in by, own_start and "start" in (where or {})
    again = any(len(ran) > 1 for ran in starts.values()) and not apart and not chosen
    left = 0
    if again:
        spots = [None if (v := _place(r, x)) is None else (r["_from"][0], say(v)) for r in rows]
        latest = {spot: r["_from"][1] for spot, r in zip(spots, rows)}
        ys, need = names(la.get("y")), _split_by(view, la, rows)
        left = sum(latest[spot] != r["_from"][1] and _keep(r, where) and all(r.get(f) is not None for f in need)
                   and (not ys or any(number(r.get(y)) is not None for y in ys)) for spot, r in zip(spots, rows) if spot)
        rows = [r for spot, r in zip(spots, rows) if not spot or latest[spot] == r["_from"][1]]
    rows = [r for r in rows if _keep(r, where)] if where else rows
    drawn: dict[str, set[int]] = {}
    for jid, start in dict.fromkeys(r["_from"] for r in rows):
        drawn.setdefault(jid, set()).add(start)
    said = []
    ran = ", ".join(map(str, sorted(set().union(*starts.values()))))
    if left:
        said.append((f"each `{x}` is of the latest start that printed it" if x else "the latest start only") + ": "
                    + (f"{left} rows of earlier starts are" if left > 1 else "1 row of an earlier start is") + " not counted"
                    + (f" (`where: {{\"start\": [{ran}]}}` counts {'them' if left > 1 else 'it'} too)" if own_start else ""))
    elif again and any(min(had) < max(starts[jid]) for jid, had in drawn.items()):
        said.append(f"each `{x}` is of the latest start that printed it (starts {ran}); none is left out")
    if len(drawn) > 1 and "job" not in by:
        called = {r["_from"][0]: r["job"] for r in rows}
        said.append("rows of " + " and ".join(called.values()) + " are counted together")
    if chosen and not apart:
        said += [f"starts {', '.join(map(str, sorted(had)))} are counted together" for had in drawn.values() if len(had) > 1]
    return rows, said


# ------------------------------------------------------------------------------------------------ drawing them

def smoothed(ys: list[float]) -> list[float]:
    """An exponential moving average over about a 25th of the readings, corrected for its start."""
    a = 2 / (max(5, round(len(ys) / 25)) + 1)
    m = w = 0.0
    out = []
    for y in ys:
        m, w = (1 - a) * m + a * y, (1 - a) * w + a
        out.append(m / w)
    return out


_AGG: dict[str, Any] = {
    "mean": lambda ys: sum(ys) / len(ys), "median": lambda ys: _q(sorted(ys), 0.5), "sum": sum, "min": min, "max": max,
    "count": lambda ys: float(len(ys)), "last": lambda ys: ys[-1]}


def _q(s: list[float], q: float) -> float:
    i = (len(s) - 1) * q
    lo = int(i)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (i - lo)


def _thin(pts: list[list[Any]], most: int) -> list[list[Any]]:
    """At most ``most`` points of one stretch: its ends, and the lowest and highest of each even slice between, so a
    spike is never thinned away."""
    if len(pts) <= most or most < 4:
        return pts if len(pts) <= most else [pts[0], pts[-1]]
    slices, inner = (most - 2) // 2, pts[1:-1]
    out = [pts[0]]
    for i in range(slices):
        part = inner[i * len(inner) // slices:(i + 1) * len(inner) // slices]
        if part:
            ends = {id(p): p for p in (min(part, key=lambda p: p[1]), max(part, key=lambda p: p[1]))}
            out += sorted(ends.values(), key=lambda p: p[0])
    return [*out, pts[-1]]


def ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Round values from at or below ``lo`` to at or above ``hi``."""
    raw = (hi - lo or abs(hi) or 1) / max(1, n)
    mag = 10 ** math.floor(math.log10(raw))
    f = raw / mag
    step = (1 if f < 1.5 else 2 if f < 3 else 5 if f < 7 else 10) * mag
    first, last = math.floor(lo / step + 1e-9), math.ceil(hi / step - 1e-9)
    places = max(0, 2 - math.floor(math.log10(step)))
    return [round(i * step, places) for i in range(first, max(last, first + 1) + 1)]


class _Panel:
    """One graph (or one panel of a split graph) worked out from the rows."""

    def __init__(self, view: dict[str, Any], x: Any, own_start: bool):
        self.view, self.x, self.own_start = view, x, own_start  # x: {text: place} when x is text, else None
        self.facts: list[str] = []
        self.series: list[dict[str, Any]] = []
        self.used: dict[int, dict[str, Any]] = {}
        self.coloured: set[str] = set()  # the names in `colors` a series goes by

    def place(self, row: dict[str, Any], field: str | None) -> float | None:
        if self.x is None:
            return number(row.get(field))
        return self.x.get(say(row[field]) if field and row.get(field) is not None else "" if not field else None)

    def ref(self, row: dict[str, Any]) -> int:
        self.used[id(row)] = row
        return id(row)

    def add(self, li: int, la: dict[str, Any], rows: list[dict[str, Any]]) -> None:
        ys: list[str | None] = [*names(la.get("y"))] or [None]
        groups: dict[str, list[dict[str, Any]]] = {}
        by = la.get("color_by")
        for r in rows:
            if by and r.get(by) is None:
                continue
            groups.setdefault(say(r[by]) if by else "", []).append(r)
        for y in ys:
            for g, got in groups.items():
                label = la.get("label") or ""
                said = f"start {g}" if by == "start" and self.own_start else g
                name = " · ".join(x for x in (label, said, (y or "count") if len(ys) > 1 or not (g or label) else "") if x)
                given = self.view.get("colors") or {}
                hue = next((given[k] for k in (name, g, label, y) if k in given), None)
                self.coloured |= {k for k in (name, g, label, y) if k in given}
                s = {"name": name, "group": (g if len(ys) == 1 else "") or name, "kind": la["kind"], "hue": hue,
                     "layer": li, "y": y or "count", "axis": la.get("axis") or "left"}
                getattr(self, "_" + ("line" if la["kind"] in ("line", "area", "points") else la["kind"]))(s, la, y, got)

    def _pairs(self, la: dict[str, Any], y: str | None, rows: list[dict[str, Any]]) -> list[tuple[float, float, dict]]:
        out = []
        for r in rows:
            x = self.place(r, la.get("x"))
            v = 1.0 if y is None else number(r.get(y))
            if x is not None and v is not None:
                out.append((x, v, r))
        return out

    def _line(self, s: dict[str, Any], la: dict[str, Any], y: str | None, rows: list[dict[str, Any]]) -> None:
        got = self._pairs(la, y, rows)
        if not got:
            return
        segs: list[list[list[Any]]] = []
        if la.get("agg"):
            at: dict[float, list[float]] = {}
            for x, v, _ in got:
                at.setdefault(x, []).append(v)
            segs = [[[x, _AGG[la["agg"]](vs)] for x, vs in sorted(at.items())]]
        elif la["kind"] == "points":
            segs = [[[x, v, self.ref(r)] for x, v, r in got]]
        else:
            back = 0
            last: tuple[Any, float] | None = None
            for x, v, r in got:
                if last is None or last[0] != r["_from"] or x < last[1]:
                    back += last is not None and last[0] == r["_from"]
                    segs.append([])
                segs[-1].append([x, v, self.ref(r)])
                last = (r["_from"], x)
            if back:
                self.facts.append(f"`{la['x']}` went back {back} time{'s' if back > 1 else ''} along the line "
                                  f"\"{s['name']}\": it is broken there")
        s["n"] = len(got)
        s["last"] = segs[-1][-1][1]
        if la.get("smooth") and la["kind"] != "points":
            s["raw"] = segs
            segs = [[[p[0], v, *p[2:]] for p, v in zip(seg, smoothed([p[1] for p in seg]))] for seg in segs]
        self.series.append({**s, "segs": segs})

    def _bars(self, s: dict[str, Any], la: dict[str, Any], y: str | None, rows: list[dict[str, Any]]) -> None:
        at: dict[float, list[float]] = {}
        refs: dict[float, dict] = {}
        for x, v, r in self._pairs(la, y, rows):
            at.setdefault(x, []).append(v)
            refs[x] = r
        if not at:
            return
        how = la.get("agg") or ("count" if y is None else "mean")
        most = max(len(v) for v in at.values())
        if not la.get("agg") and y is not None and most > 1:
            self.facts.append(f"\"{s['name']}\": a bar is the mean of up to {most} rows (no agg was given)")
        s["n"] = sum(len(v) for v in at.values())
        self.series.append({**s, "bars": [[x, _AGG[how](vs), len(vs), *([self.ref(refs[x])] if len(vs) == 1 else [])]
                                          for x, vs in sorted(at.items())]})

    def _spread(self, s: dict[str, Any], la: dict[str, Any], y: str, rows: list[dict[str, Any]]) -> None:
        at: dict[float, list[tuple[float, dict]]] = {}
        for x, v, r in self._pairs(la, y, rows):
            at.setdefault(x, []).append((v, r))
        if not at:
            return
        boxes = []
        for x, got in sorted(at.items()):
            vs = sorted(v for v, _ in got)
            boxes.append({"x": x, "n": len(vs), "lo": vs[0], "q1": _q(vs, 0.25), "mid": _q(vs, 0.5),
                          "q3": _q(vs, 0.75), "hi": vs[-1], "pts": [[v, self.ref(r)] for v, r in got]})
        self.series.append({**s, "n": sum(b["n"] for b in boxes), "boxes": boxes})

    def _histogram(self, s: dict[str, Any], la: dict[str, Any], y: str, rows: list[dict[str, Any]]) -> None:
        vs = [v for r in rows if (v := number(r.get(y))) is not None]
        if vs:
            self.series.append({**s, "n": len(vs), "values": vs})

    def finish(self, bins: list[float] | None) -> list[dict[str, Any]]:
        meant: dict[str, set[str]] = {}
        for s in self.series:
            meant.setdefault(s["name"], set()).add(s["y"])
        for s in self.series:
            y = s.pop("y")
            if len(meant[s["name"]]) > 1:  # two layers split by the same field: say which number each one is
                s["name"] += f" · {y}"
        for s in self.series:
            if bins and "values" in s:
                counts = [0] * (len(bins) - 1)
                for y in s.pop("values"):
                    counts[min(len(counts) - 1, max(0, bisect.bisect_right(bins, y) - 1))] += 1
                s["bins"] = [[bins[i], bins[i + 1], c] for i, c in enumerate(counts)]
        if len(self.series) > SERIES_MAX:
            self.facts.append(f"{SERIES_MAX} of its {len(self.series)} series are drawn")
            self.series = self.series[:SERIES_MAX]
        boxes = [b for s in self.series for b in s.get("boxes") or []]
        for b in boxes:  # its box and whiskers are of every row; the dots over them of an even part
            b["pts"] = b["pts"][::max(1, math.ceil(len(b["pts"]) / max(1, min(150, POINTS_MAX // len(boxes)))))]
        lines = [s for s in self.series if "segs" in s]
        pieces = sum(len(s["segs"]) for s in lines)
        if pieces > PIECES_MAX:
            self.facts.append(f"the lines are broken into {pieces} pieces; {PIECES_MAX} are drawn")
            every = pieces / PIECES_MAX
            for s in lines:
                spots = sorted({int(i * every) for i in range(math.ceil(len(s["segs"]) / every))})
                for k in ("segs", "raw"):
                    if k in s:
                        s[k] = [s[k][i] for i in spots]
        room = max(4, POINTS_MAX // max(1, sum(len(s["segs"]) for s in lines)))
        for s in lines:
            had = sum(map(len, s["segs"]))
            for k in ("segs", "raw"):
                if k in s:
                    s[k] = [_thin(seg, room) for seg in s[k]]
            if s["kind"] == "points" and (left := sum(map(len, s["segs"]))) < had:
                self.facts.append(f"\"{s['name']}\": {left} of {had} points are drawn, the highest and lowest kept")
        return self.series


def _text_x(view: dict[str, Any], layers: list[dict[str, Any]], sources: list[list[dict[str, Any]]],
            facts: list[str]) -> list[str] | None:
    """The places of a text x, in order; None when x is a scale of numbers. Bars and spreads stand on places
    whatever their x is; lines and points only when one of its values is text (a number the script did not have,
    ``nan``, is no text: that row has no place)."""
    vals = [v for la, rows in zip(layers, sources) for r in rows if (v := _place(r, la.get("x"))) is not None]
    placed = any(la["kind"] in ("bars", "spread") for la in layers)
    text = [v for v in vals if isinstance(v, str)]
    numeric = not text
    if not vals or (numeric and not placed):
        return None
    if text and not placed and len(text) < len(vals):
        facts.append(f"`{layers[0].get('x')}` is text on {len(text)} of {len(vals)} rows (\"{text[0][:40]}\"), so its "
                     "values stand side by side and not on a scale")
    cats = list(dict.fromkeys(say(v) for v in (sorted(vals) if numeric else vals)))
    if view.get("sort") == "name":
        cats.sort()
    elif view.get("sort") == "value":
        how = layers[0].get("agg") or ("count" if not names(layers[0].get("y")) else
                                       "median" if layers[0]["kind"] == "spread" else "mean")
        y, need = names(layers[0].get("y")), _split_by(view, layers[0], sources[0])
        tall: dict[str, dict[tuple[str, ...], list[float]]] = {}  # by place, then by colour and panel
        for r in sources[0]:
            v, at = _place(r, layers[0].get("x")), number(r.get(y[0])) if y else 1.0
            if v is not None and at is not None and all(r.get(f) is not None for f in need):
                tall.setdefault(say(v), {}).setdefault(tuple(say(r[f]) for f in need), []).append(at)

        def height(c: str) -> float:
            by = tall.get(c) or {}
            if view.get("stack"):
                return sum(_AGG[how](vs) for vs in by.values())
            return _AGG[how]([v for vs in by.values() for v in vs]) if by else -math.inf

        cats.sort(key=lambda c: -height(c))
    if len(cats) > CATS_MAX:
        newest = numeric and view.get("sort") is None  # a count that goes on: its newest end is what is watched
        facts.append(f"x has {len(cats)} different values; the {'last' if newest else 'first'} {CATS_MAX} are drawn")
        cats = cats[-CATS_MAX:] if newest else cats[:CATS_MAX]
    return cats


def _field_facts(view: dict[str, Any], rows: list[dict[str, Any]], printed: list[str]) -> list[str]:
    out = []
    drawn = {y for la in layers_of(view) if la["kind"] != "table" for y in names(la.get("y"))}
    for f in fields_in(view):
        have = [r[f] for r in rows if r.get(f) is not None]
        if not have and f == "total" and "step" in printed:  # ``_Progress.line`` takes it off
            out.append("`total` beside `step` says where the steps end, so it is not kept as a value: print it under "
                       "another name to graph it")
            continue
        if not have:
            out.append(f"`{f}` was never printed (printed: {', '.join(printed) or 'nothing'})")
            continue
        if len(have) < len(rows):
            out.append(f"`{f}` is on {len(have)} of {len(rows)} rows")
        if f in drawn:
            nums = [n for v in have if (n := number(v)) is not None]
            if len(nums) < len(have):
                bad = next(v for v in have if number(v) is None)
                out.append(f"`{f}` is not a number on {len(have) - len(nums)} of {len(have)} rows (\"{str(bad)[:40]}\")")
            units = {m.group(2) or "" for v in have if isinstance(v, str) and (m := _LEAD.match(v))}
            if len(units | {"" for v in have if not isinstance(v, str)}) > 1:
                out.append(f"`{f}` is printed in different units ({', '.join(sorted(u or 'none' for u in units))}): "
                           "its numbers are drawn as printed, not converted")
            if len(nums) > 1 and len(set(nums)) == 1:
                out.append(f"all {len(nums)} values of `{f}` are {nums[0]:g}")
    return out


def _range(view: dict[str, Any], panels: list[dict[str, Any]], axis: str) -> list[float] | None:
    """What the y axis spans, the same on every panel: all that is drawn, from zero for bars and areas."""
    vals: list[float] = []
    zero = False
    for p in panels:
        tops: dict[tuple[float, bool], float] = {}
        for s in p["series"]:
            if s["axis"] != axis:
                continue
            zero = zero or s["kind"] in ("bars", "area", "histogram")
            vals += [q[1] for k in ("segs", "raw") for seg in s.get(k) or [] for q in seg]
            vals += [v for b in s.get("boxes") or [] for v in (b["lo"], b["q1"], b["mid"], b["q3"], b["hi"],
                                                              *(q[0] for q in b["pts"]))]
            for x, v in [(b[0], b[1]) for b in s.get("bars") or []] + [(b[0], b[2]) for b in s.get("bins") or []]:
                tops[(x, v < 0)] = tops.get((x, v < 0), 0.0) + v if view.get("stack") else v
                vals.append(tops[(x, v < 0)])
    if axis == "left":
        vals += [m["y"] for m in view.get("marks") or [] if m.get("y") is not None]
        if r := view.get("y_range"):
            return [float(r[0]), float(r[1])]
    if not vals:
        return None
    lo, hi = min(vals), max(vals)
    if view.get("y_log") and axis == "left":
        vals = [v for v in vals if v > 0]
        if not vals:
            return None
        lo, hi = min(vals), max(vals)
        if zero or lo == hi:  # a bar stands on the power of ten below the lowest
            lo = 10 ** (math.ceil(math.log10(lo)) - 1)
        return [lo, hi]
    if zero:
        lo, hi = min(0.0, lo), max(0.0, hi)
    pad = (hi - lo or abs(hi) or 1) * 0.06
    return [lo if zero and lo == 0 else lo - pad, hi if zero and hi == 0 else hi + pad]


def _file(view: dict[str, Any], row: dict[str, Any]) -> list[str] | None:
    """The file a row is about: the job that made it and its path as printed."""
    said = row.get(view["open"]) if view.get("open") else None
    return [row["_from"][0], said] if isinstance(said, str) and said else None


KEPT_MAX = 64
_KEPT: OrderedDict[Any, Any] = OrderedDict()
"""The latest graphs drawn, each [its lock, the rows it was drawn from, the graph, when, how long it took]; the least
lately seen goes first."""
SPARE = 4
"""A running job's graph is drawn again at most once per this many times its last drawing took: at most a fifth of
the time goes to drawing a big job that keeps printing. One that ended is drawn on its last rows at once."""
_KEPT_LOCK = threading.Lock()


def draw(project: Any, job: dict[str, Any], view: dict[str, Any], flats: dict[Any, Any] | None = None) -> dict[str, Any]:
    """One graph on the rows there are now: its panels, axes, the rows its marks stand for, and its facts. Every viewer
    of a job asks every few seconds: it is drawn once for all of them, and again when a row has come. ``flats``: the
    rows other graphs of the same look have made ready."""
    head = {k: view[k] for k in ("title", "note", "wide", "open", "stack") if view.get(k) is not None}
    if view.get("kind") == "none":
        return {**head, "kind": "none", "panels": [], "facts": []}
    joined = _joined(project, job, [o for la in layers_of(view) for o in la.get("jobs") or []])
    folder, flats = Path(project.state) / "jobs", {} if flats is None else flats
    key = (str(folder), job["id"], json.dumps(view, sort_keys=True, default=str))
    with _KEPT_LOCK:
        kept = _KEPT[key] = _KEPT.pop(key, None) or [threading.Lock(), None, None, 0.0, 0.0]
        while len(_KEPT) > KEPT_MAX:
            _KEPT.popitem(last=False)
    with kept[0]:
        jobs = [(jid, name, rowlog.of_job(folder, j)) for jid, (name, j) in joined.items()]
        of = [(jid, name, len(rows), rows[-1:]) for jid, name, rows in jobs]
        ended = job.get("state") in ("succeeded", "failed", "cancelled")
        if kept[1] != of and (kept[2] is None or ended or time.time() - kept[3] >= SPARE * kept[4]):
            began = time.time()
            for jid, name, rows in jobs:
                if (jid, name, len(rows)) not in flats:
                    flats[jid, name, len(rows)] = _flat(jid, name, rows)
            printed = list(dict.fromkeys(k for r in jobs[-1][2] for k in r["f"]))
            kept[1:3] = of, _drawing(view, {jid: flats[jid, name, len(rows)] for jid, name, rows in jobs}, printed)
            kept[3:] = time.time(), time.time() - began
        got = dict(kept[2])
    if (file := got.pop("file")) is not None:
        from opentrain.kernel.job_files import trouble

        if why := trouble(project, job, file):
            got["facts"] = [*got["facts"], f"`{view['open']}` cannot be opened from Live: {why}"]
    return {**head, **got}


def _drawing(view: dict[str, Any], jobs: dict[str, list[dict[str, Any]]], printed: list[str]) -> dict[str, Any]:
    """``jobs``: the flat rows of each, the job itself last; ``printed``: the fields it printed."""
    layers, own = layers_of(view), next(reversed(jobs))
    own_start = "start" not in printed  # else `start` is a number of the script's own
    per_layer = [[r for jid, rows in jobs.items() if jid == own or jid in (la.get("jobs") or []) for r in rows]
                 for la in layers]
    wheres = [la.get("where") or {} for la in layers]
    for la in layers:  # two layers of the same number on different rows: each is named by its rows
        if not la.get("label") and la.get("where") and any(w != la["where"] for w in wheres):
            la["label"] = ", ".join(f"{k} {'/'.join(say(x) for x in (v if isinstance(v, list) else [v]))}"
                                    for k, v in la["where"].items())
    standing = [_standing(view, la, rows, own_start) for la, rows in zip(layers, per_layer)]
    sources = [rows for rows, _ in standing]
    made_of = list(dict.fromkeys(m for _, said in standing for m in said))
    everything = max(per_layer, key=len)
    facts = _field_facts(view, everything, printed) if everything else ["no row has been printed yet"]
    for la, rows, got in zip(layers, per_layer, sources):
        if everything and la.get("where") and not got and not any(_keep(r, la["where"]) for r in rows):
            facts.append("no row matches where " + ", ".join(f"{k}={v}" for k, v in la["where"].items()))
    facts += made_of
    head = {"file": next((f[1] for r in reversed(jobs[own]) if (f := _file(view, r))), None) if view.get("open") else None,
            **({"made_of": "; ".join(made_of)} if made_of else {})}
    if layers[0]["kind"] == "table":
        cols = names(view.get("columns")) or list(dict.fromkeys(k for r in sources[0] for k in r
                                                                 if k in printed))
        shown = sources[0][-TABLE_MAX:]
        if len(shown) < len(sources[0]):
            facts.append(f"the newest {TABLE_MAX} of {len(sources[0])} rows are shown")
        return {**head, "kind": "table", "columns": cols, "facts": facts, "panels": [],
                "cells": [[r.get(c) for c in cols] for r in shown], "n": len(sources[0]),
                **({"files": [_file(view, r) for r in shown]} if view.get("open") else {})}
    cats = None if layers[0]["kind"] == "histogram" else _text_x(view, layers, sources, facts)
    places = {c: float(i) for i, c in enumerate(cats)} if cats is not None else None
    by = view.get("split_by")
    parts: list[str | None] = [None]
    if by:
        parts = list(dict.fromkeys(say(r[by]) for rows in sources for r in rows if r.get(by) is not None)) or [None]
        if len(parts) > PANELS_MAX:
            facts.append(f"{PANELS_MAX} of the {len(parts)} values of `{by}` have a panel")
            parts = parts[:PANELS_MAX]
    made = []
    for part in parts:
        p = _Panel(view, places, own_start)
        for li, (la, rows) in enumerate(zip(layers, sources)):
            p.add(li, la, [r for r in rows if part is None or (r.get(by) is not None and say(r[by]) == part)])
        made.append((part, p))
    values = [v for _, p in made for s in p.series for v in s.get("values") or []]
    bins = None
    if values:
        lo, hi = min(values), max(values)
        bins = ticks(lo, hi if hi > lo else lo + (abs(lo) or 1), 20)
    panels = []
    used: dict[int, dict[str, Any]] = {}
    for part, p in made:
        title = f"start {part}" if part and by == "start" and own_start else part or ""
        panels.append({"title": title, "series": p.finish(bins)})
        facts += [f"{title}: {f}" if part else f for f in p.facts]
        used.update(p.used)
    if unused := [k for k in view.get("colors") or {} if not any(k in p.coloured for _, p in made)]:
        facts.append(f"colors: no series is called {', '.join(unused)} (series: "
                     + ", ".join(list(dict.fromkeys(s["name"] for p in panels for s in p["series"]))[:8]) + ")")
    order = {k: i for i, k in enumerate(dict.fromkeys(s["group"] for p in panels for s in p["series"]))}
    refs: dict[int, int] = {}
    kept: list[dict[str, Any]] = []

    def ref(key: int) -> int:
        if key not in refs:
            refs[key] = len(kept)
            kept.append({**{k: v[:160] if isinstance(v, str) else v for k, v in list(used[key].items())[:24]
                            if not k.startswith("_") and k != "at"},
                         **({"_file": f} if (f := _file(view, used[key])) else {})})
        return refs[key]

    grey = False
    for p in panels:
        for s in p["series"]:
            s["color"] = order[s.pop("group")]
            grey |= s["color"] >= COLOURS_MAX and not s["hue"]
            s["segs"] = [[[*q[:2], *([ref(q[2])] if len(q) > 2 else [])] for q in seg] for seg in s["segs"]] \
                if "segs" in s else None
            s["raw"] = [[q[:2] for q in seg] for seg in s["raw"]] if "raw" in s else None
            if "bars" in s:
                s["bars"] = [[*b[:3], *([ref(b[3])] if len(b) > 3 else [])] for b in s["bars"]]
            for box in s.get("boxes") or []:
                box["pts"] = [[v, ref(k)] for v, k in box["pts"]]
        p["series"] = [{k: v for k, v in s.items() if v is not None} for s in p["series"]]
    if view.get("open") and any(p["series"] for p in panels) and not any("_file" in r for r in kept):
        facts.append("no mark here stands for one row with a file, so clicking opens nothing")
    if grey:
        facts.append(f"the series after the first {COLOURS_MAX} are all grey: colors or split_by tells them apart")
    drawn = [s for p in panels for s in p["series"]]
    points = [q for s in drawn for seg in s.get("segs") or [] for q in seg]
    x_log = bool(view.get("x_log")) and cats is None and not bins
    xs = [q[0] for q in points if q[0] > 0 or not x_log]
    if view.get("y_log") and any(v <= 0 for v in [*(q[1] for q in points), *(b[1] for s in drawn for b in s.get("bars") or []),
                                                  *(b["lo"] for s in drawn for b in s.get("boxes") or [])]):
        facts.append("values at or below 0 have no place on a log scale and are left out")
    if x_log and len(xs) < len(points):
        facts.append(f"`{layers[0]['x']}` at or below 0 has no place on a log scale: {len(points) - len(xs)} points "
                     "are left out")
    span = [bins[0], bins[-1]] if bins else [min(xs), max(xs)] if xs else None
    fx, fy = names(layers[0].get("x")), names(layers[0].get("y"))
    left = list(dict.fromkeys(y for la in layers if la.get("axis") != "right" for y in names(la.get("y"))))
    right = list(dict.fromkeys(y for la in layers if la.get("axis") == "right" for y in names(la.get("y"))))
    x = {"label": view.get("x_label") or (", ".join(fy) if bins else fx[0] if fx else ""),
         "cats": cats, "range": view.get("x_range") or span, "log": x_log}
    y_ax = {"label": view.get("y_label") or ("rows" if bins or not left else ", ".join(left)),
            "range": _range(view, panels, "left"), "log": bool(view.get("y_log"))}
    y2 = {"label": view.get("y2_label") or ", ".join(right), "range": _range(view, panels, "right"), "log": False}
    marks = []
    for m in view.get("marks") or []:  # a mark's x is a place on this x axis or it is left out, its y line kept
        mark = {k: v for k, v in m.items() if k != "x"}
        if m.get("x") is not None:
            at = places.get(say(m["x"])) if places is not None else number(m["x"])
            if at is None:
                facts.append(f"the mark at x {json.dumps(m['x'])} is not a place on this x axis: its x line is left out")
            else:
                mark["x"] = at
        if "x" in mark or mark.get("y") is not None:
            marks.append(mark)
    return {**head, "kind": "graph", "panels": panels, "x": x, "y": y_ax, "y2": y2 if y2["range"] else None,
            "marks": marks, "rows": kept, "facts": list(dict.fromkeys(facts)), "n": len(everything)}


def resolve(project: Any, job: dict[str, Any], views: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Every graph of the job, drawn on its rows as they are now."""
    rows = rowlog.of_job(Path(project.state) / "jobs", job)
    out: list[dict[str, Any]] = []
    flats: dict[Any, Any] = {}
    for v in views if views is not None else job.get("views") or []:
        try:
            out.append(draw(project, job, v, flats))
        except Exception as exc:  # noqa: BLE001 - one graph that cannot be worked out never takes the others along
            logging.getLogger("opentrain").warning("could not work out a graph of %s", job["id"], exc_info=True)
            said = f"this graph could not be worked out from its rows ({type(exc).__name__}: {str(exc)[:160]})"
            axis = {"label": "", "range": None, "log": False}
            out.append({"title": v.get("title"), "note": said[0].upper() + said[1:], "kind": "graph", "facts": [said],
                        "panels": [{"title": "", "series": []}], "x": {**axis, "cats": None}, "y": axis, "y2": None,
                        "marks": [], "rows": [], "n": len(rows)})
    return {"rows": len(rows), "start": rows[-1].get("start", 1) if rows else 1, "graphs": out}


def fields(project: Any, job: dict[str, Any]) -> dict[str, str]:
    """Each field the job printed, in a few words: how many rows have it, and its values or its range."""
    rows = [r["f"] for r in rowlog.of_job(Path(project.state) / "jobs", job)]
    out: dict[str, str] = {}
    for f in dict.fromkeys(k for r in rows for k in r):
        have = [r[f] for r in rows if r.get(f) is not None]
        if all(isinstance(v, (int, float)) for v in have):
            what = f"{min(have):g} to {max(have):g}, latest {have[-1]:g}"
        else:
            vals = list(dict.fromkeys(say(v)[:60] for v in have))
            what = ", ".join(vals[:6]) + (f" and {len(vals) - 6} more" if len(vals) > 6 else "")
        out[f] = f"{len(have)} rows: {what}"
    return out


# ------------------------------------------------------------------------------------------------ the agent's look

def picture(project: Any, job: dict[str, Any], seen: dict[str, Any]) -> Path | None:
    """The job's graphs as one PNG, from the same points Live draws."""
    from opentrain.kernel.view_png import png

    data = png(seen["graphs"])
    if data is None:
        return None
    p = Path(project.state) / "jobs" / f"{job['id']}.view.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def facts_text(seen: dict[str, Any]) -> str:
    """What each graph shows, one line a graph: how much is drawn, and the facts about it."""
    out = []
    for i, g in enumerate(seen["graphs"], 1):
        if g["kind"] == "none":
            continue
        n = sum(s["n"] for p in g["panels"] for s in p["series"]) if g["kind"] == "graph" else g["n"]
        k = len({s["name"] for p in g["panels"] for s in p["series"]})
        drawn = f"{n} values in {k} series" if g["kind"] == "graph" else f"{n} rows"
        out.append(f"- {i}. \"{g.get('title') or 'untitled'}\": {drawn}" + "".join(f"; {f}" for f in g["facts"]))
    return "\n".join(out)


def _files_missing(project: Any, job: dict[str, Any]) -> str:
    """What a click on the newest row's file would say, when that is no file; asked of the Modal volume too."""
    from opentrain.kernel.job_files import trouble

    rows = rowlog.of_job(Path(project.state) / "jobs", job)
    out = []
    for f in dict.fromkeys(v["open"] for v in job.get("views") or [] if v.get("open")):
        said = next((r["f"][f] for r in reversed(rows) if isinstance(r["f"].get(f), str)), None)
        if said and (why := trouble(project, job, said, ask=True)):
            out.append(f"\n- `{f}`: {why}")
    return "".join(out)


def look(project: Any, job: dict[str, Any], why: str) -> str | None:
    """The news that shows the agent its own graphs: where the picture is, the facts, and that it can redraw them."""
    if not any(v.get("kind") != "none" for v in job.get("views") or []):
        return None
    seen = resolve(project, job)
    path = picture(project, job, seen)
    head = f"{why} {seen['rows']} rows so far" + (f", in {seen['start']} starts" if seen["start"] > 1 else "") + "."
    return (head + (f" The graphs as the person sees them: {path} (open it with `read`)." if path else "") + "\n"
            + facts_text(seen) + _files_missing(project, job) + "\njobs charts redraws them from the rows already printed.")


FIRST_ROWS, FIRST_S, SLOW_S, SILENT_S = 5, 20.0, 120.0, 600.0
"""When a running job's graphs are first shown to the agent: 5 rows and 20 s after the first row, or 2 minutes after
it when rows are slow; and once if 10 minutes of work printed no row at all."""


class Looks:
    """Shows the agent its graphs once the first rows of each start are in, so a wrong one is fixed while the job
    runs. Never raises into the job."""

    def __init__(self, job: Any, log: rowlog.Log):
        self.job, self.log = job, log
        self.first: tuple[int, float] | None = None
        self.began = time.time()
        self.done: set[int] | None = None

    def tick(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        if self.log.count and (self.first is None or self.first[0] != self.log.start):
            self.first = (self.log.start, now)
        try:
            self._tick(now)
        except Exception:  # noqa: BLE001 - the agent sees its graph at the job's end either way
            logging.getLogger("opentrain").warning("could not show job %s's graphs", self.job.job_id, exc_info=True)

    def _tick(self, now: float) -> None:
        start = self.log.start if self.log.count else 0
        if self.done is not None and start in self.done:
            return
        if start:
            age = now - (self.first or (0, now))[1]
            due = (self.log.in_start >= FIRST_ROWS and age >= FIRST_S) or age >= SLOW_S
        else:
            due = now - self.began >= SILENT_S
        if not due:
            return
        rec = self.job.jobs.store.get("job", self.job.job_id) or {}
        if self.done is None:
            self.done = set(rec.get("view_looks") or [])
            if start in self.done:
                return
        if not start and rec.get("entry") and now - float(rec.get("work_began") or now) < SILENT_S:
            return  # on Modal the image build is not the work
        self.done.add(start)
        self.job.note(view_looks=sorted(self.done))
        why = ("No OPENTRAIN_METRIC line has come from this running job yet, so its graphs are empty." if not start
               else "First rows of this running job." if start == 1
               else f"First rows after the provider ran this job again (start {start}).")
        if text := look(self.job.jobs.project, rec, why):
            self.job.jobs.report(self.job.job_id, text)
