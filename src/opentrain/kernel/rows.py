"""Everything a job reports, whole and in order: one row per ``OPENTRAIN_METRIC`` line it prints (every field, the
text ones and the file paths too) and one per reading of the built-in trainer.

A row is ``{"t", "at", "start", "f"}``: seconds since the job started, the clock, which start of the work printed it
(1, then 2 after the provider ran it again), and the fields. Rows go to ``jobs/<job id>.rows.jsonl`` beside the job's
log and are never dropped or thinned: what is thinned is only what a graph draws (``kernel.views``).
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any

_FIELD = re.compile(r"""([A-Za-z_][\w./-]{0,60})=("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[^\s]+)""")
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")
TEXT_MAX = 500
FIELDS_MAX = 60


def value_of(raw: str) -> float | int | str:
    """A field's value as printed: a number when the whole of it is one, else its text."""
    if raw[:1] in "\"'" and raw[-1:] == raw[:1] and len(raw) > 1:
        return re.sub(r"\\(.)", r"\1", raw[1:-1])[:TEXT_MAX]
    raw = raw.rstrip(",;")
    if not _NUMBER.match(raw):
        return raw[:TEXT_MAX]
    v = float(raw)
    if not math.isfinite(v):
        return raw[:TEXT_MAX]
    return int(raw) if re.fullmatch(r"[-+]?\d{1,15}", raw) else v


def fields_of(text: str) -> dict[str, float | int | str]:
    """The fields of what follows ``OPENTRAIN_METRIC`` on a line: ``name=value`` pairs (quotes hold spaces), or one
    flat JSON object."""
    text = text.strip()
    if text.startswith("{"):
        try:
            d = json.loads(text)
        except ValueError:
            d = None
        if isinstance(d, dict):
            return dict([(str(k)[:60], v if isinstance(v, (int, float)) and not isinstance(v, bool)
                          and math.isfinite(v) else str(v)[:TEXT_MAX]) for k, v in d.items()
                         if isinstance(v, (str, int, float, bool))][:FIELDS_MAX])
    return dict([(k, value_of(v)) for k, v in _FIELD.findall(text)][:FIELDS_MAX])


def path_of(folder: Path, job_id: str) -> Path:
    return folder / f"{job_id}.rows.jsonl"


def append(folder: Path, job_id: str, fields: dict[str, Any], *, began: float | None = None, start: int = 1,
           at: float | None = None) -> None:
    """Keep one row. A later reader never sees half of it: one write, one line."""
    if not fields:
        return
    at = time.time() if at is None else at
    row = {"t": round(at - began, 2) if began else 0.0, "at": round(at, 2), "start": start, "f": fields}
    folder.mkdir(parents=True, exist_ok=True)
    with open(path_of(folder, job_id), "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


_CACHE: dict[str, tuple[int, list[dict[str, Any]]]] = {}
_CACHED = 8
_LOCK = threading.Lock()


def read(folder: Path, job_id: str) -> list[dict[str, Any]]:
    """A job's rows, oldest first, without credentials. Only what was added since the last read is read again."""
    from opentrain.kernel.jobs import hidden

    p = path_of(folder, job_id)
    key = str(p)
    with _LOCK:
        pos, rows = _CACHE.pop(key, (0, []))
        try:
            size = p.stat().st_size
        except OSError:
            return []
        if size < pos:  # another file under that name
            pos, rows = 0, []
        if size > pos:
            with open(p, "rb") as f:
                f.seek(pos)
                data = f.read()
            end = data.rfind(b"\n") + 1  # a line still being written waits for the next read
            new = []
            for line in hidden(data[:end].decode(errors="replace").split("\n")):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and isinstance(row.get("f"), dict):
                    new.append(row)
            pos, rows = pos + end, [*rows, *new]
        _CACHE[key] = (pos, rows)
        while len(_CACHE) > _CACHED:
            _CACHE.pop(next(iter(_CACHE)))
        return rows


def of_job(folder: Path, job: dict[str, Any]) -> list[dict[str, Any]]:
    """A job's rows; for a job from before rows were kept, its saved curves as rows (one per reading)."""
    if rows := read(folder, job["id"]):
        return rows
    from opentrain.kernel.charts import series_of

    began = (job.get("time") or {}).get("started") or 0.0
    merged: dict[str, dict[str, Any]] = {}
    for name, pts in series_of(job).items():
        for p in pts:
            at = p[2] if len(p) > 2 and isinstance(p[2], dict) else {}
            where = {k: v for k, v in at.items() if k != "t"} or {"progress": p[0]}
            row = merged.setdefault(json.dumps([p[0], at], sort_keys=True),
                                    {"t": at.get("t", 0.0), "at": began + at.get("t", 0.0), "start": 1, "f": where})
            row["f"][name] = p[1]
    return sorted(merged.values(), key=lambda r: r["t"]) if all(r["t"] for r in merged.values()) \
        else list(merged.values())


class Log:
    """Keeps a running job's rows as its output is read, and which start of the work each came from. The start moves
    with the first row after the provider ran the work again, however many lines the provider prints about it."""

    def __init__(self, job: Any):
        self.job, self.again = job, False
        try:
            rec = job.jobs.store.get("job", job.job_id) or {}
        except Exception:  # noqa: BLE001 - a stand-in job (tests) may have no store
            rec = {}
        self.began = (rec.get("time") or {}).get("started")
        self.start = int(rec.get("row_start") or 1)
        self.count = int(rec.get("rows_n") or 0)
        self.in_start = 0 if not self.count else int(rec.get("rows_in_start") or 0)

    def restarted(self) -> None:
        self.again = bool(self.count)

    def add(self, fields: dict[str, Any]) -> None:
        folder = getattr(getattr(self.job, "jobs", None), "dir", None)  # a stand-in job (tests) may keep none
        if folder is None or not fields:
            return
        if self.again:
            self.again, self.start, self.in_start = False, self.start + 1, 0
        append(folder, self.job.job_id, fields, began=self.began, start=self.start)
        self.count += 1
        self.in_start += 1

    def record(self) -> dict[str, int]:
        return {"rows_n": self.count, "row_start": self.start, "rows_in_start": self.in_start}
