"""Facts a script job (``job_command``) gives about itself, kept on the job as they happen, so OpenTrain sees a
script's work as it sees the built-in trainer's.

- **Kernel fallbacks**: transformers' own line when a fast path runs on its PyTorch reference instead
  ("`causal_conv1d_fn` is falling back to its reference PyTorch implementation because `causal-conv1d` is not
  installed"), kept on the job (``kernel_fallbacks``) and said beside its speed and run-time notes.
- **Metric events**: each ``OPENTRAIN_METRIC name=value`` line and each result line the script prints
  (``{"metric": ..., "value": ...}``, ``evals.frozen.metric_of``) is a job event (``metric_events``) that
  ``job_status`` returns. The agent chooses at launch which metric names wake it (``wake_on_metrics``); by default
  none do.
- **What it has saved so far** (``Outputs``): while it runs, the files in its output folder and when they last changed
  (``outputs_seen``), said beside every alert about the job (``saved_line``).
- **What it wrote** (``wrote``): when the job ends, the files created or changed under its output folders since it
  began, their sizes, and the row counts of its jsonl/csv/tsv files where counting is cheap. No verdict: "0 files"
  and "0 rows" are said as they are.

Nothing here changes what a job does or how it ends.
"""

from __future__ import annotations

import contextvars
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

# ------------------------------------------------------------------------------------------- kernel fallbacks

FALLBACK = re.compile(r"`?([\w.]+)`? is falling back to its reference PyTorch implementation because (.+?)"
                      r"(?:\.\s+This is correct.*)?$")
"""transformers' ``use_kernel_func_from_hub_with_fallback`` warning (machine output, its own wording)."""
FALLBACKS_KEPT = 20


def fallback_of(line: str) -> dict[str, str] | None:
    """``{"function", "because", "line"}`` when ``line`` is transformers saying a function runs on its slower
    PyTorch reference, else None."""
    m = FALLBACK.search((line or "").strip())
    if not m:
        return None
    return {"function": m.group(1), "because": m.group(2).strip().replace("`", ""), "line": line.strip()[:400]}


def fallback_note(job: dict[str, Any]) -> str:
    """The kernel fallbacks the job's output named, as one sentence ("" when none)."""
    found = job.get("kernel_fallbacks") or []
    if not found:
        return ""
    return "transformers said: " + "; ".join(f"{f['function']} runs on its PyTorch reference implementation "
                                             f"because {f['because']}" for f in found[:5])


# ------------------------------------------------------------------------------------------------ the follower

EVENTS_KEPT = 100
_PAIR = re.compile(r"([A-Za-z_][\w.]{0,40})=(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


class JobFacts:
    """Reads a script job's output lines for kernel fallbacks and metric lines; ``flush`` (called about once a
    second by the job's loop) writes what is new onto the job and wakes the agent for the metric names it asked
    for. Never raises into the job."""

    def __init__(self, job: Any):
        self.job = job
        self.lock = threading.Lock()
        rec = self._record()
        self.fallbacks: list[dict[str, str]] = list(rec.get("kernel_fallbacks") or [])
        self.events: list[dict[str, Any]] = list(rec.get("metric_events") or [])
        self.count = int(rec.get("metric_events_n") or len(self.events))
        wake = rec.get("wake_on_metrics")
        self.wake_on = {str(w) for w in wake} if isinstance(wake, list) else set()
        self.pending: list[dict[str, Any]] = []  # events not written onto the job yet
        self.to_wake: list[dict[str, Any]] = []
        self.dirty = False

    def _record(self) -> dict[str, Any]:
        try:
            return self.job.jobs.store.get("job", self.job.job_id) or {}
        except Exception:  # noqa: BLE001 - a stand-in job (tests) may have no store
            return {}

    def _wakes(self, names: list[str]) -> bool:
        return bool(self.wake_on) and ("*" in self.wake_on or bool(self.wake_on & set(names)))

    def line(self, text: str, values: dict[str, Any] | None = None, result: dict[str, Any] | None = None) -> None:
        """One output line; ``values`` its OPENTRAIN_METRIC fields, ``result`` its metric_of reading."""
        try:
            self._line(text, values, result)
        except Exception:  # noqa: BLE001 - a fact about the job is never why the job fails
            pass

    def _line(self, text: str, values: dict[str, Any] | None, result: dict[str, Any] | None) -> None:
        with self.lock:
            if (f := fallback_of(text)) and f["function"] not in {x["function"] for x in self.fallbacks}:
                if len(self.fallbacks) < FALLBACKS_KEPT:
                    self.fallbacks.append(f)
                    self.dirty = True
            ev: dict[str, Any] | None = None
            if values:
                ev = {"at": round(time.time(), 1), "kind": "metric", "values": values}
            elif result:
                ev = {"at": round(time.time(), 1), "kind": "result", "metric": result["metric"],
                      "value": result["value"], "line": text.strip()[:300]}
            if ev is None:
                return
            self.count += 1
            ev["n"] = self.count
            self.pending.append(ev)
            self.dirty = True
            names = list(values) if values else [result["metric"]] if result else []
            if self._wakes(names):
                self.to_wake.append(ev)

    def flush(self) -> None:
        try:
            self._flush()
        except Exception:  # noqa: BLE001 - tried again on the next flush
            pass

    def _flush(self) -> None:
        with self.lock:
            if not self.dirty:
                return
            self.dirty = False
            self.events = (self.events + self.pending)[-EVENTS_KEPT:]
            self.pending = []
            wake, self.to_wake = self.to_wake, []
            patch = {"metric_events": list(self.events), "metric_events_n": self.count}
            if self.fallbacks:
                patch["kernel_fallbacks"] = list(self.fallbacks)
        self.job.note(**patch)
        if wake:
            self.job.jobs.report(self.job.job_id, wake_text(wake))


def event_text(ev: dict[str, Any]) -> str:
    if ev.get("kind") == "result":
        return f"{ev['metric']}={ev['value']:g} (result line)"
    return " ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}"
                    for k, v in (ev.get("values") or {}).items())


def wake_text(events: list[dict[str, Any]]) -> str:
    """The news a wake-up carries: the new metric lines, oldest first (the last ten when there are more)."""
    shown = events[-10:]
    more = f" ({len(events) - len(shown)} earlier ones are in job_status metric_events)" if len(events) > len(shown) else ""
    return ("New metric lines from this running job (wake_on_metrics)" + more + ":\n"
            + "\n".join(f"#{ev.get('n')}: {event_text(ev)}" for ev in shown))


def metric_values(text: str, metric_line: re.Pattern[str]) -> dict[str, float]:
    """The ``name=value`` numbers of an OPENTRAIN_METRIC line, or {}."""
    m = metric_line.search(text)
    return {k: float(v) for k, v in _PAIR.findall(m.group(1))} if m else {}


# ------------------------------------------------------------------------------------------------ what it wrote

OURS = {"modal_job.py", "remote_files.json", "kernels.json", "launch.json", "opentrain_kernels.json",
        "opentrain_exit.json", "opentrain_starts.json"}
"""Files OpenTrain itself writes in a job's output folder: not the job's own output."""
TABULAR = (".jsonl", ".csv", ".tsv")
SKIPPED = {"node_modules", "__pycache__", "venv", "site-packages"}
"""Folders never scanned for what a job wrote (with every hidden one: .git, .venv, OpenTrain's own state)."""
COUNT_MAX = 500 << 20
"""Largest file whose rows are counted (reading it costs about a second per few hundred MB)."""
FILES_MAX = 20000
LISTED = 12


class Outputs:
    """What a running job has in its output folder, looked at every ``every`` seconds and kept on its record as
    ``outputs_seen``: ``{folder, files, bytes, at}``, with ``changed_at`` once it was seen to change (and ``newest``,
    the last file changed, where that is known). ``look`` returns the first three (and ``newest``), or raises when the
    folder could not be read: then no count is kept, since unread is not empty. A change is a sign the job moves,
    with or without output (``JobContext.touch``); so is one of ``log_file``, which is not a save. ``apart``: the look
    asks a provider, so it runs in its own thread and a slow answer never holds up the follower (a cancel, a timeout)."""

    def __init__(self, job: Any, look: Any, every: float, log_file: Path | None = None, first: float = 0.0,
                 apart: bool = False):
        self.apart, self.thread = apart, None
        self.job, self.look, self.every, self.log_file = job, look, every, log_file
        self.next = time.time() + first
        self.was: tuple[Any, ...] | None = None
        self.logged: float | None = None
        self.changed_at: float | None = None

    def check(self) -> None:
        now = time.time()
        if now < self.next:
            return
        self.next = now + self.every
        if self.log_file is not None:
            try:
                logged = self.log_file.stat().st_mtime
            except OSError:
                logged = None
            if logged is not None and self.logged is not None and logged > self.logged:
                self.job.touch()
            self.logged = logged if logged is not None else self.logged
        if self.look is None:
            return
        if not self.apart:
            self._look(now)
        elif self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=contextvars.copy_context().run,  # the job's own Modal account
                                           args=(self._look, now), daemon=True)
            self.thread.start()

    def _keep(self, **seen: Any) -> None:
        """The whole record each time: the store merges, so what a look did not find is taken off by name."""
        fields = ("folder", "files", "bytes", "newest", "changed_at", "cut", "error", "at")
        self.job.note(outputs_seen={k: seen.get(k) for k in fields})

    def _look(self, now: float) -> None:
        try:
            seen = dict(self.look())
        except Exception as exc:  # noqa: BLE001 - a folder that cannot be read (a volume, the network): said as that
            self._keep(error=f"{type(exc).__name__}: {str(exc)[:200]}", at=now)
            return
        stamp = seen.pop("newest_at", None)
        state = (seen.get("files"), seen.get("bytes"), stamp)
        if state != self.was:
            if self.was is not None:
                self.job.touch()
            self.changed_at = stamp  # the files' own time, never the time of the look
        self.was = state
        self._keep(**seen, at=now, changed_at=self.changed_at)


def folder_now(root: Path, since: float | None = None, skip: Path | None = None, limit: int = 20000,
               hidden: bool = True) -> dict[str, Any]:
    """The files under ``root`` as they stand (``cut``: there are more than the ``limit`` looked at): how many, their bytes, and the newest one and its
    time. ``since``: only those changed after it. ``skip``: a folder not looked in. ``hidden``: hidden folders and
    environments are looked in too (a job's own output folder; not a project)."""
    files, size, newest, newest_at, n = 0, 0, "", 0.0, 0
    for dirpath, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if (hidden or not (d.startswith(".") or d in SKIPPED))
                   and (skip is None or Path(dirpath, d).resolve() != skip)]
        for name in names:
            p = Path(dirpath, name)
            if p.parent == root and name in OURS:
                continue
            n += 1
            if n > limit:
                break
            try:
                st = p.stat()
            except OSError:
                continue
            if since is not None and st.st_mtime <= since:
                continue
            files, size = files + 1, size + st.st_size
            if st.st_mtime > newest_at:
                newest, newest_at = str(p.relative_to(root)), st.st_mtime
        if n > limit:
            break
    return {"folder": str(root), "files": files, "bytes": size,
            **({"newest": newest, "newest_at": newest_at} if newest else {}), **({"cut": True} if n > limit else {})}


def _clock(at: float, now: float) -> str:
    return f"{time.strftime('%H:%M', time.localtime(at))} ({max(0, now - at) / 60:.0f} min ago)"


def saved_line(j: dict[str, Any], state: Path | None = None, now: float | None = None) -> str:
    """What a running job has saved so far, as facts ("" when nothing looked): its output folder, and for a command
    that runs here the last file changed in its working folder, since a script may save where it was not told to."""
    now = now or time.time()
    seen = j.get("outputs_seen") or {}
    if not seen:
        return ""
    if seen.get("error"):
        return f"Its output folder could not be read ({seen['error']}), so what it has saved is not known."
    n = seen.get("files") or 0
    out = f"Its output folder ({seen.get('folder')}) held {'at least ' if seen.get('cut') else ''}{n} file{'' if n == 1 else 's'}"
    out += f", {_size(seen.get('bytes') or 0)}" if n else ""
    if n and seen.get("changed_at"):
        out += f", last changed {_clock(seen['changed_at'], now)}" + (f": {seen['newest']}" if seen.get("newest") else "")
    out += f", at {time.strftime('%H:%M', time.localtime(seen['at']))}." if seen.get("at") else "."
    if j.get("workdir") and not j.get("entry"):
        try:
            root = Path(j["workdir"])
            here = folder_now(root, since=float(j.get("began") or now), limit=FILES_MAX, hidden=False,
                              skip=Path(state).resolve() if state is not None else None)
        except (OSError, ValueError, TypeError):
            return out
        out += (f" In its working folder the last file changed since it began is {here['newest']}, "
                f"{_clock(here['newest_at'], now)} (edits and other jobs change files there too)." if here.get("newest")
                else " The files looked at in its working folder have not changed since it began"
                     + (f" (the first {FILES_MAX} only)" if here.get("cut") else "")
                     + "; hidden folders and environments were not looked in.")
    return out


def _rows(path: Path) -> int | None:
    """Data rows of a jsonl/csv/tsv file: its non-empty lines, less the header of a csv/tsv."""
    try:
        if path.stat().st_size > COUNT_MAX:
            return None
        n = 0
        with open(path, "rb") as f:
            for raw in f:
                if raw.strip():
                    n += 1
    except OSError:
        return None
    return max(0, n - 1) if path.suffix.lower() in (".csv", ".tsv") else n


def _scan(root: Path, since: float | None, limit: int, skip: Path | None = None,
          slack: float = 2.0) -> tuple[list[dict[str, Any]], int, bool]:
    """The files under ``root`` changed at or after ``since``: ``(files, unchanged count, cut short)``. ``skip``: a
    folder not looked in (OpenTrain's own state)."""
    out: list[dict[str, Any]] = []
    old, n = 0, 0
    for dirpath, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIPPED
                   and (skip is None or Path(dirpath, d).resolve() != skip)]
        for name in names:
            n += 1
            if n > limit:
                return out, old, True
            p = Path(dirpath) / name
            if p.parent == root and name in OURS:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if since is not None and st.st_mtime < since - slack:
                old += 1
                continue
            item: dict[str, Any] = {"path": str(p.relative_to(root)), "bytes": st.st_size}
            if p.suffix.lower() in TABULAR:
                item["rows"] = _rows(p)
            out.append(item)
    return out, old, False


def wrote(local_out: Path, output_dir: str | None, cwd: Path, began: float | None,
          in_workdir: bool = False, state: Path | None = None) -> dict[str, Any]:
    """What a job wrote, as facts: per folder looked in, the files created or changed since it began, their bytes
    and the row counts of its jsonl/csv/tsv files. The folders are its output folder, ``output_dir`` and, for a
    command that ran here (``in_workdir``), its working folder (hidden folders, environments and OpenTrain's own
    ``state`` skipped): only
    those were looked at, and the record names them. A Modal job's volume folder is read from the listing it
    sent back (``remote_files.json``: every file and its size; rows only for the small files that came back)."""
    places: list[dict[str, Any]] = []
    remote = local_out / "remote_files.json"
    seen: set[str] = set()
    if remote.is_file():
        try:
            listing = json.loads(remote.read_text())
        except (OSError, ValueError):
            listing = None
        if isinstance(listing, dict):
            files = []
            for rel, size in listing.get("files") or []:
                item: dict[str, Any] = {"path": rel, "bytes": size}
                if str(rel).lower().endswith(TABULAR) and (local_out / rel).is_file():
                    item["rows"] = _rows(local_out / rel)
                files.append(item)
            places.append({"folder": f"{listing.get('path')} on the {listing.get('volume')} Modal volume",
                           "files": files})
            seen.add(str(local_out.resolve()))
    roots = [local_out]
    if output_dir and "://" not in output_dir:
        p = Path(output_dir).expanduser()
        roots.append(p if p.is_absolute() else cwd / p)
    if in_workdir:
        roots.append(cwd)
    for root in roots:
        try:
            r = root.resolve()
        except OSError:
            continue
        if str(r) in seen or not r.is_dir() or any(str(r).startswith(s + os.sep) for s in seen):
            continue
        seen.add(str(r))
        # the working folder holds what the agent wrote just before it ran (its script): only what changed after
        files, old, cut = _scan(r, began, FILES_MAX, Path(state).resolve() if state is not None else None,
                                slack=0.0 if in_workdir and root is cwd else 2.0)
        place: dict[str, Any] = {"folder": str(r), "files": files}
        if old:
            place["unchanged_files"] = old
        if cut:
            place["cut_short_at"] = FILES_MAX
        places.append(place)
    return {"places": places, "files": sum(len(p["files"]) for p in places),
            "bytes": sum(int(f.get("bytes") or 0) for p in places for f in p["files"])}


def _size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def wrote_line(w: dict[str, Any] | None) -> str:
    """The job's ``wrote`` facts as one paragraph ("" when not recorded)."""
    if not w or not w.get("places"):
        return ""
    parts = []
    for p in w["places"]:
        files = p["files"]
        head = f"{len(files)} file{'s' if len(files) != 1 else ''} ({_size(sum(int(f.get('bytes') or 0) for f in files))})"
        if p.get("unchanged_files"):
            head += f", {p['unchanged_files']} older files left unchanged"
        if p.get("cut_short_at"):
            head += f", counted up to {p['cut_short_at']} files"
        named = sorted(files, key=lambda f: (f.get("rows") is None, -int(f.get("bytes") or 0)))[:LISTED]
        detail = ", ".join(f"{f['path']} ({_size(int(f.get('bytes') or 0))}"
                           + (f", {f['rows']:,} rows" if isinstance(f.get("rows"), int) else "") + ")" for f in named)
        more = f", +{len(files) - len(named)} more" if len(files) > len(named) else ""
        parts.append(f"{head} under {p['folder']}" + (f": {detail}{more}" if detail else ""))
    return ("Wrote (files created or changed since it began, in the folders named; no other folder was looked at): "
            + "; ".join(parts) + ".")
