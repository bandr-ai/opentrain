"""The local processes OpenTrain starts, recorded so a restart knows which are its own.

A job's or a tool call's ownership of a process used to live only in a thread's local variables, which a restart
loses: a predict command or a shell command kept running after the server died, unseen, holding memory and CPU.
Every process OpenTrain starts in its own session is recorded here (``record``) as one small file under
``<state>/procs``: its pid, its process group, its start time as the OS reports it (so a reused pid is never taken
for it), what owns it (a job or a tool call), its log file and whether its owner can follow it again after a
restart (``resumable``: a command job can; a predict or a shell call cannot). The record is removed when the
process ends (``forget``).

On start the server sweeps the records (``sweep``): a live process whose owner is followed again is left to it
(``followed``); any other live one is stopped, its whole group (``stopped``, with how long it had run); a record
whose process is gone, or whose pid now belongs to another process, is dropped. Nothing is ever found by name or
pattern: only what was recorded is touched.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()


def _dir(state: Path) -> Path:
    return Path(state) / "procs"


def started_at(pid: int) -> str | None:
    """The process's start time as the OS reports it (``ps -o lstart=``): with the pid, who the process is. None
    when there is no such process or it cannot be asked."""
    try:
        r = subprocess.run(["ps", "-o", "lstart=", "-p", str(int(pid))], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    out = r.stdout.strip()
    return out or None


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def record(state: Path, pid: int, *, owner: str | None, what: str, log_path: str | None = None,
           resumable: bool = False) -> Path | None:
    """Record a process OpenTrain started in its own session (its pid is its group). Returns the record's path
    (for ``forget``); None when it could not be written (the process runs either way)."""
    try:
        pgid = os.getpgid(pid)
    except (ProcessLookupError, OSError):
        return None
    rec = {"pid": pid, "pgid": pgid, "lstart": started_at(pid), "owner": owner, "what": what[:300],
           "log_path": log_path, "resumable": resumable, "recorded_at": time.time()}
    path = _dir(state) / f"{pid}-{uuid.uuid4().hex[:6]}.json"
    try:
        with _LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rec))
    except OSError:
        return None
    return path


def forget(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except OSError:
        pass


@contextmanager
def owned(state: Path, proc: Any, *, owner: str | None, what: str, log_path: str | None = None,
          resumable: bool = False) -> Iterator[None]:
    """``record`` for as long as the block runs; forgotten when it ends (the process ended or was stopped)."""
    path = record(state, proc.pid, owner=owner, what=what, log_path=log_path, resumable=resumable)
    try:
        yield
    finally:
        forget(path)


def records(state: Path) -> list[tuple[Path, dict[str, Any]]]:
    out = []
    for p in sorted(_dir(state).glob("*.json")):
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and isinstance(rec.get("pid"), int):
            out.append((p, rec))
    return out


def same_process(rec: dict[str, Any]) -> bool:
    """Whether the recorded process still runs: its pid is alive and started when the record says (a reused pid
    is another process)."""
    now = started_at(int(rec["pid"]))
    return now is not None and rec.get("lstart") is not None and now == rec["lstart"]


def reused(state: Path, owner: str, pid: int) -> bool:
    """Whether ``pid`` now belongs to a program other than the one recorded for ``owner``. False when there is no
    record to compare with, and when the recorded leader is gone but its group lives on (a group's id is not given
    out again while the group has a member)."""
    rec = next((r for _, r in records(state) if r.get("owner") == owner and r["pid"] == pid), None)
    if rec is None or not rec.get("lstart"):
        return False
    now = started_at(pid)
    return now is not None and now != rec["lstart"]


def stop_group(pgid: int) -> bool:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        for _ in range(20):
            if not _group_alive(pgid):
                return True
            time.sleep(0.25)
    return not _group_alive(pgid)


def groups(pid: int) -> set[int]:
    """The process groups of a program started in its own session and of every command it runs, looked up by parent:
    Codex gives each command of its shell a group of its own, which outlives Codex's."""
    own, tree = {pid}, {pid}
    try:
        out = subprocess.run(["ps", "-axo", "pid=,ppid=,pgid="], capture_output=True, text=True, timeout=10).stdout
        rows = [tuple(map(int, line.split())) for line in out.splitlines()]
    except (OSError, subprocess.SubprocessError, ValueError):
        rows = []  # its own group still goes
    found = True
    while found:
        found = [r for r in rows if r[1] in tree and r[0] not in tree]
        tree |= {r[0] for r in found}
        own |= {r[2] for r in found}
    return own - {os.getpgrp()}


def kill_groups(pgids: set[int]) -> None:
    for pgid in pgids:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def sweep(state: Path, followed: Callable[[dict[str, Any]], bool]) -> dict[str, list[dict[str, Any]]]:
    """On start: every recorded process still running is either followed again by its owner (``followed(rec)``
    says it is: a command job adopted its pid) or stopped, its whole group. Returns what was done, as facts:
    ``{"followed": [...], "stopped": [...], "gone": [...]}`` each with pid, owner, what and how long it had run."""
    out: dict[str, list[dict[str, Any]]] = {"followed": [], "stopped": [], "gone": []}
    now = time.time()
    for path, rec in records(state):
        fact = {"pid": rec["pid"], "owner": rec.get("owner"), "what": rec.get("what"),
                "ran_s": round(now - float(rec.get("recorded_at") or now))}
        if not same_process(rec):
            out["gone"].append(fact)
            forget(path)
            continue
        if rec.get("resumable") and followed(rec):
            out["followed"].append(fact)
            continue  # its owner forgets it when it ends
        fact["stopped"] = stop_group(int(rec.get("pgid") or rec["pid"]))
        out["stopped"].append(fact)
        if fact["stopped"]:
            forget(path)
    return out


def forget_owner(state: Path, owner: str) -> None:
    """Drop every record ``owner`` holds: its work ended (a command job followed again after a restart)."""
    for path, rec in records(state):
        if rec.get("owner") == owner:
            forget(path)
