"""Weights on this machine that finished jobs or evals used, kept as candidates until one is a version.

A script can train, export and score a model without it ever becoming a registry version: the weights sit in a
folder the agent made, and the only record of them is the command that read them. When such a job finishes (exit
0) or an eval scores predictions a command made, every local folder of weights its command names is recorded here
with what used it, so the deliverable (``app.delivery``) can list it as an available candidate however the run
ends. Facts only: nothing here picks, gates, serves or ships one; a folder registered as a version (its path a
version's checkpoint or one of its names) leaves this list.

    <state>/models/candidates.jsonl   one line per use: {path, kind, base, written_at, by: job | eval, ...}
"""

from __future__ import annotations

import json
import shlex
import time
from pathlib import Path
from typing import Any


def _file(state: Path) -> Path:
    return Path(state) / "models" / "candidates.jsonl"


def weights_named(directory: Path | None, command: str | None) -> list[dict[str, Any]]:
    """Each folder of saved weights (a ``config.json`` or ``adapter_config.json`` in it or in its newest checkpoint
    folder) that ``command`` names and that exists on this machine: its path, whether it is an adapter or a full
    model, the base its config names, and when its config was written. Read from local files only."""
    from opentrain.evals.frozen import _resolve
    from opentrain.kernel.script_run import _weights_dir

    try:
        words = shlex.split(command or "")
    except ValueError:
        words = (command or "").split()
    out: dict[str, dict[str, Any]] = {}
    for w in words:
        w = w.split("=", 1)[1] if w.startswith("--") and "=" in w else w
        if not w or w.startswith("-") or "://" in w:
            continue
        p = _resolve(directory, w)
        if not p.is_dir() or (found := _weights_dir(p)) is None:
            continue
        adapter = (found / "adapter_config.json").is_file()
        cfg = found / ("adapter_config.json" if adapter else "config.json")
        try:
            c = json.loads(cfg.read_text())
        except (OSError, ValueError):
            c = {}
        base = c.get("base_model_name_or_path" if adapter else "_name_or_path") or c.get("model_type")
        out[str(found.resolve())] = {"path": str(found.resolve()), "kind": "adapter" if adapter else "full model",
                                     "base": base, "written_at": cfg.stat().st_mtime}
    return list(out.values())


def _write(state: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    p = _file(state)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    from opentrain.evals.registry import changed

    changed(state)  # the deliverable lists it now, whatever happens to the run next


def from_job(state: Path, job: dict[str, Any], directory: Path | None) -> list[dict[str, Any]]:
    """Record the weights a finished job's command names, with the job (id, title, command, where it ran, when it
    ended) and the scores it printed itself, if any (``self_scored``). Returns what was recorded."""
    own = job.get("self_scored") or {}
    rows = [{**w, "by": "job", "job": job.get("id"), "title": job.get("title"), "command": job.get("command"),
             "workdir": str(directory) if directory else None, "ended": time.time(),
             **({"self_scored": own.get("scores")} if own.get("scores") else {})}
            for w in weights_named(directory, job.get("command"))]
    _write(state, rows)
    return rows


def from_eval(state: Path, rec: dict[str, Any], directory: Path | None) -> list[dict[str, Any]]:
    """Record the weights named by the command that made an eval's predictions, with the eval (id, the label it
    is recorded under, dataset, split, its summary score)."""
    command = (rec.get("source") or {}).get("run")
    s = rec.get("summary") or {}
    rows = [{**w, "by": "eval", "eval": rec.get("id"), "recorded_as": rec.get("target"), "command": command,
             "dataset": rec.get("dataset"), "split": rec.get("slice") or rec.get("split"),
             "mean_score": s.get("mean_score"), "graded": s.get("graded"), "ended": time.time()}
            for w in weights_named(directory, command)]
    _write(state, rows)
    return rows


def listed(state: Path) -> list[dict[str, Any]]:
    """Every recorded folder not yet a version, newest use last: its path, kind, base and write time, and each job
    and eval that used it."""
    p = _file(state)
    if not p.is_file():
        return []
    from opentrain.evals.registry import Registry

    reg = Registry(Path(state))
    taken = {n for v in reg.versions() for n in [v.checkpoint, *(v.names or [])] if n}
    out: dict[str, dict[str, Any]] = {}
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("path") in taken:
            continue
        c = out.setdefault(r["path"], {k: r.get(k) for k in ("path", "kind", "base", "written_at")} | {"used_by": []})
        c["written_at"] = r.get("written_at") or c["written_at"]
        c["used_by"].append({k: v for k, v in r.items() if k not in ("path", "kind", "base", "written_at")})
    return list(out.values())
