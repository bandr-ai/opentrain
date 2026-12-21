"""Model folders jobs wrote, kept as candidates until one is a version.

A script can train and export a model without it ever becoming a registry version. What OpenTrain knows about
such weights is what a job's ``wrote`` record says (``job_facts.wrote``: the files created or changed while the
job ran, in the folders it looked in). When a job ends, however it ends, every folder in that record holding a
model (a ``config.json`` or ``adapter_config.json`` beside weight files, the weight files among what the job wrote) is
recorded here as written by that job, so the deliverable (``app.delivery``) can list it however the run ends. A
score is tied to one only when an eval names that folder as its model. Facts only: nothing here picks, gates,
serves or ships one; a folder registered as a version (its path a version's checkpoint or one of its names) leaves
this list.

    <state>/models/candidates.jsonl   one line per fact: {key, where, kind, base, by: job | eval, ...}
"""

from __future__ import annotations

import json
import time
from pathlib import Path, PurePosixPath
from typing import Any

CONFIGS = ("adapter_config.json", "config.json")



def shown_name(label: Any) -> str | None:
    """What an eval named its model, for a page or a file others read: a path on this machine is not shown
    (the candidate's ``where`` already says which folder it is)."""
    text = str(label or "")
    if not text or text.startswith(("/", "~", "\\")) or (len(text) > 2 and text[1] == ":" and text[2] in "/\\"):
        return None
    return text

def _file(state: Path) -> Path:
    return Path(state) / "models" / "candidates.jsonl"


def is_weights(name: str) -> bool:
    """A file of model weights: ``*.safetensors``, ``adapter_model.*``, or a ``pytorch_model*.bin``."""
    return (name.endswith(".safetensors") or name.startswith("adapter_model.")
            or (name.startswith("pytorch_model") and name.endswith(".bin")))


def _place_name(job: dict[str, Any], folder: str) -> str:
    """Which of the job's folders ``folder`` is, in words with no machine path."""
    try:
        if job.get("outputs") and Path(job["outputs"]).resolve() == Path(folder).resolve():
            return f"job {job.get('id')}'s output folder"
        if job.get("workdir") and Path(job["workdir"]).resolve() == Path(folder).resolve():
            return f"job {job.get('id')}'s working folder"
    except OSError:
        pass
    return f"a folder job {job.get('id')} wrote to"


def written(job: dict[str, Any], project_dir: Path | None) -> list[dict[str, Any]]:
    """Each model folder in a job's ``wrote`` record: ``key`` (its resolved path here, or the remote folder as the
    record names it), ``where`` (relative to the project folder when inside it, else relative to the job's folder,
    named), whether it is an adapter or a full model, and the base its config names when the config is on this
    machine."""
    out: list[dict[str, Any]] = []
    for place in (job.get("wrote") or {}).get("places") or []:
        folder = str(place.get("folder") or "")
        local = Path(folder).is_dir()
        groups: dict[str, set[str]] = {}
        for f in place.get("files") or []:
            rel = PurePosixPath(str(f.get("path") or ""))
            groups.setdefault(str(rel.parent), set()).add(rel.name)
        for sub, names in sorted(groups.items()):
            if not any(is_weights(n) for n in names):
                continue  # the job wrote no weights here
            d = (Path(folder) / sub).resolve() if local else None
            cfg = next((c for c in CONFIGS if c in names or (d is not None and (d / c).is_file())), None)
            if cfg is None:
                continue
            base = None
            if d is not None:
                try:
                    c = json.loads((d / cfg).read_text())
                    base = c.get("base_model_name_or_path" if cfg == CONFIGS[0] else "_name_or_path") or c.get("model_type")
                except (OSError, ValueError, AttributeError):
                    base = None
            rel_sub = "" if sub == "." else sub
            if d is not None and project_dir is not None and d.is_relative_to(Path(project_dir).resolve()):
                where = str(d.relative_to(Path(project_dir).resolve())) or "."
            elif d is not None:
                where = f"{rel_sub or '.'} in {_place_name(job, folder)}"
            else:
                where = f"{rel_sub or '.'} under {folder}"
            out.append({"key": str(d) if d is not None else f"{folder}/{rel_sub}", "where": where,
                        "kind": "adapter" if cfg == CONFIGS[0] else "full model", "base": base})
    return out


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


def from_job(state: Path, job: dict[str, Any], project_dir: Path | None,
             job_state: str | None = None) -> list[dict[str, Any]]:
    """Record each model folder an ended job wrote (``written``), as written by that job (id, title, when it
    ended, and ``job_state``: how it ended, succeeded / failed / cancelled / timed_out, since a job that crashed
    after a save still wrote that folder). Returns what was recorded."""
    ended = (job.get("time") or {}).get("ended") or time.time()
    rows = [{**w, "by": "job", "job": job.get("id"), "title": job.get("title"), "ended": ended,
             **({"job_state": job_state} if job_state else {})}
            for w in written(job, project_dir)]
    _write(state, rows)
    return rows


def from_eval(state: Path, rec: dict[str, Any], project_dir: Path | None) -> list[dict[str, Any]]:
    """Tie an eval's score to a recorded folder when the eval names that folder as its model (``target``, a path
    absolute or relative to the project folder). Returns what was recorded."""
    label = str(rec.get("target") or "")
    if not label or project_dir is None:
        return []
    try:
        p = Path(label).expanduser()
        key = str((p if p.is_absolute() else Path(project_dir) / p).resolve())
    except (OSError, ValueError):
        return []
    known = {c["key"]: c for c in listed(state)}
    if key not in known:
        return []
    s = rec.get("summary") or {}
    row = {k: known[key][k] for k in ("key", "where", "kind", "base")}
    rows = [{**row, "by": "eval", "eval": rec.get("id"), "recorded_as": shown_name(label), "dataset": rec.get("dataset"),
             "split": rec.get("slice") or rec.get("split"), "mean_score": s.get("mean_score"),
             "graded": s.get("graded"), "ended": time.time()}]
    _write(state, rows)
    return rows


def listed(state: Path) -> list[dict[str, Any]]:
    """Every recorded folder not yet a version: where it is, kind, base, the job that wrote it and each eval that
    named it as its model."""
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
        if not r.get("key") or r["key"] in taken:
            continue  # a line from before this record kept a key, or a folder that is a version now
        c = out.setdefault(r["key"], {k: r.get(k) for k in ("key", "where", "kind", "base")} | {"used_by": []})
        c["used_by"].append({k: v for k, v in r.items() if k not in ("key", "where", "kind", "base")})
    return list(out.values())
