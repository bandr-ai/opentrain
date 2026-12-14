"""JSON views of a ``.opentrain`` state folder, one function per screen of the web UI.

Every function takes the state folder and returns plain JSON-ready data. Nothing here writes to
the state except :func:`revert` and :func:`save_policy`, which the server exposes as POSTs.

Files written by other parts of OpenTrain are read defensively: any of them may be absent, empty
or half-written, and a view degrades to "nothing yet" rather than failing.

Held-out tasks: the UI may show how many there are and which ids passed or failed for a version,
but never what they ask or how they are tested. Nothing in this module opens a file under
``heldout/`` other than ``ids.json`` and ``scores/``, and per-task score rows are reduced to
id, passed, seconds and tokens before they leave. The person's own browser reads a sealed task in full
through ``web/sealed.py`` instead.
"""

from __future__ import annotations

import json
import re
import statistics
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain import __version__
from opentrain.data.tasks import Store
from opentrain.evals.registry import Registry, Version
from opentrain.kernel import trainfile as trainfile_mod
from opentrain.kernel.budget import Ledger
from opentrain.kernel.record import Run, RunRecord

RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SCORE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@+-]{0,127}$")
STALE_AFTER_S = 2 * 3600
PREVIEW_CHARS = 320
SCRUB_KEYS = {"instruction", "instructions", "instruction_md", "prompt", "messages", "transcript",
              "tests", "test_files", "solution", "patch"}


class NotFound(LookupError):
    pass


# ---------------------------------------------------------------- helpers


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text()
    except OSError:
        return []
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a line being written right now
        if isinstance(row, dict):
            out.append(row)
    return out


def _parse_at(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        d = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        try:
            d = datetime.strptime(value, "%Y%m%dT%H%M%SZ")
        except ValueError:
            return None
    return d if d.tzinfo else d.replace(tzinfo=UTC)


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _median(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 3) if xs else None


def _scrub(obj: Any) -> Any:
    """Drop fields that could carry task content (for files whose shape we do not own)."""
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items() if str(k).lower() not in SCRUB_KEYS}
    if isinstance(obj, list):
        return [_scrub(x) for x in obj]
    return obj


def trainfile_path(state: Path) -> Path:
    """The project's Trainfile, in its repository."""
    from opentrain.kernel.home import repo_of

    return repo_of(state) / "Trainfile"


def _trainfile(state: Path) -> tuple[trainfile_mod.Trainfile, str | None]:
    p = trainfile_path(state)
    try:
        if p.is_file():
            return trainfile_mod.parse(p.read_text(), str(p)), None
    except trainfile_mod.TrainfileError as e:
        return trainfile_mod.parse(trainfile_mod.DEFAULT), str(e)
    return trainfile_mod.parse(trainfile_mod.DEFAULT), None


def _registry(state: Path) -> Registry | None:
    return Registry(state) if (state / "models").is_dir() else None


def _versions(state: Path) -> list[Version]:
    reg = _registry(state)
    if reg is None:
        return []
    try:
        return reg.versions()
    except (ValueError, TypeError, OSError):
        return []


def _current_name(state: Path) -> str | None:
    data = _read_json(state / "models" / "registry.json")
    return data.get("current") if isinstance(data, dict) else None


def _record(state: Path) -> RunRecord | None:
    return RunRecord(state) if (state / "runs").is_dir() else None


def _count_tasks(folder: Path) -> int:
    """Count task folders without reading them (used for the held-out store)."""
    try:
        return sum(1 for p in folder.iterdir() if (p / "task.toml").is_file())
    except OSError:
        return 0


def _training_store(state: Path) -> Store | None:
    return Store(state) if (state / "tasks").is_dir() else None


# ---------------------------------------------------------------- runs


def _note_text(data: dict[str, Any]) -> str:
    for k in ("text", "note", "message", "summary"):
        if isinstance(data.get(k), str):
            return data[k]
    return json.dumps(data, default=str)[:400]


def _gate_info(data: dict[str, Any]) -> dict[str, Any]:
    decision = data.get("decision")
    if not isinstance(decision, str):
        promote = data.get("promote", data.get("promoted"))
        decision = "promoted" if promote is True else "rejected" if promote is False else "unknown"
    reasons = data.get("reasons")
    if isinstance(reasons, str):
        reasons = [reasons]
    return {"decision": decision, "reasons": reasons or [], "version": data.get("version"),
            "summary": data.get("summary") if isinstance(data.get("summary"), dict) else {}}


def _job_file(state: Path, job_id: Any) -> dict[str, Any] | None:
    if not isinstance(job_id, str) or not RUN_ID.match(job_id):
        return None
    data = _read_json(state / "jobs" / f"{job_id}.json")
    if not isinstance(data, dict):
        return None
    logs = data.get("logs")
    if not isinstance(logs, list):
        try:
            logs = (state / "jobs" / f"{job_id}.log").read_text(errors="replace").splitlines()
        except OSError:
            logs = None
    return {
        "job_id": data.get("job_id", job_id),
        "state": data.get("state"),
        "backend": data.get("backend"),
        "cost_usd": _num(data.get("cost_usd")),
        "progress": _num(data.get("progress")),
        "detail": data.get("detail", ""),
        "checkpoint": data.get("checkpoint"),
        "logs": [str(x) for x in logs[-200:]] if isinstance(logs, list) else [],
        "updated_at": data.get("updated_at"),
    }


def _run_summary(state: Path, run: Run, events: list[dict[str, Any]],
                 by_run: dict[str, list[str]]) -> dict[str, Any]:
    opened = events[0] if events else {}
    last = events[-1] if events else {}
    od = opened.get("data", {}) if isinstance(opened.get("data"), dict) else {}
    closed = last.get("kind") == "closed"
    start, end = _parse_at(opened.get("at")), _parse_at(last.get("at"))
    now = datetime.now(UTC)
    if closed:
        cd = last.get("data") or {}
        status = cd.get("status") or ("failed" if cd.get("error") else "done")
    elif not events:
        status = "empty"
    else:
        status = "live" if end and (now - end).total_seconds() < STALE_AFTER_S else "stalled"
    spend = 0.0
    tokens = 0
    gate = note = job_id = None
    for e in events:
        d = e.get("data") if isinstance(e.get("data"), dict) else {}
        k = e.get("kind")
        if k == "spend":
            spend += _num(d.get("usd")) or 0.0
            tokens += int(_num(d.get("tokens")) or 0) + int(_num(d.get("tokens_in")) or 0) \
                + int(_num(d.get("tokens_out")) or 0)
        elif k == "gate":
            gate = _gate_info(d)
        elif k == "note":
            note = _note_text(d)
        elif k == "job":
            job_id = d.get("job_id") or d.get("id") or job_id
    job = _job_file(state, job_id) if job_id else None
    return {
        "run_id": run.run_id,
        "trigger": od.get("trigger"),
        "opened_at": opened.get("at"),
        "last_at": last.get("at"),
        "seconds": round(((now if status == "live" else end) - start).total_seconds(), 1)
        if start and end else None,
        "status": status,
        "events": len(events),
        "spend_usd": round(spend, 4),
        "tokens": tokens,
        "job": job,
        "gate": gate,
        "note": note,
        "versions": by_run.get(run.run_id, []),
    }


def _by_run(state: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for v in _versions(state):
        if v.run_id:
            out.setdefault(v.run_id, []).append(v.version)
    return out


def _safe_events(run: Run) -> list[dict[str, Any]]:
    return [e for e in _read_jsonl(run.events_path) if "kind" in e]


def runs(state: Path) -> dict[str, Any]:
    rec = _record(state)
    if rec is None:
        return {"runs": []}
    by_run = _by_run(state)
    out = []
    for r in rec.runs():
        out.append(_run_summary(state, r, _safe_events(r), by_run))
    return {"runs": out, "live": sum(1 for r in out if r["status"] == "live")}


def get_run(state: Path, run_id: str) -> Run:
    if not RUN_ID.match(run_id or ""):
        raise NotFound(f"bad run id {run_id!r}")
    rec = _record(state)
    if rec is None:
        raise NotFound("no runs yet")
    try:
        return rec.get(run_id)
    except Exception as e:  # RecordError, or a race with a folder being created
        raise NotFound(str(e)) from e


def run(state: Path, run_id: str) -> dict[str, Any]:
    r = get_run(state, run_id)
    events = _safe_events(r)
    try:
        verified = r.verify()
    except (KeyError, ValueError, OSError):
        verified = False
    return {**_run_summary(state, r, events, _by_run(state)), "verified": verified,
            "timeline": [_scrub_event(e) for e in events]}


def _scrub_event(e: dict[str, Any]) -> dict[str, Any]:
    return {"seq": e.get("seq"), "at": e.get("at"), "kind": e.get("kind"), "data": _scrub(e.get("data")),
            "hash": (e.get("hash") or "")[:12]}


def events_since(state: Path, run_id: str, after: int = -1) -> tuple[list[dict[str, Any]], bool]:
    """New events with ``seq > after``, and whether the run is closed. Used by the SSE stream."""
    r = get_run(state, run_id)
    events = _safe_events(r)
    new = [_scrub_event(e) for e in events if isinstance(e.get("seq"), int) and e["seq"] > after]
    return new, bool(events) and events[-1].get("kind") == "closed"


# ---------------------------------------------------------------- scores


def _score_row(task_id: str, row: Any) -> dict[str, Any] | None:
    if isinstance(row, bool):
        return {"task_id": task_id, "passed": row, "seconds": None, "tokens": None}
    if not isinstance(row, dict):
        return None
    passed = row.get("passed", row.get("pass", row.get("ok")))
    return {"task_id": task_id, "passed": passed if isinstance(passed, bool) else None,
            "seconds": _num(row.get("seconds")), "tokens": _num(row.get("tokens"))}


def normalize_scores(obj: Any) -> dict[str, dict[str, Any]]:
    """Per-task scores from any of the shapes OpenTrain writes, reduced to id/passed/seconds/tokens."""
    out: dict[str, dict[str, Any]] = {}
    if isinstance(obj, list):
        for row in obj:
            if isinstance(row, dict) and isinstance(row.get("task_id"), str):
                r = _score_row(row["task_id"], row)
                if r:
                    out[r["task_id"]] = r
        return out
    if not isinstance(obj, dict):
        return out
    for key in ("scores", "tasks", "per_task", "results"):
        if key in obj and isinstance(obj[key], (list, dict)):
            return normalize_scores(obj[key])
    for k, v in obj.items():
        if isinstance(v, (dict, bool)):
            r = _score_row(str(k), v)
            if r and (r["passed"] is not None or r["seconds"] is not None):
                out[str(k)] = r
    return out


def _score_file_names(state: Path) -> list[str]:
    d = state / "heldout" / "scores"
    try:
        return sorted(p.stem for p in d.glob("*.json"))
    except OSError:
        return []


def version_scores(state: Path, name: str, versions: list[Version] | None = None) -> dict[str, dict[str, Any]]:
    """Held-out scores for a version (or ``base``): the evaluator's score file first, then the
    registry entry, then the eval events of the run that made it."""
    from opentrain.evals.scores import ALIASES, path

    if not (SCORE_NAME.match(name or "") or name in ALIASES):
        return {}
    got = normalize_scores(_read_json(path(state, name)))  # "base" is saved as base:<model>
    if not got and name not in ALIASES:
        got = normalize_scores(_read_json(state / "heldout" / "scores" / f"{name}.json"))
    if got:
        return got
    versions = versions if versions is not None else _versions(state)
    v = next((x for x in versions if x.version == name), None)
    if v is None:
        return {}
    got = normalize_scores(v.scores)
    if got or not v.run_id:
        return got
    try:
        r = get_run(state, v.run_id)
    except NotFound:
        return {}
    for e in _safe_events(r):
        if e.get("kind") != "eval" or not isinstance(e.get("data"), dict):
            continue
        d = e["data"]
        if d.get("version") not in (None, name):
            continue
        model = str(d.get("model") or "")
        if model.startswith("opentrain/") and model.split("/", 1)[1] not in (name, "current"):
            continue
        if isinstance(d.get("task_id"), str):
            row = _score_row(d["task_id"], d)
            if row:
                got[row["task_id"]] = row
        else:
            got.update(normalize_scores(d))
    return got


def score_summary(scores: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = list(scores.values())
    judged = [r for r in rows if r["passed"] is not None]
    passed = [r for r in judged if r["passed"]]
    return {
        "tasks": len(rows),
        "passed": len(passed),
        "pass_rate": round(len(passed) / len(judged), 4) if judged else None,
        "median_seconds": _median([r["seconds"] for r in passed if r["seconds"] is not None]),
    }


# ---------------------------------------------------------------- evals


def evals(state: Path, a: str | None = None, b: str | None = None) -> dict[str, Any]:
    versions = _versions(state)
    names = [v.version for v in versions]
    names += [n for n in _score_file_names(state) if n not in names]
    scored = {n: version_scores(state, n, versions) for n in names}
    choices = [n for n in names if scored[n]]
    if "base" in choices:
        choices = ["base"] + [n for n in choices if n != "base"]
    cur = _current_name(state)
    if b not in choices:
        b = cur if cur in choices else (choices[-1] if choices else None)
    if a not in choices or a == b:
        i = choices.index(b) if b in choices else 0
        a = choices[i - 1] if i > 0 else None
    sa, sb = scored.get(a, {}) if a else {}, scored.get(b, {}) if b else {}
    rows = []
    for tid in sorted(set(sa) | set(sb)):
        ra, rb = sa.get(tid), sb.get(tid)
        pa, pb = (ra or {}).get("passed"), (rb or {}).get("passed")
        if ra is None:
            change = "new"
        elif rb is None:
            change = "dropped"
        elif pa and pb is False:
            change = "regressed"
        elif pa is False and pb:
            change = "fixed"
        elif pa and pb:
            change = "pass"
        else:
            change = "fail"
        ta, tb = (ra or {}).get("seconds"), (rb or {}).get("seconds")
        delta = round(tb - ta, 2) if ta is not None and tb is not None else None
        rows.append({"task_id": tid, "a_passed": pa, "b_passed": pb, "a_seconds": ta, "b_seconds": tb,
                     "delta_seconds": delta,
                     "delta_pct": round(100 * delta / ta, 1) if delta is not None and ta else None,
                     "change": change})
    order = {"regressed": 0, "fixed": 1, "new": 2, "dropped": 3, "pass": 4, "fail": 5}
    rows.sort(key=lambda r: (order[r["change"]], r["task_id"]))
    both = [r for r in rows if r["change"] == "pass" and r["delta_seconds"] is not None]
    return {
        "choices": choices,
        "a": a, "b": b,
        "a_summary": score_summary(sa) if a else None,
        "b_summary": score_summary(sb) if b else None,
        "counts": {k: sum(1 for r in rows if r["change"] == k) for k in order},
        "median_seconds_both_pass": {
            "a": _median([r["a_seconds"] for r in both]), "b": _median([r["b_seconds"] for r in both]),
            "tasks": len(both)},
        "rows": rows,
        "heldout_tasks": _count_tasks(state / "heldout"),
    }


# ---------------------------------------------------------------- versions


def _data_used(manifest: dict[str, Any]) -> dict[str, Any]:
    """A training set in a few numbers: examples per source, what each step took out and why, and which
    proven data recipe it followed (``None`` for the agent's own mix). Never the examples themselves."""
    from opentrain.recipes.data.recipe import preset_of

    src = manifest.get("sources") if isinstance(manifest.get("sources"), dict) else {}
    steps = [s for s in manifest.get("recipe_steps") or [] if isinstance(s, dict) and s.get("dropped")]
    return {"examples": _num(manifest.get("examples")),
            "sources": {k: int(v) for k, v in src.items() if isinstance(v, int)},
            "recipe": preset_of(manifest.get("recipe_hash")),
            "steps": [{"step": str(s.get("step")), "dropped": int(s["dropped"]), "why": str(s.get("why") or "")[:160]}
                      for s in steps]}


def _run_training_data(state: Path, run_id: str | None) -> dict[str, Any]:
    if not run_id:
        return {}
    try:
        r = get_run(state, run_id)
    except NotFound:
        return {}
    out: dict[str, Any] = {}
    for e in _safe_events(r):
        d = e.get("data") if isinstance(e.get("data"), dict) else {}
        if e.get("kind") == "data":
            if "examples" in d and "sources" in d:  # a built training set's manifest: what the data actually was
                out["data_used"] = _data_used(d)
            ids = d.get("task_ids") or d.get("ids") or d.get("tasks")
            out["tasks"] = len(ids) if isinstance(ids, (list, dict)) else _num(d.get("count"))
            out["data_hash"] = d.get("sha256") or d.get("hash") or d.get("digest")
            out["examples"] = _num(d.get("examples"))
        elif e.get("kind") == "recipe":
            out["recipe"] = {k: v for k, v in _scrub(d).items() if isinstance(v, (str, int, float, bool))}
        elif e.get("kind") == "job" and isinstance(d.get("spec"), dict):
            spec = d["spec"]  # the last full (non-smoke) training job says how the run trained
            if isinstance(spec.get("method"), str) and not str(spec.get("name") or "").endswith("-smoke"):
                out["method"] = spec["method"]
        elif e.get("kind") == "gate":
            out["gate"] = _gate_info(d)
        elif e.get("kind") == "spend":
            out["spend_usd"] = round(out.get("spend_usd", 0.0) + (_num(d.get("usd")) or 0.0), 4)
    return out


def versions(state: Path) -> dict[str, Any]:
    vs = _versions(state)
    cur = _current_name(state)
    reg = _read_json(state / "models" / "registry.json")
    history = reg.get("history", []) if isinstance(reg, dict) else []
    out = []
    for v in vs:
        per_task = version_scores(state, v.version, vs)
        summ = score_summary(per_task)
        sc = v.scores if isinstance(v.scores, dict) else {}
        pass_rate = _num(sc.get("pass_rate"))
        med = _num(sc.get("median_seconds"))
        out.append({
            "version": v.version,
            "model_name": v.model_name,
            "run_id": v.run_id,
            "base_model": v.base_model,
            "backend": v.backend,
            "checkpoint": v.checkpoint,
            "decision": v.decision,
            "created_at": v.created_at,
            "current": v.version == cur,
            "pass_rate": pass_rate if pass_rate is not None else summ["pass_rate"],
            "median_seconds": med if med is not None else summ["median_seconds"],
            "heldout_scored": summ["tasks"],
            "dataset": v.dataset,
            "recipe_hash": v.recipe_hash,
            "trained_on": _run_training_data(state, v.run_id),
        })
    can_revert = cur is not None
    previous = None
    if cur:
        live = {v.version: v.decision for v in vs}
        for h in reversed(history):
            if h.get("to") and h["to"] != cur and live.get(h["to"]) == "promoted":
                previous = h["to"]
                break
    base = version_scores(state, "base", vs)
    return {"versions": out, "current": cur, "history": history[-50:], "can_revert": can_revert,
            "revert_to": previous, "base": score_summary(base) if base else None}


def revert(state: Path, why: str = "rolled back from the web UI") -> dict[str, Any]:
    reg = Registry(state)
    before = _current_name(state)
    now = reg.revert(why)
    return {"reverted": before, "current": now.version if now else None}


# ---------------------------------------------------------------- home


def _serving_share(state: Path, days: int = 7) -> dict[str, Any]:
    rows = _read_jsonl(state / "serving" / "requests.jsonl")
    now = datetime.now(UTC)

    def ours(r: dict[str, Any]) -> bool:
        if r.get("fallback") is True or r.get("handoff") is True:
            return False
        if isinstance(r.get("ours"), bool):
            return r["ours"]
        model = str(r.get("model") or r.get("served_by") or "")
        return model.startswith("opentrain") or model == "local"

    # Requests that failed outright did no work for anyone; handoffs count as the frontier's work.
    rows = [r for r in rows if not (isinstance(r.get("status"), int) and r["status"] >= 400)]
    recent = [r for r in rows if (t := _parse_at(r.get("at") or r.get("ts"))) and (now - t).days < days]
    pool = recent if recent else rows
    n_ours = sum(1 for r in pool if ours(r))
    by_version: dict[str, int] = {}
    for r in pool:
        if ours(r):
            key = str(r.get("version") or r.get("model") or "?")
            by_version[key] = by_version.get(key, 0) + 1
    return {
        "requests": len(pool),
        "ours": n_ours,
        "share": round(n_ours / len(pool), 4) if pool else None,
        "window_days": days if recent else None,
        "all_time": len(rows),
        "by_version": by_version,
    }


def home(state: Path) -> dict[str, Any]:
    tf, tf_error = _trainfile(state)
    rec = _record(state)
    latest = None
    last_note = None
    if rec is not None:
        by_run = _by_run(state)
        for r in rec.runs():
            ev = _safe_events(r)
            s = _run_summary(state, r, ev, by_run)
            if latest is None:
                latest = s
            if s["note"]:
                last_note = {"run_id": s["run_id"], "at": s["last_at"], "text": s["note"]}
                break
    committed = None
    if (state / "runs").is_dir():
        try:
            per_run = tf.budget.period_days is None
            committed = Ledger(state, tf.budget).committed(
                run_id=latest["run_id"] if per_run and latest else None)
        except (ValueError, KeyError, TypeError, OSError):
            committed = None
    vs = versions(state)
    cur = next((v for v in vs["versions"] if v["current"]), None)
    store = _training_store(state)
    bench = _latest_bench(state)
    return {
        "state": str(state),
        "opentrain": __version__,
        "exists": state.is_dir(),
        "share": _serving_share(state),
        "current": cur,
        "versions": len(vs["versions"]),
        "budget": {"dollars": tf.budget.dollars, "period_days": tf.budget.period_days,
                   "describe": tf.budget.describe(), "committed_usd": committed,
                   "remaining_usd": round(tf.budget.dollars - committed, 4) if committed is not None else None},
        "goal": tf.goal,
        "trainfile_error": tf_error,
        "latest_run": latest,
        "last_note": last_note,
        "tasks": {"training": len(store.ids()) if store else 0, "heldout": _count_tasks(state / "heldout")},
        "bench": ({"at": bench.get("at"), "yield": (bench.get("yield") or {}).get("verified_candidates"),
                   "sessions": (bench.get("yield") or {}).get("sessions"),
                   "model_share_pct": (bench.get("time") or {}).get("model_share_of_working_time_pct")}
                  if bench else None),
        "trend": [{"version": v["version"], "pass_rate": v["pass_rate"], "median_seconds": v["median_seconds"]}
                  for v in vs["versions"]],
    }


# ---------------------------------------------------------------- data


def _latest_bench(state: Path) -> dict[str, Any] | None:
    files = sorted((state / "bench").glob("bench-*.json")) if (state / "bench").is_dir() else []
    for f in reversed(files):
        data = _read_json(f)
        if isinstance(data, dict):
            return {**data, "file": f.name}
    return None


def _attempts(state: Path, task_id: str) -> dict[str, Any] | None:
    d = state / "attempts" / task_id
    if not d.is_dir():
        return None
    rows = [x for x in (_read_json(p) for p in sorted(d.glob("*.json"))) if isinstance(x, dict)]
    if not rows:
        return None
    passed = [r for r in rows if r.get("passed") is True]
    secs = [s for r in passed if (s := _num(r.get("seconds"))) is not None]
    return {"count": len(rows), "passed": len(passed), "best_seconds": min(secs) if secs else None,
            "median_seconds": _median(secs)}


def _task_row(store: Store, state: Path, tid: str) -> dict[str, Any]:
    folder = store.folder(tid)
    row: dict[str, Any] = {"task_id": tid}
    try:
        meta = tomllib.loads((folder / "task.toml").read_text())
        ot = meta.get("opentrain", {})
        row.update({"repo": ot.get("repo"), "family": ot.get("family") or None,
                    "created_at": ot.get("created_at") or None, "test_command": ot.get("test_command"),
                    "base_commit": (ot.get("base_commit") or "")[:10]})
    except (OSError, ValueError):
        row["error"] = "task.toml unreadable"
    try:
        text = (folder / "instruction.md").read_text()
        row["preview"] = text[:PREVIEW_CHARS]
        row["truncated"] = len(text) > PREVIEW_CHARS
    except OSError:
        row["preview"] = ""
    ctl = _read_json(folder / "controls.json")
    if isinstance(ctl, dict):
        row["controls"] = {"reference": ctl.get("reference"), "noop": ctl.get("noop"),
                           "wrong": ctl.get("wrong"), "seconds": _num(ctl.get("seconds"))}
    row["attempts"] = _attempts(state, tid)
    return row


def data(state: Path) -> dict[str, Any]:
    bench = _latest_bench(state)
    store = _training_store(state)
    tasks = [_task_row(store, state, t) for t in store.ids()] if store else []
    tasks.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    heldout_ids = _read_json(state / "heldout" / "ids.json")
    train_ids = _read_json(state / "tasks" / "train.json")
    y = (bench or {}).get("yield") or {}
    return {
        "bench": {
            "file": bench.get("file"), "at": bench.get("at"), "source": bench.get("source"),
            "yield": {k: y.get(k) for k in ("sessions", "verified_candidates", "repairable", "yield_per_100",
                                            "coding_sessions", "yield_per_coding_session_pct",
                                            "yield_with_repair_per_100", "multi_prompt_candidates")},
            "funnel": y.get("funnel") or [],
            "skip_details": y.get("skip_details") or {},
            "time": bench.get("time"),
            "split": bench.get("split"),
        } if bench else None,
        "built": {
            "training": len(tasks),
            "heldout": _count_tasks(state / "heldout"),
            "split_train_ids": len(train_ids.get("ids", [])) if isinstance(train_ids, dict) else None,
            "split_heldout_ids": len(heldout_ids.get("ids", [])) if isinstance(heldout_ids, dict) else None,
        },
        "tasks": tasks,
    }


def task(state: Path, task_id: str) -> dict[str, Any]:
    """One TRAINING task, in full. Held-out tasks are never served."""
    store = _training_store(state)
    if store is None or not RUN_ID.match(task_id or ""):
        raise NotFound(task_id)
    try:
        if task_id not in store:
            raise NotFound(task_id)
        folder = store.folder(task_id)
    except ValueError as e:
        raise NotFound(task_id) from e
    row = _task_row(store, state, task_id)
    row.pop("preview", None)
    row["instruction"] = (folder / "instruction.md").read_text() if (folder / "instruction.md").exists() else ""
    return row


TASK_FILE_BYTES = 200_000
TASK_FILES = 80


def task_files(state: Path, task_id: str) -> dict[str, Any]:
    """One TRAINING task as its Harbor folder: every file (instruction, task.toml, tests, solution, environment)
    with its text, large or binary files listed without it. Held-out tasks are never served."""
    store = _training_store(state)
    if store is None or not RUN_ID.match(task_id or ""):
        raise NotFound(task_id)
    try:
        if task_id not in store:
            raise NotFound(task_id)
        folder = store.folder(task_id).resolve()
    except ValueError as e:
        raise NotFound(task_id) from e
    files, more = [], 0
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.is_symlink() or folder not in p.resolve().parents:
            continue
        if len(files) >= TASK_FILES:
            more += 1
            continue
        size = p.stat().st_size
        text = None
        if size <= TASK_FILE_BYTES:
            try:
                text = p.read_bytes().decode("utf-8")
            except (OSError, UnicodeDecodeError):
                text = None
        files.append({"path": p.relative_to(folder).as_posix(), "size": size, "text": text})
    row = _task_row(store, state, task_id)
    row.pop("preview", None)
    return {**row, "files": files, "more_files": more}


# ---------------------------------------------------------------- race


def race(state: Path) -> dict[str, Any]:
    d = state / "races"
    files = sorted(d.glob("*.json"), key=lambda p: (p.stat().st_mtime, p.name)) if d.is_dir() else []
    for f in reversed(files):
        body = _read_json(f)
        if body is not None:
            return {"file": f.name, "race": _scrub(body), "count": len(files)}
    return {"file": None, "race": None, "count": 0}


# ---------------------------------------------------------------- skills


_FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.S)


def _skill(path: Path, source: str) -> dict[str, Any] | None:
    try:
        text = path.read_text()[:200_000]
    except OSError:
        return None
    meta: dict[str, str] = {}
    body = text
    m = _FRONT.match(text)
    if m:
        body = text[m.end():]
        for line in m.group(1).splitlines():
            if ":" in line and not line.startswith(" "):
                k, v = line.split(":", 1)
                meta[k.strip().lower()] = v.strip().strip("\"'")
    return {"name": meta.get("name") or path.parent.name, "description": meta.get("description", ""),
            "source": source, "path": str(path), "body": body, "meta": meta}


def skill_roots(state: Path) -> list[tuple[Path, str]]:
    from opentrain.kernel.home import repo_of

    roots = [(repo_of(state) / "skills", "repo"), (state / "skills", "installed")]
    bundled = Path(__file__).resolve().parents[3] / "skills"
    if bundled.is_dir():
        roots.append((bundled, "opentrain"))
    return roots


def skills(state: Path) -> dict[str, Any]:
    seen: set[Path] = set()
    out = []
    for root, source in skill_roots(state):
        if not root.is_dir():
            continue
        for p in sorted(root.glob("*/SKILL.md")):
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            s = _skill(p, source)
            if s:
                out.append(s)
    return {"skills": out, "roots": [str(r) for r, _ in skill_roots(state)]}


# ---------------------------------------------------------------- policy


def _describe(tf: trainfile_mod.Trainfile) -> dict[str, Any]:
    return {
        "goal": tf.goal,
        "budget": tf.budget.describe(),
        "promote": tf.promote,
        "allow_regressions": tf.allow_regressions,
        "runtime": tf.runtime,
        "trainer": tf.trainer,
        "base_model": tf.base_model,
        "data": tf.data,
        "uploads_need_approval": tf.uploads_need_approval,
        "heldout": f"{tf.heldout_fraction:.0%}",
        "eval_cap": tf.eval_cap,
        "watch": tf.watch.__dict__ if tf.watch else None,
        "serve": tf.serve,
        "provider": tf.provider,
    }


def policy(state: Path) -> dict[str, Any]:
    p = trainfile_path(state)
    exists = p.is_file()
    text = p.read_text() if exists else trainfile_mod.DEFAULT
    try:
        parsed, error = _describe(trainfile_mod.parse(text, str(p))), None
    except trainfile_mod.TrainfileError as e:
        parsed, error = None, str(e)
    return {"path": str(p), "exists": exists, "text": text, "parsed": parsed, "error": error,
            "keys": list(trainfile_mod.KEYS)}


def save_policy(state: Path, text: str) -> dict[str, Any]:
    """Validate with the real parser, then write. Raises ``TrainfileError`` and writes nothing if invalid."""
    if not isinstance(text, str):
        raise trainfile_mod.TrainfileError("the Trainfile must be text")
    if len(text) > 64_000:
        raise trainfile_mod.TrainfileError("the Trainfile is too long")
    p = trainfile_path(state)
    tf = trainfile_mod.parse(text, str(p))
    if not text.endswith("\n"):
        text += "\n"
    tmp = p.with_name(".Trainfile.tmp")
    tmp.write_text(text)
    tmp.replace(p)
    return {"saved": str(p), "parsed": _describe(tf)}


# ---------------------------------------------------------------- models (the home page)
#
# A model here is one set of sealed tasks and everything scored on it: the coding tasks mined from the
# person's history, or one dataset's held-out rows. Its climb starts at the base model; each trained version
# is compared task by task with the best before it, and only a clear win moves the climb up.


def verdict(learned: int, lost: int) -> str:
    """``better``, ``worse``, ``close`` or ``same``, from the tasks that changed between two models: the exact sign
    test in ``evals.attempts``, so a gap chance could explain (five of five is p = 0.0625) is never called a win."""
    from opentrain.evals.attempts import verdict as sign_verdict

    return sign_verdict(learned, lost)


def _climb(base: str | None, attempts: list[dict[str, Any]], passed: dict[str, dict[str, bool | None]]) -> str | None:
    """Annotate ``attempts`` (oldest first) with what each learned and lost against the best before it, and
    its verdict. Returns the best: the base, moved up only by an attempt that was clearly better."""
    best = base
    for a in attempts:
        mine, theirs = passed.get(a["name"], {}), passed.get(best, {}) if best else {}
        both = [t for t in mine if t in theirs and mine[t] is not None and theirs[t] is not None]
        learned = sum(1 for t in both if mine[t] and not theirs[t])
        lost = sum(1 for t in both if theirs[t] and not mine[t])
        a.update(vs=best, learned=learned, lost=lost, verdict=verdict(learned, lost) if best else "same")
        if base:
            original = passed[base]
            shared = [t for t, outcome in mine.items() if outcome is not None and original.get(t) is not None]
            a["baseline_comparison"] = {
                "tasks": len(shared), "before": sum(bool(original[t]) for t in shared),
                "after": sum(bool(mine[t]) for t in shared),
                "fixed": sum(bool(mine[t] and not original[t]) for t in shared),
                "regressed": sum(bool(original[t] and not mine[t]) for t in shared),
            }
        if best is None or a["verdict"] == "better":
            best = a["name"]
    return best


def _count(passed: dict[str, bool | None]) -> dict[str, int]:
    graded = [v for v in passed.values() if v is not None]
    return {"passed": sum(1 for v in graded if v), "tasks": len(graded)}


def _method(state: Path, run_id: str | None) -> str | None:
    """How a version was trained (``sft``, ``rejection``, ``opd``, ``rl``): the run's recipe when it logged one,
    else the method of the training job it launched. The Recipes page matches runs to methods by this."""
    got = _run_training_data(state, run_id)
    recipe = got.get("recipe") or {}
    return recipe.get("method") or got.get("method") or recipe.get("name")


def _coding_scores(state: Path, vs: list[Version], cur: str | None) -> tuple[bool, list[dict[str, Any]], dict[str, dict[str, bool | None]]]:
    """Whether the base model was scored, every trained coding version that was (oldest first), and each one's
    pass or fail per sealed task id."""
    mined = [v for v in vs if not v.dataset]
    passed: dict[str, dict[str, bool | None]] = {}
    base = version_scores(state, "base", vs)
    if base:
        passed["base"] = {t: r["passed"] for t, r in base.items()}
    attempts = []
    for v in sorted(mined, key=lambda v: v.created_at or ""):
        got = version_scores(state, v.version, vs)
        if not got:
            continue
        passed[v.version] = {t: r["passed"] for t, r in got.items()}
        attempts.append({"name": v.version, "time": v.created_at, "base_model": v.base_model,
                         "method": _method(state, v.run_id), "data": _run_training_data(state, v.run_id).get("data_used"), "live": v.version == cur,
                         **_count(passed[v.version])})
    return bool(base), attempts, passed


def _coding_model(state: Path, vs: list[Version], cur: str | None) -> dict[str, Any] | None:
    sealed = _count_tasks(state / "heldout")
    base, attempts, passed = _coding_scores(state, vs, cur)
    if not sealed and not passed:
        return None
    best = _climb("base" if base else None, attempts, passed)
    return {"id": "coding", "kind": "coding", "name": "Coding", "about": "sealed tasks from your coding history",
            "tasks": sealed, "base": {"name": "base", **_count(passed["base"])} if base else None,
            "attempts": attempts, "best": best, "in_use": cur if any(a["live"] for a in attempts) else None,
            "scored": bool(base or attempts)}


def _dataset_model(state: Path, name: str, vs: list[Version], cur: str | None, base_model: str | None) -> dict[str, Any]:
    from opentrain.app.board import grid
    from opentrain.kernel.tools.data import summarize

    summary = summarize(state, name)
    g = grid(state, name)
    passed = {c["target"]: {r["id"]: r["cells"][c["target"]]["passed"] for r in g["rows"] if c["target"] in r["cells"]}
              for c in g["columns"]}
    mine = sorted((v for v in vs if v.dataset == name and v.version in passed), key=lambda v: v.created_at or "")
    models = [c for c in g["columns"] if c["kind"] == "model"]
    wanted = mine[0].base_model if mine else base_model
    base = next((c["target"] for c in models if c["target"] == wanted), None)
    if base is None and models:
        base = min(models, key=lambda c: c["score"])["target"]
    attempts = [{"name": v.version, "time": v.created_at, "base_model": v.base_model, "method": _method(state, v.run_id), "data": _run_training_data(state, v.run_id).get("data_used"),
                 "live": v.version == cur, **_count(passed[v.version])} for v in mine]
    best = _climb(base, attempts, passed)
    grader = summary.get("grader")
    return {"id": name, "kind": "dataset", "name": name,
            "about": summary.get("description") or (f"held-out rows, graded by {grader}" if grader else "held-out rows"),
            "tasks": (summary.get("counts") or {}).get("heldout", 0),
            "base": {"name": base, **_count(passed[base])} if base else None,
            "attempts": attempts, "best": best, "in_use": cur if any(a["live"] for a in attempts) else None,
            "scored": bool(base or attempts)}


def models(state: Path) -> dict[str, Any]:
    """Every set of sealed tasks the project has, each with its climb from the base model. ``scored`` is false
    until the base model or a trained version has been scored on it: sealed tasks alone are not yet a model,
    and the home page offers to start one instead of listing it."""
    from opentrain.data.datasets import DatasetError, Datasets

    vs = _versions(state)
    cur = _current_name(state)
    out = []
    coding = _coding_model(state, vs, cur)
    if coding:
        out.append(coding)
    base_model = _trainfile(state)[0].base_model
    try:
        names = Datasets(state).names()
    except (DatasetError, OSError):
        names = []
    for n in names:
        try:
            out.append(_dataset_model(state, n, vs, cur, base_model))
        except (DatasetError, OSError, KeyError, ValueError):
            continue
    return {"models": out}


_MINED_ID = re.compile(r"^(?P<repo>.+)-[A-Za-z0-9]{1,12}-[0-9a-f]{6}$")


def _sealed_ids(state: Path) -> list[str]:
    """The sealed coding task ids: folder names only, nothing inside a task folder is opened."""
    try:
        return sorted(p.name for p in (state / "heldout").iterdir() if (p / "task.toml").is_file())
    except OSError:
        return []


def sealed_tasks(state: Path, model: str) -> dict[str, Any]:
    """One model's sealed tasks, task by task: each id, the repo it was mined from (part of the id), and pass or
    fail for the base model and every trained version. What a task asks and how it is tested never leaves."""
    if model != "coding":
        raise NotFound(model)
    vs = _versions(state)
    base, attempts, passed = _coding_scores(state, vs, _current_name(state))
    columns = (["base"] if base else []) + [a["name"] for a in attempts]
    ids = sorted(set(_sealed_ids(state)) | {t for col in passed.values() for t in col})
    rows = []
    for tid in ids:
        m = _MINED_ID.match(tid)
        rows.append({"id": tid, "repo": m.group("repo") if m else None,
                     "results": {c: passed.get(c, {}).get(tid) for c in columns}})
    return {"model": model, "columns": columns, "tasks": rows}


def web_search(state: Path) -> dict[str, Any]:
    """What web search is using, for the person (the recipe design's live checklist): never starts anything."""
    from opentrain.recipes import searxng

    return searxng.engines()


def recipes(state: Path) -> dict[str, Any]:
    """Every recipe in one list: the built-in data recipes and training methods, each with where it is proven, and
    the designed recipes from every project (``designed``), each with how it did. What the built-ins did on the
    person's own models comes from ``models``."""
    from opentrain.recipes.data.recipe import PRESETS
    from opentrain.recipes.defaults import METHODS, PROVEN

    from opentrain.recipes import library

    return {"data": [{"id": k, "name": p["name"], "what": p["what"], "proven": p["proven"]} for k, p in PRESETS.items()],
            "methods": [{"id": k, "what": v, "proven": PROVEN.get(k)} for k, v in METHODS.items()],
            "designed": library.listing(state)}


def recipe_export(state: Path, recipe_id: str, fmt: str = "md") -> tuple[str, str]:
    """One saved recipe to share, as Markdown or JSON: links, steps, settings and sources, never data rows."""
    import json as _json

    from opentrain.recipes import design, library

    r = library.find(recipe_id)
    if not r:
        raise NotFound(f"no saved recipe {recipe_id!r}")
    keep = {k: v for k, v in r.items() if k not in ("state", "page", "saved_at", "project", "uses", "version")}
    done = library.results()
    variants = [{"id": v.get("id"), "changes": v.get("changes"), "result": done.get(v.get("id") or "")}
                for v in r.get("variants") or []]
    keep["variants"] = variants
    if fmt != "json":
        try:
            md = design.render(design.check(keep))
            if variants:  # the recipe as designed, then each variant that ran, with its own score
                md += "\n\n## Variants\n\n" + "\n".join(
                    f"- {v['id']}: " + ", ".join(f"{k} {_json.dumps(x, default=str)}" for k, x in (v["changes"] or {}).items())
                    + f" ({v['result'] or 'not run yet'})" for v in variants)
            return md + "\n", "text/markdown"
        except design.RecipeError:  # saved under an older format: its JSON still says everything
            pass
    return _json.dumps(keep, indent=1, default=str) + "\n", "application/json"


# ---------------------------------------------------------------- a chat's evidence, for the Live workspace
#
# Three views the chat's tabs render, each scoped to one chat (and the subagent chats it started), read from
# records OpenTrain already keeps. Values come from persisted data, never from agent prose; a missing value is
# None or "unknown", never a zero. Shapes (agent D builds the UI on these):
#
# chat_comparison(project, sid, a=None, b=None) -> Metrics tab "Did it work?"
#   {available: bool, baseline: Side|None, candidate: Side|None, choices: [score name],
#    matched: int (task ids scored on both sides), graded_both: int (matched and graded on both: the denominator
#    of fixed/regressed/unchanged and of both rates), comparable: bool, limits: [str],
#    counts: {fixed, regressed, unchanged_pass, unchanged_fail, ungraded, incomparable, new, dropped},
#    rates: {baseline, candidate: fraction on graded_both | None, delta_points: float | None (unrounded fractions,
#            in percentage points, rounded to 0.1 at the end)},
#    rows: [{task_id, baseline: bool|None (scored once), candidate, change (by pass rate), baseline_attempts:
#     {passes, attempts, rate}|None, candidate_attempts}] regressions first, then fixed,
#          ungraded, incomparable, new, dropped, unchanged,
#    provisional: bool (an eval in this chat is still running: no verdict yet), running: [{id, title, state,
#    progress}]}
#   Side = {name, at (unix s), tasks (unique task ids), attempts (score rows), graded, passed,
#           pass_rate (passed/graded over its own tasks | None)}
#   change is one of fixed (fail->pass), regressed (pass->fail), unchanged_pass, unchanged_fail, ungraded (either
#   side did not reach a verdict), incomparable (task or protocol digest differs), new (candidate only),
#   dropped (baseline only). Repeated rows for one task id: the last one is the task's result (as the gate).
#
# job_evidence(job) -> merged into each Runs record and each /api/job record (a raw job pushed by an event
#   carries only what was stored: a missing `release` there means unknown too)
#   {release: {state: pending|released|failed|not_needed|unknown, at, evidence} ("unknown" when
#    no producer wrote one), cost_status: {usd: float|None, source: str ("unknown" when absent),
#    settlement: billed|estimate|pending|running|unknown, final_cost_pending: bool}}
#
# chat_manifest(project, sid) -> Data tab, merged into /api/session/{sid}/data as "manifest"
#   {available: bool, manifest_id: str|None, format: str|None,
#    output: {kind: sft|rl|dataset, unit: str, count: int|None, tasks: int|None, path: str|None, sha256: str|None},
#    sources: [{name, kind, count (rows in), kept (rows in the output) | None, snapshot_id: str|None}],
#    recipe: {name (preset id) | None, hash, seed, filters: [str], mix: {source: weight} | None,
#             steps: [{step, in, out, dropped, added, why, examples: [training id], samples: [{id, ask?}],
#                      changes: [{id, before: View, after: View}]}]} | None,
#    exclusions: [{step, reason, count, examples: [{id, ask?}]}],
#    split: {train: int|None, heldout: int|None, split_id: str|None, overlap_check: {ran, dropped, method}|None,
#            frozen: [{folder, data_sha256, split_id}]},
#    grader: {type, fingerprint} | None,
#    final_examples: [{index, ask, answer, turns, source}] (at most 3, from the training file only)}
#   View = {ask, answer, turns, learned_replies}. Held-out rows appear as counts and ids of the split only.


def _chat_scores(project: Any, sid: str) -> dict[str, tuple[float, dict[str, Any]]]:
    """This chat's own score files by name: (written at, body)."""
    from opentrain.app.views import chat_sessions
    from opentrain.evals.scores import file_stem

    root = project.state / "heldout" / "scores" / "by-chat"
    out: dict[str, tuple[float, dict[str, Any]]] = {}
    for s in chat_sessions(project, sid):
        for p in (root / file_stem(s)).glob("*.json"):
            body = _read_json(p)
            if isinstance(body, dict):
                name = str(body.get("name") or p.stem)
                at = p.stat().st_mtime
                if name not in out or out[name][0] < at:
                    out[name] = (at, body)
    return out


def _side(name: str, at: float, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """One model's results by the shared policy (``evals.attempts``): each task's passes, graded attempts and rate."""
    from opentrain.evals.attempts import tally

    rows = [r for r in body.get("scores") or [] if isinstance(r, dict) and isinstance(r.get("task_id"), str)]
    by, counts = tally(rows)
    rates = [t["rate"] for t in by.values() if t["rate"] is not None]
    return ({"name": name, "at": at, "tasks": counts["tasks"], "attempts": counts["attempts"],
             "graded": counts["graded_tasks"], "passed": sum(t["passes"] for t in by.values()),
             "graded_attempts": counts["graded_attempts"],
             "pass_rate": sum(rates) / len(rates) if rates else None}, by)


def rate_change(a: float | None, b: float | None) -> str:
    from opentrain.evals.attempts import change

    return change(a, b)


def chat_comparison(project: Any, sid: str, a: str | None = None, b: str | None = None) -> dict[str, Any]:
    """Baseline against candidate on matched task ids, from this chat's own score files (shape above)."""
    from opentrain.app.views import chat_sessions

    scores = _chat_scores(project, sid)
    order = sorted(scores, key=lambda n: scores[n][0])
    sids = chat_sessions(project, sid)
    running = [{"id": j["id"], "title": j.get("title"), "state": j.get("state"), "progress": j.get("progress")}
               for s in sids for j in project.store.find("job", session_id=s)
               if j.get("kind") == "eval" and j.get("state") in ("queued", "running", "starting", "pending")]
    empty = {"available": False, "baseline": None, "candidate": None, "choices": order, "matched": 0,
             "graded_both": 0, "comparable": False, "limits": [], "rows": [], "rates": None,
             "counts": {k: 0 for k in CHANGES}, "provisional": bool(running), "running": running}
    if b not in scores:  # the newest trained model, never a re-scored base, so a fix can't read as a regression
        trained = [n for n in order if not (n == "base" or n.startswith("base:"))]
        b = trained[-1] if trained else (order[-1] if order else None)
    if a not in scores or a == b:
        bases = [n for n in order if n != b and (n == "base" or n.startswith("base:"))]
        rest = [n for n in order if n != b]
        a = bases[0] if bases else (rest[-1] if rest else None)
    if a is None or b is None:
        return {**empty, "candidate": _side(b, *scores[b])[0] if b else None,
                "limits": ["only one model is scored in this chat: nothing to compare against yet"] if b else []}
    base, ra = _side(a, *scores[a])
    cand, rb = _side(b, *scores[b])
    rows, limits = [], []
    for tid in sorted(set(ra) | set(rb)):
        x, y = ra.get(tid), rb.get(tid)
        if x is None:
            change = "new"
        elif y is None:
            change = "dropped"
        elif any(x.get(k) and y.get(k) and x[k] != y[k] for k in ("task_digest", "protocol_digest")):
            change = "incomparable"
        else:
            change = rate_change(x["rate"], y["rate"])
        rows.append({"task_id": tid, "baseline": _verdict_of(x), "candidate": _verdict_of(y), "change": change,
                     "baseline_attempts": _attempts_of(x), "candidate_attempts": _attempts_of(y)})
    rows.sort(key=lambda r: (CHANGES.index(r["change"]), r["task_id"]))
    counts = {k: sum(r["change"] == k for r in rows) for k in CHANGES}
    both = [r for r in rows if r["change"] in ("fixed", "regressed", "unchanged_pass", "unchanged_fail")]
    rate_a = sum(ra[r["task_id"]]["rate"] for r in both) / len(both) if both else None
    rate_b = sum(rb[r["task_id"]]["rate"] for r in both) / len(both) if both else None
    if counts["incomparable"]:
        limits.append(f"{_n(counts['incomparable'], 'task')} changed or were scored differently between the two: left out")
    if counts["ungraded"]:
        limits.append(f"{_n(counts['ungraded'], 'task')} did not reach a verdict on one side: left out, not counted as fails")
    if counts["new"] or counts["dropped"]:
        limits.append(f"{_n(counts['new'], 'task')} scored only for {b}, {counts['dropped']} only for {a}: left out")
    if running:
        limits.append("an evaluation in this chat is still running: these numbers are provisional")
    return {"available": True, "baseline": base, "candidate": cand, "choices": order,
            "matched": len(set(ra) & set(rb)), "graded_both": len(both), "comparable": bool(both),
            "limits": limits, "counts": counts, "rows": rows,
            "rates": {"baseline": rate_a, "candidate": rate_b,
                      "delta_points": round((rate_b - rate_a) * 100, 1) if both else None},
            "provisional": bool(running), "running": running}


def _verdict_of(t: dict[str, Any] | None) -> bool | None:
    """A binary verdict only where the task was scored once; several attempts are read by their rate instead."""
    return None if not t or t["rate"] is None else (t["rate"] == 1 if t["attempts"] == 1 else None)


def _attempts_of(t: dict[str, Any] | None) -> dict[str, Any] | None:
    return {"passes": t["passes"], "attempts": t["attempts"], "rate": t["rate"]} if t and t["attempts"] else None


def _n(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


CHANGES = ("regressed", "fixed", "ungraded", "incomparable", "new", "dropped", "unchanged_fail", "unchanged_pass")
"""Comparison row kinds, in the order they are listed: losses first."""

ENDED_STATES = ("succeeded", "failed", "cancelled")


def job_evidence(job: dict[str, Any]) -> dict[str, Any]:
    """A job's resource release and cost as recorded (shape above): ``unknown`` where nothing recorded them."""
    rel = job.get("release") if isinstance(job.get("release"), dict) else None
    release = {"state": "unknown", "at": None, "evidence": None, **(rel or {})}  # passed through as written
    release["state"] = str(release.get("state") or "unknown")
    usd, source = job.get("cost_usd"), job.get("cost_source")
    ended = job.get("state") in ENDED_STATES
    if source and source != "estimate":
        settlement = "billed"
    elif source == "estimate":
        settlement = "pending" if ended else "estimate"
    elif not ended and (usd is not None or job.get("estimate_usd")):
        settlement = "running"
    else:
        settlement = "unknown"
    return {"release": release, "cost_status": {"usd": usd if isinstance(usd, (int, float)) else None,
                                         "source": source or "unknown", "settlement": settlement,
                                         "final_cost_pending": settlement == "pending"}}


SOURCE_KINDS = {"attempts": "verified passes", "traces": "your sessions", "public": "public agent runs"}


def _final_examples(path: Path, n: int = 3) -> list[dict[str, Any]]:
    from opentrain.recipes.data.recipe import view

    out: list[dict[str, Any]] = []
    try:
        with path.open() as f:
            for i, line in enumerate(f):
                if len(out) >= n:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                v = view(row)
                out.append({"index": i, "ask": v["ask"], "answer": v["answer"], "turns": v["turns"],
                            "source": (row.get("meta") or {}).get("source")})
    except (OSError, ValueError):
        pass
    return out


def chat_manifest(project: Any, sid: str) -> dict[str, Any]:
    """This chat's training set as built: sources, recipe and its steps, exclusions, split and output (shape above)."""
    import hashlib

    from opentrain.app.views import run_id
    from opentrain.kernel.runspace import training_set
    from opentrain.recipes.data.recipe import preset_of

    rid = run_id(project, sid)
    path, mpath = training_set(project.state, rid)
    m = _read_json(mpath)
    if not isinstance(m, dict):
        return {"available": False, "manifest_id": None, "format": None, "output": None, "sources": [],
                "recipe": None, "exclusions": [], "split": None, "grader": None, "final_examples": []}
    from opentrain.recipes.hack_hour import FORMAT as RL_FORMAT

    fmt = m.get("format")
    kind = "rl" if fmt == RL_FORMAT else "dataset" if m.get("dataset") else "sft"
    tasks = m.get("tasks") if isinstance(m.get("tasks"), list) else []
    unit = {"rl": "reward-weighted trajectories", "dataset": "examples"}.get(
        kind, "requests" if m.get("unit") == "request" else "examples")
    steps_in = [s for s in m.get("recipe_steps") or [] if isinstance(s, dict)]
    snaps = m.get("source_snapshots") if isinstance(m.get("source_snapshots"), dict) else {}
    first = (steps_in[0].get("kept") if steps_in and steps_in[0].get("step") == "in" else None) or {}
    kept = m.get("sources") if isinstance(m.get("sources"), dict) else {}
    names = list(dict.fromkeys([*snaps, *first, *kept]))
    sources = [{"name": n, "kind": SOURCE_KINDS.get(n, "dataset" if kind == "dataset" else n),
                "count": (snaps.get(n) or {}).get("rows", first.get(n)), "kept": kept.get(n),
                "snapshot_id": (snaps.get(n) or {}).get("id")} for n in names]
    steps, prev = [], sum(first.values()) if first else None
    for s in steps_in:
        if s.get("step") == "in":
            continue
        out_n = sum(v for v in (s.get("kept") or {}).values() if isinstance(v, int)) if s.get("kept") is not None else None
        steps.append({"step": s.get("step"), "in": prev, "out": out_n, "dropped": s.get("dropped", 0),
                      "added": s.get("added", 0), "why": s.get("why"), "examples": s.get("examples") or [],
                      "samples": s.get("samples") or [], "changes": s.get("changes") or []})
        prev = out_n
    recipe = m.get("recipe") if isinstance(m.get("recipe"), dict) else None
    exclusions = [{"step": s["step"], "reason": s["why"], "count": s["dropped"],
                   "examples": s["samples"] or [{"id": i} for i in s["examples"][:2]]} for s in steps if s["dropped"]]
    by_reason: dict[str, list[str]] = {}
    for sk in m.get("skipped") or []:  # rows that never became examples, before the recipe ran
        if isinstance(sk, dict):
            by_reason.setdefault(str(sk.get("reason") or "unusable")[:160], []).append(str(sk.get("task_id") or "?"))
    exclusions += [{"step": "build", "reason": r, "count": len(ids), "examples": [{"id": i} for i in ids[:2]]}
                   for r, ids in by_reason.items()]
    split = m.get("split") if isinstance(m.get("split"), dict) else {}
    frozen = []
    if rid:
        for snap in sorted((project.state / "data" / "runs").glob(f"{rid}-*/snapshot.json")):
            d = _read_json(snap) or {}
            frozen.append({"folder": snap.parent.name, "data_sha256": (d.get("data_sha256") or "")[:16] or None,
                           "split_id": d.get("split_id") or ((d.get("heldout_sha256") or "")[:16] or None)})
    heldout = split.get("heldout")
    if heldout is None and kind != "dataset":  # a build before split ids were recorded: the sealed set now
        try:
            from opentrain.data.tasks import HeldoutStore

            heldout = len(HeldoutStore(project.state).ids())
        except Exception:  # noqa: BLE001 - a count is a help; the tab works without it
            heldout = None
    try:
        body = mpath.read_bytes()
    except OSError:
        body = b""
    return {"available": True, "manifest_id": hashlib.sha256(body).hexdigest()[:16] if body else None, "format": fmt,
            "output": {"kind": kind, "unit": unit, "count": _num(m.get("examples")),
                       "tasks": len(tasks) if kind == "rl" else (len(tasks) or None),
                       "path": m.get("file") or (str(path) if path.is_file() else None),
                       "sha256": (m.get("sha256") or "")[:16] or None},
            "sources": sources,
            "recipe": {"name": preset_of(m.get("recipe_hash")), "hash": m.get("recipe_hash"),
                       "seed": recipe.get("seed"), "filters": recipe.get("filters") or [], "mix": recipe.get("mix"),
                       "steps": steps} if recipe else None,
            "exclusions": exclusions,
            "split": {"train": _num(m.get("examples")), "heldout": heldout, "split_id": split.get("id"),
                      "overlap_check": m.get("overlap_check"), "frozen": frozen},
            "grader": m.get("grader"),
            "final_examples": _final_examples(path) if path.is_file() else []}
