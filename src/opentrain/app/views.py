"""What a chat's Data, Metrics and Runs tabs show, read from what OpenTrain already keeps.

Data: the tasks to learn from (with how each model did on them), the sealed tasks as counts only (their
contents stay sealed in the app too), this chat's training set example by example, and why trace
examples were kept or held back. Metrics: every model's score on the sealed tasks, and how each model
did on the training tasks. Runs: each job's compute: provider, GPU, rate, settings, time and cost.

Read-only, and cheap enough to call on every refresh.
"""

from __future__ import annotations

import functools
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PATCH_CAP = 60_000
CONTENT_CAP = 20_000


def run_id(project: Any, sid: str) -> str | None:
    s = project.session(sid) or {}
    root = s.get("parent_id") or sid
    meta = ((project.session(root) or {}) if root != sid else s).get("metadata") or {}
    return meta.get("run_id")


@functools.lru_cache(maxsize=256)
def _repo_name(repo: str) -> str:
    """A repo's short name: its remote's (``bandr-ai/bandits`` -> ``bandits``), so a clone in a scratch folder
    reads as the project it is; else the folder's."""
    import subprocess

    folder = Path(str(repo).rstrip("/"))
    try:
        r = subprocess.run(["git", "-C", str(folder), "remote", "get-url", "origin"], capture_output=True, text=True,
                           timeout=5)
        url = r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        url = ""
    name = url.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1].removesuffix(".git") if url else ""
    return name or folder.name or str(repo)


def _patch_size(patch: str) -> tuple[int, int]:
    """(files, changed lines) of a unified diff."""
    files = lines = 0
    for line in patch.splitlines():
        if line.startswith("diff --git"):
            files += 1
        elif line.startswith(("+++", "---")):
            continue
        elif line.startswith(("+", "-")):
            lines += 1
    return files, lines


def _read(p: Path, cap: int | None = None) -> str:
    try:
        text = p.read_text(errors="replace")
    except OSError:
        return ""
    return text if cap is None or len(text) <= cap else text[:cap] + f"\n… ({len(text) - cap} more characters)"


def _attempts_by_task(state: Path) -> dict[str, list[Any]]:
    from opentrain.evals.sample import load_attempts

    by: dict[str, list[Any]] = defaultdict(list)
    try:
        for a in load_attempts(state):
            by[a.task_id].append(a)
    except Exception:  # noqa: BLE001 - one unreadable attempt must not blank the tab
        pass
    return by


# ------------------------------------------------------------------ data


def data(project: Any, sid: str) -> dict[str, Any]:
    from opentrain.data.tasks import HeldoutStore, Store
    from opentrain.kernel.runspace import training_set

    state: Path = project.state
    by_task = _attempts_by_task(state)
    sids = chat_sessions(project, sid)
    items, repos = [], defaultdict(lambda: {"training": 0, "sealed": 0})
    for t in Store(state):
        folder = Store(state).folder(t.task_id)
        files, lines = _patch_size(_read(folder / "solution" / "solution.patch"))
        tries = [a for a in by_task.get(t.task_id, []) if getattr(a, "session_id", "") in sids]
        models: dict[str, dict[str, int]] = {}
        for a in tries:
            m = models.setdefault(a.model, {"passed": 0, "tries": 0, "graded": 0, "ungraded": 0})
            m["tries"] += 1
            m["passed"] += int(a.passed is True and a.graded)
            m["graded"] += int(a.graded and a.passed is not None)
            m["ungraded"] += int(not a.graded or a.passed is None)
        name = _repo_name(t.repo)
        repos[name]["training"] += 1
        items.append({"id": t.task_id, "repo": name, "family": t.family, "instruction": t.instruction[:400],
                      "test_command": t.test_command, "created_at": t.created_at, "files": files, "lines": lines,
                      "rewritten": (t.meta or {}).get("instruction_source") == "rewritten",
                      "models": models})
    sealed = 0
    for t in HeldoutStore(state):  # counts only: what a sealed task asks stays sealed
        sealed += 1
        repos[_repo_name(t.repo)]["sealed"] += 1

    rid = run_id(project, sid)
    path, manifest_path = training_set(state, rid)
    manifest = _json(manifest_path)
    training = None
    if manifest or path.is_file():
        tasks = (manifest or {}).get("tasks") or []
        training = {"run_id": rid, "examples": (manifest or {}).get("examples") or _count_lines(path),
                    "from_traces": (manifest or {}).get("from_traces") or 0, "from_tasks": len(tasks),
                    "models": dict(Counter(x.get("model") or "?" for x in tasks)),
                    "skipped": (manifest or {}).get("skipped") or [], "bytes": path.stat().st_size if path.is_file() else 0,
                    "sizes": _sizes(path)}
    frozen = [{"folder": p.parent.name, "examples": (_json(p) or {}).get("examples")}
              for p in sorted((state / "data" / "runs").glob(f"{rid}-*/manifest.json"))] if rid else []

    traces = {"imported": _count_lines(state / "traces" / "examples.jsonl"), "kept": 0, "held_back": {}}
    if traces["imported"]:
        try:
            from opentrain.kernel.tools.coding import trace_examples

            keep, dropped = trace_examples(state)
            traces.update(kept=len(keep), held_back=dropped)
        except Exception as exc:  # noqa: BLE001
            traces["error"] = str(exc)[:200]

    datasets = []
    try:
        from opentrain.data.datasets import Datasets
        from opentrain.kernel.tools.data import summarize

        datasets = [summarize(state, n) for n in Datasets(state).names()]
    except Exception:  # noqa: BLE001
        pass

    return {"tasks": {"training": len(items), "sealed": sealed, "items": items,
                      "repos": [{"repo": k, **v} for k, v in sorted(repos.items())]},
            "training_set": training, "frozen": frozen, "traces": traces, "datasets": datasets,
            "chat": {"started": bool(training or frozen or _chat_did_data(project, sid))}}


DATA_JOBS = {"import", "mine", "generate", "prove", "sample", "eval", "train", "rewrite", "command"}
"""Job kinds that mean a chat has started on data or training: its Data tab shows the project's data from then."""


def _chat_did_data(project: Any, sid: str) -> bool:
    """Whether this chat (or a subagent of it) has started on data: a data or training job, or a recipe."""
    sids = chat_sessions(project, sid)
    if any(j.get("session_id") in sids and (j.get("kind") in DATA_JOBS or j.get("backend_job"))
           for j in project.store.find("job")):
        return True
    try:
        from opentrain.recipes import recipe as recipes

        r = recipes.get(project, sid) or {}
        return any(r.get(part) for part in ("data", "training"))
    except Exception:  # noqa: BLE001 - a recipe that cannot be read is not a reason to show everything
        return False


def task(state: Path, task_id: str) -> dict[str, Any]:
    """One training task in full: what it asks, the reference answer, the check, every attempt. Sealed
    tasks are refused here as everywhere."""
    from opentrain.data.tasks import HeldoutStore, Store

    if task_id in HeldoutStore(state):
        raise PermissionError("that task is sealed")
    store = Store(state)
    if task_id not in store:
        raise KeyError(f"no task {task_id}")
    t, folder = store.get(task_id), store.folder(task_id)
    patch = _read(folder / "solution" / "solution.patch")
    files, lines = _patch_size(patch)
    c = store.controls(task_id)
    atts = sorted(_attempts_by_task(state).get(task_id, []), key=lambda a: a.model)
    return {"id": t.task_id, "repo": t.repo, "repo_name": _repo_name(t.repo), "instruction": t.instruction,
            "base_commit": t.base_commit, "reference_commit": t.reference_commit, "test_command": t.test_command,
            "test_files": list(t.test_files), "created_at": t.created_at, "family": t.family, "meta": t.meta,
            "patch": patch[:PATCH_CAP], "files": files, "lines": lines,
            "controls": None if c is None else {"valid": c.valid, "reason": c.reason(), "seconds": c.seconds},
            "attempts": [{"model": a.model, "passed": a.passed if a.graded else None, "seconds": a.seconds, "tool_calls": a.tool_calls,
                          "tokens_in": a.tokens_in, "tokens_out": a.tokens_out, "cost_usd": a.cost_usd,
                          "end_reason": getattr(a, "end_reason", None), "error": a.error,
                          "patch": (a.patch or "")[:PATCH_CAP]} for a in atts]}


def training_rows(project: Any, sid: str, offset: int = 0, limit: int = 50) -> dict[str, Any]:
    """This chat's training set, one line per example: where it comes from and its shape."""
    from opentrain.kernel.runspace import training_set

    path, _ = training_set(project.state, run_id(project, sid))
    rows, total = [], 0
    if path.is_file():
        with path.open() as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                total += 1
                if offset <= i < offset + limit:
                    rows.append({"index": i, **_shape(json.loads(line))})
    return {"total": total, "offset": offset, "rows": rows}


def training_row(project: Any, sid: str, index: int) -> dict[str, Any]:
    from opentrain.kernel.runspace import training_set

    path, _ = training_set(project.state, run_id(project, sid))
    with path.open() as f:
        for i, line in enumerate(f):
            if i == index:
                row = json.loads(line)
                msgs = [{**m, "content": _cap(m.get("content"))} for m in row.get("messages") or []]
                return {"index": i, **_shape(row), "messages": msgs,
                        "tools": [t.get("function", t).get("name") for t in row.get("tools") or []]}
    raise KeyError(f"no example {index}")


def _cap(content: Any) -> Any:
    if isinstance(content, str) and len(content) > CONTENT_CAP:
        return content[:CONTENT_CAP] + f"\n… ({len(content) - CONTENT_CAP} more characters)"
    return content


def _text(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return str(content or "")


def _shape(row: dict[str, Any]) -> dict[str, Any]:
    msgs = row.get("messages") or []
    users = [m for m in msgs if m.get("role") == "user"]
    turns = sum(1 for m in msgs if m.get("role") == "assistant")
    calls = sum(len(m.get("tool_calls") or []) for m in msgs if m.get("role") == "assistant")
    chars = sum(len(_text(m.get("content"))) for m in msgs)
    meta = row.get("meta") or {}
    return {"ask": _text(users[0].get("content"))[:240] if users else "", "turns": turns, "tool_calls": calls,
            "chars": chars, "approx_tokens": chars // 4, "source": meta.get("source") or ("trace" if calls else "task")}


def _sizes(path: Path, cap: int = 5000) -> list[int]:
    """Each example's rough size in tokens (characters / 4), for the size spread."""
    out: list[int] = []
    try:
        with path.open() as f:
            for line in f:
                if line.strip() and len(out) < cap:
                    out.append(_shape(json.loads(line))["approx_tokens"])
    except (OSError, ValueError):
        pass
    return out


def _json(p: Path) -> dict[str, Any] | None:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _count_lines(p: Path) -> int:
    try:
        with p.open("rb") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


# ------------------------------------------------------------------ metrics


def chat_sessions(project: Any, sid: str) -> set[str]:
    """A chat and the subagent chats it started: what they record shows in the chat's tabs."""
    return {sid, *(s["id"] for s in project.store.find("session", parent_id=sid))}


def metrics(project: Any, sid: str | None = None) -> dict[str, Any]:
    """Scores on the sealed tasks per model, and how each model did on the training tasks. With ``sid``,
    only what that chat (and its subagents) measured: a new chat starts empty."""
    from opentrain.evals.scores import file_stem

    state: Path = project.state
    sids = chat_sessions(project, sid) if sid else None
    scores = []
    root = state / "heldout" / "scores"
    files = (sorted(p for s in sids for p in (root / "by-chat" / file_stem(s)).glob("*.json")) if sids
             else sorted(root.glob("*.json")))
    for p in files:
        d = _json(p) or {}
        rows = d.get("scores") or []
        toks = [s.get("tokens") for s in rows if s.get("tokens")]
        scores.append({"name": d.get("name") or p.stem, "pass_rate": d.get("pass_rate"), "tasks": d.get("tasks"),
                       "passed": d.get("passed"), "ungraded": d.get("ungraded", 0), "median_seconds": d.get("median_seconds"),
                       "mean_tokens": round(sum(toks) / len(toks)) if toks else None, "time": p.stat().st_mtime})
    models: dict[str, dict[str, Any]] = {}
    for task_id, atts in _attempts_by_task(state).items():
        for a in atts:
            if sids is not None and getattr(a, "session_id", "") not in sids:
                continue
            m = models.setdefault(a.model, {"model": a.model, "tries": 0, "passed": 0, "tasks": set(),
                                            "solved": set(), "graded": 0, "ungraded": 0, "tokens_out": 0, "told_tokens": 0, "tool_calls": 0, "seconds": 0.0,
                                            "cost_usd": 0.0, "ends": Counter()})
            m["tries"] += 1
            m["passed"] += int(a.passed is True and a.graded)
            m["graded"] += int(a.graded and a.passed is not None)
            m["ungraded"] += int(not a.graded or a.passed is None)
            m["tasks"].add(task_id)
            if a.passed:
                m["solved"].add(task_id)
            if a.tokens_out is not None:  # unknown (a container attempt that did not report it) is not 0
                m["tokens_out"] += a.tokens_out
                m["told_tokens"] += 1
            m["tool_calls"] += a.tool_calls or 0
            m["seconds"] += a.seconds or 0.0
            m["cost_usd"] += a.cost_usd or 0.0
            m["ends"][getattr(a, "end_reason", None) or "unknown"] += 1
    attempts = []
    for m in models.values():
        n = m["tries"] or 1
        attempts.append({"model": m["model"], "tries": m["tries"], "passed": m["passed"],
                         "graded": m["graded"], "ungraded": m["ungraded"],
                         "pass_rate": round(m["passed"] / m["graded"], 4) if m["graded"] else None, "tasks": len(m["tasks"]), "solved": len(m["solved"]),
                         "mean_tokens_out": round(m["tokens_out"] / m["told_tokens"]) if m["told_tokens"] else None, "mean_tool_calls": round(m["tool_calls"] / n, 1),
                         "mean_seconds": round(m["seconds"] / n, 1), "cost_usd": round(m["cost_usd"], 4),
                         "ends": dict(m["ends"])})
    attempts.sort(key=lambda r: -(r["pass_rate"] or 0))
    return {"scores": sorted(scores, key=lambda s: s["time"]), "attempts": attempts}


# ------------------------------------------------------------------ runs


def runs(project: Any, sid: str) -> list[dict[str, Any]]:
    """This chat's jobs (its subagents' too) with what each ran on and what it cost."""
    store = project.store
    sids = {sid, *(s["id"] for s in store.find("session", parent_id=sid))}
    jobs = [j for s in sids for j in store.find("job", session_id=s)]
    jobs.sort(key=lambda j: -((j.get("time") or {}).get("created") or 0))
    return [_compute(project, j) for j in jobs]


def experiments(project: Any) -> list[dict[str, Any]]:
    """Project history with scalar settings and aggregate results only."""
    rows = []
    for job in project.store.find("job", newest_first=True):
        if job.get("kind") not in ("train", "eval", "sample"):
            continue
        info = _compute(project, job, count_examples=False)
        row = {k: info.get(k) for k in ("id", "title", "kind", "state", "time", "cost_source",
                                       "loss", "reward", "provider", "data_hash")}
        result = job.get("result")
        if not isinstance(result, dict):
            result = {}
        row.update(task_pool_hash=job.get("task_pool_hash"), dataset=job.get("dataset") or result.get("dataset"), method=job.get("method"),
                   model=info.get("model") or job.get("target") or result.get("model"),
                   version=job.get("version") or result.get("version"), split=job.get("split"),
                   eval_hash=job.get("eval_hash"), run_id=job.get("run_id"),
                   cost_usd=job.get("cost_usd") if job.get("cost_usd") is not None else result.get("cost_usd"))
        row["metrics"] = {k: v for k, v in result.items()
                          if k in ("passed", "rows", "graded", "pass_rate", "mean_score", "tasks", "errors",
                                   "median_seconds", "tokens", "failed", "score", "attempts")
                          and type(v) in (int, float)}
        steps = result.get("steps")
        if isinstance(steps, list) and steps and isinstance(steps[-1], dict):
            for key in ("pass_rate", "graded", "step"):
                if type(steps[-1].get(key)) in (int, float):
                    row["metrics"]["last_round_" + key] = steps[-1][key]
        settings = info.get("settings") or job.get("settings") or {}
        row["settings"] = {k: v for k, v in settings.items()
                           if k in ("sample", "from", "updates", "timeouts", "attempts_per_task", "method", "lora_rank",
                                    "epochs", "learning_rate", "batch_size", "framework",
                                    "max_tokens", "seed", "steps", "temperature", "max_steps", "top_p")
                           and isinstance(v, (str, int, float, bool))} if isinstance(settings, dict) else {}
        rows.append(row)
    return rows


def _compute(project: Any, j: dict[str, Any], *, count_examples: bool = True) -> dict[str, Any]:
    t = j.get("time") or {}
    started, ended = t.get("started") or t.get("created"), t.get("ended")
    out: dict[str, Any] = {
        "id": j["id"], "title": j.get("title"), "kind": j.get("kind"), "state": j.get("state"),
        "session_id": j.get("session_id"), "progress": j.get("progress"), "detail": j.get("detail"),
        "experiment": j.get("experiment"), "result": j.get("result"),
        "error": j.get("error"), "version": j.get("version"), "cost_usd": j.get("cost_usd"),
        "cost_source": j.get("cost_source"), "estimate_usd": j.get("estimate_usd"), "time": t,
        "seconds": round((ended or time.time()) - started, 1) if started else None,
        "provider": j.get("backend") or j.get("billing"), "gpu": j.get("gpu"), "device": j.get("device"),
        "usd_per_hour": j.get("usd_per_hour"), "model": j.get("model"), "app": j.get("serving_app"),
        "settings": None, "loss": j.get("loss"), "reward": j.get("reward"),
        "command": j.get("command"), "workdir": j.get("workdir"), "pid": j.get("pid"),
    }
    if j.get("backend_job"):
        try:
            from opentrain.recipes.backends import JobStore

            b = JobStore(project.state).load(j["backend_job"])
        except Exception:  # noqa: BLE001 - the backend's own record may be gone
            b = {}
        spec = b.get("spec") or {}
        out.update(data_hash=b.get("data_hash"), provider=j.get("backend") or b.get("backend"), model=spec.get("base_model") or j.get("model"),
                   gpu=b.get("gpu") or out["gpu"], device=b.get("device") or out["device"],
                   usd_per_hour=b.get("usd_per_hour") or out["usd_per_hour"], backend_job=j["backend_job"],
                   settings={k: spec.get(k) for k in ("method", "lora_rank", "epochs", "learning_rate",
                                                      "batch_size", "max_tokens", "framework") if k in spec}
                   | {k: v for k, v in (spec.get("extra") or {}).items() if isinstance(v, (str, int, float, bool))},
                   examples=_count_lines(Path(spec["data"])) if count_examples and spec.get("data") else None)
    if out["usd_per_hour"] is None and out["gpu"] and out["provider"] in ("modal",):
        try:
            from opentrain.recipes.backends.modal_backend import rate

            out["usd_per_hour"] = round(rate(out["gpu"]) * 3600, 2)
        except Exception:  # noqa: BLE001
            pass
    return out


def trace_review(project: Any, min_score: float | None = None) -> dict[str, Any]:
    """Every imported trace example with its quality score, the evidence behind it, and whether it goes in
    the training set (and if not, why). Examples tied to a sealed task show no text: they stay sealed here too."""
    from opentrain.data.traces.quality import DEFAULT_MIN_SCORE
    from opentrain.kernel.tools.coding import trace_examples

    fingerprints = Counter()
    review: list[dict[str, Any]] = []
    keep, dropped = trace_examples(project.state, min_score=min_score, review=review)
    rows = []
    for r in review:
        ex, q = r["ex"], r["quality"]
        m = ex.get("meta") or {}
        sealed = r["sealed"]
        repo = m.get("repo") or ""
        rep = m.get("repaired")
        shape = {"ask": "", "turns": 0, "tool_calls": 0} if sealed else \
            {k: v for k, v in _shape(ex).items() if k in ("ask", "turns", "tool_calls")}
        fingerprint = None
        if not sealed and ex.get("messages"):
            payload = json.dumps(ex["messages"], sort_keys=True, ensure_ascii=False)
            fingerprint = hashlib.sha256(payload.encode()).hexdigest()
            fingerprints[fingerprint] += 1
        rows.append({
            "_fingerprint": fingerprint,
            "key": r["key"], "score": q.get("score", 0.0), "reasons": q.get("reasons") or [],
            "in": not r["out"], "why_out": r["out"], "choice": r["choice"], "sealed": sealed,
            "agent": m.get("agent"), "repo": _repo_name(repo) if repo else None,
            "at": m.get("request_at") or m.get("at") or None,
            "repaired": {"correction": "" if sealed else rep.get("correction", "")} if isinstance(rep, dict) else None,
            **shape,
        })
    for row in rows:
        row["copies"] = fingerprints[row.pop("_fingerprint")]
    rows.sort(key=lambda x: (-x["score"], x["key"]))
    return {"min_score": DEFAULT_MIN_SCORE if min_score is None else min_score, "total": len(rows),
            "kept": len(keep), "dropped": dropped, "rows": rows}


def trace_example(project: Any, key: str, *, sealed_ok: bool = False) -> dict[str, Any]:
    """One trace example in full, with its score and evidence; refused for one tied to a sealed task, unless
    ``sealed_ok`` (the person's own browser only: ``server/sealed_routes.py``)."""
    from opentrain.kernel.tools.coding import trace_examples

    review: list[dict[str, Any]] = []
    trace_examples(project.state, review=review)
    r = next((x for x in review if x["key"] == key), None)
    if r is None:
        raise KeyError(f"no trace example {key}")
    if r["sealed"] and not sealed_ok:
        raise PermissionError("a sealed task came from this work, so it stays sealed")
    ex = r["ex"]
    msgs = [{**m, "content": _cap(m.get("content"))} for m in ex.get("messages") or []]
    return {"key": key, **_shape(ex), "messages": msgs, "score": r["quality"].get("score"),
            "reasons": r["quality"].get("reasons") or [], "signals": r["quality"].get("signals") or {},
            "in": not r["out"], "why_out": r["out"], "choice": r["choice"], "sealed": r["sealed"],
            "repaired": (ex.get("meta") or {}).get("repaired")}
