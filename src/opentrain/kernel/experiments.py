"""Canonical, content-free experiment progress shared by jobs and clients."""
from __future__ import annotations

import math
import time
from typing import Any

STAGES = {"start": "preparing", "environment-start": "preparing", "agent-start": "solving",
          "agent-end": "solving", "verification-start": "verifying", "end": "finished", "cancel": "cancelled"}
TERMINAL = {"finished", "cancelled", "unreported"}


def reward_value(value: Any) -> float | None:
    # A verifier's reward is in [0, 1]; partial credit (0.5) is a verdict too, and passing means 1. Booleans,
    # NaN, infinity and out-of-range numbers are not valid grading evidence.
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        return None
    return float(value)


def snapshot(tasks: list[str], n: int, *, sealed: bool = False, agent_seconds: float | None = None,
             concurrent: int | None = None, measures: str | None = None) -> dict[str, Any]:
    """``measures``: what the attempts say something about when it is not a model (``tasks``: their controls)."""
    now = time.time()
    limits = {k: v for k, v in (("agent_seconds", agent_seconds), ("concurrent", concurrent))
              if type(v) in (int, float) and math.isfinite(v) and v > 0}
    return {"version": 1, "sealed": sealed, "revision": 0, "expected": len(tasks) * n, **limits,
            **({"measures": measures} if measures else {}),
            "started": now, "last_activity": now, "heartbeat": now,
            "attempts": [{"id": f"queued:{i}:{k}", "task": f"Task {i + 1}" if sealed else task,
                          "attempt": k + 1, "stage": "queued", "since": now, "outcome": "pending"}
                         for i, task in enumerate(tasks) for k in range(n)]}


def counts(experiment: dict[str, Any]) -> dict[str, int]:
    rows = experiment.get("attempts", [])
    return {"completed": sum(r["stage"] == "finished" for r in rows),
            "active": sum(r["stage"] in ("preparing", "solving", "verifying") for r in rows),
            "queued": sum(r["stage"] == "queued" for r in rows),
            **{key: sum(r.get("outcome") == key for r in rows)
               for key in ("passed", "failed", "ungraded", "cancelled", "unreported")}}


PHASE = {"start": "getting ready", "environment-start": "starting Docker", "agent-start": "model working",
         "agent-end": "model finished", "verification-start": "running the tests"}


def activity(experiment: dict[str, Any], event: dict[str, Any]) -> bool:
    """What a running attempt is doing: tool, target and step count, attached to its row. Never a stage change."""
    if not isinstance(event.get("id"), str):
        return False
    import hashlib

    ident = "trial-" + hashlib.sha256(event["id"].encode()).hexdigest()[:20] if experiment["sealed"] else event["id"]
    row = next((r for r in experiment["attempts"] if r["id"] == ident), None)
    if row is None or row["stage"] in TERMINAL:
        return False
    tool = event.get("tool")
    if not isinstance(tool, str):
        return False
    detail = event.get("detail") if isinstance(event.get("detail"), str) and not experiment["sealed"] else None
    steps = event.get("steps") if type(event.get("steps")) is int else None
    row["doing"] = {"tool": tool[:32], "detail": detail[:90] if detail else None, "steps": steps, "at": time.time()}
    experiment["last_activity"] = time.time()
    experiment["revision"] += 1
    return True


def apply(experiment: dict[str, Any], event: dict[str, Any], task_names: list[str]) -> bool:
    """Apply one allowlisted lifecycle event. Stable ids, monotonic times, terminal immutability."""
    if event.get("event") == "activity":
        return activity(experiment, event)
    if event.get("event") == "setup-again":
        return _set_up_again(experiment, event)
    stage = STAGES.get(event.get("event"))
    if not stage or not isinstance(event.get("id"), str) or event.get("task") not in task_names:
        return False
    at = event.get("at")
    if type(at) not in (float, int) or not math.isfinite(at):
        return False
    import hashlib

    ident = "trial-" + hashlib.sha256(event["id"].encode()).hexdigest()[:20] if experiment["sealed"] else event["id"]
    rows = experiment["attempts"]
    row = next((r for r in rows if r["id"] == ident), None)
    if row is None:
        task_index = task_names.index(event["task"])
        label = f"Task {task_index + 1}" if experiment["sealed"] else event["task"]
        row = next((r for r in rows if r["task"] == label and r["stage"] == "queued"), None)
        if row is None:
            return False
        row["id"] = ident
    if row["stage"] == "finished" and stage == "finished" and event.get("reconcile"):
        # the finalized files can know more than the live hook did (pi's refused turn, read from its session):
        # the outcome is corrected, so an endpoint failure never stays counted as the model's
        return _settle(experiment, row, event)
    if row["stage"] in TERMINAL or at < row["since"] - 1:
        return False
    order = {"queued": 0, "preparing": 1, "solving": 2, "verifying": 3, "finished": 4, "cancelled": 4}
    if order.get(stage, 0) < order.get(row["stage"], 0):
        return False
    if stage == row["stage"]:
        return False
    if row["stage"] == "queued":
        row["began"] = at  # when it left the queue: how long an attempt takes is counted from here
    row.update(stage=stage, since=at, phase=PHASE.get(event["event"]))
    if stage in TERMINAL:
        row.pop("doing", None)
    if stage == "cancelled":
        row["outcome"] = "cancelled"
    elif stage == "finished":
        return _settle(experiment, row, event)
    experiment["last_activity"] = max(experiment["last_activity"], at)
    experiment["revision"] += 1
    return True


def _set_up_again(experiment: dict[str, Any], event: dict[str, Any]) -> bool:
    """An attempt whose box failed before the agent started waits for its next start, as a queued row."""
    import hashlib

    ident = str(event.get("id"))
    if experiment["sealed"]:
        ident = "trial-" + hashlib.sha256(ident.encode()).hexdigest()[:20]
    row = next((r for r in experiment["attempts"] if r["id"] == ident), None)
    if row is None or row["stage"] in TERMINAL:
        return False
    n = int(row.get("setup_failures") or 0) + 1
    for key in ("doing", "began"):
        row.pop(key, None)
    row.update(id=f"again:{n}:{ident}", stage="queued", phase="setup failed, trying again", setup_failures=n)
    experiment["last_activity"] = time.time()
    experiment["revision"] += 1
    return True


def _settle(experiment: dict[str, Any], row: dict[str, Any], event: dict[str, Any]) -> bool:
    """A finished row's outcome and reason, from the event's reward and Harbor error class."""
    from opentrain.evals.harbor import Trial

    reward = reward_value(event.get("reward"))
    trial = Trial(event["task"], reward, error="reported" if event.get("error_type") else None,
                  error_type=event.get("error_type"))
    before = (row.get("outcome"), row.get("reason"), row.get("tokens_in"), row.get("tokens_out"))
    row["outcome"] = "passed" if trial.passed and trial.graded else "failed" if trial.graded else "ungraded"
    row["reason"] = trial.end_reason() if trial.error else "verifier" if reward is not None else "missing_verdict"
    for key in ("tokens_in", "tokens_out"):  # sizes only, as the hook or the finalized files give them
        if type(event.get(key)) is int and event[key] >= 0:
            row[key] = event[key]
    secs = event.get("seconds")
    if type(secs) in (int, float) and math.isfinite(secs) and secs >= 0:
        row["seconds"] = round(float(secs), 1)
    elif "seconds" not in row and type(row.get("began")) in (int, float) and not event.get("reconcile"):
        row["seconds"] = round(max(0.0, event["at"] - row["began"]), 1)
    if before == (row["outcome"], row["reason"], row.get("tokens_in"), row.get("tokens_out")):
        return False
    experiment["last_activity"] = max(experiment["last_activity"], event["at"])
    experiment["revision"] += 1
    return True


def finish(experiment: dict[str, Any], cancelled: bool = False) -> None:
    now = time.time()
    for row in experiment["attempts"]:
        if row["stage"] not in TERMINAL:
            row.update(stage="cancelled" if cancelled else "unreported", since=now,
                       outcome="cancelled" if cancelled else "unreported")
    experiment.update(ended=now, revision=experiment["revision"] + 1)


def outcome(job: dict[str, Any]) -> dict[str, Any] | None:
    """Process success never substitutes for a model's measured result. None when no model was measured: a job
    whose attempts were the tasks' own controls says what it found in its summary."""
    exp = job.get("experiment")
    if exp and exp.get("measures", "model") != "model":
        return None
    if exp:
        c = counts(exp)
        return {**c, "graded": c["passed"] + c["failed"], "expected": exp["expected"]}
    result = job.get("result") or {}
    if job.get("kind") in ("sample", "eval") and isinstance(result, dict) and "passed" in result:
        # an eval's "tasks" are its graded tasks; a dataset eval's "errors" are its rows with no verdict
        ungraded = result.get("ungraded", result.get("errors", 0)) or 0
        graded = result.get("graded", result.get("tasks") if job["kind"] == "eval" else
                            result.get("attempts", 0) - ungraded) or 0
        return {"passed": result["passed"], "failed": max(0, graded - result["passed"]),
                "graded": graded, "ungraded": ungraded,
                "expected": result.get("attempts") or result.get("rows") or graded + ungraded}
    return None


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    v = sorted(values)
    mid = len(v) // 2
    return v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2


def summary(experiment: dict[str, Any] | None, now: float | None = None) -> dict[str, Any] | None:
    """A running or finished batch of attempts as facts: how many finished and how (pass, fail, and each way an
    attempt ended), how long finished ones took against the attempt limit, their token sizes, how long the running
    ones have gone, and the model server's latest load. No verdict: what the numbers mean is the agent's call."""
    if not experiment or not experiment.get("attempts"):
        return None
    now = now or time.time()
    rows = experiment["attempts"]
    done = [r for r in rows if r.get("stage") == "finished"]
    c = counts(experiment)
    out: dict[str, Any] = {"expected": experiment.get("expected", len(rows)), "finished": c["completed"],
                           "running": c["active"], "queued": c["queued"],
                           **{k: c[k] for k in ("passed", "failed", "ungraded", "cancelled") if c[k]}}
    ended: dict[str, int] = {}
    for r in done:
        why = r.get("reason") or r.get("outcome") or "unknown"
        ended[why] = ended.get(why, 0) + 1
    if ended:
        out["ended"] = dict(sorted(ended.items(), key=lambda kv: -kv[1]))
    if experiment.get("agent_seconds"):
        out["attempt_limit_s"] = experiment["agent_seconds"]
    if experiment.get("concurrent"):
        out["at_once"] = experiment["concurrent"]
    secs = [float(r["seconds"]) for r in done if type(r.get("seconds")) in (int, float)]
    if secs:
        out["finished_minutes"] = {"median": round(_median(secs) / 60, 1), "max": round(max(secs) / 60, 1)}
    for key in ("tokens_in", "tokens_out"):
        vals = [float(r[key]) for r in done if type(r.get(key)) is int]
        if vals:
            out[f"{key}_median"] = int(_median(vals))
    going = [now - float(r["began"]) for r in rows
             if r.get("stage") in ("preparing", "solving", "verifying") and type(r.get("began")) in (int, float)]
    if going:
        out["running_longest_minutes"] = round(max(going) / 60, 1)
    if experiment.get("server"):
        out["server"] = dict(experiment["server"])
    return out


def summary_line(s: dict[str, Any]) -> str:
    """``summary`` in one or two sentences, for a wake-up."""
    parts = [f"{s['finished']} of {s['expected']} attempts finished: {s.get('passed', 0)} passed, "
             f"{s.get('failed', 0)} failed" + (f", {s['ungraded']} ungraded" if s.get("ungraded") else "")]
    if s.get("ended"):
        limit = f" (the attempt limit is {int(s['attempt_limit_s'])} s)" if s.get("attempt_limit_s") else ""
        parts.append("how they ended: " + ", ".join(f"{n} {k}" for k, n in s["ended"].items()) + limit)
    if fm := s.get("finished_minutes"):
        size = ""
        if s.get("tokens_in_median") is not None and s.get("tokens_out_median") is not None:
            size = f"; median {s['tokens_in_median']:,} tokens in, {s['tokens_out_median']:,} out per attempt"
        parts.append(f"finished attempts took a median {fm['median']} min (longest {fm['max']}){size}")
    left = f"{s['running']} running" + (f" (at most {s['at_once']} at once" if s.get("at_once") else "")
    if s.get("at_once"):
        left += ")"
    if s.get("running_longest_minutes") is not None:
        left += f", the longest for {s['running_longest_minutes']} min so far"
    parts.append(left + f", {s['queued']} queued")
    if sv := s.get("server"):
        load = [f"{sv['running']} requests running" if "running" in sv else "",
                f"{sv['waiting']} waiting" if "waiting" in sv else "",
                f"KV cache {round(sv['kv_cache_used'] * 100)}% used" if "kv_cache_used" in sv else "",
                f"{sv['output_tokens_per_s']:g} output tokens/s" if "output_tokens_per_s" in sv else "",
                f"{sv['prompt_tokens_per_s']:g} prompt tokens/s" if "prompt_tokens_per_s" in sv else "",
                f"prefix cache served {round(sv['prefix_cache_hit_rate'] * 100)}% of prompt tokens"
                if "prefix_cache_hit_rate" in sv else ""]
        if any(load):
            parts.append("model server, its own numbers: " + ", ".join(x for x in load if x))
    return "; ".join(parts) + "."


def nothing_graded(job: dict[str, Any]) -> str | None:
    """Why a finished sampling or eval job measured nothing (no attempt got a verdict), or None. Such a job
    fails: "0/0 graded" is not a result about the model."""
    m = outcome({**job, "experiment": None}) or outcome(job)  # the job's own counts, when it returned them
    if not m or m["graded"] or not (m["expected"] or m["ungraded"]):
        return None
    from collections import Counter

    rows = (job.get("experiment") or {}).get("attempts") or []
    why = Counter(r.get("reason") or r.get("outcome") for r in rows if r.get("outcome") != "passed"
                  and r.get("outcome") != "failed")
    ended = (job.get("result") or {}).get("ended") if isinstance(job.get("result"), dict) else None
    how = ", ".join(f"{n} {k}" for k, n in (ended or why).items() if k)
    return (f"nothing was graded: none of {m['expected'] or m['ungraded']} attempts got a verdict"
            + (f" (how they ended: {how})" if how else "") + ". Nothing about the model was measured.")


class Observer:
    """Reduce producer events before persistence or crossing the evaluator boundary."""
    def __init__(self, publish):
        self.publish = publish
        self.data: dict[str, Any] | None = None
        self.names: list[str] = []

    def __call__(self, event: dict[str, Any]) -> None:
        import copy

        kind = event.get("event")
        if kind == "begin":
            self.names = event["tasks"]
            self.data = snapshot(self.names, event["n"], sealed=bool(event.get("sealed")),
                                 agent_seconds=event.get("agent_seconds"), concurrent=event.get("concurrent"),
                                 measures=event.get("measures"))
        elif self.data is None:
            return
        elif kind == "server":  # the model server's own load numbers (serve.load.facts): kept as given
            self.data["server"] = {k: v for k, v in event.items() if k != "event" and type(v) in (int, float)}
            self.data["revision"] += 1
        elif kind == "heartbeat":
            self.data["heartbeat"] = time.time()
        elif kind == "settled":
            finish(self.data, bool(event.get("cancelled")))
        elif not apply(self.data, event, self.names):
            return
        self.publish(copy.deepcopy(self.data))
