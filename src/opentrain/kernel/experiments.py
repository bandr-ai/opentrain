"""Canonical, content-free experiment progress shared by jobs and clients."""
from __future__ import annotations

import math
import time
from typing import Any

STAGES = {"start": "preparing", "environment-start": "preparing", "agent-start": "solving",
          "agent-end": "solving", "verification-start": "verifying", "end": "finished", "cancel": "cancelled"}
TERMINAL = {"finished", "cancelled", "unreported"}


def reward_value(value: Any) -> float | None:
    # These tasks have binary verifiers. Booleans, NaN, infinity and out-of-range
    # numbers are not valid grading evidence.
    if type(value) not in (int, float) or not math.isfinite(value) or value not in (0, 1):
        return None
    return float(value)


def snapshot(tasks: list[str], n: int, *, sealed: bool = False) -> dict[str, Any]:
    now = time.time()
    return {"version": 1, "sealed": sealed, "revision": 0, "expected": len(tasks) * n,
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
    if row["stage"] in TERMINAL or at < row["since"] - 1:
        return False
    order = {"queued": 0, "preparing": 1, "solving": 2, "verifying": 3, "finished": 4, "cancelled": 4}
    if order.get(stage, 0) < order.get(row["stage"], 0):
        return False
    if stage == row["stage"]:
        return False
    row.update(stage=stage, since=at, phase=PHASE.get(event["event"]))
    if stage in TERMINAL:
        row.pop("doing", None)
    if stage == "cancelled":
        row["outcome"] = "cancelled"
    elif stage == "finished":
        from opentrain.evals.harbor import Trial

        reward = reward_value(event.get("reward"))
        trial = Trial(event["task"], reward, error="reported" if event.get("error_type") else None,
                      error_type=event.get("error_type"))
        row["outcome"] = "passed" if trial.passed and trial.graded else "failed" if trial.graded else "ungraded"
        row["reason"] = trial.end_reason() if trial.error else "verifier" if reward is not None else "missing_verdict"
    experiment["last_activity"] = max(experiment["last_activity"], at)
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
    """Process success never substitutes for a model's measured result."""
    exp = job.get("experiment")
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
        self.outer = False  # a caller announced the whole run, then runs it in batches (the Claude Code teacher)

    def __call__(self, event: dict[str, Any]) -> None:
        import copy

        kind = event.get("event")
        if kind == "begin":
            if self.outer and self.data is not None and set(event["tasks"]) <= set(self.names):
                return  # one batch of the announced run: its rows are already listed, queued
            self.outer = bool(event.get("outer"))
            self.names = event["tasks"]
            self.data = snapshot(self.names, event["n"], sealed=bool(event.get("sealed")))
        elif self.data is None:
            return
        elif kind == "heartbeat":
            self.data["heartbeat"] = time.time()
        elif kind == "settled":
            if self.outer and not event.get("outer"):
                return  # one batch settled; the rest of the run stays queued, not unreported
            self.outer = False
            finish(self.data, bool(event.get("cancelled")))
        elif not apply(self.data, event, self.names):
            return
        self.publish(copy.deepcopy(self.data))
