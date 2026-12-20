"""The spend ledger: what each chat's work has cost. It records spend and checks reservations.

A paid step records its estimate when it starts (``reserve``) and settles to the real figure when it ends, so
work still running counts at its estimate until then. Spend that happened is always recorded. The ledger is
an append-only file, so it survives restarts, and a crashed run's open entries still count until they are
settled or released. An entry made inside a job is tagged with the job, so a restart that ends the job settles
it.

Two kinds of spend: GPU time on the person's accounts (training, serving, scoring; ``kind`` "gpu") and the API
calls jobs make (sampling, evals, judges, labelling, a teacher on an API model; ``kind`` "api"). Each entry
carries the chat's run, so spend is shown per chat and for the whole project. The agent's own model (the one
you chat with) is not on this ledger.

A chat limit rejects new reservations above the limit, and a Modal training run stops (adapter kept) once the
chat's work, every running job at what it has cost so far (``live_total``), reaches the limit. Nothing else stops work for money: a run past its
estimate is reported and keeps going. Settlements always reflect incurred costs.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain import jsonl
from opentrain.kernel.tool import ToolError

GPU, API = "gpu", "api"
"""What a ledger entry paid for: GPU time, or API calls made by jobs."""


class Ledger:
    def __init__(self, state: Path):
        self.path = state / "runs" / "ledger.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        text = self.path.read_text()
        lines = jsonl.lines(text)
        if lines and not text.endswith("\n"):  # a line another writer is still appending: not there yet
            lines.pop()
        return [json.loads(x) for x in lines if x.strip()]

    def _append(self, entry: dict) -> None:
        with self.path.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")

    def committed(self, run_id: str | None = None, kind: str | None = None) -> float:
        """Settled spend plus open entries (work still running, at its estimate). ``run_id``: one chat's run;
        None: the whole project. ``kind``: GPU, API, or None for both."""
        return round(sum(s["amount"] for s in self._states(run_id, kind).values()), 6)

    def reserved(self, run_id: str | None = None, kind: str | None = None) -> float:
        """Estimates of work still running, not yet settled."""
        return round(sum(s["amount"] for s in self._states(run_id, kind).values() if s["open"]), 6)

    def totals(self, run_id: str | None = None) -> dict[str, dict[str, float]]:
        """Per kind (GPU, API): ``committed`` (settled plus open), ``reserved`` (open), ``estimated`` (finished
        work settled at a figure measured here, from the provider's containers or its run time at a price, until
        the provider's bill replaces it) and ``pending`` (finished work nothing measured: held at its estimate
        until the bill is read), in one read."""
        zero = {"committed": 0.0, "reserved": 0.0, "estimated": 0.0, "pending": 0.0}
        out = {k: dict(zero) for k in (GPU, API)}
        for st in self._states(run_id).values():
            t = out.setdefault(st["kind"], dict(zero))
            t["committed"] += st["amount"]
            if st["open"]:
                t["reserved"] += st["amount"]
            elif st.get("pending"):
                t["pending"] += st["amount"]
            elif st.get("estimate"):
                t["estimated"] += st["amount"]
        return {k: {n: round(v, 6) for n, v in t.items()} for k, t in out.items()}

    def entry(self, rid: str) -> dict | None:
        """The reservation ``rid`` as it was made (its run, what it was for), or None."""
        return next((e for e in self._entries() if e["op"] == "reserve" and e["id"] == rid), None)

    def _states(self, run_id: str | None = None, kind: str | None = None) -> dict[str, dict]:
        state: dict[str, dict] = {}
        for e in self._entries():
            if e["op"] == "reserve":
                if kind is not None and e.get("kind", GPU) != kind:
                    continue
                if run_id is not None and e.get("run_id") != run_id:
                    continue
                state[e["id"]] = {"amount": e["usd"], "open": True, "job": e.get("job"), "kind": e.get("kind", GPU)}
            elif e["id"] in state:
                if e["op"] == "settle":  # settled again later: a correction from the provider's bill
                    state[e["id"]] = {**state[e["id"]], "amount": e["usd"], "open": False,
                                      "estimate": bool(e.get("estimate")), "pending": bool(e.get("pending"))}
                elif e["op"] == "billed":  # the provider's bill for it is in (as a correction): no longer an estimate
                    state[e["id"]] = {**state[e["id"]], "estimate": False, "pending": False}
                elif e["op"] == "release" and state[e["id"]]["open"]:  # spent money is never given back
                    state[e["id"]] = {**state[e["id"]], "amount": 0.0, "open": False}
        return state

    @contextlib.contextmanager
    def _locked(self):
        """The engine and the MCP server may write at once; a read and its append are one step."""
        with open(self.path.with_suffix(".lock"), "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def reserve(self, usd: float, what: str, run_id: str | None = None, kind: str = GPU) -> str:
        return self.reserve_budget(usd, what, run_id, kind)[0]

    def reserve_budget(self, usd: float, what: str, run_id: str | None, kind: str = GPU) -> tuple[str, float | None]:
        """``reserve``, and in the same step the dollars this chat has left under the person's limit before this
        reservation (the limit less what else is spent or running): what the work may cost before it stops.
        None with no limit. Its own estimate is never its stop: a run that costs more than it was expected to
        goes on until this room is used."""
        if not math.isfinite(usd) or usd < 0:
            raise ValueError("an estimate must be finite and nonnegative")
        left = None
        from opentrain.kernel.progress import current_job

        rid = uuid.uuid4().hex[:12]
        job = current_job()
        with self._locked():
            if run_id and (cap := limit(self.path.parent.parent, run_id)) is not None:
                spent = sum(st["amount"] for st in self._states(run_id).values())
                if spent + usd > cap + 1e-9:
                    raise LimitReached(cap, spent, usd, what)
                left = round(cap - spent, 4)
            self._append({"op": "reserve", "id": rid, "usd": usd, "what": what, "run_id": run_id,
                          **({"kind": kind} if kind != GPU else {}),
                          **({"job": job} if job else {}), "at": datetime.now(UTC).isoformat()})
        return rid, left

    def settle(self, rid: str, usd: float, estimate: bool = False, pending: bool = False) -> None:
        """``estimate``: the figure was measured here (the provider's containers, or run time at a price), not read
        from the provider's bill. ``pending``: nothing measured it; ``usd`` is the estimate held until the bill
        is read. The spend says which until ``billed`` marks the bill in."""
        with self._locked():  # eval threads settle while another writes: never append mid-read
            self._settle(rid, usd, estimate, pending)

    def _settle(self, rid: str, usd: float, estimate: bool = False, pending: bool = False) -> None:
        self._append({"op": "settle", "id": rid, "usd": usd, **({"estimate": True} if estimate else {}),
                      **({"pending": True} if pending else {}), "at": datetime.now(UTC).isoformat()})

    def billed(self, rid: str) -> None:
        """The provider's bill for reservation ``rid`` is now in the ledger (``correct``): it is no longer
        counted as an estimate."""
        with self._locked():
            self._append({"op": "billed", "id": rid, "usd": 0, "at": datetime.now(UTC).isoformat()})

    def release(self, rid: str) -> None:
        """Give an open entry back: nothing was spent. A settled one stays settled."""
        with self._locked():
            self._append({"op": "release", "id": rid, "usd": 0, "at": datetime.now(UTC).isoformat()})

    def charge(self, usd: float, what: str, run_id: str | None = None, key: str | None = None,
               kind: str = GPU) -> None:
        """Record spend that already happened. A negative ``usd`` is a correction. ``key`` makes it happen
        once: a charge whose key is already in the ledger is not recorded again."""
        if not usd:
            return
        with self._locked():
            if key is not None:
                entries = self._entries()
                held = next((e for e in entries if e.get("key") == key and e["op"] == "reserve"), None)
                if held is not None:
                    # charged before; a write that failed between its two lines left it unsettled: finish it
                    if not any(e["op"] in ("settle", "release") and e["id"] == held["id"] for e in entries):
                        self._settle(held["id"], round(float(usd), 6))
                    return
            rid = uuid.uuid4().hex[:12]
            self._append({"op": "reserve", "id": rid, "usd": 0.0, "what": what, "run_id": run_id,
                          **({"kind": kind} if kind != GPU else {}),
                          **({"key": key} if key else {}), "at": datetime.now(UTC).isoformat()})
            self._settle(rid, round(float(usd), 6))

    def correct(self, key: str, usd: float, what: str, run_id: str | None = None, kind: str = GPU) -> None:
        """Set the one correction under ``key`` to ``usd`` in all: it stands for the total, not an addition,
        so asking again with the same amount changes nothing and a new amount replaces the old one."""
        with self._locked():
            held = next((e for e in self._entries() if e.get("key") == key and e["op"] == "reserve"), None)
            if held is None:
                if not usd:
                    return
                held = {"id": uuid.uuid4().hex[:12]}
                self._append({"op": "reserve", "id": held["id"], "usd": 0.0, "what": what, "run_id": run_id,
                              **({"kind": kind} if kind != GPU else {}),
                              "key": key, "at": datetime.now(UTC).isoformat()})
            last = next((e for e in reversed(self._entries()) if e["op"] == "settle" and e["id"] == held["id"]), None)
            if last is None or last["usd"] != round(float(usd), 6):
                self._settle(held["id"], round(float(usd), 6))

    def settle_job(self, job_id: str) -> float:
        """A job ended without settling what it recorded (the server restarted under it): its open entries are
        settled at their estimates. Returns the dollars settled."""
        total = 0.0
        with self._locked():
            for rid, s in self._states().items():
                if s["open"] and s.get("job") == job_id:
                    self._settle(rid, s["amount"])
                    total += s["amount"]
        return round(total, 6)


def chat_run_id(project: Any, session_id: str | None) -> str | None:
    """The run a chat spends under (a subagent shares its parent's); None before its first paid step."""
    if not session_id:
        return None
    try:
        s = project.session(session_id) or {}
        if s.get("parent_id"):
            try:
                s = project.session(s["parent_id"]) or s
            except KeyError:
                pass  # the parent was deleted: this chat goes on under its own
    except KeyError:
        return None
    return (s.get("metadata") or {}).get("run_id")


class LimitReached(ToolError):
    """Work that would take a chat past the spend limit the person set. Nothing started."""

    def __init__(self, cap: float, spent: float, usd: float, what: str):
        self.cap, self.spent, self.usd = cap, spent, usd
        super().__init__(f"Not started: {what} (about ${usd:.2f}) would take this chat past the ${cap:.2f} limit "
                         f"the person set (${spent:.2f} spent or running). Tell them what it would cost; only they "
                         "raise the limit (`plan limit`, which asks them)")


def _limits_path(state: Path) -> Path:
    return state / "runs" / "limits.json"


def limit(state: Path, run_id: str | None) -> float | None:
    """The spend limit the person set for this chat, in dollars; None when they set none (no default cap)."""
    if not run_id:
        return None
    try:
        v = json.loads(_limits_path(state).read_text()).get(run_id)
    except (OSError, ValueError):
        return None
    return float(v) if v is not None else None


def set_limit(state: Path, run_id: str, usd: float | None) -> None:
    if usd is not None and (not math.isfinite(usd) or usd < 0):
        raise ValueError("invalid spend limit")
    with Ledger(state)._locked():
        _write_limit(state, run_id, usd)


def _write_limit(state: Path, run_id: str, usd: float | None) -> None:
    p = _limits_path(state)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        cur = json.loads(p.read_text())
    except (OSError, ValueError):
        cur = {}
    if usd is None:
        cur.pop(run_id, None)
    else:
        cur[run_id] = round(float(usd), 4)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur))
    tmp.replace(p)


def live_total(state: Path, run_id: str, rid: str, usd: float) -> tuple[float, float] | None:
    """A running job's check against the person's limit, by what the chat's work has cost so far rather than
    what was left when the job started: records ``usd``, what the job holding reservation ``rid`` has cost, and
    returns ``(the chat's total, the limit)``. Settled work counts at what it cost, each running job that
    reports here at what it has cost so far, other running work at its estimate. None with no limit."""
    cap = limit(state, run_id)
    if cap is None:
        return None
    ledger = Ledger(state)
    path = state / "runs" / "live.json"
    with ledger._locked():
        try:
            live = json.loads(path.read_text())
        except (OSError, ValueError):
            live = {}
        states = ledger._states()
        live = {k: v for k, v in {**live, rid: round(float(usd), 6)}.items() if states.get(k, {}).get("open")}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(live))
        tmp.replace(path)
        total = sum(live.get(k, s["amount"]) if s["open"] else s["amount"] for k, s in ledger._states(run_id).items())
    return round(total, 4), cap


def room(state: Path, run_id: str | None) -> float | None:
    """Dollars left under the chat's limit (settled plus running at estimate), or None with no limit."""
    cap = limit(state, run_id)
    if cap is None:
        return None
    return max(0.0, round(cap - summary(state, run_id)["total_usd"], 4))


def summary(state: Path, run_id: str | None) -> dict[str, float]:
    """What a chat (``run_id``) or, with None, the whole project has spent: GPU and API dollars (settled plus
    running work at its estimate), ``running`` (the estimates of work not yet settled), ``estimated`` (finished
    work measured here until the provider's bill is read), ``pending`` (finished work nothing measured, held at
    its estimate until the bill is read) and ``total``."""
    t = Ledger(state).totals(run_id)
    gpu, api = t[GPU]["committed"], t[API]["committed"]
    return {"gpu_usd": round(gpu, 4), "api_usd": round(api, 4), "total_usd": round(gpu + api, 4),
            "running_usd": round(t[GPU]["reserved"] + t[API]["reserved"], 4),
            "estimated_usd": round(t[GPU]["estimated"] + t[API]["estimated"], 4),
            "pending_usd": round(t[GPU]["pending"] + t[API]["pending"], 4)}


def chat_summary(project: Any, session_id: str | None) -> dict[str, float]:
    """``summary`` for one chat; zeros before its first paid step."""
    run_id = chat_run_id(project, session_id)
    if run_id is None:
        return {"gpu_usd": 0.0, "api_usd": 0.0, "total_usd": 0.0, "running_usd": 0.0, "estimated_usd": 0.0,
                "pending_usd": 0.0}
    return summary(project.state, run_id)


def spend_text(project: Any, session_id: str | None = None) -> str:
    """One line for a state line or a tool result: what this chat's work has spent so far."""
    s = chat_summary(project, session_id)
    out = f"this chat's spend ${s['total_usd']:.2f} (GPU ${s['gpu_usd']:.2f}, API ${s['api_usd']:.2f})"
    said = []
    if s["running_usd"]:
        said.append(f"${s['running_usd']:.2f} is running work at its estimate")
    if s.get("estimated_usd"):
        said.append(f"${s['estimated_usd']:.2f} is finished work at OpenTrain's estimate (measured here: the "
                    "provider's containers, or its run time, at list price) until the provider's bill is read")
    if s.get("pending_usd"):
        said.append(f"${s['pending_usd']:.2f} is finished work nothing measured, held at its estimate until the "
                    "provider's bill is read")
    if said:
        out += ", of which " + " and ".join(said)
    return out


class Meter:
    """Spend that accrues step by step (eval rows, labelled rows): each step records, before it runs, what
    steps have been costing, and settles its real cost after, whatever happens. A stop part-way (a cancel, an
    error) leaves every step that ran in the ledger."""

    def __init__(self, ledger: Ledger, what: str, run_id: str | None = None, estimate: float = 0.0,
                 kind: str = GPU):
        self.ledger, self.what, self.run_id, self.kind = ledger, what, run_id, kind
        self.estimate, self.observed = estimate, 0.0
        self.lock = threading.Lock()

    def hold(self) -> str:
        """Record the next step at what steps have been costing."""
        with self.lock:
            amount = max(self.estimate, self.observed)
        return self.ledger.reserve(amount, self.what, self.run_id, self.kind)

    def settle(self, rid: str, usd: float) -> None:
        cost = float(usd or 0.0)
        with self.lock:
            self.observed = max(self.observed, cost)
        self.ledger.settle(rid, round(cost, 6))
