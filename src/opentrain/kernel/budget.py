"""The spend ledger and the optional GPU budget. Set in the Trainfile, enforced here; no run can raise it.

Spend is reserved before an action (a sampling batch, a training job) and settled after it with
the real figure. A reservation that would take the period's total over the budget is refused
before anything is launched. Spend that has happened is always recorded, even past the budget: the
money is gone, and a ledger that dropped it would let the next job spend it again. The ledger is an
append-only file, so it survives restarts and a crashed run's open reservations still count until they
are settled or released. A reservation made inside a job is tagged with the job, so a restart that ends
the job settles it.

The budget is a cap on GPU spend: training, serving and scoring on the person's GPU accounts (``kind``
"gpu"). It is optional: with no budget nothing is refused for money, and spend is still recorded and shown.
The API calls jobs make (sampling, evals, judges, labelling, a teacher on an API model) are recorded here
too, as ``kind`` "api": shown beside the GPU spend, never capped by the budget (each paid step still comes to
the person with its price first). The agent's own model (the one you chat with) is not on this ledger: its
tokens and dollars are shown on the chat and capped separately (``agent_cap``).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from opentrain.kernel.trainfile import Budget


class BudgetExceeded(RuntimeError):
    pass


GPU, API = "gpu", "api"
"""What a ledger entry paid for: GPU time (the budget caps it) or API calls by jobs (recorded, never capped)."""


class Ledger:
    def __init__(self, state: Path, budget: Budget):
        self.path = state / "runs" / "ledger.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.budget = budget

    def _entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        text = self.path.read_text()
        lines = text.splitlines()
        if lines and not text.endswith("\n"):  # a line another writer is still appending: not there yet
            lines.pop()
        return [json.loads(x) for x in lines if x.strip()]

    def _append(self, entry: dict) -> None:
        with self.path.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")

    def _window_start(self, now: datetime) -> datetime | None:
        if self.budget.period_days is None:
            return None
        return now - timedelta(days=self.budget.period_days)

    def committed(self, run_id: str | None = None, now: datetime | None = None, kind: str | None = GPU) -> float:
        """Settled spend plus open reservations, inside the current window (or the run, for a per-run budget).
        ``kind``: GPU (what the budget caps, the default), API, or None for both."""
        return round(sum(s["amount"] for s in self._states(run_id, now, kind).values()), 6)

    def reserved(self, run_id: str | None = None, now: datetime | None = None, kind: str | None = GPU) -> float:
        """Held for work still running (its estimate), not yet spent."""
        return round(sum(s["amount"] for s in self._states(run_id, now, kind).values() if s["open"]), 6)

    def totals(self, run_id: str | None = None, now: datetime | None = None) -> dict[str, dict[str, float]]:
        """Per kind (GPU, API): ``committed`` (settled plus open) and ``reserved`` (open), in one read of the
        ledger."""
        out = {k: {"committed": 0.0, "reserved": 0.0} for k in (GPU, API)}
        for st in self._states(run_id, now).values():
            t = out.setdefault(st["kind"], {"committed": 0.0, "reserved": 0.0})
            t["committed"] += st["amount"]
            if st["open"]:
                t["reserved"] += st["amount"]
        return {k: {n: round(v, 6) for n, v in t.items()} for k, t in out.items()}

    def windowed(self, run_id: str | None) -> bool:
        """Spend has somewhere to count: the chat's run, or the budget's period. A per-run budget before the
        chat's first paid step has none."""
        return bool(run_id) or self.budget.period_days is not None

    def _states(self, run_id: str | None = None, now: datetime | None = None,
                kind: str | None = None) -> dict[str, dict]:
        now = now or datetime.now(UTC)
        start = self._window_start(now)
        state: dict[str, dict] = {}
        for e in self._entries():
            at = datetime.fromisoformat(e["at"])
            if e["op"] == "reserve":
                if kind is not None and e.get("kind", GPU) != kind:
                    continue
                if start is not None and at < start:
                    continue
                # A per-run budget counts only this run's reservations; settlements follow them by id.
                if self.budget.period_days is None and run_id is not None and e.get("run_id") != run_id:
                    continue
            if e["op"] == "reserve":
                state[e["id"]] = {"amount": e["usd"], "open": True, "job": e.get("job"), "kind": e.get("kind", GPU)}
            elif e["id"] in state:
                if e["op"] == "settle":  # settled again later: a correction from the provider's bill
                    state[e["id"]] = {**state[e["id"]], "amount": e["usd"], "open": False}
                elif e["op"] == "release" and state[e["id"]]["open"]:  # spent money is never given back
                    state[e["id"]] = {**state[e["id"]], "amount": 0.0, "open": False}
        return state

    def remaining(self, run_id: str | None = None, committed: float | None = None) -> float:
        """GPU dollars the budget has left; infinite when no budget is set. ``committed``: the GPU spend already
        read (``totals``), so the ledger is not read again."""
        if self.budget.dollars is None:
            return float("inf")
        return round(self.budget.dollars - (self.committed(run_id) if committed is None else committed), 6)

    @contextlib.contextmanager
    def _locked(self):
        """The engine and the MCP server may reserve at once; the check and the append are one step."""
        with open(self.path.with_suffix(".lock"), "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def reserve(self, usd: float, what: str, run_id: str | None = None, kind: str = GPU) -> str:
        """Hold ``usd`` before spending it. GPU spend past the budget is refused; API spend is only recorded."""
        if usd < 0:
            raise ValueError("a reservation cannot be negative")
        with self._locked():
            return self._reserve(usd, what, run_id, kind)

    def _reserve(self, usd: float, what: str, run_id: str | None, kind: str = GPU) -> str:
        if kind == GPU:
            left = self.remaining(run_id)
            if usd > left + 1e-9:
                raise BudgetExceeded(
                    f"{what} needs ${usd:.2f} of GPU time; ${left:.2f} of the {self.budget.describe()} is left. "
                    "Raise the budget in the Trainfile (or Settings) to allow it."
                )
        return self._hold(usd, what, run_id, kind)

    def _hold(self, usd: float, what: str, run_id: str | None, kind: str = GPU) -> str:
        from opentrain.kernel.progress import current_job

        rid = uuid.uuid4().hex[:12]
        job = current_job()
        self._append({"op": "reserve", "id": rid, "usd": usd, "what": what, "run_id": run_id,
                      **({"kind": kind} if kind != GPU else {}),
                      **({"job": job} if job else {}), "at": datetime.now(UTC).isoformat()})
        return rid

    def settle(self, rid: str, usd: float) -> None:
        with self._locked():  # eval threads settle while another reserves: never append mid-read
            self._settle(rid, usd)

    def _settle(self, rid: str, usd: float) -> None:
        self._append({"op": "settle", "id": rid, "usd": usd, "at": datetime.now(UTC).isoformat()})

    def release(self, rid: str) -> None:
        """Give an open reservation back: nothing was spent. A settled one stays settled."""
        with self._locked():
            self._append({"op": "release", "id": rid, "usd": 0, "at": datetime.now(UTC).isoformat()})

    def charge(self, usd: float, what: str, run_id: str | None = None, key: str | None = None,
               kind: str = GPU) -> None:
        """Record spend that already happened. Never refused: past the budget it is still recorded (the
        money is gone) and the next reservation is refused instead. A negative ``usd`` is a correction.
        ``key`` makes it happen once: a charge whose key is already in the ledger is not recorded again."""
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

    def correct(self, key: str, usd: float, what: str, run_id: str | None = None) -> None:
        """Set the one correction under ``key`` to ``usd`` in all: it stands for the total, not an addition,
        so asking again with the same amount changes nothing and a new amount replaces the old one."""
        with self._locked():
            held = next((e for e in self._entries() if e.get("key") == key and e["op"] == "reserve"), None)
            if held is None:
                if not usd:
                    return
                held = {"id": uuid.uuid4().hex[:12]}
                self._append({"op": "reserve", "id": held["id"], "usd": 0.0, "what": what, "run_id": run_id,
                              "key": key, "at": datetime.now(UTC).isoformat()})
            last = next((e for e in reversed(self._entries()) if e["op"] == "settle" and e["id"] == held["id"]), None)
            if last is None or last["usd"] != round(float(usd), 6):
                self._settle(held["id"], round(float(usd), 6))

    def settle_job(self, job_id: str) -> float:
        """A job ended without settling what it held (the server restarted under it): its open reservations
        are settled at what they held, the most it could have spent. Returns the dollars settled."""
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


def left(ledger: Ledger, run_id: str | None, committed: float | None = None) -> float:
    """GPU dollars left for ``run_id`` (infinite with no budget). On a per-run budget a chat with no run yet has
    all of it (its first paid step opens the run); on a period budget every run draws on the same total.
    ``committed``: its GPU spend, when already read."""
    if ledger.budget.dollars is None:
        return float("inf")
    if run_id is None and ledger.budget.period_days is None:
        return round(ledger.budget.dollars, 6)
    return ledger.remaining(run_id, committed)


def budget_left(project: Any, session_id: str | None = None) -> float:
    """What the GPU budget has left for this chat: the one figure every tool, page and state line shows.
    Infinite when no budget is set (``shown`` turns it into a figure for a page or a tool result)."""
    from opentrain.kernel import trainfile

    return left(Ledger(project.state, trainfile.for_project(project.directory).budget),
                chat_run_id(project, session_id))


def shown(usd: float) -> float | None:
    """A dollars-left figure for JSON and text: None when there is no cap."""
    return None if usd == float("inf") else round(usd, 4)


def left_text(project: Any, session_id: str | None = None) -> str:
    """One line for a state line or a tool result: GPU spend so far and the cap, if any."""
    from opentrain.kernel import trainfile

    tf = trainfile.for_chat(project, session_id)
    ledger, run_id = Ledger(project.state, tf.budget), chat_run_id(project, session_id)
    if tf.budget.dollars is None:
        return f"GPU spend ${ledger.committed(run_id) if ledger.windowed(run_id) else 0.0:.2f} (no budget set)"
    return f"GPU budget ${left(ledger, run_id):.2f} left of {tf.budget.describe()}"


class Meter:
    """Spend that accrues step by step (eval rows, labelled rows): each step reserves, before it runs, what
    steps have been costing (with headroom), and settles its real cost after, whatever happens. A stop
    part-way (the budget, a cancel, an error) leaves every step that was paid for in the ledger."""

    def __init__(self, ledger: Ledger, what: str, run_id: str | None = None, estimate: float = 0.0,
                 kind: str = GPU):
        self.ledger, self.what, self.run_id, self.kind = ledger, what, run_id, kind
        self.estimate, self.observed = estimate, 0.0
        self.measured = estimate > 0  # what a step costs is known: steps run side by side
        self.in_flight = 0
        self.lock = threading.Condition()

    def hold(self) -> str:
        """Reserve the next step; raises ``BudgetExceeded`` when the budget cannot cover it. Until one step
        has settled, what a step costs is unknown: steps go one at a time (so concurrent first steps cannot
        each reserve nothing), and none starts when nothing is left of the budget."""
        with self.lock:
            while not self.measured and self.in_flight:
                self.lock.wait()
            amount = max(self.estimate, 1.5 * self.observed)
            if self.kind == GPU and not self.measured and self.ledger.remaining(self.run_id) <= 0:
                raise BudgetExceeded(f"{self.what}: nothing is left of the {self.ledger.budget.describe()}, and "
                                     "what a step costs is not known yet. Raise the budget in the Trainfile to allow it.")
            rid = self.ledger.reserve(amount, self.what, self.run_id, self.kind)
            self.in_flight += 1
            return rid

    def settle(self, rid: str, usd: float) -> None:
        with self.lock:
            cost = float(usd or 0.0)
            self.observed = max(self.observed, cost)
            self.measured = True  # one step's real cost is known (a free model's is 0): the rest run side by side
            self.ledger.settle(rid, round(cost, 6))
            self.in_flight = max(0, self.in_flight - 1)
            self.lock.notify_all()
