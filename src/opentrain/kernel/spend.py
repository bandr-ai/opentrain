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

A limit the person set holds for every job, whoever runs it: new work that would pass it does not start, and running
work stops once the chat's work, every running job at what it has cost so far (``live_total``), reaches it. The check
is where jobs report their cost (``JobContext.cost`` for work this server runs, ``RunService.t_train_status`` for a
trainer's), so a new kind of job has it without asking; Modal's own worker checks too, for when the server is away.
A job whose cost cannot be read while it runs (no rate, no meter) counts at its estimate. With no limit nothing stops
for money: a run past its estimate is reported and keeps going. Settlements always reflect incurred costs.
"""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from opentrain import jsonl
from opentrain.kernel.filelock import lock, unlock
from opentrain.kernel.tool import ToolError

GPU, API = "gpu", "api"
"""What a ledger entry paid for: GPU time, or API calls made by jobs."""

BILLED, METERED, ACCRUED, QUOTE = "billed", "metered", "accrued", "quote"
"""How a booked figure is known (``kernel.cost``): the provider's bill, OpenTrain's meter of its containers, run time
at a rate, or a quote with nothing to measure it by."""
_SAID = {BILLED: "billed", METERED: "measured", None: "measured", ACCRUED: "accrued", QUOTE: "quote"}


def _how(e: dict) -> str | None:
    """How a settlement's figure is known; an entry written before ``how`` was kept says it with two flags."""
    if e.get("how"):
        return e["how"]
    return ACCRUED if e.get("pending") else METERED if e.get("estimate") else None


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
        """Settled spend plus open entries (work still running, at its estimate, or at what it has cost once that is more). ``run_id``: one chat's run;
        None: the whole project. ``kind``: GPU, API, or None for both."""
        return round(sum(s["amount"] for s in self._states(run_id, kind).values()), 6)

    def reserved(self, run_id: str | None = None, kind: str | None = None) -> float:
        """Estimates of work still running, not yet settled."""
        return round(sum(s["amount"] for s in self._states(run_id, kind).values() if s["open"]), 6)

    def totals(self, run_id: str | None = None, states: dict[str, dict] | None = None) -> dict[str, dict[str, float]]:
        """Per kind (GPU, API): ``committed`` (settled plus open), ``reserved`` (open, at its estimate), and finished
        work by how its figure is known (``cost``): ``billed`` (the provider's bill), ``measured`` (OpenTrain's meter
        of its containers, or the cost the work reported itself), ``accrued`` (its run time at its rate, not yet
        billed) and ``quote`` (a quote with no rate to measure it by), in one read (or of ``states``, read already)."""
        zero = dict.fromkeys(("committed", "reserved", "remaining", "unmetered", *HOW), 0.0)
        out = {k: dict(zero) for k in (GPU, API)}
        for st in (self._states(run_id) if states is None else states).values():
            t = out.setdefault(st["kind"], dict(zero))
            t["committed"] += st["amount"]
            if st["open"]:
                t["reserved"] += st["amount"]
                if "so_far" in st:
                    # amount is already max(quote, reading): an overrun never creates a negative forecast.
                    t["remaining"] += st["amount"] - st["so_far"]
                else:
                    t["unmetered"] += st["amount"]  # no reading yet; neither spent nor known remaining
            else:
                t[_SAID.get(st.get("how"), "measured")] += st["amount"]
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
                state[e["id"]] = {"amount": e["usd"], "open": True, "job": e.get("job"), "kind": e.get("kind", GPU),
                                  "run": e.get("run_id"), "key": e.get("key")}
            elif e["id"] in state:
                if e["op"] == "run":  # booked under no chat at first (``correct``)
                    state[e["id"]]["run"] = e["run_id"]
                elif e["op"] == "settle":  # settled again later: a correction from the provider's bill
                    state[e["id"]] = {**state[e["id"]], "amount": e["usd"], "open": False, "how": _how(e)}
                elif e["op"] == "billed":  # the provider's bill for it is in (as a correction)
                    state[e["id"]] = {**state[e["id"]], "how": BILLED}
                elif e["op"] == "release" and state[e["id"]]["open"]:  # spent money is never given back
                    state[e["id"]] = {**state[e["id"]], "amount": 0.0, "open": False}
        for i, usd in _live(self.path.parent.parent).items():
            if i in state and state[i]["open"]:  # past its estimate, running work counts at what it has cost
                state[i].update(so_far=usd, amount=max(state[i]["amount"], usd))
        return state if run_id is None else {i: s for i, s in state.items() if s["run"] == run_id}

    @contextlib.contextmanager
    def _locked(self):
        """The engine and the MCP server may write at once; a read and its append are one step."""
        with open(self.path.with_suffix(".lock"), "a") as fh:
            lock(fh)
            try:
                yield
            finally:
                unlock(fh)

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
                spent = self._spent(run_id)
                if spent + usd > cap + 1e-9:
                    raise LimitReached(cap, spent, usd, what)
                left = round(cap - spent, 4)
            self._append({"op": "reserve", "id": rid, "usd": usd, "what": what, "run_id": run_id,
                          **({"kind": kind} if kind != GPU else {}),
                          **({"job": job} if job else {}), "at": datetime.now(UTC).isoformat()})
        return rid, left

    def _spent(self, run_id: str, so_far: bool = False) -> float:
        """What is committed for a chat's limit, not the user-facing spend figure. ``so_far``: work
        still running that says what it costs counts at that, also below its estimate."""
        states = self._states(run_id)
        if so_far:
            states = {i: {**s, "amount": s["so_far"]} if s["open"] and s.get("so_far") is not None else s for i, s in states.items()}
        return _chat_figures(self, states, _jobs_under(self.path.parent.parent, run_id))["total_usd"]

    def opened(self, key: str, what: str, run_id: str | None, job: str) -> str | None:
        """The open entry of a running job nobody priced, made on the first call: what it costs is noted on it as it goes
        (``so_far``), and its last figure settles it (``correct``). None once it is settled."""
        with self._locked():
            held = next((i for i, s in self._states().items() if s.get("key") == key), None)
            if held is None:
                held = uuid.uuid4().hex[:12]
                self._append({"op": "reserve", "id": held, "usd": 0.0, "what": what, "run_id": run_id, "key": key,
                              "job": job, "at": datetime.now(UTC).isoformat()})
            return held if self._states()[held]["open"] else None

    def so_far(self, rid: str, usd: float) -> None:
        """Note what the running work that holds ``rid`` has cost: it counts at that once it is more than its estimate."""
        path = self.path.parent / "live.json"
        with self._locked():
            states = self._states()
            live = {**_live(path.parent.parent), rid: round(float(usd), 6)}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({k: v for k, v in live.items() if states.get(k, {}).get("open")}))
            tmp.replace(path)

    def close(self, key: str) -> None:
        """The work under ``key`` has ended: its entry, when still open, is settled at what it had cost."""
        with self._locked():
            for rid, s in self._states().items():
                if s["open"] and s.get("key") == key:
                    self._settle(rid, s["amount"])

    def settle(self, rid: str, usd: float, how: str | None = None) -> None:
        """``how``: how the figure is known (``cost.BILLED``, ``METERED``, ``ACCRUED``, ``QUOTE``); None for the cost
        the work reported itself (an API call's charge, a run's own figure). The spend says which until ``billed``
        marks the provider's bill in."""
        with self._locked():  # eval threads settle while another writes: never append mid-read
            self._settle(rid, usd, how)

    def _settle(self, rid: str, usd: float, how: str | None = None) -> None:
        self._append({"op": "settle", "id": rid, "usd": usd, **({"how": how} if how else {}),
                      "at": datetime.now(UTC).isoformat()})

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

    def correct(self, key: str, usd: float, what: str, run_id: str | None = None, kind: str = GPU,
                how: str | None = None) -> None:
        """Set the one correction under ``key`` to ``usd`` in all: it stands for the total, not an addition,
        so asking again with the same amount changes nothing and a new amount replaces the old one. One booked under no
        chat moves to ``run_id`` when that is known."""
        with self._locked():
            held = next((e for e in self._entries() if e.get("key") == key and e["op"] == "reserve"), None)
            if held is None:
                if not usd:
                    return
                held = {"id": uuid.uuid4().hex[:12], "run_id": run_id}
                self._append({"op": "reserve", "id": held["id"], "usd": 0.0, "what": what, "run_id": run_id,
                              **({"kind": kind} if kind != GPU else {}),
                              "key": key, "at": datetime.now(UTC).isoformat()})
            last = next((e for e in reversed(self._entries()) if e["op"] == "settle" and e["id"] == held["id"]), None)
            if run_id and not held.get("run_id") and not any(e["op"] == "run" and e["id"] == held["id"] for e in self._entries()):
                self._append({"op": "run", "id": held["id"], "usd": 0, "run_id": run_id, "at": datetime.now(UTC).isoformat()})
            if last is None or last["usd"] != round(float(usd), 6) or (how and _how(last) != how):
                self._settle(held["id"], round(float(usd), 6), how)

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


def open_chat_run(project: Any, session_id: str | None, trigger: str = "bill", policy: dict[str, Any] | None = None) -> str | None:
    """The run a chat spends under, opened when it has none yet: by its first paid step, or by a bill for work nobody
    priced. One step for everyone who asks, so two that ask at once get the same run."""
    from opentrain.kernel.record import RunRecord
    from opentrain.kernel.store import lock_for

    s = project.store.get("session", session_id) if session_id else None
    if s and s.get("parent_id"):
        s = project.store.get("session", s["parent_id"]) or s
    if not s:
        return None
    with lock_for(f"chat-run:{s['id']}"):
        s = project.store.get("session", s["id"]) or s
        if not (run_id := (s.get("metadata") or {}).get("run_id")):
            run_id = RunRecord(project.state).open(trigger, policy or {}).run_id
            project.store.update("session", s["id"], {"metadata": {"run_id": run_id}})
        return run_id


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


def _live(state: Path) -> dict[str, float]:
    """What running jobs last said they have cost, by reservation (``Ledger.so_far``)."""
    try:
        return json.loads((state / "runs" / "live.json").read_text())
    except (OSError, ValueError):
        return {}


def live_total(state: Path, run_id: str, rid: str, usd: float) -> tuple[float, float] | None:
    """A running job's check against the person's limit, by what the chat's work has cost so far rather than
    what was left when the job started: notes ``usd``, what the job holding reservation ``rid`` has cost, and
    returns ``(the chat's total, the limit)``. Settled work counts at what it cost, each running job that
    reports here at what it has cost so far, other running work at its estimate. None with no limit."""
    ledger = Ledger(state)
    ledger.so_far(rid, usd)
    cap = limit(state, run_id)
    return None if cap is None else (round(ledger._spent(run_id, so_far=True), 4), cap)


RECORDS = ("ledger.jsonl", "limits.json", "limits.tmp", "live.json", "live.tmp")
"""The files under a state folder's ``runs/`` that say what was spent and what the person's limit is: any tool may
read them, only the server writes them (``sandbox`` for the shell, ``tools.paths`` for the file tools)."""


def at_limit(state: Path, rid: str, usd: float) -> tuple[float, float] | None:
    """``(the chat's total, the person's limit)`` once the running job that holds reservation ``rid``, at ``usd`` so
    far, has taken its chat to the limit; None before, and with no limit."""
    entry = Ledger(state).entry(rid)
    seen = live_total(state, entry["run_id"], rid, usd) if entry and entry.get("run_id") else None
    return seen if seen and seen[0] >= seen[1] - 1e-9 else None


def room(state: Path, run_id: str | None) -> float | None:
    """Dollars left under the chat's limit (``Ledger._spent``), or None with no limit."""
    cap = limit(state, run_id)
    if cap is None:
        return None
    return max(0.0, round(cap - Ledger(state)._spent(run_id), 4))


HOW = ("billed", "measured", "accrued", "quote")
"""Finished work by how its figure is known (``Ledger.totals``)."""


def summary(state: Path, run_id: str | None) -> dict[str, float]:
    """What a chat (``run_id``) or, with None, the whole project has spent: GPU and API dollars and ``total``
    (settled plus running work). ``spent_usd`` counts settled figures plus open live readings;
    ``remaining_usd`` is the uncovered portion of open quotes with a reading, while ``unmetered_usd``
    holds quotes without any reading. ``running`` (work not yet settled, at its estimate or, once that is more, at what it has cost;
    ``running_api``: of it, API), and finished work as ``billed``, ``measured``, ``accrued`` and ``quote`` (``Ledger.totals``)."""
    return _figures(Ledger(state).totals(run_id))


_NOTHING = {k: dict.fromkeys(("committed", "reserved", "remaining", "unmetered", *HOW), 0.0) for k in (GPU, API)}


def _figures(t: dict[str, dict[str, float]]) -> dict[str, float]:
    gpu, api = t[GPU]["committed"], t[API]["committed"]
    # Keep committed totals for budget admission; public spend uses only recorded work.
    gpu_spent = gpu - t[GPU]["remaining"] - t[GPU]["unmetered"]
    api_spent = api - t[API]["remaining"] - t[API]["unmetered"]
    return {"spent_usd": round(gpu_spent + api_spent, 4), "spent_gpu_usd": round(gpu_spent, 4),
            "spent_api_usd": round(api_spent, 4), "remaining_usd": round(t[GPU]["remaining"] + t[API]["remaining"], 4),
            "unmetered_usd": round(t[GPU]["unmetered"] + t[API]["unmetered"], 4),
            "gpu_usd": round(gpu, 4), "api_usd": round(api, 4), "total_usd": round(gpu + api, 4),
            "running_usd": round(t[GPU]["reserved"] + t[API]["reserved"], 4),
            "running_api_usd": round(t[API]["reserved"], 4),
            **{f"{h}_usd": round(t[GPU][h] + t[API][h], 4) for h in HOW}}


def _jobs(store: Any, session_id: str) -> list[dict[str, Any]]:
    """The jobs of a whole chat: its own and its subagents'."""
    from opentrain.kernel.training_runs import _roots

    roots = _roots(SimpleNamespace(store=store))
    chat = roots.get(session_id, session_id)
    return [j for s in {chat, *(s for s, r in roots.items() if r == chat)} for j in store.find("job", session_id=s)]


class _Records:
    """A project's records, read from its file: the limit is also held to by processes that have no server."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db

    def find(self, kind: str, session_id: str | None = None) -> list[dict[str, Any]]:
        where, args = ("", [kind]) if session_id is None else (" AND session_id=?", [kind, session_id])
        return [json.loads(d) for (d,) in self.db.execute(f"SELECT data FROM object WHERE kind=?{where}", args)]


def _jobs_under(state: Path, run_id: str) -> list[dict[str, Any]]:
    """The jobs of the chat that spends under ``run_id``."""
    path = state / "opentrain.db"
    if not path.exists():
        return []
    with contextlib.closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as db:
        records = _Records(db)
        chat = next((s["id"] for s in records.find("session") if (s.get("metadata") or {}).get("run_id") == run_id), None)
        return _jobs(records, chat) if chat else []


def chat_summary(project: Any, session_id: str | None) -> dict[str, float]:
    """``summary`` for one chat, with what its jobs cost that its entries do not hold (``_chat_figures``); zeros before
    anything cost. The limit uses total commitments rather than just what has been observed."""
    if not session_id:
        return _figures(_NOTHING)
    ledger, run_id = Ledger(project.state), chat_run_id(project, session_id)
    states = ledger._states(run_id) if run_id else {}  # one read: a bill that lands meanwhile is in all of it or in none
    jobs = _jobs(project.store, session_id)
    # JobContext.cost saves the job before the ledger reading. Use a newer observed figure on that
    # job's own open hold for display; do not count parent/child rollups or a quote as a reading.
    from opentrain.kernel.training_runs import own_cost

    for j in jobs:
        st = states.get(j.get("reservation") or j.get("holds"))
        if st and st["open"] and (j.get("cost_source") in (METERED, BILLED, "modal", "runpod") or j.get("own_usd")):
            usd = own_cost(j, jobs)
            if usd > (st.get("so_far") or 0):
                st.update(so_far=usd, amount=max(st["amount"], usd))
    return _chat_figures(ledger, states, jobs)


def _chat_figures(ledger: Ledger, states: dict[str, dict], jobs: list[dict[str, Any]]) -> dict[str, float]:
    """A chat's spend by its ledger entries and its jobs. A script started with no price holds no reservation, so a cost
    from before such scripts were booked is on the job alone. And the whole is never less than its jobs' own costs: an
    eval's entries can be settled below what the provider billed for it."""
    from opentrain.kernel.training_runs import own_cost

    out = _figures(ledger.totals(states=states))
    held: dict[str, float] = {}
    for st in states.values():
        if who := st.get("job") or str(st.get("key") or "").removeprefix("bill:"):
            held[who] = held.get(who, 0.0) + st["amount"]

    def add(usd: float, said: str) -> None:
        for k in ("gpu_usd", "total_usd", "spent_gpu_usd", "spent_usd", said):
            out[k] = round(out[k] + usd, 4)

    for j in jobs:
        if j.get("kind") == "command" and not j.get("reservation"):
            usd = float(j.get("cost_usd") or 0) - held.get(j["id"], 0.0)
            if usd > 0:
                said = "running" if j.get("state") == "running" else _SAID.get(j.get("cost_source"), "accrued")
                add(usd, f"{'billed' if j.get('cost_source') in ('modal', 'runpod') else said}_usd")
    own = [(own_cost(j, jobs), j.get("cost_source") in ("modal", "runpod") or bool(j.get("own_usd"))) for j in jobs]
    # a GPU provider's bill is held to the GPU entries alone, so what an API cost never hides what is missing
    if (short := max(sum(c for c, _ in own) - out["total_usd"], sum(c for c, gpu in own if gpu) - out["gpu_usd"])) > 0.00005:
        add(short, "billed_usd")
    # A separate run's reservation can mask a known bill in the committed total, but never in the
    # observed GPU figure. This floor changes only the display, not reservations or limit admission.
    if (short := sum(c for c, gpu in own if gpu) - out["spent_gpu_usd"]) > 0.00005:
        out["spent_gpu_usd"] = round(out["spent_gpu_usd"] + short, 4)
        out["spent_usd"] = round(out["spent_usd"] + short, 4)
    return out


def spend_text(project: Any, session_id: str | None = None) -> str:
    """One line for a state line or a tool result: what this chat's work has spent so far, by how each figure is
    known."""
    return work_line(chat_summary(project, session_id), "this chat's spend")


def work_line(s: dict[str, float], head: str) -> str:
    """``summary`` in words: finished work billed, measured and accrued (not yet billed), and apart from it the
    figure of work still open: an estimate is never part of the figure called spend."""
    open_usd, open_api = s.get("running_usd") or 0.0, s.get("running_api_usd") or 0.0
    gpu, api = s["gpu_usd"] - (open_usd - open_api), s["api_usd"] - open_api
    out = (f"{head} ${gpu + api:.2f} on finished work (GPU ${gpu:.2f}, API ${api:.2f}): billed "
           f"${s['billed_usd']:.2f}, measured ${s['measured_usd']:.2f}, accrued (not yet billed) ${s['accrued_usd']:.2f}")
    if s.get("quote_usd"):
        out += f", held at a quote with no rate to measure it by ${s['quote_usd']:.2f}"
    if round(s["spent_usd"] - gpu - api, 4):
        out += f"; including current job readings, ${s['spent_usd']:.2f} spent so far"
    if s["remaining_usd"]:
        out += f"; about ${s['remaining_usd']:.2f} more to finish work with a live reading"
    if s["unmetered_usd"]:
        out += f"; ${s['unmetered_usd']:.2f} reserved for work without a live cost reading"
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
