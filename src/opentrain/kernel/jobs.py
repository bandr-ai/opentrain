"""Jobs belong to the server, not to the agent's turn.

Anything that takes minutes or hours — mining tasks, sampling a model, scoring held-out tasks,
a training run on a remote backend — runs here as a job. The tool that starts one returns at
once with the job id. The job's state is a projected object (``job.created`` / ``job.updated``)
that every client sees live, and when it finishes the session that started it gets a system
reminder queued, which wakes the agent to act on the result. Jobs survive the agent's turn and
the client; training jobs on a backend are re-attached when the server restarts.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import re
import shlex
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from opentrain.kernel.failures import (
    JobFailure,
    classify,
    clean,
    observe,
    smoke_note,
    smoke_result,
    track_steps,
    warnings,
)
from opentrain.kernel.failures import note as failure_note
from opentrain.kernel.training_runs import stamp, unrecorded

log = logging.getLogger("opentrain.jobs")

TERMINAL = ("succeeded", "failed", "cancelled")
POLL = 15.0
WATCH = 60.0
"""Seconds between looks at a running local job for quiet failures (no output, a NaN loss)."""
_LOSS = re.compile(r"\bloss\b['\"]?\s*[=:]\s*['\"]?(nan|[-+]?inf|[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)", re.IGNORECASE)
MEASURED = ("forecast_", "early_check")
"""Warning kinds that report what a run measured (its pace, its loss so far): information, never a nudge to stop."""
PROVIDER = "provider_"
"""Warning kinds for what the provider did to a job (Modal ran its function again in a new container): facts."""
UNDER: contextvars.ContextVar[str | None] = contextvars.ContextVar("opentrain_job_under", default=None)
"""The job (a recipe ladder) starting jobs from this context: they report to it, not to the chat, while it runs."""


def _now() -> float:
    return time.time()


def fingerprint(command: str, cwd: Path) -> str:
    """What a command runs: its text and the content of the files it names (an edited script is a new input)."""
    try:
        words = shlex.split(command)
    except ValueError:  # unbalanced quotes: the words are still worth a look
        words = command.split()
    h = hashlib.sha256(command.encode())
    for word in words:
        try:
            p = (cwd / word).resolve()
            if p.is_file() and p.stat().st_size < 5_000_000:
                h.update(word.encode() + b"\0" + p.read_bytes())
        except (OSError, ValueError):
            continue
    return h.hexdigest()[:16]


def call_fingerprint(project: Any, extra: str | None = None) -> str | None:
    """What the tool call now running gives a job as its input: the tool, every argument it was called with, and
    the content of every file an argument names (``fingerprint``, under the project's folder), plus ``extra`` (what
    a call site adds, such as a command's files under its own workdir). ``extra`` outside a tool call. A ``view``
    (the graphs drawn for the person, also on a ladder's steps) is left out: it changes what is shown, not what
    runs, so rewording it does not get a job that failed the same way twice started again (``_refuse_repeat``)."""
    from opentrain.kernel.plan import CALL

    call = CALL.get()
    if call is None or not call.tool:
        return extra
    cwd = Path(project.directory)

    def runs(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: runs(x) for k, x in v.items() if k != "view"}
        if isinstance(v, (list, tuple)):
            return [runs(x) for x in v]
        return v

    args = runs(call.args)
    h = hashlib.sha256(json.dumps({"tool": call.tool, "args": args}, sort_keys=True, default=str).encode())

    def files(v: Any) -> None:
        if isinstance(v, str) and len(v) < 20_000:  # a path, a command, a script line: not a pasted body
            h.update(fingerprint(v, cwd).encode())
        elif isinstance(v, dict):
            for x in v.values():
                files(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                files(x)

    files(args)
    h.update((extra or "").encode())
    return h.hexdigest()[:16]


class JobCancelled(Exception):
    """The job was stopped. Its message, if any, is what the stop may have left running: it goes on the job's error."""


PRE_RESTART = "pre-restart record"
"""``job["seen"]["by"]`` for a job not looked at since the server came back: what it says is from before."""


def seen_line(j: dict[str, Any]) -> str | None:
    """Who last saw a job that is not over in the state it shows, and when: "last seen running at 19:47:30
    (pre-restart record); not checked since the restart". None when nothing recorded it."""
    seen = j.get("seen") if isinstance(j, dict) else None
    if not isinstance(seen, dict) or j.get("state") in TERMINAL:
        return None
    at = seen.get("at")
    when = time.strftime("%H:%M:%S", time.localtime(float(at))) if isinstance(at, (int, float)) else "an unknown time"
    what = seen.get("state") or j.get("state")
    by = seen.get("by") or "unknown"
    if by == PRE_RESTART:
        return f"last seen {what} at {when}, before the server restarted; not checked since the restart"
    return f"seen {what} by the {by} at {when}" + (f" ({seen['said']})" if seen.get("said") else "")


class JobContext:
    """Handed to a local job's function: report progress, write log lines, notice cancellation."""

    def __init__(self, jobs: Jobs, job_id: str):
        self.jobs, self.job_id = jobs, job_id
        self.cancel_event = threading.Event()
        # the server is going away: a follower stops following and leaves the work running (``park``); never a cancel
        self.detach_event = threading.Event()
        self.stopped: str | None = None  # why the job stopped itself (its timeout, a failed check): it failed
        self.cancelled_by: str | None = None  # who cancelled it: the person, the agent
        self.quiet = False  # cancelled without telling its chat (the person stopped the whole chat)
        from opentrain.kernel.experiments import Observer

        self._observed: dict[str, tuple[str, str]] = {}
        self._peak = 0
        self._done: dict[Any, int] = {}  # finished attempts per batch (a teacher pass runs several), by its start
        self.observe = Observer(self.record_experiment)

    def record_experiment(self, value: dict[str, Any]) -> None:
        """Persist evidence and mirror safe milestones into the diagnostic log."""
        for row in value["attempts"]:
            state = (row["stage"], row["outcome"])
            if self._observed.get(row["id"]) != state and row["stage"] != "queued":
                self.log(f"{row['task']} · attempt {row['attempt']}: {row['stage']} · {row['outcome']}")
            self._observed[row["id"]] = state
        from opentrain.kernel.experiments import counts

        self._done[value.get("started")] = counts(value)["completed"]
        self.note(experiment=value, attempts_done=sum(self._done.values()))
        try:
            self._attempt_news(value)
        except Exception:  # noqa: BLE001 - news about the job is never why the job fails
            log.warning("attempt news for %s failed", self.job_id, exc_info=True)

    def _attempt_news(self, value: dict[str, Any]) -> None:
        """Wake the chat while the attempts run, as the job recorded with ``wake_on_attempts`` (sampling and scoring
        record ``first`` unless the agent said otherwise; a job that recorded nothing, such as a teacher pass, never
        wakes the chat before its end): ``first`` once the first wave has finished (as many attempts as ran at once
        at the most), a number ``N`` each time another N have finished, counted across all of the job's batches,
        ``none`` never. The job's end reports as always, so a wake-up that would land on its last attempt is left
        to it."""
        from opentrain.kernel.experiments import counts, summary, summary_line

        c = counts(value)
        self._peak = max(self._peak, c["active"])  # the most attempts seen running at once
        if not c["completed"] or c["completed"] >= int(value.get("expected") or 0) or value.get("ended"):
            return
        rec = self.jobs.store.get("job", self.job_id) or {}
        wake = rec.get("wake_on_attempts")
        if wake in (None, "none"):
            return
        finished = sum(self._done.values())  # across batches, as jobs watch counts from
        woke = list(rec.get("attempt_wakes") or [])
        start = int(rec.get("wake_from") or 0)  # finished attempts when the setting was made (jobs watch)
        due = False
        if wake == "first":  # one wave: as many as run at once (the job's setting, else the most seen)
            wave = max(1, int(value.get("concurrent") or 0) or self._peak)
            due = not [w for w in woke if w > start] and finished - start >= wave
        elif type(wake) is int and wake > 0:
            due = finished - max([start, *woke]) >= wake
        if not due:
            return
        self.note(attempt_wakes=(woke + [finished])[-50:])
        how = ("a wave of attempts finished (wake_on_attempts first)" if wake == "first"
               else f"another {wake} attempts finished (wake_on_attempts {wake})")
        self.jobs.report(self.job_id, f"Still running; {how}. " + summary_line(summary(value) or {})
                         + " jobs status shows these numbers as they change; jobs watch sets what wakes you next.")

    def touch(self) -> None:
        """The work showed a sign of life (output that is not a whole line yet, such as a progress bar redrawn
        in place, or a file it wrote): it is not quiet."""
        moved = getattr(self.jobs, "moved", {})
        if self.job_id in moved:
            moved[self.job_id] = time.time()

    def progress(self, fraction: float | None = None, detail: str | None = None, of: str | None = None) -> None:
        """How far the work is. ``of``: the phase the fraction counts, when the work named one (``progress_of``)."""
        patch: dict[str, Any] = {}
        if fraction is not None:
            patch["progress"] = max(0.0, min(1.0, float(fraction)))
            patch["progress_of"] = of
        if detail is not None:
            patch["detail"] = detail
        if patch:
            moved = getattr(self.jobs, "moved", {})  # a stand-in Jobs (tests) may not watch
            if self.job_id in moved:
                moved[self.job_id] = time.time()
            get = getattr(self.jobs.store, "get", None)  # a stand-in store (tests) may not read
            if "progress" in patch and not of and get:  # the clock a forecast reads for a job that reports only a fraction done
                seen = dict((get("job", self.job_id) or {}).get("progress_seen") or {})
                point = [time.time(), patch["progress"]]
                if "first" not in seen and patch["progress"] > 0:
                    seen["first"] = point
                if seen.get("first") and patch["progress"] >= seen["first"][1]:
                    seen["last"] = point
                patch["progress_seen"] = seen
            self.jobs.store.update("job", self.job_id, patch)

    def metrics(self, values: dict[str, float]) -> None:
        """Numbers the work reports (``OPENTRAIN_METRIC name=value`` lines): one series each. ``step``, ``epoch``,
        ``round`` and ``candidate`` say where the run is (an x axis) rather than being charted themselves."""
        from opentrain.kernel.charts import AXIS_KEYS, keep, point, recommend, where

        j = self.jobs.store.get("job", self.job_id) or {}
        series = {k: list(v) for k, v in (j.get("series") or {}).items()}
        at = where(j, j.get("detail") or "", values, time.time())
        for name, value in values.items():
            if name in AXIS_KEYS:
                continue
            series[name] = keep(series.get(name) or [], point(j.get("progress"), value, at))
        self.jobs.store.update("job", self.job_id, {"series": series,
                                                    "charts_auto": recommend({**j, "series": series})})

    def stop(self, reason: str) -> None:
        """End the job because it reached a limit of its own: it fails with ``reason``, not as a cancel."""
        self.log(reason)
        self.stopped = self.stopped or reason
        self.cancel_event.set()

    def warn(self, kind: str, text: str) -> None:
        """Tell the agent once (per kind) that the job is heading somewhere it should know about."""
        self.jobs.say_warnings(self.job_id, self.jobs.get(self.job_id), [{"kind": kind, "text": text}])

    def log(self, line: str, own: bool = False) -> None:
        """A line of the job's output; ``own``: OpenTrain's own note about the job (``Jobs.append_log``)."""
        if own:
            self.jobs.append_log(self.job_id, line, own=True)
        else:
            self.jobs.append_log(self.job_id, line)

    def cost(self, usd: float, source: str = "estimate", final: bool = False) -> None:
        """What the job has spent so far, shown with the job, and where the figure comes from. Past its estimate
        (or, when its planned step has several jobs, past what the step was approved for) the agent and the person are told
        (``failures.overruns``); the job goes on, unless its chat's work is now at the limit the person set: then it
        stops. ``final``: the job is ending, so no "still running" alert and nothing to stop."""
        self.jobs.store.update("job", self.job_id, {"cost_usd": round(float(usd), 4), "cost_source": source})
        from opentrain.kernel.failures import overruns
        from opentrain.kernel.spend import METERED, Ledger, at_limit, open_chat_run

        project, j = self.jobs.project, self.jobs.get(self.job_id)
        ledger, rid = Ledger(project.state), j.get("reservation") or j.get("holds")
        if not rid and usd > 0 and j.get("kind") == "command":
            # nobody priced it, so nothing was reserved: an entry stays open at what it has cost so far, under the key
            # its last figure and its bill replace (``cost.book``), so the limit counts it while it runs
            key, what = f"bill:{self.job_id}", str(j.get("title") or self.job_id)
            run_id = j.get("run_id") or open_chat_run(project, j.get("session_id"))
            rid = None if final else ledger.opened(key, what, run_id, self.job_id)
            if rid is None:  # at its end, or settled before (a restart): the figure itself
                ledger.correct(key, round(float(usd), 4), what, run_id, how=METERED if source == METERED else None)
        if final:
            return
        if rid:
            ledger.so_far(rid, usd)
        if rid and not self.cancel_event.is_set() and (seen := at_limit(project.state, rid, usd)):
            self.stop(f"stopped at the ${seen[1]:.2f} spend limit the person set (${seen[0]:.2f} across this chat's "
                      f"work, this run ${float(usd):.2f})")
            return
        from opentrain.kernel.plan import spend_now

        if found := overruns({**j, **spend_now(self.jobs.project, j)}, usd):
            self.jobs.say_warnings(self.job_id, j, found)

    def note(self, **fields: Any) -> None:
        """Extra facts on the job record (which model server it used, for its bill)."""
        self.jobs.store.update("job", self.job_id, fields)

    def meter(self, usd_per_second: float | Callable[[], tuple[float, str] | None]) -> Any:
        """Keep the job's cost current while it runs: GPU time so far at ``usd_per_second``, or what a function
        says it has cost so far and where that figure comes from (None: nothing to show yet). Returns a function
        that stops the meter."""
        stop = threading.Event()
        t0 = time.time()

        def tick() -> None:
            while not stop.wait(20) and not self.detach_event.is_set():
                if not callable(usd_per_second):
                    self.cost(usd_per_second * (time.time() - t0))
                elif (got := usd_per_second()) is not None:
                    self.cost(*got)

        threading.Thread(target=tick, daemon=True).start()
        return stop.set

    def check(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelled()

    def park(self) -> None:
        """The server is shutting down (``Jobs.close``): stop following here and leave the work running, on the
        provider or as a local process, for the next server to follow (``Jobs._resume``). Never returns: nothing
        after it (booking, a final state, a stop) may run, since the work did not end and the store is closing."""
        while True:
            time.sleep(3600)

    def follow_point(self) -> None:
        """Where a follower loop checks the server's shutdown: parks on it (``park``)."""
        if self.detach_event.is_set():
            self.park()


class Jobs:
    def __init__(self, project: Any, loop: asyncio.AbstractEventLoop | None = None, poll: float = POLL):
        self.project, self.store, self.loop, self.poll = project, project.store, loop, poll
        self.contexts: dict[str, JobContext] = {}
        self.pollers: dict[str, asyncio.Task] = {}
        self._refusals: dict[tuple[str, str, str], int] = {}  # unchanged repeats refused, with nobody to answer
        self.dir = project.state / "jobs"
        self._closed = False
        self.moved: dict[str, float] = {}  # when each running local job last wrote a line or moved
        self.watch_every = WATCH
        # what this start found and did, as facts: the restart reminder is built from it (``restart_report``)
        self.restart_report: dict[str, Any] = {"at": _now(), "followed": [], "stopped": [], "failed": []}
        # ended jobs whose chat has not been told yet: told by whoever ended them, else by ``tell_owed``
        self._owed: set[str] = set()
        self._ending: set[str] = set()  # being ended now, by a thread that tells the chat itself
        self._telling = threading.Lock()
        adopted: set[int] = set()
        for j in self.store.find("job"):  # resume: local jobs died with the process; backend jobs go on
            if j["state"] in TERMINAL:
                if (j.get("news") or {}).get("told") is False:
                    self._owed.add(j["id"])
                continue
            # what the record says is from before the restart until someone looks again (the provider, the process)
            self.store.update("job", j["id"], {"seen": self._seen_before(j)})
            if j.get("backend_job"):
                self._schedule_poll(j["id"])
                self.restart_report["followed"].append({"job": j["id"], "title": j.get("title"),
                                                        "how": f"its trainer ({j.get('backend')}) is asked again"})
            elif self._resume(j):
                if isinstance(j.get("pid"), int):
                    adopted.add(int(j["pid"]))
                how = ("its work on the provider is asked about again" if j.get("provider_ref") or j.get("run_key")
                       else f"its local process {j.get('pid')} is followed again")
                self.restart_report["followed"].append({"job": j["id"], "title": j.get("title"), "how": how})
                continue
            else:
                if exp := j.get("experiment"):
                    from opentrain.kernel.experiments import finish

                    finish(exp)
                    self.store.update("job", j["id"], {"experiment": exp})
                note = (self.store.get("job", j["id"]) or {}).get("restart_note")  # what the provider said of it
                self.store.update("job", j["id"], {"state": "failed", "error": "the server restarted during the run"
                                                   + (f"; {note}" if note else ""),
                                                   "time": {"ended": _now()}, **self._settle_holds(j),
                                                   # a cut subagent's chat is told below, with where its work is
                                                   "news": {"told": j.get("kind") == "subagent"}})
                if j.get("kind") != "subagent":
                    self._owed.add(j["id"])
                self.restart_report["failed"].append({"job": j["id"], "title": j.get("title"), "why": (
                    note or "its work ran inside the server process, which a restart ends")})
                if j.get("kind") == "subagent":
                    self._subagent_cut(j)
        self._sweep_procs(adopted)

    @staticmethod
    def _seen_before(j: dict[str, Any]) -> dict[str, Any]:
        """``seen`` for a job the restart found not over: what its record says, and the last time anything
        recorded it (a provider look, a local process check, its last log line), from before the restart."""
        prior = j.get("seen") if isinstance(j.get("seen"), dict) else {}
        at = prior.get("at") or (j.get("provider_state") or {}).get("at") or (j.get("time") or {}).get("started")
        return {"by": PRE_RESTART, "at": at, "state": j.get("state"),
                **({"before": {k: prior[k] for k in ("by", "at") if k in prior}} if prior.get("by") else {})}

    def _sweep_procs(self, adopted: set[int]) -> None:
        """Processes an earlier server started and recorded (``kernel.procs``) that no job here follows again are
        stopped, their whole group; each is said in the restart report and on the job that owned it."""
        from opentrain.kernel import procs

        try:
            done = procs.sweep(self.project.state, lambda rec: int(rec["pid"]) in adopted)
        except Exception:  # noqa: BLE001 - a broken record must not stop the server starting
            log.exception("could not sweep the processes an earlier server started")
            return
        for fact in done["stopped"]:
            self.restart_report["stopped"].append(fact)
            owner = fact.get("owner")
            j = self.store.get("job", owner) if owner else None
            if j is not None:
                self.store.update("job", owner, {"stopped_at_restart": {k: fact.get(k) for k in ("pid", "ran_s",
                                                                                                  "what")}})

    def _subagent_cut(self, j: dict[str, Any]) -> None:
        """A subagent the restart cut: its chat is told (queued, so the restart wakes it) with the session that
        holds the work, and decides whether it carries on."""
        sid, child = j.get("session_id"), j.get("subagent_session")
        if not sid or self.store.get("session", sid) is None:
            return
        if j.get("data_review"):  # nobody asked for it, so nobody is told to carry it on: the plan says it was cut
            from opentrain.kernel import review

            review.cut_by_restart(self.project, j)
            return
        where = (f" Its work so far is in session {child}; to let it carry on, call subagent with session_id={child} "
                 "and what is left.") if child else ""
        if j.get("recipe_design"):  # the chat's plans and training wait for a recipe this design never filed
            where = (" It filed no recipe, so plans and training still wait for one: start `recipe design` again, and "
                     "tell the person the research starts over.")
        from opentrain.ot import speak

        self.store.create("inbox", {"session_id": sid, "delivery": "queue", "status": "pending", "synthetic": True,
                                    "files": [], "time": {"created": _now()},
                                    "text": speak(f"Run {j['id']} (subagent: {j.get('title')}) was cut by a server "
                                                  f"restart before it reported.{where}")})

    def _settle_holds(self, j: dict[str, Any]) -> dict[str, Any]:
        """A local job ended by a restart leaves no hold open: what it reserved inside (serving, sampling
        attempts) is settled at what it held, the most it could have spent, since what it used is unknown.
        A command's own reservation is booked at what it ran up to the restart once its process ran
        (``cost.book``: its metered containers, else its run time to its log's last line), else given back."""
        try:
            from opentrain.kernel.spend import Ledger

            ledger = Ledger(self.project.state)
            held = ledger.settle_job(j["id"])
            if rid := j.get("reservation"):
                if j.get("pid"):
                    from opentrain.kernel import cost

                    p = self.dir / f"{j['id']}.log"
                    to = p.stat().st_mtime if p.exists() else time.time()
                    usd, kind, how = cost.book(self.project, j["id"], accrued=cost.accrued(
                        j, to, "to its log's last line before the restart"))
                    self.append_log(j["id"], f"booked ${usd:.2f} after the restart ({kind}): {how}")
                    return {"cost_usd": round(held + usd, 4)}
                ledger.release(rid)
        except Exception:  # noqa: BLE001 - a broken Trainfile must not stop the server starting
            log.exception("could not settle the spend held by job %s", j["id"])
            return {}
        return {"cost_usd": round(held, 4), "cost_source": "estimate"} if held > (j.get("cost_usd") or 0) else {}

    def _resume(self, j: dict[str, Any]) -> bool:
        """A command job whose processes outlived the server is followed again, not marked failed."""
        if j.get("kind") != "command" or not j.get("pid"):
            return False
        try:
            from opentrain.kernel.tools.command import resume

            return resume(self, j)
        except Exception:  # noqa: BLE001 - when it cannot be followed, it is marked failed as before
            log.exception("could not follow job %s again", j["id"])
            return False

    # ------------------------------------------------------------------ reading

    def get(self, job_id: str) -> dict[str, Any]:
        j = self.store.get("job", job_id)
        if j is None:
            raise KeyError(f"no run {job_id}")
        return j

    REPEAT_FAILURES = 2
    """The same job (kind and title) failing with the same error this many times running, with its input
    unchanged (the same arguments and script, ``fingerprint``), is not started again until the person has said
    something: the same input fails the same way, across turns too. A changed input (other arguments, an edited
    script) is a real retry and starts."""
    REFUSALS_TO_STOP = 3
    """Refusals of the same unchanged job, with nobody there to answer, before autonomous mode is turned off and
    the agent is told to sum up: past this it only spins on a job that cannot work."""

    def _refuse_repeat(self, session_id: str, kind: str, title: str, fingerprint: str | None = None) -> None:
        from opentrain.kernel.tool import ToolError

        same = [j for j in self.store.find("job", session_id=session_id, newest_first=True)
                if j.get("kind") == kind and j.get("title") == title
                and not j.get("data_review")][:self.REPEAT_FAILURES]  # a data review is OpenTrain's, never a retry
        if len(same) < self.REPEAT_FAILURES or any(j.get("state") != "failed" for j in same):
            return
        if len({(j.get("error") or "")[:300] for j in same}) != 1:
            return  # it failed differently each time: something changed, so another try can tell something
        since = (same[0].get("time") or {}).get("created") or 0
        spoke = any(not i.get("synthetic") and ((i.get("time") or {}).get("created") or 0) > since
                    for i in self.store.find("inbox", session_id=session_id))
        if spoke:
            return  # the person has spoken since: their decision, not a loop
        if (fingerprint or title) != (same[0].get("fingerprint") or title):
            return  # the input changed (an edited script, other arguments): a real retry
        error = (same[0].get("error") or "")[:200]
        from opentrain.kernel import autonomy

        if not autonomy.approver(self.project, session_id):
            raise ToolError(f"Not started: \"{title}\" failed {self.REPEAT_FAILURES} times in a row with the same "
                            f"error ({error}), and its input has not changed, so a third run fails the same way. "
                            "Change what is wrong (the script, the arguments, the data), or tell the person what "
                            "failed and what you need from them.")
        key = (session_id, kind, title)
        self._refusals[key] = self._refusals.get(key, 0) + 1
        if (self._refusals[key] >= self.REFUSALS_TO_STOP and autonomy.is_on(self.project, session_id)
                and not autonomy.timed(self.project, session_id)):  # a timed run goes on, with something else
            autonomy.set_mode(self.project, session_id, False)
            raise ToolError(f"Not started, and autonomous mode is now off: \"{title}\" failed "
                            f"{self.REPEAT_FAILURES} times with the same error ({error}) and was asked for "
                            f"{self._refusals[key]} more times unchanged. Stop here: write the person a short "
                            "summary of what was done, what failed and why, what it blocks, and the one decision "
                            "you need from them. Start nothing else.")
        raise ToolError(f"Not started: \"{title}\" failed {self.REPEAT_FAILURES} times in a row with the same error "
                        f"({error}), and its input has not changed, so a third run fails the same way.")

    def list(self, session_id: str | None = None, active: bool = False) -> list[dict[str, Any]]:
        out = self.store.find("job", session_id=session_id, newest_first=True)
        return [j for j in out if not active or j["state"] not in TERMINAL]

    def active_at(self, j: dict[str, Any]) -> float | None:
        """When a running job last showed progress: a line it wrote, a step, an attempt that moved. None for a job that
        is over or that nothing has been heard from yet. What the person sees as "no new progress for 6 min"."""
        if not j or j.get("state") in TERMINAL:
            return None
        seen = [self.moved.get(j["id"]), j.get("moved_at"), (j.get("experiment") or {}).get("last_activity")]
        if not any(seen):  # followed again after a restart: its log says when it last wrote
            try:
                seen.append((self.dir / f"{j['id']}.log").stat().st_mtime)
            except OSError:
                pass
        times = [float(t) for t in seen if isinstance(t, (int, float))]
        return max(times) if times else None

    def append_log(self, job_id: str, line: str, own: bool = False) -> None:
        """One line of a job's log. ``own``: OpenTrain's own line about the job (a warning, a note), marked with
        ``failures.OWN`` so it is never read as the job's output: not as evidence of why it failed, not as the job
        moving."""
        from opentrain.kernel.failures import OWN, clean_line

        line = clean_line(line.rstrip("\n"))
        if line is None:  # only terminal decoration (a box border, an empty redraw)
            return
        if own:
            line = OWN + line
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / f"{job_id}.log", "a") as f:
            f.write(line + "\n")
        if job_id in self.moved and not own:
            self.moved[job_id] = time.time()

    def logs(self, job_id: str, tail: int = 200) -> list[str]:
        j = self.get(job_id)
        p = self.dir / f"{job_id}.log"
        if j.get("backend_job"):
            ours = p.read_text().splitlines() if p.exists() else []  # the trainer's own log, then what OpenTrain added (warnings, GPU notes)
            from opentrain.recipes.backends import JobStore

            try:
                theirs = JobStore(self.project.state).logs(j["backend_job"], tail)
            except (KeyError, OSError):  # the trainer's record is gone: what OpenTrain wrote still shows
                theirs = []
            return hidden(clean([*theirs, *ours])[-tail:])
        return hidden(_tail(p, tail)) if p.exists() else []

    # ------------------------------------------------------------------ local jobs

    def start_local(self, session_id: str | None, kind: str, title: str, fn: Callable[[JobContext], Any], *,
                    run_id: str | None = None, summarize: Callable[[Any], str] | None = None,
                    job_id: str | None = None, fingerprint: str | None = None) -> dict[str, Any]:
        """Run ``fn`` in a thread as a job. ``job_id`` carries on an existing job's record (after a restart).
        ``fingerprint``: what a call site adds to the job's input; the input itself is always the tool call's
        arguments and the files they name (``call_fingerprint``), so a changed command or script is a new input."""
        if not job_id:
            fingerprint = call_fingerprint(self.project, fingerprint)
        if not job_id and session_id:
            self._refuse_repeat(session_id, kind, title, fingerprint)
        if job_id:
            job = self.store.update("job", job_id, {"state": "running"}) or self.get(job_id)
        else:
            job = self.store.create("job", {"session_id": session_id, "kind": kind, "title": title,
                                            "state": "running", "progress": None, "detail": "", "run_id": run_id,
                                            **({"fingerprint": fingerprint} if fingerprint else {}), **_under(),
                                            "time": {"created": _now(), "started": _now()}})
        ctx = JobContext(self, job["id"])
        self.contexts[job["id"]] = ctx
        self.moved[job["id"]] = time.time()
        done = threading.Event()

        def watch() -> None:
            while not done.wait(self.watch_every) and not self._closed:
                try:
                    self._watch_local(job["id"])
                except Exception:  # noqa: BLE001 - a failed look is tried again next time
                    log.exception("watching job %s failed", job["id"])

        used: set[str] = set()
        used_lock = threading.Lock()

        def served(app: str) -> None:
            """A model server the job sends requests to: recorded on the job when first used (a restart keeps it),
            so its bill is split among the jobs that used it."""
            with used_lock:
                if app in used:
                    return
                used.add(app)
                j = self.store.get("job", job["id"]) or {}
                from opentrain.serve.modal_account import active

                self.store.update("job", job["id"], {"serving_apps": sorted(used),
                                                     **({} if j.get("modal_profile") else {"modal_profile": active()}),
                                                     **({} if j.get("serving_app") else {"serving_app": app})})

        def work() -> None:
            from opentrain import scope

            with scope.chat(self.project, session_id):  # its work, and what it says when it ends
                _work()

        def _work() -> None:
            from opentrain.kernel.progress import (
                Cancelled,
                observing,
                reporting,
                serving_apps,
                serving_notes,
                working_for,
            )

            servers: list[str] = []
            left = ""  # what a stop may have left running (JobCancelled)
            raised = None  # a failure OpenTrain raised itself (failures.JobFailure): stored as raised
            try:
                # deep waits (a GPU starting) can see a cancel; servers it used are named at the end; what the
                # job records (attempts, scores) belongs to its chat
                with (reporting(ctx.log, ctx.cancel_event.is_set), serving_notes() as servers,
                      working_for(session_id, job["id"]), observing(ctx.observe), serving_apps(served)):
                    result = fn(ctx)
                state, err = "succeeded", None
            except (JobCancelled, Cancelled) as exc:
                result, state, err = None, "cancelled", "cancelled" + (f" by {ctx.cancelled_by}" if ctx.cancelled_by else "")
                if ctx.stopped:  # it hit a limit of its own: that is a failure, with the limit as its reason
                    state, err = "failed", ctx.stopped
                left = str(exc) if isinstance(exc, JobCancelled) else ""
            except Exception as exc:
                log.exception("job %s failed", job["id"])
                from opentrain.app import telemetry

                telemetry.exception("job", exc)
                for tb_line in traceback.format_exc().splitlines():  # OpenTrain's own frames: never evidence
                    self.append_log(job["id"], tb_line, own=True)
                result, state, err = None, "failed", f"{type(exc).__name__}: {exc}"
                raised = exc if isinstance(exc, JobFailure) else None
            finally:
                self.contexts.pop(job["id"], None)
                self.moved.pop(job["id"], None)
                done.set()
            # nothing between the work's end and its record may leave the job running forever or its chat unwoken:
            # a failed look at the evidence is logged, and the end is recorded and told either way
            failure, stale = None, False
            try:
                stale = self.get(job["id"]).get("detail") == "cancelling"  # it has ended: it no longer is
                ctx.observe({"event": "settled", "cancelled": state == "cancelled"})
                if ctx.observe.data is None and (exp := self.get(job["id"]).get("experiment")):
                    from opentrain.kernel.experiments import finish

                    finish(exp, state == "cancelled")
                    ctx.record_experiment(exp)
                if state == "succeeded":  # a run that graded nothing measured nothing: it is not a result
                    from opentrain.kernel.experiments import nothing_graded

                    if why := nothing_graded({**self.get(job["id"]), "result": _jsonable(result)}):
                        state, err = "failed", why
                for line in servers:  # never end a job silent about a GPU that is still up
                    self.append_log(job["id"], line, own=True)
                failure = None if state != "failed" else (raised.record(kind) if raised is not None
                                                           else classify(self.logs(job["id"]), err, job_kind=kind))
            except Exception:  # noqa: BLE001
                log.exception("what job %s showed at its end could not be read in full", job["id"])
            cost = result.get("cost_usd") if isinstance(result, dict) else None
            if left:  # after the failure is classified: it is not why the job ended
                err = f"{(err or '').rstrip('.')}. {left}"
            end = {"state": state, "error": err, "news": {"told": ctx.quiet},
                   "progress": 1.0 if state == "succeeded" else None, "progress_of": None,
                   **({"cost_usd": cost} if isinstance(cost, (int, float)) else {}),
                   **({"detail": None} if stale else {}),
                   **({"failure": failure} if failure else {}), "time": {"ended": _now()}}
            self._ending.add(job["id"])
            if not ctx.quiet:
                self._owed.add(job["id"])
            try:
                try:
                    self.store.update("job", job["id"], {**end, "result": _jsonable(result)})
                except Exception:  # noqa: BLE001 - a result that cannot be stored never leaves its job running
                    log.exception("the result of job %s could not be stored", job["id"])
                    self.store.update("job", job["id"], end)
                self._close_entry(job["id"])
                stamp(self.project, job["id"])
                summary = None
                if summarize and state == "succeeded":
                    try:
                        summary = summarize(result)
                    except Exception:  # noqa: BLE001 - the chat is told it ended, without the summary
                        log.exception("the summary of job %s failed", job["id"])
                if not ctx.quiet:
                    self._tell_end(job["id"], summary)
            finally:
                self._ending.discard(job["id"])

        threading.Thread(target=work, name=f"run {job['id']}", daemon=True).start()
        threading.Thread(target=watch, name=f"watch {job['id']}", daemon=True).start()
        return job

    def _close_entry(self, job_id: str) -> None:
        """The entry of a script nobody priced is open while it runs (``JobContext.cost``), and no longer."""
        try:
            from opentrain.kernel.spend import Ledger

            if self.get(job_id).get("kind") == "command":
                Ledger(self.project.state).close(f"bill:{job_id}")
        except Exception:  # noqa: BLE001 - the end is recorded and told either way
            log.exception("could not settle what job %s cost", job_id)

    def _watch_local(self, job_id: str) -> None:
        """A running local job going wrong without failing: quiet for too long, a NaN loss in its log, cost past
        its estimate. The same warnings a backend job gets from its trainer's status."""
        j = self.get(job_id)
        if j["state"] in TERMINAL or job_id not in self.moved:
            return
        loss = None
        for line in reversed(self.logs(job_id, 50)):
            if m := _LOSS.search(line):
                loss = float(m.group(1))
                break
        self._warn(job_id, {**j, "moved_at": self.moved[job_id]}, {"loss": loss}, _now())

    # ------------------------------------------------------------------ backend jobs

    def track_backend(self, session_id: str | None, backend_job: str, backend: str, title: str,
                      run_id: str | None, estimate: float | None = None, smoke: bool = False) -> dict[str, Any]:
        job = self.store.create("job", {"session_id": session_id, "kind": "train", "title": title, "state": "running",
                                        "backend": backend, "backend_job": backend_job, "run_id": run_id,
                                        "estimate_usd": estimate, "cost_usd": 0.0, "progress": None, "detail": "",
                                        **({"smoke": True} if smoke else {}), **_under(),
                                        "time": {"created": _now(), "started": _now()}})
        self._schedule_poll(job["id"])
        return job

    def _schedule_poll(self, job_id: str) -> None:
        if self.loop is None or self.loop.is_closed():
            return

        def start() -> None:
            if job_id not in self.pollers or self.pollers[job_id].done():
                self.pollers[job_id] = asyncio.get_running_loop().create_task(self._poll(job_id))

        try:
            if asyncio.get_running_loop() is self.loop:
                start()
                return
        except RuntimeError:
            pass
        self.loop.call_soon_threadsafe(start)

    async def _poll(self, job_id: str) -> None:
        while not self._closed:
            try:
                done = await asyncio.to_thread(self.refresh, job_id)
            except Exception as exc:  # noqa: BLE001 - a failed poll is retried on the next tick
                log.warning("polling %s failed: %s", job_id, exc)
                done = False
            if done:
                return
            await asyncio.sleep(self.poll)

    def refresh(self, job_id: str) -> bool:
        """Read a backend job's status once; settle and register the checkpoint when it ends."""
        from opentrain.recipes.service import RunService as Server

        j = self.get(job_id)
        if j["state"] in TERMINAL:
            return True
        srv = Server(self.project.state, "trainer", j.get("run_id"))
        st = srv.t_train_status(j["backend_job"])
        patch: dict[str, Any] = {"progress": st.get("progress"), "detail": st.get("detail") or "",
                                 "cost_usd": st.get("cost_usd", 0.0)}
        from opentrain.kernel import rows
        from opentrain.kernel.charts import AXIS_KEYS, keep, point, where

        row: dict[str, Any] = {}  # what this reading says that the last one did not
        now = _now()
        at = where(j, st.get("detail") or "", st.get("metrics"), now)  # step, epoch, round, seconds in: x axes
        if isinstance(st.get("loss"), (int, float)):  # a curve for clients: (progress, loss, at)
            curve = list(j.get("curve") or [])
            pt = point(st.get("progress"), st["loss"], at)
            if not curve or curve[-1][:2] != pt[:2]:
                curve = keep(curve, pt)
                row["loss"] = st["loss"]
            patch.update(loss=st["loss"], curve=curve)
        if isinstance(st.get("reward"), (int, float)):  # RL-style methods: (progress, mean reward, at)
            rc = list(j.get("reward_curve") or [])
            pt = point(st.get("progress"), st["reward"], at)
            if not rc or rc[-1][:2] != pt[:2]:
                rc = keep(rc, pt)
                row["reward"] = st["reward"]
            patch.update(reward=st["reward"], reward_curve=rc)
        if st.get("metrics"):  # every other number the method reports: one series per name
            series = {k: list(v) for k, v in (j.get("series") or {}).items()}
            for name, value in st["metrics"].items():
                if not isinstance(value, (int, float)) or isinstance(value, bool) or name in AXIS_KEYS:
                    continue
                pts = series.get(name) or []
                if not pts or pts[-1][1] != value:  # a number measured now and then (val_loss) is drawn once
                    series[name] = keep(pts, point(st.get("progress"), value, at))
                    row[name] = value
            patch["series"] = series
        if patch.get("curve") or patch.get("reward_curve") or patch.get("series"):
            from opentrain.kernel.charts import recommend

            patch["charts_auto"] = recommend({**j, **patch})  # what to show until the agent draws its own (job_charts)
        if row:
            rows.append(self.dir, job_id, {**{k: v for k, v in at.items() if k != "t"}, **row},
                        began=(j.get("time") or {}).get("started"), at=now)
        clock = track_steps(j, st.get("detail") or "", now)
        if clock:
            patch["steps_seen"] = clock
        if st.get("runtime"):  # what the run measured about itself, and what that says about the rest of it
            patch["runtime"] = st["runtime"]
            seen = observe({**j, **patch}, now)
            if seen:
                patch["observed"] = seen
        if (st.get("progress") != j.get("progress") or patch.get("loss") not in (None, j.get("loss"))
                or (clock or {}).get("last") != (j.get("steps_seen") or {}).get("last")):
            patch["moved_at"] = now
        if st.get("provider_events"):  # what the provider did to it: kept on the job, and the chat is told once each
            patch["provider_events"] = list(st["provider_events"])
            self.say_warnings(job_id, {**j, **patch}, provider_warnings(st["provider_events"]))
            j = self.get(job_id)
        if st["state"] not in TERMINAL:
            self._warn(job_id, {**j, **patch}, st, now)
        if st["state"] in TERMINAL:
            patch.update(state=st["state"], version=st.get("version"), time={"ended": _now()},
                         error=None if st["state"] == "succeeded" else (st.get("detail") or st["state"]))
            if st.get("cancelled"):
                patch["error"] = f"cancelled: {st['cancelled']}"
            if st.get("why"):  # someone stopped it early (it kept its adapter): say so, so nobody wonders who did
                patch["error" if st["state"] != "succeeded" else "detail"] = (
                    f"{st['why']}" + ("" if st["state"] != "succeeded" else f" · {st.get('detail') or ''}"))
            if st["state"] == "failed":
                patch["failure"] = classify(self.logs(job_id), patch.get("error"), job_kind=j.get("kind"))
            if j.get("smoke"):
                patch["smoke_result"] = smoke_result({**j, **patch}, st)
                if patch["smoke_result"].get("passed") and j.get("framework"):  # a researched framework proved
                    from opentrain.recipes.frameworks import specs

                    if j["framework"] in specs.names():
                        specs.passed_smoke(j["framework"], job_id, str(j.get("title") or ""))
        if st["state"] not in TERMINAL:
            self.store.update("job", job_id, patch)
            return False
        self._ending.add(job_id)
        self._owed.add(job_id)
        try:
            self.store.update("job", job_id, {**patch, "news": {"told": False}})
            self._backend_ended(job_id, j, patch, st)
        finally:  # whatever failed on the way, ``tell_owed`` tells the chat if this did not
            self._ending.discard(job_id)
        return True

    def _backend_ended(self, job_id: str, j: dict[str, Any], patch: dict[str, Any], st: dict[str, Any]) -> None:
        """What follows a backend job's recorded end: its pace is kept, its version noted, its chat told."""
        if j.get("kind") == "train":  # what this model's pace was, for the next quote
            try:
                from opentrain.recipes import measured

                measured.record({**j, **patch})
            except (OSError, ValueError, TypeError) as exc:
                log.warning("could not keep %s's measurement: %s", job_id, exc)
        stamp(self.project, job_id)
        v = st.get("version")
        if j.get("smoke"):  # a smoke run is a check, not a version to score
            self._tell_end(job_id, smoke_note(patch["smoke_result"]))
            return
        if v and j.get("dataset"):
            from opentrain.evals.registry import Registry

            try:
                Registry(self.project.state).update(
                    v, dataset=j["dataset"], **({"recipe_hash": j["recipe_hash"]} if j.get("recipe_hash") else {}))
            except Exception:  # noqa: BLE001 - the job's end is recorded and is told once: here
                log.exception("could not note what %s was trained on", v)
            note = (f"Checkpoint registered as {v} (not live), trained on dataset {j['dataset']}.")
        else:
            note = f"Checkpoint registered as {v} (not live)."
        self._tell_end(job_id, note if v else None)

    def _warn(self, job_id: str, j: dict[str, Any], status: dict[str, Any], now: float) -> None:
        """A running job going wrong without failing: once per kind, a ``job.warning`` event and a log line."""
        from opentrain.kernel.plan import spend_now

        self.say_warnings(job_id, j, warnings({**j, **spend_now(self.project, j)}, status, now))

    def say_warnings(self, job_id: str, j: dict[str, Any], found: list[dict[str, str]]) -> None:
        said = set(j.get("warned") or [])
        new = [w for w in found if w["kind"] not in said]
        for w in new:
            self.append_log(job_id, f"warning: {w['text']}", own=True)
            self.store.publish("job.warning", {"id": job_id, "session_id": j.get("session_id"),
                                               **{k: v for k, v in w.items() if k != "total_s"}})
        if new:
            told = [w["total_s"] for w in new if w["kind"].startswith("forecast_") and "total_s" in w]
            self.store.update("job", job_id, {"warned": sorted(said | {w["kind"] for w in new}),
                                              **({"forecast_said_s": told[-1]} if told else {})})
            try:
                tail = "\n".join(self.logs(job_id, 10))
            except (KeyError, OSError):
                tail = ""
            money = all(w["kind"].startswith(("over_estimate", "over_time", "plan_step_over")) for w in new)
            measured = all(w["kind"].startswith(MEASURED) for w in new)
            if all(w["kind"].startswith(PROVIDER) for w in new):  # what the provider did: said as it was seen
                self._tell(j, f"Run {job_id} ({j.get('kind')}: {j.get('title')}): "
                              + "; ".join(w["text"] for w in new) + "." + (f" Last log lines:\n{tail}" if tail else ""))
                return
            if all(w["kind"] == "remote_up" for w in new):  # the command is done; only what it left up bills
                self._tell(j, f"Run {job_id} ({j.get('kind')}: {j.get('title')}): "
                              + "; ".join(w["text"] for w in new) + ". What it left up bills until it is stopped "
                              "(job_stop); tell the person if you keep it up, and why.")
                return
            cost, started = j.get("cost_usd"), (j.get("time") or {}).get("started")
            from opentrain.kernel.job_facts import saved_line

            saved = "" if measured else saved_line(j, self.project.state)
            rate = (f" It has billed about ${cost / ((time.time() - started) / 60):.3f}/min so far."
                    if isinstance(cost, (int, float)) and cost > 0 and isinstance(started, (int, float))
                    and time.time() - started > 60 else "")
            acts = ("What to do is your call. A changed script reaches only a new run; job_stop ends this one, and what "
                    "it has not saved ends with it (keep=true keeps what a trainer has trained). ")
            advice = (rate.strip() + (" " if rate else "") + acts + "Tell the person what it has cost, what you did, and why."
                      if money else
                      "This is what the run measured, not an instruction: whether it is worth its time, and what to "
                      "change if not, is your call; tell the person what it means for their time and spend."
                      if measured else
                      "An image build or a weights download early on looks quiet too (`jobs logs` shows which). "
                      + acts + "Tell the person what you saw, what you did, and why.")
            lead = "is running: " if measured else "is still running but: "
            self._tell(j, f"Run {job_id} ({j.get('kind')}: {j.get('title')}) {lead}"
                          + "; ".join(w["text"] for w in new) + ". " + (saved + " " if saved else "") + advice
                          + (f" Last log lines:\n{tail}" if tail and not measured else ""))

    # ------------------------------------------------------------------ control

    def cancel(self, job_id: str, by: str = "the person", keep: bool = False, quiet: bool = False) -> dict[str, Any]:
        """Stop a job. ``by`` is who asked, so the job ends saying so (a person's cancel is not a failure).
        ``keep``: a training job is asked to end at its next step and keep its adapter (a version), for a run
        the person wants what it has trained so far. Otherwise, and on a second stop or a trainer that cannot
        be asked, it is cancelled outright and leaves no version. ``quiet``: a local job's end is not told to its
        chat, which would wake the agent the person just stopped."""
        j = self.get(job_id)
        if j["state"] in TERMINAL:
            return j
        if keep and j.get("stopping"):
            return j  # already ending at its next step: a second Stop changes nothing (Cancel cancels outright)
        if j.get("backend_job"):
            from opentrain.recipes.backends import get_backend

            if keep and j.get("run_id"):
                from opentrain.recipes.service import RunService

                try:
                    kept = RunService(self.project.state, "trainer", j["run_id"]).t_train_stop(j["backend_job"], by)
                except Exception:  # noqa: BLE001 - a job this run did not launch, or an offline trainer: cancel
                    kept = False
                if kept:  # kept on the job, not in detail (the trainer's own status overwrites that)
                    self.store.update("job", job_id, {"stopping": "at its next step, keeping the adapter",
                                                      "detail": "stopping at the next step, keeping the adapter"})
                    return self.get(job_id)
            get_backend(j["backend"], self.project.state).cancel(j["backend_job"])
            self.store.update("job", job_id, {"detail": "cancelling"})
        elif job_id in self.contexts:
            self.contexts[job_id].cancelled_by = by
            self.contexts[job_id].quiet = quiet
            self.contexts[job_id].cancel_event.set()
            self.store.update("job", job_id, {"detail": "cancelling"})
        return self.get(job_id)

    def _tell(self, j: dict[str, Any], text: str) -> None:
        """Tell the chat's agent ``text``: with the result of its next call, or, when no turn runs, by waking it (not
        an outside agent's chat: that one waits with job_wait)."""
        sid = j.get("session_id")
        session = self.store.get("session", sid) if sid else None
        if not session or (session.get("metadata") or {}).get("outside"):
            return
        try:
            from opentrain.ot import speak

            self.project.services["runner"].prompt(sid, speak(text), delivery="queue", synthetic=True, in_call=True,
                                                   about_job=j.get("id"))
        except Exception as exc:  # noqa: BLE001 - the warning is in the job's log either way
            log.warning("could not tell session %s: %s", sid, exc)

    def report(self, job_id: str, text: str) -> None:
        """Wake the chat with news from a job that is still running (a ladder's rung that ended)."""
        self._notify(job_id, text)

    # A chat sleeps until its job's end is told to it, so that news is a debt kept on the job itself: recorded with
    # the end (``news.told`` false), cleared only once the chat has it. Whatever goes wrong in between (a bug in the
    # wording, a store error, a crash, a restart), ``tell_owed`` finds the debt and pays it.

    def told(self, job_id: str) -> None:
        """The chat has this job's end."""
        self.store.update("job", job_id, {"news": {"told": True}})
        self._owed.discard(job_id)

    def _tell_end(self, job_id: str, summary: str | None) -> None:
        """Tell the chat its job ended, once. Never raises: what could not be told stays owed."""
        try:
            if summary:
                self.store.update("job", job_id, {"news": {"summary": summary}})
            with self._telling:
                if (self.get(job_id).get("news") or {}).get("told") is False and self._notify(job_id, summary):
                    self.told(job_id)
        except Exception:  # noqa: BLE001 - tried again by ``tell_owed``
            log.exception("could not tell job %s's chat that it ended; trying again", job_id)

    def tell_owed(self) -> list[str]:
        """Tell every chat still waiting for the end of a job. Returns the jobs told."""
        done = []
        for job_id in [i for i in list(self._owed) if i not in self._ending]:
            j = self.store.get("job", job_id)
            if j is None:
                self._owed.discard(job_id)
                continue
            self._tell_end(job_id, (j.get("news") or {}).get("summary"))
            if job_id not in self._owed:
                done.append(job_id)
        return done

    def _notify(self, job_id: str, summary: str | None) -> bool:
        """Give the chat a job's news. False when it could not be handed over (worth another try)."""
        j = self.get(job_id)
        sid = j.get("session_id")
        if not sid or self.store.get("session", sid) is None:
            return True  # nobody to tell
        under = self.store.get("job", j["under"]) if j.get("under") else None
        if under and under.get("state") not in TERMINAL:
            return True  # a ladder's rung: the ladder reports it with the others, once per rung
        # that it ended is the news; every other part is a help, and one that cannot be written is left out
        lines = [f"Run {job_id} ({j.get('kind')}: {j.get('title')}) {j['state']}."]
        for part in (self._error_lines, self._measured_lines, lambda _: [summary] if summary else [],
                     self.left_lines, self._weights_lines, self._run_lines, self._spent_lines, self._cost_lines, self._graph_lines):
            try:
                lines += part(j)
            except Exception:  # noqa: BLE001
                log.exception("part of job %s's news could not be written", job_id)
                lines.append(f"(Part of this report could not be written; `jobs` shows run {job_id} in full.)")
        if (self.store.get("session", sid).get("metadata") or {}).get("outside"):
            # an outside agent (opentrain mcp) waits with job_wait; record the result, wake no model
            msg = self.store.create("message", {"session_id": sid, "role": "synthetic", "time": {"created": time.time()}})
            self.store.create("part", {"session_id": sid, "message_id": msg["id"], "type": "text",
                                       "text": "\n".join(lines), "time": {"created": time.time()}})
            return True
        try:
            from opentrain.ot import speak

            self.project.services["runner"].prompt(sid, speak("\n".join(lines)), delivery="queue", synthetic=True,
                                                   job_news=True, in_call=True)
        except Exception as exc:  # noqa: BLE001 - the job result is recorded either way
            log.warning("could not notify session %s: %s", sid, exc)
            return False
        return True

    def _error_lines(self, j: dict[str, Any]) -> list[str]:
        """What happened and what to do first; the log lines an error carries come after."""
        head, _, rest = (j.get("error") or "").partition("\n")
        lines = [f"Error: {head}"] if head and j["state"] != "succeeded" else []
        if j["state"] == "failed":
            if n := failure_note(j.get("failure"), head):
                lines.append(n)
            lines += self._wall_notes(j)
        if rest.strip() and j["state"] != "succeeded":
            lines.append(rest)
        return lines

    @staticmethod
    def _measured_lines(j: dict[str, Any]) -> list[str]:
        from opentrain.kernel.experiments import outcome

        measured = outcome(j)
        if not measured:
            return []
        if not measured["graded"]:
            return [f"Measured outcome: nothing was graded ({measured['ungraded']} ungraded): nothing about the "
                    "model was measured."]
        return [f"Measured outcome: {measured['passed']}/{measured['graded']} graded attempts passed; "
                f"{measured['ungraded']} ungraded. Only graded attempts say how the model did, not the run's state."]

    @staticmethod
    def left_lines(j: dict[str, Any]) -> list[str]:
        """What a job that did not succeed wrote and left on its volume, where its error does not say it already (a
        cancel, a timeout)."""
        if j["state"] == "succeeded":
            return []
        from opentrain.kernel.job_facts import wrote_line
        from opentrain.kernel.managed_job import left_line

        said, w = j.get("error") or "", j.get("wrote") or {}
        lines = (left_line(j.get("left_on_volume")), wrote_line(w) if w.get("files") is not None else "")
        return [x for x in lines if x and x not in said]

    def _weights_lines(self, j: dict[str, Any]) -> list[str]:
        where = weights_line(self.project.state, j.get("result"), j.get("version")) if j["state"] == "succeeded" else None
        return [where] if where else []

    def _run_lines(self, j: dict[str, Any]) -> list[str]:
        return [x] if (x := unrecorded(j)) else []

    def _spent_lines(self, j: dict[str, Any]) -> list[str]:
        if not j.get("cost_usd"):
            return []
        from opentrain.kernel import cost

        rec = cost.record(j)
        kind = cost.booked(rec)[1]
        said = [f"Cost: ${j['cost_usd']:.2f}" + (f" ({kind}: {cost.how(rec, kind)})" if j.get("cost") else "")]
        from opentrain.kernel.plan import spend_now

        step = spend_now(self.project, j)  # {} for a job alone in its step
        est, total = step.get("plan_estimate_usd"), float(j["cost_usd"]) + float(step.get("plan_prior_usd") or 0)
        if est and total > est:
            said.append(f"Its plan step has now cost ${total:.2f} over {step['plan_runs']} runs, more than the ${est:.2f} "
                        "the person approved for it: tell them.")
        return said

    def _graph_lines(self, j: dict[str, Any]) -> list[str]:
        graphs = self._graphs(j) if j["state"] in TERMINAL else None
        return [graphs] if graphs else []

    def _graphs(self, j: dict[str, Any]) -> str | None:
        """An ended job's graphs for the agent to look at, and how the next run can be drawn with this one."""
        try:
            from opentrain.kernel.views import look

            text = look(self.project, j, "Its graphs at the end:")
        except Exception:  # noqa: BLE001 - the job's news goes out either way
            log.warning("could not draw the graphs of %s", j.get("id"), exc_info=True)
            return None
        if text and j["state"] != "succeeded":
            text += f" In a rerun's view, jobs: [\"{j['id']}\"] draws these rows with the new ones."
        return text

    def _cost_lines(self, j: dict[str, Any]) -> list[str]:
        """What the work measured to cost and what is left buys (``costs.job_lines``), at most once among the job
        news queued for the chat's next turn. Information only."""
        try:
            from opentrain.kernel import costs

            queued = [i.get("text") or "" for i in self.store.find("inbox", session_id=j.get("session_id"))
                      if i.get("status") == "pending"]
            return costs.job_lines(self.project, j, queued)
        except Exception:  # noqa: BLE001 - the job's news goes out either way
            log.warning("could not read measured costs for %s", j.get("id"), exc_info=True)
            return []

    def _wall_notes(self, j: dict[str, Any]) -> list[str]:
        """For a failed job: the other routes this machine has when it failed on a missing key, tool or dependency
        (``walls.hint``), and a note to change approach when it is the ``walls.STREAK``th failure of the same kind
        in a row in this chat, recorded on the job (``streak``). Advice only: nothing is refused for it."""
        from opentrain.kernel import walls

        out = []
        try:
            # the error's first line and the line the failure was classified by: not the whole log tail, where a
            # warning that names a package or a key is no wall
            text = "\n".join([(j.get("error") or "").partition("\n")[0], (j.get("failure") or {}).get("evidence") or ""])
            if h := walls.hint(text):
                out.append(h)
            n = walls.job_streak(self.store.find("job"), j)
            if n >= walls.STREAK:
                sig = walls.job_signature(j)
                self.store.update("job", j["id"], {"streak": {"kind": sig, "n": n}})
                if n % walls.STREAK == 0:
                    out.append(walls.STREAK_NOTE.format(n=n, kind=walls.say(sig)))
        except Exception:  # noqa: BLE001 - the job's news goes out either way
            log.warning("could not read the failure streak for %s", j.get("id"), exc_info=True)
        return out

    def close(self) -> None:
        """The server is going away. Shutdown is a detach, never a cancel: every running job's follower stops
        following and leaves its work running (on a provider, or as a local process writing to its own file), noted
        with ``detached_at``; the next server follows it again. Only an explicit stop (the person, the agent, a
        timeout) runs a job's stop. In-process work ends with the process, as on a crash, and the next server says
        so."""
        self._closed = True
        for t in self.pollers.values():
            t.cancel()
        now = _now()
        for job_id, ctx in list(self.contexts.items()):
            ctx.detach_event.set()
            try:
                self.store.update("job", job_id, {"detached_at": now})
            except Exception:  # noqa: BLE001 - a closing store loses only the note
                log.debug("could not note the detach of %s", job_id, exc_info=True)


def provider_warnings(events: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """One warning per event the provider reported on a job (``provider_events``), each said once."""
    out = []
    for i, e in enumerate(events or []):
        text = str(e.get("text") or e.get("line") or e.get("kind") or "").strip()
        if text:
            out.append({"kind": f"{PROVIDER}{i}", "text": f"the provider reported: {text}"})
    return out


def with_release(project: Any, j: dict[str, Any]) -> dict[str, Any]:
    """Read the latest recorded GPU status without modifying the job or contacting a provider."""
    if not j or not j.get("backend_job"):
        return j
    try:
        from opentrain.recipes.backends import JobStore

        rel = JobStore(project.state).load(j["backend_job"]).get("release")
    except (KeyError, OSError, ValueError):
        return j
    if not isinstance(rel, dict) or rel == j.get("release"):
        return j
    return {**j, "release": rel}


def _under() -> dict[str, Any]:
    u = UNDER.get()
    return {"under": u} if u else {}


def hidden(lines: list[str]) -> list[str]:
    """Log lines without credentials: a command's output may echo a key from its environment, and the log goes to
    the agent's model, the app and anyone who can call the API."""
    if not lines:
        return lines
    from opentrain.kernel.tools.general import hide_secrets

    return hide_secrets("\n".join(lines)).split("\n")


def _tail(path: Any, n: int) -> list[str]:
    """The last ``n`` lines of a log, read from its end: a long training log is not read whole each time."""
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        start = max(0, size - max(1 << 16, n * 1024))
        f.seek(start)
        lines = f.read().decode(errors="replace").splitlines()
    return (lines[1:] if start else lines)[-n:]


def _jsonable(x: Any) -> Any:
    import json

    try:
        json.dumps(x, default=str)
        return json.loads(json.dumps(x, default=str))
    except (TypeError, ValueError):
        return str(x)


def weights_line(state: Any, result: Any, version: str | None = None) -> str | None:
    """Where a trained version's weights are, so it can be shipped: a finished run that says only "succeeded"
    left agents on 2026-12-08 searching Modal volumes by hand."""
    version = version or (result.get("version") if isinstance(result, dict) else None)
    if not version:
        return None
    from opentrain.evals.registry import Registry

    try:
        v = Registry(state).get(version)
    except Exception:  # noqa: BLE001 - a missing record only loses this line
        return None
    return (f"Weights: version {v.version} ({v.backend}, base {v.base_model}) at {v.checkpoint}. Score it with "
            "`eval dataset`, ship it through `ship promote`, or download its LoRA adapter with `ship export` "
            f"(version {v.version}; push_to a Hugging Face repo to upload it).")

