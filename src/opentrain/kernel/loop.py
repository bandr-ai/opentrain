"""The engine: the agent loop that runs a session.

A prompt is an inbox item. ``steer`` items (the default) are delivered at the next step boundary,
so the user can redirect a turn while it runs; ``queue`` items wait until the turn ends, except job
news (``in_call``), which comes with the result of the next call that ends. One drain
task per busy session; prompts arriving while it runs only add to the inbox. What the person writes while a
tool call runs reaches the agent at once, as that call's answer, and the call goes on (``_leave_running``).

A turn is steps until the model stops calling tools:

1. Deliver pending steering input as user messages.
2. Build the request: the agent's system prompt, the history (from the last compaction on),
   the tools the agent may see. Compact first when the history nears the model's window.
3. Stream the model. Text and reasoning are parts updated live (ephemeral deltas, then one
   durable update); every tool call becomes a tool part, run concurrently, each checked by the
   permission service before it executes.
4. Record usage and cost on the message and the session (the agent's own model is not on the spend
   ledger, kernel/spend.py).
5. Stop on no tool calls, an error, an interrupt, or the agent's step limit (the last step gets
   no tools, so the model must answer).

A turn that started without the person and changed nothing counts toward the no-progress limit
(kernel/idle.py); a run of them makes the chat wait for the person.

Agent providers (Claude Code) run their own loop instead; their tool calls come back through
``external_tool_call`` and land in the same message as parts, so clients cannot tell the
difference.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

from opentrain.kernel import idle as idle_limit
from opentrain.kernel import llm, procs
from opentrain.kernel.context import system_prompt
from opentrain.kernel.loop_guard import LoopGuard
from opentrain.kernel.tool import ToolContext, ToolError, ToolResult, clip, run
from opentrain.kernel.turn_state import pin, turn_state
from opentrain.ot import speak

if TYPE_CHECKING:
    from opentrain.kernel.project import Project

log = logging.getLogger("opentrain.runner")

MAX_RETRIES = 4
SUMMARY_TRIES = 2  # a compaction's summary call is tried again once before a summary is written without it
SUMMARY_TOKENS = 16_000  # room for the summary and whatever thinking the model still does before it
DIGEST_CHARS = 60_000  # a summary written from the transcript keeps about this much of it
DIGEST_LINE = 600  # and cuts each message, call and result to this many characters
COMPACT_AT = 0.75  # of the model's context window
COMPACT_TOKENS = 150_000  # and never later than this: a 1M window re-sent whole on every call costs more than it helps
KEEP_RECENT = 6  # messages kept verbatim after a compaction
MAX_STEPS_NOTE = ("You have reached the step limit for this turn. Do not call tools. Summarise what you did, "
                  "what is left, and what the user should decide next.")


class PermissionRejected(ToolError):
    pass


def _compact_limit(model: llm.Model) -> float:
    return min(model.context * COMPACT_AT, COMPACT_TOKENS)


@dataclass
class Turn:
    session_id: str
    message_id: str | None = None
    text_part: str | None = None
    text: str = ""
    reasoning_part: str | None = None
    reasoning: str = ""
    guard: LoopGuard = field(default_factory=LoopGuard)  # keeps the turn from going round in circles
    nudges: int = 0  # reminders given this turn to carry on with an approved plan
    nudge_part: str | None = None  # the newest reminder's part: a reply to it with no tool call ends the nudging
    idle: int = 0  # a timed autonomous run: reminders in a row answered in words only, or with `plan end`
    mark: tuple | None = None  # the chat's progress (``_progress_mark``) at the last reminder of a timed run
    stale: int = 0  # reminders in a row since that changed
    too_long: bool = False  # compaction could not bring the history under the limit this turn
    process: Any = None  # an agent provider's subprocess, in a session of its own
    process_record: Any = None  # its record (``procs``)
    saves: bool = False  # told to end (SIGTERM), its CLI first saves the turn to its session
    replaced: bool = False  # only its reply is cut: what its CLI started in the background goes on
    calls: set = field(default_factory=set)  # OpenTrain's tool calls, still running
    changing: dict = field(default_factory=dict)  # those of them the calls written later wait for (task -> None)
    held: set = field(default_factory=set)  # part ids of the calls that wait for one of those, and have not run
    own_calls: set = field(default_factory=set)  # ids of the calls to an agent provider's own shell, still running
    handed: list = field(default_factory=list)  # (message id, text) of what the person wrote, told with a call's result
    job_news: bool = False  # news of a job reached the agent during it, with a call's result
    withdrawn: set = field(default_factory=set)  # those cancelled because the turn ended
    interjected: Any = None  # an asyncio.Event set when the person writes while a tool call runs
    walls: set = field(default_factory=set)  # kinds of wall (``walls.wall``) whose routes this turn was given


# outside agents get no system reminders: tell them to check instead of waiting for one
REPEAT_WINDOW = 120.0
"""Seconds a finished call to a costly operation is remembered, so the same call again returns its result."""
INTERRUPTED_KEPT = 24 * 3600.0
"""How long a call a restart or shutdown cut off is remembered, until the call is made again and told so: a resumed
chat may re-issue it long after the restart, and the notice is given once, so keeping it costs nothing."""

RESTARTED_CALL = ("This same call was in progress when the server restarted, so it may have started work. Check `jobs` "
                  "(and `gpus`) before calling it again; nothing ran now.")
RESTARTED_SAME = ("A call with this operation and these arguments was in progress when the server restarted ({ago} s "
                  "ago, made {made} s ago), so it may have started work; nothing ran now. Check `jobs` (and `gpus`) "
                  "and its results before running it again: sent again, it runs.")


class Repeats:
    """Calls from an agent provider (through the MCP bridge) to operations that start work, spend or delete
    (``opentrain.ot.COSTLY``) run once. Claude Code repeats a call marked read-only that was in flight when its MCP
    connection dropped, and every OpenTrain tool is marked read-only for its own CLI sessions (kernel/bridge.py), so
    a training launch or a subagent could otherwise start twice. A call is the CLI's own call id when it sends one
    (Claude Code ``claudecode/toolUseId``, Codex ``itemId``); otherwise the chat, the operation and its arguments.
    The same call while the first runs waits for it; after it, within ``REPEAT_WINDOW``, gets its result. A call
    that failed is forgotten when it ends, so it can be tried again. Only calls through the bridge are checked: a
    call from the ``ot`` CLI, the app or a test is never replayed, and the same arguments again there are a new call
    (a second eval after the dataset changed).

    Calls are kept in the project store (``repeat`` rows: when made and ended, and the result), so a call replayed
    on reconnect after a server restart does not run twice either. One still in flight when the server stopped is
    marked interrupted on startup, and the same call again is told so instead of run; so is one the server's
    shutdown cut off once its tool had begun (``stopping``, ``begin``), rather than being forgotten as failed. A
    resumed CLI session re-issues such a call under a new id: the first call with its operation and arguments
    (``same``) is told it was interrupted, and a call after that runs."""

    def __init__(self, store: Any, window: float = REPEAT_WINDOW,
                 stopping: Callable[[], bool] = lambda: False) -> None:
        self.store, self.window, self.stopping = store, window, stopping
        self.running: dict[str, tuple[float, asyncio.Future]] = {}  # made, result
        self.begun: set[str] = set()  # calls whose tool has started running
        for row in store.find("repeat"):
            if row.get("ended") is None:  # the server stopped while it ran: the window starts now
                store.update("repeat", row["id"], {"ended": _now(), "interrupted": True})

    @staticmethod
    def key(sid: str, name: str, args: dict[str, Any], call_id: str | None) -> str | None:
        """``call_id``: the CLI's id for the call, "" for a bridge call without one, None for a call not made
        through the bridge (never held back)."""
        from opentrain.ot import COSTLY

        if call_id is None or name not in COSTLY:
            return None
        parts = [sid, "id", call_id] if call_id else [sid, name, json.dumps(args, sort_keys=True, default=str)]
        return "repeat_" + hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]

    async def once(self, key: str | None, call: Any, same: str | None = None) -> ToolResult:
        """``same``: the key of the call's chat, operation and arguments without its id."""
        if key is None:
            return await call()
        now = _now()
        for row in self.store.find("repeat"):
            keep = INTERRUPTED_KEPT if row.get("interrupted") and not row.get("told") else self.window
            if row.get("ended") is not None and now - row["ended"] > keep:
                self.store.delete("repeat", row["id"])
        if key in self.running:
            made, fut = self.running[key]
            first = await asyncio.shield(fut)
            return self._again(now - made, first.output, first.title, first.metadata)
        if row := self.store.get("repeat", key):
            if not row.get("interrupted"):
                return self._again(now - row["made"], row["output"], row.get("title"), row.get("metadata") or {})
            if not row.get("told"):  # said once; the same call after that runs
                self.store.update("repeat", key, {"told": True})
                return ToolResult(RESTARTED_CALL, title="not run again", metadata={"error": True})
            self.store.delete("repeat", key)
        if same and (cut := next((r for r in self.store.find("repeat")
                                  if r.get("same") == same and r.get("interrupted") and not r.get("told")), None)):
            self.store.update("repeat", cut["id"], {"told": True})
            return ToolResult(RESTARTED_SAME.format(ago=round(now - cut["ended"]), made=round(now - cut["made"])),
                              title="not run again", metadata={"error": True})
        fut = asyncio.get_running_loop().create_future()
        self.running[key] = (now, fut)
        self.store.create("repeat", {"id": key, "made": now, "same": same})
        try:
            res = await call()
        except BaseException as exc:
            self._forget(key)
            fut.set_result(ToolResult(f"The same call made a moment ago ended without a result ({type(exc).__name__}"
                                      f"{': ' + str(exc) if str(exc) else ''}); check what it started before "
                                      "calling again.", metadata={"error": True}))
            raise
        fut.set_result(res)  # first: a call waiting on this one never hangs on the store below
        if not res.metadata.get("left_running"):  # else it ends later (``Runner._left_ended``)
            self.end(key, res)
        return res

    def end(self, key: str | None, res: ToolResult | None) -> None:
        """The call ended, with ``res`` (None: it was stopped)."""
        if key is None:
            return
        if res is None or res.metadata.get("error"):
            self._forget(key)
        else:
            self.running.pop(key, None)
            self.begun.discard(key)
            self.store.update("repeat", key, {"ended": _now(), "output": res.output, "title": res.title,
                                              "metadata": res.metadata})

    def begin(self, key: str | None) -> None:
        """The call's tool starts running: from here a shutdown may have cut off work it started."""
        if key is not None:
            self.begun.add(key)

    def _forget(self, key: str) -> None:
        self.running.pop(key, None)
        if not (key in self.begun and self.stopping()):  # else left unfinished: startup marks it interrupted
            self.store.delete("repeat", key)
        self.begun.discard(key)

    @staticmethod
    def _again(ago: float, output: str, title: str | None, metadata: dict[str, Any]) -> ToolResult:
        return ToolResult(f"Same call as one made {round(ago)} s ago; returning its result, nothing ran twice.\n\n"
                          f"{output}", title=title, metadata={k: v for k, v in metadata.items() if k != "news"})


OUTSIDE_WAIT = re.compile(r"(?i)you will get a system reminder[^.]*\.")


def _now() -> float:
    return time.time()


def _recorded_scores(project: Any, sid: str) -> dict[str, Any] | None:
    """The report card's scores, from the eval record rather than the report's prose (``evals.frozen.report``)."""
    try:
        from opentrain import scope
        from opentrain.evals.frozen import report, report_line

        with scope.chat(project, sid):
            return {**report(project.state, sid), "line": report_line(project.state, sid)}
    except Exception:  # noqa: BLE001 - the card shows without them
        log.exception("recorded scores for %s", sid)
        return None


CLI_SAVES_S = 2.0
"""Seconds a CLI told to end has to save its session before it is killed (Claude Code takes 0.01)."""

LATE_S = 60
"""A reminder handed over this long after it was written carries the time it was written."""


def handed_over(item: dict[str, Any], now: float) -> str:
    """An inbox item's text as handed to the agent: a reminder OpenTrain wrote earlier (queued behind a turn, or
    before a restart) says when it was written, so what it reports is read as of then."""
    made = (item.get("time") or {}).get("created")
    if not item.get("synthetic") or not isinstance(made, (int, float)) or now - made < LATE_S:
        return item["text"]
    at = time.strftime("%H:%M:%S", time.localtime(made))
    return f"[written at {at}, {(now - made) / 60:.0f} min before it was handed over] {item['text']}"


class Runner:
    def __init__(self, project: Project, loop: asyncio.AbstractEventLoop | None = None):
        self.project = project
        self.store = project.store
        self.loop = loop
        self.tasks: dict[str, asyncio.Task] = {}
        self.turns: dict[str, Turn] = {}
        self.heard: dict[str, list[tuple[str, str | None]]] = {}  # written during a turn, not yet handed over
        self.left: dict[str, dict[asyncio.Task, dict[str, Any]]] = {}  # calls the person wrote over, still running: their parts
        self.ending: dict[str, asyncio.Task] = {}  # stopped calls whose thread still runs, by part: they end with its result
        self.woken: dict[str, asyncio.Event] = {}  # chats that wait only for such a call: set when something else comes
        self.stops: dict[str, asyncio.Lock] = {}  # by chat: held while its turn is being ended
        self.repeats = Repeats(self.store, stopping=self._server_stopping)
        cut = self._settle_crashed()
        self.resumed: Any = None  # the restart's leftovers being taken up (a concurrent future)
        if self.loop is not None:  # once the server runs (its jobs service too), take up what the restart left,
            # off the event loop: it reads every plan, page and inbox item
            self.resumed = asyncio.run_coroutine_threadsafe(asyncio.to_thread(self._resume, cut), self.loop)
            # the watch wakes quiet timed runs, so it starts once a chat the restart cut has been told of it
            self.watching = asyncio.run_coroutine_threadsafe(self._watch_deadlines(), self.loop)

    # ------------------------------------------------------------------ admission

    def restarted(self, sid: str) -> str:
        """The restart reminder for chat ``sid``, from what this start found and did (``Jobs.restart_report``):
        which of its jobs are followed again, which processes were stopped, which jobs ended with the old server.
        Never a fixed claim about what happened."""
        for _ in range(100):  # the jobs service starts right after this one, and makes the report as it starts
            if "jobs" in self.project.services:
                break
            time.sleep(0.1)
        rep = getattr(self.project.services.get("jobs"), "restart_report", None) or {}
        mine = {j["id"] for j in self.store.find("job", session_id=sid)} | {sid}  # its jobs, and its shell calls

        def named(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
            return [r for r in rows if r.get(key) in mine]

        jobs = self.project.services.get("jobs")
        for r in named(rep.get("failed") or [], "job"):  # said here, so not told a second time
            if hasattr(jobs, "told"):
                jobs.told(r["job"])
        said = []
        if f := named(rep.get("followed") or [], "job"):
            said.append("followed again: " + "; ".join(f"run {r['job']} ({r.get('title')}): {r['how']}" for r in f)
                        + " (`jobs` shows when each was last seen and by what)")
        if st := [r for r in rep.get("stopped") or [] if r.get("owner") in mine or not r.get("owner")]:
            said.append("stopped, as no run here follows them: " + "; ".join(
                f"process {r['pid']} ({str(r.get('what') or '')[:80]}, {round(r.get('ran_s') or 0) // 60} min "
                f"after it started)" + ("" if r.get("stopped", True) else ", which did not stop") for r in st))
        if fl := named(rep.get("failed") or [], "job"):
            said.append("ended with the old server: " + "; ".join(f"run {r['job']} ({r.get('title')}): {r['why']}"
                                                                  for r in fl))
        found = ("What this start found: " + ". ".join(said) + ".") if said else \
            "This start found no run or process of this chat still to follow or stop."
        return ("The OpenTrain server restarted during your last turn; tool calls that were running then ended with "
                f"\"the server restarted\". {found}")

    def _settle_crashed(self) -> list[str]:
        """Parts and messages left running by a process that died are closed as interrupted, and an agent still
        waiting for the result of a call left running reads what became of it. Returns the sessions whose turn the
        restart cut."""
        for p in self.store.find("part"):
            if p.get("type") != "tool":
                continue
            tool = p.get("tool", {})
            if tool.get("state") in ("pending", "running"):
                self.store.update("part", p["id"], {"tool": {"state": "error", "error": "the server restarted"}})
            if tool.get("awaited"):
                self._tell(p["session_id"], self._ended(tool["name"], tool.get("output") or "")
                           if tool.get("state") == "completed" else
                           f"The server restarted while the {tool['name']} call left running when the person wrote "
                           "still ran. No result will come from it, and it may have been cut midway or have finished: "
                           "check what it did before making it again.")
                self._heard_of(p)
        cut = []
        for sid in {i.get("session_id") for i in self.store.find("inbox") if i.get("unread")}:
            self._untold(sid)  # ``_resume`` wakes the chat for it
        for s in self.store.find("session"):
            meta = s.get("metadata") or {}
            if s.get("status") not in (None, "idle") or meta.get("cut_by_restart"):
                self.store.update("session", s["id"], {"status": "idle", "metadata": {"cut_by_restart": False}})
                cut.append(s["id"])
        return cut

    def _resume(self, cut: list[str]) -> None:
        """After a restart, nothing queued is stranded: a chat with inbox items still pending (a job's result, a
        message written as it went down) is woken to take them, and a chat whose turn the restart cut is told so
        and woken when its work goes on without the person (autonomous mode, or an approved plan with steps
        left), so an unattended run does not silently stop."""
        from opentrain.app import artifacts
        from opentrain.kernel import autonomy

        for s in self.store.find("session"):
            try:
                self._resume_end(s, s["id"] in cut)
            except Exception:  # noqa: BLE001 - one chat's record never keeps the others from being taken up
                log.exception("end of the timed run in %s", s["id"])
        pages: list[dict[str, Any]] | None = None
        for sid in cut:
            try:
                if pages is None:
                    pages = artifacts.list_all(self.project.state)
                go_on = autonomy.is_on(self.project, sid) or self._plan_unfinished(sid, after_failure=True,
                                                                                   pages=pages)
            except Exception:  # noqa: BLE001 - resuming is a help, never a reason the server cannot start
                go_on = False
            if go_on and not self._pending(sid):
                self.store.create("inbox", {"session_id": sid, "text": self.restarted(sid), "delivery": "queue",
                                            "status": "pending", "synthetic": True, "files": [],
                                            "time": {"created": _now()}})
        woken = {i["session_id"] for i in self.store.find("inbox") if i.get("status") == "pending" and i.get("session_id")}
        for sid in woken:
            try:
                self.project.session(sid)
            except KeyError:
                continue
            self.wake(sid)

    def _resume_end(self, s: dict[str, Any], cut: bool) -> None:
        """A timed run the restart caught at its end: half stopped, it is stopped again by the watch; its final report
        never written, it is asked for again. First of the restart's messages, so that none takes the report's place."""
        from opentrain.kernel import autonomy

        sid, meta = s["id"], s.get("metadata") or {}
        if meta.get("autonomous") and meta.get("auto_cut"):
            self.store.update("session", sid, {"metadata": {"auto_cut": None, "auto_reporting": None}})
            return
        if not meta.get("auto_reporting"):
            return
        pending = self._pending(sid)
        asked = [i for i in self.store.find("inbox", session_id=sid)
                 if str(i.get("text") or "").startswith(autonomy.REPORT.split("{")[0])
                 and i["time"]["created"] >= float(meta.get("auto_until") or 0)]
        if meta.get("auto_report_tries") and not cut and not pending:
            return  # its engine failed: the watch asks again after the pause
        if any(not i.get("synthetic") for i in pending) or (asked and not cut and not pending):
            # the person wrote (their message runs with its tools), or the mark is left over from a report's turn
            # that ended before this restart
            self.store.update("session", sid, {"metadata": {"auto_reporting": None, "auto_report_tries": None}})
            return
        self.store.update("session", sid, {"metadata": {"idle_turns": 0}})
        if not any(i in asked or i["text"] == autonomy.REPORT_AGAIN for i in pending):
            self.store.create("inbox", {"session_id": sid, "text": autonomy.REPORT_AGAIN, "delivery": "queue",
                                        "status": "pending", "synthetic": True, "hidden": True, "files": [],
                                        "time": {"created": _now()}})

    def prompt(self, sid: str, text: str, *, delivery: str = "steer", agent: str | None = None,
               model: str | None = None, synthetic: bool = False, files: list[str] | None = None,
               hidden: bool = False, said: str | None = None, approved: list[str] | None = None,
               job_news: bool = False, in_call: bool = False, about_job: str | None = None,
               by_agent: bool = False) -> dict[str, Any]:
        """``said``: what of ``text`` the person typed, when not all of it (a decision's pick and note, a command line; ""
        for a button's own words), kept on the message: only what they typed is ever quoted as theirs. ``approved``:
        the plan steps the person approved with this message, kept on it the same way. ``job_news``: a job ended
        (or a ladder's rung did): its turn always runs, past the no-progress limit. ``in_call``: news a busy agent
        should have now: it comes with the result of its next call to end (``_news``), else as its own turn.
        ``about_job``: how that running job stands: dropped if the job is over before it is read. ``by_agent``: the
        task an agent gives its subagent, which is not the person writing."""
        self.project.session(sid)
        if delivery not in ("steer", "queue"):
            raise ValueError("delivery must be steer or queue")
        patch = {k: v for k, v in {"agent": agent, "model": model}.items() if v}
        meta = self.project.session(sid).get("metadata") or {}
        if not synthetic and meta.get("auto_report_tries") and not self.busy(sid):
            # the report waits for its engine: their message comes first, with its tools
            patch["metadata"] = {"auto_reporting": None, "auto_report_tries": None}
        if patch:
            self.store.update("session", sid, patch)
        item = self.store.create("inbox", {"session_id": sid, "text": text, "delivery": delivery, "status": "pending",
                                           "synthetic": synthetic, "files": files or [], "time": {"created": _now()},
                                           **({"said": said} if said is not None else {}),
                                           **({"approved": approved} if approved else {}),
                                           **({"hidden": True} if hidden and synthetic else {}),
                                           **({"job_news": True} if job_news else {}),
                                           **({"in_call": True} if in_call else {}),
                                           **({"about_job": about_job} if about_job else {})})
        if not synthetic and not by_agent:  # after it is in the inbox: a `plan end` running now finds it, or is undone
            self.person_wrote(sid)
        if not synthetic and delivery == "steer" and self._waiting_on_person(sid):
            # The turn is blocked on a proposal, question or permission, so a steering message would
            # sit in the inbox until someone clicks. The message is the answer: show it now and hand
            # it to what is waiting, so the agent replies to it in this turn.
            self._deliver([item], answered=True)
            self._call_on_loop(self._answer_waiting, sid, text)
            return self.store.get("inbox", item["id"]) or item
        turn = self.turns.get(sid)
        if not synthetic and delivery == "steer" and turn is not None and (turn.process is not None or turn.calls):
            # A tool call runs, or an agent provider's CLI, whose process only takes new input when the turn ends,
            # maybe many minutes away. The message shows in the chat now and reaches the agent as the result of the
            # call that runs (it goes on, ``_leave_running``) or of its next one; if the turn ends first, the next
            # turn takes it.
            self._deliver([item], keep=True)
            if turn.interjected is not None:
                self._call_on_loop(turn.interjected.set)
            return self.store.get("inbox", item["id"]) or item
        self.wake(sid)
        return item

    def person_wrote(self, sid: str) -> None:
        """The person wrote in this chat or a subagent's of it: a run they stopped goes on, and so does one with a time
        limit whose goal was met."""
        from opentrain.kernel import worklist
        from opentrain.kernel.plan import root_session

        root = root_session(self.project, sid)
        meta = self.project.session(root).get("metadata") or {}
        if meta.get("auto_held") or meta.get("auto_rests"):
            self.store.update("session", root, {"metadata": {"auto_held": None, "auto_rests": None}})
        if self._timed_root(root) and self._run_ended(root):
            worklist.reopen(self.project, root)

    def unread(self, sid: str, part_id: str) -> bool:
        """Whether the person wrote something the agent had not read when it made the call ``part_id``: it waits in the
        run's chat, or came while the call ran."""
        from opentrain.kernel.plan import root_session

        root = root_session(self.project, sid)
        # the inbox first: a message goes from there to ``heard``
        return (any(not i.get("synthetic") for i in self._pending(root)) or bool(self.heard.get(root))
                or any(p["id"] == part_id for p in list(self.left.get(sid, {}).values())))

    PLAN_NUDGES = 2  # reminders per turn to carry on with an approved plan
    PLAN_NUDGE = ("The plan was approved and has steps left, and nothing of this chat is running.")

    DATA_NUDGE = ("You read `data/explain`, and this chat has no page that shows the data. If they asked what the data as a "
                  "whole is, make that page now (`artifact make`, `tab` data) and answer with one line. If they asked "
                  "something narrower, which you answered, reply with nothing more than \"Done.\"")

    def _data_unshown(self, sid: str) -> bool:
        """The agent read the playbook for explaining data, yet no page shows any: Live has nothing to put up, and only
        the agent can say what the data means. Asked once a chat, whatever it answers."""
        if (self.project.session(sid).get("metadata") or {}).get("data_page_asked"):
            return False
        read = any(p.get("type") == "tool" and (t := p.get("tool") or {}).get("name") == "skill"
                   and t.get("state") == "completed" and (t.get("input") or {}).get("name") == "data/explain"
                   for p in self.store.find("part", session_id=sid, newest_first=True, limit=400))
        if not read:
            return False
        from opentrain.app import artifacts

        return not any(a.get("session_id") == sid and a.get("tab") == "data" for a in artifacts.list_all(self.project.state))

    AUTO_NUDGES = 6  # in autonomous mode: reminders per chat (not per turn) to make the call and carry on

    def _nudge(self, turn: Turn) -> bool:
        """When the agent replied in text only while an approved plan has steps left, nothing runs and nobody
        is waiting on the person: add one reminder to carry on (at most ``PLAN_NUDGES`` a turn). In autonomous
        mode the agent is also pushed on when it ends by asking the person or after a failed job, since nobody
        will answer (at most ``AUTO_NUDGES`` a chat)."""
        sid = turn.session_id
        from opentrain.kernel import autonomy

        if (self.project.session(sid).get("metadata") or {}).get("auto_reporting"):
            return False  # the final report is the run's last word
        if self.left.get(sid):  # a call of its own still runs: its result brings the agent back
            return False
        if self._data_unshown(sid):
            self.store.update("session", sid, {"metadata": {"data_page_asked": True}})
            return self._remind(turn, self.DATA_NUDGE, hidden=True)
        if autonomy.is_on(self.project, sid):
            return self._auto_nudge(turn)
        if not self._plan_unfinished(sid) and self._plan_done(sid):
            self._work_report_safe(sid)  # the plan is finished: the work list as the record has it
        if turn.nudges >= self.PLAN_NUDGES or not self._plan_unfinished(sid) or self._waiting_on_person(sid):
            return False
        if self._stopped_this_turn(turn) or self._asked_person(turn):
            return False  # the person is deciding: a push to carry on would start paid work they did not ask for
        if self._declined(turn):
            return False
        return self._remind(turn, self.PLAN_NUDGE)

    def _auto_nudge(self, turn: Turn) -> bool:
        """Autonomous mode: push the agent on when it stops with approved steps left (also after a job it stopped
        or that failed: the agent, not the person, decides what changes) or ends by asking nobody a question.
        Finished work (a version shipped, or an approved plan with no steps left) ends the run unless improvement
        work is open (``_work_nudge``). One push at a time: a reply in words only to it ends the run there."""
        from opentrain.kernel import autonomy

        sid = turn.session_id
        if self._run_ended(sid):  # the agent ended the run itself (`plan end`): no push, whatever is left
            self._work_report_safe(sid)
            return False
        if self._timed_root(sid):
            return self._timed_nudge(turn)
        if self._held(sid):
            return False  # a subagent of a run the person stopped
        autonomy.settle_waiting(self.project, sid)  # anything it is still waiting on is decided now
        if self._shipped(sid) or self._plan_done(sid, settled=False):
            # the plan's steps have run: the run goes on while improvement work is open and there is room
            return self._work_nudge(turn)
        given = int((self.project.session(sid).get("metadata") or {}).get("auto_nudges") or 0)
        if given >= self.AUTO_NUDGES:
            return False
        if not (self._asked_person(turn) or self._plan_unfinished(sid, after_failure=True)):
            return False
        if self._declined(turn):  # it answered the last push in words only: its call
            return False
        self.store.update("session", sid, {"metadata": {"auto_nudges": given + 1}})
        return self._remind(turn, autonomy.NUDGE, hidden=True)

    def _run_ended(self, sid: str) -> bool:
        from opentrain.kernel import worklist

        try:
            return worklist.ended(self.project, sid) is not None
        except Exception:  # noqa: BLE001 - no record: not ended
            return False

    WORK_NUDGES = 24  # per chat: wake-ups after the plan's steps are done (a cap, so it is never endless)
    WORK_IDLE = 2  # wake-ups in a row answered with no work in them: the run ends

    def _work_nudge(self, turn: Turn) -> bool:
        """The plan's steps are done (or a version shipped), but the work list has open items (the delivery step
        among them) or the plan's structured target is not met by the record. The agent is woken with the spend,
        the room left, what the last step gained with its interval, what the room buys and what is untried, and
        decides what is worth running. It ends when the agent ends it (``plan end``, with its reason, recorded),
        answers ``WORK_IDLE`` wake-ups in a row with no work, when a spend limit has no room for another measured
        job, at ``WORK_NUDGES`` a chat, or when the person cancels. Out of room with a limit,
        that is recorded (``worklist.hand_over``). When the run ends the work list and every score are shown as the
        record has them. Nothing here reads the agent's or the person's words."""
        from opentrain.kernel import autonomy, worklist
        from opentrain.kernel.plan import root_session, unsettled

        sid = turn.session_id
        try:
            if root_session(self.project, sid) != sid or worklist.record(self.project, sid) is None:
                return False
            turn.idle = turn.idle + 1 if self._declined(turn) else 0
            left = worklist.open_items(self.project, sid)
            r = worklist.room(self.project, sid)
            room = self._room_left(r)
            rule = autonomy.rule_unmet(self.project, sid)
            open_work = bool(left) or bool(rule)
            given = int((self.project.session(sid).get("metadata") or {}).get("work_nudges") or 0)
            if open_work and not room and r["usd_limit"] is not None:
                worklist.hand_over(self.project, sid, "the spend limit has no room for another run")
            elif (open_work and room and given < self.WORK_NUDGES and turn.idle < self.WORK_IDLE
                  and not worklist.ended(self.project, sid)
                  and not self._working(sid) and not self._waiting_on_person(sid)):
                self.store.update("session", sid, {"metadata": {"work_nudges": given + 1}})
                gain = autonomy.last_gain(self.project, sid)
                text = autonomy.work_nudge([*unsettled(self.project, sid), *left], autonomy.room_text(r, gain), buys=autonomy.buys(self.project, sid),
                                           rule=rule, next_up=worklist.next_to_try(self.project, sid))
                return self._remind(turn, text, hidden=True)
            self._work_report(sid)
        except Exception:  # noqa: BLE001 - a reminder is a help, never a reason to fail a turn
            log.exception("work list check failed")
        return False

    def _room_left(self, r: dict[str, Any]) -> bool:
        """Time is left, and with a spend limit, enough of it for the cheapest kind of job this project has
        measured (any amount above zero before anything is measured). No share of the limit is a cutoff."""
        if r.get("seconds_left") is not None and r["seconds_left"] <= 0:
            return False
        if r.get("usd_limit") is None:
            return True
        left = float(r.get("usd_left") or 0)
        try:
            from opentrain.kernel.costs import measured

            costs = [m["usd"] for m in measured(self.project).values() if m.get("usd")]
        except Exception:  # noqa: BLE001 - nothing measured: any room counts
            costs = []
        return left >= min(costs) if costs else left > 0

    def _work_report(self, sid: str) -> None:
        """The work list as the record has it (every item and its status, then what is next to try), once per
        change, at the end of a run."""
        from opentrain.kernel import worklist

        lines = worklist.report_lines(self.project, sid)
        mark = hashlib.sha1("\n".join(lines).encode()).hexdigest()[:16]
        if lines and (self.project.session(sid).get("metadata") or {}).get("work_reported") != mark:
            self.store.update("session", sid, {"metadata": {"work_reported": mark}})
            self._note(sid, "\n".join(lines))

    def _work_report_safe(self, sid: str) -> None:
        try:
            from opentrain.kernel.plan import root_session

            if root_session(self.project, sid) == sid:
                self._work_report(sid)
        except Exception:  # noqa: BLE001
            log.exception("work list report failed")

    def _timed_root(self, sid: str) -> bool:
        """A chat (not a subagent: it reports back to its parent) in autonomous mode with a time limit."""
        from opentrain.kernel import autonomy
        from opentrain.kernel.plan import root_session

        try:
            return root_session(self.project, sid) == sid and autonomy.deadline(self.project, sid) is not None
        except Exception:  # noqa: BLE001 - a reminder is a help, never a reason to fail a turn
            return False

    def _held(self, sid: str) -> bool:
        """The person stopped the autonomous run this chat belongs to: its own chat, or a subagent of it."""
        from opentrain.kernel import autonomy

        return autonomy.held(self.project, sid)

    def _timed_nudge(self, turn: Turn) -> bool:
        """Autonomous mode with a time limit: until it is up, push the agent on even past finished work (check it,
        improve it toward the goal); once it is up, or the person stopped the chat, push no more. After
        ``autonomy.TIMED_IDLE`` reminders in a row answered with words or ``plan end`` (one, when the engine failed or
        the run was woken from a rest), or ``idle.IDLE_TURNS`` in a row that changed nothing, the turn ends, and the watch wakes
        the chat again after a pause (``_wake_quiet``)."""
        from opentrain.kernel import autonomy

        sid = turn.session_id
        meta = self.project.session(sid).get("metadata") or {}
        if meta.get("auto_held"):
            return False  # a job's result can still wake the chat, but the run does not start again from it
        autonomy.settle_waiting(self.project, sid)
        left = autonomy.time_left(self.project, sid) or 0.0
        if left <= 0:
            return False  # the cutoff (``_watch_deadlines``) stops the work and asks for the final report
        if self._working(sid) or self._waiting_on_person(sid):
            return False  # a job's result (or the person's own yes) wakes the chat again
        mark = self._progress_mark(sid)
        turn.stale = turn.stale + 1 if mark == turn.mark else 0
        turn.idle = turn.idle + 1 if self._declined(turn, ends=True) else 0
        turn.mark = mark
        failed = (self.store.get("message", turn.message_id or "") or {}).get("finish") == "error"
        if (turn.idle >= (1 if failed or meta.get("auto_rests") else autonomy.TIMED_IDLE)
                or turn.stale >= idle_limit.IDLE_TURNS):
            return False
        return self._remind(turn, self._keep_going(sid), hidden=True)

    def _keep_going(self, sid: str) -> str:
        """A timed run's reminder: never a countdown (the limit the person set is in the prompt), what is open, and
        whether the record has the plan's target met: that it ends the run is the agent's call."""
        from opentrain.kernel import autonomy, worklist
        from opentrain.kernel.plan import unsettled

        text = autonomy.JOB_GOING if self._working(sid) else autonomy.KEEP_GOING
        try:
            room = worklist.room(self.project, sid)
            if room.get("usd_limit") is not None and not self._room_left(room):
                text += " " + autonomy.NO_ROOM
            if items := worklist.open_items(self.project, sid):
                text += " " + autonomy.work_nudge([*unsettled(self.project, sid), *items], autonomy.room_text(room), timed=True)
            if (goal := autonomy.target_check(self.project, sid)) and goal["met"]:
                text += " " + autonomy.TARGET_MET.format(rule=goal["rule"])
        except Exception:  # noqa: BLE001 - the reminder goes without it
            pass
        return text

    def _wake_quiet(self, sid: str, now: float) -> bool:
        """A timed run gone quiet with time left (it only answered in words, its engine failed, its turn crashed or
        was stopped for repeating itself) is woken after a pause; with a job running, whose result wakes it, only
        after the longest one. Not while it waits on the person, nor once they stopped it."""
        from opentrain.kernel import autonomy

        meta = self.project.session(sid).get("metadata") or {}
        if meta.get("auto_held") or self.busy(sid) or self._waiting_on_person(sid):
            return False
        recent = self.store.find("message", session_id=sid, newest_first=True, limit=50)
        if not recent:
            return False  # nothing was asked of it yet
        # the last reply, unless the person wrote after it
        reply = next((m for m in recent if m["role"] == "user" or (m["role"] == "assistant" and m.get("agent") != "system")), {})
        ended = float((reply.get("time") or {}).get("completed") or 0)
        if reply.get("error") == "interrupted by the user" and ended > float(meta.get("auto_on_at") or 0):
            self.hold(sid)  # they stopped it on a version that did not keep that
            return False
        rests = int(meta.get("auto_rests") or 0)
        last = recent[0].get("time") or {}
        # from the turn's end: news that came during the turn is a newer message than the turn's own
        at = max(float(last.get("completed") or last.get("created") or now), ended)
        pauses = autonomy.TIMED_PAUSES
        if now - at < (pauses[-1] if self._working(sid) else pauses[min(rests, len(pauses) - 1)]):
            return False
        self.store.update("session", sid, {"metadata": {"auto_rests": rests + 1, "idle_turns": 0}})
        if self._pending(sid):  # left in the inbox by a turn that crashed: that is what it wakes to
            self.wake(sid)
        else:
            self.prompt(sid, self._keep_going(sid), delivery="queue", synthetic=True, hidden=True)
        return True

    def _out_of_time(self, sid: str) -> bool:
        """No more tool calls, in the chat or any of its subagents: a timed run is over, or its final report
        is being written."""
        from opentrain.kernel import autonomy
        from opentrain.kernel.plan import root_session

        try:
            root = root_session(self.project, sid)
            if (self.project.session(root).get("metadata") or {}).get("auto_reporting"):
                return True
            return self._timed_root(root) and (autonomy.time_left(self.project, root) or 0) <= 0
        except Exception:  # noqa: BLE001 - a check is a help, never a reason to fail a call
            return False

    DEADLINE_EVERY = 15.0  # seconds between checks for timed autonomous runs whose time is up

    async def _watch_deadlines(self) -> None:
        """Cut off every timed autonomous run whose time is up, also one whose deadline passed while the server
        was down, and tell every chat the end of a job it has not heard of (``Jobs.tell_owed``)."""
        if self.resumed is not None:
            await asyncio.wait([asyncio.wrap_future(self.resumed)])
        while True:
            try:
                await self.sweep_deadlines()
            except Exception:  # noqa: BLE001 - the watch never dies; the next round tries again
                log.exception("deadline watch failed")
            try:  # a job that ended without its chat hearing of it would leave the agent asleep for good
                jobs = self.project.services.get("jobs")
                if jobs is not None and (self.resumed is None or self.resumed.done()):
                    await asyncio.to_thread(jobs.tell_owed)
            except Exception:  # noqa: BLE001
                log.exception("telling chats about ended runs failed")
            await asyncio.sleep(self.DEADLINE_EVERY)

    async def sweep_deadlines(self) -> list[str]:
        """One round of the watch: cut off the timed runs whose time is up or whose goal is met (once its turn is
        over), and wake those gone quiet before it. Returns the chats cut off."""
        now, cut = _now(), []
        for s in self.store.find("session"):
            if (s.get("metadata") or {}).get("auto_report_tries"):
                self._report_again(s["id"], now)
        for sid in [s["id"] for s in self.store.find("session") if (s.get("metadata") or {}).get("autonomous")]:
            s = self.store.get("session", sid) or {}  # as it is now: a cutoff before it in this round takes a while
            meta = s.get("metadata") or {}
            if s.get("parent_id") or not meta.get("autonomous") or meta.get("auto_cut"):
                continue
            if not (meta.get("auto_minutes") and meta.get("auto_until")):
                continue
            if float(meta["auto_until"]) <= now or (self._run_ended(sid) and not meta.get("auto_held")
                                                    and not self.busy(sid)):
                await self.cutoff(sid)
                cut.append(sid)
            else:
                self._wake_quiet(sid, now)
        return cut

    async def cutoff(self, sid: str) -> dict[str, Any]:
        """The hard end of a timed autonomous run, its time up or its goal met: stop the turn and the chat's
        subagents, cancel every job of the chat (a training run ends at its next step and keeps its adapter; anything
        else outright), drop what waits on an answer, turn autonomous mode off, and give the agent one turn with no
        tools for the final report. A run the person had stopped ends the same way, but starts no turn for a report."""
        from opentrain.kernel import autonomy

        meta = self.project.session(sid).get("metadata") or {}
        if meta.get("auto_cut"):
            return {}
        held, met = bool(meta.get("auto_held")), self._run_ended(sid)
        why, by = ("the goal is met", "the end of the run") if met else ("the time is up", "the time limit")
        self.store.update("session", sid, {"metadata": {
            "auto_cut": True, "auto_until": min(float(meta.get("auto_until") or _now()), _now())}})
        children = [c["id"] for c in self.store.find("session", parent_id=sid)]
        jobs = self.project.services.get("jobs")
        stopped: list[str] = []
        ending: list[str] = []
        for s in [sid, *children]:
            for j in jobs.list(s, active=True) if jobs is not None else []:
                try:
                    jobs.cancel(j["id"], by=by, keep=j.get("kind") == "train", quiet=True)
                    if j.get("kind") != "subagent":
                        stopped.append(str(j.get("title") or j.get("kind") or j["id"]))
                        if j["id"] in jobs.contexts:  # it runs here (a trainer's run says its own end later)
                            ending.append(j["id"])
                except Exception:  # noqa: BLE001 - one job that cannot be stopped does not keep the rest running
                    log.exception("could not cancel job %s", j.get("id"))
        for child in children:
            await self.interrupt(child)
        await self.interrupt(sid)
        svc = self.project.services
        for s in [sid, *children]:  # nobody will answer these now
            for name in ("proposals", "questions", "permissions"):
                for w in svc[name].pending(s) if svc.get(name) else []:
                    try:
                        if name == "questions":
                            svc[name].reply(w["id"], None, rejected=True)
                        else:
                            svc[name].reply(w["id"], "skip" if name == "proposals" else "reject", autonomy.OUT_OF_TIME)
                    except Exception:  # noqa: BLE001 - a turn that is gone already closed it
                        pass
        # before the mode goes off: whoever follows the run sees that its report is still to come
        self.store.update("session", sid, {"metadata": {"auto_reporting": None if held else True, "idle_turns": 0}})
        autonomy.set_mode(self.project, sid, False)  # from here the person decides
        said = f" and cancelled {len(stopped)} run{'s' if len(stopped) != 1 else ''} still going ({', '.join(stopped)})" \
            if stopped else ""
        if held:
            self._tell(sid, autonomy.ENDED_HELD.format(why=why, stopped=said))
            return {"stopped_jobs": stopped}
        try:
            left = await self._left_by(jobs, ending)  # first: the deliverable and the cost below are read from those ends
        except Exception:  # noqa: BLE001 - the report is asked for whatever became of a job
            log.exception("what the stopped runs left was not read")
            left = "\nWhat the stopped runs left could not be read from the record, so it is not known."
        try:
            differs = autonomy.differs_line(self.project, sid)
        except Exception:  # noqa: BLE001 - the report is asked for whatever the plan says
            differs = ""
        try:
            from opentrain.kernel import plan, worklist

            if worklist.open_items(self.project, sid):
                worklist.hand_over(self.project, sid, why)
            if lines := worklist.report_lines(self.project, sid):
                differs += autonomy.WORK_REPORT.format(lines="\n".join(lines))
            else:  # no work list: the deliverable OpenTrain wrote from the record, when there is one
                from opentrain.app.delivery import line

                differs += f"\n{line(self.project.state)}" if line(self.project.state) else ""
                differs += "".join(f"\nPlan step {x}" for x in plan.unseen_ends(self.project, sid))
        except Exception:  # noqa: BLE001
            log.exception("work list not read for the report")
        try:
            differs += autonomy.asked_line(self.project, sid)
        except Exception:  # noqa: BLE001 - nor whatever the request record says
            pass
        self.prompt(sid, autonomy.REPORT.format(why=why, stopped=said, spent=self._spent(sid),
                                                targets=autonomy.targets(self.project, sid),
                                                scores=autonomy.scores(self.project, sid)) + differs + left,
                    delivery="queue", synthetic=True, hidden=True)
        return {"stopped_jobs": stopped}

    SETTLE_SECONDS = 45.0  # how long a run's report waits for the ends of the jobs it stopped (each reads its volume)

    async def _left_by(self, jobs: Any, ids: list[str]) -> str:
        """What the jobs a cutoff stopped had saved, for the report: they end quietly, so nothing else tells the agent.
        Waits for their ends to be recorded, so the deliverable lists what they wrote."""
        from opentrain.kernel.jobs import TERMINAL

        until = _now() + self.SETTLE_SECONDS
        while _now() < until and any(jobs.get(i)["state"] not in TERMINAL for i in ids):
            await asyncio.sleep(0.2)
        said = []
        for i in ids:
            j = jobs.get(i)
            if j["state"] not in TERMINAL:
                said.append(f"{j.get('title')} ({i}): its stop is not confirmed yet, so what it saved is not known.")
            elif lines := jobs.left_lines(j):
                said.append(f"{j.get('title')} ({i}): {' '.join(lines)}")
        return "\nWhat the stopped runs left, from the record:\n" + "\n".join(said) if said else ""

    def _spent(self, sid: str) -> str:
        """The final report's spend: what the ledger has for the whole chat (it keeps no figure for the timed part of
        one), and beside it the chat model's own tokens, which are not on the ledger."""
        from opentrain.kernel.spend import chat_summary, work_line

        try:
            text = work_line(chat_summary(self.project, sid), "").strip()
        except (OSError, ValueError, KeyError):
            return "not known: the spend record could not be read"
        tokens = float(self.project.session(sid).get("cost") or 0)
        return (f"{text}. That is what the spend record has for this chat; its chat model's own tokens "
                + (f"cost ${tokens:,.2f} on top" if tokens else "are not in it"))

    def _timed_continue(self, sid: str) -> None:
        """A timed autonomous run whose turn ended at the step limit with time left goes on in a new turn."""
        from opentrain.kernel import autonomy

        held = (self.project.session(sid).get("metadata") or {}).get("auto_held")
        if (self._timed_root(sid) and not held and not self._run_ended(sid) and not self._pending(sid)
                and (autonomy.time_left(self.project, sid) or 0) > 0):
            self.store.create("inbox", {"session_id": sid, "text": autonomy.KEEP_GOING,
                                        "delivery": "queue", "status": "pending", "synthetic": True, "hidden": True,
                                        "files": [], "time": {"created": _now()}})

    SHIP_TOOLS = frozenset({"dataset_promote", "version_propose"})

    def _shipped(self, sid: str) -> bool:
        """This chat put a version live through the gate: a gate tool's own result (its JSON) says promoted."""
        for p in self.store.find("part", session_id=sid):
            t = (p.get("tool") or {}) if p.get("type") == "tool" else {}
            if t.get("name", "").split("__")[-1] not in self.SHIP_TOOLS or t.get("state") != "completed":
                continue
            whole = (t.get("metadata") or {}).get("full_output")  # a long result is saved whole there
            for text in (str(t.get("output") or ""), whole):
                try:
                    if whole and text is whole:
                        from pathlib import Path

                        text = Path(whole).read_text()
                    out, _ = json.JSONDecoder().raw_decode((text or "").lstrip())
                except (OSError, ValueError):
                    continue
                if isinstance(out, dict) and (out.get("promoted") is True or out.get("promote") is True):
                    return True
                break
        return False

    def _plan_done(self, sid: str, settled: bool = True) -> bool:
        """An approved plan with every step run or dropped, and nothing of the chat still running. A step that
        ended without its outcome being seen (``verified`` False) is not done until the agent says what it came to
        (``plan.settle``); ``settled`` False asks only whether every step has run."""
        try:
            from opentrain.kernel.plan import show

            plan = show(self.project, sid)
            if not plan or not plan.get("approved") or not plan.get("steps"):
                return False
            if any(s.get("state") in ("ready", "planned", "running") or (settled and s.get("verified") is False)
                   for s in plan["steps"] if not s.get("skipped") and not s.get("of")):
                return False
            return not self._working(sid)
        except Exception:  # noqa: BLE001 - a reminder is a help, never a reason to fail a turn
            return False

    def _remind(self, turn: Turn, text: str, hidden: bool = False) -> bool:
        sid = turn.session_id
        turn.nudges += 1
        msg = self.store.create("message", {"session_id": sid, "role": "synthetic", "time": {"created": _now()},
                                            **({"hidden": True} if hidden else {})})
        part = self.store.create("part", {"session_id": sid, "message_id": msg["id"], "type": "text",
                                          "text": text, "time": {"created": _now()}})
        turn.nudge_part = part["id"]
        return True

    def _declined(self, turn: Turn, ends: bool = False) -> bool:
        """The agent answered the last reminder in words only: it read it and judged the work finished or blocked.
        A second reminder then only buys another "the work is finished" (six in a row on 2026-12-08). ``ends``: so it
        did when it called ``plan end``, whatever it looked at first."""
        if not turn.nudge_part:
            return False
        worked = False
        for p in self.store.find("part", session_id=turn.session_id, newest_first=True, limit=400):
            if p["id"] == turn.nudge_part:
                return not worked  # reached the reminder without meeting a tool call after it
            if p.get("type") == "tool":
                if not ends:
                    return False
                if self._is_end(p):
                    return True
                worked = True
        return False

    @staticmethod
    def _is_end(part: dict[str, Any]) -> bool:
        """A ``plan end`` call: it says the agent sees nothing to do, so it is no progress."""
        return (part.get("tool") or {}).get("name", "").split("__")[-1] == "plan_end"

    def _working(self, sid: str) -> list[dict[str, Any]]:
        """The chat's running jobs whose end wakes it. One that runs until it is stopped (``until_stopped``: a page) has
        no end to wait for. A data review (``kernel.review``) counts only while a step is held for its
        verdict: otherwise nothing waits for it, and it never holds back a push to carry on."""
        jobs = self.project.services.get("jobs")
        return [j for j in jobs.list(sid, active=True) if not j.get("until_stopped")
                and (not j.get("data_review") or j.get("holding"))] if jobs is not None else []

    def _plan_unfinished(self, sid: str, after_failure: bool = False,
                         pages: list[dict[str, Any]] | None = None) -> bool:
        """An approved plan with steps not yet run, nothing of the chat running, and no page of the chat waiting
        on the person's decision. ``after_failure``: also when the last job failed (autonomous mode: the agent,
        not the person, decides what changes). ``pages``: every page (``artifacts.list_all``), when already read."""
        try:
            from opentrain.kernel.plan import show

            plan = show(self.project, sid)
            if not plan or not plan.get("approved"):
                return False
            if not any(s.get("state") in ("ready", "planned") for s in plan["steps"] if not s.get("skipped")):
                return False
            jobs = self.project.services.get("jobs")
            if self._working(sid):
                return False
            if jobs is not None and not after_failure and self._last_job_failed(
                    [j for j in jobs.list(sid) if not j.get("data_review")]):
                return False  # after a failure the person decides what changes; a push to carry on makes loops
            from opentrain.app import artifacts

            return not any(a.get("session_id") == sid and (a.get("decision") or {}) and not a["decision"].get("chosen")
                           for a in (artifacts.list_all(self.project.state) if pages is None else pages))
        except Exception:  # noqa: BLE001 - a reminder is a help, never a reason to fail a turn
            return False

    @staticmethod
    def _last_job_failed(jobs: list[dict[str, Any]]) -> bool:
        """The chat's newest job failed or was cancelled (``jobs`` newest first): either way the person decides
        what happens next. On Dec 8 a reminder seconds after a cancel started a new paid run."""
        return bool(jobs) and jobs[0].get("state") in ("failed", "cancelled")

    STOPPING_TOOLS = frozenset({"job_stop", "gpu_stop", "server_restart"})

    def _stopped_this_turn(self, turn: Turn) -> bool:
        """This turn stopped something (a job, a GPU) or asked for a restart: with the person present, nothing
        should start again unasked. Autonomous mode never reads it: a stop there is one step of the work."""
        if not turn.message_id:
            return False
        return any(p.get("type") == "tool" and (p.get("tool") or {}).get("name", "").split("__")[-1] in self.STOPPING_TOOLS
                   for p in self.store.find("part", session_id=turn.session_id)
                   if p.get("message_id") == turn.message_id)

    def _asked_person(self, turn: Turn) -> bool:
        """The reply's last line ends with a question mark (not a question card). It only decides whether one
        reminder is sent; what the question says is never read."""
        tail = self._tail(turn)
        return tail.rstrip("*_` )").endswith("?")

    def _tail(self, turn: Turn) -> str:
        """The reply's last line."""
        text = turn.text
        if not text.strip() and turn.message_id:
            parts = [p for p in self.store.find("part", session_id=turn.session_id)
                     if p.get("message_id") == turn.message_id and p.get("type") == "text"]
            text = parts[-1].get("text", "") if parts else ""
        return text.strip().splitlines()[-1].strip() if text.strip() else ""

    def _waiting_on_person(self, sid: str) -> bool:
        s = self.project.services
        return any(svc is not None and svc.pending(sid) for svc in
                   (s.get("proposals"), s.get("questions"), s.get("permissions")))

    def _answer_waiting(self, sid: str, text: str) -> None:
        s = self.project.services
        for p in s["proposals"].pending(sid) if s.get("proposals") else []:
            s["proposals"].answer_with_message(p["id"], text)
        for q in s["questions"].pending(sid) if s.get("questions") else []:
            s["questions"].answer_with_message(q["id"], text)
        for r in s["permissions"].pending(sid) if s.get("permissions") else []:
            s["permissions"].reply(r["id"], "reject", f"instead of answering, they wrote: {text}")

    def _call_on_loop(self, fn, *args) -> None:
        loop = self.loop or asyncio.get_event_loop()
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            fn(*args)
        else:
            loop.call_soon_threadsafe(fn, *args)

    def wake(self, sid: str) -> None:
        loop = self.loop or asyncio.get_event_loop()
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._start(sid)
        else:
            loop.call_soon_threadsafe(self._start, sid)

    def _start(self, sid: str) -> None:
        t = self.tasks.get(sid)
        if t and not t.done():
            if sid in self.woken:
                self.woken[sid].set()
            return
        if self._server_stopping():  # its CLI would outlive the server: the next start takes up what is queued
            return
        # nothing of what woke it: under a ladder's mark (``jobs.UNDER``) the agent's own jobs would pass for its rungs
        self.tasks[sid] = asyncio.get_running_loop().create_task(self._drain(sid), name=f"drain {sid}",
                                                                 context=contextvars.Context())

    def busy(self, sid: str) -> bool:
        t = self.tasks.get(sid)
        return bool(t and not t.done())

    def status_after_wait(self, sid: str) -> None:
        """A proposal, question or permission was settled: say whether a turn is still running."""
        self.store.publish("session.status", {"session_id": sid, "status": "busy" if self.busy(sid) else "idle"},
                           durable=False)

    def calling(self, sid: str) -> bool:
        """A tool call runs in this chat's turn, one in an agent CLI's own shell included."""
        turn = self.turns.get(sid)
        return turn is not None and bool(turn.calls or (turn.process is not None and turn.own_calls))

    async def make_way(self, sid: str, how: bool | str | None) -> None:
        """Before a message of the person is delivered. ``how``: False or None stops nothing; True replaces the
        reply being written, and never stops a tool call or takes back an open question (the message answers it);
        "force" stops the turn and every call it runs. Whatever it is, a Stop under way ends first: until then the
        calls it is ending look like calls to leave running. The lock is taken once, so messages sent meanwhile are
        delivered in the order they came (the caller delivers as soon as this returns)."""
        async with self._stopping(sid):
            if how == "force":
                await self._interrupt(sid)
            elif how is True and not self._waiting_on_person(sid) and not self.calling(sid):
                await self._interrupt(sid, keep_left=True)

    def _stopping(self, sid: str) -> asyncio.Lock:
        return self.stops.setdefault(sid, asyncio.Lock())

    async def interrupt(self, sid: str, keep_left: bool = False) -> bool:
        """Stop the turn and the calls it runs. ``keep_left``: not those left running by an earlier message."""
        async with self._stopping(sid):
            return await self._interrupt(sid, keep_left)

    async def _interrupt(self, sid: str, keep_left: bool = False) -> bool:
        ended = False if keep_left else await self._end_left(sid)
        t = self.tasks.get(sid)
        if not t or t.done():
            return ended
        if turn := self.turns.get(sid):
            turn.replaced = keep_left
        t.cancel()
        try:
            await t
        except (asyncio.CancelledError, Exception):  # noqa: BLE001 - cleanup of a cancelled turn: nothing left to report
            pass
        if not keep_left:  # a message that came just before may have left a call running since
            await self._end_left(sid)
        return True

    def hold(self, sid: str) -> None:
        """The person stopped the chat: an autonomous run is not woken or reminded, and starts no new work
        (``_call_refused``), until they write or turn the mode on again. A job's result is still handed over, in one
        turn. A final report still owed is not asked for any more. Kept on the run's own chat, also for a Stop in a
        subagent's, with its time: what the person approves later does not wait (``autonomy.stopped``)."""
        from opentrain.kernel import autonomy
        from opentrain.kernel.plan import root_session

        if ((self.store.get("session", sid) or {}).get("metadata") or {}).get("auto_reporting"):
            self.store.update("session", sid, {"metadata": {"auto_reporting": None, "auto_report_tries": None}})
        if autonomy.is_on(self.project, sid):
            self.store.update("session", root_session(self.project, sid), {"metadata": {"auto_held": _now()}})

    def cli_started(self, turn: Turn, proc: Any, what: str, saves: bool = False) -> None:
        """An agent provider's CLI runs the turn. Recorded: a restart that cuts it stops it (``procs.sweep``)."""
        turn.process, turn.saves = proc, saves
        turn.process_record = procs.record(self.project.state, proc.pid, owner=turn.session_id, what=f"agent: {what}")

    async def cli_over(self, turn: Turn) -> None:
        """The turn ended: so does its CLI if it still runs, with the commands its own shell runs (not when only its
        reply is replaced). One that ``saves`` is told to end first. Its record goes once it is dead, so a server that
        stops in between leaves it to the next start's sweep."""
        proc = turn.process
        if proc.returncode is None:
            running = set() if turn.replaced else procs.groups(proc.pid)
            if turn.saves:
                with suppress(ProcessLookupError):
                    proc.terminate()
                await self._cli_dead(proc)
            with suppress(ProcessLookupError):
                proc.kill()
            procs.kill_groups(running)
            await self._cli_dead(proc)
        procs.forget(turn.process_record)
        turn.process = None

    @staticmethod
    async def _cli_dead(proc: Any) -> None:
        """At most ``CLI_SAVES_S``. By its return code: ``proc.wait`` also waits for whatever still holds its output."""
        end = _now() + CLI_SAVES_S
        with suppress(asyncio.CancelledError):  # the server stops: no more time
            while proc.returncode is None and _now() < end:
                await asyncio.sleep(0.01)

    def _leave_running(self, turn: Turn, task: asyncio.Task, part: dict[str, Any], key: str | None = None,
                       said: str = "") -> ToolResult:
        """The person wrote while this call ran: the call goes on without the turn, and its result reaches the agent
        as a message when it ends. Returns what the agent is told now (kept on the part as ``told``, since the
        part's own output becomes the call's; ``awaited`` until the agent hears how the call ended, so a restart
        in between tells it, ``_settle_crashed``)."""
        sid, name = turn.session_id, part["tool"]["name"]
        turn.calls.discard(task)  # the turn's end does not cancel it (``_end_calls``)
        turn.changing.pop(task, None)  # the agent knows it still runs: its next calls do not wait for it
        self.left.setdefault(sid, {})[task] = part
        task.add_done_callback(lambda t: self._left_ended(sid, part, key, t))
        told = (f"Still running, not stopped: while this {name} call runs, the person wrote to you"
                f"{f': {said}' if said else ''}. Answer them now. Do not make this call again: its result reaches you "
                "as a message when it ends.")
        self.store.update("part", part["id"], {"tool": {"told": told, "awaited": True}})
        return ToolResult(told, metadata={"left_running": True})

    def _heard_of(self, part: dict[str, Any]) -> None:
        self.store.update("part", part["id"], {"tool": {"awaited": False}})

    def _left_ended(self, sid: str, part: dict[str, Any], key: str | None, task: asyncio.Task) -> None:
        res = None if task.cancelled() or task.exception() else task.result()
        self.repeats.end(key, res)
        if self.left.get(sid, {}).pop(task, None) is not None and res is not None:  # not stopped (``_end_left``)
            self.prompt(sid, self._ended(part["tool"]["name"], res.output), synthetic=True, job_news=True)
            self._heard_of(part)

    @staticmethod
    def _ended(name: str, output: str) -> str:
        return f"The {name} call that was running when the person wrote has ended. Its result:\n{output}"

    async def _end_left(self, sid: str, left: dict[asyncio.Task, dict[str, Any]] | None = None) -> bool:
        """Stop the calls left running (``left``: those the caller took over already). The agent was told their
        results would come: its next turn reads what became of each: stopped, ended all the same, gone on as a job,
        or still finishing in its thread, which cannot be stopped."""
        left = left or self.left.pop(sid, None)
        if not left:
            return False
        for t in left:
            t.cancel()
        await asyncio.gather(*left, return_exceptions=True)
        said = []
        for part in left.values():
            name, now = part["tool"]["name"], (self.store.get("part", part["id"]) or part)["tool"]
            if ending := self.ending.get(part["id"]):
                said.append(f"The {name} call left running when the person wrote cannot be stopped midway and is still "
                            "finishing. Its result reaches you as a message when it ends.")
                ending.add_done_callback(lambda t, pid=part["id"], name=name: self._left_finished(sid, pid, name, t))
                continue
            job = (now.get("metadata") or {}).get("job_id")
            if now.get("state") == "completed" or now.get("error") != "interrupted":  # it ended just before
                said.append(self._ended(name, now.get("output") or now.get("error") or ""))
            elif job and not self._job_over(job):  # a subagent works on when its caller is stopped
                said.append(f"The {name} call left running when the person wrote goes on as run {job}. Its result "
                            "reaches you as a message when the run ends.")
            else:
                said.append(f"Stopped: the {name} call left running when the person wrote. No result will come from it.")
            self._heard_of(part)
        self._tell(sid, "\n\n".join(said))
        return True

    async def cut_left(self, timeout: float) -> None:
        """The server stops: so do the calls left running, and one whose thread cannot be stopped is waited for. Their
        agents hear what became of them from the next start (``_settle_crashed``)."""
        left = [t for tasks in self.left.values() for t in tasks]
        for t in left:
            t.cancel()
        if left:
            await asyncio.wait(left, timeout=timeout)
        if self.ending:
            await asyncio.wait(list(self.ending.values()), timeout=timeout)
            await asyncio.sleep(0)  # their records are written as they end

    def _left_finished(self, sid: str, part_id: str, name: str, ending: asyncio.Task) -> None:
        """A stopped call's thread is done. A chat at work hears of it as of any call; a stopped one stays stopped."""
        part = self.store.get("part", part_id)
        if ending.cancelled() or part is None:  # the server is stopping, or the chat was deleted
            return
        text = self._ended(name, part["tool"].get("output") or part["tool"].get("error") or "")
        if self.busy(sid):
            self.prompt(sid, text, synthetic=True, job_news=True)
        else:
            self._tell(sid, text)
        self._heard_of(part)

    def _tell(self, sid: str, text: str) -> None:
        """Delivered, not queued: it waits for the chat's next turn and wakes no one."""
        self._deliver([self.store.create("inbox", {"session_id": sid, "text": text, "delivery": "queue",
                                                   "status": "pending", "synthetic": True, "files": [],
                                                   "time": {"created": _now()}})])

    async def stop(self, sid: str, end_autonomous_run: bool = False) -> dict[str, Any]:
        """The person's Stop: the turn is interrupted, and so is every subagent of the chat that is working: those
        running as jobs (their jobs are cancelled without waking this chat; a background recipe design is one, and
        its subagents stop with it) and one the turn waited on inline (``subagent wait=true``). The agent was told a background subagent's report reaches it:
        it is told at its next turn that none will. Other jobs (training, GPUs, evals) go on: they are returned,
        so the person is shown what is still running.

        ``end_autonomous_run`` (``opentrain run --autonomous`` stopped by the person): in an autonomous chat the run
        itself lives here, not in the client, and a job's end would wake it to go on. So the run ends too:
        autonomous mode turns off and every job of the chat is cancelled without waking it (a training run ends
        at its next step and keeps its adapter). They are returned as ``cancelled``."""
        from opentrain.kernel import autonomy

        jobs = self.project.services["jobs"]
        self.hold(sid)
        cancelled: list[dict[str, Any]] = []
        ended = bool(end_autonomous_run and autonomy.is_on(self.project, sid))
        if ended:
            autonomy.set_mode(self.project, sid, False)  # first: nothing it is told from here on carries it on
            for s in [sid, *(c["id"] for c in self.store.find("session", parent_id=sid))]:
                for j in jobs.list(s, active=True):
                    if j.get("kind") == "subagent":
                        continue  # stopped below, as for any Stop
                    try:
                        jobs.cancel(j["id"], by="the person", keep=j.get("kind") == "train", quiet=True)
                        cancelled.append({k: j.get(k) for k in ("id", "kind", "title")})
                    except Exception:  # noqa: BLE001 - one job that cannot be stopped does not keep the rest running
                        log.exception("could not cancel job %s", j.get("id"))
        active = jobs.list(sid, active=True)
        followed = [j for j in active if j.get("kind") == "subagent"]
        for j in followed:
            jobs.cancel(j["id"], quiet=True)
        async with self._stopping(sid):
            # the inline ones first: then the turn's cancelled call finds its subagent idle and starts no job for it
            left = self.left.pop(sid, None)  # taken over: a subagent's end is no longer news that wakes this chat
            inline = [c["id"] for c in self.store.find("session", parent_id=sid) if self.busy(c["id"])
                      and c["id"] not in {j.get("subagent_session") for j in followed}]
            await asyncio.gather(*(self.interrupt(child) for child in inline))
            ended_left = await self._end_left(sid, left)
            interrupted = await self._interrupt(sid) or ended_left
        if followed:  # delivered, not queued: it waits for the next turn and wakes no one
            names = ", ".join(f"{j.get('title') or j['id']} ({j['id']})" for j in followed)
            self._deliver([self.store.create("inbox", {
                "session_id": sid, "text": f"Stopped by the person: subagent {names}. No report will come from it.",
                "delivery": "queue", "status": "pending", "synthetic": True, "files": [], "time": {"created": _now()}})])
        gone = {c["id"] for c in cancelled}
        return {"interrupted": interrupted, "subagents": len(followed) + len(inline),
                "running": [{k: j.get(k) for k in ("id", "kind", "title", "detail", "progress")}
                            for j in active if j.get("kind") != "subagent" and j["id"] not in gone],
                **({"cancelled": cancelled, "autonomous_ended": True} if ended else {})}

    async def end_chat(self, sid: str) -> list[dict[str, Any]]:
        """The person deletes the chat: its turn, its subagents and the jobs it left running stop, since nobody
        could see or stop them afterwards. A training run ends at its next step and keeps its adapter. Returns the
        jobs that were stopped."""
        jobs = self.project.services["jobs"]
        chats = [sid, *(c["id"] for c in self.store.find("session", parent_id=sid))]
        await self.stop(sid)
        stopped = []
        for s in chats:
            for j in jobs.list(s, active=True):
                try:  # a trainer is asked over the network
                    await asyncio.to_thread(jobs.cancel, j["id"], by="the person, who deleted its chat",
                                            keep=j.get("kind") == "train", quiet=True)
                    stopped.append({k: j.get(k) for k in ("id", "kind", "title")})
                except Exception:  # noqa: BLE001 - one job that cannot be stopped does not keep the rest running
                    log.exception("could not stop job %s of a deleted chat", j.get("id"))
        return stopped

    async def wait_idle(self, sid: str, timeout: float | None = None) -> None:
        t = self.tasks.get(sid)
        if t and not t.done():
            await asyncio.wait_for(asyncio.shield(t), timeout)

    # ------------------------------------------------------------------ the loop

    def _status(self, sid: str, status: str, **extra: Any) -> None:
        self.store.update("session", sid, {"status": status, "time": {"updated": _now()}})
        self.store.publish("session.status", {"session_id": sid, "status": status, **extra}, durable=False)

    def _pending(self, sid: str, delivery: str | None = None) -> list[dict[str, Any]]:
        items = [i for i in self.store.find("inbox", session_id=sid) if i["status"] == "pending"]
        live = []
        for i in items:
            if i.get("about_job") and self._job_over(i["about_job"]):  # how a job stood that is over since: its end is
                self.store.update("inbox", i["id"], {"status": "dropped"})  # its own message, and this would mislead
            else:
                live.append(i)
        return [i for i in live if delivery is None or i["delivery"] == delivery]

    def _job_over(self, job_id: str) -> bool:
        from opentrain.kernel.jobs import TERMINAL

        return (self.store.get("job", job_id) or {}).get("state") in TERMINAL

    def _deliver(self, items: list[dict[str, Any]], answered: bool = False, keep: bool = False) -> None:
        """Items become messages. ``answered``: the message already reached the agent as the answer to
        what it was waiting on (an agent provider must not get it again as a new prompt). ``keep``: the agent is
        still to be handed it (``heard``)."""
        for it in items:
            role = "synthetic" if it.get("synthetic") else "user"
            msg = self.store.create("message", {"session_id": it["session_id"], "role": role,
                                                "time": {"created": _now()}, "inbox_id": it["id"],
                                                **({"said": it["said"]} if "said" in it else {}),
                                                **({"approved": it["approved"]} if it.get("approved") else {}),
                                                **(self._answered(it["session_id"]) if answered else {}),
                                                **({"hidden": True} if it.get("hidden") else {})})
            self.store.create("part", {"session_id": it["session_id"], "message_id": msg["id"], "type": "text",
                                       "text": handed_over(it, _now()), "time": {"created": _now()}})
            if keep:  # before it leaves the inbox (``unread``)
                self.heard.setdefault(it["session_id"], []).append((it["text"], msg["id"]))
            self.store.update("inbox", it["id"], {"status": "delivered", "message_id": msg["id"]})

    def _answered(self, sid: str) -> dict[str, Any]:
        """The mark on a message that reached the agent inside its turn, with the engine that had it (``heard_by``): any
        other engine the chat goes on with is still to be told."""
        turn = self.turns.get(sid)
        ref = str((self.store.get("message", (turn and turn.message_id) or "") or {}).get("model") or "")
        return {"answered_in_turn": True, **({"heard_by": ref.split("/")[0]} if ref else {})}

    def has_news(self, sid: str) -> bool:
        """Whether something waits that the agent should hear now: job news, which its next call's result carries
        (``_news``), or a message of the person, which comes right after the call."""
        return any(i.get("in_call") or (i["delivery"] == "steer" and not i.get("synthetic")) for i in self._pending(sid))

    def _news(self, turn: Turn, part_id: str, result: ToolResult) -> ToolResult:
        """``result`` with the job news that came since the agent's last call (``in_call``). An agent that is busy (a
        long turn, a shell that sleeps) would otherwise hear of it when its turn ends, maybe an hour later. Nothing
        running is cut short for it. The news shows in the chat as always, marked as handed over, so no turn starts
        for it again; until the agent is known to have had it (``_read``) it can still be told anew (``_untold``).
        A call left running when the person wrote (``told``) carries none: nobody waits for that call any more."""
        sid = turn.session_id
        tool = (self.store.get("part", part_id) or {}).get("tool") or {}
        if self.turns.get(sid) is not turn or tool.get("told"):
            return result
        again = self.retold(sid, self._engine(turn))  # for the engine only: the chat shows the call's own result
        items = [i for i in self._pending(sid) if i.get("in_call")]
        if not items:
            return dataclasses.replace(result, output=f"{result.output}\n\n{again}") if again else result
        news = "\n\n".join(handed_over(i, _now()) for i in items)
        output = f"{result.output}\n\n<system-reminder>\nNews of this chat's runs:\n{news}\n</system-reminder>"
        self._deliver(items, answered=True)
        for i in items:
            self.store.update("inbox", i["id"], {"unread": True})
        turn.job_news = turn.job_news or any(i.get("job_news") for i in items)
        self.store.update("part", part_id, {"tool": {"error" if tool.get("state") == "error" else "output": output}})
        return ToolResult(f"{output}\n\n{again}" if again else output, title=result.title,
                          metadata={**result.metadata, "news": [i["id"] for i in items]})

    def _engine(self, turn: Turn | None) -> str:
        """The provider of the message ``turn`` writes, or ""."""
        said = self.store.get("message", turn.message_id) if turn is not None and turn.message_id else None
        return ((said or {}).get("model") or "").split("/")[0]

    def _read(self, sid: str) -> None:
        """The agent has had every result so far (its model answered them, or it made its next call)."""
        told = (self.project.session(sid).get("metadata") or {}).get("retold")
        if told and told == self._engine(self.turns.get(sid)):
            self.store.update("session", sid, {"metadata": {"retold": None}})
        for i in self.store.find("inbox", session_id=sid):
            if i.get("unread"):
                self.store.update("inbox", i["id"], {"unread": None})

    def _untold(self, sid: str, ids: list[str] | None = None) -> bool:
        """News that went out with a call's result the agent never had (its turn ended first, the server or its
        connection went) waits to be told again, now as its own turn. ``ids``: only those. True when there was any."""
        items = [i for i in self.store.find("inbox", session_id=sid)
                 if i.get("unread") and (ids is None or i["id"] in ids)]
        for i in items:
            for p in self.store.find("part", session_id=sid):
                if i.get("message_id") and p.get("message_id") == i["message_id"]:
                    self.store.delete("part", p["id"])
            if i.get("message_id") and self.store.get("message", i["message_id"]):
                self.store.delete("message", i["message_id"])
            self.store.update("inbox", i["id"], {"status": "pending", "message_id": None, "unread": None,
                                                 "in_call": None})
        return bool(items)

    def news_lost(self, sid: str, result: ToolResult) -> None:
        """The caller was gone before ``result`` reached it (its connection dropped)."""
        if told := (self.project.session(sid).get("metadata") or {}).get("retold"):  # it may have been in it
            self.store.update("session", sid, {"metadata": {"retell": told}})
        if self._untold(sid, result.metadata.get("news") or []):
            self.wake(sid)

    def _server_stopping(self) -> bool:
        stop = getattr(self.project.services.get("hub"), "stop_event", None)
        return bool(stop and stop.is_set())

    async def _drain(self, sid: str) -> None:
        self._status(sid, "busy")
        try:
            while True:
                items = self._pending(sid)
                left = self.heard.pop(sid, None)  # written during the last turn, not handed over: the next takes it
                if not items and not left:
                    if not self.left.get(sid):
                        break
                    await self._until_news(sid)
                    continue
                if items:
                    self._deliver(items)
                try:
                    await self._turn(sid, person=bool(left) or any(not i.get("synthetic") for i in items),
                                     job_news=any(i.get("job_news") for i in items))
                except Exception as exc:  # noqa: BLE001 - shown in the chat
                    self._turn_failed(sid, exc)
                    if self.left.get(sid):
                        continue  # a call left running outlives the turn, so the chat stays at work and can be stopped
                    if self._pending(sid) and not self._rested(sid):
                        continue  # news the engine died on, or that came meanwhile: nothing else would wake the chat
                    break
                meta = self.project.session(sid).get("metadata") or {}
                if meta.get("auto_reporting"):
                    self._reported(sid, meta)
        except asyncio.CancelledError:
            hub = self.project.services.get("hub")
            stopping = self._server_stopping()
            if stopping:  # the next start takes this chat up again (``_resume``)
                self.store.update("session", sid, {"metadata": {"cut_by_restart": True}})
            else:  # they stopped the final report: the chat goes on as any other, with its tools
                self.store.update("session", sid, {"metadata": {"auto_reporting": None, "auto_report_tries": None}})
            self._close_turn(sid, "interrupted", ("interrupted: the server restarted" if getattr(hub, "restart_requested", "")
                                                  else "interrupted: the server stopped") if stopping
                             else "interrupted by the user")
        except Exception as exc:  # noqa: BLE001 - the loop never dies silently
            self._turn_failed(sid, exc)
        finally:
            self.turns.pop(sid, None)
            self._status(sid, "idle")
            self._title(sid)

    def _rested(self, sid: str) -> bool:
        """The watch takes this chat up again after a pause: a timed run, or one whose final report is owed."""
        return (self._timed_root(sid) and not self._held(sid)) or bool(
            (self.project.session(sid).get("metadata") or {}).get("auto_reporting"))

    def _turn_failed(self, sid: str, exc: Exception) -> None:
        from opentrain.app import telemetry

        log.error("turn failed", exc_info=exc)
        telemetry.exception("turn", exc)
        if self.turns.get(sid) is None:  # it never began (an engine that is not there): said, or nobody knows
            self._note(sid, str(exc) or type(exc).__name__, kind="error")
            if not self.project.session(sid).get("parent_id") and not any(
                    m.get("role") == "assistant" and m.get("agent") != "system"
                    for m in self.store.find("message", session_id=sid)):
                self.hold(sid)  # a run that cannot start waits for the person; one under way tries again
        self._close_turn(sid, "error", f"{type(exc).__name__}: {exc}")
        if (meta := self.project.session(sid).get("metadata") or {}).get("auto_reporting"):
            self._reported(sid, meta, failed=True)

    def _reported(self, sid: str, meta: dict[str, Any], failed: bool = False) -> None:
        """The final report's turn ended. Written, it is shown as the run's report card. When the engine failed, the
        watch asks for it again after a pause (``_report_again``), at most once per ``TIMED_PAUSES``; not when the
        person has written since, nor when the engine never answered in this chat: there is nothing to report."""
        from opentrain.kernel import autonomy

        said = [m for m in self.store.find("message", session_id=sid)
                if m.get("role") == "assistant" and m.get("agent") != "system"]
        failed = failed or bool(said and said[-1].get("finish") == "error")
        tries = int(meta.get("auto_report_tries") or 0) + 1
        if (failed and tries <= len(autonomy.TIMED_PAUSES) and any(m.get("finish") not in ("error", None) for m in said)
                and not self.heard.get(sid) and all(i.get("synthetic") for i in self._pending(sid))):
            self.store.update("session", sid, {"metadata": {"auto_report_tries": tries}})
            return
        self.store.update("session", sid, {"metadata": {"auto_reporting": None, "auto_report_tries": None}})
        if said and not failed:
            self.store.update("message", said[-1]["id"], {"auto_report": {
                "minutes": meta.get("auto_minutes"), "scores": _recorded_scores(self.project, sid)}})

    def _report_again(self, sid: str, now: float) -> None:
        """Ask again for a final report its engine failed to write, after a pause, with whatever the turn that
        crashed left in the inbox."""
        from opentrain.kernel import autonomy

        tries = int((self.project.session(sid).get("metadata") or {}).get("auto_report_tries") or 0)
        last = next(iter(self.store.find("message", session_id=sid, newest_first=True, limit=1)), None) or {}
        at = (last.get("time") or {}).get("completed") or (last.get("time") or {}).get("created") or now
        if not tries or self.busy(sid) or now - float(at) < autonomy.TIMED_PAUSES[tries - 1]:
            return
        self.store.update("session", sid, {"metadata": {"idle_turns": 0}})
        self.prompt(sid, autonomy.REPORT_AGAIN, delivery="queue", synthetic=True, hidden=True)

    async def _until_news(self, sid: str) -> None:
        """The turn is over and a call it left running is not: the chat stays at work (its Stop ends the call)
        until the call ends or a message comes."""
        self.turns.pop(sid, None)  # a message now starts a turn of its own
        self.woken[sid] = asyncio.Event()
        woken = asyncio.get_running_loop().create_task(self.woken[sid].wait())
        try:
            await asyncio.wait({woken, *self.left[sid]}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            woken.cancel()
            del self.woken[sid]

    def _close_turn(self, sid: str, finish: str, error: str | None) -> None:
        turn = self.turns.get(sid)
        if turn is None:
            return
        self._flush(turn)
        left = {p["id"] for p in self.left.get(sid, {}).values()}
        for p in self.store.find("part", session_id=sid):
            if p.get("type") == "tool" and p["tool"].get("state") in ("pending", "running") and p["id"] not in left:
                self.store.update("part", p["id"], {"tool": {"state": "error", "error": error or finish,
                                                             "time": {"end": _now()}}})
        if turn.message_id:
            msg = self.store.get("message", turn.message_id) or {}
            self.store.update("message", turn.message_id, {"finish": finish, "error": error,
                                                           "time": {"completed": msg.get("time", {}).get("completed")
                                                                    or _now()}})
        elif error:
            self._note(sid, f"Error: {error}", kind="error")

    def _note_once(self, sid: str, text: str) -> None:
        """A stop note, unless the chat's newest message already says the same (each job result that arrives
        while the chat is stopped would otherwise add one more)."""
        newest = next(iter(self.store.find("message", session_id=sid, newest_first=True, limit=1)), None)
        if newest is not None and newest.get("agent") == "system" and newest.get("error") == text:
            return
        self._note(sid, text, kind="error")

    def _note(self, sid: str, text: str, kind: str = "info") -> None:
        msg = self.store.create("message", {"session_id": sid, "role": "assistant", "agent": "system",
                                            "finish": "error" if kind == "error" else "stop", "error": text if kind == "error" else None,
                                            "time": {"created": _now(), "completed": _now()}})
        self.store.create("part", {"session_id": sid, "message_id": msg["id"], "type": "text", "text": text})

    def resolve_model(self, session: dict[str, Any], agent: Any) -> str:
        from opentrain.kernel import config
        from opentrain.kernel.engines import default_model

        m = session.get("model")
        if isinstance(m, dict) and m.get("ref"):
            return m["ref"]
        if isinstance(m, str) and m:
            return m
        return agent.model or config.load(self.project.directory).get("model") or default_model()

    async def _turn(self, sid: str, person: bool = False, job_news: bool = False) -> None:
        """One turn. ``person``: the person wrote what started it (else a job's result or a reminder did).
        ``job_news``: a job's result is among what started it: a job that ended is progress, so the turn runs
        even at the no-progress limit and starts the count again (the limit is for reminders and warnings)."""
        if person:
            self.store.update("session", sid, {"metadata": {"idle_turns": 0}})
        elif not job_news and (idle := idle_limit.idle_turns(self.project, sid)) >= idle_limit.IDLE_TURNS:
            if not self._timed_root(sid):  # a timed run waits for nobody: the watch wakes it after a pause
                self._note_once(sid, idle_limit.stalled_note(idle))
            return
        elif not job_news and self._held(sid):
            return  # the person stopped the run: a warning or a reminder is kept for the next turn, and starts none
        self.turns.pop(sid, None)  # the turn before is over: what fails before this one begins is not its failure
        before = self._progress_mark(sid)
        try:
            await self._run_turn(sid)
        finally:
            self._untold(sid)  # the turn ended before the model answered a result that carried news
            turn = self.turns.get(sid)
            moved = person or job_news or (turn is not None and turn.job_news) or self._progress_mark(sid) != before
            idle = 0 if moved else idle_limit.idle_turns(self.project, sid) + 1
            self.store.update("session", sid, {"metadata": {"idle_turns": idle, **({"auto_rests": None} if moved else {})}})

    def _progress_mark(self, sid: str) -> tuple:
        """What a turn that made progress changes: the chat's jobs (evals included) and their states (one that
        ends is progress), its completed calls that change state (files, the plan, data and graders, recipes,
        versions put live or registered, comparisons, stops) and its plan's steps."""
        jobs = self.project.services.get("jobs")
        tools = getattr(self.project.services.get("tools"), "tools", {})

        def changed(name: str) -> bool:
            t = tools.get(name.split("__")[-1])
            return t is not None and t.changes_state

        written = sum(1 for p in self.store.find("part", session_id=sid)
                      if p.get("type") == "tool" and (p.get("tool") or {}).get("state") == "completed"
                      and not self._is_end(p) and changed((p.get("tool") or {}).get("name", "")))
        try:
            from opentrain.kernel.plan import show

            plan = show(self.project, sid) or {}
            steps = [(s.get("label"), bool(s.get("skipped"))) for s in plan.get("steps") or []]
            plan_mark = json.dumps([plan.get("goal"), bool(plan.get("approved")), steps], default=str)
        except Exception:  # noqa: BLE001 - no plan to read is no plan change
            plan_mark = ""
        states = sorted((j.get("id") or "", j.get("state") or "") for j in jobs.list(sid)) if jobs is not None else []
        return states, written, plan_mark

    async def _run_turn(self, sid: str) -> None:
        from opentrain.kernel.engines import get as get_provider

        session = self.project.session(sid)
        agents = self.project.services["agents"]
        agent = agents.get(session.get("agent"))
        ref = self.resolve_model(session, agent)
        provider = get_provider(ref)
        turn = Turn(sid)
        self.turns[sid] = turn
        if (session.get("context") or {}).get("model") != ref:  # another model's: it says nothing of this one
            self.store.update("session", sid, {"context": None})
        if getattr(provider, "kind", "step") == "agent":
            try:
                await provider.run_turn(self, turn, agent, ref)
                self._read_by_engine(turn)
                # an engine that runs its own loop (Claude Code, Codex) can stop mid-plan the same way: the
                # reminder goes in as a new message and the engine's session resumes to read it
                while not turn.guard.stop and self._nudge(turn):
                    turn.handed.clear()  # the run that was told them has ended, and settled whether it kept them
                    await provider.run_turn(self, turn, agent, ref)
                    self._read_by_engine(turn)
                if turn.guard.stop:  # every call of a stopped turn is refused: a reminder in it could do nothing
                    self._note(sid, f"Stopped: {turn.guard.reason}.", kind="error")
            finally:
                self._end_calls(turn)
            return
        await self._step_loop(turn, provider, agent, ref)

    def _read_by_engine(self, turn: Turn) -> None:
        """An engine that ended its turn without an error had every call's result."""
        if (self.store.get("message", turn.message_id or "") or {}).get("finish") != "error":
            self._read(turn.session_id)

    @staticmethod
    def _end_calls(turn: Turn) -> None:
        """The provider's turn is over, so nothing is waiting for these calls any more. A proposal or
        question still open in one of them is withdrawn rather than left for the person to answer into
        a turn that no longer exists."""
        for t in list(turn.calls):
            turn.withdrawn.add(t)
            t.cancel()

    async def _step_loop(self, turn: Turn, provider: Any, agent: Any, ref: str) -> None:
        sid = turn.session_id
        model = _model_info(ref)
        from opentrain.kernel.engines import effort_for, reply_tokens

        steps = 0
        # once per turn, stored on the message that started it: earlier turns' lines stay where they are, so the
        # history before this message is unchanged and read from cache
        pin(self.project, sid, turn_state(self.project, sid))
        while True:
            tools = self.tools_for(agent, sid)
            steps += 1
            if steps > 1:
                steer = self._pending(sid, "steer")
                if steer:
                    self._deliver(steer)
                self.heard.pop(sid, None)  # written while the calls ran: in the history already
            reporting = bool((self.project.session(sid).get("metadata") or {}).get("auto_reporting"))
            last = steps >= agent.steps or reporting  # the final report of a timed run: no tools
            extra = [MAX_STEPS_NOTE] if last and not reporting else []
            system = system_prompt(self.project, agent, extra, sid)
            specs = [llm.ToolSpec(t.name, t.description, t.schema) for t in tools]
            size = self._size(sid, ref, system, specs)
            if size > _compact_limit(model) and not turn.too_long:
                dense = size / _estimate(self.history(sid), system, specs)  # how far off the rough count is here
                await self.compact(sid, provider, ref, dense)
                if _estimate(self.history(sid), system, specs) * dense > _compact_limit(model):  # not enough
                    turn.too_long = True
                    self._note(sid, f"This chat is still over {int(_compact_limit(model)):,} tokens with its older "
                                    "messages summarised, because the newest ones are long. The agent goes on; for a "
                                    "clean slate, start a new chat (the project's data, tasks and models stay).")
            history = self.history(sid)
            effort = effort_for(self.project.session(sid), ref)
            req = llm.Request(model=model.id, system=system, messages=history, tools=specs,
                              tool_choice="none" if last else "auto", max_tokens=reply_tokens(model, effort),
                              session=sid, reasoning=effort)
            calls, finish = await self._one_step(turn, provider, req, agent, ref, model)
            if finish != "error":
                self._read(sid)
            if calls:
                await self._run_calls(turn, agent, calls)
            if not calls and finish == "stop" and not last and self._nudge(turn):
                continue  # replied in text with an approved plan unfinished and nothing running: carry on
            if last and not reporting:
                self._timed_continue(sid)
            if not calls or finish in ("error", "length") or last:
                break
            if turn.guard.stop:
                self._note(sid, f"Stopped: {turn.guard.reason}.", kind="error")
                break

    async def _one_step(self, turn: Turn, provider: Any, req: llm.Request, agent: Any, ref: str,
                        model: llm.Model) -> tuple[list[llm.ToolCall], str]:
        sid = turn.session_id
        msg = self.store.create("message", {"session_id": sid, "role": "assistant", "agent": agent.name,
                                            "model": ref, "time": {"created": _now()},
                                            "tokens": {"input": 0, "output": 0}, "cost": 0.0})
        turn.message_id, turn.text_part, turn.text, turn.reasoning_part, turn.reasoning = msg["id"], None, "", None, ""
        calls: list[llm.ToolCall] = []
        usage, finish, error, native = llm.Usage(), "stop", None, None
        attempt = 0
        while True:
            try:
                first = True
                async for ev in provider.stream(req):
                    if first:
                        first = False
                        self.store.update("message", msg["id"], {"time": {"first_token": _now()}})
                    if isinstance(ev, llm.Delta):
                        self._text(turn, ev.text)
                    elif isinstance(ev, llm.Reasoning):
                        self._reason(turn, ev.text)
                    elif isinstance(ev, llm.ToolCall):
                        calls.append(ev)
                    elif isinstance(ev, llm.Usage):
                        usage = ev
                    elif isinstance(ev, llm.Native):
                        native = ev.data
                    elif isinstance(ev, llm.Finish):
                        finish, error = ev.reason, ev.error
                break
            except llm.ProviderError as exc:
                attempt += 1
                if not exc.retryable or attempt > MAX_RETRIES or turn.text or calls:
                    finish, error = "error", str(exc)
                    break
                wait = min(30.0, 2 ** attempt) * (0.75 + 0.5 * (hash(msg["id"]) % 100) / 100)
                self.store.publish("session.status", {"session_id": sid, "status": "retry", "attempt": attempt,
                                                      "wait": wait, "error": str(exc)}, durable=False)
                await asyncio.sleep(wait)
        self._flush(turn)
        cost = usage.cost if usage.cost is not None else model.price(usage)
        self.store.update("message", msg["id"], {
            "finish": finish, "error": error, "native": native, "cost": cost,
            "tokens": {"input": usage.input, "output": usage.output, "cache_read": usage.cache_read,
                       "cache_write": usage.cache_write},
            "time": {"completed": _now()}})
        self._account(sid, msg["id"], usage, cost)
        self.context_used(sid, usage.input + usage.cache_read + usage.cache_write, int(_compact_limit(model)))
        if error and not calls:
            log.info("step ended with error: %s", error)
        return calls, finish

    def context_used(self, sid: str, used: int, window: int | None) -> None:
        """How full the agent's context is after its latest model call (what that call read), out of ``window``: the
        size near which older messages are summarised, which can be far below what the model could hold. The chat's
        context meter. A call that reports nothing leaves the last reading."""
        if used <= 0:
            return
        model = (self.store.get("message", self.turns[sid].message_id or "") or {}).get("model")
        self.store.update("session", sid, {"context": {"used": int(used), "window": int(window or 0) or None,
                                                       "model": model}})

    def compacted(self, turn: Turn, before: int, after: int | None = None, retell: str = "") -> None:
        """An engine that runs its own loop replaced its older messages with a summary (``before`` and ``after``: the
        tokens it held). ``retell``: that engine's id when its summary may drop the person's own words (Claude Code's
        does): they go to it once more, with the result of its next call (``_news``) or with its next prompt."""
        self._flush(turn)
        self.store.create("part", {"session_id": turn.session_id, "message_id": turn.message_id, "type": "compaction",
                                   "before": before, "after": after})
        self.store.publish("session.status", {"session_id": turn.session_id, "status": "compacting"}, durable=False)
        if retell:
            self.store.update("session", turn.session_id, {"metadata": {"retell": retell}})

    def retold(self, sid: str, engine: str, prompt: list[str] | None = None) -> str:
        """What ``engine`` is told again after its own summary, or "": the goal and the plan, and what the person wrote
        and answered, in order. Once, but again with the next prompt when the agent is not known to have read it
        (``_read``). ``prompt``: it goes with a prompt that holds these messages itself."""
        session = self.project.session(sid)
        meta = session.get("metadata") or {}
        if engine not in (meta.get("retell"), meta.get("retold") if prompt is not None else None):
            return ""
        self.store.update("session", sid, {"metadata": {"retell": None, "retold": engine}})
        lines = [self._standing(sid)]
        for m in self.project.messages(sid):
            if m["role"] == "user" and m["id"] not in (prompt or ()):
                lines.append("The person wrote:\n" + "\n".join(p["text"] for p in m["parts"] if p.get("text")))
            lines += [f"You asked ({p['tool']['name']}): {json.dumps(p['tool'].get('input'), ensure_ascii=False)}\n"
                      f"The answer: {p['tool'].get('output')}" for p in m["parts"] if _answered(p)]
        # about an eighth of a small window at most (2 characters a token): more would soon fill it again
        limit = min(RETOLD_CHARS, ((session.get("context") or {}).get("window") or RETOLD_CHARS * 4) // 4)
        return (f"<system-reminder>\n{RETOLD}\n\n" + clip("\n\n".join(x for x in lines if x), limit)
                + "\n</system-reminder>")

    def _account(self, sid: str, mid: str, usage: llm.Usage, cost: float) -> None:
        s = self.project.session(sid)
        tok = s.get("tokens") or {}
        # every billing type is kept: cache writes cost more than plain input (1.25x, or 2x on the 1-hour TTL)
        # and are often the largest part of a long chat's bill
        self.store.update("session", sid, {"cost": round((s.get("cost") or 0.0) + cost, 6),
                                           "tokens": {"input": tok.get("input", 0) + usage.input,
                                                      "output": tok.get("output", 0) + usage.output,
                                                      "cache_read": tok.get("cache_read", 0) + (usage.cache_read or 0),
                                                      "cache_write": tok.get("cache_write", 0) + (usage.cache_write or 0),
                                                      "requests": tok.get("requests", 0) + (usage.requests or 0)}})

    # ------------------------------------------------------------------ parts

    def _text(self, turn: Turn, delta: str) -> None:
        if turn.text_part is None:
            p = self.store.create("part", {"session_id": turn.session_id, "message_id": turn.message_id,
                                           "type": "text", "text": "", "time": {"created": _now()}})
            turn.text_part, turn.text = p["id"], ""
        turn.text += delta
        self.store.publish("part.delta", {"session_id": turn.session_id, "message_id": turn.message_id,
                                          "part_id": turn.text_part, "field": "text", "delta": delta}, durable=False)

    def _reason(self, turn: Turn, delta: str) -> None:
        if turn.reasoning_part is None:
            p = self.store.create("part", {"session_id": turn.session_id, "message_id": turn.message_id,
                                           "type": "reasoning", "text": "", "time": {"created": _now()}})
            turn.reasoning_part, turn.reasoning = p["id"], ""
        turn.reasoning += delta
        self.store.publish("part.delta", {"session_id": turn.session_id, "message_id": turn.message_id,
                                          "part_id": turn.reasoning_part, "field": "text", "delta": delta},
                           durable=False)

    def _flush(self, turn: Turn) -> None:
        """Make streamed text durable and close the open text parts (a tool call splits text)."""
        if turn.text_part:
            self.store.update("part", turn.text_part, {"text": turn.text, "time": {"end": _now()}})
        if turn.reasoning_part:
            self.store.update("part", turn.reasoning_part, {"text": turn.reasoning, "time": {"end": _now()}})
        turn.text_part, turn.text, turn.reasoning_part, turn.reasoning = None, "", None, ""

    # ------------------------------------------------------------------ tools

    def tools_for(self, agent: Any, sid: str | None = None) -> list[Any]:
        """The tools this turn offers: the same fixed set on every turn (``opentrain.ot``), narrowed only by
        what the agent's permissions allow."""
        return self.project.services["tools"].for_agent(agent, self.project.services.get("permissions"))

    async def _run_calls(self, turn: Turn, agent: Any, calls: list[llm.ToolCall]) -> None:
        resolved = [self._resolve(c.name, c.input) for c in calls]
        parts = [self._tool_part(turn, n, a, c.id, called) for c, (n, a, called, _) in zip(calls, resolved)]
        await asyncio.gather(*(self._attend(turn, p, partial(self._execute, turn, agent, n, a, c.id, p, error=err))
                               for c, (n, a, _, err), p in zip(calls, resolved, parts)))

    def _start_call(self, turn: Turn, part: dict[str, Any], call: Callable[[], Any]) -> asyncio.Task:
        """Start a call of the turn. The calls of one reply run at once, except that a call waits for those written
        before it that may change something (``opentrain.ot.SIDE_BY_SIDE`` are the ones that do not): an edit has
        ended before the job written after it starts. Called in the order the agent wrote them."""
        from opentrain.ot import SIDE_BY_SIDE

        before = list(turn.changing)

        async def in_order() -> ToolResult:
            if before:
                turn.held.add(part["id"])
                try:
                    await asyncio.wait(before)
                except asyncio.CancelledError:
                    self.store.update("part", part["id"], {"tool": {"state": "error", "error": "interrupted",
                                                                    "time": {"end": _now()}}})
                    raise
                finally:
                    turn.held.discard(part["id"])
                self.store.update("part", part["id"], {"tool": {"time": {"start": _now()}}})
            return await call()

        task = asyncio.get_running_loop().create_task(in_order())
        if part["tool"]["name"] not in SIDE_BY_SIDE:
            turn.changing[task] = None
            task.add_done_callback(lambda t: turn.changing.pop(t, None))
        return task

    async def _not_run(self, part: dict[str, Any], said: str, task: asyncio.Task | None = None) -> ToolResult:
        """The person wrote before this call began (``task``: it waited for an earlier one): it does not run."""
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        told = (f"Not run yet: the person wrote to you{f': {said}' if said else ''}. Answer them now; then make this "
                f"{part['tool']['name']} call again if it is still needed.")
        self.store.update("part", part["id"], {"tool": {"state": "error", "error": "not run: you wrote first",
                                                        "told": told, "time": {"end": _now()}}})
        return ToolResult(told, metadata={"error": True})

    async def _attend(self, turn: Turn, part: dict[str, Any], call: Callable[[], Any]) -> None:
        """Run one call of the turn until it ends, or until the person writes while it runs."""
        task = self._start_call(turn, part, call)
        try:
            if await self._written_over(turn, task):
                if part["id"] in turn.held:
                    await self._not_run(part, "", task)
                else:
                    self._leave_running(turn, task, part)
        except asyncio.CancelledError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise

    @staticmethod
    async def _written_over(turn: Turn, task: asyncio.Task) -> bool:
        """Wait for a call. True when the person wrote first: it still runs."""
        turn.calls.add(task)
        task.add_done_callback(turn.calls.discard)
        if turn.interjected is None:
            turn.interjected = asyncio.Event()
        turn.interjected.clear()
        heard = asyncio.get_running_loop().create_task(turn.interjected.wait())
        try:
            done, _ = await asyncio.wait({task, heard}, return_when=asyncio.FIRST_COMPLETED)
            return task not in done
        finally:
            heard.cancel()

    def _resolve(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any] | None,
                                                                   str | None]:
        """A verb call (``opentrain.ot``) -> the operation it runs: (name, arguments, the call as the model made
        it, or None for a plain tool, and why the call cannot run, or None)."""
        from opentrain.ot import resolve

        t = self.project.services["tools"].tools.get(name)
        if t is None or t.actions is None:
            return name, args, None, None
        called = {"name": name, "input": args}
        try:
            inner, inner_args = resolve(name, args, t.actions)
        except ToolError as exc:
            return name, args, called, str(exc)
        return inner, inner_args, called, None

    def _tool_part(self, turn: Turn, name: str, args: dict[str, Any], call_id: str,
                   called: dict[str, Any] | None = None) -> dict[str, Any]:
        """A tool call's part, under the operation it runs; ``called`` keeps the verb call the model made, which
        is what its history shows it."""
        self._flush(turn)
        tool = {"name": name, "call_id": call_id, "input": args, "state": "running", "time": {"start": _now()}}
        if called is not None:
            tool["called"] = called
        return self.store.create("part", {"session_id": turn.session_id, "message_id": turn.message_id,
                                          "type": "tool", "tool": tool})

    async def _execute(self, turn: Turn, agent: Any, name: str, args: dict[str, Any], call_id: str,
                       part: dict[str, Any], error: str | None = None,
                       begin: Callable[[], None] | None = None) -> ToolResult:
        """Run one call, record it on its part, and hand over the job news that came meanwhile with its result."""
        return self._news(turn, part["id"], await self._call(turn, agent, name, args, call_id, part, error, begin))

    async def _call(self, turn: Turn, agent: Any, name: str, args: dict[str, Any], call_id: str,
                    part: dict[str, Any], error: str | None, begin: Callable[[], None] | None) -> ToolResult:
        ctx = ToolContext(self.project, turn.session_id, turn.message_id or "", call_id, agent, part_id=part["id"],
                          loop=asyncio.get_running_loop())
        if turn.guard.root is None:
            turn.guard.root = getattr(self.project, "directory", None)
        refused = turn.guard.refusal(name, args)
        if not refused and self._out_of_time(turn.session_id):
            from opentrain.kernel import autonomy

            refused = autonomy.OUT_OF_TIME
        if not refused and not error:
            error = self._call_refused(turn.session_id, name, args)
        if error and not refused:  # a call the verb layer could not resolve failed all the same: the guard
            refused = error  # counts it, or a model that repeats it is never stopped (707 times on 2026-12-08)
            if note := self._failed(turn, name, args, error):
                refused = f"{error}\n\n{note}"
        if refused:
            self.store.update("part", part["id"], {"tool": {"state": "error", "error": refused, "time": {"end": _now()}}})
            return ToolResult(refused, metadata={"error": True})
        title = None

        def completed(result: ToolResult) -> None:
            self.store.update("part", part["id"], {"tool": {"state": "completed", "output": result.output, "error": None,
                                                            "title": result.title or title,
                                                            "metadata": result.metadata, "time": {"end": _now()}}})

        def late(ending: asyncio.Task) -> None:  # stopped, but its thread was not: the record says what it did
            def done(_: asyncio.Task) -> None:
                self.ending.pop(part["id"], None)
                if ending.cancelled() or self.store.get("part", part["id"]) is None:
                    return
                if exc := ending.exception():
                    self.store.update("part", part["id"], {"tool": {"error": speak(str(exc)) or type(exc).__name__}})
                    return
                res = ending.result()
                completed(ToolResult(speak(res.output), title=res.title, metadata=res.metadata))

            self.ending[part["id"]] = ending
            ending.add_done_callback(done)

        try:
            tool = self.project.services["tools"].get(name)
            perms = self.project.services.get("permissions")
            if perms is not None and perms.hidden(agent, name):
                raise ToolError(f"the {agent.name} agent cannot use `{name}`; use one of the tools in your list")
            title = tool.title(args) if tool.title else None
            if title:
                self.store.update("part", part["id"], {"tool": {"title": title}})
            result = await run(tool, ctx, args, begin, late)
            if not tool.verbatim:  # its own words name operations: say them as verbs
                result = ToolResult(speak(result.output), title=result.title, metadata=result.metadata)
            md = result.metadata
            exited_ok = not (md.get("error") or md.get("exit") or md.get("timed_out"))
            if md.get("error") or (md.get("wall") and not exited_ok):  # a wall: a command that failed on a key
                note = self._failed(turn, name, args, result.output)
            elif md.get("waited"):
                turn.guard.waited()
                note = None
            else:
                note = turn.guard.record(name, args, result.output, failed=False)
                if md.get("wall"):  # a refused key in the output of a command that exited 0: the routes, as a hint
                    from opentrain.kernel import walls

                    if (kind := walls.wall(result.output)) and kind not in turn.walls:
                        turn.walls.add(kind)
                        note = "\n\n".join(x for x in (note, walls.hint(result.output)) if x)
            if note:  # a cycle, a failure streak or a wall: the reminder rides on its result, in the chat too
                result = ToolResult(f"{result.output}\n\n{note}", title=result.title, metadata=result.metadata)
            completed(result)
        except asyncio.CancelledError:
            self.store.update("part", part["id"], {"tool": {"state": "error", "error": "interrupted",
                                                            "time": {"end": _now()}}})
            raise
        except Exception as exc:  # noqa: BLE001 - any tool failure goes back to the model as its result
            msg = speak(str(exc)) if isinstance(exc, ToolError) else f"{type(exc).__name__}: {exc}"
            if note := self._failed(turn, name, args, msg):
                msg = f"{msg}\n\n{note}"
            self.store.update("part", part["id"], {"tool": {"state": "error", "error": msg, "time": {"end": _now()}}})
            result = ToolResult(msg, metadata={"error": True})
        return result

    def _call_refused(self, sid: str, name: str, args: dict[str, Any]) -> str | None:
        """After the person's Stop an autonomous run starts nothing new: no job, paid or said to be free, no
        subagent, no change to what is live, no paid launch in a shell. Its approvals are the mode's own, so they do
        not outlive the Stop."""
        from opentrain.kernel import autonomy
        from opentrain.kernel.tools.command import paid_launch
        from opentrain.ot import COSTLY

        starts = name in COSTLY - autonomy.STOPS or (name == "shell" and paid_launch(str(args.get("command") or "")))
        return autonomy.HELD if starts and self._held(sid) else None

    def _failed(self, turn: Turn, name: str, args: dict[str, Any], error: str) -> str | None:
        """A failed call, recorded with the guard. What rides on its result: the guard's note (a cycle, a streak
        of the same failure), and when the failure is a missing key, tool or dependency (shell output included,
        ``walls.shell_wall``), the other routes this machine has (``walls.hint``), once per kind of wall per turn.
        Advice only: nothing is refused for it."""
        from opentrain.kernel import walls

        notes = [turn.guard.record(name, args, error, failed=True)]
        kind = walls.wall(error)
        if kind and kind not in turn.walls:
            turn.walls.add(kind)
            notes.append(walls.hint(error))
        if turn.guard.streak_hits:
            hits, turn.guard.streak_hits = turn.guard.streak_hits, []
            self._record_streaks(turn.session_id, hits)
        return "\n\n".join(n for n in notes if n) or None

    def _record_streaks(self, sid: str, hits: list[dict[str, Any]]) -> None:
        """Keep a failure streak in the chat's record (``failure_streaks``, the newest 20)."""
        try:
            session = self.store.get("session", sid) or {}
            kept = list((session.get("metadata") or {}).get("failure_streaks") or [])
            kept += [{**h, "at": _now()} for h in hits]
            self.store.update("session", sid, {"metadata": {"failure_streaks": kept[-20:]}})
        except Exception:  # noqa: BLE001 - the note reached the agent either way
            log.warning("could not record a failure streak in %s", sid, exc_info=True)

    def _hand_over(self, sid: str) -> str:
        """What the person wrote during this turn and the agent has not had yet, as one quoted line; those
        messages are marked as handed over (an agent provider must not get them again as a new prompt)."""
        items = self.heard.pop(sid, None) or []
        for i in self._pending(sid, "steer"):  # written while the engine was still starting, with no call to hear it
            if not i.get("synthetic"):
                self._deliver([i])
                items.append((i["text"], (self.store.get("inbox", i["id"]) or {}).get("message_id")))
        for text, mid in items:
            if mid:
                self.store.update("message", mid, self._answered(sid))
                if sid in self.turns:
                    self.turns[sid].handed.append((mid, text))
        return " ".join(f'"{t}"' for t, _ in items)

    async def external_tool_call(self, sid: str, name: str, args: dict[str, Any], call_id: str,
                                 repeat_id: str | None = None) -> ToolResult:
        """A tool call from an agent provider (through the MCP bridge), recorded in the current turn. A costly call
        made again through the bridge runs once (``Repeats``, ``repeat_id``)."""
        op, op_args = self._resolve(name, args)[:2]
        key = Repeats.key(sid, op, op_args, repeat_id)
        return await self.repeats.once(key, lambda: self._external_tool_call(sid, name, args, call_id, key),
                                       Repeats.key(sid, op, op_args, ""))

    async def _external_tool_call(self, sid: str, name: str, args: dict[str, Any], call_id: str,
                                  key: str | None) -> ToolResult:
        turn = self.turns.get(sid)
        if turn is None or turn.message_id is None:
            raise ToolError("no turn is running in this session")
        agent = self.project.services["agents"].get(self.project.session(sid).get("agent"))
        name, args, called, error = self._resolve(name, args)
        part = self._tool_part(turn, name, args, call_id, called)
        if not turn.calls:  # a call made after the others ended: their results were read
            self._read(sid)
        said = self._hand_over(sid)
        if said:  # the person wrote since the last call: they come first, and this call has not run
            return await self._not_run(part, said)
        task = self._start_call(turn, part, partial(self._execute, turn, agent, name, args, call_id, part, error=error,
                                                    begin=lambda: self.repeats.begin(key)))
        try:
            if await self._written_over(turn, task):
                if part["id"] in turn.held:
                    return await self._not_run(part, self._hand_over(sid), task)
                return self._leave_running(turn, task, part, key, self._hand_over(sid))
            return task.result()
        except asyncio.CancelledError:
            task.cancel()
            if task not in turn.withdrawn:  # our caller was cancelled: pass it on
                raise
            msg = "the turn ended before this finished"
            # the task may have been cancelled before it ran, so its own cleanup never closed the part
            if ((self.store.get("part", part["id"]) or {}).get("tool") or {}).get("state") != "completed":
                self.store.update("part", part["id"], {"tool": {"state": "error", "error": msg, "time": {"end": _now()}}})
            return ToolResult(msg, metadata={"error": True})

    async def outside_call(self, name: str, args: dict[str, Any], repeat_id: str | None = None) -> ToolResult:
        """A tool call from an agent outside OpenTrain (``opentrain mcp``), recorded as one message in
        the project's "outside" session so the web app shows it like any other step. A costly call made again
        runs once (``Repeats``)."""
        op, op_args = self._resolve(name, args)[:2]
        key = Repeats.key("outside", op, op_args, repeat_id)
        return await self.repeats.once(key, lambda: self._outside_call(name, args, key),
                                       Repeats.key("outside", op, op_args, ""))

    async def _outside_call(self, name: str, args: dict[str, Any], key: str | None) -> ToolResult:
        sid = self.outside_session()
        agent = self.project.services["agents"].get("outside")
        call_id = f"out_{uuid.uuid4().hex[:16]}"
        msg = self.store.create("message", {"session_id": sid, "role": "assistant", "agent": "outside",
                                            "model": "outside", "time": {"created": _now()},
                                            "tokens": {"input": 0, "output": 0}, "cost": 0.0})
        turn = Turn(session_id=sid, message_id=msg["id"])
        name, args, called, error = self._resolve(name, args)
        part = self._tool_part(turn, name, args, call_id, called)
        try:
            res = await self._execute(turn, agent, name, args, call_id, part, error=error,
                                      begin=lambda: self.repeats.begin(key))
            res.output = OUTSIDE_WAIT.sub("It runs on the OpenTrain server: wait for it with `jobs wait` (training and "
                                          "cold starts take minutes).", res.output)
            return res
        finally:
            self.store.update("message", msg["id"], {"finish": "stop", "time": {"completed": _now()}})
            self.store.update("session", sid, {"time": {"updated": _now()}})

    def outside_session(self) -> str:
        for s in self.project.sessions():
            if (s.get("metadata") or {}).get("outside"):
                return s["id"]
        return self.project.create_session(title="Claude Code (attached)", agent="outside",
                                           metadata={"outside": True})["id"]

    # ------------------------------------------------------------------ history

    def window(self, sid: str) -> list[dict[str, Any]]:
        """Store messages the model sees: the last compaction summary, the messages it kept, and
        everything after it."""
        msgs = self.project.messages(sid)
        idx = max((i for i, m in enumerate(msgs) if m["role"] == "compaction" and m.get("finish") == "stop"),
                  default=None)
        if idx is None:
            return msgs
        kept = msgs[idx]["kept_ids"]
        return [msgs[idx]] + [m for m in msgs[:idx] if m["id"] in kept] + msgs[idx + 1:]

    def history(self, sid: str) -> list[dict[str, Any]]:
        return neutral(self.window(sid))

    def _size(self, sid: str, ref: str, system: str, specs: list[llm.ToolSpec]) -> int:
        """Tokens the next request will read: what the model's latest call read and wrote, by its own count, and a
        rough count of what came since. Only with no such call since the last compaction is all of it rough: a rough
        count misses what a picture or kept thinking takes."""
        msgs = self.window(sid)
        since = msgs[0]["time"]["created"] if msgs and msgs[0]["role"] == "compaction" else 0
        for i in range(len(msgs) - 1, -1, -1):
            m, t = msgs[i], msgs[i].get("tokens") or {}
            read = t.get("input", 0) + t.get("cache_read", 0) + t.get("cache_write", 0)
            if m["role"] != "assistant" or not read:
                continue
            if m.get("model") != ref or m["time"]["created"] < since:
                break
            results = [x for x in neutral([m]) if x["role"] == "tool"]  # what it wrote itself is counted in its output
            return read + t.get("output", 0) + _estimate(results + neutral(msgs[i + 1:]))
        return _estimate(neutral(msgs), system, specs)

    async def compact(self, sid: str, provider: Any, ref: str, dense: float = 1.0) -> None:
        """Summarise older messages into one compaction message. Kept word for word: the person's first
        message and their latest, every question or proposal the person answered (with the answer), and the most recent
        messages, as many as take half of what the chat is kept under (``dense``: the tokens the model counts for
        one of the rough count), so there is room to work before the next one; the chat's goal and plan head the
        summary, so none of them is paraphrased away."""
        msgs = self.window(sid)
        recent = msgs[-KEEP_RECENT:]
        while len(recent) > 1 and _estimate(neutral(recent)) * dense > _compact_limit(_model_info(ref)) / 2:
            recent = recent[1:]
        before = msgs[:-len(recent)]
        if len(before) <= 1:
            return
        pinned = {m["id"] for m in before if _pinned(m)}
        asked = [m["id"] for m in self.project.messages(sid) if m["role"] == "user"]
        pinned |= {*asked[:1], *asked[-1:]}
        old = [m for m in before if m["id"] not in pinned and m["role"] != "compaction"]
        earlier = [m for m in before if m["role"] == "compaction"]
        if not old:
            return
        # no replay data (thinking blocks, signatures): the summary is of what was said and done
        transcript = json.dumps([{k: v for k, v in m.items() if k != "native"} for m in neutral(earlier + old)],
                                default=str)
        chunks = [transcript[i:i + COMPACT_CHARS] for i in range(0, len(transcript), COMPACT_CHARS)]
        self.store.publish("session.status", {"session_id": sid, "status": "compacting"}, durable=False)
        model, spent = _model_info(ref), llm.Usage(cost=0.0)
        text, why = "", ""
        try:
            for n, chunk in enumerate(chunks):  # a long transcript goes in parts, each folded into the summary
                if n:
                    chunk = (f"The summary so far:\n\n{text}\n\nPart {n + 1} of {len(chunks)} of the transcript, "
                             f"which goes on from there:\n\n{chunk}")
                req = llm.Request(model=ref.split("/", 1)[1], system=SUMMARY_PROMPT, max_tokens=SUMMARY_TOKENS,
                                  session=sid, reasoning="minimal",
                                  messages=[{"role": "user", "content": [{"type": "text", "text": chunk}]}])
                part, why = await self._summarise(provider, req, model, spent)
                if not part:
                    break
                text = part
        finally:
            self._account(sid, "", spent, spent.cost or 0.0)  # what the summary calls cost, even when they fail
        if why:  # the model gave no summary: one is written from the transcript itself, so the turn goes on
            log.warning("compaction of %s fell back to a transcript digest: %s", sid, why)
            text = _digest(neutral(earlier + old), text)
        head = self._standing(sid)
        msg = self.store.create("message", {"session_id": sid, "role": "compaction", "time": {"created": _now()},
                                            "cost": round(spent.cost or 0.0, 6),
                                            "tokens": {"input": spent.input, "output": spent.output,
                                                       "cache_read": spent.cache_read,
                                                       "cache_write": spent.cache_write}})
        self.store.create("part", {"session_id": sid, "message_id": msg["id"], "type": "text",
                                   "text": f"{head}\n\n{text}" if head else text})
        kept = [m["id"] for m in msgs if m["id"] in pinned] + [m["id"] for m in recent]
        self.store.update("message", msg["id"], {"finish": "stop", "time": {"completed": _now()}, "kept_ids": kept})

    @staticmethod
    async def _summarise(provider: Any, req: llm.Request, model: llm.Model,
                         spent: llm.Usage) -> tuple[str, str]:
        """One summary call, tried again once if it fails or comes back empty. Returns the summary and, when there
        is none, why. Reasoning text is never taken as the summary (it may be musing, not a summary): with no answer
        text the caller writes one from the transcript (``_digest``). What every try cost is added to ``spent``."""
        why = ""
        for _ in range(SUMMARY_TRIES):
            text, usage, finish, failed = "", None, None, ""
            try:
                async for ev in provider.stream(req):
                    if isinstance(ev, llm.Delta):
                        text += ev.text
                    elif isinstance(ev, llm.Usage):
                        usage = ev
                    elif isinstance(ev, llm.Finish):
                        finish = ev
            except llm.ProviderError as exc:
                failed = str(exc)
            if usage is not None:
                spent.input += usage.input
                spent.output += usage.output
                spent.cache_read += usage.cache_read
                spent.cache_write += usage.cache_write
                spent.cost = (spent.cost or 0.0) + (usage.cost if usage.cost is not None else model.price(usage))
            if not failed and finish is not None and finish.reason == "error":
                failed = finish.error or "the model returned an error"
            if not failed and text.strip():
                return text, ""
            why = failed or "the summary came back empty"
            if failed and req.reasoning:  # the next try asks plainly, in case the thinking setting was the trouble
                req = dataclasses.replace(req, reasoning="")
        return "", why

    def _standing(self, sid: str) -> str:
        """What holds for the whole chat, stated above a summary: its goal and its plan as it stands."""
        lines = []
        try:
            from opentrain.kernel.plan import root_session, show

            goal = ((self.project.session(root_session(self.project, sid)) or {}).get("metadata") or {}).get("goal")
            plan = show(self.project, sid)
            if goal:
                lines.append(f"The chat's goal: {goal}")
            if plan:
                if plan.get("goal") and plan["goal"] != goal:
                    lines.append(f"The plan's goal: {plan['goal']}")
                steps = "; ".join(f"{s['label']} ({'dropped' if s.get('skipped') else s.get('state')})"
                                  for s in plan["steps"] if not s.get("of"))
                lines.append(f"The plan ({'approved' if plan.get('approved') else 'not approved yet'}): {steps}")
        except Exception:  # noqa: BLE001 - the summary still stands without it
            pass
        return "\n".join(lines)

    def _title(self, sid: str) -> None:
        s = self.store.get("session", sid)
        if not s or s.get("title") not in (None, "", "New session"):
            return
        for m in self.project.messages(sid):
            if m["role"] == "user":
                text = " ".join(p.get("text", "") for p in m["parts"] if p["type"] == "text").strip()
                if text:
                    first = text.splitlines()[0]
                    self.store.update("session", sid, {"title": first[:60] + ("…" if len(first) > 60 else "")})
                return


COMPACT_CHARS = 400_000
"""The most transcript sent to the summarizer in one call; a longer one goes in parts, none left out."""

SUMMARY_PROMPT = ("Summarise this OpenTrain session for its own continuation. Keep: the user's goal and constraints, "
                  "decisions made, tasks/runs/jobs/versions with their ids and results, money spent, open problems, "
                  "and the next step. Be specific and terse. A long transcript comes in parts: then you are given "
                  "the summary so far and the next part, and you write one summary of everything.")

ANSWERED_TOOLS = ("question", "propose", "key_request")
"""Tools whose result is the person's own answer: kept word for word through a compaction."""


RETOLD = ("Your older messages were summarised. This is what holds for the chat and what the person wrote in it, word "
          "for word and oldest first: a later message can change an earlier one. Nothing here is a new request.")
RETOLD_CHARS = 90_000
"""The most of them sent again: with the longest result of a call it stays under ``tool.ENGINE_CHARS``."""


def _pinned(m: dict[str, Any]) -> bool:
    """A message a compaction keeps as it is: the person's answer to something they were asked."""
    if m["role"] == "user" and m.get("answered_in_turn"):
        return True
    return m["role"] == "assistant" and any(map(_answered, m.get("parts", [])))


def _answered(p: dict[str, Any]) -> bool:
    return (p.get("type") == "tool" and p["tool"].get("name") in ANSWERED_TOOLS
            and p["tool"].get("state") == "completed")


def neutral(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Store messages (with parts) as provider-neutral messages."""
    out: list[dict[str, Any]] = []
    for m in msgs:
        texts = [p["text"] for p in m["parts"] if p["type"] == "text" and p.get("text")]
        state = [{"type": "text", "text": m["state"]}] if m.get("state") else []  # the turn's state line
        if m["role"] == "compaction":
            out.append({"role": "user", "content": [{"type": "text", "text":
                        "Summary of the conversation so far (older messages were compacted):\n\n" + "\n".join(texts)},
                        *state]})
        elif m["role"] == "user":
            out.append({"role": "user", "content": [{"type": "text", "text": "\n".join(texts) or "(empty)"}, *state]})
        elif m["role"] == "synthetic":
            if m.get("answered_in_turn"):  # it came with a call's result (``Runner._news``), which holds its words
                continue
            out.append({"role": "user", "content": [{"type": "text", "text":
                        "<system-reminder>\n" + "\n".join(texts) + "\n</system-reminder>"}, *state]})
        elif m["role"] == "assistant" and m.get("agent") != "system":
            content: list[dict[str, Any]] = []
            results: list[dict[str, Any]] = []
            for p in m["parts"]:
                if p["type"] == "text" and p.get("text"):
                    content.append({"type": "text", "text": p["text"]})
                elif p["type"] == "tool":
                    t = p["tool"]
                    asked = t.get("called") or t  # a verb call: the model sees the call it made
                    content.append({"type": "tool_call", "id": t["call_id"], "name": asked["name"],
                                    "input": asked["input"]})
                    state = "completed" if t.get("told") else t.get("state")  # left running: its result came later
                    output = t.get("told") or t.get("output") if state == "completed" else f"Error: {t.get('error') or state}"
                    image = ((t.get("metadata") or {}).get("image") or {}).get("path") if state == "completed" else None
                    results.append({"type": "tool_result", "id": t["call_id"], "output": output or "",
                                    "is_error": state != "completed", **({"image": image} if image else {})})
            if not content:
                continue
            native = m.get("native")
            out.append({"role": "assistant", "content": content, **({"native": native} if native else {})})
            if results:
                out.append({"role": "tool", "content": results})
    return out


def _digest(msgs: list[dict[str, Any]], summary: str = "") -> str:
    """A summary written without the model, from the transcript itself: what was summarised before, then the
    messages from the latest back, each cut short, as many as fit. Used when the model gave no summary, so a
    compaction never ends the turn."""
    lines: list[str] = []
    for m in msgs:
        for c in m.get("content") or []:
            if c.get("type") == "text" and c.get("text"):
                lines.append(f"[{m['role']}] {_cut(c['text'], DIGEST_LINE)}")
            elif c.get("type") == "tool_call":
                lines.append(f"[call {c.get('name')}] {_cut(json.dumps(c.get('input'), default=str), DIGEST_LINE)}")
            elif c.get("type") == "tool_result":
                lines.append(f"[{'error' if c.get('is_error') else 'result'}] "
                             f"{_cut(str(c.get('output') or ''), DIGEST_LINE)}")
    kept, size = [], 0
    for line in reversed(lines):  # the latest first: what the chat was doing last matters most
        if size + len(line) > DIGEST_CHARS:
            break
        kept.append(line)
        size += len(line) + 1
    kept.reverse()
    head = ("(The model gave no summary, so this one was written from the transcript: older messages, "
            "each cut short" + (f", {len(lines) - len(kept)} of the earliest left out" if len(kept) < len(lines)
                                else "") + ".)")
    parts = [head]
    if summary:
        parts.append(f"Summary of the first parts of the transcript:\n{summary}")
    parts.append("\n".join(kept))
    return "\n\n".join(parts)


def _cut(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " …"


def _model_info(ref: str) -> llm.Model:
    from opentrain.kernel.engines import model_info

    return model_info(ref)


def _estimate(history: list[dict[str, Any]], system: str = "", tools: list[llm.ToolSpec] | None = None) -> int:
    """Rough tokens a request will read: the system prompt, the tool definitions and the history (without replay
    data such as thinking signatures, which would count many times what they cost)."""
    sent = [{k: v for k, v in m.items() if k != "native"} for m in history]
    specs = [[t.name, t.description, t.schema] for t in tools or []]
    return (len(system) + len(json.dumps(specs, default=str)) + len(json.dumps(sent, default=str))) // 4
