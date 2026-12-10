"""Questions from the engine to the user: the ``question`` tool waits here for an answer.

A question is a durable object (so a client that connects later still sees it) and an awaitable
the tool blocks on. Clients answer through ``POST /api/session/{sid}/question/{qid}/reply``.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

from opentrain.kernel.tool import ToolContext, ToolError


class InTheirWords(Exception):
    """The person answered by writing a message instead of picking an option."""

    def __init__(self, text: str):
        super().__init__(text)
        self.text = text


class TimedOut(Exception):
    """Nobody answered in the window; ``answers`` are the recommended ones, taken instead. ``autonomous``: taken
    at once, because the chat is in autonomous mode."""

    def __init__(self, answers: list[list[str]], autonomous: bool = False):
        super().__init__("no answer in time")
        self.answers = answers
        self.autonomous = autonomous


def _after_wait(project: Any, sid: str) -> None:
    runner = project.services.get("runner")
    if runner is not None:
        runner.status_after_wait(sid)
    else:
        project.store.publish("session.status", {"session_id": sid, "status": "busy"}, durable=False)


def answer_window() -> float:
    """How long a question waits before the agent goes on with its recommendation (seconds)."""
    try:
        return max(0.5, float(os.environ.get("OPENTRAIN_QUESTION_WINDOW", "600")))
    except ValueError:
        return 600.0


class Questions:
    """A question never blocks the work for long: each open question carries the agent's recommended
    answer, and when nobody answers within the window the agent goes on with it (and says so)."""

    def __init__(self, project: Any):
        self.project = project
        self.waiting: dict[str, asyncio.Future] = {}
        for q in project.store.find("question"):  # questions orphaned by a restart
            if q.get("status") == "pending":
                project.store.update("question", q["id"], {"status": "cancelled"})

    async def ask(self, ctx: ToolContext, questions: list[dict[str, Any]]) -> tuple[list[list[str]], list[bool]]:
        """The answers, and for each question whether it was decided by its default without asking.

        A question with a default is a choice the agent could make: it is taken at once and never shown,
        so the person only ever sees what only they can answer."""
        if not questions:
            raise ToolError("ask at least one question")
        for q in questions:
            if not q.get("question") or not isinstance(q.get("options"), list) or not q["options"]:
                raise ToolError("each question needs text and at least one option")
            if q.get("default") is not None and q["default"] not in q["options"]:
                raise ToolError(f"default {q['default']!r} is not one of the options")
            if q.get("recommended") is not None and q["recommended"] not in q["options"]:
                raise ToolError(f"recommended {q['recommended']!r} is not one of the options")
        decided = [bool(q.get("default")) for q in questions]
        open_ = [{**{k: v for k, v in q.items() if k != "default"}, "recommended": q.get("recommended") or q["options"][0]}
                 for q in questions if not q.get("default")]
        if not open_:
            return [[q["default"]] for q in questions], decided
        from opentrain.kernel import autonomy

        if autonomy.is_on(self.project, ctx.session_id):  # the person handed their calls over: take the recommendation
            answers = [[o["recommended"]] for o in open_]
            self.project.store.create("question", {
                "session_id": ctx.session_id, "message_id": ctx.message_id, "call_id": ctx.call_id,
                "questions": open_, "status": "defaulted", "answers": answers, "by": "autonomous",
                "time": {"created": time.time()}})
            raise TimedOut(answers, autonomous=True)
        meta = (self.project.session(ctx.session_id) or {}).get("metadata") or {}
        if meta.get("unattended"):  # nobody can answer: say so at once instead of waiting forever
            raise ToolError("unattended run: nobody can answer questions. If one option is clearly safe and "
                            "cheap, take it and say which and why; otherwise stop and say what you need.")
        # Only a question whose recommended answer is safe to take with nobody there (no account, key, money,
        # deletion or anything live) may time out to it; any other waits for the person, shown as "needs you".
        auto = all(bool(q.get("auto_ok")) for q in questions if not q.get("default"))
        now, window = time.time(), answer_window()
        q = self.project.store.create("question", {
            "session_id": ctx.session_id, "message_id": ctx.message_id, "call_id": ctx.call_id,
            "questions": open_, "status": "pending",
            "time": {"created": now, **({"deadline": now + window} if auto else {})}})
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self.waiting[q["id"]] = fut
        self.project.store.publish("session.status", {"session_id": ctx.session_id, "status": "waiting",
                                                      "question_id": q["id"]}, durable=False)
        try:
            try:
                answers = await (asyncio.wait_for(asyncio.shield(fut), window) if auto else fut)
            except TimeoutError:
                # replies run on this same event loop, so nothing can answer between here and the update
                answers = [[o["recommended"]] for o in open_]
                self.project.store.update("question", q["id"], {"status": "defaulted", "answers": answers})
                raise TimedOut(answers) from None
        except asyncio.CancelledError:
            self.project.store.update("question", q["id"], {"status": "cancelled"})
            raise
        finally:
            self.waiting.pop(q["id"], None)
            _after_wait(self.project, ctx.session_id)
        it = iter(answers)
        return [[q["default"]] if d else next(it, []) for q, d in zip(questions, decided)], decided

    def reply(self, qid: str, answers: list[list[str]] | None, rejected: bool = False,
              by: str | None = None) -> dict[str, Any]:
        q = self.project.store.get("question", qid)
        if q is None or q.get("status") != "pending" or qid not in self.waiting:
            raise KeyError(f"no pending question {qid}")
        if rejected:
            self.project.store.update("question", qid, {"status": "rejected"})
            self.waiting[qid].set_exception(ToolError("the person dismissed the question without answering; make "
                                                      "the call yourself and say what you chose"))
        else:
            answers = [list(map(str, a)) for a in (answers or [])]
            self.project.store.update("question", qid, {"status": "answered", "answers": answers,
                                                        **({"by": by} if by else {})})
            self.waiting[qid].set_result(answers)
        return self.project.store.get("question", qid)

    def answer_with_message(self, qid: str, text: str) -> None:
        """The person wrote a message instead of picking an option: it is their answer, in their words."""
        q = self.project.store.get("question", qid)
        fut = self.waiting.get(qid)
        if q is None or fut is None or fut.done():
            return
        self.project.store.update("question", qid, {"status": "answered", "answers": [[text]], "free_text": True})
        fut.set_exception(InTheirWords(text))  # an answer, not a failure: the question tool says so

    def pending(self, sid: str | None = None) -> list[dict[str, Any]]:
        return [q for q in self.project.store.find("question", session_id=sid)
                if q.get("status") == "pending" and q["id"] in self.waiting]
