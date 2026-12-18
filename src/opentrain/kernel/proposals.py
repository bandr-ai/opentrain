"""One-off steps: a paid or gated step outside any plan (`ask approve`), approved, changed or skipped.

The approval model (see ``kernel.permission``): a run's paid work is approved once, in its plan
(``kernel.plan``); a single gated step with no plan step for it (one eval the person asked for, an import,
a push to Hugging Face) is a proposal. It says what the step is, why, what it costs and how long it takes,
and which gated actions it needs (``spend``, ``upload``, ``job.start``, ``promote``, ``serve``,
``webfetch``, ``download``). Approving it grants exactly those actions for that step, so the person answers
once instead of once per permission; what the step spends is recorded on the grant, never refused. Each
approval is its own grant: a second approved step never replaces the first. A plan page's go-ahead
(``approves``) is a grant too. A grant never covers ``shell``, ``edit`` or ``write``.

The ``propose`` tool blocks on the answer like ``question`` does; clients answer through
``POST /api/session/{sid}/proposal/{pid}/reply``.
"""

from __future__ import annotations

import asyncio
import fnmatch
import time
from typing import Any

from opentrain.kernel import autonomy
from opentrain.kernel.questions import _after_wait
from opentrain.kernel.tool import ToolContext, ToolError

GRANTABLE = ("spend", "upload", "job.start", "promote", "serve", "webfetch", "download")
REPLIES = ("approve", "change", "skip")
FREE = "free and gated by nothing, so it went ahead without asking"
GRANT_SECONDS = 2 * 3600
PLAN_GRANT_SECONDS = 12 * 3600  # an approved plan covers its whole run: baseline, training, scoring


class Proposals:
    def __init__(self, project: Any):
        self.project = project
        self.store = project.store
        self.waiting: dict[str, asyncio.Future] = {}
        # session id -> its live grants, one per approved step; kept in the store so a restart forgets none
        self.grants: dict[str, list[dict[str, Any]]] = {}
        for g in self.store.find("grant"):
            if g.get("session_id") and g.get("until", 0) > time.time():
                self.grants.setdefault(g["session_id"], []).append(g)
            else:  # expired: nothing reads it again
                self.store.delete("grant", g["id"])
        for p in self.store.find("proposal"):  # proposals orphaned by a restart
            if p.get("status") == "pending":
                self.store.update("proposal", p["id"], {"status": "cancelled"})

    async def propose(self, ctx: ToolContext, step: dict[str, Any]) -> tuple[str, str | None]:
        needs = [n for n in step.get("needs") or [] if n in GRANTABLE]
        # one open proposal per session: a new one replaces the old
        for old in self.pending(ctx.session_id):
            self._settle(old["id"], "superseded", None)
        p = self.store.create("proposal", {
            "session_id": ctx.session_id, "message_id": ctx.message_id, "call_id": ctx.call_id,
            "agent": ctx.agent.name, "title": step["title"], "why": step.get("why") or "",
            "cost_usd": float(step.get("cost_usd") or 0.0), "minutes": step.get("minutes"),
            "needs": needs, "stage": step.get("stage"), "dataset": step.get("dataset"),
            "status": "pending", "time": {"created": time.time()}})
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self.waiting[p["id"]] = fut
        auto = (("approved", autonomy.APPROVED, "approve") if autonomy.is_on(self.project, ctx.session_id)
                else self._unattended(ctx.session_id, needs))
        if auto is None and self.harmless(p):  # nothing for the person to decide: never shown as a question
            auto = ("approved", FREE, "approve")
        if auto is not None:
            self._settle(p["id"], *auto)
        else:
            self.store.publish("session.status", {"session_id": ctx.session_id, "status": "waiting",
                                                  "proposal_id": p["id"]}, durable=False)
        try:
            reply, message = await fut
        except asyncio.CancelledError:
            self.store.update("proposal", p["id"], {"status": "cancelled"})
            raise
        finally:
            self.waiting.pop(p["id"], None)
            _after_wait(self.project, ctx.session_id)
        if reply == "approve" and needs:
            self.grant(ctx.session_id, needs, p["cost_usd"], source=p["id"],
                       kinds=[step["kind"]] if step.get("kind") else None)
        return reply, message

    def grant(self, sid: str, needs: list[str], cap_usd: float, *, source: str,
              seconds: float = GRANT_SECONDS, kinds: list[str] | None = None) -> None:
        """The person approved a step (a proposal, or a page's go-ahead): its gated actions need no further
        asking. ``cap_usd``: the step's estimate, shown with it. ``kinds``: the plan kinds of job it covers (none
        named: the first kind it is used for). Grants add up: each approval keeps its own."""
        g = {"id": f"grant-{source}", "session_id": sid, "source": source,
             "needs": [n for n in needs if n in GRANTABLE], "cap_usd": float(cap_usd or 0.0),
             "spent_usd": 0.0, "until": time.time() + seconds, "kinds": list(kinds or [])}
        live = self.live(sid)
        for x in self.grants.get(sid, []):
            if x not in live:
                self.store.delete("grant", x["id"])  # expired
        self.grants[sid] = [*(x for x in live if x["source"] != source), g]
        self.save(g)

    def save(self, g: dict[str, Any]) -> None:
        """Write a grant to the store (it replaces its own last record), as a plan's approval is kept."""
        self.store.create("grant", g)

    def live(self, sid: str) -> list[dict[str, Any]]:
        return [g for g in self.grants.get(sid, []) if time.time() <= g.get("until", 0)]

    @staticmethod
    def harmless(p: dict[str, Any]) -> bool:
        """A step that may go ahead by itself: it costs nothing and needs no gated action (no spend,
        upload, training, serving, promotion, fetch or download). Everything else waits for the person."""
        return not p.get("needs") and not float(p.get("cost_usd") or 0)

    def _unattended(self, sid: str, needs: list[str]) -> tuple[str, str, str] | None:
        """``opentrain run --yes`` (auto_approve) approves; an unattended run without it skips."""
        meta = (self.project.session(sid) or {}).get("metadata") or {}
        if not meta.get("unattended"):
            return None
        auto = meta.get("auto_approve") or []
        if not needs or (auto and all(any(fnmatch.fnmatchcase(n, a) for a in auto) for n in needs)):
            return "approved", autonomy.YES, "approve"
        return ("skipped", "unattended run: nobody can approve this step. Stop here and say what you would do "
                "next; the user can rerun with --yes or continue in the app.", "skip")

    def reply(self, pid: str, reply: str, message: str | None = None) -> dict[str, Any]:
        if reply not in REPLIES:
            raise ValueError(f"reply must be one of {', '.join(REPLIES)}")
        p = self.store.get("proposal", pid)
        if p is None or p.get("status") != "pending" or pid not in self.waiting:
            raise KeyError(f"no pending proposal {pid}")
        if reply == "change" and not (message or "").strip():
            raise ValueError("say what to change")
        return self._settle(pid, {"approve": "approved", "change": "changed", "skip": "skipped"}[reply], message,
                            reply)

    def answer_with_message(self, pid: str, text: str) -> None:
        """The person wrote a message instead of choosing: the step waits, the agent answers them."""
        if self.store.get("proposal", pid) is not None and pid in self.waiting:
            self._settle(pid, "answered", text, "message")

    def _settle(self, pid: str, status: str, message: str | None, reply: str | None = None) -> dict[str, Any]:
        self.store.update("proposal", pid, {"status": status, "message": message, "time": {"replied": time.time()}})
        fut = self.waiting.get(pid)
        if fut is not None and not fut.done():
            fut.set_result((reply or "skip", message))
        return self.store.get("proposal", pid)

    def pending(self, sid: str | None = None) -> list[dict[str, Any]]:
        return [p for p in self.store.find("proposal", session_id=sid)
                if p.get("status") == "pending" and p["id"] in self.waiting]

    # ------------------------------------------------------------------ grants

    def granted(self, sid: str, action: str, metadata: dict[str, Any]) -> bool:
        """True when an approved step covers this action; a spend is recorded on the grant. A proposal approves
        one step: each action it lists is covered once (the job it was for), whatever that job costs; doing it
        again (a relaunch, a second job) asks again. A plan page's go-ahead covers the whole run it showed."""
        for g in self.live(sid):
            if action not in g["needs"]:
                continue
            once = str(g.get("source") or "").startswith("prp_")
            if once and action in (g.get("used") or []):
                continue
            if action == "spend" and isinstance(metadata.get("usd"), (int, float)):
                g["spent_usd"] += float(metadata["usd"])
            if once:
                g["used"] = [*(g.get("used") or []), action]
            self.save(g)
            return True
        return False


async def propose_tool(ctx: ToolContext, title: str, why: str = "", cost_usd: float = 0.0,
                       minutes: float | None = None, needs: list[str] | None = None, stage: str | None = None,
                       dataset: str | None = None, kind: str | None = None) -> str:
    ps: Proposals | None = ctx.project.services.get("proposals")
    if ps is None:
        raise ToolError("proposals are not available here; ask with the question tool")
    bad = [n for n in needs or [] if n not in GRANTABLE]
    if bad:
        raise ToolError(f"needs may only list {', '.join(GRANTABLE)}; {', '.join(bad)} still ask on their own")
    from opentrain.kernel.plan import KINDS

    if kind is not None and kind not in KINDS:
        raise ToolError(f"kind is the plan kind of the job this step runs: one of {', '.join(KINDS)}")
    from opentrain.kernel.tools.train import needs_recipe_first

    trains = [kind or ""] + (["train"] if stage == "train" else [])
    if why_not := needs_recipe_first(ctx, trains):  # training goes through the recipe and its plan, never one-off
        raise ToolError(why_not.replace("Not planned", "Not proposed"))
    reply, message = await ps.propose(ctx, {"title": title, "why": why, "cost_usd": cost_usd, "minutes": minutes,
                                            "needs": needs or [], "stage": stage, "dataset": dataset, "kind": kind})
    if reply == "approve":
        if message == FREE:
            return (f"Not shown to the person: {title} is {FREE}. Do it now. Free steps never need propose: just "
                    "do them and say what you did in a line.")
        covered = ", ".join(needs or []) or "nothing gated"
        return (f"Approved: {title}. Do it now. This step's approval covers {covered}"
                + (f" up to about ${cost_usd:.2f}" if cost_usd else "") + "; a spend, upload, promote or serve it does "
                "not cover (or spend past that) stops at a card for the person. When it is done, report the result in a line or "
                "two and go on.")
    if reply == "message":
        return (f"Not approved yet: instead of choosing, the person wrote: {message}\nAnswer that first, briefly. "
                "Do not run this step unless they asked you to; propose it again afterwards if it still makes sense.")
    if reply == "change":
        return (f"The user wants this step changed: {message}\nAdjust the plan and propose again (or just do it if "
                "the change makes it free and harmless).")
    if message:  # skipped for a reason (an unattended run)
        raise ToolError(f"not approved: {message}")
    raise ToolError("the user skipped this step. Do not do it. Say in one line what you will do instead, or ask "
                    "what they want.")
