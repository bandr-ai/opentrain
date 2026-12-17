"""Permissions: what the engine may do without asking. About money, data and what is live.

A rule is ``{action, resource, effect}`` with ``*`` / ``?`` wildcards; effect is allow, ask or
deny. Rules are read in layers, last match wins:

1. the base: everything allowed, except reading ``.env`` files (ask)
2. the agent's own rules (its Markdown front matter)
3. the floor: ``spend``, ``upload``, ``promote`` and ``serve`` ask (``plan.GATED``). An agent's rules cannot
   allow them (only the person can, below), though they can deny them. Not for the ``outside`` agent (Claude Code through ``opentrain
   mcp``): its own permission prompt, in front of the person, asks for each call
4. ``permissions`` in ``opentrain.jsonc`` (global, then project)
5. the session's rules

An ask is settled without a card when the person already approved what it is (one approval, never two):

- a job's spend, its training rows going to the person's own trainer, and its start: the approved plan step it
  runs under (``plan.covers``), within that step's estimate or the plan's room. A step with no price, or a
  job past its step's estimate, asks once with the real figure, and approving it prices the step;
- ``promote``, ``serve`` and publishing weights: an approved plan step that names them (``approves``), or a
  page's go-ahead (eval compare's "Ship it?");
- anything else: an approved proposal (``ask approve``) that lists it, within its cost.

Otherwise the person gets a card that says what goes where, or what goes live.

An ``ask`` that the user once answered with "always" is settled by the saved approval. In an
unattended session (``opentrain run`` without a terminal; ``--yes`` excluded) nobody can answer, so ask
becomes deny unless the run was started with ``auto-approve`` for that action. In autonomous mode
(``core.autonomy``) ask becomes allow.

Actions the harness uses: tool names (``shell``, ``read``, ``edit``, ``write``, ``webfetch``,
...) plus ``spend`` (any cost: sampling, training), ``download`` (a public dataset from Hugging Face or Kaggle), ``upload`` (data leaving the machine, the
resource is the trainer), ``job.start``, ``job.stop``, ``promote``, ``serve`` and ``export``. No rule opens held-out tasks
or the run record: the tools refuse them (``tools.paths``) and the shell's sandbox walls them off. ``spend`` is
approved with the plan; money never stops work the person approved (``kernel.spend`` records what it cost).
"""

from __future__ import annotations

import asyncio
import fnmatch
import time
from typing import Any

from opentrain.kernel import autonomy, plan
from opentrain.kernel.questions import _after_wait
from opentrain.kernel.tool import ToolContext, ToolError

BASE: list[dict[str, Any]] = [
    {"action": "*", "resource": "*", "effect": "allow"},
    {"action": "read", "resource": "*.env", "effect": "ask"},
    {"action": "read", "resource": "*.env.*", "effect": "ask"},
    {"action": "read", "resource": "*.env.example", "effect": "allow"},
]
REPLIES = ("once", "always", "reject")
def floored(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The floor on the base and agent rules: wherever one allows a gated action, it asks instead, right
    there, so a later rule of the agent's that denies it still denies it."""
    out: list[dict[str, Any]] = []
    for r in rules:
        out.append(r)
        if r.get("effect") == "allow":
            out += [{"action": a, "resource": r.get("resource", "*"), "effect": "ask"}
                    for a in plan.GATED if fnmatch.fnmatchcase(a, r.get("action", "*"))]
    return out


class PermissionRejected(ToolError):
    pass


def matches(rule: dict[str, Any], action: str, resource: str) -> bool:
    return fnmatch.fnmatchcase(action, rule.get("action", "*")) and _res(rule.get("resource", "*"), resource)


def _res(pattern: str, resource: str) -> bool:
    if pattern in ("*", "**"):
        return True
    if fnmatch.fnmatchcase(resource, pattern):
        return True
    # "dir/**" also covers "dir" itself; a bare file pattern also matches by basename
    if pattern.endswith("/**") and resource == pattern[:-3]:
        return True
    return "/" not in pattern and fnmatch.fnmatchcase(resource.rsplit("/", 1)[-1], pattern)


def evaluate(rules: list[dict[str, Any]], action: str, resource: str) -> str:
    effect = "ask"
    for r in rules:
        if matches(r, action, resource):
            effect = r["effect"]
    return effect


def _unattended(project: Any, sid: str) -> bool:
    """Nobody can answer a card: ``opentrain run`` without a person at the app (``--yes``, ``--autonomous``, piped)."""
    from opentrain.kernel.plan import root_session

    for s in {sid, root_session(project, sid)}:
        try:
            if ((project.session(s) or {}).get("metadata") or {}).get("unattended"):
                return True
        except KeyError:
            continue
    return False


class Permissions:
    def __init__(self, project: Any):
        self.project = project
        self.store = project.store
        self.waiting: dict[str, asyncio.Future] = {}
        for p in self.store.find("permission"):  # requests orphaned by a restart
            if p.get("status") == "pending":
                self.store.update("permission", p["id"], {"status": "cancelled"})

    # ------------------------------------------------------------------ rules

    def rules(self, agent: Any, session: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        from opentrain.kernel import config

        out = list(BASE) + list(getattr(agent, "permissions", []) or [])
        outside = getattr(agent, "name", None) == "outside"
        if not outside:  # a coding agent outside OpenTrain (`opentrain mcp`): its own permission prompt, in
            out = floored(out)  # front of the person, is the approval (OUTSIDE_DENIED)
        # The person's global config may allow a gated action outright. A project's config is a file in the
        # folder the agent writes to, so it is floored like the agent's own rules: it can deny or ask, and its
        # allow of spend, upload, promote or serve still asks.
        out += _rules(config.load_person().get("permissions"))
        project_rules = _rules(config.load_project(self.project.directory).get("permissions"))
        out += project_rules if outside else floored(project_rules)
        if session:
            out += list(session.get("permissions") or [])
        return out

    def approvals(self) -> list[dict[str, Any]]:
        return self.store.find("approval")

    def effect(self, agent: Any, session: dict[str, Any] | None, action: str, resource: str) -> str:
        e = evaluate(self.rules(agent, session), action, resource)
        if e == "ask" and any(matches(a, action, resource) for a in self.approvals()):
            return "allow"
        if e == "ask" and session and autonomy.is_on(self.project, session.get("id")):
            return "allow"  # autonomous mode: the person's ask is answered yes; a deny rule still denies
        if e == "ask" and session and (session.get("metadata") or {}).get("unattended"):
            auto = (session.get("metadata") or {}).get("auto_approve") or []
            return "allow" if any(fnmatch.fnmatchcase(action, a) for a in auto) else "deny"
        return e

    def hidden(self, agent: Any, tool: str, rules: list[dict[str, Any]] | None = None) -> bool:
        """A tool is hidden from an agent when its whole action is denied and no narrower rule opens it.
        ``rules``: the agent's rules (``rules``), when already read for other tools."""
        rules = self.rules(agent) if rules is None else rules
        if evaluate(rules, tool, "*") != "deny":
            return False
        # a narrower rule opens it only if it comes after the last blanket deny (later rules win)
        last = max((i for i, r in enumerate(rules) if fnmatch.fnmatchcase(tool, r["action"])
                    and r.get("resource", "*") in ("*", "**") and r["effect"] == "deny"), default=-1)
        return not any(fnmatch.fnmatchcase(tool, r["action"]) and r.get("resource", "*") not in ("*", "**")
                       and r["effect"] != "deny" for r in rules[last + 1:])

    # ------------------------------------------------------------------ asking

    async def assert_allowed(self, ctx: ToolContext, action: str, resources: list[str], *,
                             metadata: dict[str, Any], always: list[str] | None = None) -> None:
        session = self.project.session(ctx.session_id)
        resources = [_relative(self.project, r) if action in ("read", "write", "edit", "glob", "grep") else r
                     for r in resources]
        need = []
        for r in resources:
            e = self.effect(ctx.agent, session, action, r)
            if e == "deny":
                if evaluate(self.rules(ctx.agent, session), action, r) == "ask":  # an ask nobody is there to answer
                    raise PermissionRejected(
                        f"Not run (permission gate): {action} {r!s} needs the person's yes, and in this unattended "
                        "run (`opentrain run` without --yes) nobody can give it. Stop here and say what you would "
                        "do; the person can rerun with --yes or continue in the app")
                raise PermissionRejected(f"Not run (permission gate): {action} {r!s} is denied for the "
                                         f"{ctx.agent.name} agent by a permission rule; only the person can change "
                                         "that rule (opentrain.jsonc `permissions`)")
            if e == "ask":
                need.append(r)
        step = getattr(ctx, "plan_step", None)

        def covers() -> dict[str, Any]:  # the plan is read once for a call's asks, again only once it changed
            view = getattr(ctx, "plan_view", None)
            if view is None or view.sid != ctx.session_id or not view.current():
                view = ctx.plan_view = plan.View(self.project, ctx.session_id)
            return plan.covers(self.project, ctx.session_id, action, metadata, step, view)

        person_only = False
        if not need:
            # allowed with no card. By the person's own rule (a saved "Always") that is their yes. By autonomous
            # mode or --yes, one thing still waits for the person: publishing weights a plan they approved does
            # not name
            publish = action == "upload" and bool(metadata.get("publish"))
            if action == "spend" and step:
                c = covers()
                if c.get("reprice"):  # the real price joins the plan
                    plan.reprice(self.project, ctx.session_id, c["reprice"], c.get("usd"))
                return
            if not publish:
                return
            c = covers()
            if c["ok"] or not autonomy.approver(self.project, ctx.session_id):
                return
            what = (f"publishing weights to Hugging Face ({metadata['publish']}, "
                    f"{'public' if metadata.get('public') else 'private'})")
            if _unattended(self.project, ctx.session_id):
                raise PermissionRejected(
                    f"Not run: {what} needs the person's own yes, even in autonomous mode, and nobody is here to "
                    "give it. Stop here and say what you would do; they can approve it in the app")
            need, person_only = list(resources), True  # a card autonomous mode does not answer
            metadata = {**metadata, "person_only": True}
        covered = covers()
        if covered["ok"]:
            if covered.get("reprice"):  # the real price joins the plan
                plan.reprice(self.project, ctx.session_id, covered["reprice"], covered.get("usd"))
            return  # the approved plan says this, and the person approved it
        props = self.project.services.get("proposals")
        if not person_only and props is not None and props.granted(ctx.session_id, action, metadata):
            return  # the user approved the step this belongs to
        if covered.get("why"):
            metadata = {**metadata, "why": covered["why"]}
        await self._card(ctx, action, need, metadata, always)

    async def person(self, ctx: Any, action: str, resources: list[str], metadata: dict[str, Any]) -> None:
        """A card only the person answers: no rule, saved approval, plan or autonomous mode stands in for it.
        Raises PermissionRejected when they say no, or when nobody is here to say yes."""
        if _unattended(self.project, ctx.session_id):
            raise PermissionRejected("Not run: this needs the person's own yes and nobody is here to give it. Stop "
                                     "here and say what you would do; they can approve it in the app")
        await self._card(ctx, action, list(resources), {**metadata, "person_only": True}, [])

    async def _card(self, ctx: Any, action: str, need: list[str], metadata: dict[str, Any],
                    always: list[str] | None) -> None:
        req = self.store.create("permission", {
            "session_id": ctx.session_id, "message_id": ctx.message_id, "call_id": ctx.call_id,
            "agent": ctx.agent.name, "action": action, "resources": need, "metadata": metadata,
            "always": always if always is not None else need, "status": "pending", "time": {"created": time.time()}})
        fut = asyncio.get_running_loop().create_future()
        self.waiting[req["id"]] = fut
        self.store.publish("session.status", {"session_id": ctx.session_id, "status": "waiting",
                                              "permission_id": req["id"]}, durable=False)
        try:
            reply, message = await fut
        except asyncio.CancelledError:
            self.store.update("permission", req["id"], {"status": "cancelled"})
            raise
        finally:
            self.waiting.pop(req["id"], None)
            ctx.plan_view = None  # the plan may have changed while the card waited
            _after_wait(self.project, ctx.session_id)
        if reply == "reject":
            raise PermissionRejected("the user rejected this" + (f": {message}" if message else
                                                                 "; ask what they want instead"))

    def reply(self, pid: str, reply: str, message: str | None = None) -> dict[str, Any]:
        if reply not in REPLIES:
            raise ValueError(f"reply must be one of {', '.join(REPLIES)}")
        req = self.store.get("permission", pid)
        if req is None or req.get("status") != "pending" or pid not in self.waiting:
            raise KeyError(f"no pending permission request {pid}")
        if reply == "always":
            for r in req["always"] if req.get("always") is not None else req["resources"]:  # [] means none
                self.store.create("approval", {"action": req["action"], "resource": r, "effect": "allow",
                                               "time": {"created": time.time()}, "from": pid})
        self.store.update("permission", pid, {"status": reply, "message": message, "time": {"replied": time.time()}})
        self.waiting[pid].set_result((reply, message))
        return self.store.get("permission", pid)

    def pending(self, sid: str | None = None) -> list[dict[str, Any]]:
        return [p for p in self.store.find("permission", session_id=sid)
                if p.get("status") == "pending" and p["id"] in self.waiting]

    def revoke(self, approval_id: str) -> None:
        if self.store.get("approval", approval_id) is None:
            raise KeyError(f"no approval {approval_id}")
        self.store.delete("approval", approval_id)


def _rules(spec: Any) -> list[dict[str, Any]]:
    from opentrain.kernel.agent import rules_from

    if not spec:
        return []
    if isinstance(spec, list):
        return [r for r in spec if isinstance(r, dict) and r.get("effect") in ("allow", "ask", "deny")]
    return rules_from(spec, "opentrain.jsonc")


def _relative(project: Any, path: str) -> str:
    from pathlib import Path

    if path in ("*", "**"):
        return path
    p = Path(path).expanduser()
    if not p.is_absolute():
        return path
    try:
        return str(p.resolve().relative_to(project.directory))
    except ValueError:
        return str(p)
