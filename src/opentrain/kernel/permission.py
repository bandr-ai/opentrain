"""Permissions: what the engine may do without asking. About money, data and what is live.

A rule is ``{action, resource, effect}`` with ``*`` / ``?`` wildcards; effect is allow, ask or
deny. Rules are read in layers, last match wins:

1. the base: everything allowed, except reading ``.env`` files (ask)
2. the agent's own rules (its Markdown front matter)
3. the floor: ``spend``, ``upload``, ``promote`` and ``serve`` ask (``plan.GATED``). An agent's rules cannot
   allow them; only the person can, below. Not for the ``outside`` agent (Claude Code through ``opentrain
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
or the run record: the tools refuse them (``tools.paths``) and the shell's sandbox walls them off. The budget itself is enforced by the ledger, never by a rule: an allowed
``spend`` still cannot exceed the Trainfile.
"""

from __future__ import annotations

import asyncio
import fnmatch
import time
from typing import Any

from opentrain.kernel import autonomy
from opentrain.kernel.questions import _after_wait
from opentrain.kernel.tool import ToolContext, ToolError

BASE: list[dict[str, Any]] = [
    {"action": "*", "resource": "*", "effect": "allow"},
    {"action": "read", "resource": "*.env", "effect": "ask"},
    {"action": "read", "resource": "*.env.*", "effect": "ask"},
    {"action": "read", "resource": "*.env.example", "effect": "allow"},
]
REPLIES = ("once", "always", "reject")
FLOOR: list[dict[str, Any]] = [{"action": a, "resource": "*", "effect": "ask"}
                               for a in ("spend", "upload", "promote", "serve")]
PLAN_GATED_TOOLS = frozenset({"sample_run", "tasks_teach", "rl_run", "tasks_from_history"})
"""Tools whose spend (or upload) the plan gate checks inside, before anything runs (``plan.require``): the
check named in their permission list is that one, never a card in front of it."""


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

        cfg = config.load(self.project.directory)
        out = list(BASE) + list(getattr(agent, "permissions", []) or [])
        if getattr(agent, "name", None) != "outside":  # a coding agent outside OpenTrain (`opentrain mcp`): its
            out += FLOOR  # own permission prompt, in front of the person, is the approval (agent.OUTSIDE_DENIED)
        out += _rules(cfg.get("permissions"))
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

    def hidden(self, agent: Any, tool: str) -> bool:
        """A tool is hidden from an agent when its whole action is denied and no narrower rule opens it."""
        rules = self.rules(agent)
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
        from opentrain.kernel import plan

        if action == "upload" and metadata.get("publish") and not need:  # allowed by autonomous mode or --yes
            if not plan.covers(self.project, ctx.session_id, action, metadata, getattr(ctx, "plan_step", None))["ok"]:
                raise PermissionRejected(
                    f"Not run: publishing weights to Hugging Face ({metadata['publish']}, "
                    f"{'public' if metadata.get('public') else 'private'}) needs the person's own yes, even in "
                    "autonomous mode. Stop here and say what you would publish; they can approve it in the app")
        if not need:
            if action == "spend" and getattr(ctx, "plan_step", None):  # allowed without a card (autonomous mode,
                # the person's own rule): a step's real price still joins the plan, so its spend limit counts it
                c = plan.covers(self.project, ctx.session_id, action, metadata, ctx.plan_step)
                if c.get("reprice"):
                    plan.reprice(self.project, ctx.session_id, c["reprice"], c.get("usd"))
            return
        if action in ("spend", "upload") and metadata.get("tool") in PLAN_GATED_TOOLS:
            return  # its plan gate runs first thing inside: an approved step of its kind, or it refuses
        covered = plan.covers(self.project, ctx.session_id, action, metadata, getattr(ctx, "plan_step", None))
        if covered["ok"]:
            return  # the approved plan says this, and the person approved it
        props = self.project.services.get("proposals")
        if props is not None and props.granted(ctx.session_id, action, metadata):
            return  # the user approved the step this belongs to
        if covered.get("why"):
            metadata = {**metadata, "why": covered["why"]}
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
            _after_wait(self.project, ctx.session_id)
        if reply == "reject":
            raise PermissionRejected("the user rejected this" + (f": {message}" if message else
                                                                 "; ask what they want instead"))
        if covered.get("reprice"):  # the person approved the step's real price: the plan carries it
            plan.reprice(self.project, ctx.session_id, covered["reprice"], covered.get("usd"))

    def reply(self, pid: str, reply: str, message: str | None = None) -> dict[str, Any]:
        if reply not in REPLIES:
            raise ValueError(f"reply must be one of {', '.join(REPLIES)}")
        req = self.store.get("permission", pid)
        if req is None or req.get("status") != "pending" or pid not in self.waiting:
            raise KeyError(f"no pending permission request {pid}")
        if reply == "always":
            for r in req.get("always") or req["resources"]:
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
