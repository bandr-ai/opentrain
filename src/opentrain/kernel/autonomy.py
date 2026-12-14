"""Autonomous mode: OpenTrain makes the person's calls itself and carries the work through to the end.

A chat is autonomous when its root session's ``metadata.autonomous`` is true (subagents follow their parent).
Turned on from the app's switch, ``opentrain run --autonomous``, or ``POST /api/session/{sid}/autonomous``.
In it:

- a plan is approved the moment it is set, and a page's go-ahead (its first option) is chosen when it is made;
- proposed steps are approved, and a permission rule's ``ask`` is allowed (a ``deny`` still denies);
- a question takes the agent's recommended answer at once;
- when the agent stops with approved steps left, or ends its reply by asking the person something, it is told
  to make the call and carry on: once, and again only while it keeps asking (``Runner.AUTO_NUDGES`` times a
  chat at most, not per turn). An answer in words to the reminder is a
  decision and ends the turn. Finished work is left alone: once a version shipped through the gate, or the
  approved plan has no steps left, the run ends there, and a closing offer ("Anything else?") is not a question.

What it never changes: the Trainfile budget is enforced by the ledger, so no step spends past it, and every
decision taken this way is recorded with ``by: autonomous`` so the person can see what was decided for them.
"""

from __future__ import annotations

import fnmatch
from typing import Any

APPROVED = "approved automatically (autonomous mode)"
NUDGE = ("Autonomous mode is on: nobody will answer or approve, so do not wait for the person. Make the call "
         "yourself (take your recommended option), say in one line what you chose, and carry on with the work "
         "until it is done. Stop only when the work is finished or something outside your reach blocks it "
         "(a missing key or account, the budget), and then say exactly what. If it is already finished, or the "
         "plan's steps left are not needed, say so in one line: this reminder is not repeated.")
SYSTEM = ("# Autonomous mode\n"
          "The person turned on autonomous mode for this chat: they will not approve, answer or click anything. "
          "Your plan is approved when you set it, steps you propose are approved, and questions take your "
          "recommended answer at once. So decide as they would want, within the Trainfile budget: prefer the "
          "cheapest recipe that can meet the goal, check results before spending more, and carry the work through "
          "to the end (shipped, with the result checked) without stopping to ask. Say what you decided as you go.")
TURNED_ON = ("Autonomous mode is now on for this chat: the person will not approve or answer anything. Carry on "
             "with the work, make each call yourself, and finish it.")


def is_on(project: Any, sid: str | None) -> bool:
    if not sid:
        return False
    from opentrain.kernel.plan import root_session

    try:
        s = project.session(root_session(project, sid)) or {}
    except KeyError:
        return False
    return bool((s.get("metadata") or {}).get("autonomous"))


YES = "approved automatically (opentrain run --yes)"


def approver(project: Any, sid: str | None) -> str | None:
    """Who approves for the person when nobody is there to: ``autonomous`` (autonomous mode), ``opentrain run
    --yes`` (an unattended run told to approve every ask that spends), or None: the person decides."""
    if is_on(project, sid):
        return "autonomous"
    if not sid:
        return None
    from opentrain.kernel.plan import root_session

    for s in {sid, root_session(project, sid)}:
        try:
            meta = (project.session(s) or {}).get("metadata") or {}
        except KeyError:
            continue
        if meta.get("unattended") and any(fnmatch.fnmatchcase("spend", a) for a in meta.get("auto_approve") or []):
            return "opentrain run --yes"
    return None


def set_mode(project: Any, sid: str, on: bool) -> dict[str, Any]:
    """Turn the mode on or off for a chat; turning it on settles everything already waiting on the person."""
    from opentrain.kernel.plan import reopen_if_autonomous, root_session

    root = root_session(project, sid)
    session = project.store.update("session", root, {"metadata": {"autonomous": bool(on)}})
    settled = settle_waiting(project, sid) if on else {}
    reopened = False if on else reopen_if_autonomous(project, root)
    return {"session": session, "settled": settled, "plan_reopened": reopened}


def settle_waiting(project: Any, sid: str) -> dict[str, int]:
    """Answer what the chat is waiting on, as the person's go-ahead would: the plan, pages, steps, asks, questions."""
    from opentrain.kernel.plan import root_session

    out = {"plan": 0, "pages": 0, "proposals": 0, "permissions": 0, "questions": 0}
    root = root_session(project, sid)
    sids = {sid, root} | {s["id"] for s in project.store.find("session") if s.get("parent_id") == root}
    out["plan"] = int(approve_plan(project, root))
    out["pages"] = len(decide_pages(project, sids))
    svc = project.services
    for s in sids:
        for p in svc["proposals"].pending(s) if svc.get("proposals") else []:
            svc["proposals"].reply(p["id"], "approve", APPROVED)
            out["proposals"] += 1
        for r in svc["permissions"].pending(s) if svc.get("permissions") else []:
            if (r.get("metadata") or {}).get("person_only"):
                continue  # publishing, or a step's price raised past what the person approved: theirs to answer
            svc["permissions"].reply(r["id"], "once", APPROVED)
            out["permissions"] += 1
        for q in svc["questions"].pending(s) if svc.get("questions") else []:
            svc["questions"].reply(q["id"], [[o.get("recommended") or o["options"][0]] for o in q["questions"]],
                                   by="autonomous")
            out["questions"] += 1
    return out


def approve_plan(project: Any, sid: str, by: str = "autonomous") -> bool:
    """Approve the chat's plan if it waits for approval. True when it did."""
    from opentrain.kernel.plan import _record, approve

    rec = _record(project, sid)
    if rec is None or rec.get("approved"):
        return False
    approve(project, sid, by=by)
    return True


def decide_pages(project: Any, sids: set[str]) -> list[str]:
    """Choose the go-ahead (first option) on every open decision these chats' pages ask, granting what it approves."""
    from opentrain.app import artifacts

    done = []
    for a in artifacts.list_all(project.state):
        d = a.get("decision") or {}
        if a.get("session_id") not in sids or not d or d.get("chosen"):
            continue
        try:
            art = artifacts.decide(project.state, a["id"], d["options"][0], APPROVED, by="autonomous")
        except artifacts.ArtifactError:
            continue
        grant_page(project, art)
        done.append(a["id"])
    return done


def grant_page(project: Any, art: dict[str, Any]) -> None:
    """What a chosen go-ahead approves becomes the chat's grant, as when the person clicks it."""
    from opentrain.app import artifacts
    from opentrain.kernel.proposals import PLAN_GRANT_SECONDS

    ap = artifacts.approval(art)
    props = project.services.get("proposals")
    if ap and art.get("session_id") and props is not None:
        props.grant(art["session_id"], ap["needs"], ap["cost_usd"], source=art["id"], seconds=PLAN_GRANT_SECONDS)
