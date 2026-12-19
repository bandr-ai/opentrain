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
  decision and ends the turn. Once a version shipped through the gate, or the approved plan has no steps left,
  the run ends there unless its work list still has open items (the delivery step among them) or its own target
  is not met: then it is woken with the spend, the room left, what the last step gained and with what interval,
  what the room buys and what is untried (``work_nudge``), and it decides what is worth running next. It ends when
  the agent ends it with ``plan end`` and its reason, when replies carry no work, when a spend limit has no room
  for another measured job, or when the person cancels. A closing offer ("Anything else?") is not a question.

A time limit (``metadata.auto_minutes``, chosen beside the switch: 1h, 4h, 24h, any number of minutes, or none
for "until done") changes when the run ends. Until ``metadata.auto_until`` (stamped when the mode is turned on in a chat
already under way, else at its first step), the agent is pushed on even once the work is finished: to check it and keep improving
toward the goal. Only three replies in a row with no work in them end it early. Once the time is up the cutoff is
hard (``Runner.cutoff``, within ``Runner.DEADLINE_EVERY`` seconds): the turn and its subagents are stopped, every
job of the chat is cancelled (a training run ends at its next step, keeping its adapter), autonomous mode turns
off, and the agent gets one last turn with no tools to write the final report.

What it never changes: every paid step is still counted in the chat's spend, and every decision taken this way
is recorded with ``by: autonomous`` so the person can see what was decided for them.
"""

from __future__ import annotations

import fnmatch
import time
from typing import Any

APPROVED = "approved automatically (autonomous mode)"
NUDGE = ("Autonomous mode is on: nobody will answer or approve, so do not wait for the person. Make the call "
         "yourself (take your recommended option), say in one line what you chose, and carry on with the work "
         "until it is done. Stop only when the work is finished or something outside your reach blocks it "
         "(a missing key or account), and then say exactly what. If it is already finished, or the "
         "plan's steps left are not needed, say so in one line: this reminder is not repeated.")
SYSTEM = ("# Autonomous mode\n"
          "The person turned on autonomous mode for this chat: they will not approve, answer or click anything. "
          "Your plan is approved when you set it, steps you propose are approved, and questions take your "
          "recommended answer at once. So decide as they would want: pick the recipe most likely to meet the "
          "goal, check results before spending more, keep to any limit they gave, and carry the work through "
          "to the end (shipped, with the result checked) without stopping to ask. Say what you decided as you go.")
TURNED_ON = ("Autonomous mode is now on for this chat: the person will not approve or answer anything. Carry on "
             "with the work, make each call yourself, and finish it.")

KEEP_GOING = "About {left} of your time is left. Keep going: carry on, or improve the result toward the goal."
REPORT = ("Your time is up, so OpenTrain stopped the work{stopped}. Tools are off. Write the final report from what "
          "you already have, as exactly these six lines and nothing before them:\n"
          "**Best:** the best result, how much it improved on the start, and where it is\n"
          "**Scores:** {scores}\n"
          "**Targets:** {targets}\n"
          "**Stopped:** what was stopped unfinished (or nothing)\n"
          "**Spent:** {spent}\n"
          "**Next:** the one thing you would do next with more time\n"
          "You may add a few short lines after them.")
WORK_NUDGE = ("Run still open: {room}.{buys}{rule}{ship}{next} Given this evidence, what would most improve the "
              "result next? Run it. If you judge nothing left is worth running, end the run with `plan end` and "
              "your reason.")
WORK_REPORT = "\nThe work list, from the record (show it in the report as it stands):\n{lines}"


def work_nudge(items: list[dict[str, Any]], left: str, *, buys: str = "", rule: str = "",
               next_up: list[dict[str, Any]] | None = None) -> str:
    """The wake-up once the plan is done with work open: the spend and the room left first (``room_text``), what
    that buys, the agent's own rule when the record says it is not met, the open ship step (an item of kind
    ``final``), then the next things to try (open items, and the work list's next-to-try)."""
    ship = [i for i in items if i.get("kind") == "final"]
    titles = [f"{i['id']} {i['title']}" for i in items if i.get("kind") != "final"]
    titles += [e["title"] for e in next_up or [] if not any(e["title"] in t for t in titles)]
    return WORK_NUDGE.format(
        room=left, buys=f" {buys.strip()}" if buys and buys.strip() else "", rule=f" {rule}" if rule else "",
        ship=(" Delivery step open: " + "; ".join(f"{i['id']} {i['title']}" for i in ship) + ".") if ship else "",
        next=(" Untried or open: " + "; ".join(titles) + ".") if titles else "")


def room_text(r: dict[str, Any], gain: dict[str, Any] | None = None) -> str:
    """Spend so far and the room left (``worklist.room``), and what the last step gained, with its interval."""
    spent = f"${float(r.get('spent') or 0):.2f} spent"
    if r.get("usd_limit") is not None:
        out = f"{spent}, ${float(r.get('usd_left') or 0):.2f} of the ${float(r['usd_limit']):.2f} limit left"
    else:
        out = f"{spent}, no spend limit"
    if gain:
        lo, hi = gain["interval"]
        out += (f"; the last step gained {gain['gain']:+.3f} on {gain['dataset']} "
                f"({gain['level']:.0%} interval {lo:+.3f} to {hi:+.3f})")
    return out


def buys(project: Any, sid: str) -> str:
    """What the room left buys, from the costs work when it is there (a seam: ``kernel.costs.buys_line``)."""
    try:
        from opentrain.kernel.costs import buys_line  # type: ignore[attr-defined]

        return str(buys_line(project, sid) or "")
    except (ImportError, AttributeError):
        return ""
    except Exception:  # noqa: BLE001 - the wake-up goes without it
        return ""


def _chat_evals(project: Any, sid: str) -> list[dict[str, Any]]:
    """The chat's evals (its subagents' too), whole records, newest first, cancelled ones left out."""
    from opentrain.evals.datasets import _cancelled, _records
    from opentrain.kernel.plan import root_session

    root = root_session(project, sid)
    chat = {root} | {s["id"] for s in project.store.find("session", parent_id=root)}
    return [r for r in _records(project.state) if r.get("session_id") in chat and not _cancelled(r)
            and isinstance((r.get("summary") or {}).get("mean_score"), (int, float))]


def _paired(new: dict[str, Any], old: dict[str, Any]) -> dict[str, Any] | None:
    """``new`` against ``old`` on the rows both graded (``stats.paired_test``), or None when none were."""
    from opentrain.evals.datasets import _graded
    from opentrain.evals.harness.decisions.stats import paired_test

    a, b = _graded(new), _graded(old)
    common = sorted(set(a) & set(b))
    if not common:
        return None
    return paired_test([a[i]["score"] for i in common], [b[i]["score"] for i in common])


def last_gain(project: Any, sid: str) -> dict[str, Any] | None:
    """What the chat's newest eval gained over the best earlier eval of another model on the same rows (same
    dataset and split), paired, with whether that is beyond noise. None when nothing can be compared yet."""
    try:
        evals = _chat_evals(project, sid)
        if not evals:
            return None
        new = evals[0]
        pool = [r for r in evals[1:] if r["dataset"] == new["dataset"] and r.get("split") == new.get("split")
                and r.get("target") != new.get("target")]
        if not pool:
            return None
        from opentrain.kernel import metric

        higher = metric.higher_better(new)
        if higher is None:
            return None  # no record field says which way is better: no gain to claim
        old = max(pool, key=lambda r: r["summary"]["mean_score"] if higher else -r["summary"]["mean_score"])
        t = _paired(new, old) if higher else _paired(old, new)
    except Exception:  # noqa: BLE001 - unreadable records: no claim either way
        return None
    if t is None:
        return None
    return {"gain": t["gain"], "beyond": bool(t["better"]), "interval": t["interval"], "level": t["level"],
            "dataset": new["dataset"], "eval": new["id"], "against": old["id"]}


def target_check(project: Any, sid: str) -> dict[str, Any] | None:
    """The plan's structured target (``brief.target``: ``score``, or ``over_base`` resolved against the base's
    recorded score, with ``direction``) against the score of the model picked on a scored final slice. None when
    the plan gives no target score or no final is scored yet: the target's words are never parsed, and no other
    eval stands in for the pick."""
    try:
        from opentrain.evals.frozen import report
        from opentrain.kernel import metric
        from opentrain.kernel.plan import resolve_target, show

        brief = (show(project, sid) or {}).get("brief") or {}
        t = resolve_target(project, sid, brief.get("target"))
        if not isinstance(t, dict) or not isinstance(t.get("score"), (int, float)):
            return None
        have = None
        for test in report(project.state, sid)["tests"]:
            f = test["final"]
            if f["scored"] and f.get("pick") in f["scores"]:
                s = f["scores"][f["pick"]]
                have = {"score": s["mean_score"], "eval": s["eval"]}
        if have is None:
            return None
        higher = str(t.get("direction") or "higher").lower() != "lower"
        rule = t.get("text") or (f"{t.get('metric') or 'score'} {'≥' if higher else '≤'} {t['score']:g}")
    except Exception:  # noqa: BLE001 - no check: the report says so in words
        return None
    return {"rule": rule, "want": float(t["score"]), "have": have["score"], "eval": have["eval"],
            "met": metric.meets(float(have["score"]), float(t["score"]), higher)}


def rule_unmet(project: Any, sid: str) -> str:
    """For the wake-up: the agent's own rule, when the record says it is not met (else "")."""
    c = target_check(project, sid)
    if not c or c["met"]:
        return ""
    return (f"Your own rule isn't met: {c['rule']} (recorded best {c['have']:.3f} against {c['want']:.3f}, "
            f"{c['eval']}). Fix it, or ship and say in a sentence why.")


def intervals(project: Any, sid: str) -> str:
    """For the final report: each scored final slice's pick against the other models scored there, with the
    recorded comparison's interval, so a gain called real stands next to its evidence."""
    out = []
    try:
        from opentrain.evals.datasets import get
        from opentrain.evals.frozen import report

        for t in report(project.state, sid)["tests"]:
            f = t["final"]
            pick = f["scores"].get(f.get("pick") or "") if f["scored"] else None
            if not pick:
                continue
            for model, s in f["scores"].items():
                if model == f["pick"]:
                    continue
                r = _paired(get(project.state, pick["eval"]), get(project.state, s["eval"]))
                if r:
                    lo, hi = r["interval"]
                    out.append(f"{f['pick']} vs {model} on {t['id']}: {r['gain']:+.3f} "
                               f"({r['level']:.0%} interval {lo:+.3f} to {hi:+.3f}, "
                               f"{'beyond noise' if r['better'] else 'within noise'})")
    except Exception:  # noqa: BLE001 - the report goes without it
        return ""
    return "; ".join(out)


OUT_OF_TIME = "Not run: the time limit is up and the work is being stopped. Write your final report instead."
def scores(project: Any, sid: str) -> str:
    """The final report's scores line, filled from the eval record (``evals.frozen.report_line``), copied as given:
    a number the agent writes elsewhere is a note, and missing evidence reads UNVERIFIED."""
    try:
        from opentrain.evals.frozen import report_line

        line = report_line(project.state, sid)
    except Exception:  # noqa: BLE001 - the report is written without it
        line = "UNVERIFIED: the eval record could not be read"
    iv = intervals(project, sid)
    if iv:
        return f"{line} · {iv} (copy this line as given: it comes from the eval record; a gain you call real " \
               "goes with its interval)"
    return f"{line} (copy this line as given: it comes from the eval record)"


def targets(project: Any, sid: str) -> str:
    """The final report's targets line: the plan's own "done" (what good enough is), met, missed or not measured,
    so a run that stopped short of it never reads as finished. Read from the record where the rule names a score
    (``target_check``)."""
    c = target_check(project, sid)
    if c:
        return (f"the plan's goal ({c['rule']}): {'met' if c['met'] else 'missed'} by the record (best "
                f"{c['have']:.3f} against {c['want']:.3f}, {c['eval']}); copy this as given")
    try:
        from opentrain.kernel.plan import show

        done = ((show(project, sid) or {}).get("brief") or {}).get("done")
    except Exception:  # noqa: BLE001 - the report is written without it
        done = None
    goal = f"the plan's goal ({done})" if done else "the goal you worked toward"
    return f"{goal}: met, missed or not measured, each with the number that says so"


TIMED_IDLE = 3  # replies in a row with no tool call before a timed run ends early: it has nothing left to try


def differs_line(project: Any, sid: str) -> str:
    """For the final report: how the chat's plan differed from its filed design, with the reason recorded."""
    from opentrain.kernel.plan import show

    d = (show(project, sid) or {}).get("differs") or {}
    if not d.get("items"):
        return ""
    said = "; ".join(f"{x['part']}: {x['design']} in the design, {x['plan']} in the plan" for x in d["items"])
    return (f"\nThe plan differed from the filed recipe design ({said}; reason: {d.get('why') or 'none recorded'}): "
            "say so in a line after them.")


def asked_line(project: Any, sid: str) -> str:
    """For the final report: asked versus built, from the request record (each quote of the person's, its reading,
    what was built and each check's result; UNVERIFIED where none ran), to copy as it is."""
    from opentrain.kernel import requirements
    from opentrain.kernel.plan import root_session

    lines = requirements.asked_lines(project, root_session(project, sid))
    if not lines:
        return ""
    return "\nAfter them, copy this as it is under **Asked versus built:** (from the request record):\n" + "\n".join(lines)


def _root(project: Any, sid: str) -> dict[str, Any]:
    from opentrain.kernel.plan import root_session

    return project.session(root_session(project, sid)) or {}


def deadline(project: Any, sid: str | None) -> float | None:
    """When a timed autonomous run ends (epoch seconds), or None: no time limit ("until done"), or the mode is
    off. A limit chosen before the chat had a turn starts counting now."""
    if not sid or not is_on(project, sid):
        return None
    try:
        root = _root(project, sid)
    except KeyError:
        return None
    meta = root.get("metadata") or {}
    minutes = meta.get("auto_minutes")
    if not minutes:
        return None
    until = meta.get("auto_until")
    if not until:
        until = time.time() + float(minutes) * 60
        project.store.update("session", root["id"], {"metadata": {"auto_until": until}})
    return float(until)


def time_left(project: Any, sid: str | None) -> float | None:
    """Seconds left of a timed autonomous run (0 once it is up), or None when there is no time limit."""
    until = deadline(project, sid)
    return None if until is None else max(0.0, until - time.time())


def say_left(seconds: float) -> str:
    m = int(seconds // 60)
    if m >= 120:
        return f"about {round(m / 60)} hours"
    if m >= 60:
        return f"1 hour {m - 60} minutes" if m > 60 else "1 hour"
    return f"{max(1, m)} minute{'s' if m != 1 else ''}"


def system(project: Any, sid: str | None) -> str:
    """The prompt's autonomous-mode section, with the time limit when there is one (a fixed clock time, so the
    prompt stays the same from step to step)."""
    until = deadline(project, sid)
    if until is None:
        return SYSTEM
    end = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(until))
    return SYSTEM + f"\nYou have until {end} (check with `date -u`). Plan your work to fit it."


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


_KEEP = object()


def set_mode(project: Any, sid: str, on: bool, minutes: Any = _KEEP) -> dict[str, Any]:
    """Turn the mode on or off for a chat; turning it on settles everything already waiting on the person.
    ``minutes``: the run's time limit (None or 0: until done), counted from now in a chat with messages, else from
    its first step; left out, the limit stays."""
    from opentrain.kernel.plan import reopen_if_autonomous, root_session

    root = root_session(project, sid)
    meta: dict[str, Any] = {"autonomous": bool(on)}
    if on:
        meta["auto_cut"] = None  # a run cut off at its time limit can be started again
    if minutes is not _KEEP:
        m = float(minutes or 0)
        if m < 0:
            raise ValueError("minutes must be 0 or more")
        # the clock starts when the work does: now in a chat already under way, else at its first step
        started = bool(project.store.find("message", session_id=root, limit=1))
        meta.update({"auto_minutes": m or None, "auto_until": time.time() + m * 60 if m and started else None,
                     "auto_time_up": None, "auto_nudges": None})
    session = project.store.update("session", root, {"metadata": meta})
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
