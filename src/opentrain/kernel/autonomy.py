"""Autonomous mode: OpenTrain makes the person's calls itself and carries the work through to the end.

A chat is autonomous when its root session's ``metadata.autonomous`` is true (subagents follow their parent).
Turned on from the app's switch, ``opentrain run --autonomous``, or ``POST /api/session/{sid}/autonomous``.
In it:

- a plan is approved the moment it is set, and a page's go-ahead (its first option) is chosen when it is made;
- proposed steps are approved, and a permission rule's ``ask`` is allowed (a ``deny`` still denies);
- a question takes the agent's recommended answer at once;
- when the agent stops with approved steps left (also after stopping a job: that is a step of the work, not the
  end of it), or ends its reply with a question, it is told to make the call and carry on
  (``Runner.AUTO_NUDGES`` times a chat at most, not per turn). An answer in words only to the reminder ends the
  turn. Once a version shipped through the gate, or the approved plan has no steps left,
  the run ends there unless its work list still has open items (the delivery step among them) or its own target
  is not met: then it is woken with the spend, the room left, what the last step gained and with what interval,
  what the room buys and what is untried (``work_nudge``), and it decides what is worth running next. It ends when
  the agent ends it with ``plan end`` and its reason, when replies carry no work, when a spend limit has no room
  for another measured job, or when the person cancels.

A time limit (``metadata.auto_minutes``, chosen beside the switch: 1h, 4h, 24h, any number of minutes, or none
for "until done") changes when the run ends. Until ``metadata.auto_until`` (stamped when the mode is turned on in a chat
already under way, else at its first step), the agent is pushed on even once the work is finished: to check it and keep improving
toward the goal. The agent is told the limit the person set (its whole length) but never a countdown or the clock;
it decides what to run, not when the run is over: its own ``plan end`` is kept as its reason and the run goes on,
unless it says the person asked for the end (``person_asked``). That, like their Stop, holds the run
(``metadata.auto_held``) until they write or turn the mode on again. Replies with no work in them only space the
reminders out (``TIMED_PAUSES``). Once the
time is up the cutoff is hard (``Runner.cutoff``, within ``Runner.DEADLINE_EVERY`` seconds): the turn and its subagents are stopped, every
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
         "yourself (take your recommended option), say what you chose, and carry on with the work. If something "
         "outside your reach blocks it (a missing key or account), say exactly what. To end the run, use "
         "`plan end` with your reason.")
SYSTEM = ("# Autonomous mode\n"
          "The person turned on autonomous mode for this chat: they will not approve, answer or click anything. "
          "Your plan is approved when you set it, steps you propose are approved, and questions take your "
          "recommended answer at once. So decide as they would want: pick the recipe most likely to meet the "
          "goal, check results, keep to any limit they gave, and carry the work through "
          "to the end (shipped, with the result checked) without stopping to ask. Say what you decided as you go.")
OFF = ("# Autonomous mode\n"
       "Autonomous mode is off for this chat: any autonomous-mode instructions given earlier do not apply. "
       "Plans, steps that spend and questions wait for the person.")
TURNED_ON = ("Autonomous mode is now on for this chat: the person will not approve or answer anything. Carry on "
             "with the work, make each call yourself, and finish it.")

KEEP_GOING = ("The run is still on and nobody will write to you, so do not wait or hold: do the next thing that would "
              "move the goal most.")
JOB_GOING = ("The run is still on and a job of it is going; its result will wake you. Nobody will write to you: if "
             "something else would move the goal meanwhile, do it.")
NO_ROOM = "The person's spend limit has no room for another paid step; work that costs nothing can go on."
TIMED = ("The person gave this run {limit}, counted from its start, to be used in full. OpenTrain stops it when that "
         "is up and keeps the best result you saved; you get no countdown. When one direction is used up or the goal "
         "is met, go on with what would improve or confirm the result most. `plan end` ends the run early only when "
         "the person asked you to stop (`person_asked`).")
TIMED_END = ("Recorded, and the run goes on: the person gave it a time limit, and only they or that limit end it. Do "
             "the next thing that would move the goal most. If the person did ask you to stop, call it again with "
             "`person_asked`.")
TIMED_HELD = "Recorded. The run is held as the person asked: it goes on when they write or turn the mode on again."
REPORT = ("Your time is up, so OpenTrain stopped the work{stopped}. Tools are off. Write the final report from what "
          "you already have, as exactly these six lines and nothing before them:\n"
          "**Best:** the best result, how much it improved on the start, and where it is\n"
          "**Scores:** {scores}\n"
          "**Targets:** {targets}\n"
          "**Stopped:** what was stopped unfinished (or nothing)\n"
          "**Spent:** {spent}\n"
          "**Next:** the one thing you would do next with more time\n"
          "You may add a few short lines after them.")
REPORT_AGAIN = ("Your final report is not written yet: the server restarted, or the engine failed. The time is up and tools are off: write "
                "the whole report now, from what you already have, as the lines Best, Scores, Targets, Stopped, Spent "
                "and Next.")
WORK_NUDGE = "Run still open: {room}.{buys}{rule}{ship}{next}{end}"
WORK_NUDGE_END = " If you judge nothing left is worth running, end the run with `plan end` and your reason."
WORK_REPORT = "\nThe work list, from the record (show it in the report as it stands):\n{lines}"


UNTRIED_SHOWN = 8
"""Untried or open items a wake-up names; the rest are counted ("and N more"), all of them in `plan show`."""


def work_nudge(items: list[dict[str, Any]], left: str, *, buys: str = "", rule: str = "",
               next_up: list[dict[str, Any]] | None = None, timed: bool = False) -> str:
    """The wake-up once the plan is done with work open: the spend and the room left first (``room_text``), what
    that buys, the agent's own rule when the record says it is not met, the open ship step (an item of kind
    ``final``), then the next things to try (open items, and the work list's next-to-try). ``timed``: a run with a time
    limit is not the agent's to end, so ``plan end`` is not offered."""
    ship = [i for i in items if i.get("kind") == "final"]
    titles = [f"{i['id']} {i['title']}" for i in items if i.get("kind") != "final"]
    titles += [f"{e['title']} ({e.get('status') or 'open'})" for e in next_up or []
               if not any(e["title"] in t for t in titles)]
    more = f"; and {len(titles) - UNTRIED_SHOWN} more (`plan show`)" if len(titles) > UNTRIED_SHOWN else ""
    return WORK_NUDGE.format(
        end="" if timed else WORK_NUDGE_END,
        room=left, buys=f" {buys.strip()}" if buys and buys.strip() else "", rule=f" {rule}" if rule else "",
        ship=(" Delivery step open: " + "; ".join(f"{i['id']} {i['title']}" for i in ship) + ".") if ship else "",
        next=(" Untried or open: " + "; ".join(titles[:UNTRIED_SHOWN]) + more + ".") if titles else "")


def room_text(r: dict[str, Any], gain: dict[str, Any] | None = None) -> str:
    """Spend so far and the room left (``worklist.room``), and what the last step gained, with its interval."""
    spent = f"${float(r.get('spent') or 0):.2f} spent"
    if r.get("usd_limit") is not None:
        out = f"{spent}, ${float(r.get('usd_left') or 0):.2f} of the ${float(r['usd_limit']):.2f} limit left"
    else:
        out = f"{spent}, no spend limit"
    if gain:
        lo, hi = gain["interval"]
        out += (f"; newest trained version {gain.get('model') or gain['eval']} against the best earlier "
                f"{gain.get('against_model') or gain['against']} on {gain['dataset']} (same rows, grader and "
                f"settings): {gain['gain']:+.3f} in the metric's better direction ({gain['level']:.0%} interval "
                f"{lo:+.3f} to {hi:+.3f})")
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


def _alike(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Two evals that measure the same thing: same dataset, split, grader, answering settings and held-out rows."""
    from opentrain.evals.datasets import _same_grader, settings

    return (a.get("dataset") == b.get("dataset") and a.get("split") == b.get("split")
            and _same_grader(a.get("grader"), b.get("grader") or {"type": "judge"})
            and settings(a.get("inference")) == settings(b.get("inference"))
            and a.get("heldout_sha") == b.get("heldout_sha"))


def last_gain(project: Any, sid: str) -> dict[str, Any] | None:
    """Information for the wake-up, never a cut: the newest eval of a trained version against the best earlier
    eval of another model that measured the same thing (``_alike``), paired on the rows both graded, with its
    interval. ``gain`` is the improvement in the metric's own direction (``kernel.metric``: for a lower-is-better
    metric a drop is a gain). The base model or a teacher is never the new side. None when nothing compares."""
    try:
        from opentrain.kernel import metric
        from opentrain.kernel.complete import is_version

        evals = _chat_evals(project, sid)
        new = next((r for r in evals if is_version(r.get("target") or "")), None)
        if new is None:
            return None
        higher = metric.higher_better(new)
        if higher is None:
            return None  # no record field says which way is better: no gain to claim
        pool = [r for r in evals if r["id"] != new["id"] and r.get("target") != new.get("target")
                and float(r.get("time") or 0) <= float(new.get("time") or 0) and _alike(r, new)
                and metric.higher_better(r) in (higher, None)]
        if not pool:
            return None
        old = max(pool, key=lambda r: r["summary"]["mean_score"] if higher else -r["summary"]["mean_score"])
        t = _paired(new, old) if higher else _paired(old, new)
    except Exception:  # noqa: BLE001 - unreadable records: no claim either way
        return None
    if t is None:
        return None
    return {"gain": t["gain"], "beyond": bool(t["better"]), "interval": t["interval"], "level": t["level"],
            "dataset": new["dataset"], "eval": new["id"], "against": old["id"], "model": new.get("target"),
            "against_model": old.get("target")}


def _target_reads(project: Any, sid: str, t: dict[str, Any]) -> list[dict[str, Any]]:
    """The delivered pick's recorded value for the target on each scored frozen final it is read on: the test the
    target names (``test`` or ``dataset``), else every test recording a metric of the target's ``metric`` name; with
    neither, the one scored test when there is exactly one. Each with the pick's eval record for its direction."""
    from opentrain.evals.datasets import get
    from opentrain.kernel.requirements import _delivered, _metrics

    rows = _delivered(project, sid)
    if t.get("test") or t.get("dataset"):
        from opentrain.evals.frozen import report

        on = {x["id"] for x in report(project.state, sid)["tests"]
              if t.get("test") in (None, x["id"]) and t.get("dataset") in (None, x["dataset"])}
        rows = [d for d in rows if d["test"] in on]
    name = " ".join(str(t.get("metric") or "").split()).lower()
    out = []
    for d in rows:
        got = _metrics(d["score"]).get(name) if name else None
        if got is None and name:
            continue  # this test does not record the target's metric: never read another number in its place
        value = got[0] if got else float(d["score"].get("value", d["score"]["mean_score"]))
        out.append({"value": value, "eval": d["score"]["eval"], "test": d["test"],
                    "unit": got[2] if got else (d["score"].get("unit") if d["score"].get("metric") else "fraction"),
                    "record": get(project.state, d["score"]["eval"]), "bases": d.get("bases") or {}})
    if not name and not (t.get("test") or t.get("dataset")) and len({d["test"] for d in out}) != 1:
        return []  # several tests and nothing says which one the target is read on
    return out


def target_check(project: Any, sid: str) -> dict[str, Any] | None:
    """The plan's structured target (``brief.target``: ``score``, or ``over_base`` resolved against the base's
    recorded score) against the delivered pick's recorded score on the frozen test it is read on
    (``_target_reads``: the named test, or the test recording the target's metric). Which way is better comes from
    the pick's eval record (``kernel.metric``), the target's ``direction`` only as a fallback. None when the plan
    gives no target score, no scored final records it, or nothing says the direction: not measured. The target's
    words are never parsed, and no other eval stands in for the pick."""
    try:
        from opentrain.kernel import metric
        from opentrain.kernel.plan import base_model_of, is_base, resolve_target, show
        from opentrain.kernel.requirements import _metrics, _unit_clash

        brief = (show(project, sid) or {}).get("brief") or {}
        written = brief.get("target") if isinstance(brief.get("target"), dict) else {}
        relative = written.get("over_base") is not None and written.get("score") is None
        t = written if relative else resolve_target(project, sid, brief.get("target"))
        if not isinstance(t, dict) or not (relative or isinstance(t.get("score"), (int, float))):
            return None
        reads = _target_reads(project, sid, t)
        ways = {metric.higher_better(r["record"], t) for r in reads}
        if not reads or len(ways) != 1 or None in ways:
            return None
        higher = ways.pop()
        if relative:  # against the base scored on the same final, read the same way: no other eval stands in
            base = base_model_of(project, sid)
            name = " ".join(str(t.get("metric") or "").split()).lower()
            for r in reads:
                b = next((v for m, v in r["bases"].items() if is_base(m, base)), None)
                got = _metrics(b).get(name) if b and name else None
                bv = got[0] if got else (float(b.get("value", b.get("mean_score"))) if b and not name else None)
                if bv is None:
                    return None  # the base was not scored on this final, or not on the target's metric
                r["want"] = bv + (1.0 if higher else -1.0) * float(t["over_base"])
        if any(_unit_clash({"metric": t.get("metric") or "score", "unit": t.get("unit")}, r["unit"]) for r in reads):
            return None  # as for a check: compared only when the target and the test state the same unit
        for r in reads:
            r.setdefault("want", float(t.get("score", 0.0)))
        rule = t.get("text") or (f"{t.get('metric') or 'score'} {'≥' if higher else '≤'} "
                                 + (f"base {'+' if higher else '-'} {t['over_base']:g}" if relative
                                    else f"{t['score']:g}"))
        met = all(metric.meets(r["value"], r["want"], higher) for r in reads)
        worst = min(reads, key=lambda r: (r["value"] - r["want"]) * (1 if higher else -1))
        want = worst["want"]
    except Exception:  # noqa: BLE001 - no check: the report says so in words
        return None
    return {"rule": rule, "want": want, "have": worst["value"], "eval": worst["eval"], "met": met}


def rule_unmet(project: Any, sid: str) -> str:
    """For the wake-up: the agent's own rule, when the record says it is not met (else "")."""
    c = target_check(project, sid)
    if not c or c["met"]:
        return ""
    return (f"The plan's target is not met by the record: {c['rule']} (the final pick's {c['have']:.3f} against "
            f"{c['want']:.3f}, {c['eval']}).")


def intervals(project: Any, sid: str) -> str:
    """For the final report: each scored final slice's pick against the other models scored there, with the
    recorded comparison's interval, so a gain called real stands next to its evidence. The gain is in the metric's
    better direction (``kernel.metric``: for a lower-is-better metric a drop is a gain); with no direction recorded
    the raw difference is shown with no verdict."""
    out = []
    try:
        from opentrain.evals.datasets import get
        from opentrain.evals.frozen import report
        from opentrain.kernel import metric

        for t in report(project.state, sid)["tests"]:
            f = t["final"]
            pick = f["scores"].get(f.get("pick") or "") if f["scored"] else None
            if not pick:
                continue
            for model, s in f["scores"].items():
                if model == f["pick"]:
                    continue
                mine, theirs = get(project.state, pick["eval"]), get(project.state, s["eval"])
                higher = metric.higher_better(mine)
                r = _paired(mine, theirs) if higher is not False else _paired(theirs, mine)
                if r:
                    lo, hi = r["interval"]
                    if higher is None:  # nothing says which way is better: the raw difference, no verdict
                        out.append(f"{f['pick']} vs {model} on {t['id']}: {r['gain']:+.3f} raw difference "
                                   f"({r['level']:.0%} interval {lo:+.3f} to {hi:+.3f}; the record does not say "
                                   "whether higher or lower is better)")
                        continue
                    out.append(f"{f['pick']} vs {model} on {t['id']}: {r['gain']:+.3f} in the metric's better "
                               f"direction ({r['level']:.0%} interval {lo:+.3f} to {hi:+.3f}, "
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
        return (f"the plan's goal ({c['rule']}): {'met' if c['met'] else 'missed'} by the record (the pick's "
                f"{c['have']:.3f} against {c['want']:.3f}, {c['eval']}); copy this as given")
    try:
        from opentrain.kernel.plan import show

        brief = (show(project, sid) or {}).get("brief") or {}
    except Exception:  # noqa: BLE001 - the report is written without it
        brief = {}
    done, t = brief.get("done"), brief.get("target")
    goal = f"the plan's goal ({done})" if done else "the goal you worked toward"
    if isinstance(t, dict) and isinstance(t.get("score"), (int, float)):
        return (f"{goal}: not measured by the record (no scored final test records "
                f"{t.get('metric') or 'the target'}{' on ' + t['test'] if t.get('test') else ''}, or the record does "
                "not say which way is better); copy this as given")
    return f"{goal}: met, missed or not measured, each with the number that says so"


TIMED_IDLE = 3  # replies in a row with no tool call before the turn is let end; the next reminder comes after a pause
TIMED_PAUSES = (300.0, 600.0, 1200.0, 1800.0)
"""Seconds a quiet timed run rests before it is woken again, longer each time nothing comes of it (the last one
repeats): the run lasts until its time is up without a reminder a minute, each of which costs a whole turn."""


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


def timed(project: Any, sid: str | None) -> bool:
    """An autonomous run with a time limit. Its agent is told the limit the person set, never a countdown: a
    clock in view made agents rush and end runs with most of their time unused, on reasons the time did not bear."""
    return deadline(project, sid) is not None


def system(project: Any, sid: str | None) -> str:
    """The prompt's autonomous-mode section; with a time limit, the limit the person set (its whole length, so the
    agent sizes its work to it) and that OpenTrain ends it, never a countdown of what is left."""
    if not timed(project, sid):
        return SYSTEM
    minutes = float(((_root(project, sid).get("metadata") or {}).get("auto_minutes")) or 0)
    return SYSTEM + "\n" + TIMED.format(limit=say_limit(minutes))


def say_limit(minutes: float) -> str:
    """The whole time limit the person set, in words ("2 hours", "90 minutes"): the size of the run, not what is
    left of it."""
    m = int(round(minutes))
    if m >= 120 and m % 60 == 0:
        return f"{m // 60} hours"
    if m == 60:
        return "1 hour"
    return f"{m} minute{'s' if m != 1 else ''}"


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
    from opentrain.kernel import worklist
    from opentrain.kernel.plan import reopen_if_autonomous, root_session

    root = root_session(project, sid)
    meta: dict[str, Any] = {"autonomous": bool(on)}
    if on:
        # the person starts it (again): a cutoff, a hold, an earlier `plan end` or a count of quiet turns is over
        meta.update({"auto_on_at": time.time(), "auto_cut": None, "auto_held": None, "auto_rests": None, "idle_turns": 0,
                     "auto_reporting": None, "auto_report_tries": None})
        worklist.reopen(project, root)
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
