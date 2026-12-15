"""A chat's plan: the recipe's steps as live data, approved once, each paid step checked against it.

The agent sets the plan (``plan_set``) from the recipe it chose: one step per paid or long job (score the
base, Claude solves training tasks, SFT, a keep-what-passes round, score again), each with its estimate.
The person sees it live beside the chat, drops any step they do not want and approves the rest once.
From then on each such job must match an approved step of its kind: a dropped step cannot run, and
nothing paid runs before the approval. After it, a step the plan has run again (a retry after a fix, a
smoke run before the real one) runs and joins the plan, marked as added, so nothing is hidden. A kind of
step the plan never listed, a kind the person dropped, anything paid after the plan has finished and the
person asked for more, and any job once the plan has spent more than its estimate allows all need the plan
set again, which needs approving again (at once in autonomous mode). Turning autonomous mode off hands the
steps it approved but did not run back to the person. The checks are code, not prompts.

A step's state, cost and result are read from its job as it runs; nobody hand-updates them. Every paid job
(training, ladders, evals, labelling, GEPA, sampling, commands, serving) is linked to its step, so the step
completes when its job ends. Which eval step a job takes is structural: a step's ``about`` (base or version),
given or read from where it stands (before any training step: the base), never its label.

What approving the plan covers (``covers``, checked in ``kernel.permission``): each step's job, its spend
within the step's estimate (or the plan's room), and what the step ``sends`` (training rows to the person's own
trainer, ...). A step planned ``priced_after`` an earlier one is asked once, with the real price, when it comes
due; that price joins the plan. Promoting, serving and publishing weights are covered only by a step whose
``approves`` names them; otherwise they ask with a card when they come. A typed "approve the plan" (or a
go-ahead sent as a reply to the plan card) approves it like the button; a bare "yes" does not.
"""

from __future__ import annotations

import functools
import re
import time
from typing import Any

KINDS = {
    "sample_frontier": "Claude (or Codex) solves a few training tasks, only because you asked (uses your Claude plan's limits)",
    "sample_base": "the untrained base model tries training tasks",
    "sample_version": "a trained version tries training tasks (a keep-what-passes round)",
    "teach": "a teacher model (Claude on your Anthropic key, or an open model on your Modal account) solves training "
             "tasks: its passes become training data, and eval candidates it never solves leave the eval",
    "eval": "score a model on the sealed tasks",
    "train": "train on a cluster (SFT or another method)",
    "prompt": "GEPA rewrites the system prompt on training rows (`run dataset method=prompt`): calls to the task "
              "and reflection models",
    "ladder": "climb the rungs the agent chose (`run ladder`), each measured on a dev slice, stopping when one is "
              "good enough; its estimate is the cap for every rung",
    "command": "a command or script run as a job (the user's own environment, harness, cluster): its cost counts",
    "rewrite": "send commit diffs to Claude to write clearer task instructions (code leaves this machine)",
    "serve": "deploy a model server on Modal (bills while a container is up)",
}
"""Step kinds that need the plan: everything that costs money or runs long."""

SENDS = {
    "train": "the training rows go to your trainer account (Modal, RunPod, Tinker, ...) to train there",
    "ladder": "the training rows go to your trainer account for the training rungs; prompts go to the models it calls",
    "teach": "training tasks (or rows) go to the teacher model",
    "prompt": "training rows go to the task and reflection models",
    "rewrite": "commit diffs go to Claude on your login",
    "sample_frontier": "training tasks go to Claude (or Codex) on your login",
}
"""What leaves the machine when a step of this kind runs: shown on the plan, so approving it says what goes."""


class PlanError(ValueError):
    pass


ENDED_BADLY = ("failed", "cancelled")
ENDED = ("succeeded", *ENDED_BADLY)
GO = re.compile(r"^\s*(go|go ahead|yes|yep|yeah|ok|okay|approve[d]?|proceed|do it|start|run it|lgtm|sure)\b[\s.!]*$",
                re.I)
"""A bare go-ahead: approves the plan only as a reply to the plan card (``reply_to: plan``)."""
_PLAN = r"(?:the|this|that|your)\s+plan"
PLAN_GO = re.compile(
    r"^\s*(?:(?:yes|yep|yeah|ok|okay|sure|great|good)[,.!]*\s+)?(?:please\s+)?"
    r"(?:(?:i\s+)?approve(?:d)?|go\s+ahead\s+with|go\s+with|run|start|proceed\s+with|yes\s+to|ok(?:ay)?\s+with|"
    r"execute|do)\s+" + _PLAN + r"(?:[,.!]*\s*(?:go(?:\s+ahead)?|please|thanks?))?[\s.!]*$"
    r"|^\s*(?:the\s+)?plan\s+(?:is\s+)?(?:approved|looks\s+good|lgtm)(?:[,.!]*\s*(?:go(?:\s+ahead)?|run\s+it))?[\s.!]*$",
    re.I)
"""Words clearly about the plan ("approve the plan", "go ahead with the plan", "plan approved"): these approve it
typed anywhere in the chat. A bare "yes" does not: it may answer something else ("yes, use that dataset")."""


def _job(project: Any, step: dict[str, Any]) -> dict[str, Any]:
    return (project.store.get("job", step["job_id"]) if step.get("job_id") else None) or {}


def finished_at(project: Any, rec: dict[str, Any]) -> float | None:
    """When the plan's last step ended, if every step it kept has run to an end; else None (work left)."""
    ends = []
    for s in rec.get("steps") or []:
        if s.get("skipped"):
            continue
        job = _job(project, s)
        if job.get("state") not in ENDED:
            return None
        ends.append(float((job.get("time") or {}).get("ended") or job.get("updated") or 0))
    return max(ends) if ends else None


def _asked_since(project: Any, sid: str, t: float) -> bool:
    """The person wrote in this chat after ``t`` (job notices and reminders do not count)."""
    root = root_session(project, sid)
    return any(m.get("role") == "user" and float((m.get("time") or {}).get("created") or 0) > t
               for m in project.store.find("message", session_id=root))


def root_session(project: Any, sid: str) -> str:
    s = project.session(sid) or {}
    parent = s.get("parent_id")
    if not parent:
        return sid
    try:
        project.session(parent)  # subagents share the parent's plan when it still exists
    except KeyError:
        return sid
    return parent


def _record(project: Any, sid: str) -> dict[str, Any] | None:
    return next(iter(project.store.find("plan", session_id=root_session(project, sid))), None)


def _rules(i: int, then: Any) -> list[dict[str, str]]:
    """A step's decision rules, written before it runs: what each kind of result leads to next."""
    if not then:
        return []
    if not isinstance(then, list) or len(then) > 4:
        raise PlanError(f"step {i + 1}: then is a list of up to 4 {{if, next}} rules")
    out = []
    for r in then:
        if not isinstance(r, dict) or not str(r.get("if") or "").strip() or not str(r.get("next") or "").strip():
            raise PlanError(f"step {i + 1}: each rule in then is {{if: the result, next: what follows}}")
        out.append({"if": str(r["if"]).strip()[:160], "next": str(r["next"]).strip()[:160]})
    return out


def set_plan(project: Any, sid: str, recipe: str, steps: list[dict[str, Any]], goal: str = "",
             change: str = "", brief: dict[str, Any] | None = None, assumes: list[str] | None = None) -> dict[str, Any]:
    """Replace the chat's plan. A changed plan needs approving again; steps already run keep their job.

    ``goal``: what the person wants, in one paragraph that folds in every correction so far. ``change``: what
    this version changed and why. ``brief``: the spec in four short lines the page lays out as rows (``for``:
    what will call the model, ``data``: what it learns from, ``limits``: what it must fit and why, ``done``: good
    enough, checkable by hand). ``assumes``: what the agent took for granted that the person can correct with
    one click. Each step's ``then`` says, before it runs, what each kind of result leads
    to, so the decision after it is the one agreed in advance."""
    root = root_session(project, sid)
    old = _record(project, sid)
    # a step keeps its job only when that job is running or succeeded: a cancelled or failed run is history,
    # and the step it belonged to is still to do (never shown as "up next" pointing at a dead job)
    # A finished plan's successor is a new plan: none of the old jobs carry over.
    fresh = old is not None and finished_at(project, old) is not None
    done = {} if fresh else {s["id"]: s for s in old.get("steps", []) if s.get("job_id")
                             and _job(project, s).get("state") not in ENDED_BADLY} if old else {}
    clean = []
    trained = False  # an eval step after a training step scores a trained version, unless it says otherwise
    for i, s in enumerate(steps or []):
        kind = str(s.get("kind") or "")
        if kind not in KINDS:
            raise PlanError(f"step {i + 1}: kind must be one of {', '.join(KINDS)}")
        about = s.get("about")
        if about is not None and about not in ABOUT:
            raise PlanError(f"step {i + 1}: about is base (the untrained model) or version (a trained one)")
        if kind == "eval" and about is None:
            about = "version" if trained else "base"
        trained = trained or kind in TRAINS
        unpriced = s.get("estimate_usd") is None or bool(s.get("priced_after"))
        sid_ = str(s.get("id") or f"s{i + 1}")
        parallel = s.get("parallel_group")
        if parallel is not None and (not isinstance(parallel, str) or not parallel.strip() or len(parallel) > 60):
            raise PlanError(f"step {i + 1}: parallel_group must be a short name")
        clean.append({"id": sid_, "kind": kind, "label": str(s.get("label") or KINDS[kind])[:120],
                      "note": str(s.get("note") or "")[:300],
                      "estimate_usd": round(float(s.get("estimate_usd") or 0.0), 2),
                      "minutes": s.get("minutes"), "skipped": False, "then": _rules(i, s.get("then")),
                      "needs": _needs(i, s.get("needs")), "smoke": bool(s.get("smoke")) or _is_smoke(s),
                      **({"about": about} if about else {}),
                      **({"unpriced": True, "priced_after": str(s.get("priced_after") or "")[:60]} if unpriced else {}),
                      **({"approves": _approves(i, s.get("approves"))} if s.get("approves") else {}),
                      **({"parallel_group": parallel.strip()} if parallel else {}),
                      **({"job_id": done[sid_]["job_id"]} if sid_ in done and done[sid_]["kind"] == kind else {})})
    if not clean:
        raise PlanError("a plan needs at least one step")
    from opentrain.kernel.readiness import assess

    body = {"revision": (old or {}).get("revision", 0) + 1, "session_id": root, "recipe": str(recipe or "")[:80], "steps": clean, "approved": False,
            "updated": time.time(), "goal": str(goal or (old or {}).get("goal") or "")[:1200],
            "change": str(change or "")[:240], "brief": _brief(brief, (old or {}).get("brief")),
            "assumes": _assumes(assumes) if assumes is not None else (old or {}).get("assumes") or [],
            "readiness": assess(project, clean)}
    if old:
        project.store.update("plan", old["id"], body)
        return show(project, sid)
    project.store.create("plan", body)
    return show(project, sid)


BRIEF_KEYS = ("for", "data", "limits", "done")


def _brief(brief: Any, old: Any) -> dict[str, str]:
    """The spec as four short rows; a missing row is left out, and a plan set again without one keeps the last."""
    if not brief:
        return old or {}
    if not isinstance(brief, dict):
        raise PlanError("brief is {for, data, limits, done}: one short line each")
    return {k: " ".join(str(brief[k]).split())[:200] for k in BRIEF_KEYS if str(brief.get(k) or "").strip()}


def _assumes(assumes: Any) -> list[str]:
    if not isinstance(assumes, list) or len(assumes) > 5:
        raise PlanError("assumes is a list of up to 5 short lines")
    return [" ".join(str(a).split())[:120] for a in assumes if str(a).strip()]


STEP_FIELDS = ("id", "kind", "label", "note", "estimate_usd", "minutes", "then", "needs", "parallel_group", "about",
               "priced_after", "approves")
"""What a step given to ``set_plan`` may hold."""
ABOUT = ("base", "version")
TRAINS = ("train", "ladder", "prompt", "sample_version")
GOES_OUT = re.compile(r"^(promote|serve|publish(?: public)? [\w.-]+/[\w.-]+)$")


def _approves(i: int, approves: Any) -> list[str]:
    """What else the step's approval covers, beyond its job: putting a version live (``promote``), changing
    what ``opentrain serve`` answers (``serve``), uploading weights to a Hugging Face repo
    (``publish owner/name``, private; ``publish public owner/name``). Shown on the plan card; nothing of
    this happens on a plan's approval unless a step names it (else it asks the person when it comes)."""
    if not isinstance(approves, list) or len(approves) > 4:
        raise PlanError(f"step {i + 1}: approves is a list of up to 4 of: promote, serve, publish owner/name, "
                        "publish public owner/name")
    out = [" ".join(str(a).split()) for a in approves]
    if bad := [a for a in out if not GOES_OUT.match(a)]:
        raise PlanError(f"step {i + 1}: approves may hold promote, serve, publish owner/name or publish public "
                        f"owner/name; not {bad[0]!r}")
    return out


def _needs(i: int, needs: Any) -> list[str]:
    """What a step needs, as the agent names it (docker, modal, tinker, anything): checked when the plan is set."""
    if not needs:
        return []
    if not isinstance(needs, list) or len(needs) > 8:
        raise PlanError(f"step {i + 1}: needs is a list of up to 8 names (docker, modal, tinker, ...)")
    return [str(n).strip()[:60] for n in needs if str(n).strip()]


def approve(project: Any, sid: str, skip: list[str] | None = None, by: str = "person") -> dict[str, Any]:
    """Approve the chat's plan minus ``skip``. ``by``: the person, or ``autonomous`` (autonomous mode)."""
    rec = _record(project, sid)
    if rec is None:
        raise PlanError("this chat has no plan to approve")
    skip = set(skip or [])
    steps = [{**s, "skipped": s["id"] in skip} for s in rec["steps"]]
    now = time.time()
    history = rec.get("approvals", [])
    if not rec.get("approved"):
        history = [*history, {"revision": rec.get("revision", 1), "at": now, "steps": steps,
                              "goal": rec.get("goal", "")}]
    from opentrain.kernel.readiness import assess

    # checked again: the machine may have changed since the plan was made (Docker closed, a key added)
    readiness = assess(project, [s for s in steps if not s.get("skipped")])
    project.store.update("plan", rec["id"], {"steps": steps, "approved": True, "approved_at": now, "approved_by": by,
                                            "approvals": history, "readiness": readiness})
    from opentrain.app import artifacts

    artifact_id = f"plan-{rec['id']}".lower()
    if not artifacts.latest(project.state, artifact_id):
        artifacts.save(project.state, id=artifact_id, kind="canonical_plan", title="Plan", session_id=rec["session_id"],
                       source="system", blocks=[{"type": "text", "text": "The approved plan, updated as its steps run."}])
    return show(project, sid)


def by_person(rec: dict[str, Any]) -> bool:
    """The person approved the plan themselves: its button or their words, not autonomous mode or --yes."""
    return str(rec.get("approved_by") or "person").startswith("person")


def approve_in_words(project: Any, sid: str, text: str, reply_to: str | None = None) -> bool:
    """The person approved the waiting plan in words: a reply clearly about the plan ("approve the plan", "go
    ahead with the plan"), or a bare go-ahead ("yes", "go") sent as a reply to the plan card
    (``reply_to="plan"``). Recorded as given in words. A "yes" typed in the chat otherwise approves nothing (it
    may answer something else); a question or a longer message neither: the agent reads it as usual. The
    plan's Approve button is the other way (``approve``)."""
    rec = _record(project, sid)
    if rec is None or rec.get("approved"):
        return False
    text = text or ""
    if not (PLAN_GO.match(text) or (reply_to == "plan" and GO.match(text))):
        return False
    approve(project, sid, by="person (in words)")
    return True


def reopen_if_autonomous(project: Any, sid: str) -> bool:
    """Autonomous mode was turned off: a plan it approved with steps not yet run waits for the person again.
    What already ran stays as it is; nothing running is stopped."""
    rec = _record(project, sid)
    if rec is None or not rec.get("approved") or rec.get("approved_by") != "autonomous":
        return False
    if not any(not s.get("skipped") and not s.get("job_id") for s in rec["steps"]):
        return False
    project.store.update("plan", rec["id"], {"approved": False, "approved_by": None,
                                            "change": "autonomous mode was turned off: waiting for your approval"})
    return True


def require(project: Any, sid: str, kind: str, smoke: bool = False, about: str | None = None) -> str:
    """The plan step this job is for. Before the person approves the plan nothing paid runs (PlanError,
    shown to the agent). After it, a planned step may run again (a retry after a fix, a smoke run first):
    such a job is added to the plan, marked, so the person sees it with its cost. A kind the approved plan
    never listed, or one the person dropped, is refused, and so is everything once the plan's spend passes
    its estimate times ``SPEND_SLACK``: the approval covers what the person saw, no more."""
    rec = _record(project, sid)
    proposal = _approved_proposal(project, sid, kind)
    if proposal is not None and (rec is None or not rec.get("approved")):
        # the person approved this very step through `propose`: that is the go-ahead, not a second gate to pass
        return _proposal_step(project, sid, rec, kind, proposal)
    from opentrain.kernel import autonomy

    by = autonomy.approver(project, sid)  # autonomous mode or `opentrain run --yes`: nobody waits on the person
    again = ("revise the plan (plan_set); " + (f"it is approved automatically ({by})" if by else
                                               "the person approves it again on the Plan tab"))
    if rec is None:
        raise PlanError("Not run (plan gate): this costs money or runs long and the chat has no plan. To clear it: "
                        "set the plan (plan_set)" + (f"; it is approved automatically ({by})" if by else
                                                     ", so the person can see every step and approve it"))
    if not rec.get("approved"):
        if by:
            approve(project, sid, by=by)
            rec = _record(project, sid) or rec
        elif _unattended(project, sid):
            raise PlanError("Not run (plan gate): the plan is not approved, and in this unattended run (`opentrain "
                            "run` without --yes) nobody can approve it. Stop here and say what the plan needs; the "
                            "person can approve it in the app or rerun with --yes")
        else:
            raise PlanError("Not run (plan gate): the plan is waiting for the person's approval on the Plan tab; "
                            "nothing paid runs before it. To clear it: end your turn and wait for the approval (do "
                            "not also `propose` this step)")
    ended = finished_at(project, rec)
    if ended is not None and _asked_since(project, sid, ended):
        raise PlanError("Not run (plan finished): this chat's plan is finished and the person has asked for more "
                        "since. To clear it: set a new plan for this request (plan_set: every paid or long step, "
                        "with its estimate, or priced_after <step> where it is not known yet)"
                        + (f"; it is approved automatically ({by})" if by else "; the person approves it on the Plan tab"))
    from opentrain.kernel.proposals import SPEND_SLACK, slack

    shown = show(project, sid) or {}
    if _counted_spend(shown) > slack(shown.get("estimate_usd") or 0.0):
        raise PlanError(f"Not run (plan spend limit): the approved plan has spent ${shown['spent_usd']:.2f}, more "
                        f"than its ${shown.get('estimate_usd') or 0.0:.2f} estimate allows (x{SPEND_SLACK:g} + $0.05). "
                        f"To clear it: {again}, with what the rest really costs")
    of_kind = [s for s in rec["steps"] if s["kind"] == kind]
    if not of_kind and proposal is not None:
        # the plan has no step of this kind, but the person approved this very job through `propose`: that is
        # their go-ahead for it, shown in the plan as an added step with its cap
        return _proposal_step(project, sid, _record(project, sid) or rec, kind, proposal)
    if not of_kind:
        raise PlanError(f"Not run (plan scope): the approved plan has no step of this kind ({kind}: "
                        f"{KINDS.get(kind, kind)}), so the approval does not cover it. To clear it: {again}, with "
                        "the step added")
    if all(s.get("skipped") for s in of_kind):
        raise PlanError(f"Not run (plan scope): the person removed this step ({of_kind[0]['label']}) from the plan; "
                        "do not run it")
    keep = [s for s in of_kind if not s.get("skipped") and not s.get("job_id")]
    # a smoke run takes a step planned as one ("Smoke run: ..."), never the real run's step, and the other way round
    keep = [s for s in keep if _is_smoke(s) == smoke]
    if about is not None:  # which of the planned steps of this kind: base or a trained version
        fits = [s for s in keep if _is_base(s, rec["steps"]) == (about == "base")]
        if fits:
            return fits[0]["id"]
        # every step that fits already has its job: this is that step again (a retry after a failure, a rerun),
        # not the next planned step of the kind, which is for something else ("Score again" is not the base)
        ran = [s for s in of_kind if not s.get("skipped") and s.get("job_id") and _is_base(s, rec["steps"]) == (about == "base")]
        if ran:
            step = {"id": f"a{len(rec['steps']) + 1}", "kind": kind, "label": ran[0]["label"], "of": ran[0]["id"],
                    "note": "run again after approval", "estimate_usd": 0.0, "minutes": None, "skipped": False,
                    "added": True, "then": [], "about": about, "smoke": smoke}
            project.store.update("plan", rec["id"], {"steps": [*rec["steps"], step]})
            return step["id"]
    if keep:
        return keep[0]["id"]
    if smoke:  # a check before the real run, not planned: it joins the plan, marked, with its cost
        step = {"id": f"a{len(rec['steps']) + 1}", "kind": kind, "label": "Smoke run (a few steps, same shape)",
                "note": "added after approval", "estimate_usd": 0.0, "minutes": None, "skipped": False,
                "added": True, "then": [], "smoke": True}
        project.store.update("plan", rec["id"], {"steps": [*rec["steps"], step]})
        return step["id"]
    step = {"id": f"a{len(rec['steps']) + 1}", "kind": kind, "label": KINDS[kind].capitalize()[:120],
            "note": "run again after approval", "estimate_usd": 0.0, "minutes": None, "skipped": False,
            "added": True, "smoke": smoke, **({"about": about} if about else {})}
    project.store.update("plan", rec["id"], {"steps": [*rec["steps"], step]})
    return step["id"]


def _unattended(project: Any, sid: str) -> bool:
    """An `opentrain run` with no terminal: nobody can answer anything."""
    try:
        return bool(((project.session(root_session(project, sid)) or {}).get("metadata") or {}).get("unattended"))
    except KeyError:
        return False


def _is_base(step: dict[str, Any], steps: list[dict[str, Any]] | None = None) -> bool:
    """A step about the untrained base model: its ``about``, set when the plan was set (given, or from where it
    stands: before any training step, base; after one, a trained version). Never read from the label, so "Score
    Qwen before training" and "Compare with the base" each keep their own slot."""
    if step.get("about") in ABOUT:
        return step["about"] == "base"
    of = next((x for x in steps or [] if x["id"] == step.get("of")), None)
    if of is not None:
        return _is_base(of, steps)
    before = []
    for x in steps or []:
        if x["id"] == step.get("id"):
            break
        before.append(x)
    return not any(x["kind"] in TRAINS for x in before)  # a plan set before steps had ``about``


def _is_smoke(step: dict[str, Any]) -> bool:
    if "smoke" in step:
        return bool(step["smoke"])
    return "smoke" in str(step.get("label") or "").lower()


def _counted_spend(shown: dict[str, Any]) -> float:
    """What the plan has spent against its estimate, every step at what it cost: one approved at run time without
    a price was allowed to run, not to spend the other steps' share, so what it spent leaves them less room."""
    return sum(float(s.get("cost_usd") or 0.0) for s in shown.get("steps") or [])


GATED = ("spend", "upload", "promote", "serve")
"""Actions that never pass silently: money, data or weights leaving the machine, and what is live. Each needs an
approval that names it: the plan step its job runs under (``covers``), an approved proposal or page
(``proposals.Proposals.granted``), or the person's answer to an ask card."""


def _active(project: Any, sid: str) -> dict[str, Any] | None:
    """The chat's approved plan while it still covers work: not finished with the person asking for more since."""
    return View(project, sid).active


class View:
    """The plan as the asks of one tool call see it: its record, read once, and what follows from it (whether it
    still covers work, its live view), each worked out at most once."""

    def __init__(self, project: Any, sid: str):
        self.project, self.sid = project, sid
        self.rec = _record(project, sid)

    def current(self) -> bool:
        """The plan has not changed since this view read it."""
        return self.rec == _record(self.project, self.sid)

    @functools.cached_property
    def active(self) -> dict[str, Any] | None:
        rec = self.rec
        if rec is None or not rec.get("approved"):
            return None
        ended = finished_at(self.project, rec)
        if ended is not None and _asked_since(self.project, self.sid, ended):
            return None
        return rec

    @functools.cached_property
    def shown(self) -> dict[str, Any]:
        return show(self.project, self.sid) or {}


def _publish_ok(approves: list[str], repo: str, public: bool) -> bool:
    return f"publish public {repo}" in approves or (not public and f"publish {repo}" in approves)


def covers(project: Any, sid: str, action: str, metadata: dict[str, Any] | None = None,
           step_id: str | None = None, view: View | None = None) -> dict[str, Any]:
    """Does the person's approval of the plan cover this gated action? ``{"ok": True}``, or ``{"ok": False,
    "why": ...}`` with what the ask card should say, and ``reprice`` when approving it prices a step.

    - a job's ``spend``, ``upload`` (its training rows to the person's own trainer) and ``job.start`` are
      covered by the approved step it runs under (``step_id``, from ``require``), when its spend fits that
      step's estimate (x``SPEND_SLACK`` + $0.05) or what the plan's estimate still has room for. A step
      planned as "priced after" an earlier one has no price the person saw: its first spend asks once, with the
      real figure, and approving it sets the step's estimate.
    - ``promote``, ``serve`` and publishing (``upload`` with ``metadata.publish``) are covered only by an
      approved step whose ``approves`` names them.

    ``view``: the plan as read for an earlier ask of the same call (``View``); read afresh when not given."""
    metadata = metadata or {}
    view = view or View(project, sid)
    rec = view.active
    if rec is None:
        return {"ok": False}
    live = [s for s in rec["steps"] if not s.get("skipped")]
    if action in ("promote", "serve") or (action == "upload" and metadata.get("publish")):
        if action == "upload" and not by_person(rec):
            return {"ok": False}  # weights going public: only a plan the person approved themselves covers it
        for s in live:
            ap = s.get("approves") or []
            if action == "upload" and _publish_ok(ap, str(metadata["publish"]), bool(metadata.get("public"))):
                return {"ok": True}
            if action != "upload" and action in ap:
                return {"ok": True}
        return {"ok": False}
    step = next((s for s in live if step_id and s["id"] == step_id), None)
    if step is None and action == "spend" and isinstance(metadata.get("usd"), (int, float)):
        # a quick paid look outside any step (an eval on a few training rows): inside the plan's room, or it asks
        return {"ok": float(metadata["usd"]) <= _room(view.shown, None)}
    if step is None or action not in ("spend", "upload", "job.start"):
        return {"ok": False}
    if action != "spend":
        return {"ok": True}
    usd = metadata.get("usd")
    usd = float(usd) if isinstance(usd, (int, float)) and not isinstance(usd, bool) else None
    after = f" (planned as priced after {step['priced_after']})" if step.get("priced_after") else ""
    if step.get("unpriced") and not step.get("priced_at"):
        if usd is not None and usd <= 0.05:
            return {"ok": True}
        return {"ok": False, "reprice": step["id"], "usd": usd,
                "why": f"'{step['label']}' had no price when you approved the plan{after}. It is "
                       + (f"now estimated at ${usd:.2f}." if usd is not None else
                          "priced only as it runs; " + _what_stops_it(project))
                       + " Approving it adds that to the plan."}
    if usd is None:
        return {"ok": True}  # a job with no figure up front: the plan's spend limit and the budget hold it
    of = next((s for s in rec["steps"] if s["id"] == step.get("of")), step)
    from opentrain.kernel.proposals import slack

    own = slack(max(step.get("estimate_usd") or 0.0, of.get("estimate_usd") or 0.0))
    if usd <= max(own, _room(view.shown, step["id"])):
        return {"ok": True}
    return {"ok": False, "reprice": step["id"], "usd": usd,
            "why": f"'{step['label']}' was approved at ${of.get('estimate_usd') or 0.0:.2f}; this run is estimated at "
                   f"${usd:.2f}. Approving it raises the step to that."}


def _what_stops_it(project: Any) -> str:
    """What caps a step with no price, said as it is: the GPU budget when there is one, else nothing does."""
    try:
        from opentrain.kernel import trainfile

        b = trainfile.for_project(project.directory).budget
    except Exception:  # noqa: BLE001 - no readable Trainfile: no budget to promise
        b = None
    if b is not None and b.dollars is not None:
        return f"the {b.describe()} stops its GPU time (API spend is not capped)."
    return "no GPU budget is set, so nothing caps what it spends: set one in the Trainfile first if that matters."


def _room(shown: dict[str, Any], step_id: str | None) -> float:
    """What the approved plan's estimate (x``SPEND_SLACK`` + $0.05) still has room for, after what it spent and
    what its other steps not yet run were approved at. ``shown``: the plan's live view (``show``)."""
    from opentrain.kernel.proposals import slack

    unrun = sum(s.get("estimate_usd") or 0.0 for s in shown.get("steps") or []
                if s["id"] != step_id and not s.get("skipped") and s.get("state") in ("ready", "planned"))
    return slack(shown.get("estimate_usd") or 0.0) - _counted_spend(shown) - unrun


def reprice(project: Any, sid: str, step_id: str, usd: float | None) -> None:
    """The person approved a step's real price on an ask card: the plan shows it, and its spend limit counts it."""
    rec = _record(project, sid)
    if rec is None:
        return
    now = time.time()
    steps = [{**s, "priced_at": now, **({"estimate_usd": round(float(usd), 2)} if usd is not None
                                        else {"open_price": True})}
             if s["id"] == step_id else s for s in rec["steps"]]
    project.store.update("plan", rec["id"], {"steps": steps})


def attach(project: Any, sid: str, kind: str, about: str | None = None) -> str:
    """For free work of a planned kind (an eval on the person's Claude login): the approved plan's open step it
    is, so the step completes when the job ends; "" when none fits. Never refuses and never adds a step."""
    rec = _active(project, sid)
    if rec is None:
        return ""
    for s in rec["steps"]:
        if s["kind"] == kind and not s.get("skipped") and not s.get("job_id") and not _is_smoke(s) \
                and (about is None or _is_base(s, rec["steps"]) == (about == "base")):
            return s["id"]
    return ""


def link(project: Any, sid: str, step_id: str, job_id: str) -> None:
    rec = _record(project, sid)
    if rec is None:
        return
    steps = [{**s, "job_id": job_id} if s["id"] == step_id else s for s in rec["steps"]]
    project.store.update("plan", rec["id"], {"steps": steps})
    project.store.update("job", job_id, {"plan_id": rec["id"], "plan_revision": rec.get("revision", 1),
                                         "plan_step_id": step_id})


def show(project: Any, sid: str) -> dict[str, Any] | None:
    """The plan with each step's live state, cost and result, read from its job."""
    rec = _record(project, sid)
    if rec is None:
        return None
    steps, spent, estimate = [], 0.0, 0.0
    for s in rec["steps"]:
        job = project.store.get("job", s["job_id"]) if s.get("job_id") else None
        state = ("skipped" if s.get("skipped") else
                 (job or {}).get("state") or ("ready" if rec.get("approved") else "planned"))
        cost = (job or {}).get("cost_usd")
        if not s.get("skipped"):
            estimate += s["estimate_usd"] or 0.0
        spent += float(cost or 0.0)
        t = (job or {}).get("time") or {}
        from opentrain.kernel.experiments import outcome

        measured = outcome(job or {})
        result = (f"{measured['passed']}/{measured['graded']} graded attempts passed; "
                  f"{measured['ungraded']} ungraded" if measured else
                  (job or {}).get("summary") or (job or {}).get("detail"))
        steps.append({**s, "state": state, "cost_usd": cost, **({"sends": SENDS[s["kind"]]} if s["kind"] in SENDS else {}), "cost_source": (job or {}).get("cost_source") or
                      ("estimate" if cost else None), "result": result,
                      "error": (job or {}).get("error"), "started": t.get("started"), "ended": t.get("ended"),
                      **{k: job[k] for k in ("rungs", "skip_reason") if (job or {}).get(k)}})
    from opentrain.app import artifacts

    artifact_id = f"plan-{rec['id']}".lower()
    return {"revision": rec.get("revision", 1), "approvals": rec.get("approvals", []),
            "artifact_id": artifact_id if artifacts.latest(project.state, artifact_id) else None,
            "id": rec["id"], "session_id": rec["session_id"], "recipe": rec.get("recipe"), "steps": steps,
            "goal": rec.get("goal") or "", "change": rec.get("change") or "",
            "brief": rec.get("brief") or {}, "assumes": rec.get("assumes") or [],
            "approved": bool(rec.get("approved")), "approved_at": rec.get("approved_at"),
            "approved_by": rec.get("approved_by") if rec.get("approved") else None,
            "estimate_usd": round(estimate, 2), "spent_usd": round(spent, 2),
            "readiness": _setup(rec.get("readiness"), bool(rec.get("approved")))}


def _setup(readiness: dict[str, Any] | None, approved: bool) -> dict[str, Any] | None:
    """The plan's needs with what to do about them now: before approval nothing is touched; after it the agent
    sets up what it can, and asks the person only for what only they can give."""
    if not readiness:
        return None
    later, you, unknown = readiness.get("set_up_later") or [], readiness.get("needs_you") or [], readiness.get("unknown") or []
    if approved:
        todo = (["set these up yourself before their step, without asking: "
                 + "; ".join(f"{n['name']} ({n.get('fix') or n['detail']})" for n in later)] if later else []) + \
               (["ask the person for these, once, saying which step needs them: "
                 + "; ".join(f"{n['name']} ({n['detail']})" for n in you)] if you else []) + \
               (["check these yourself before their step: " + ", ".join(n["name"] for n in unknown)] if unknown else [])
    else:
        todo = ["nothing to do until the person approves; the plan card shows these needs"] if later or you else []
    return {**readiness, "todo": todo}


def _approved_proposal(project: Any, sid: str, kind: str) -> dict[str, Any] | None:
    """The person's live approval of a proposed paid step of this kind in this chat (a grant from `propose`),
    if any. A proposal covers the kind of job it named; one that named none covers the first kind it is used
    for, never every kind."""
    props = project.services.get("proposals") if hasattr(project, "services") else None
    if props is None:
        return None
    found = [g for key in dict.fromkeys((root_session(project, sid), sid)) for g in props.live(key)
             if {"job.start", "spend"} & set(g.get("needs") or [])
             and str(g.get("source") or "").startswith("prp_")]  # a page's go-ahead approves no job kind
    for g in found:
        if kind in (g.get("kinds") or []):
            return g
    for g in found:
        if not g.get("kinds"):
            g["kinds"] = [kind]  # bound to the job it was approved for
            props.save(g)  # kept across a restart
            return g
    return None


def _proposal_step(project: Any, sid: str, rec: dict[str, Any] | None, kind: str, grant: dict[str, Any]) -> str:
    """A plan step for a job the person approved through a proposal: the plan shows it, marked, with its cap."""
    step_id = f"p{grant['source'][-6:]}"
    if rec is None:
        return step_id  # no plan to show it in: the proposal itself is the record
    if any(s["id"] == step_id for s in rec["steps"]):
        return step_id
    step = {"id": step_id, "kind": kind, "label": KINDS.get(kind, kind).capitalize()[:120],
            "note": "approved through a proposal", "estimate_usd": grant.get("cap_usd") or 0.0, "minutes": None,
            "skipped": False, "added": True, "then": []}
    project.store.update("plan", rec["id"], {"steps": [*rec["steps"], step]})
    return step_id

