"""A chat's plan: the recipe's steps as live data, approved once, each paid step checked against it.

The agent sets the plan (``plan_set``) from the recipe it chose: one step per paid or long job (score the
base, Claude solves training tasks, SFT, a keep-what-passes round, score again), each with its estimate.
The person sees it live beside the chat, drops any step they do not want and approves the rest once.
From then on each such job must match an approved step of its kind: a dropped step cannot run, and
nothing paid runs before the approval. After it, a step the plan has run again (a retry after a fix, a
smoke run before the real one) runs and joins the plan, marked as added, so nothing is hidden. A kind of
step the plan never listed, a kind the person dropped, and anything paid after the plan has finished and the
person asked for more need the plan set again, which needs approving again (at once in autonomous mode). Money
never stops an approved plan: a step that costs more than its estimate records its real price on the plan and
goes on (``failures.warnings`` tells the agent and the person when a job runs past its estimate). Turning autonomous mode off hands the
steps it approved but did not run back to the person. The checks are code, not prompts.

A step's state, cost and result are read from its job as it runs; nobody hand-updates them. Every paid job
(training, ladders, evals, labelling, GEPA, sampling, commands, serving) is linked to its step, so the step
completes when its job ends. Which eval step a job takes is structural: a step's ``about`` (base or version),
given or read from where it stands (before any training step: the base), never its label.

Where the chat filed a recipe design, the plan carries how it differs from it (``differs``: the method its steps
train with, the base model, the data recipe, designed parts left out), worked out when the plan is set and shown
on the plan the person approves, with the agent's reason in a line. It is a record, never a refusal.

What approving the plan covers (``covers``, checked in ``kernel.permission``): each step's job, its spend
(the real price joins the plan when it differs from the estimate), and what the step ``sends`` (training rows
to the person's own trainer, ...). A step planned ``priced_after`` an earlier one gets its price when it comes
due; that price joins the plan. Promoting, serving and publishing weights are covered only by a step whose
``approves`` names them; otherwise they ask with a card when they come. The person can also approve in words:
the agent reads their reply to the plan as a go-ahead and calls ``plan_approve`` with their words, which must
be in their latest message, typed after the plan was set (whole words: at least two words or six characters,
or the whole message), with any steps they said to drop as ``skip``.
"""

from __future__ import annotations

import contextvars
import functools
import json
import re
import time
from typing import Any

KINDS = {
    "sample_frontier": "Claude (or Codex) solves a few training tasks, only because you asked (uses your Claude plan's limits)",
    "sample_base": "the untrained base model tries training tasks",
    "sample_version": "a trained version tries training tasks",
    "teach": "a teacher model (Claude on your Anthropic key, or an open model on your Modal account) solves training "
             "tasks: its passes become training data, and eval candidates it never solves leave the eval",
    "eval": "score a model on the sealed tasks",
    "train": "a training run on your trainer account",
    "prompt": "GEPA rewrites the system prompt on training rows (`run dataset method=prompt`): calls to the task "
              "and reflection models",
    "ladder": "climb the rungs the agent chose (`run ladder`), each measured on a dev slice, stopping when one is "
              "good enough",
    "command": "a command or script run as a job (the user's own environment, harness, cluster): its cost counts",
    "rewrite": "send commit diffs to Claude to write clearer task instructions (code leaves this machine)",
    "serve": "deploy a model server on Modal (bills while a container is up)",
}
"""Step kinds that need the plan: everything that costs money or runs long. Each text is only the fallback for a
step given no label, so it names what the job does, never a method (the recipe picks SFT, RL, distillation...)."""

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
    """A step's ``then``, written before it runs: what the agent expects to do after each kind of result. A note
    the page shows, never a rule anything enforces."""
    if not then:
        return []
    if isinstance(then, str):  # one sentence, the form
        # models write most often: kept as it was written instead of refused and sent again
        return [{"if": "when it ends", "next": then.strip()}]
    if not isinstance(then, list) or len(then) > 4:
        raise PlanError(f"step {i + 1}: then is a list of up to 4 {{if, next}} entries")
    out = []
    for r in then:
        if not isinstance(r, dict) or not str(r.get("if") or "").strip() or not str(r.get("next") or "").strip():
            raise PlanError(f"step {i + 1}: each entry in then is {{if: a result, next: what you expect to do}}")
        out.append({"if": str(r["if"]).strip(), "next": str(r["next"]).strip()})
    return out


def set_plan(project: Any, sid: str, recipe: str, steps: list[dict[str, Any]], goal: str = "",
             change: str = "", brief: dict[str, Any] | None = None, assumes: list[str] | None = None,
             differs: list[dict[str, str]] | None = None, differs_why: str = "") -> dict[str, Any]:
    """Replace the chat's plan. A changed plan needs approving again; steps already run keep their job.

    ``goal``: what the person wants, in one paragraph that folds in every correction so far. ``change``: what
    this version changed and why. ``brief``: the spec in four short lines the page lays out as rows (``for``:
    what will call the model, ``data``: what it learns from, ``limits``: what it must fit and why, ``done``: good
    enough, checkable by hand). ``assumes``: what the agent took for granted that the person can correct with
    one click. Each step's ``then`` says, before it runs, what each kind of result leads
    to, so the decision after it is the one agreed in advance. ``differs``: how the steps differ from the chat's
    filed design (``{part, design, plan}`` each, worked out by the caller), ``differs_why`` the agent's reason; a
    plan set again with the same differences and no reason keeps the last one."""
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
        usd = s.get("estimate_usd")
        try:
            usd = None if usd is None else float(usd)
        except (TypeError, ValueError):
            usd = -1.0
        if usd is not None and (isinstance(s.get("estimate_usd"), bool) or usd < 0):
            raise PlanError(f"step {i + 1}: estimate_usd is the step's price in dollars, a number (leave it out "
                            "when the step has no price yet)")
        unpriced = usd is None or bool(s.get("priced_after"))
        sid_ = str(s.get("id") or f"s{i + 1}")
        parallel = s.get("parallel_group")
        if parallel is not None and (not isinstance(parallel, str) or not parallel.strip() or len(parallel) > 60):
            raise PlanError(f"step {i + 1}: parallel_group must be a short name")
        label = s.get("label") or s.get("title")  # models write either; a lost label fell back to the kind's text
        clean.append({"id": sid_, "kind": kind, "label": str(label or KINDS[kind])[:120],
                      "note": str(s.get("note") or ""),
                      # no price given is unpriced, never $0: shown as such until the step's real price arrives
                      "estimate_usd": round(float(usd), 2) if usd is not None else None,
                      "minutes": s.get("minutes"), "skipped": False, "then": _rules(i, s.get("then")),
                      "needs": _needs(i, s.get("needs")), "smoke": bool(s.get("smoke")),
                      **({"about": about} if about else {}),
                      **({"unpriced": True, "priced_after": str(s.get("priced_after") or "")[:60]} if unpriced else {}),
                      **({"approves": _approves(i, s.get("approves"))} if s.get("approves") else {}),
                      **{k: v for k, v in _designed(i, s).items() if v},
                      **({"parallel_group": parallel.strip()} if parallel else {}),
                      **({k: done[sid_][k] for k in ("job_id", "call") if k in done[sid_]}
                         if sid_ in done and done[sid_]["kind"] == kind else {})})
    if not clean:
        raise PlanError("a plan needs at least one step")
    from opentrain.kernel.readiness import assess

    body = {"revision": (old or {}).get("revision", 0) + 1, "session_id": root, "recipe": str(recipe or "")[:80], "steps": clean, "approved": False,
            "updated": time.time(), "goal": str(goal or (old or {}).get("goal") or ""),
            "change": str(change or ""), "brief": _brief(brief, (old or {}).get("brief")),
            "assumes": _assumes(assumes) if assumes is not None else (old or {}).get("assumes") or [],
            "readiness": assess(project, clean), "differs": _differs(differs, differs_why, (old or {}).get("differs"))}
    if old:
        project.store.update("plan", old["id"], body)
    else:
        project.store.create("plan", body)
    out = show(project, sid)
    ignored = sorted({k for s in steps or [] if isinstance(s, dict) for k in s} - set(STEP_FIELDS))
    if ignored and isinstance(out, dict):
        bare = [c["label"] for c, s in zip(clean, steps) if c["estimate_usd"] is None and set(s) & set(ignored)]
        out = {**out, "ignored": f"step fields not read, so not on the plan: {', '.join(ignored)} "
                                 f"(a step holds {', '.join(STEP_FIELDS)}; its price in dollars goes in estimate_usd)"
                                 + (f". Unpriced, since no estimate_usd was given: {'; '.join(bare)}" if bare else "")}
    return out


BRIEF_KEYS = ("for", "data", "limits", "done")


def _brief(brief: Any, old: Any) -> dict[str, Any]:
    """The spec as four short rows; a missing row is left out, and a plan set again without one keeps the last.
    ``target``: what ``done`` aims at, if it names anything (``_target``); never read from the words of ``done``.
    A brief set again keeps the rows and target it leaves out (the stored plan merges it, ``store.merge``);
    ``target: null`` clears the target."""
    if not brief:
        return old or {}
    if not isinstance(brief, dict):
        raise PlanError("brief is {for, data, limits, done}: one short line each")
    out: dict[str, Any] = {k: " ".join(str(brief[k]).split()) for k in BRIEF_KEYS
                           if str(brief.get(k) or "").strip()}
    if brief.get("target") not in (None, "", {}):
        new = _target(brief["target"])
        was = old.get("target") if isinstance(old, dict) else None  # replaced whole: the merge drops what it lacks
        out["target"] = {**{k: None for k in was}, **new} if isinstance(was, dict) else new
    elif "target" in brief and isinstance(old, dict) and old.get("target"):
        out["target"] = None  # the merge removes a key set to None
    return out


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _target(t: Any) -> dict[str, Any]:
    """What ``done`` aims at, in any of three forms, and on any metric (a score, latency, size, cost):
    absolute (``{score, metric}``), relative to the base model's score (``{over_base, metric}``: "beat the
    base", "+5 points"), or only words (``{text}``, or a string). ``direction``: higher or lower is better (the
    eval record's own direction comes first; this is the fallback). ``test`` or ``dataset``: which frozen test it
    is read on. A relative target is resolved against the base model's recorded score when there is one
    (``resolve_target``); otherwise it stays as it was written. Nothing is refused: the target is optional."""
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        t = {"score": t}
    if not isinstance(t, dict):
        return {"text": " ".join(str(t).split())}
    out: dict[str, Any] = {}
    if (score := _num(t.get("score"))) is not None:
        out["score"] = score
    if (over := _num(t.get("over_base"))) is not None:
        out["over_base"] = over
    for k in ("metric", "text", "test", "dataset", "unit"):
        if str(t.get(k) or "").strip():
            out[k] = " ".join(str(t[k]).split())
    if (way := str(t.get("direction") or "").strip().lower()) in ("higher", "lower"):
        out["direction"] = way
    if not out:
        out["text"] = " ".join(json.dumps(t, default=str).split())
    return out


def base_model_of(project: Any, sid: str) -> str | None:
    """The chat's base model: the Trainfile's ``base_model`` (never a teacher or another untrained model)."""
    try:
        from opentrain.kernel import trainfile

        return trainfile.for_chat(project, root_session(project, sid)).base_model or None
    except Exception:  # noqa: BLE001 - no Trainfile: no base model
        return None


def is_base(target: Any, base: str | None) -> bool:
    """Whether an eval's ``target`` scored ``base`` as named: ``base`` itself or ``<provider>/<base>`` (only the
    provider part is dropped, never the organization: ``other/model`` is not ``org/model``)."""
    t = str(target or "")
    return bool(base) and (t == base or ("/" in t and t.split("/", 1)[1] == base))


def base_score(project: Any, sid: str, target: Any = None) -> dict[str, Any] | None:
    """The base model's newest recorded value for ``target`` in this chat: ``{score, eval, target, record}`` from
    the newest held-out eval of the chat's base model that records the target's ``metric`` (a scorer test's named
    metric, or a per-row test's ``pass_rate``/``mean_score``) on the target's ``dataset`` (or the frozen ``test``'s
    dataset), or None. With no metric named, the eval's mean score, and only when the base was scored on one
    dataset (else nothing says which). Never another metric or test in place of the target's."""
    t = target if isinstance(target, dict) else {}
    try:
        from opentrain.evals.datasets import _records
        from opentrain.kernel.requirements import _metrics

        root = root_session(project, sid)
        base = base_model_of(project, sid)
        chats = {root, sid} | {s["id"] for s in project.store.find("session") if s.get("parent_id") == root}
        recs = [r for r in _records(project.state) if r.get("session_id") in chats and r.get("split") == "heldout"
                and is_base(r.get("target"), base) and (r.get("target") == base or r.get("untrained"))]
        if t.get("test"):
            from opentrain.evals.frozen import report

            on = {x["dataset"] for x in report(project.state, sid)["tests"] if x["id"] == t["test"]}
            recs = [r for r in recs if r.get("dataset") in on]
        if t.get("dataset"):
            recs = [r for r in recs if r.get("dataset") == t["dataset"]]
        name = " ".join(str(t.get("metric") or "").split()).lower()
        if not name and len({r.get("dataset") for r in recs}) > 1:
            return None  # scored on several datasets and nothing says which one the target is read on
        for rec in recs:
            summary = rec.get("summary") or {}
            got = _metrics(summary).get(name) if name else None
            score = got[0] if got else (None if name else _num(summary.get("mean_score")))
            if score is not None:
                return {"score": score, "eval": rec["id"], "target": rec.get("target"), "record": rec,
                        "unit": got[2] if got else None}
    except Exception:  # noqa: BLE001 - no records: no base score
        return None
    return None


def resolve_target(project: Any, sid: str, target: Any) -> Any:
    """A relative target with its score worked out from the base model's recorded score; as written without one."""
    if not isinstance(target, dict) or target.get("over_base") is None or target.get("score") is not None:
        return target
    base = base_score(project, sid, target)
    if base is None:
        return target
    from opentrain.kernel import metric

    higher = metric.higher_better(base.get("record"), target)  # the record's direction first, then the target's
    if higher is None:
        return target  # nothing says which way is better: no score worked out
    sign = 1.0 if higher else -1.0
    return {**target, "score": round(base["score"] + sign * float(target["over_base"]), 4),
            "base": {"score": base["score"], "eval": base["eval"]}}


def _differs(items: Any, why: Any, old: Any) -> dict[str, Any] | None:
    """How the plan differs from the filed design, with the agent's reason (kept from the last plan when the
    differences are the same and no new reason is given). None when it does not differ."""
    items = [{k: " ".join(str(d.get(k) or "").split()) for k in ("part", "design", "plan")}
             for d in items or [] if isinstance(d, dict)]
    if not items:
        return None
    why = " ".join(str(why or "").split())
    if not why and isinstance(old, dict) and old.get("items") == items:
        why = old.get("why") or ""
    return {"items": items, "why": why}


def _designed(i: int, s: dict[str, Any]) -> dict[str, Any]:
    """What a step says it runs of the recipe: a train step's ``method``, a ladder step's ``rungs``, and which
    parts of the filed design a command step runs (``implements``: method, data, eval or a few words) and why it
    trains with its own script (``script_why``)."""
    out: dict[str, Any] = {}
    if s.get("method") is not None:
        out["method"] = str(s["method"]).strip()[:40]
    if str(s.get("script_why") or "").strip():
        out["script_why"] = " ".join(str(s["script_why"]).split())[:300]
    for k in ("rungs", "implements"):
        v = s.get(k)
        if v is None:
            continue
        v = [v] if isinstance(v, str) else v
        if not isinstance(v, list) or len(v) > 8:
            raise PlanError(f"step {i + 1}: {k} is a list of up to 8 short names")
        out[k] = [str(x).strip()[:60] for x in v if str(x).strip()]
    return out


def _assumes(assumes: Any) -> list[str]:
    if not isinstance(assumes, list) or len(assumes) > 5:
        raise PlanError("assumes is a list of up to 5 short lines")
    return [" ".join(str(a).split()) for a in assumes if str(a).strip()]


STEP_FIELDS = ("id", "kind", "label", "title", "note", "estimate_usd", "minutes", "then", "needs", "parallel_group",
               "about", "priced_after", "approves", "smoke", "method", "rungs", "implements", "script_why")
"""What a step given to ``set_plan`` may hold (``title`` is read as ``label``). Anything else is named back in the
result's ``ignored``, never dropped silently."""
ABOUT = ("base", "version")
TRAINS = ("train", "ladder", "prompt", "sample_version")
MEASURES = ("eval", "sample_base")
"""Step kinds that only measure a model as it is (a score, the untrained base model's attempts): never training."""


def measures(step: dict[str, Any], steps: list[dict[str, Any]] | None = None) -> bool:
    """The step only measures the unchanged base model, or scores a model: an eval, the base model trying training
    tasks, or a command step planned ``about: base`` (a script that scores or samples the untrained model: its
    baseline, how many usable samples a prompt format gives). Read from what the step is, never its label; a step
    added to run one again is what the step it runs again is (``of``). Nothing that trains is one."""
    kind = step.get("kind")
    if kind in TRAINS:
        return False
    if kind in MEASURES or (kind == "command" and step.get("about") == "base"):
        return True
    of = next((x for x in steps or [] if x.get("id") == step.get("of") and x is not step), None)
    return of is not None and measures(of, [x for x in steps or [] if x is not step])


def step_measures(project: Any, sid: str, step_id: str) -> bool:
    """The chat's plan step ``step_id`` only measures (``measures``)."""
    rec = _record(project, sid) or {}
    steps = rec.get("steps") or []
    step = next((s for s in steps if s.get("id") == step_id), None)
    return step is not None and measures(step, steps)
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
        differs = {"differs": rec["differs"]} if rec.get("differs") else {}
        history = [*history, {"revision": rec.get("revision", 1), "at": now, "steps": steps,
                              "goal": rec.get("goal", ""), **differs}]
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


def _norm(text: str) -> str:
    return " ".join((text or "").split()).casefold()


def approve_from_reply(project: Any, sid: str, quote: str, skip: list[str] | None = None) -> dict[str, Any]:
    """The agent read the person's reply as a go-ahead for the waiting plan and approves it for them, recorded as
    the person's own words. The agent decides what the reply means (any wording); this checks only that it is
    the person's: ``quote`` must be in the latest message they typed in this chat, and that message came after
    the plan was set, so a page, a tool result or an older message can never approve it. The quote is whole
    words, and long enough to be words at all (two words or six characters), or the whole message: one letter
    is in nearly any reply. ``skip``: the steps (ids or labels) the reply said to drop."""
    rec = _record(project, sid)
    if rec is None:
        raise PlanError("this chat has no plan to approve")
    if rec.get("approved"):
        return show(project, sid) or {}
    q = _norm(quote)
    if not q:
        raise PlanError("quote: the person's words that approve the plan, copied from their latest message")
    drop = []
    for x in skip or []:
        step = next((st for st in rec["steps"] if x in (st["id"], st.get("label"))), None)
        if step is None:
            raise PlanError(f"skip: no step {x!r} in the plan (give step ids or labels as plan_show lists them)")
        drop.append(step["id"])
    root = root_session(project, sid)
    typed = [m for m in project.store.find("message", session_id=root) if m.get("role") == "user"]
    last = max(typed, key=lambda m: float((m.get("time") or {}).get("created") or 0), default=None)
    if last is None or float((last.get("time") or {}).get("created") or 0) <= float(rec.get("updated") or 0):
        raise PlanError("the person has not replied since this plan was set: wait for their answer (or the "
                        "Approve button)")
    said = " ".join(p.get("text") or "" for p in project.store.find("part", session_id=root)
                    if p.get("message_id") == last["id"] and p.get("type") == "text")
    words = _norm(said)
    if not re.search(rf"(?<!\w){re.escape(q)}(?!\w)", words):
        raise PlanError("quote is not in the person's latest message: copy their words exactly (whole words)")
    if q != words and len(q.split()) < 2 and len(q) < 6:
        raise PlanError("quote is too short to show the person approved: copy at least two of their words (or "
                        "their whole reply)")
    return approve(project, sid, drop, by="person (in words)")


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


HOLD_SECONDS = 3600.0
"""A step taken by a call that has not linked its job yet stays its own this long at most (a call that died)."""
_holds: dict[str, tuple[Call, float]] = {}  # "<root session>:<step>" -> (the call that took it, when)


class Call:
    """One tool call while it runs (``kernel.tool.run`` sets it): a step it took is free again once it ends.
    ``tool`` and ``args``: what was called, for the input a job it starts runs on (``jobs.call_fingerprint``)."""

    def __init__(self, tool: str = "", args: dict | None = None) -> None:
        self.ended = False
        self.tool, self.args = tool, dict(args or {})
        self._mark: str | None = None

    def mark(self, project: Any) -> str:
        """What it runs on (``jobs.call_fingerprint``: its arguments and the files they name), read once, as it starts:
        the same call sent twice has the same mark, and an edited script another."""
        if self._mark is None:
            from opentrain.kernel.jobs import call_fingerprint

            token = CALL.set(self)
            try:
                self._mark = call_fingerprint(project) or ""
            finally:
                CALL.reset(token)
        return self._mark

    def done(self) -> bool:
        return self.ended


CALL: contextvars.ContextVar[Call | None] = contextvars.ContextVar("plan_call", default=None)


def _held(root: str, step_id: str) -> bool:
    """Another call still running took this step and has not linked its job to it yet."""
    held = _holds.get(f"{root}:{step_id}")
    if held is None:
        return False
    call, at = held
    if not call.done() and time.time() - at < HOLD_SECONDS:
        return True
    _holds.pop(f"{root}:{step_id}", None)
    return False


def require(project: Any, sid: str, kind: str, smoke: bool = False, about: str | None = None,
            prefer: str | None = None, named: bool = False) -> str:
    """The plan step this job is for. Before the person approves the plan nothing paid runs (PlanError,
    shown to the agent). After it, a planned step may run again (a retry after a fix, a smoke run first):
    such a job is added to the plan, marked, so the person sees it with its cost. A kind the approved plan
    never listed, or one the person dropped, is refused. Spend never refuses a job.

    The step is taken at once (held until ``link`` names its job): two paid calls of one model step run side by
    side, and each must get its own step, not both the first open one. ``prefer``: the step the call named (its
    ``item``, or the step its work item runs under): the job is bound to that step when it is an open step of this
    kind, never to whichever step of the kind happens to be first. ``named``: the call named ``prefer`` itself (a
    plan step id, not a work item): the job is bound to that step or refused (``_named_step``), never moved to
    another one."""
    from opentrain.kernel.store import lock_for

    root = root_session(project, sid)
    with lock_for(f"plan:{root}"):
        step = _require(project, sid, kind, smoke, about, root, prefer, named)
        call = CALL.get()  # a tool call (its context reaches the thread a sync tool runs in)
        if step and call is not None:
            _holds[f"{root}:{step}"] = (call, time.time())
        return step


def _open(s: dict[str, Any], root: str) -> bool:
    """A step no job has taken: not run, and not held by a call still starting its job."""
    return not s.get("skipped") and not s.get("job_id") and not _held(root, s["id"])


def _named_step(project: Any, rec: dict[str, Any], kind: str, smoke: bool, about: str | None, root: str,
                prefer: str) -> str:
    """The job a call launched for plan step ``prefer`` (named by its id) is bound to that step: an open step of
    this kind is taken; one whose job ended (it failed, was cancelled, or ran) is run again, and one whose job still
    runs or is starting gets another job beside it (a step may need several: arms to compare, shards), each as a
    child step of it (``of``). A job of another kind, smoke flag or subject than the step (a smoke run for a full-run step, an eval
    for a train step) is added as a child step under it (``of``). Refused only: a step that does not exist or one
    the person removed; the same call as one whose job still runs or is starting (it was sent twice); the job is
    never moved to another step."""
    steps = rec["steps"]
    of_kind = [s for s in steps if s["kind"] == kind and not s.get("skipped")]
    free = [s for s in of_kind if _open(s, root) and _is_smoke(s) == smoke
            and (about is None or _is_base(s, steps) == (about == "base"))]
    open_ids = ", ".join(f"{s['id']} ({s['label']})" for s in free) or "none"
    step = next((s for s in steps if s["id"] == prefer), None)
    if step is None:
        raise PlanError(f"Not run (plan step): {prefer!r} is no plan step (nor a work item). Open {kind} steps: "
                        f"{open_ids}")
    if step.get("skipped"):
        raise PlanError(f"Not run (plan step): the person removed {prefer} ({step['label']}) from the plan. Open "
                        f"{kind} steps: {open_ids}")
    if (call := CALL.get()) is not None:
        mine = call.mark(project)
        for s in (s for s in steps if _root(steps, s["id"]) == _root(steps, step["id"])):
            held = _holds.get(f"{root}:{s['id']}") if _held(root, s["id"]) else None
            running = project.store.get("job", s["job_id"]) if s.get("call") == mine and s.get("job_id") else None
            if held and held[0].mark(project) == mine:
                raise PlanError(f"Not run (plan step): this same call is already starting its job for {s['id']}. "
                                "Another arm beside it needs something that differs")
            if running and running.get("state") not in ("succeeded", "failed", "cancelled"):
                raise PlanError(f"Not run (plan step): this same call already runs as job {running['id']} "
                                f"({s['id']}). Another arm beside it needs something that differs")
    if step["kind"] != kind or _is_smoke(step) != smoke or (about is not None
                                                            and _is_base(step, steps) != (about == "base")):
        # a step is a unit of work, not one job: a smoke run, an eval or a base look done for it is added under
        # it (``of``), with its own kind and flags, so its cost counts under the step the call named
        differs = [w for w, d in (("kind " + kind, step["kind"] != kind),
                                  ("a smoke run" if smoke else "a full run", _is_smoke(step) != smoke),
                                  (f"about {'the base model' if about == 'base' else 'a trained version'}",
                                   about is not None and _is_base(step, steps) != (about == "base"))) if d]
        child = {"id": f"a{len(steps) + 1}", "kind": kind, "label": step["label"], "of": _root(steps, step["id"]),
                 "note": f"added under {step['id']} ({', '.join(differs)}; {step['id']} is {step['kind']}"
                         f"{', smoke' if _is_smoke(step) else ''})",
                 "estimate_usd": 0.0, "minutes": None, "skipped": False, "added": True, "then": [], "smoke": smoke,
                 **({"about": about} if about else {})}
        project.store.update("plan", rec["id"], {"steps": [*steps, child]})
        return child["id"]
    if _open(step, root):
        return step["id"]
    job = project.store.get("job", step["job_id"]) if step.get("job_id") else None
    note = (f"beside {step['id']}, whose job is starting" if job is None else
            f"run again after {step['id']}'s job {job['id']} {job['state']}"
            if job.get("state") in ("succeeded", "failed", "cancelled") else
            f"beside {step['id']}'s job {job['id']}, {job.get('state') or 'starting'}")
    again = {"id": f"a{len(steps) + 1}", "kind": kind, "label": step["label"], "of": _root(steps, step["id"]),
             "note": note, "estimate_usd": 0.0, "minutes": None, "skipped": False, "added": True, "then": [],
             "smoke": smoke, **({"about": about} if about else {})}
    project.store.update("plan", rec["id"], {"steps": [*steps, again]})
    return again["id"]


def _require(project: Any, sid: str, kind: str, smoke: bool, about: str | None, root: str,
             prefer: str | None = None, named: bool = False) -> str:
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
    named_step = next((s for s in rec["steps"] if named and s["id"] == prefer), None)
    if named_step is not None:  # the call named this step: bound to it (or a child under it), or refused
        return _named_step(project, rec, kind, smoke, about, root, prefer)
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
    if named and prefer:  # the call named this step: bound to it, or refused; never another step of the kind
        return _named_step(project, rec, kind, smoke, about, root, prefer)
    keep = [s for s in of_kind if _open(s, root)]
    # a smoke run takes a step planned as one ("Smoke run: ..."), never the real run's step, and the other way round
    keep = [s for s in keep if _is_smoke(s) == smoke]
    named = [s for s in keep if prefer and s["id"] == prefer
             and (about is None or _is_base(s, rec["steps"]) == (about == "base"))]
    if named:  # the step the call is for: bound to it, not to the first open step of the kind
        return named[0]["id"]
    if about is not None:  # which of the planned steps of this kind: base or a trained version
        fits = [s for s in keep if _is_base(s, rec["steps"]) == (about == "base")]
        if fits:
            return fits[0]["id"]
        # every step that fits already has its job: this is that step again (a retry after a failure, a rerun),
        # not the next planned step of the kind, which is for something else ("Score again" is not the base)
        ran = [s for s in of_kind if not s.get("skipped") and (s.get("job_id") or _held(root, s["id"]))
               and _is_base(s, rec["steps"]) == (about == "base")]
        if ran:
            step = {"id": f"a{len(rec['steps']) + 1}", "kind": kind, "label": ran[0]["label"], "of": ran[0]["id"],
                    "note": "run again after approval", "estimate_usd": 0.0, "minutes": None, "skipped": False,
                    "added": True, "then": [], "about": about, "smoke": smoke}
            project.store.update("plan", rec["id"], {"steps": [*rec["steps"], step]})
            return step["id"]
    elif keep:  # about given: never a step about the other model (the base eval must not take the version's)
        return keep[0]["id"]
    if smoke:  # a check before the real run, not planned: it joins the plan, marked, with its cost
        step = {"id": f"a{len(rec['steps']) + 1}", "kind": kind, "label": "Smoke run (a few steps, same shape)",
                "note": "added after approval", "estimate_usd": 0.0, "minutes": None, "skipped": False,
                "added": True, "then": [], "smoke": True}
        project.store.update("plan", rec["id"], {"steps": [*rec["steps"], step]})
        return step["id"]
    ran = [s for s in of_kind if not s.get("skipped") and s.get("job_id") and not s.get("smoke")
           and (about is None or _is_base(s, rec["steps"]) == (about == "base"))]
    of = _root(rec["steps"], ran[-1]["id"]) if ran else None  # the planned step it runs again, if any
    step = {"id": f"a{len(rec['steps']) + 1}", "kind": kind, "label": KINDS[kind].capitalize()[:120],
            "note": "run again after approval", "estimate_usd": 0.0, "minutes": None, "skipped": False,
            "added": True, "smoke": smoke, **({"about": about} if about else {}), **({"of": of} if of else {})}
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
    """A step planned as a smoke run: its ``smoke`` field (never a word in its label)."""
    return bool(step.get("smoke"))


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
    "why": ...}`` with what the ask card should say. ``reprice``: the step whose price the real figure sets.

    - a job's ``spend``, ``upload`` (its training rows to the person's own trainer) and ``job.start`` are
      covered by the approved step it runs under (``step_id``, from ``require``), whatever it costs: a price
      above the step's estimate, or the first price of a step planned "priced after" an earlier one, is
      recorded on the plan (``reprice``) and the job goes on.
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
    if step is None and action == "spend":
        # paid work the plan does not list: the person approved the plan, not this. It asks, with its price
        usd = metadata.get("usd")
        price = f"about ${float(usd):.2f}" if isinstance(usd, (int, float)) and not isinstance(usd, bool) else "no price yet"
        return {"ok": False, "why": f"this paid call is not a step of the approved plan ({price}); approving it "
                                    "adds it, or add it to the plan (plan_set)"}
    if step is None or action not in ("spend", "upload", "job.start"):
        return {"ok": False}
    if action != "spend":
        return {"ok": True}
    usd = metadata.get("usd")
    usd = float(usd) if isinstance(usd, (int, float)) and not isinstance(usd, bool) else None
    if usd is None:
        return {"ok": True}  # a job with no figure up front: its spend is recorded as it runs
    of = next((s for s in rec["steps"] if s["id"] == step.get("of")), step)
    unpriced = step.get("unpriced") and not step.get("priced_at")
    known = max(step.get("estimate_usd") or 0.0, of.get("estimate_usd") or 0.0, step.get("priced_usd") or 0.0)
    if unpriced or usd > known + 0.005:  # a new high is recorded once
        return {"ok": True, "reprice": step["id"], "usd": usd}  # the real price joins the plan; nothing waits
    return {"ok": True}


def reprice(project: Any, sid: str, step_id: str, usd: float | None) -> None:
    """A step's real price. A step planned with no price ("priced after" an earlier one) gets it as its estimate.
    A step that had an estimate keeps it: the estimate the person approved stays the plan's figure, and the
    higher price is recorded beside it (``priced_usd``), so the plan shows the step went over."""
    rec = _record(project, sid)
    if rec is None:
        return
    now = time.time()

    def priced(s: dict[str, Any]) -> dict[str, Any]:
        if usd is None:
            return {"open_price": True}
        if s.get("unpriced") and not s.get("priced_at"):
            return {"estimate_usd": round(float(usd), 2)}  # its first price: nothing was approved before it
        return {"priced_usd": round(max(float(usd), float(s.get("priced_usd") or 0.0)), 2)}

    steps = [{**s, **priced(s), "priced_at": now} if s["id"] == step_id else s for s in rec["steps"]]
    project.store.update("plan", rec["id"], {"steps": steps})


def attach(project: Any, sid: str, kind: str, about: str | None = None, prefer: str | None = None) -> str:
    """For free work of a planned kind (an eval on the person's Claude login): the approved plan's open step it
    is, so the step completes when the job ends; "" when none fits. Never refuses and never adds a step."""
    rec = _active(project, sid)
    if rec is None:
        return ""
    root = root_session(project, sid)
    for s in sorted(rec["steps"], key=lambda s: s["id"] != prefer):  # the step the call named first
        if s["kind"] == kind and _open(s, root) and not _is_smoke(s) \
                and (about is None or _is_base(s, rec["steps"]) == (about == "base")):
            return s["id"]
    return ""


def _root(steps: list[dict[str, Any]], step_id: str) -> str:
    """The planned step a rerun repeats (following ``of`` back), or the step itself."""
    by = {s["id"]: s for s in steps}
    seen: set[str] = set()
    while step_id in by and by[step_id].get("of") and step_id not in seen:
        seen.add(step_id)
        step_id = by[step_id]["of"]
    return step_id


def _runs(project: Any, steps: list[dict[str, Any]], root: str) -> list[dict[str, Any]]:
    """The jobs that ran a planned step: its own and every rerun's."""
    ids = [s.get("job_id") for s in steps if s.get("job_id") and _root(steps, s["id"]) == root]
    return [j for j in (project.store.get("job", i) for i in ids) if j]


def step_spend(project: Any, steps: list[dict[str, Any]], root: str, job_id: str) -> dict[str, Any]:
    """What the other jobs of a planned step have cost by now, and how many jobs it has with this one."""
    others = [j for j in _runs(project, steps, root) if j["id"] != job_id]
    return {"plan_runs": len(others) + 1,
            "plan_prior_usd": round(sum(float(j.get("cost_usd") or 0.0) for j in others), 4)}


def spend_now(project: Any, job: dict[str, Any]) -> dict[str, Any]:
    """For a job that shares its planned step, the step's first job included: what was approved for the step,
    ``step_spend`` read again (the other jobs may still run and cost more than when this one joined), and which of the
    step's cost alerts another of its jobs gave already (``plan_step_said``). {} for a job alone in its step."""
    rec = project.store.get("plan", job["plan_id"]) if job.get("plan_id") and job.get("plan_step_id") else None
    if rec is None:
        return {}
    steps, root = rec["steps"], _root(rec["steps"], job["plan_step_id"])
    others = [j for j in _runs(project, steps, root) if j["id"] != job.get("id")]
    if not others:
        return {}
    return {"plan_estimate_usd": next((s.get("estimate_usd") for s in steps if s["id"] == root), None),
            **step_spend(project, steps, root, job.get("id") or ""),
            "plan_step_said": sorted({k for j in others for k in j.get("warned") or [] if k.startswith("plan_step_over")})}


def link(project: Any, sid: str, step_id: str, job_id: str) -> None:
    _holds.pop(f"{root_session(project, sid)}:{step_id}", None)  # its job names it now
    rec = _record(project, sid)
    if rec is None:
        return
    call = CALL.get()
    named = {"job_id": job_id, **({"call": call.mark(project)} if call is not None else {})}
    steps = [{**s, **named} if s["id"] == step_id else s for s in rec["steps"]]
    project.store.update("plan", rec["id"], {"steps": steps})
    fields: dict[str, Any] = {"plan_id": rec["id"], "plan_revision": rec.get("revision", 1), "plan_step_id": step_id}
    root = _root(steps, step_id)
    if root != step_id:  # another job of a planned step: its alerts count the step's other jobs, against what was approved
        est = next((s.get("estimate_usd") for s in steps if s["id"] == root), None)
        fields.update(plan_estimate_usd=est, **step_spend(project, steps, root, job_id))
    project.store.update("job", job_id, fields)


def unverified(job: dict[str, Any] | None) -> bool:
    """The job ended without its outcome being seen: detached provider work that stopped on its own (Modal gives
    no exit status). Its step ran to an end but is not counted as done well."""
    r = (job or {}).get("result")
    return isinstance(r, dict) and isinstance(r.get("remote"), dict) and r["remote"].get("verified") is False


UNVERIFIED = ("ended without its outcome being seen, so it is not a step done; its job's result says where its "
              "own output is")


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
            estimate += s.get("estimate_usd") or 0.0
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
                      **({"verified": False, "check": UNVERIFIED} if unverified(job) else {}),
                      **{k: job[k] for k in ("rungs", "skip_reason") if (job or {}).get(k)}})
    from opentrain.kernel import review

    unpriced = [s["label"] for s in steps if not s.get("skipped") and s.get("estimate_usd") is None]
    checked = review.shown(rec.get("review"))
    for_ids = set((rec.get("review") or {}).get("steps") or ())  # the steps it reviewed, a script's and a teacher's included
    for st in steps:  # the data review's verdict sits beside each step that trains on the data
        if checked and not st.get("skipped") and (st["kind"] in review.TRAINING_KINDS or st["id"] in for_ids):
            st["review"] = checked
    for st in steps:  # each planned step's cost over all its runs (its own and its reruns'), beside its estimate
        if not st.get("of"):
            runs = _runs(project, rec["steps"], st["id"])
            st["runs_cost_usd"] = round(sum(float(j.get("cost_usd") or 0.0) for j in runs), 2)
            st["runs"] = len(runs)
    from opentrain.app import artifacts

    artifact_id = f"plan-{rec['id']}".lower()
    return {"revision": rec.get("revision", 1), "approvals": rec.get("approvals", []),
            "artifact_id": artifact_id if artifacts.latest(project.state, artifact_id) else None,
            "id": rec["id"], "session_id": rec["session_id"], "recipe": rec.get("recipe"), "steps": steps,
            "goal": rec.get("goal") or "", "change": rec.get("change") or "",
            "brief": _resolved(project, sid, rec.get("brief") or {}), "assumes": rec.get("assumes") or [],
            **({"differs": rec["differs"]} if rec.get("differs") else {}),
            "approved": bool(rec.get("approved")), "approved_at": rec.get("approved_at"),
            "approved_by": rec.get("approved_by") if rec.get("approved") else None,
            "estimate_usd": round(estimate, 2), "spent_usd": round(spent, 2),
            **({"unpriced": f"not in estimate_usd, no price yet: {'; '.join(unpriced)}"} if unpriced else {}),
            "readiness": _setup(rec.get("readiness"), bool(rec.get("approved"))),
            **({"data_review": checked} if checked else {})}


def _resolved(project: Any, sid: str, brief: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(brief.get("target"), dict):
        return brief
    return {**brief, "target": resolve_target(project, sid, brief["target"])}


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
             and str(g.get("source") or "").startswith("prp_")  # a page's go-ahead approves no job kind
             and not {"job.start", "spend"} & set(g.get("used") or [])]  # one approval, one job: a relaunch asks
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

