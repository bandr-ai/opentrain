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
import logging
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
    "command": "a command or script run in the background (the user's own environment, harness, cluster): its cost counts",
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


def as_judged(job: dict[str, Any] | None) -> dict[str, Any] | None:
    """The job as its plan step and work item count it: one the agent judged failed (``settle``) failed, with its reason."""
    said = (job or {}).get("judged") or {}
    return {**job, "state": "failed", "error": said["reason"]} if said.get("status") == "failed" else job


def _job(project: Any, step: dict[str, Any]) -> dict[str, Any]:
    return as_judged(project.store.get("job", step["job_id"]) if step.get("job_id") else None) or {}


def finished_at(project: Any, rec: dict[str, Any]) -> float | None:
    """When the plan's work ended, if every step it kept has run to an end and nothing runs; else None (work left)."""
    planned, loose = groups(project, rec)
    ends, redo = [], _to_redo(planned)
    for g in planned:
        if g["step"].get("skipped"):
            continue
        now = standing(g["step"], g["runs"])
        if now is None or now["state"] not in ENDED or g["step"]["id"] in redo:
            return None
        ends += [j for _, j in g["runs"]]
    ends += [j for _, j in loose]
    if any(j["state"] not in ENDED for j in ends):
        return None
    return max((float((j.get("time") or {}).get("ended") or j.get("updated") or 0) for j in ends), default=None)


def waiting(rec: dict[str, Any], planned: list[dict[str, Any]]) -> bool:
    """The plan has something for the person to approve: a kept step that is neither running nor done (a run they said yes
    to in the chat may be on it already, before the plan was approved), or one whose approval covers more than its run."""
    if rec.get("approved"):
        return False
    kept = [g for g in planned if not g["step"].get("skipped")]
    return not kept or any(g["step"].get("approves") or (standing(g["step"], g["runs"]) or {}).get("state") in (None, *ENDED_BADLY)
                           for g in kept)


def is_loose(s: dict[str, Any]) -> bool:
    """A row for a job that is on no planned step: it runs under the plan's approval, and which step it is for is not
    known yet (``fits``: the steps it could be). ``refile`` puts it on one. A proposal's own row (``p...``) is a step."""
    return bool(s.get("added")) and not s.get("of") and not str(s["id"]).startswith("p")


def groups(project: Any, rec: dict[str, Any]) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """The plan's steps, each with every job that ran for it, and the jobs that are on no step.
    ``([{"step", "runs": [(row, job)]}], [(row, job)])``, runs in the order they started. Every question about where a
    step stands starts here, so no two parts of the app can answer it differently."""
    steps = rec.get("steps") or []
    out = {s["id"]: {"step": s, "runs": []} for s in steps if not s.get("of") and not is_loose(s)}
    loose = []
    for s in steps:
        job = _job(project, s)
        if not job:
            continue  # never started (its launch was refused, or is on its way): it says nothing about the step
        job = {**job, "state": job.get("state") or "running"}
        g = out.get(_root(steps, s["id"]))
        (g["runs"] if g else loose).append((s, job))
    for g in out.values():
        g["runs"].sort(key=lambda r: _began(r[1]))
    return list(out.values()), loose


def _began(job: dict[str, Any]) -> float:
    t = job.get("time") or {}
    return float(t.get("started") or t.get("created") or 0)


def _same_work(step: dict[str, Any], row: dict[str, Any]) -> bool:
    """A run of the step itself. A smoke run, or a check of another kind or model filed under it, is not."""
    return (row["kind"] == step["kind"] and _is_smoke(row) == _is_smoke(step)
            and (not row.get("about") or not step.get("about") or row["about"] == step["about"]))


def _own_run(step: dict[str, Any], row: dict[str, Any], job: dict[str, Any]) -> bool:
    """The job did the step's own work: a run of the step itself, or a script that trained for a training step."""
    from opentrain.kernel.training_runs import trains

    return _same_work(step, row) or (step["kind"] == "train" and row["kind"] == "command" and trains(job)
                                     and _is_smoke(row) == _is_smoke(step))


def standing(step: dict[str, Any], runs: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any] | None:
    """The job that says where a step stands, or None when nothing says so yet: one running for it now (a smoke run
    or a check counts while it runs), else the latest time the step itself ran. Stopping a run that repeated a good
    one takes nothing away from the good one."""
    if step.get("skipped"):
        return None
    going = [j for _, j in runs if j["state"] not in ENDED]
    if going:
        return going[-1]
    own = [j for r, j in runs if _own_run(step, r, j)]
    good = [j for j in own if j["state"] == "succeeded"]
    if own and own[-1]["state"] == "cancelled" and good:
        return good[-1]
    return own[-1] if own else None


def _ended(job: dict[str, Any]) -> float:
    return float((job.get("time") or {}).get("ended") or 0)


def _to_redo(planned: list[dict[str, Any]]) -> set[str]:
    """The steps whose last run failed because it was waiting on work that died, where that work has been run again since:
    a final test started early, that died with the training it waited for. The records show it when the run of the step
    before came to nothing while this one ran. Such a step is to do, not failed. Any other failure is the step's own and
    stays, whatever is run again (``_behind`` says that it was); so does a run somebody stopped."""
    out: set[str] = set()
    before: list[dict[str, Any]] = []
    for g in planned:
        step = g["step"]
        if step.get("skipped"):
            continue
        side, now = step.get("parallel_group"), standing(step, g["runs"])
        if now is not None and now["state"] == "failed":
            for e in before:
                if side and side == e["step"].get("parallel_group"):
                    continue
                ran = [j for r, j in e["runs"] if _own_run(e["step"], r, j)]
                old = [j for j in ran if _began(j) <= _began(now)]
                if old and len(old) < len(ran) and old[-1]["state"] in ENDED_BADLY and _began(now) < _ended(old[-1]) <= _ended(now):
                    out.add(step["id"])
        before.append(g)
    return out


def _behind(planned: list[dict[str, Any]]) -> dict[str, str]:
    """For each step that is done or failed, the nearest step before it that was run again since, and worked: a score taken
    before the last training is still a score, of the model before."""
    out: dict[str, str] = {}
    before: list[tuple[dict[str, Any], float, float]] = []  # each kept step before this one, its first run and its last good one
    for g in planned:
        step, now = g["step"], standing(g["step"], g["runs"])
        if step.get("skipped"):
            continue
        side = step.get("parallel_group")
        own = [j for r, j in g["runs"] if _own_run(step, r, j)]
        good = [_began(j) for j in own if j["state"] == "succeeded"]
        if now is not None and now["state"] in ("succeeded", "failed"):
            at = _began(now)
            newer = next((s for s, first, last in reversed(before) if first <= at < last
                          and not (side and side == s.get("parallel_group"))), None)
            if newer is not None:
                out[step["id"]] = newer["id"]
        if own:
            before.append((step, _began(own[0]), good[-1] if good else 0.0))
    return out


def _waits_for(steps: list[dict[str, Any]]) -> dict[str, str]:
    """For each shown step still to do, the nearest step before it that is not done yet."""
    out: dict[str, str] = {}
    kept = [s for s in steps if not s.get("of") and not s.get("unfiled") and s["state"] != "skipped"]
    for i, s in enumerate(kept):
        if s["state"] in ("ready", "planned"):
            side = s.get("parallel_group")
            first = next((x for x in reversed(kept[:i]) if x["state"] != "succeeded"
                          and not (side and side == x.get("parallel_group"))), None)
            if first is not None:
                out[s["id"]] = first["id"]
    return out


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
                      **({"parallel_group": parallel.strip()} if parallel else {})})
    if not clean:
        raise PlanError("a plan needs at least one step")
    try:
        _dated(clean, base_model_of(project, sid))
    except Exception:  # noqa: BLE001 - a date beside a model is never why a plan cannot be set
        logging.getLogger("opentrain").warning("could not date the plan's models", exc_info=True)
    from opentrain.kernel.readiness import assess
    from opentrain.kernel.store import lock_for

    readiness = assess(project, clean, root)  # may look at this machine: before the lock
    with lock_for(f"plan:{root}"):
        old = _record(project, sid)
        # a step keeps the job it stands on only when that is running or succeeded: a cancelled or failed run is history,
        # and the step it belonged to is still to do (never shown as "up next" pointing at a dead job)
        # A finished plan's successor is a new plan: none of the old jobs carry over.
        fresh = old is not None and finished_at(project, old) is not None
        here = {s["id"]: s for s in clean}
        said_about = {c["id"] for c, s in zip(clean, steps) if s.get("about")}
        for g in [] if fresh or old is None else groups(project, old)[0]:
            step = here.get(g["step"]["id"])
            if step is None or step["kind"] != g["step"]["kind"]:
                continue
            if g["runs"] and g["step"].get("about") and step["id"] not in said_about:
                step["about"] = g["step"]["about"]  # what it scored does not change with the steps around it
            # its own run that worked, whatever ran or failed after it, else the one going now
            own = [] if g["step"].get("skipped") else [j for r, j in g["runs"] if _own_run(step, r, j) and j["state"] not in ENDED_BADLY]
            if own:
                step["job_id"] = ([j for j in own if j["state"] == "succeeded"] or own)[-1]["id"]
            # what else still runs for the step stays on it, whatever changed around it
            clean += [_still_running(r, j, here, of=step["id"])
                      for r, j in g["runs"] if j["state"] not in ENDED and j["id"] != step.get("job_id")]
        for r, j in [] if fresh or old is None else groups(project, old)[1]:
            if j["state"] not in ENDED and is_loose(r):  # and what runs on no step yet can still be put on one
                clean.append(_still_running(r, j, here, fits=[i for i in r.get("fits") or [] if i in here]))
        body = {"revision": (old or {}).get("revision", 0) + 1, "session_id": root, "recipe": str(recipe or "")[:80], "steps": clean, "approved": False,
                "rows": max((old or {}).get("rows") or 0, len((old or {}).get("steps") or []), len(clean)), "updated": time.time(), "goal": str(goal or (old or {}).get("goal") or ""),
                "change": str(change or ""), "brief": _brief(brief, (old or {}).get("brief")),
                "assumes": _assumes(assumes) if assumes is not None else (old or {}).get("assumes") or [],
                "readiness": readiness, "differs": _differs(differs, differs_why, (old or {}).get("differs"))}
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


def _still_running(row: dict[str, Any], job: dict[str, Any], here: dict[str, Any], **more: Any) -> dict[str, Any]:
    """The row a running job keeps when the plan around it is revised: which job, and what it is a run of. Its price and
    what approving it allowed belong to the plan the person sees now, so neither comes along."""
    return {"id": row["id"] if row["id"] not in here else f"{row['id']}-{job['id'][-6:]}", "kind": row["kind"],
            "label": row["label"], "note": row.get("note") or "", "estimate_usd": 0.0, "minutes": None, "skipped": False,
            "added": True, "then": [], "smoke": _is_smoke(row), "job_id": job["id"],
            **({"about": row["about"]} if row.get("about") else {}), **more}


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
            from opentrain.evals.frozen import report_of

            on = {x["dataset"] for x in report_of(project, sid)["tests"] if x["id"] == t["test"]}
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
    trains with its own script (``script_why``). ``data``: what it learns from or works on, by name. ``models``: the
    models the agent picked for it (``_models``)."""
    out: dict[str, Any] = {}
    if s.get("models"):
        out["models"] = _models(i, s["models"])
    if s.get("data"):
        got = [s["data"]] if isinstance(s["data"], str) else s["data"]
        if not isinstance(got, list):
            raise PlanError(f"step {i + 1}: data is a list of names (datasets, files, task ids, tasks, traces)")
        out["data"] = [str(x).strip() for x in got if str(x).strip()]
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


def _models(i: int, models: Any) -> list[dict[str, str]]:
    """The models a step uses that the agent picked: ``[{id, released?, why?}]`` or plain ids. ``why``: the reason it
    is this one, above all when a newer one was passed over."""
    models = models if isinstance(models, list) else [models]
    out = []
    for m in models:
        m = {"id": m} if isinstance(m, str) else m
        if not isinstance(m, dict) or not str(m.get("id") or "").strip():
            raise PlanError(f"step {i + 1}: models is a list of {{id, released?, why?}}")
        out.append({k: " ".join(str(m[k]).split()) for k in ("id", "released", "why") if str(m.get(k) or "").strip()})
    return out


def _dated(steps: list[dict[str, Any]], base: str | None) -> None:
    """Put each picked model's date beside it (rows changed in place): the Hub's own for a model that is there (when
    its repo was made), else the one the agent gave, else none. A train step's base model counts as picked."""
    from opentrain.recipes.models import published

    for s in steps:
        if base and s["kind"] in ("train", "ladder") and all(m["id"] != base for m in s.get("models") or []):
            s["models"] = [*(s.get("models") or []), {"id": base}]
    dates = published({m["id"] for s in steps for m in s.get("models") or []})
    for s in steps:
        for m in s.get("models") or []:
            if dates.get(m["id"]):
                m["released"], m["source"] = dates[m["id"]], "Hugging Face"


def models_line(step: dict[str, Any]) -> str:
    """A step's models with their dates, for the plan's page: an old pick is seen, not looked up."""
    return "; ".join(f"{m['id']} (" + (("on Hugging Face since " if m.get("source") else "released ") + m["released"]
                                       if m.get("released") else "release date not known")
                     + (f"; {m['why']}" if m.get("why") else "") + ")" for m in step.get("models") or [])


def _assumes(assumes: Any) -> list[str]:
    if not isinstance(assumes, list) or len(assumes) > 5:
        raise PlanError("assumes is a list of up to 5 short lines")
    return [" ".join(str(a).split()) for a in assumes if str(a).strip()]


STEP_FIELDS = ("id", "kind", "label", "title", "note", "estimate_usd", "minutes", "then", "needs", "parallel_group",
               "about", "priced_after", "approves", "smoke", "method", "rungs", "implements", "script_why",
               "data", "models")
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


def approve(project: Any, sid: str, skip: list[str] | None = None, by: str = "person",
            revision: int | None = None) -> dict[str, Any]:
    """Approve the chat's plan minus ``skip``. ``by``: the person, or ``autonomous`` (autonomous mode). The same
    approval given again (a second click, a request sent twice) changes nothing: ``approved_at`` stays. ``revision``:
    the plan the person read; one that was set again since is not approved unseen."""
    rec = _record(project, sid)
    if rec is None:
        raise PlanError("this chat has no plan to approve")
    skip = set(skip or [])
    from opentrain.kernel.readiness import assess
    from opentrain.kernel.store import lock_for

    # checked again: the machine may have changed since the plan was made (Docker closed, a key added)
    readiness = assess(project, [s for s in rec["steps"] if s["id"] not in skip], sid)
    with lock_for(f"plan:{root_session(project, sid)}"):
        rec = _record(project, sid) or rec  # a job may have joined it meanwhile
        if revision is not None and revision != rec.get("revision", 1):
            raise PlanError("the plan changed after you opened it, so nothing was approved: read it again, then approve")
        steps = [{**s, "skipped": s["id"] in skip} for s in rec["steps"]]
        if rec.get("approved") and steps == rec["steps"] and (rec.get("approved_by") == by or by_person(rec)):
            return show(project, sid)
        now = time.time()
        history = rec.get("approvals", [])
        if not rec.get("approved"):
            differs = {"differs": rec["differs"]} if rec.get("differs") else {}
            history = [*history, {"revision": rec.get("revision", 1), "at": now, "steps": steps,
                                  "goal": rec.get("goal", ""), **differs}]
        project.store.update("plan", rec["id"], {"steps": steps, "approved": True, "approved_at": now, "approved_by": by,
                                                "approvals": history, "readiness": readiness})
    from opentrain.app import artifacts

    artifact_id = f"plan-{rec['id']}".lower()
    if not artifacts.latest(project.state, artifact_id):
        artifacts.save(project.state, id=artifact_id, kind="canonical_plan", title="Plan", session_id=rec["session_id"],
                       source="system", blocks=[{"type": "text", "text": "The approved plan, updated as its steps run."}])
    return show(project, sid)


def tell_approval(project: Any, sid: str) -> None:
    """Set the agent to work on the plan the person approved with its button, once for each approval: which one it was
    told of is on the plan (``told``), so a request sent again, or an app page opened before an update that still sends
    its own message, wakes nobody twice, and an approval saved just before a crash still reaches the agent."""
    rec = _record(project, sid) or {}
    if not rec.get("approved") or rec.get("approved_by") != "person" or rec.get("told") == rec["approved_at"]:
        return
    steps = show(project, sid)["steps"]
    dropped = "; ".join(s["label"] for s in steps if s.get("skipped")) or "none"
    project.services["runner"].prompt(sid, f"Plan approved. Dropped: {dropped}. Run the approved steps.", said="",
                                      approved=[s["label"] for s in steps if not s.get("skipped")])
    project.store.update("plan", rec["id"], {"told": rec["approved_at"]})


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
    if not any(not g["step"].get("skipped") and not any(_own_run(g["step"], r, j) for r, j in g["runs"])
               for g in groups(project, rec)[0]):  # a smoke run or a check of a step is not the step's own run
        return False
    project.store.update("plan", rec["id"], {"approved": False, "approved_by": None,
                                            "change": "autonomous mode was turned off: waiting for your approval"})
    return True


HOLD_SECONDS = 3600.0
"""A step taken by a call that has not linked its job yet stays its own this long at most (a call that died)."""
_holds: dict[str, tuple[Call, float, str | None]] = {}
"""``"<root session>:<step>"`` -> (the call that took it, when, whether its job is about the base or a version)."""


class Call:
    """One tool call while it runs (``kernel.tool.run`` sets it): a step it took is free again once it ends.
    ``tool`` and ``args``: what was called, for the input a job it starts runs on (``jobs.call_fingerprint``)."""

    def __init__(self, tool: str = "", args: dict | None = None) -> None:
        self.ended = False
        self.began = time.time()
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
    call, at, _ = held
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
        call = CALL.get()  # a tool call (its context reaches the thread a sync tool runs in)
        for key, held in list(_holds.items()) if call is not None else ():
            of, _, taken = key.rpartition(":")
            if of == root and held[0] is not call and _held(root, taken) and call.tool \
                    and held[0].mark(project) == call.mark(project):
                raise PlanError(f"Not run (plan step): this same call is already starting its run for {taken}. "
                                "Another arm beside it needs something that differs")
        step = _require(project, sid, kind, smoke, about, root, prefer, named)
        if step and call is not None:
            _holds[f"{root}:{step}"] = (call, time.time(), about)
        return step


def _add_row(project: Any, rec: dict[str, Any], root: str, kind: str, label: str, note: str, smoke: bool,
             about: str | None, **more: Any) -> str:
    """A row for a job the plan did not list by itself: a run of a step (``of``), or a job on no step yet. Its id is
    never used twice in a plan, and rows whose job never started are cleared away."""
    n = max(int(rec.get("rows") or 0), len(rec["steps"])) + 1
    while any(s["id"] == f"a{n}" for s in rec["steps"]):
        n += 1
    row = {"id": f"a{n}", "kind": kind, "label": label[:120], "note": note, "estimate_usd": 0.0, "minutes": None,
           "skipped": False, "added": True, "then": [], "smoke": smoke, **({"about": about} if about else {}), **more}
    steps = [s for s in rec["steps"] if not s.get("added") or s.get("job_id") or str(s["id"]).startswith("p")
             or _held(root, s["id"])]
    project.store.update("plan", rec["id"], {"steps": [*steps, row], "rows": n})
    return row["id"]


def _place(project: Any, rec: dict[str, Any], root: str, kind: str, smoke: bool,
           about: str | None) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """The step a job that named none is for, when only one can be meant: the one step of its sort that still needs a
    run, or the only one there is. ``(None, the steps it could be)`` when more than one fits: it is asked, never guessed.
    ``(None, [])`` when none does (the base scored when the plan only scores a trained version)."""
    planned = [g for g in groups(project, rec)[0] if g["step"]["kind"] == kind and not g["step"].get("skipped")]

    def of_model(g: dict[str, Any]) -> bool:
        return about is None or _is_base(g["step"], rec["steps"]) == (about == "base")

    fits = [g for g in planned if _is_smoke(g["step"]) == smoke and of_model(g)]
    if not fits and smoke:  # a smoke run nobody planned: a check of the real run's step
        fits = [g for g in planned if of_model(g)]
    if not fits:
        return None, []

    def needs_run(g: dict[str, Any]) -> bool:
        if any(_held(root, s["id"]) for s in rec["steps"] if _root(rec["steps"], s["id"]) == g["step"]["id"]):
            return False  # a call is starting its job right now
        now = standing(g["step"], g["runs"])
        return now is None or now["state"] in ENDED_BADLY

    need = [g for g in fits if needs_run(g)]
    one = need if len(need) == 1 else fits if len(fits) == 1 else []
    return (one[0]["step"], []) if one else (None, [g["step"] for g in need or fits])


def _run_of(project: Any, rec: dict[str, Any], root: str, step: dict[str, Any], kind: str, smoke: bool,
            about: str | None) -> str:
    """The row for one more job of ``step``: the step itself when nothing has run for it, else a run of it."""
    if _open(step, root) and _same_work(step, {"kind": kind, "smoke": smoke, "about": about}):
        return step["id"]
    return _add_row(project, rec, root, kind, step["label"], "added after approval" if smoke and not _is_smoke(step)
                    else "run again after approval", smoke, about, of=step["id"])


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
            running = project.store.get("job", s["job_id"]) if s.get("job_id") else None
            if running and running.get("plan_call") == mine and running.get("state") not in ("succeeded", "failed", "cancelled"):
                raise PlanError(f"Not run (plan step): this same call already runs as run {running['id']} "
                                f"({s['id']}). Another arm beside it needs something that differs")
    if step["kind"] != kind or _is_smoke(step) != smoke or (about is not None
                                                            and _is_base(step, steps) != (about == "base")):
        # a step is a unit of work, not one job: a smoke run, an eval or a base look done for it is added under
        # it (``of``), with its own kind and flags, so its cost counts under the step the call named
        differs = [w for w, d in (("kind " + kind, step["kind"] != kind),
                                  ("a smoke run" if smoke else "a full run", _is_smoke(step) != smoke),
                                  (f"about {'the base model' if about == 'base' else 'a trained version'}",
                                   about is not None and _is_base(step, steps) != (about == "base"))) if d]
        return _add_row(project, rec, root, kind, step["label"],
                        f"added under {step['id']} ({', '.join(differs)}; {step['id']} is {step['kind']}"
                        f"{', smoke' if _is_smoke(step) else ''})", smoke, about, of=_root(steps, step["id"]))
    if _open(step, root):
        return step["id"]
    job = project.store.get("job", step["job_id"]) if step.get("job_id") else None
    note = (f"beside {step['id']}, whose run is starting" if job is None else
            f"run again after {step['id']}'s run {job['id']} {job['state']}"
            if job.get("state") in ("succeeded", "failed", "cancelled") else
            f"beside {step['id']}'s run {job['id']}, {job.get('state') or 'starting'}")
    return _add_row(project, rec, root, kind, step["label"], note, smoke, about, of=_root(steps, step["id"]))


def _require(project: Any, sid: str, kind: str, smoke: bool, about: str | None, root: str,
             prefer: str | None = None, named: bool = False) -> str:
    rec = _record(project, sid)
    proposal = _approved_proposal(project, sid, kind)
    if proposal is not None and (rec is None or not rec.get("approved")):
        # the person approved this very step through `propose`: that is the go-ahead, not a second gate to pass
        return _proposal_step(project, rec, root, kind, smoke, about, prefer, named, proposal)
    from opentrain.kernel import autonomy

    by = autonomy.approver(project, sid)  # autonomous mode or `opentrain run --yes`: nobody waits on the person
    again = ("revise the plan (plan_set); " + (f"it is approved automatically ({by})" if by else
                                               "the person approves it again in Live"))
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
        elif not waiting(rec, groups(project, rec)[0]):
            raise PlanError("Not run (plan gate): what the person said yes to in the chat was one run, and it has "
                            "started; the plan has no other step waiting for them. To clear it: `propose` this run, or "
                            "set the plan again with it as a step")
        else:
            raise PlanError("Not run (plan gate): the plan is waiting for the person's approval in Live; "
                            "nothing paid runs before it. To clear it: end your turn and wait for the approval (do "
                            "not also `propose` this step)")
    ended = finished_at(project, rec)
    if ended is not None and _asked_since(project, sid, ended):
        raise PlanError("Not run (plan finished): this chat's plan is finished and the person has asked for more "
                        "since. To clear it: set a new plan for this request (plan_set: every paid or long step, "
                        "with its estimate, or priced_after <step> where it is not known yet)"
                        + (f"; it is approved automatically ({by})" if by else "; the person approves it in Live"))
    named_step = next((s for s in rec["steps"] if named and s["id"] == prefer), None)
    if named_step is not None:  # the call named this step: bound to it (or a child under it), or refused
        return _named_step(project, rec, kind, smoke, about, root, prefer)
    of_kind = [s for s in rec["steps"] if s["kind"] == kind]
    if not of_kind and proposal is not None:
        # the plan has no step of this kind, but the person approved this very job through `propose`: that is
        # their go-ahead for it, shown in the plan as an added step with its cap
        return _proposal_step(project, _record(project, sid) or rec, root, kind, smoke, about, prefer, named, proposal)
    if not of_kind:
        raise PlanError(f"Not run (plan scope): the approved plan has no step of this kind ({kind}: "
                        f"{KINDS.get(kind, kind)}), so the approval does not cover it. To clear it: {again}, with "
                        "the step added")
    if all(s.get("skipped") for s in of_kind):
        raise PlanError(f"Not run (plan scope): the person removed this step ({of_kind[0]['label']}) from the plan; "
                        "do not run it")
    row, fits = _file(project, rec, root, kind, smoke, about, prefer, named)
    return row or _add_row(project, rec, root, kind, "Smoke run (a few steps, same shape)" if smoke else KINDS[kind].capitalize(),
                           "added after approval" if smoke else "run again after approval", smoke, about,
                           fits=[s["id"] for s in fits])


def _file(project: Any, rec: dict[str, Any], root: str, kind: str, smoke: bool, about: str | None,
          prefer: str | None, named: bool) -> tuple[str, list[dict[str, Any]]]:
    """The row for a job that may run, whatever let it (the plan's approval, or a yes in the chat): on the step the call
    named, the step its work item ran under, or the only step it can be for. ``("", the steps it could be)`` otherwise."""
    if named and prefer:  # the call named this step: bound to it, or refused; never another step of the kind
        return _named_step(project, rec, kind, smoke, about, root, prefer), []
    by_id = {s["id"]: s for s in rec["steps"]}
    known = by_id.get(_root(rec["steps"], prefer)) if prefer else None  # the step its work item already ran under
    if known is not None and not known.get("skipped") and not is_loose(known):
        return _run_of(project, rec, root, known, kind, smoke, about), []
    step, fits = _place(project, rec, root, kind, smoke, about)
    return ("", fits) if step is None else (_run_of(project, rec, root, step, kind, smoke, about), [])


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
    from opentrain.kernel.store import lock_for

    now = time.time()

    def priced(s: dict[str, Any]) -> dict[str, Any]:
        if usd is None:
            return {"open_price": True}
        if s.get("unpriced") and not s.get("priced_at"):
            return {"estimate_usd": round(float(usd), 2)}  # its first price: nothing was approved before it
        return {"priced_usd": round(max(float(usd), float(s.get("priced_usd") or 0.0)), 2)}

    with lock_for(f"plan:{root_session(project, sid)}"):
        rec = _record(project, sid)
        if rec is not None:
            steps = [{**s, **priced(s), "priced_at": now} if s["id"] == step_id else s for s in rec["steps"]]
            project.store.update("plan", rec["id"], {"steps": steps})


def attach(project: Any, sid: str, kind: str, about: str | None = None, prefer: str | None = None) -> str:
    """For free work: the approved plan's step it is, so the step follows the job; "" when the plan has none like it.
    Never refuses. Which step is settled as for paid work: named, or the only one it can be, or asked."""
    from opentrain.kernel.store import lock_for

    if _active(project, sid) is None:
        return ""
    root = root_session(project, sid)
    with lock_for(f"plan:{root}"):
        rec = _record(project, sid)
        named = next((s for s in rec["steps"] if s["id"] == _root(rec["steps"], prefer)), None) if prefer else None
        if named is not None and not named.get("skipped") and not is_loose(named):
            row = _run_of(project, rec, root, named, kind, False, about)
        else:
            step, fits = _place(project, rec, root, kind, False, about)
            if step is None and (not fits or not any(_same_work(s, {"kind": kind, "smoke": False, "about": about})
                                                     for s in fits)):
                return ""
            row = _run_of(project, rec, root, step, kind, False, about) if step is not None else \
                _add_row(project, rec, root, kind, KINDS[kind].capitalize(), "run after approval", False, about,
                         fits=[s["id"] for s in fits])
        if (call := CALL.get()) is not None:
            _holds[f"{root}:{row}"] = (call, time.time(), about)
        return row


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
    from opentrain.kernel.store import lock_for

    root = root_session(project, sid)
    with lock_for(f"plan:{root}"):  # the rows are read and written whole: another call may be adding one
        held = _holds.pop(f"{root}:{step_id}", None)  # its job names it now
        rec = _record(project, sid)
        if rec is None:
            return
        call = CALL.get()
        if call is not None:  # on the job, so it holds when the plan is revised or the job is moved
            project.store.update("job", job_id, {"plan_call": call.mark(project)})
        steps = [{**s, "job_id": job_id} if s["id"] == step_id else s for s in rec["steps"]]
        project.store.update("plan", rec["id"], {"steps": steps})
        _on_job(project, rec, steps, step_id, job_id, held[2] if held else None)


def _on_job(project: Any, rec: dict[str, Any], steps: list[dict[str, Any]], step_id: str, job_id: str,
            about: str | None = None) -> None:
    fields: dict[str, Any] = {"plan_id": rec["id"], "plan_revision": rec.get("revision", 1), "plan_step_id": step_id,
                              "plan_estimate_usd": None, "plan_runs": None, "plan_prior_usd": None}
    row = next((s for s in steps if s["id"] == step_id), None)
    if row:  # what it is a run of stays with the job when the plan around it changes
        about = about or ((project.store.get("job", job_id) or {}).get("plan_work") or {}).get("about")
        fields["plan_work"] = {"kind": row["kind"], "smoke": _is_smoke(row), **({"about": about} if about else {})}
    of = _root(steps, step_id)
    if of != step_id:  # another job of a planned step: its alerts count the step's other jobs, against what was approved
        est = next((s.get("estimate_usd") for s in steps if s["id"] == of), None)
        fields.update(plan_estimate_usd=est, **step_spend(project, steps, of, job_id))
    project.store.update("job", job_id, fields)


def refile(project: Any, sid: str, job_id: str, step_id: str) -> dict[str, Any]:
    """Put a job of this chat on the plan step it is really for, at any time, running or ended; ``none`` says it is for
    no step, so nobody asks again. The step it was on goes back to what its other runs say. Returns the step."""
    from opentrain.kernel import worklist
    from opentrain.kernel.store import lock_for

    root = root_session(project, sid)
    with lock_for(f"plan:{root}"):
        rec, job = _record(project, sid), project.store.get("job", job_id)
        if rec is None:
            raise PlanError("this chat has no plan")
        if job is None or not job.get("session_id") or root_session(project, job["session_id"]) != root:
            raise PlanError(f"{job_id!r} is no run of this chat")
        steps = rec["steps"]
        if step_id == "none":
            row = next((s for s in steps if s.get("job_id") == job_id), None)
            if row is not None and not is_loose(row):
                raise PlanError(f"{job_id} already ran as {_root(steps, row['id'])}: put it on the step it is for")
            project.store.update("plan", rec["id"], {"steps": [{**s, "fits": []} if s is row else s for s in steps],
                                                    "beside": [*(x for x in rec.get("beside") or [] if x != job_id), job_id]})
            return {"id": "none", "label": "no step"}
        planned = [s for s in steps if not s.get("of") and not is_loose(s) and not s.get("skipped")]
        step = next((s for s in planned if s["id"] == _root(steps, step_id)), None)
        if step is None:
            raise PlanError(f"{step_id!r} is no step of the plan. Its steps: "
                            + "; ".join(f"{s['id']} ({s['label']})" for s in planned))
        old = next((s for s in steps if s.get("job_id") == job_id), None)
        if old is not None and _root(steps, old["id"]) == step["id"]:
            return step
        ran = str(job.get("kind") or "")
        work = job.get("plan_work") or {"kind": step["kind"] if ran == "sample" and step["kind"].startswith("sample")
                                        else ran if ran in KINDS else "command", "smoke": False}
        kind, smoke = work["kind"], bool(work.get("smoke"))
        steps = [{k: v for k, v in s.items() if k != "job_id"} if s is old else s for s in steps
                 if not (s is old and s.get("added"))]
        project.store.update("plan", rec["id"], {"steps": steps})
        rec = {**rec, "steps": steps}
        # scoring the base is not the step that scores a trained version, whoever files it there: a check beside it
        row = _run_of(project, rec, root, step, kind, smoke, work.get("about"))
        link(project, sid, row, job_id)
        if old is not None:
            worklist.step_moved(project, root, job_id, row)
        return step


ABOUT_WORDS = {"base": "the base model", "version": "a trained version"}


def beside(project: Any, sid: str, job_id: str) -> str:
    """Why a job put on a step is a check beside it and not the step's own run, or "" when it is the step's own."""
    steps = (_record(project, sid) or {}).get("steps") or []
    row = next((s for s in steps if s.get("job_id") == job_id), None)
    step = row and next((s for s in steps if s["id"] == _root(steps, row["id"])), None)
    if not row or not step or _own_run(step, row, _job(project, row) or {}):
        return ""
    if row["kind"] != step["kind"]:
        return f"the run is {row['kind']}, the step is {step['kind']}"
    if _is_smoke(row) != _is_smoke(step):
        return "one is a smoke run, the other is not"
    return (f"the run scored {ABOUT_WORDS[row['about']]}, the step scores {ABOUT_WORDS[step['about']]}; if the step is "
            f"wrong about that, set the plan again with about: {row['about']} on it")


def filed(project: Any, sid: str, job_id: str, named: bool) -> str:
    """What the call that started a job is told about where it went: nothing when it named the step, the step when it
    was worked out, and which steps it could be when that is not known. "" when the plan has nothing like it."""
    rec = _record(project, sid)
    steps = (rec or {}).get("steps") or []
    row = next((s for s in steps if s.get("job_id") == job_id), None)
    if row is None:
        return ""
    if is_loose(row):
        if not row.get("fits"):
            return "" if not row.get("about") else (
                f"This run scores {ABOUT_WORDS[row['about']]} and no step of the plan is for that, so it is beside the steps.")
        could = "; ".join(f"{s['id']} ({s['label']})" for s in steps if s["id"] in row["fits"])
        return (f"Run {job_id} is on no step of the plan yet: you named none and it is not clear which it is for. Put it on its "
                f"step now: `plan file job={job_id} step=<id>` (`step=none`: it is for none of them). Could be: {could}. Next time name it in the call "
                "(`item`: the step's id).")
    if named:
        return ""
    of = next(s for s in steps if s["id"] == _root(steps, row["id"]))
    same = [s for s in steps if s["kind"] == of["kind"] and not s.get("of") and not is_loose(s) and not s.get("skipped")]
    return (f"Filed under plan step {of['id']} ({of['label']}). Wrong step? `plan file job={job_id} step=<id>`."
            if len(same) > 1 else "")


def unfiled(project: Any, sid: str) -> list[dict[str, Any]]:
    """The chat's jobs still waiting to be put on a step: ``[{job_id, title, state, fits}]``."""
    rec = _record(project, sid)
    if rec is None or not rec.get("approved"):
        return []
    return [{"job_id": j["id"], "title": j.get("title") or r["label"], "state": j["state"], "fits": r["fits"]}
            for r, j in groups(project, rec)[1] if r.get("fits")]


def unseen(job: dict[str, Any] | None) -> bool:
    """The job ended without its outcome being seen: detached provider work that stopped on its own (Modal gives
    no exit status), or an exit 0 whose log ends in an error."""
    r = (job or {}).get("result")
    if not isinstance(r, dict):
        return False
    return bool(r.get("log_ends_in")) or (isinstance(r.get("remote"), dict) and r["remote"].get("verified") is False)


def unverified(job: dict[str, Any] | None) -> bool:
    """``unseen``, and the agent has not said what it came to (``settle``). Its step ran to an end but is not counted as
    done well."""
    return unseen(job) and not job.get("judged")


UNVERIFIED = ("ended without its outcome being seen, so it is not a step done; its run's result says where its "
              "own output is")


def _check(job: dict[str, Any]) -> str:
    """How an ``unseen`` job's step stands, in words: what was not seen, and what the agent judged of it."""
    error, said = job["result"].get("log_ends_in"), job.get("judged")
    how = f"counted {said['status']} by the agent, from its output" + (f": {said['reason']}" if said["reason"] else "") if said else UNVERIFIED
    return how + (f". Its log ends in an error: {error}" if error else "")


def has_step(project: Any, sid: str, step_id: str) -> bool:
    return any(s["id"] == step_id for s in (_record(project, sid) or {}).get("steps") or [])


def settle(project: Any, sid: str, step_id: str, status: str, reason: str = "") -> dict[str, Any]:
    """The agent's own word on a step whose job ended ``unseen``: done or failed. Kept on the job, so a new run of the step
    stands by itself. Every other step's state is its job's. Returns the step as shown."""
    step = next((s for s in show(project, sid)["steps"] if s["id"] == step_id), None)
    job = project.store.get("job", step["job_id"]) if step and step.get("job_id") else None
    if job is None or job.get("state") not in ENDED or not unseen(job):
        raise PlanError(f"step {step_id} takes its state from its run ({(step or {}).get('state', 'not run')}): only one whose "
                        "run ended without its outcome being seen is yours to settle")
    if status not in ("done", "failed"):
        raise PlanError("a plan step is settled as done or failed")
    if status == "failed" and not reason.strip():
        raise PlanError("To mark it failed, say why in a sentence (`reason`)")
    project.store.update("job", job["id"], {"judged": {"status": status, "reason": " ".join(reason.split()), "at": time.time()}})
    return next(s for s in show(project, sid)["steps"] if s["id"] == step_id)


def unsettled(project: Any, sid: str) -> list[dict[str, str]]:
    """The plan's ``unverified`` steps, as the reminders name open work."""
    return [{"id": s["id"], "title": f"{s['label']} (plan step: its run ended, what it came to is not recorded)"}
            for s in (show(project, sid) or {}).get("steps") or []
            if s.get("verified") is False and not s.get("of") and not s.get("skipped")]


def unseen_ends(project: Any, sid: str) -> list[str]:
    """The plan's steps whose job ended ``unseen``, one line each, for what is said when a run ends."""
    steps = (show(project, sid) or {}).get("steps") or []
    return [f"{s['id']} {s['label']} [run {s['job_id']}]: {s['check']}" for s in steps
            if s.get("check") and not s.get("of") and not s.get("skipped")]


def active_jobs(project: Any) -> list[dict[str, Any]]:
    return [j for j in project.store.find("job") if j.get("state") not in ENDED]


def show(project: Any, sid: str, active: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """The plan with each step's live state, cost and result, read from its job. ``active``: the project's unfinished
    jobs (``active_jobs``), when the caller shows many plans and has read them once."""
    rec = _record(project, sid)
    if rec is None:
        return None
    planned, loose = groups(project, rec)
    by_step, redo = {g["step"]["id"]: g for g in planned}, _to_redo(planned)
    steps, spent, estimate = [], 0.0, 0.0
    for s in rec["steps"]:
        own = _job(project, s) or None
        if s.get("added") and own is None and not str(s["id"]).startswith("p"):
            continue  # a run whose job never started
        if (own or {}).get("title") and s["label"] == KINDS.get(s["kind"], "").capitalize()[:120]:
            s = {**s, "label": own["title"][:120]}  # a step nobody named is called what its run is called
        g = by_step.get(s["id"])
        job = standing(s, g["runs"]) if g else own  # a planned step says what its runs come to, a run its own job
        last = job if s["id"] in redo else None  # its last run, which says nothing about the step any more
        if last:
            job = None
        state = "skipped" if s.get("skipped") else job["state"] if job and job.get("state") in ENDED else \
            "running" if job else "ready" if rec.get("approved") else "planned"
        cost = (own or {}).get("cost_usd")
        if g:
            s = {**s, "job_id": (job or last or own or {}).get("id"), **({"last_try": last["state"]} if last else {}),
                 "all_runs": [{"job_id": j["id"], "state": j["state"] if j["state"] in ENDED else "running",
                               "title": j.get("title") or "", **({"verified": False} if unverified(j) else {})}
                              for _, j in g["runs"]]}
        elif is_loose(s):
            s = {**s, "unfiled": True}
        if not s.get("skipped"):
            estimate += s.get("estimate_usd") or 0.0
        spent += float(cost or 0.0)
        t = (job or {}).get("time") or {}
        from opentrain.kernel.experiments import outcome

        measured = outcome(job or {})
        result = (f"{measured['passed']}/{measured['graded']} graded attempts passed; "
                  f"{measured['ungraded']} ungraded" if measured else
                  (job or {}).get("summary") or (job or {}).get("detail"))
        used = models_line(s)
        note = " ".join(x for x in (s.get("note"), f"Models: {used}." if used else "") if x)
        steps.append({**s, "note": note, "state": state, "cost_usd": cost, **({"sends": SENDS[s["kind"]]} if s["kind"] in SENDS else {}), "cost_source": (own or {}).get("cost_source") or
                      ("estimate" if cost else None), "result": result,
                      "error": (job or {}).get("error"), "started": t.get("started"), "ended": t.get("ended"),
                      **({"verified": False} if unverified(job) else {}), **({"check": _check(job)} if unseen(job) else {}),
                      **{k: job[k] for k in ("rungs", "skip_reason") if (job or {}).get(k)}})
    for key, found in (("waits_for", _waits_for(steps)), ("behind", _behind(planned))):
        for i, other in found.items():
            next(s for s in steps if s["id"] == i)[key] = other
    from opentrain.kernel import review

    unpriced = [s["label"] for s in steps if not s.get("skipped") and s.get("estimate_usd") is None]
    checked = review.shown(rec.get("review"))
    for_ids = set((rec.get("review") or {}).get("steps") or ())  # the steps it reviewed, a script's and a teacher's included
    for st in steps:  # the data review's verdict sits beside each step that trains on the data
        if checked and not st.get("skipped") and (st["kind"] in review.TRAINING_KINDS or st["id"] in for_ids):
            st["review"] = checked
    for st in steps:  # each planned step's cost over all its runs (its own and its reruns'), beside its estimate
        if st["id"] in by_step:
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
            "approved": bool(rec.get("approved")), "waiting": waiting(rec, planned), "approved_at": rec.get("approved_at"),
            "approved_by": rec.get("approved_by") if rec.get("approved") else None,
            "progress": progress(steps), "others": _others(project, rec, planned, loose, active_jobs(project) if active is None else active),
            "beyond": beyond(project, rec, planned),
            "estimate_usd": round(estimate, 2), "spent_usd": round(spent, 2),
            **({"unpriced": f"not in estimate_usd, no price yet: {'; '.join(unpriced)}"} if unpriced else {}),
            "readiness": _setup(rec.get("readiness"), bool(rec.get("approved"))),
            **({"data_review": checked} if checked else {})}


def beyond(project: Any, rec: dict[str, Any], planned: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The chat's training runs and scores started since the plan was approved that are on none of its steps: what
    the work has become that the plan does not say. Not one a ladder started (``under``), one that is asked about already
    (``unfiled``), or one filed as for no step."""
    if not rec.get("approved") or not rec.get("approved_at"):
        return []
    from opentrain.kernel.training_runs import trains

    on = {j["id"] for g in planned for _, j in g["runs"]} | set(rec.get("beside") or ())
    on |= {s["job_id"] for s in rec["steps"] if s.get("job_id") and s.get("fits")}
    chats = [rec["session_id"], *(s["id"] for s in project.store.find("session", parent_id=rec["session_id"]))]
    return [{"job_id": j["id"], "title": j.get("title") or j["kind"]}
            for j in sorted((j for c in chats for j in project.store.find("job", session_id=c)), key=_began)
            if _began(j) > rec["approved_at"] and j["id"] not in on and not j.get("smoke") and not j.get("under")
            and (j.get("kind") == "eval" or trains(j))]


def progress(steps: list[dict[str, Any]]) -> dict[str, int]:
    """How far a shown plan got: its kept steps, how many are done well, failed and running."""
    kept = [s for s in steps if not s.get("of") and not s.get("unfiled") and not s.get("skipped")]
    return {"steps": len(kept), "done": sum(s["state"] == "succeeded" and s.get("verified", True) for s in kept),
            "failed": sum(s["state"] == "failed" for s in kept), "running": sum(s["state"] == "running" for s in kept)}


def _others(project: Any, rec: dict[str, Any], planned: list[dict[str, Any]],
            loose: list[tuple[dict[str, Any], dict[str, Any]]], active: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What runs in this chat outside the plan's steps, started by any path at all (free work, a script followed in
    the background, a job no step is known for yet): work that runs is always on the board."""
    rows = {j["id"]: r for r, j in loose}
    on = {j["id"] for g in planned if not g["step"].get("skipped") for _, j in g["runs"]}  # a dropped step shows no work
    labels = {s["id"]: s["label"] for s in rec["steps"]}
    out = []
    for j in active:
        if j["id"] in on or j.get("kind") == "subagent" or not j.get("session_id"):
            continue
        if j["session_id"] != rec["session_id"]:
            try:
                if root_session(project, j["session_id"]) != rec["session_id"]:
                    continue
            except KeyError:
                continue
        fits = [{"id": i, "label": labels[i]} for i in (rows.get(j["id"]) or {}).get("fits") or [] if i in labels]
        out.append({"job_id": j["id"], "title": j.get("title") or j.get("kind") or "job", "started": _began(j) or None,
                    "fits": fits})
    return out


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


def _proposal_step(project: Any, rec: dict[str, Any] | None, root: str, kind: str, smoke: bool, about: str | None,
                   prefer: str | None, named: bool, grant: dict[str, Any]) -> str:
    """The row for a job the person approved through a proposal. Their yes says that it may run; which step it is for is
    settled as for any job (``_file``). Only a job no step of the plan is for gets a step of its own, with its cap."""
    step_id = f"p{grant['source'][-6:]}"
    if rec is None or any(s["id"] == step_id for s in rec["steps"]):
        return step_id  # with no plan to show it in, the proposal itself is the record
    row, fits = _file(project, rec, root, kind, smoke, about, prefer, named)
    if row:
        return row
    label, note = KINDS.get(kind, kind).capitalize(), "approved through a proposal"
    if fits:
        return _add_row(project, rec, root, kind, label, note, smoke, about, fits=[s["id"] for s in fits])
    step = {"id": step_id, "kind": kind, "label": label[:120], "note": note, "estimate_usd": grant.get("cap_usd") or 0.0,
            "minutes": None, "skipped": False, "added": True, "then": []}
    project.store.update("plan", rec["id"], {"steps": [*rec["steps"], step]})
    return step_id
