"""Train tools: the typed actions that cost money, touch the evals, or change what is live.

Each one goes through the server's enforcement in ``opentrain.recipes.service.RunService`` (spend ledger, eval
cap, held-out isolation, the gate, the registry) under the session's own run in the run record.
Work that takes minutes or hours (mining, sampling, scoring, training) starts a job and returns at
once; the job reports back into the session when it ends.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from opentrain.kernel.jobs import JobContext
from opentrain.kernel.requirements import SHOWN
from opentrain.kernel.tool import MAX_OUTPUT, Tool, ToolContext, ToolError, ToolResult, schema
from opentrain.kernel.views import SCHEMA as VIEW
from opentrain.recipes.data.recipe import PRESETS


def _server(ctx: ToolContext, role: str = "trainer"):
    """The enforcement server for this session's run (opened on first use)."""
    from opentrain.kernel import trainfile
    from opentrain.kernel.spend import open_chat_run
    from opentrain.recipes.service import RunService as Server

    tf = trainfile.for_chat(ctx.project, ctx.session_id)
    ctx.project.state.mkdir(parents=True, exist_ok=True)
    ctx.project.session(ctx.session_id)  # raises when there is no such chat
    return Server(ctx.project.state, role, open_chat_run(ctx.project, ctx.session_id, f"mcp:{role}", {"goal": tf.goal}), tf)


def need_model(ctx: ToolContext) -> Any:
    """This chat's Trainfile, refusing (to the agent) only when no base model is chosen: there is nothing to train
    or price yet. Whether a recipe is filed is a fact (``recipe_state``), never a refusal."""
    from opentrain.kernel import trainfile

    tf = trainfile.for_chat(ctx.project, getattr(ctx, "session_id", None))
    if not tf.chosen:
        raise ToolError(trainfile.NOT_CHOSEN)
    if not tf.base_model:  # outside a chat, with no `base model` line
        raise ToolError(trainfile.NO_BASE_MODEL)
    return tf


def recipe_state(ctx: ToolContext) -> str | None:
    """None when the chat has a filed recipe; else that none is filed yet, and whether `recipe design` is running
    for it (its job id). A fact beside a plan that needs no recipe (one that only measures)."""
    sid = getattr(ctx, "session_id", None)
    if not sid or has_recipe(ctx.project, sid):
        return None
    running = design_running(ctx.project, sid)
    return ("no recipe is filed for this chat yet; "
            + (f"`recipe design` is running as run {running['id']}" if running else "no `recipe design` is running"))


# ------------------------------------------------------------------ research first
#
# A chat's plan and its training come from OpenTrain's research, not from the agent's own reading: a run planned
# from one search and a paper it never opened (a pretraining plan, 2026-12-24) trained what nobody researched, and a
# recommendation written while the research ran (2026-12-27) went to the person before the research had read a
# page. Until `recipe design` files a recipe, a plan that trains and every run that trains is held, and the agent is
# told to wait for it. Only the person's own decision goes without it (``recipe_skip``).

NEEDS_NO_RECIPE = ("eval", "sample_base", "serve")
"""Plan steps that use a model as it is (score it, see it try the tasks, serve it): they run before any research.
A script (``command``) waits only when its step trains (``review.trains``): scoring the base on the person's own
harness is measuring too. Every other step trains or makes training data, and waits for the recipe."""

RESEARCH_TAKES = "often 10 to 40 minutes"


def design_jobs(project: Any, sid: str) -> list[dict[str, Any]]:
    """The chat's `recipe design` jobs (a subagent counts as its chat), newest first."""
    from opentrain.kernel.plan import root_session

    try:
        chat = root_session(project, sid)
    except KeyError:
        return []
    found = [j for j in project.store.find("job", session_id=chat) if j.get("recipe_design")]
    return sorted(found, key=lambda j: float((j.get("time") or {}).get("created") or 0), reverse=True)


def design_running(project: Any, sid: str) -> dict[str, Any] | None:
    from opentrain.kernel.jobs import TERMINAL

    return next((j for j in design_jobs(project, sid) if j.get("state") not in TERMINAL), None)


def research_skipped(project: Any, sid: str) -> dict[str, Any] | None:
    """Why the chat goes without research: the person's words (``recipe_skip``), or that it is an outside agent's
    chat (`opentrain bridge`): OpenTrain never sees that person's messages, so it cannot hold their work for an
    answer only they could give."""
    from opentrain.kernel.plan import root_session

    try:
        meta = (project.session(root_session(project, sid)) or {}).get("metadata") or {}
    except KeyError:
        return None
    if meta.get("outside"):
        return {"outside": True}
    return meta.get("research_skipped") or None


def _researching(j: dict[str, Any]) -> str:
    """How far a running design is, in a few words: its phase, the questions answered, minutes so far."""
    r = j.get("research") or {}
    qs = r.get("questions") or []
    done = sum(1 for q in qs if q.get("state") in ("done", "failed"))
    began = float((j.get("time") or {}).get("started") or time.time())
    parts = [r.get("said") or "researching", *([f"{done} of {len(qs)} questions answered"] if qs else []),
             f"{max(0, time.time() - began) / 60:.0f} min so far"]
    return ", ".join(parts)


WAIT = ("Tell the person the research is running and what it is looking at, give no recommendation of your own "
        "(a method, a model, data or a plan: that is the recipe's), and end your turn: the recipe wakes you when it is "
        "filed. Only the person can say to go without it (`recipe skip` with their words, or the option they picked).")


def research_hold(project: Any, sid: str | None, doing: str) -> str | None:
    """Why ``doing`` (a plan that trains, a job that trains) waits for research in this chat, or None: a recipe is
    filed, or the person said to go without one."""
    if not sid or has_recipe(project, sid) or research_skipped(project, sid):
        return None
    jobs = design_jobs(project, sid)
    if running := design_running(project, sid):
        return (f"Held, nothing ran or was spent: {doing} waits for OpenTrain's research, which is running as run "
                f"{running['id']} ({_researching(running)}; {RESEARCH_TAKES} in all). " + WAIT)
    if jobs:  # the last design ended without a recipe
        from opentrain.kernel import autonomy

        last, times = jobs[0], f" ({len(jobs)} ended without one so far)" if len(jobs) > 1 else ""
        how = (f"was stopped ({last.get('error')})" if last.get("state") == "cancelled"
               else f"failed: {str(last.get('error') or '')[:200]}" if last.get("state") == "failed"
               else "filed no recipe")
        other = ("go without it (`recipe skip`, no quote: nobody is here to ask) and say so in your report"
                 if autonomy.is_on(project, sid) else
                 "ask the person whether to go without it (`recipe skip` with their words, or the option they picked)")
        return (f"Held, nothing ran or was spent: {doing} waits for OpenTrain's research, and the last one (run "
                f"{last['id']}) {how}{times}. Start `recipe design` again with the goal and what you checked, or "
                f"{other}.")
    return (f"Held, nothing ran or was spent: {doing} comes after OpenTrain's research. Start `recipe design` with "
            "the goal and what you checked; it returns at once. " + WAIT)


def research_first(ctx: ToolContext, doing: str) -> None:
    """Refuse ``doing`` (to the agent) while the chat waits for its research (``research_hold``)."""
    if why := research_hold(ctx.project, getattr(ctx, "session_id", None), doing):
        raise ToolError(why)


def plan_needs_recipe(steps: list[dict[str, Any]] | None) -> bool:
    from opentrain.kernel.review import trains

    return any(isinstance(s, dict) and not s.get("skipped")
               and (trains(s) if s.get("kind") == "command" else s.get("kind") not in NEEDS_NO_RECIPE)
               for s in steps or [])


async def recipe_skip(ctx: ToolContext, quote: str = "") -> Any:
    """The person said to go without research: ``quote`` is what they typed in this chat, or the whole option they
    picked on a question card, and what they meant by it is read from the chat (``research_skip.decided``). A design
    still running is stopped. Plans and training then run without a recipe, and say so. In autonomous mode nobody
    answers: once a design has ended without a recipe, the agent may decide it (no quote)."""
    from opentrain.kernel import autonomy
    from opentrain.kernel.plan import root_session
    from opentrain.kernel.questions import answers
    from opentrain.kernel.tools import research_skip
    from opentrain.kernel.tools.recipe_design import _words, person_messages, quoted

    sid = ctx.session_id
    if has_recipe(ctx.project, sid):
        return {"note": "A recipe is filed for this chat: there is no research to go without."}
    chat = root_session(ctx.project, sid)
    alone = (not quote and autonomy.is_on(ctx.project, sid) and bool(design_jobs(ctx.project, sid))
             and not design_running(ctx.project, sid))
    picked = [o for a in answers(ctx.project, chat) for o in a.get("options") or []]
    if not alone and not (_words(quote) and (_words(quote) in map(_words, picked) or quoted(person_messages(ctx, chat), quote))):
        raise ToolError("quote is not the person's words in this chat, word for word, nor an option they picked: only "
                        "they can say to go without OpenTrain's research. Ask them, or start `recipe design`")
    kept = {"autonomous": True} if alone else await research_skip.decided(ctx, chat, quote)
    if running := design_running(ctx.project, sid):
        await asyncio.to_thread(_jobs(ctx).cancel, running["id"], by="the person (go without research)", quiet=True)
    from opentrain.kernel.store import lock_for

    with lock_for(chat):
        ctx.project.store.update("session", chat, {"metadata": {"research_skipped": {**kept, "at": time.time()}}})
    return {"skipped": True, **({} if alone else {"quote": kept["quote"]}),
            "note": "Plans and training now run without a recipe, "
                    + ("as you decided after the research failed. " if alone else "as the person decided. ") + "Say on the plan and in your "
                    "reply that nothing was researched, and what you base each choice on."}


def has_recipe(project: Any, session_id: str) -> bool:
    """The chat (a subagent counts as its parent) has a recipe filed by `recipe design`."""
    from opentrain.kernel.plan import root_session
    from opentrain.recipes.recipe import get

    try:
        chat = root_session(project, session_id)
        meta = (project.session(chat) or {}).get("metadata") or {}
    except KeyError:
        return False
    return bool(meta.get("recipe_design") or ((get(project, chat).get("training") or {}).get("design")))


def tf_run_id(ctx: ToolContext) -> str | None:
    """This chat's run (a subagent shares its parent's)."""
    from opentrain.kernel.spend import chat_run_id

    return chat_run_id(ctx.project, ctx.session_id)


def _plan_step(ctx: ToolContext, kind: str, smoke: bool = False, about: str | None = None,
               spend: str | None = None, usd: float | None = None, command: str | None = None,
               cwd: Any = None, inputs: Any = None) -> str:
    """The approved plan step this paid or long job is for; refuses (to the agent, never a prompt) when the
    plan is missing, not approved, or the person dropped that step. A rung of a recipe ladder is covered by the
    ladder's own step (""). ``spend``: a job run from a worker thread asks for its spend here (``usd``, when it
    is known up front), checked against the step (``plan.covers``). A step that trains on the data or builds it
    starts its data review here when one is due (``review.on_step``: it waited for data, or the data changed since),
    with the files ``command`` names, read from ``cwd``, or ``inputs``: exactly what the step learns from
    (``rl_inputs``). When that starts a review, a step that trains is held back once so its verdict can come first
    (``review.Held``): the same call made again goes ahead, whatever the verdict."""
    from opentrain.kernel.plan import PlanError, require

    if getattr(ctx, "under_ladder", False):
        return ""

    from opentrain.kernel import worklist

    ref = getattr(ctx, "for_item", None)
    prefer = worklist.step_for(ctx.project, ctx.session_id, ref)
    try:
        step = require(ctx.project, ctx.session_id, kind, smoke=smoke, about=about, prefer=prefer,
                       named=bool(ref) and prefer == ref)
    except PlanError as exc:
        raise ToolError(str(exc)) from None
    from opentrain.kernel.tools.command import _trains

    if _trains(ctx, step) if kind == "command" else kind not in NEEDS_NO_RECIPE:  # a plan approved before its research (an older chat) waits for it too
        research_first(ctx, f"this {kind} run")
    from opentrain.kernel import review

    try:  # never waits, and raises only to hold a training step back once
        review.on_step(ctx.project, ctx.session_id, step, command, cwd, inputs=inputs, may_hold=not smoke)
    except review.Held as exc:
        raise ToolError(str(exc)) from None
    ctx.plan_step = step  # the asks that follow (spend, upload to the trainer) are this approved step's
    if spend is not None:
        from opentrain.kernel.tools.data import _ask_now

        _ask_now(ctx, "spend", [spend], {"usd": usd})
    return step


def _metered(job: JobContext, tf: Any, served: bool) -> Any:
    """While a job keeps a model served on Modal, its cost updates every 20 s (GPU time at list price, an
    estimate); the job also records which server it used, so the server's real bill can replace it."""
    if not served or tf.trainer != "modal":
        return lambda: None
    from opentrain.recipes.backends.modal_backend import app_name, rate, serve_gpu, used_by

    gpus = serve_gpu(tf.base_model, tf.serve_gpus)
    used_by(tf.base_model, str(job.jobs.project.state))  # a stop elsewhere can say this project uses it
    job.note(serving_app=app_name(tf.base_model), billing="modal", gpu=gpus,
             model=tf.base_model, usd_per_hour=round(rate(gpus) * 3600, 2))
    return job.meter(rate(gpus))


def _plan_link(ctx: ToolContext, step: str | None, job: dict[str, Any], hint: str = "") -> None:
    """The job joins the plan step it runs under (if any) and a work item: the one the call named (``item``), or
    the one item that step runs under, else none. Its title, settings or command never bind it."""
    from opentrain.kernel.plan import link

    if step:
        link(ctx.project, ctx.session_id, step, job["id"])
    from opentrain.kernel import worklist

    try:
        said = " ".join(str(x) for x in (job.get("title"), job.get("settings"), hint) if x)
        worklist.job_started(ctx.project, ctx.session_id, getattr(ctx, "for_item", None), job["id"], step or "",
                             hint=said)
    except Exception as exc:  # noqa: BLE001 - a record beside the job: never a reason the launch fails
        logging.getLogger("opentrain").warning("work item binding failed: %s", exc)


def plan_set(ctx: ToolContext, recipe: str, steps: list[dict[str, Any]], goal: str = "", change: str = "",
             brief: dict[str, Any] | None = None, assumes: list[str] | None = None, differs_why: str = "") -> Any:
    from opentrain.kernel import autonomy
    from opentrain.kernel.plan import PlanError, set_plan
    from opentrain.kernel.tools.command import built_in_steps
    from opentrain.kernel.tools.data import plan_differs

    steps, built_in = built_in_steps(ctx, steps)
    if plan_needs_recipe(steps):
        research_first(ctx, "a plan that trains")
    try:
        differs = plan_differs(ctx, steps)
    except Exception as e:  # noqa: BLE001 - a record beside the plan: never a reason it cannot be set
        logging.getLogger("opentrain").warning("plan design comparison failed: %s", e)
        differs = []
    try:
        out = set_plan(ctx.project, ctx.session_id, recipe, steps, goal=goal, change=change, brief=brief,
                       assumes=assumes, differs=differs, differs_why=differs_why)
    except PlanError as exc:
        raise ToolError(str(exc)) from None
    held = autonomy.held(ctx.project, ctx.session_id)
    by = autonomy.approver(ctx.project, ctx.session_id)
    if held:
        out = {**out, "note": autonomy.HELD_PLAN}
    elif by and autonomy.approve_plan(ctx.project, ctx.session_id, by=by):
        from opentrain.kernel.plan import show

        out = {**(show(ctx.project, ctx.session_id) or out),
               "note": f"This plan was approved automatically ({by}). Do not wait for the person; run its first "
                       "step now and carry on to the end."}
    from opentrain.kernel import review

    # a training step: a separate look at its data, never a wait (of a held plan, when the step starts: ``on_step``)
    said = None if held else review.on_plan(ctx.project, ctx.session_id)
    if said and isinstance(out, dict):
        from opentrain.kernel.plan import show

        out = {**(show(ctx.project, ctx.session_id) or out), **{k: out[k] for k in ("note", "ignored", "names") if k in out},
               "data_review": said}
    if built_in and isinstance(out, dict):
        out = {**out, "built_in_trainer": built_in}
    elif any(isinstance(s, dict) and s.get("kind") == "command" and not s.get("skipped")
           and float(s.get("estimate_usd") or 0) > 0 for s in steps or []):
        from opentrain.kernel.tools.command import builtin_note

        if isinstance(out, dict) and (builtin := builtin_note(ctx)):
            out = {**out, "built_in_trainer": builtin}
    if isinstance(out, dict) and (no_recipe := recipe_state(ctx)):
        out = {**out, "recipe": no_recipe}
    return {**out, **_request(ctx)}


def _request(ctx: ToolContext) -> dict[str, Any]:
    """What the person asked for, beside the plan that is to meet it. ``plan_show`` puts it first and its result may be
    longer by as much (``max_output``: two thirds of it is the head), so nothing else of the plan is cut for it."""
    from opentrain.kernel.requirements import beside_work

    lines = beside_work(ctx.project, ctx.session_id)
    return {"request": lines} if lines else {}


def plan_approve(ctx: ToolContext, quote: str, skip: list[str] | None = None) -> Any:
    from opentrain.kernel.plan import PlanError, approve_from_reply

    try:
        out = approve_from_reply(ctx.project, ctx.session_id, quote, skip)
    except PlanError as exc:
        raise ToolError(str(exc)) from None
    return {**out, "note": "Approved in the person's words. Run its first step now and carry on to the end."}


async def plan_limit(ctx: ToolContext, usd: float | None = None, quote: str = "") -> Any:
    """The most this chat may spend. Setting or lowering it is always allowed: it only restricts. Raising or
    removing it asks the person, on a card only they answer (autonomous mode does not)."""
    import math

    from opentrain.kernel.spend import chat_summary, limit, set_limit

    if usd is not None and (not math.isfinite(float(usd)) or float(usd) < 0):
        raise ToolError("usd: a limit in dollars, 0 or more; leave it out to remove the limit")
    run_id = _server(ctx).run.run_id
    state = ctx.project.state
    cur = limit(state, run_id)
    spent = chat_summary(ctx.project, ctx.session_id)["total_usd"]
    if cur is None and usd is None:
        return {"limit_usd": None, "spent_usd": spent, "note": "No limit set."}
    if not (usd is not None and (cur is None or float(usd) <= cur)):
        perms = ctx.project.services.get("permissions")
        what = (f"raise this chat's spend limit from ${cur:.2f} to ${float(usd):.2f}" if usd is not None else
                f"remove this chat's ${cur:.2f} spend limit")
        if perms is None:
            raise ToolError(f"Not changed: to {what}, the person says so in the app")
        await perms.person(ctx, "spend", [what], {"usd": usd, "spent_usd": spent, "limit": True,
                                                  "why": quote or what})
    set_limit(state, run_id, None if usd is None else float(usd))
    now = limit(state, run_id)
    return {"limit_usd": now, "spent_usd": spent,
            "note": (f"This chat's work stops at ${now:.2f}: nothing starts that would pass it, and a run still going stops when "
                     "the chat's work reaches it (training keeps its adapter where its trainer can end at a step). "
                     "Costs are read at list rates while work runs, so the provider's bill may differ a little." if now is not None else
                     "No limit: spend is shown as it goes")}


def plan_show(ctx: ToolContext) -> Any:
    from opentrain.kernel import worklist
    from opentrain.kernel.plan import show

    out = show(ctx.project, ctx.session_id) or {"plan": None, "note": "this chat has no plan yet; set one with plan_set"}
    work = worklist.shown(ctx.project, ctx.session_id)
    return {**_request(ctx), **out, **({"work": work} if work else {})}


def plan_file(ctx: ToolContext, job: str, step: str) -> Any:
    from opentrain.kernel.plan import PlanError, beside, refile, show

    try:
        on = refile(ctx.project, ctx.session_id, job, step)
    except PlanError as exc:
        raise ToolError(str(exc)) from None
    if on["id"] == "none":
        return f"{job} is on no step of the plan."
    now = next(s for s in show(ctx.project, ctx.session_id)["steps"] if s["id"] == on["id"])
    why = beside(ctx.project, ctx.session_id, job)
    return (f"{job} is on step {on['id']} ({on['label']}), which is now {now['state']}."
            + (f" It does not complete the step: {why}." if why else ""))


def work_item(ctx: ToolContext, id: str, status: str, reason: str = "", evidence: list[str] | None = None,
              by: str = "", outcome: str = "", against: str = "", built: str = "") -> Any:
    from opentrain.kernel import plan, worklist

    if not worklist.has(ctx.project, ctx.session_id, id) and plan.has_step(ctx.project, ctx.session_id, id):
        try:
            return {"step": plan.settle(ctx.project, ctx.session_id, id, status, reason)}
        except plan.PlanError as exc:
            raise ToolError(str(exc)) from None
    try:
        item = worklist.update(ctx.project, ctx.session_id, id, status, reason=reason, evidence=evidence, by=by,
                               outcome=outcome, against=against, built=built)
    except worklist.WorkError as exc:
        raise ToolError(str(exc)) from None
    w = worklist.shown(ctx.project, ctx.session_id) or {}
    return {"item": item, "open": w.get("open"), "next_to_try": w.get("next_to_try")}


def work_end(ctx: ToolContext, reason: str, person_asked: bool = False, goal_met: bool = False) -> Any:
    from opentrain.kernel import autonomy, worklist

    try:
        out = worklist.end(ctx.project, ctx.session_id, reason, person_asked=bool(person_asked),
                            goal_met=bool(goal_met))
    except worklist.WorkError as exc:
        raise ToolError(str(exc)) from None
    left = what_is_left(ctx.project, ctx.session_id)
    if autonomy.timed(ctx.project, ctx.session_id):  # it ends when the goal is met; else the person's to end
        runner = ctx.project.services["runner"]
        if runner.unread(ctx.session_id, ctx.part_id):
            runner.person_wrote(ctx.session_id)
            note = autonomy.WROTE_FIRST
        elif person_asked:
            note = autonomy.TIMED_HELD
        else:  # the agent's word decides; what the record says is a fact beside it
            note = autonomy.GOAL_MET if goal_met else autonomy.TIMED_END
            target = autonomy.target_check(ctx.project, ctx.session_id)
            if target and not target["met"]:
                note += " " + autonomy.rule_unmet(ctx.project, ctx.session_id)
            elif target and not goal_met:
                note += " " + autonomy.TARGET_MET.format(rule=target["rule"])
        return {"recorded": out, **({"left": left} if left else {}), "note": note}
    return {"ended": out, **({"left": left} if left else {}),
            "note": "Recorded. No more wake-ups for this run unless new work starts."
                    + (" `left` is what the run leaves behind, as facts: whether any of it is worth running is "
                       "your call, and new work resumes the run." if left else "")}


def what_is_left(project: Any, sid: str) -> dict[str, Any]:
    """What a run that ends now leaves behind: the work items research proposed that have no outcome yet (the ship
    step aside), and the money still there (no clock: a timed run gets no countdown). Facts for the agent's own
    call; never a refusal."""
    from opentrain.kernel import autonomy, worklist

    out: dict[str, Any] = {}
    try:
        untried = [f"{i['id']} {i['title']}: {i['status']}" for i in worklist.open_items(project, sid)
                   if i.get("kind") != "final"]
    except Exception:  # noqa: BLE001 - no work list: nothing to list
        untried = []
    if untried:
        out["not_tried"] = untried
    try:
        out["spend"] = autonomy.room_text(worklist.room(project, sid))
    except Exception:  # noqa: BLE001 - no ledger: nothing known
        pass
    return out


def _refuse(fn):
    """Turn the enforcement server's refusals into ToolErrors the model reads."""
    from opentrain.recipes.service import ToolError as McpToolError

    def wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        except McpToolError as exc:
            raise ToolError(str(exc)) from None
    return wrapped


def after_launch(ctx: ToolContext, job_id: str, what: str, fn: Any, *args: Any, **kw: Any) -> str:
    """Bookkeeping once a paid job is running (credit, plan link, the recipe's record). It never fails the tool:
    an error here would read as "the launch failed" and the agent would launch, and pay, a second time. The
    error goes to the job's log and comes back as a note instead."""
    try:
        fn(*args, **kw)
        return ""
    except Exception as e:  # noqa: BLE001 - the job is running and paid for whatever went wrong here
        line = f"{what} was not recorded ({type(e).__name__}: {e}); the run itself is running"
        logging.getLogger("opentrain").warning("%s: %s", job_id, line)
        try:
            _jobs(ctx).append_log(job_id, line, own=True)
        except Exception:  # noqa: BLE001
            pass
        return f" Note: {line}; launching it again would start a second, billed copy."


def _jobs(ctx: ToolContext):
    return ctx.project.services["jobs"]


def _started(job: dict[str, Any], what: str, ctx: ToolContext | None = None,
             attempts: str | int | None = None) -> ToolResult:
    also = _sft_ready_alongside(ctx) if ctx is not None else ""
    if attempts is None:
        return ToolResult(f"Started run {job['id']} ({what}). It runs on the server; you will get a system reminder "
                          "when it ends." + also,
                          title=what, metadata={"job_id": job["id"]})
    woken = {"first": " and once its first wave of attempts has finished", "none": ""}.get(
        attempts, f" and each time another {attempts} attempts have finished") if isinstance(attempts, (str, int)) else ""
    return ToolResult(f"Started run {job['id']} ({what}). It runs on the server; you will get a system reminder "
                      f"when it ends{woken}. `jobs status` gives its attempts so far (how each ended, minutes, "
                      "tokens) and its model server's own load; `jobs watch` changes what wakes you." + also, title=what, metadata={"job_id": job["id"]})


WAKE_VALUES = ("first", "none")


def wake_setting(value: str | int | None) -> str | int:
    """``wake_on_attempts`` as given: ``first`` (the default), ``none``, or a whole number of attempts."""
    if value is None or value == "":
        return "first"
    if isinstance(value, bool):
        raise ToolError("wake_on_attempts: first, none, or a number of attempts")
    if isinstance(value, (int, float)) or (isinstance(value, str) and value.strip().isdigit()):
        n = int(value)
        if n < 1:
            raise ToolError("wake_on_attempts: a number of attempts must be 1 or more (none: no wake-ups)")
        return n
    v = str(value).strip().lower()
    if v not in WAKE_VALUES:
        raise ToolError(f"wake_on_attempts {value!r}: first, none, or a number of attempts")
    return v


def scope_note(asked: int, cuts: list[tuple[int, str]], what: str) -> str:
    """What OpenTrain left out of what was asked, with the numbers: "Taking 40 of 60 tasks: 20 past limit=40."
    Empty when nothing was left out, so the agent is never told less than was done."""
    cuts = [(n, why) for n, why in cuts if n > 0]
    if not cuts:
        return ""
    kept = asked - sum(n for n, _ in cuts)
    return (f"Taking {max(0, kept)} of {asked} {what}s: " + "; ".join(f"{n} {why}" for n, why in cuts) + ".")


def _also(result: ToolResult, note: str) -> ToolResult:
    if note:
        result.output += " " + note
    return result


def _sft_ready_alongside(ctx: ToolContext) -> str:
    """When the approved plan's first SFT step has not started and no training runs, say so: SFT on imported
    sessions needs no tasks or scores, so it starts now instead of waiting behind mining, proving or scoring."""
    try:
        from opentrain.kernel.plan import show

        plan = show(ctx.project, ctx.session_id)
        if not plan or not plan.get("approved"):
            return ""
        jobs = ctx.project.store.find("job", session_id=ctx.session_id)
        if any(j.get("kind") == "train" for j in jobs):
            return ""  # the first SFT already ran or runs; later training rounds wait for their samples
        step = next((s for s in plan["steps"] if s.get("kind") == "train" and not s.get("skipped")
                     and not s.get("job_id")), None)
        if step is None:
            return ""
        return (f"\n\nAlso ready now, and it does not wait for this run: the plan step \"{step.get('label')}\". SFT "
                "on the person's imported sessions needs no tasks and no score.")
    except Exception:  # noqa: BLE001 - a hint, never a reason to fail the call that started a job
        return ""


# ---------------------------------------------------------------------- status


def server_code() -> dict[str, Any]:
    """Which OpenTrain this server runs: its folder and git commit. Code edited elsewhere, or after the
    server started, is not running until a restart (server_restart)."""
    import subprocess
    import sys
    from pathlib import Path

    import opentrain

    code = Path(opentrain.__file__).resolve().parent
    out: dict[str, Any] = {"code": str(code), "python": sys.executable, "version": opentrain.__version__}
    try:
        git = lambda *a: subprocess.run(["git", "-C", str(code), *a], capture_output=True, text=True,  # noqa: E731
                                        timeout=5).stdout.strip()
        if commit := git("rev-parse", "--short", "HEAD"):
            out["commit"], out["branch"] = commit, git("rev-parse", "--abbrev-ref", "HEAD")
            out["uncommitted_changes"] = bool(git("status", "--porcelain", "--untracked-files=no", "--", "."))
    except (OSError, subprocess.TimeoutExpired):
        pass
    edited = sorted(str(f.relative_to(code)) for f in code.rglob("*.py") if f.stat().st_mtime > _LOADED)
    if edited:  # the files changed on disk after this server loaded them: what runs is the old code
        out["edited_since_start"] = edited[:10]
        out["restart_needed"] = True
    return out


_LOADED = __import__("time").time()  # when the server loaded OpenTrain's code


def status(ctx: ToolContext) -> Any:
    from opentrain.kernel.tools.paths import is_opentrain

    out = {"chat_goal": _chat_goal(ctx), **project_status(ctx.project, ctx.session_id)}
    if is_opentrain(ctx.project):  # the project is OpenTrain's own checkout: which copy of it runs is the project's
        out["server"] = server_code()
    return out


def project_status(project: Any, session_id: str | None = None) -> dict[str, Any]:
    from opentrain.data.tasks import HeldoutStore, Store
    from opentrain.evals.personal import report as personal_report
    from opentrain.evals.registry import Registry
    from opentrain.kernel import trainfile
    from opentrain.kernel.spend import chat_run_id, chat_summary, limit, summary
    from opentrain.serve.serving import live_version

    state, d = project.state, project.directory
    tf_path = trainfile.find(d)
    tf = trainfile.for_chat(project, session_id)
    reg = Registry(state)
    cur = reg.current()
    from opentrain import scope
    from opentrain.data.datasets import Datasets
    from opentrain.kernel.tools.data import summarize

    jobs = [j for j in project.services["jobs"].list(active=True) if scope.ours(j.get("session_id"))]
    return {
        "trainfile": str(tf_path) if tf_path else "none (defaults apply; `status init` writes one)",
        "policy": {"promote": tf.promote, "trainer": tf.trainer,
                   "base_model": tf.base_model if tf.chosen else None, "runtime": tf.runtime, "heldout": tf.heldout_fraction,
                   "eval_cap": tf.eval_cap, "provider": tf.provider,
                   "allowed_models": list(tf.allowed_models) or "any",
                   "serve_gpu": tf.serve_gpu or "not set (the GPUs that hold the model, highest published peak first)",
                   "train_gpu": tf.train_gpu or "not set (the GPUs that hold the run, by published peak until two are measured, then by measured $ x minutes)"},
        **({} if tf.chosen else {"model": "not chosen yet: " + trainfile.NOT_CHOSEN}),
        "spend": {"this_chat": chat_summary(project, session_id),
                  "project": summary(state, None),
                  "covers": "GPU time (training, serving, scoring) and API calls made by runs; running work counts "
                            "at its estimate until it settles.", "limit_usd": limit(state, chat_run_id(project, session_id))},
        "datasets": [summarize(state, n) for n in Datasets(state).mine()],
        "training_readiness": {
            "sft_requires_mined_tasks": False,
            "sft_traces_imported": any((state / "traces" / n).exists() and (state / "traces" / n).stat().st_size
                                       for n in ("sessions.jsonl", "examples.jsonl")),
            "task_sampling_ready": bool(Store(state).ids()),
            "sealed_evaluation_ready": bool(HeldoutStore(state).ids()),
            "note": "Trace SFT and task mining are independent runs; task-based RFT/RL and evaluation need tasks. "
                    "OPD needs prompts and a teacher; it needs tasks only when collecting coding episodes.",
        },
        "coding_tasks": {"training": len(Store(state).ids()), "heldout": len(HeldoutStore(state).ids())},
        "personal_eval": personal_report(state),
        "live": {"version": cur.version if cur else None, "pinned": live_version(state),
                 "base_model": cur.base_model if cur else tf.base_model},
        "versions": [{"version": v.version, "decision": v.decision, "base_model": v.base_model}
                     for v in scope.own_versions(reg.versions())[-5:]],
        "sandbox": _sandbox(),
        **({"recipe_scoreboard": board} if (board := _scoreboard(state)) else {}),
        "jobs_running": [{"id": j["id"], "kind": j["kind"], "title": j["title"], "progress": j.get("progress"),
                          "progress_of": j.get("progress_of"), "detail": j.get("detail")} for j in jobs],
    }


def _scoreboard(state: Path) -> dict[str, Any]:
    """Per dataset or goal: each measured recipe's gain, gain per dollar and regret."""
    from opentrain.recipes.ledger import scoreboard

    try:
        return scoreboard(state)
    except (OSError, ValueError, KeyError):
        return {}


def _sandbox() -> str:
    from opentrain.kernel.sandbox import kind

    return {"seatbelt": "on (macOS sandbox-exec)", "bwrap": "on (bubblewrap)",
            "off": "OFF (OPENTRAIN_SANDBOX=off)", "none": "unavailable on this machine"}[kind()]


def init(ctx: ToolContext, goal: str | None = None, trainer: str | None = None,
         base_model: str | None = None, heldout: str = "30%") -> ToolResult:
    """Only what the person chose is written: the trainer and base model stay each chat's choice
    (``recipe trainer``) unless they named them for the command line."""
    from opentrain.kernel import trainfile

    path = ctx.project.directory / "Trainfile"
    if path.exists():
        raise ToolError("a Trainfile already exists; edit it instead")
    try:  # written in the explained layout; anything the server would not accept is refused
        values = {"heldout": heldout, **{k: v for k, v in (("trainer", trainer), ("base model", base_model)) if v}}
        if goal:  # only a command-line recipe (speed, fix, cost); in the app each chat has its own goal
            values["goal"] = goal
        trainfile.set_values(ctx.project.directory, values)
    except trainfile.TrainfileError as exc:
        raise ToolError(str(exc)) from None
    text = path.read_text()
    ctx.project.store.publish("trainfile.created", {"path": str(path)})
    return ToolResult(f"Wrote {path}:\n\n{text}", title="Trainfile")


def _chat_goal(ctx: ToolContext) -> str | None:
    from opentrain.kernel.plan import root_session

    if not ctx.session_id:
        return None
    try:
        s = ctx.project.session(root_session(ctx.project, ctx.session_id))
    except KeyError:
        return None
    return (s.get("metadata") or {}).get("goal")


def goal_set(ctx: ToolContext, goal: str) -> ToolResult:
    """This chat's goal, in the user's words. Each chat has its own; the Trainfile has none."""
    from opentrain.kernel.plan import root_session

    goal = " ".join(goal.split())
    if not goal:
        raise ToolError("goal is empty: give the chat's goal in the person's words")
    if not ctx.session_id:
        raise ToolError("a goal belongs to a chat; there is no chat here")
    sid = root_session(ctx.project, ctx.session_id)
    meta = dict(ctx.project.session(sid).get("metadata") or {})
    meta["goal"] = goal
    ctx.project.store.update("session", sid, {"metadata": meta})
    return ToolResult(f"This chat's goal: {goal}", title="goal")


PROBLEMS = ("tool", "contract", "credential", "result", "environment")


def problem_report(ctx: ToolContext, kind: str, seen: str, tool: str | None = None,
                   job_id: str | None = None) -> ToolResult:
    """A problem with OpenTrain or its environment, recorded for the people who fix it (``opentrain report``
    lists them), so the agent says what broke instead of reading or patching OpenTrain's code."""
    seen = " ".join(seen.split())
    if kind not in PROBLEMS:
        raise ToolError(f"kind is one of {', '.join(PROBLEMS)}")
    if not seen:
        raise ToolError("say what you saw: the call, what came back, what you expected")
    rec = ctx.project.store.create("problem", {"session_id": ctx.session_id, "kind": kind, "seen": seen[:2000],
                                               "tool": tool, "job_id": job_id, "time": {"created": time.time()}})
    return ToolResult(f"Recorded {rec['id']} for the people who maintain OpenTrain. Carry on with what you can: "
                      "work around it with the verbs you have, or tell the person the one thing only they can do.",
                      title=f"report: {kind}")


def trainer_set(ctx: ToolContext, trainer: str | None = None, base_model: str | None = None,
                serve_gpu: str | None = None, train_gpu: str | None = None, by: str | None = None,
                said: str | None = None) -> ToolResult:
    """This chat's trainer, base model and GPUs. The project's Trainfile (its defaults for new chats, its allowed
    models and gate) is the person's and does not change. ``said``: the person's own words choosing this model,
    checked against their messages; only such a pick is fixed (``by="person"``). Any other pick (the agent's, a
    recipe's: ``by``) is one the next recipe may replace."""
    from opentrain.kernel import trainfile
    from opentrain.recipes.backends import BACKENDS, get_backend

    if not trainer and not base_model and serve_gpu is None and train_gpu is None:
        raise ToolError("give trainer, base_model, serve_gpu, train_gpu or several")
    tf = trainfile.for_chat(ctx.project, ctx.session_id)
    pick = dict(trainfile.chat_choice(ctx.project, ctx.session_id))
    s = ctx.project.session(ctx.session_id)
    was_by = ((ctx.project.session(s.get("parent_id") or s["id"]) or {}).get("metadata") or {}).get("model", {}).get("by")
    if was_by and not base_model:  # only the trainer or GPUs change: who chose the model does not
        pick["by"] = was_by
    told = []
    if trainer:
        if trainer not in BACKENDS or trainer == "fake":
            raise ToolError(f"no trainer {trainer!r}; known: {', '.join(b for b in BACKENDS if b != 'fake')}")
        pick["trainer"] = trainer
        ok, why = get_backend(trainer, ctx.project.state).available()
        told.append(f"trainer {trainer}" + ("" if ok else f" (not ready here: {why})"))
    if base_model:
        base_model = " ".join(base_model.split())
        if not tf.allows(base_model):
            raise ToolError(f"{base_model!r} is not an allowed model in this project; allowed: "
                            f"{', '.join(tf.allowed_models)}. Only the person can widen the list, in Settings.")
        if said and said.strip():
            from opentrain.kernel.tools.recipe_design import person_messages, quoted

            if not quoted(person_messages(ctx, s.get("parent_id") or s["id"]), said):
                raise ToolError("said is not in any message the person wrote: quote their own words choosing the "
                                "model, or leave said out (then the pick is yours, and the recipe may replace it)")
            by = "person"
        facts = _resolve_model(base_model, trainer or tf.trainer)
        pick["base_model"] = base_model
        pick["by"] = by or "agent"
        told.append(f"base model {base_model}{f' ({facts})' if facts else ''}")
    for key, value in (("serve_gpu", serve_gpu), ("train_gpu", train_gpu)):
        if value is None:
            continue
        v = " ".join(value.split())
        if v.lower() in trainfile.AUTO_GPU or not v:
            pick[key] = "auto"
            told.append(f"{key.replace('_', ' ')} not set: " + ("the GPUs that hold the model, highest published peak first" if key == "serve_gpu"
                                                                else "the GPUs that hold the run, by published peak until two are measured, then by measured $ x minutes"))
            continue
        try:
            trainfile.gpu_list(v)
        except trainfile.TrainfileError as exc:
            raise ToolError(str(exc).replace("serve gpu", key.replace("_", " "))) from None
        pick[key] = v
        if key == "train_gpu":
            told.append(f"train gpu {v}")
    s = ctx.project.session(ctx.session_id)
    root = s.get("parent_id") or s["id"]
    ctx.project.store.update("session", root, {"metadata": {"model": pick}})
    if serve_gpu is not None:
        told.append(_serve_gpu_moved(ctx))
    note = ""
    if trainer or base_model:  # whether the pair trains here, and where else the model does
        from opentrain.recipes.support import support

        try:
            sup = support(pick.get("base_model") or tf.base_model, pick.get("trainer") or tf.trainer)
            note = "" if sup.status == "ready" else " " + sup.said()
        except Exception:  # noqa: BLE001 - a note, never a reason the pick fails
            note = ""
        from opentrain.recipes.models import turn_end_fact

        if fact := turn_end_fact(pick.get("base_model") or tf.base_model or "", pick.get("trainer") or tf.trainer):
            note += " " + fact
    return ToolResult("This chat now uses " + " and ".join(told) + " (the project default is unchanged). "
                      "dataset_recipe shows the new cost." + note, title="trainer")


def model_search(ctx: ToolContext, query: str = "", trainer: str | None = None, limit: int = 15,
                 sort: str = "downloads", author: str = "", max_b: float | None = None,
                 finetunes: bool = False, kind: str = "language") -> Any:
    """Any base model on the Hugging Face Hub, each with its size and how it trains on this chat's trainer (as it
    is, a smoke run first, or the route: another trainer, a framework). Originals only unless ``finetunes``."""
    from opentrain.kernel import trainfile
    from opentrain.kernel.tools.research import leaves
    from opentrain.recipes import models
    from opentrain.recipes.support import support

    if kind not in models.KINDS:
        raise ToolError(f"kind is one of {', '.join(models.KINDS)}")
    if why := leaves(ctx, [x for x in (query, author) if x]):
        raise ToolError(why)
    trainer = trainer or trainfile.for_chat(ctx.project, ctx.session_id).trainer
    failed: list[str] = []
    try:
        found = models.search(query, limit=limit if max_b is None else min(50, limit * 3), sort=sort, author=author,
                              originals=not finetunes, failed=failed, kind=kind)
        words = sorted({w for w in query.split() if len(w) > 2}, key=len, reverse=True)
        for w in words[:3] if not found and len(words) > 1 else []:  # an id rarely holds a phrase: its longest words
            found = models.search(w, limit=limit if max_b is None else min(50, limit * 3), sort=sort,
                                  author=author, originals=not finetunes, failed=failed, kind=kind)
            if found:
                break
    except OSError as exc:
        raise ToolError(f"The Hugging Face Hub did not answer ({exc}); any model id still works with "
                        "`recipe trainer base_model=<id>`, which reads it from the Hub when it answers.") from None
    cards: list[dict[str, Any]] = []
    if query.strip() and not author.strip():
        try:
            cards = models.search_cards(query, limit=min(limit, 10))
        except OSError as exc:
            failed.append(f"the Hub's card search ({exc})")
    if max_b is not None:
        found = [m for m in found if m["params_b"] is None or m["params_b"] <= max_b]
    out = []
    for m in found[:limit]:
        row = {**{k: v for k, v in m.items() if v not in (None, "")}, "url": f"{models.HF}/{m['id']}"}
        if not m.get("pipeline") or m.get("pipeline") in models.SEARCH_TASKS:
            sup = support(m["id"], trainer, look=False, size_b=m["params_b"])
            row |= {"trains": sup.status, **({"how": sup.said()} if sup.status != "ready" else {})}
        else:  # a reranker, encoder, speech or vision model: not a language model the built-in loops train
            row["trains"] = "custom"
        out.append(row)
    res = {"trainer": trainer, "models": out,
           "note": ("Originals only: models built by their org on its own repo or built on by it, then those whose "
                    "lineage nothing records. finetunes=true adds community fine-tunes, mirrors, quantized copies and "
                    "merges, for when the evidence favours one. " if not finetunes
                    else "") + "Any of these, or any other Hugging Face id: `recipe trainer base_model=<id>` picks "
                               "it for this chat."}
    if kind != "language":
        res["note"] += (f" kind={kind}: models whose trains is custom train through a custom recipe (method custom, "
                        "with its own script), not the built-in loops.")
    if cards:
        listed = {m["id"] for m in out}
        res["by_card"] = [c for c in cards if c["id"] not in listed]
        res["note"] += (" by_card: models whose card text matches the query (the list above matches words in repo "
                        "ids): often a fine-tune built for this very task; its base_model is what it was built on.")
    if any(m.get("kind") == "unknown" for m in out):
        res["note"] += (" kind: unknown is a repo whose lineage neither the Hub's tags nor its weights settle: a "
                        "re-saved copy and a release its org builds nothing on look alike there.")
    if any(m.get("kind") == "mirror" for m in out):
        res["note"] += " kind: mirror holds the very weights of `of`, uploaded earlier: prefer `of`."
    if failed:
        res["note"] += (" Not searched: " + "; ".join(failed) + ", so models listed only there are missing.")
    from opentrain.kernel.tools.research import note_links

    note_links(ctx, res)  # a model found here is one a recipe may cite
    return res


def _serve_gpu_moved(ctx: ToolContext) -> str:
    """After this chat picked its serving GPU: move a deployed Modal server onto it now (a rolling redeploy: same
    URL, the containers restart). A RunPod pod moves on its next request; a stopped server stays stopped."""
    from opentrain.kernel import trainfile
    from opentrain.recipes.backends import modal_backend as mb

    tf = trainfile.for_chat(ctx.project, ctx.session_id)
    if not tf.base_model:  # no model yet, so no server of it to move
        return f"serve gpu {' or '.join(tf.serve_gpus or ['not set'])}"
    gpus = mb.serve_gpu(tf.base_model, tf.serve_gpus)
    said = f"serve gpu {' or '.join(gpus)}" + ("" if tf.serve_gpus else " (not set: the GPUs that hold it, highest published peak first)")
    if tf.trainer != "modal":
        return said + f" (the {tf.trainer} server moves onto it on its next request)"
    try:
        cur = mb._deployments().get(tf.base_model) or {}
    except Exception:  # noqa: BLE001 - no Modal account here: nothing deployed to move
        cur = {}
    if not cur.get("url") or cur.get("stopped") or cur.get("gpu") == gpus:
        return said
    try:
        mb.endpoint(tf.base_model, gpu=gpus)
    except RuntimeError as exc:
        return said + f" (the deployed server was not moved: {exc}; the next scoring request moves it)"
    return said + f" (the deployed {tf.base_model} server moved from {' or '.join(cur['gpu'])}: it restarts)"
def _resolve_model(model: str, trainer: str) -> str | None:
    """What the Hub says about a base model a self-hosted trainer will download, or a refusal when it has no such
    model. Models in the catalog and hosted trainers' own ids are not looked up; an unreachable Hub is said, not
    refused."""
    from opentrain.recipes.models import ModelNotFound, get, resolve, serving_note

    if get(model.split(":")[0]) or trainer not in ("modal", "runpod", "local"):
        return None
    try:
        m = resolve(model)
    except ModelNotFound as exc:
        raise ToolError(str(exc)) from None
    except OSError as exc:
        return f"not checked: could not reach Hugging Face ({exc}); its size is read from the name"
    bits = [m.get("architecture") or m.get("model_type") or "unknown architecture",
            f"{m['params_b']:g}B" if m.get("params_b") else "size unknown",
            "vision and text" if m.get("vision") else "text",
            f"context {m['context']}" if m.get("context") else None,
            ("chat template" + (", thinks" if m.get("thinking") else "")) if m.get("chat_template")
            else "no chat template: it is a base model, not an instruct one" if m.get("chat_template") is False
            else None,
            "gated: /connect huggingface and accept its terms" if m.get("gated") else None,
            serving_note(model), _serve_fit_note(model)]
    return ", ".join(b for b in bits if b)


def _serve_fit_note(model: str) -> str:
    """What serving the model takes and where it fits (``modal_backend.serve_fit``), or why nothing does."""
    from opentrain.recipes.backends import modal_backend

    try:
        return modal_backend.serve_fit(model)["note"]
    except modal_backend.ModalError as exc:
        return str(exc)


def backends(ctx: ToolContext) -> Any:
    """Each trainer: whether it can run here, what its loop runs (methods, the recipe settings it applies
    per method, agent traces), and whether the model catalog lists the Trainfile's base model for it."""
    from opentrain.kernel import trainfile
    from opentrain.recipes.backends import list_backends
    from opentrain.recipes.frameworks import NATIVE, capabilities, everywhere
    from opentrain.recipes.models import get as model

    try:  # read the Trainfile directly: listing trainers must not open a run
        base = trainfile.for_chat(ctx.project, ctx.session_id).base_model
    except Exception:  # noqa: BLE001 - no Trainfile yet: list the trainers without the model column
        base = None
    m = model(base) if base else None
    out = []
    for n, ok, why in list_backends(ctx.project.state):
        cap = capabilities(NATIVE[n], n) if n in NATIVE else None
        row: dict[str, Any] = {"name": n, "available": ok, "detail": why}
        if cap:
            row["runs"] = _marked(cap.public())
        others = [_marked(c.public()) for c in everywhere() if c.trainer == n and c.framework != NATIVE.get(n)]
        if others:  # other loops that run on this trainer: name one in settings as {"framework": ...}
            row["also_runs"] = others
        if m:
            row["trains_base_model"] = n in m.trainers
        if d := _default_loop(n):
            row["default_framework"] = d
        if n == "local" and ok and not d:  # this machine: Unsloth where its package trains, else why not
            from opentrain.recipes.backends.local import unsloth_here

            try:
                use, said = unsloth_here()
                row["default_framework"] = {"name": "unsloth" if use else "own", "why": said}
            except ImportError:
                pass
        out.append(row)
    return out


def _default_loop(trainer: str) -> dict[str, Any] | None:
    """What a job on ``trainer`` that names no framework trains with, and what happens when that fails."""
    from opentrain.recipes.frameworks import DEFAULT, NATIVE, capabilities

    pick = DEFAULT.get(trainer)
    cap = capabilities(pick, trainer) if pick else None
    if not cap:
        return None
    return {"name": pick, "methods": list(cap.methods),
            "when": f"a run names no framework and {pick} runs its method and recipe settings on {trainer}; "
                    f"else {NATIVE.get(trainer, 'own')}'s loop. A run or recipe naming a framework always wins",
            "fallback": f"if {pick} fails before its first training step (install, import, load, compile), the run "
                        "runs once more on OpenTrain's own loop and says so"}


def _marked(cap: dict[str, Any]) -> dict[str, Any]:
    """A framework with the runs it has measured on this machine (``measured.json``): what is known, from records,
    never a fixed list of which ones are trusted."""
    from opentrain.recipes import measured
    from opentrain.recipes.frameworks import NATIVE

    fw = cap.get("framework") or ""
    native = fw == NATIVE.get(str(cap.get("trainer") or ""), "")
    n = sum(1 for r in measured.load() if ((r.get("shape") or {}).get("framework") or "") in ((fw, "") if native
                                                                                                else (fw,)))
    from opentrain.recipes.frameworks import DEFAULT

    return {**cap, "measured_runs": n, **({"default": True} if DEFAULT.get(str(cap.get("trainer") or "")) == fw
                                          else {})}


def record_query(ctx: ToolContext, run_id: str | None = None, last: int = 5) -> Any:
    return _refuse(_server(ctx).t_record_query)(run_id, last)


# ---------------------------------------------------------------------- data


def tasks_mine(ctx: ToolContext, include_repairable: bool = False) -> ToolResult:
    srv = _server(ctx)

    def work(job: JobContext) -> Any:
        return _refuse(srv.t_tasks_mine)(include_repairable, say=job.log, progress=job.progress)

    def summary(r: Any) -> str:
        top = lambda d: ", ".join(f"{v} {k}" for k, v in list((d or {}).items())[:3]) or "none"  # noqa: E731
        st = r["store"]
        return (f"This run: {r['new_tasks']} new tasks ({r['new_sealed']} sealed) from {r['sessions']} sessions; "
                f"{r['rejected']} rejected ({top(r['rejected_reasons'])}); {r['skipped']} sessions skipped "
                f"({top(r['skipped_reasons'])}). Store: {st['training']} training ({top(st['by_source']['training'])}), "
                f"{st['sealed']} sealed ({top(st['by_source']['sealed'])}). {r['personal_eval']['verdict']}")

    return _started(_jobs(ctx).start_local(ctx.session_id, "mine", "mine sessions into tasks", work,
                                           run_id=srv.run.run_id, summarize=summary), "mining tasks", ctx)


def tasks_list(ctx: ToolContext, family: str | None = None) -> Any:
    return _refuse(_server(ctx).t_tasks_list)(family)


def task_show(ctx: ToolContext, task_id: str) -> Any:
    from opentrain.data.tasks import HeldoutStore, Store

    if task_id in HeldoutStore(ctx.project.state):
        raise ToolError(f"{task_id} is held out; only the evaluator reads it")
    store = Store(ctx.project.state)
    if task_id not in store:
        raise ToolError(f"no training task {task_id}")
    t = store.get(task_id)
    c = store.controls(task_id)
    return {"task_id": t.task_id, "family": t.family, "repo": t.repo, "base_commit": t.base_commit,
            "test_command": t.test_command, "test_files": list(t.test_files), "created_at": t.created_at,
            "instruction": t.instruction[:6000], "controls": c.detail if c else None,
            "folder": str(store.folder(task_id))}


def task_add(ctx: ToolContext, folder: str) -> Any:
    from opentrain.data.certify import run_controls
    from opentrain.data.tasks import Store, TaskRejected, read_task

    p = Path(folder).expanduser()
    p = p if p.is_absolute() else ctx.project.directory / p
    try:
        task = read_task(p)
    except (OSError, KeyError, ValueError) as exc:  # missing files or a bad task.toml
        raise ToolError(f"not a task folder ({exc}); it needs task.toml, instruction.md, tests/, solution/") from None
    patch_file = p / "solution" / "solution.patch"
    controls, _ = run_controls(task, patch_file.read_text() if patch_file.exists() else None)
    try:
        Store(ctx.project.state).add(p, controls)
    except TaskRejected as exc:
        raise ToolError(f"rejected: {exc}") from None
    return {"added": task.task_id, "controls": controls.detail}


def tasks_lint(ctx: ToolContext) -> ToolResult:
    """A job, never a wait inside the turn: it re-runs every stored task's tests one by one on this machine
    (tens of minutes for a hundred tasks), and the person's questions must not queue behind it."""
    from opentrain.data.certify import lint

    def work(job: JobContext) -> Any:
        job.progress(None, "re-running every stored task's controls on this machine")
        r = lint(ctx.project.state)
        return {"checked": r.get("checked"), "broken": [{"task_id": b["task_id"], "reason": b.get("reason")}
                                                       for b in r.get("broken", [])]}

    def summary(r: Any) -> str:
        broken = r.get("broken") or []
        names = "; ".join(f"{b['task_id']}: {b['reason']}" for b in broken[:6])
        return (f"{len(broken)} of {r.get('checked')} stored tasks fail their controls on this machine"
                + (f": {names}" if names else "") + ". This checks on this machine, not in containers: "
                "tasks_prove checks training tasks in Docker; scoring checks sealed ones there.")

    job = _jobs(ctx).start_local(ctx.session_id, "lint", "re-check stored tasks", work, summarize=summary)
    return _started(job, "re-checking stored tasks")


def tasks_pick(ctx: ToolContext, n: int, dry_run: bool = False, levels: str = "") -> Any:
    """Seal the eval, after the training data is built (opentrain.data.eval_pick). ``levels`` ("1,2"): from
    generated bugs and small commits undone at HEAD; empty: mined tasks at the tier mix."""
    from opentrain.data.eval_pick import pick, pick_levels

    lv = _levels(levels) if levels else ()
    n = int(n)
    if not 1 <= n <= 200:
        raise ToolError("n is how many tasks to seal, 1 to 200")
    if lv:
        return pick_levels(ctx.project.state, n, lv, bool(dry_run))
    return pick(ctx.project.state, n, bool(dry_run))


def _levels(text: str) -> tuple[int, ...]:
    try:
        out = tuple(sorted({int(x) for x in str(text).replace(" ", "").split(",") if x}))
    except ValueError:
        out = ()
    if not out or any(x not in (1, 2, 3) for x in out):
        raise ToolError(f"levels must be a list like \"1,2\" of 1 (generated bugs), 2 (small commits undone at "
                        f"HEAD) or 3 (mined commits); got {text!r}")
    return out


def tasks_import(ctx: ToolContext, dataset: str, match: str | None = None, limit: int = 50, where: str = "auto",
                 preview: bool = False, names: list[str] | None = None, source: str = "auto",
                 mapping: dict[str, Any] | None = None, config: str | None = None, split: str | None = None,
                 rows: int = 300, rows_where: str | None = None, file: str | None = None) -> ToolResult | Any:
    """Public coding task environments as training tasks: ``data/hub.py``. ``source``: a Harbor registry dataset
    or a local folder of Harbor tasks, or any Hugging Face dataset of rows (``mapping`` says which columns give
    each part of a task; the SWE-bench column names are read without one). ``preview`` lists what fits without
    proving anything; otherwise each picked task is proved in a container and only proved ones are stored
    (training only, never sealed)."""
    import shutil

    from opentrain.data import hub
    from opentrain.data.datasets import DatasetError
    from opentrain.data.tasks import Controls, Store, TaskRejected
    from opentrain.evals import harbor

    state = ctx.project.state
    root = state / "tmp" / "hub" / hub.task_id(dataset, "x").removesuffix("--x")
    from opentrain.data import sources

    local = Path(dataset).expanduser()
    if source == "auto":
        source = "folder" if local.is_dir() else "rows" if sources.is_remote(dataset) or local.exists() else \
            "huggingface" if mapping or rows_where or config or split else "harbor"
    if source == "kaggle":
        source, dataset = "rows", "kaggle:" + dataset.removeprefix("kaggle:")
    if source not in ("harbor", "folder", "huggingface", "rows"):
        raise ToolError("source is harbor (the Harbor registry), folder (Harbor tasks on this machine), huggingface, "
                        "kaggle, or rows (a table of task rows here, at a URL, or in s3:// / gs://)")
    unconverted: list[dict[str, str]] = []
    used: dict[str, Any] | None = None
    try:
        n = max(1, min(int(rows), 2000))
        if source in ("huggingface", "rows"):
            got = hub.hf_rows(dataset, config=config, split=split, limit=n, where=rows_where) \
                if source == "huggingface" else sources.read(dataset, state / "tmp" / "sources", file=file, limit=n)[0]
            shutil.rmtree(root, ignore_errors=True)
            folders, unconverted, used = hub.rows_to_folders(got, mapping, root, dataset)
        else:
            folders = hub.task_folders(hub.download(dataset, root))
    except (hub.HubError, DatasetError, OSError) as exc:
        raise ToolError(str(exc)) from None
    if not folders:
        raise ToolError(f"no row of {dataset} became a task: " + "; ".join(f"{b['row']}: {b['why']}" for b in unconverted[:3]))
    infos = {f: hub.describe(f) for f in folders}
    fit = [f for f in folders if hub.matches(infos[f], match) and (not names or f.name in names)]
    if preview:
        from collections import Counter

        repos = Counter(str(infos[f]["metadata"].get("repository") or f.name.split(".")[0]) for f in fit)
        kinds = Counter(str(infos[f]["metadata"].get("category") or "?") for f in fit)
        canary = sum(1 for f in fit if "SHOULD NEVER APPEAR IN TRAINING" in
                     " ".join(p.read_text(errors="replace")[:400] for p in (f / "solution").glob("*") if p.is_file()))
        extra = {**({"mapping": used, "rows_read": len(folders) + len(unconverted)} if used else {}),
                 **({"did_not_convert": len(unconverted), "why": unconverted[:3]} if unconverted else {}),
                 **({"benchmark_canary": f"{canary} carry a 'never in training' canary: they are a benchmark's"}
                    if canary else {})}
        return {**extra, "dataset": dataset, "source": source, "tasks": len(folders), "matching": len(fit),
                "repos": dict(repos.most_common(12)),
                "kinds": dict(kinds.most_common(8)),
                "provable": sum(1 for f in fit if infos[f]["has_solution"] and infos[f]["has_tests"]),
                "examples": [{**{k: infos[f][k] for k in ("name", "first_line", "image")},
                              **({"test_command": (f / "tests" / "test.sh").read_text().splitlines()[-2][:200]}
                                 if used else {})} for f in fit[:6]],
                "note": "a public benchmark you also report a score on must not be trained on: import it for "
                        "training only if no result here is measured on it"}
    if not fit:
        raise ToolError(f"none of {dataset}'s {len(folders)} tasks match {match!r}; preview with another match")
    if where == "auto":
        where = "docker" if shutil.which("docker") and shutil.which("uvx") else ""
    if where not in harbor.ENVIRONMENTS:
        raise ToolError("public tasks are proved and run in their own published containers: Docker here (start it), "
                        f"or a cloud environment you have connected ({', '.join(e for e in harbor.ENVIRONMENTS if e != 'docker')})")
    picked = hub.spread(fit, max(1, min(int(limit), 500)))
    read = len(folders) + len(unconverted)
    scope = " ".join(x for x in [
        (f"Read {read} rows of {dataset}" + (f" (rows={rows} asked; at most 2000 are read a call)" if int(rows) > 2000
                                             else f", the rows={n} cap: it may have more, pass rows to read more"
                                             if read >= n else "") + "."
         if source in ("huggingface", "rows") else ""),
        scope_note(read if source in ("huggingface", "rows") else len(folders),
                   [(len(unconverted), "rows that did not become tasks"
                     + (f" (e.g. {unconverted[0]['row']}: {unconverted[0]['why'][:80]})" if unconverted else "")),
                    (len(folders) - len(fit), "did not match" + (f" {match!r}" if match else " the names given")),
                    (len(fit) - len(picked), f"past limit={limit}" + (" (at most 500 a call)" if int(limit) > 500
                                                                     else ""))], "task")] if x)

    def work(job: JobContext) -> Any:
        staged = state / "tmp" / "hub" / f"import-{job.job_id}"
        made, rows = [], []
        for f in picked:
            try:
                made.append(hub.convert(f, staged, dataset))
            except hub.HubError as exc:
                rows.append({"task": f.name, "kept": False, "why": str(exc)})
        job.progress(None, f"proving {len(made)} public tasks in {where}: the reference must pass, doing nothing fail")
        proofs = harbor.prove(made, env=where, work=state / "tmp" / "harbor", concurrent=4) if made else {}
        store = Store(state)
        for folder in made:
            p = proofs.get(folder.name)
            try:
                if p is None:
                    raise TaskRejected("did not run")
                store.add(folder, Controls(reference=p.reference is True, noop=p.noop, detail=p.detail))
                rows.append({"task": folder.name, "kept": True})
            except TaskRejected as exc:
                rows.append({"task": folder.name, "kept": False, "why": str(exc) + (f" ({p.detail})" if p and p.detail else "")})
        shutil.rmtree(staged, ignore_errors=True)
        return {"dataset": dataset, "where": where, "kept": sum(r["kept"] for r in rows), "tried": len(rows),
                "tasks": rows}

    def summary(r: Any) -> str:
        bad = [t for t in r["tasks"] if not t["kept"]]
        return (f"{r['kept']} of {r['tried']} public tasks from {dataset} proved in {r['where']} and added as training "
                "tasks (never sealed)." + (f" Not kept: {'; '.join(t['task'] + ': ' + t['why'][:80] for t in bad[:3])}."
                                           if bad else "") + (f" {scope}" if scope else "")
                + " Sample them (`run sample` with their task_ids, where docker or a cloud environment) to find the "
                  "ones the model solves sometimes.")

    job = _jobs(ctx).start_local(ctx.session_id, "prove", f"import {len(picked)} public tasks from {dataset}", work,
                                 summarize=summary)
    return _also(_started(job, "importing public tasks", ctx), scope)


def tasks_prove(ctx: ToolContext, task_ids: list[str] | None = None, where: str = "auto", limit: int = 40) -> ToolResult:
    """Prove training tasks: the reference must pass, doing nothing must fail. In their own container
    (Harbor: docker, modal, ...) when one is available or named, else again in a fresh local box. ``auto``
    uses Docker when this machine has it (and uvx), else the local box: never a crash for lack of Docker."""
    import shutil

    from opentrain.data.tasks import Store
    from opentrain.evals import harbor

    if where == "auto":
        where = "docker" if shutil.which("docker") and shutil.which("uvx") else "local"

    store = Store(ctx.project.state)
    asked = list(dict.fromkeys(task_ids or store.ids()))
    known = [i for i in asked if i in store]
    cap = max(1, min(int(limit), 200))
    ids = known[:cap]
    scope = scope_note(len(asked), [(len(asked) - len(known), "not training tasks here: "
                                     + ", ".join([i for i in asked if i not in store][:5])),
                                    (len(known) - len(ids), f"past limit={limit}"
                                     + (" (at most 200 a call)" if int(limit) > 200 else ""))], "task")
    if not ids:
        raise ToolError("no training tasks to prove; mine some first (tasks_mine, tasks_from_history)")
    if where != "local" and where not in harbor.ENVIRONMENTS:
        raise ToolError(f"where must be auto, local or one of {', '.join(harbor.ENVIRONMENTS)}")
    if where == "docker" and not shutil.which("docker"):
        raise ToolError("Docker is not installed here: use where=local (a fresh box on this machine) or a cloud "
                        "environment you have connected (modal, daytona, e2b, runloop)")

    def work(job: JobContext) -> Any:
        job.progress(None, f"building and proving {len(ids)} task(s) in {where}")
        if where == "local":
            return _prove_local(store, ids, job)
        work_dir = ctx.project.state / "tmp" / "harbor"
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            res = harbor.prove([store.folder(i) for i in ids], env=where, work=work_dir, concurrent=4)
        except harbor.HarborError as exc:
            raise RuntimeError(f"could not prove in {where}: {exc}. where=local proves them in a fresh box on "
                               "this machine instead.") from None
        rows = []
        from opentrain.evals.sample import save_proof

        for tid, p in res.items():
            save_proof(store.folder(tid), store.get(tid).digest(), where, p)
            rows.append({"task_id": tid, "ok": p.ok, "reference": p.reference, "noop": p.noop, "detail": p.detail})
        return {"where": where, "proved": sum(r["ok"] for r in rows), "tasks": rows}

    def summary(r: Any) -> str:
        from opentrain.evals.sample import control_reason, with_reasons

        bad = [t for t in r["tasks"] if not t["ok"]]
        why = with_reasons({t["task_id"]: control_reason(t) for t in bad})
        return (f"{r['proved']} of {len(r['tasks'])} tasks proved in {r['where']}." + (f" Not proved: {why}." if bad else "")
                + (f" {scope}" if scope else "")
                + " Proved tasks run the same on any Harbor environment (Docker, Modal, Daytona, E2B).")

    job = _jobs(ctx).start_local(ctx.session_id, "prove", f"prove {len(ids)} task(s) in {where}", work, summarize=summary)
    return _also(_started(job, "proving tasks", ctx), scope)


def _prove_local(store: Any, ids: list[str], job: JobContext) -> dict[str, Any]:
    """The controls again, each in a fresh local box built from the task folder (what certify ran at
    mining time, repeated: catches flaky tests and environments that drifted)."""
    from opentrain.data.certify import certify

    rows = []
    for k, tid in enumerate(ids):
        if job.cancel_event.is_set():
            break
        job.progress(k / len(ids), f"proving {tid} locally")
        try:
            c = certify(store.folder(tid))
            p = {"ok": c.valid, "reference": c.reference, "noop": c.noop, "detail": c.detail}
        except Exception as exc:  # noqa: BLE001 - one broken task must not stop the rest
            p = {"ok": False, "reference": None, "noop": None, "detail": f"{type(exc).__name__}: {exc}"[:300]}
        (store.folder(tid) / "container.json").write_text(json.dumps({"where": "local", **p}))
        rows.append({"task_id": tid, **p})
    return {"where": "local", "proved": sum(r["ok"] for r in rows), "tasks": rows}


def tasks_generate(ctx: ToolContext, repo: str, limit: int = 100, commit: str = "HEAD", levels: str = "1,2",
                   minutes: float = 10) -> ToolResult:
    """Short coding tasks from one of the person's repos, all at one commit: level 1, bugs generated in functions
    its tests cover; level 2, small real commits undone there. Kept only when its own tests catch them."""
    from opentrain.data import synth
    from opentrain.data.eval_pick import sealed_files
    from opentrain.data.tasks import Store

    path = Path(repo).expanduser()
    if not (path / ".git").exists():
        raise ToolError(f"{repo} is not a git repo on this machine; give the path of a local clone")
    import subprocess

    if subprocess.run(["git", "-C", str(path), "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"],
                      capture_output=True).returncode != 0:
        raise ToolError(f"{path.name} has no commit {commit!r} yet (a repo with no commits has no tests to catch "
                        "bugs); commit the code first, or name another repo")
    lv = tuple(x for x in _levels(levels) if x in (1, 2))
    if not lv:
        raise ToolError("tasks_generate makes levels 1 and 2; level 3 (mined commits) is tasks_from_history")
    limit = max(1, min(int(limit), 500))
    minutes = max(1.0, min(float(minutes), 120.0))
    sealed = sealed_files(ctx.project.state, str(path))

    def work(job: JobContext) -> Any:
        job.progress(None, f"making up to {limit} tasks per level ({', '.join(map(str, lv))}) in {path.name}")
        out = ctx.project.state / "tmp" / "generated"

        def counts(c: dict[str, Any]) -> None:
            job.note(counts=c)
            job.progress(c["kept"] / (limit * len(lv)) if c["kept"] else None)

        r = synth.generate(path, out, commit=commit, limit=limit, levels=lv, minutes=minutes, exclude_files=sealed,
                           state=ctx.project.state, say=job.log, cancelled=job.cancel_event.is_set,
                           store=Store(ctx.project.state), progress=counts)
        return {"repo": str(path), "kept": len(r["kept"]), "by_level": {str(k): len(v) for k, v in r["by_level"].items()},
                "tried": r["tried"], "dropped": r["dropped"], "passed_over": r["passed_over"],
                "commit": r["commit"][:10], "capped": r["capped"], "seconds": r["seconds"],
                "sealed_files_left_alone": len(sealed)}

    def summary(r: Any) -> str:
        per = ", ".join(f"{v} level {k}" for k, v in r["by_level"].items())
        why = ", ".join(f"{v} {k}" for k, v in sorted(r["dropped"].items(), key=lambda kv: -kv[1]))
        over = ", ".join(f"{v} {k}" for k, v in r.get("passed_over", {}).items())
        return (f"{r['kept']} tasks from {Path(r['repo']).name} at {r['commit']} ({per}) in {r['seconds']} s; "
                f"tried {r['tried']} candidates" + (f"; dropped: {why}" if why else "")
                + (f"; commits passed over: {over}" if over else "")
                + (". Stopped at the time cap: run it again with more minutes for more" if r.get("capped") else "")
                + (f". Left alone {r['sealed_files_left_alone']} file(s) the sealed eval uses"
                   if r.get("sealed_files_left_alone") else "") + ".")

    job = _jobs(ctx).start_local(ctx.session_id, "generate", f"generate tasks in {path.name}", work, summarize=summary)
    return _started(job, "generating tasks", ctx)


def unreached(r: dict[str, Any]) -> None:
    """A sampling result where no attempt reached the model is not a result about the model: the job
    fails and says why, instead of "succeeded, 0 of 3"."""
    if r.get("attempts") and (r.get("ended") or {}).get("model_error") == r["attempts"]:
        raise RuntimeError(f"no attempt reached the model: all {r['attempts']} ended model_error ("
                           f"{'; '.join(r.get('model_errors') or []) or 'see attempt_show'}). Fix the connection "
                           "and run it again; nothing about the model's coding was measured.")


def _where(where: str, teacher: str) -> str:
    """auto: pi in each task's container on Docker when this machine has it (and uv), else the local box."""
    import shutil

    from opentrain.evals.harbor import ENVIRONMENTS

    if where == "auto":
        from opentrain.evals.harbor import docker_ready

        return "docker" if teacher != "frontier" and shutil.which("uvx") and docker_ready() else "local"
    if where == "docker":
        from opentrain.evals.harbor import docker_problem

        if problem := docker_problem():
            raise ToolError(problem)
    if where != "local" and where not in ENVIRONMENTS:
        raise ToolError(f"where must be auto, local or one of {', '.join(ENVIRONMENTS)}")
    return where


def sample_run(ctx: ToolContext, task_ids: list[str] | None = None, n: int = 4, teacher: str = "base",
               where: str = "auto", wake_on_attempts: str | int | None = None, check_tasks: bool = True) -> ToolResult:
    need_model(ctx)
    srv = _server(ctx)
    if not (1 <= int(n) <= 16):
        raise ToolError("n must be between 1 and 16")
    wake = wake_setting(wake_on_attempts)
    where = _where(where, teacher)
    step = _plan_step(ctx, "sample_frontier" if teacher == "frontier" else "sample_base" if teacher == "base"
                      else "sample_version", spend=f"sampling ×{n}")

    def work(job: JobContext) -> Any:
        from opentrain.kernel.progress import reporting

        job.note(target=teacher, settings={"attempts_per_task": int(n)}, wake_on_attempts=wake)
        job.progress(None, f"{n} attempts per task with the {teacher} model")
        stops: list[Any] = []

        def meter() -> None:
            stops.append(_metered(job, srv.tf, teacher != "frontier"))

        checks = where != "local" and check_tasks
        if not checks:
            meter()  # else once the tasks are checked: no GPU is up while they are
        try:
            with reporting(job.log):
                r = _refuse(srv.t_sample_run)(task_ids, int(n), teacher, cancelled=job.cancel_event.is_set,
                                              where=where, **({"on_checked": meter} if checks else
                                                              {} if check_tasks else {"check_tasks": False}))
        finally:
            for stop in stops:
                stop()
        job.check()  # cancelled: stopped before the next attempt, and the job ends as cancelled
        if r.get("gpu_cost_usd"):
            job.cost(r["gpu_cost_usd"])
        unreached(r)
        return {**r, "sample": job.job_id}

    def summary(r: Any) -> str:
        ends = ", ".join(f"{v} {k}" for k, v in (r.get("ended") or {}).items())
        cost = f" About ${r['gpu_cost_usd']:.2f} of GPU time." if r.get("gpu_cost_usd") else ""
        warn = ""
        if r["passed"] == 0 and r.get("no_edits") == r["attempts"]:
            warn = " No attempt changed any file."
        elif r["passed"] == 0:
            warn = " Nothing passed."
        unknown = f"; {r['no_record']} left no record of whether they changed files" if r.get("no_record") else ""
        if r.get("summarised"):
            unknown += (f"; in {r['summarised']} the agent ran out of context and summarised it on the way (training "
                        "uses each window as the model was sent it)")
        if r.get("unplaced"):
            unknown += (f"; in {r['unplaced']} it did, but its record does not say where, so they are left out of "
                        "training")
        if r.get("context_unrecorded"):
            unknown += f"; {r['context_unrecorded']} left no record of whether the agent summarised its context"
        if aside := r.get("set_aside"):
            from opentrain.evals.sample import with_reasons

            unknown += (f". Set aside {len(aside)} task(s) that do not work in {r['where']}, so no attempt was made: "
                        + with_reasons(aside))
        nxt = " Passes can become training data with data_build." if r["passed"] else ""
        if r.get("mixed") and teacher != "frontier":  # what an RL update learns from
            mixed = r["mixed"]
            nxt += (f" {len(mixed)} tasks came out both passing and failing ({', '.join(mixed[:8])}"
                    + (", ..." if len(mixed) > 8 else "") + f"): an RL update can learn from this batch "
                    f"(rl_update sample={r['sample']}).")
        return (f"{r['passed']} of {r['attempts']} attempts passed ({r['teacher']}). How they ended: {ends or '?'}; "
                f"{r.get('no_edits', 0)} made no edits{unknown}.{cost}{warn}{nxt}")

    job = _jobs(ctx).start_local(ctx.session_id, "sample", f"sample {teacher} ×{n}", work,
                                 run_id=srv.run.run_id, summarize=summary)
    _plan_link(ctx, step, job)
    return _started(job, "sampling", ctx, attempts=wake)


def rl_update(ctx: ToolContext, sample: str, learning_rate: float | None = None, updates: int | None = None,
              timeouts: str | dict[str, str] | None = None, efficiency: float = 0.0, warmup: int | None = None,
              lora_rank: int | None = None, max_tokens: int = 16384, gpu: str | None = None,
              summarised: str = "train") -> ToolResult:
    """One RL update from one batch of the model's own attempts (a ``sample_run`` job), starting from the model
    that made them: the base, or the version that sampled them, with its optimizer. Registers the result as a
    version. The agent drives the rounds (sample, update, sample the new version, ...) and decides when to stop."""
    from opentrain.evals.registry import Registry, RegistryError
    from opentrain.evals.sample import load_attempts
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import get_backend
    from opentrain.recipes.backends.algorithm import round_updates, update_lrs
    from opentrain.recipes.backends.harbor_rl import advantages, masked_note, rows_for, timeout_rule
    from opentrain.recipes.defaults import RL_LEARNING_RATE

    need_model(ctx)
    srv = _server(ctx)
    trainer, base, state = srv.tf.trainer, srv.tf.base_model, ctx.project.state
    from opentrain.recipes.frameworks import NATIVE, capabilities, everywhere

    cap = capabilities(NATIVE[trainer], trainer) if trainer in NATIVE else None
    if cap is None or "rl" not in cap.attempts:  # the trainers that say they run it (``Capabilities.attempts``)
        there = sorted({c.trainer for c in everywhere() if "rl" in c.attempts})
        raise ToolError(f"an RL update from attempts trains on {' or '.join(there)}: set the trainer to one of them "
                        "first")
    rec = ctx.project.store.get("job", sample)
    if not rec or rec.get("kind") != "sample":
        raise ToolError(f"{sample} is not a sampling run: give the run id sample_run started")
    if rec.get("state") != "succeeded":
        raise ToolError(f"sampling run {sample} is {rec.get('state')}: an update learns from a finished batch")
    who = rec.get("target") or "base"
    if who == "frontier":
        raise ToolError("RL learns from the model's own attempts. A frontier model's passes are a teacher's: turn "
                        "them into training data with data_build, then train with sft")
    parent = None
    if who != "base":
        try:
            parent = Registry(state).get(who)
        except RegistryError as exc:
            raise ToolError(str(exc)) from None
        if parent.base_model != base or parent.backend != trainer:
            raise ToolError(f"{sample} sampled {who} ({parent.base_model} on {parent.backend}); this project trains "
                            f"{base} on {trainer}: an update goes on from the weights that made the attempts")
    try:
        for t in [*(timeouts.keys() if isinstance(timeouts, dict) else []), "*"]:
            timeout_rule(timeouts, t)
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    if learning_rate is not None and not 1e-7 <= float(learning_rate) <= 1e-3:
        raise ToolError("learning_rate 1e-7 to 1e-3 (LoRA RL usually 1e-5 to 1e-4)")
    if not 0 <= float(efficiency) < 1:
        raise ToolError("efficiency must be in [0, 1)")
    atts = load_attempts(state, job_id=sample)
    if not atts:
        raise ToolError(f"no saved attempts from {sample} (a sampling run from before attempts recorded their run): "
                        "sample again")
    try:
        scored, counts = advantages(atts, efficiency=float(efficiency), timeouts=timeouts, summarised=summarised)
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    if not scored:
        raise ToolError(
            f"nothing to learn from {sample}: {counts['flat_tasks']} of {counts['tasks']} tasks came out all passing or "
            f"all failing, {masked_note(counts)}. RL needs tasks the model solves sometimes: sample those (its "
            "pass rate per task is in the sampling result), or more attempts per task")
    try:
        rows = rows_for(scored)
    except ValueError as exc:
        raise ToolError(str(exc)) from None
    n = len(round_updates([r["group"] for r in rows], updates))
    lr = float(learning_rate) if learning_rate is not None else RL_LEARNING_RATE
    rank = int(lora_rank or (parent.serving.get("lora_rank") if parent else 0) or 32)
    defaulted = {k: v for k, v, given in (("learning_rate", lr, learning_rate is not None),
                                          ("lora_rank", rank, bool(lora_rank or (parent and parent.serving.get("lora_rank")))))
                 if not given}
    backend = get_backend(trainer, state)
    resume = None  # Tinker: the training save (weights and optimizer) of the job that made the parent
    if parent and trainer == "tinker":
        resume = next((j["job_id"] for j in backend.store.jobs()
                       if j.get("checkpoint") == parent.checkpoint and (j.get("resume") or {}).get("path")), None)
        if not resume:
            raise ToolError(f"{who} has no training save on Tinker to go on from (only its sampler weights), so an "
                            "update would start from fresh weights, not the ones that made these attempts. Sample "
                            "the base, or a version an RL update or a Tinker run with saves made")
    if parent and trainer == "modal" and not parent.checkpoint.startswith("modal://"):
        raise ToolError(f"{who} is not an adapter trained on Modal ({parent.checkpoint}): an update goes on from the "
                        "weights that made the attempts")
    # the optimizer goes on: Tinker restores a save's; Modal the one an earlier update saved beside its adapter
    carried = bool(resume) or bool(parent and trainer == "modal" and (parent.origin or {}).get("kind") == "rl_update")
    lrs = update_lrs(n, lr, warmup, fresh=not carried)
    data = state / "tmp" / "rl_update" / f"{sample}.jsonl"
    data.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r) + "\n" for r in rows)
    data.write_text(body)
    sha = hashlib.sha256(body.encode()).hexdigest()
    learned = state / "data" / "runs" / f"rl-{sample}-{sha[:12]}" / "train.jsonl"  # kept: the gate checks against it
    learned.parent.mkdir(parents=True, exist_ok=True)
    learned.write_text(body)
    if trainer == "modal":
        extra = {"own_loop": True, "lrs": lrs, **({"init_from": parent.checkpoint.removeprefix("modal://")}
                                                 if parent else {}), **({"gpu": gpu} if gpu else {})}
        spec = TrainSpec(base_model=base, data=data, method="sft", lora_rank=rank, epochs=1, learning_rate=lr,
                         batch_size=len(rows), max_tokens=int(max_tokens), name=f"rl-{sample}", extra=extra)
    else:
        extra = {"environment": "attempts", "lrs": lrs,
                 **({"resume_from": resume, "sampler": parent.checkpoint} if parent else {})}
        spec = TrainSpec(base_model=base, data=data, method="rl", lora_rank=rank, learning_rate=lr,
                         max_tokens=int(max_tokens), name=f"rl-{sample}", extra=extra)
    try:
        usd = backend.estimate(spec)
    except (ValueError, RuntimeError) as exc:
        raise ToolError(str(exc)) from None
    step = _plan_step(ctx, "train", spend=f"one RL update on {trainer}", usd=usd, inputs=lambda: rl_inputs(
        state, sample, atts, scored, counts, {"from": who, "learning_rate": lr, "updates": n, "efficiency": efficiency,
                                              "timeouts": timeouts or "fail", "summarised": summarised}))
    from opentrain.kernel.tools.data import _ask_now

    _ask_now(ctx, "upload", [trainer], {"what": f"{len(rows)} attempts of {sample} (prompts, answers, rewards)",
                                        "trainer": trainer})
    rid = srv.ledger.reserve(usd, f"RL update on {trainer} from {sample}", srv.run.run_id)  # GPU time, in the spend
    settings = {"sample": sample, "from": who, "updates": n, "lrs": lrs, "learning_rate": lr, "lora_rank": rank,
                "timeouts": timeouts or "fail", "efficiency": float(efficiency), "optimizer": "carried" if carried
                else "fresh, warming up", "attempts": len(atts), "trained_on": len(scored), "windows": len(rows), **counts,
                **({"defaulted": defaulted} if defaulted else {})}

    def work(job: JobContext) -> Any:
        job.note(model=base, method="rl", settings=settings)
        job.progress(None, f"one RL update from {len(rows)} of {sample}'s attempts: {n} small updates at "
                           + ", ".join(f"{v:.2g}" for v in lrs))
        try:
            jid = backend.launch(spec)
        except Exception:
            srv.ledger.release(rid)  # nothing started: nothing spent
            raise
        from opentrain.recipes.service import bind_spend

        bind_spend(state, jid, srv.run.run_id, rid)
        job.note(holds=rid)
        job.log(f"training {jid} on {trainer}")
        try:
            while True:
                st = backend.status(jid)
                if st.state in ("succeeded", "failed", "cancelled"):
                    break
                if st.cost_usd:
                    job.cost(float(st.cost_usd))
                if job.cancel_event.is_set():
                    backend.cancel(jid)
                time.sleep(10)
        except BaseException:
            srv.ledger.settle(rid, usd)  # lost track of it: the most it could have spent
            raise
        spent = float(st.cost_usd if st.cost_usd is not None else usd)
        srv.ledger.settle(rid, spent)
        if spent:
            srv.run.add("spend", usd=spent, what=f"RL update on {trainer}")
        job.cost(float(st.cost_usd or 0.0), final=True)
        if st.state != "succeeded":
            job.check()  # stopped on purpose (the person, their limit): it ends saying so
            raise RuntimeError(f"training {jid} {st.state}: {st.detail}")
        checkpoint = st.checkpoint or (f"modal://{jid}" if trainer == "modal" else "")
        v = Registry(state).add(run_id=srv.run.run_id, base_model=base, backend=trainer, checkpoint=checkpoint,
                                serving={"lora_rank": rank},
                                origin={"kind": "rl_update", "job_id": jid, **settings, "learned": str(learned),
                                        "learned_sha256": sha,
                                        **({"from_checkpoint": parent.checkpoint} if parent else {})})
        return {"version": v.version, "job_id": jid, "loss": st.loss, "cost_usd": st.cost_usd, **settings}

    def summary(out: Any) -> str:
        said = (f" Defaulted, not chosen: {', '.join(f'{k} {v:g}' for k, v in out['defaulted'].items())}."
                if out.get("defaulted") else "")
        return (f"Registered {out['version']}: one RL update from {out['trained_on']} of {out['attempts']} attempts in "
                f"{sample} (from {out['from']}, {out['updates']} small updates).{said}")

    job = _jobs(ctx).start_local(ctx.session_id, "train", f"RL update from {sample}", work,
                                 run_id=srv.run.run_id, summarize=summary)
    _plan_link(ctx, step, job)
    return _started(job, "RL update", ctx)


def rl_inputs(state: Path, sample: str, atts: list[Any], scored: list[Any], counts: dict[str, int],
              settings: dict[str, Any]) -> dict[str, Any]:
    """What an RL update learns from, for its data review (``review.on_step``): the batch itself, read here from its
    attempts, and the settings in force. Numbers only: what they mean is the reviewer's call."""
    from collections import Counter

    from opentrain.data.tasks import Store
    from opentrain.evals.harbor import attempt_context
    from opentrain.evals.sample import control_reason, task_proof
    from opentrain.recipes.data.behavior import changed_files

    by: dict[str, list[Any]] = {}
    for a in atts:
        by.setdefault(a.task_id, []).append(a)
    passed = sorted(a.tokens_out for a in atts if a.passed and a.tokens_out)
    unchanged = sum(1 for a in atts if a.passed and changed_files(a) is False)
    context = Counter(attempt_context(a)[0] for a in atts)
    store, checks = Store(state), Counter()
    where = next((w for a in atts if (w := (a.settings or {}).get("where"))), "local")
    for tid in by:
        p = task_proof(store.folder(tid), store.get(tid).digest(), where) if tid in store else None
        checks["not checked there" if p is None else control_reason(p) or "both controls hold"] += 1
    mixed = sum(1 for g in by.values() if len({bool(a.passed) for a in g if a.graded}) > 1)
    facts = [f"{len(atts)} attempts at {len(by)} tasks from sampling run {sample}; {len(scored)} carry signal and are "
             f"trained on, {counts['masked']} left out, {counts['flat_tasks']} tasks with no difference between tries",
             f"tasks both passed and failed: {mixed}; where only length differs, length is all the update can teach",
             "how attempts ended: " + ", ".join(f"{v} {k}" for k, v in
                                                Counter(a.end_reason or "?" for a in atts).most_common()),
             f"attempts whose context the agent summarised on the way: {context['split'] + context['unplaced']} "
             f"({context['unplaced']} with no record of where, left out; {context['unrecorded']} more left no record of "
             "whether it did)",
             f"passes that changed no file: {unchanged}",
             f"the tasks' own controls in {where}: " + ", ".join(f"{v} {k}" for k, v in checks.most_common())]
    if passed:
        facts.append(f"output tokens of a pass: smallest {passed[0]}, median {passed[len(passed) // 2]}, largest "
                     f"{passed[-1]}")
    facts.append("settings of this update: " + json.dumps(settings, default=str))
    ids = sorted({a.task_id for a, _ in scored})
    return {"what": f"the attempts of sampling run {sample}", "key": {"sample": sample, "settings": settings},
            "facts": facts, "look": [f"task {i}" for i in ids[:12]]}


def tasks_teach(ctx: ToolContext, teacher: str = "auto", k: int = 1, task_ids: list[str] | None = None,
                limit: int = 30, eval_n: int | None = None, where: str = "auto", estimate: bool = False,
                levels: str = "", gpu: str | None = None) -> Any:
    """A teacher model attempts training tasks in each task's container, as the eval runs it
    (opentrain.data.teacher): its passes become training traces in pi's format, and eval candidates are checked
    for solvability without keeping any trace."""
    from opentrain.data import teacher as teach_mod
    from opentrain.data.tasks import Store

    state = ctx.project.state
    unset = None
    try:
        try:
            who = teach_mod.parse(teacher)
        except teach_mod.NoTeacher as exc:
            if not estimate:
                raise
            unset, who = str(exc), teach_mod.parse("claude")  # price both choices; the person picks one
        if not 1 <= int(k) <= 8:
            raise teach_mod.TeacherError("k (attempts per task) must be between 1 and 8")
        if task_ids:
            teach_mod.check_training(state, list(task_ids))
    except teach_mod.TeacherError as exc:
        raise ToolError(str(exc)) from None
    k, asked_limit, limit = int(k), int(limit), max(0, min(int(limit), 500))
    scope = ""
    if task_ids:
        cand, train_ids = [], list(dict.fromkeys(task_ids))
    else:  # newest first; tasks this teacher already decided are not paid for twice
        from opentrain.data.eval_pick import target_files

        lv = tuple(int(x) for x in str(levels).replace(" ", "").split(",") if x) if levels else ()
        n = int(eval_n) if eval_n is not None else (15 if lv else 30)
        sealing = teach_mod.candidates(state, max(0, n), levels=lv)
        cand = [i for i in sealing if not teach_mod.checked(state, i, who)]
        store = Store(state)
        # with levels the pick sets aside training tasks on a sealed task's file: do not pay to teach those
        near = set().union(*(target_files(store.get(i)) for i in sealing)) if lv and sealing else set()
        pool = sorted((t for t in store if t.task_id not in set(sealing)
                       and not (near and target_files(t) & near)
                       and not teach_mod.checked(state, t.task_id, who)),
                      key=lambda t: t.created_at or "", reverse=True)
        train_ids = [t.task_id for t in pool][:limit]
        scope = scope_note(len(pool), [(len(pool) - len(train_ids), f"past limit={asked_limit}"
                                        + (" (at most 500 a call)" if asked_limit > 500 else ""))],
                           "untaught training task")
    attempts = (len(train_ids) + len(cand)) * k
    if who.kind == "claude-local":  # the person's own Claude Code, on a copy of each task on this machine
        where = "local"
    else:
        where = _where(where, "teacher")
        if where == "local":
            raise ToolError("the teacher runs pi in each task's own container, as the eval does, and Docker is not "
                            "available here: start Docker, or pass where=modal (or another Harbor environment you "
                            "have), or use teacher=claude-local (their own Claude Code on this machine)")
    concurrent = teach_mod.CLAUDE_CODE_CONCURRENT if who.on_plan else 8
    secs = teach_mod.agent_seconds(state, train_ids + cand)
    if gpu and who.kind != "modal":
        raise ToolError(f"gpu is for a teacher served on Modal (modal:<Hugging Face id>); {who.model} is not")
    from opentrain.recipes.backends.modal_backend import ModalError

    try:
        est = teach_mod.estimate(who, attempts, concurrent, seconds=secs, state=state, gpu=gpu)
    except ModalError as exc:  # no GPU named holds it, or its size is unknown and no GPU was named
        raise ToolError(str(exc)) from None
    plan_out = {"teacher": who.model, "k": k, "training_tasks": len(train_ids), "eval_candidates": len(cand),
                "attempts": attempts, "estimate_usd": est["usd"], "estimate": est["basis"], "where": where,
                **({"left_out": scope} if scope else {})}
    if unset:
        sub = teach_mod.estimate(teach_mod.parse("claude-code"), attempts)
        return {**plan_out, "teacher": None, "estimate": f"with an Anthropic API key: {est['basis']}. With a Claude "
                f"subscription: {sub['basis']}", "next": unset}
    if estimate:
        return {**plan_out, "next": "put a `teach` step with this estimate in the plan, then tasks teach"}
    if not attempts:
        raise ToolError("nothing to teach: every training task and eval candidate was already decided by this "
                        "teacher (tasks list, tasks pick dry_run=true)")
    if who.kind == "anthropic" and not teach_mod.anthropic_key():
        raise ToolError(teach_mod.NO_KEY)
    if who.kind == "claude-code" and not teach_mod.subscription_token():
        raise ToolError(teach_mod.NO_TOKEN)
    if who.kind == "claude-local" and not teach_mod.claude_cli():
        raise ToolError(teach_mod.NO_CLI)
    srv = _server(ctx)
    step = _plan_step(ctx, "teach", spend=f"teacher {who.model}: {attempts} attempts", usd=est["usd"])
    from opentrain.kernel.spend import API, GPU

    # a teacher served on Modal is GPU time; an API teacher is API spend: both in the chat's spend
    rid = srv.ledger.reserve(est["usd"], f"teacher {who.model}: {attempts} attempts", srv.run.run_id,
                             kind=GPU if who.kind == "modal" else API)

    def work(job: JobContext) -> Any:
        from opentrain.kernel.progress import reporting

        job.progress(0.0, f"0/{attempts} teacher attempts")
        job.note(holds=rid)
        started, endpoint, stop, gpu_rate = time.time(), None, (lambda: None), 0.0
        r: dict[str, Any] = {}
        try:
            with reporting(job.log):
                if who.kind == "modal":
                    from opentrain.recipes.backends import modal_backend

                    gpus = modal_backend.serve_gpu(who.model, gpu)
                    gpu_rate = modal_backend.rate(gpus)
                    stop = job.meter(gpu_rate)
                    endpoint = modal_backend.endpoint(who.model, gpu=gpus)
                    modal_backend.wait_ready(endpoint)
                r = teach_mod.teach(state, train_ids, who, k, eval_candidates=cand, where=where,
                                    concurrent=concurrent, endpoint=endpoint, say=job.log,
                                    cancelled=job.cancel_event.is_set)
        except teach_mod.TeacherError as exc:
            raise RuntimeError(str(exc)) from None
        finally:
            stop()
            # Claude: what pi reported (a run that broke off settles at its estimate, the most it could have
            # spent); Modal: the GPU's time at list price, cold start included
            spent = (round(gpu_rate * (time.time() - started), 4) if gpu_rate
                     else r["cost_usd"] if r else est["usd"])
            srv.ledger.settle(rid, spent)
            if spent:
                srv.run.add("spend", usd=spent, what=f"teacher {who.model}")
        if gpu_rate:
            r["cost_usd"], r["cost_source"] = spent, "GPU time on Modal at list price"
        job.cost(spent, "estimate" if gpu_rate else "reported", final=True)
        srv.run.add("data", source="teacher", teacher=who.model, k=k, per_task=r["per_task"])
        return {**r, "estimate_usd": est["usd"]}

    def summary(r: Any) -> str:
        parts = []
        if r.get("training"):
            t = r["training"]
            parts.append(f"training tasks: solved {t['solved']} of {t['tasks']}, {len(t['unsolvable'])} unsolvable, "
                         f"{len(t['unknown'])} undecided (attempts lost to setup); {t['traces_saved']} passing "
                         "traces saved for `run build`")
        if r.get("candidates"):
            c = r["candidates"]
            parts.append(f"eval candidates: solved {c['solved']} of {c['tasks']}, {len(c['unsolvable'])} unsolvable "
                         f"(marked for the eval pick to leave out), {len(c['unknown'])} undecided; no trace of them was kept")
        if r.get("training", {}).get("passes_not_translated"):
            why = "; ".join(f"{n} {w}" for w, n in r["training"]["passes_not_translated"].items())
            parts.append(f"passes left out of training because a step has no pi tool: {why}")
        ends = ", ".join(f"{v} {k_}" for k_, v in r.get("ended", {}).items())
        return ((f"{r['plan_limit'][0].upper()}{r['plan_limit'][1:]}. " if r.get("plan_limit") else "")
                + f"Teacher {r['teacher']} ×{r['k']}: " + "; ".join(parts) + f". Attempts: {ends or 'none'}. "
                f"Cost ${r['cost_usd']:.2f} ({r['cost_source']}; estimated ${r['estimate_usd']:.2f}).")

    try:
        job = _jobs(ctx).start_local(ctx.session_id, "teach", f"teacher {who.model} ×{k} on {len(train_ids)} "
                                     f"training tasks and {len(cand)} eval candidates", work, run_id=srv.run.run_id,
                                     summarize=summary)
    except BaseException:
        srv.ledger.release(rid)
        raise
    _plan_link(ctx, step, job)
    return _also(_started(job, f"teacher {who.model}, {attempts} attempts (about ${est['usd']:.2f})", ctx), scope)


def attempt_show(ctx: ToolContext, task_id: str, index: int | None = None) -> Any:
    """One saved attempt on a training task: how it ended, what it changed, and its last steps. Held-out
    tasks have no saved attempts (their transcripts never exist), so they cannot be read here."""
    import json

    from opentrain.data.tasks import HeldoutStore
    from opentrain.evals.sample import attempts_dir

    if task_id in HeldoutStore(ctx.project.state):
        raise ToolError(f"{task_id} is held out; only pass, fail and time leave the evaluator")
    folder = attempts_dir(ctx.project.state) / task_id
    files = sorted(folder.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else -1)
    if not files:
        raise ToolError(f"no saved attempts for {task_id}")
    pick = next((f for f in files if f.stem == str(index)), None) if index is not None else files[-1]
    if pick is None:
        raise ToolError(f"{task_id} has attempts {', '.join(f.stem for f in files)}")
    a = json.loads(pick.read_text())
    msgs = a.get("messages") or []
    steps = []
    for m in msgs[2:][-16:]:
        if m.get("role") == "assistant":
            calls = [f"{c['function']['name']}({c['function']['arguments'][:160]})" for c in m.get("tool_calls") or []]
            steps.append("model: " + ((m.get("content") or "").strip()[:240] or "(no text)") +
                         (" -> " + "; ".join(calls) if calls else " -> no tool call"))
        elif m.get("role") == "tool":
            steps.append("tool: " + " ".join((m.get("content") or "").split())[:200])
        elif m.get("role") == "user":
            steps.append("nudge: " + (m.get("content") or "")[:120])
    patch = a.get("patch") or ""
    return {"task_id": task_id, "attempt": int(pick.stem), "attempts": [f.stem for f in files],
            "model": a.get("model"), "passed": a.get("passed"), "end_reason": a.get("end_reason") or "(not recorded)",
            "error": a.get("error"), "settings": a.get("settings"), "steps": sum(m.get("role") == "assistant" for m in msgs),
            "tokens_out": a.get("tokens_out"), "seconds": a.get("seconds"),
            "patch_lines": len(patch.splitlines()), "patch": patch[:3000], "last_steps": steps}


def data_build(ctx: ToolContext, task_ids: list[str] | None = None, traces: str = "auto",
               recipe: dict[str, Any] | None = None) -> Any:
    from opentrain.recipes.recipe import declared_data, used

    if recipe is None:  # the data recipe this run declared with recipe set, when it fits coding data
        from opentrain.recipes.data.recipe import DataRecipe

        declared = declared_data(ctx.project, ctx.session_id)
        try:
            recipe = DataRecipe.parse(declared).to_dict() if declared else None
        except ValueError:
            recipe = None
    r = _refuse(_server(ctx).t_data_build)(task_ids, traces, recipe)
    used(ctx.project, ctx.session_id, "data", {
        "examples": r.get("examples"), "from_solved_tasks": r.get("from_teacher"), "from_traces": r.get("from_traces"),
        "from_public": r.get("from_public") or None, "traces": traces, "tasks_chosen": len(task_ids) if task_ids is not None else "all",
        "held_back": r.get("traces_left_out") or None, "skipped": len(r.get("skipped") or []) or None,
        "sha256": (r.get("sha256") or "")[:12] or None, "recipe_hash": r.get("recipe_hash"),
        "sources": r.get("sources") or None,
        "steps": [f"{s['step']}: -{s['dropped']} ({s['why']})" for s in r.get("recipe_steps") or [] if s.get("dropped")]
        or None})
    return r


def recipe_set(ctx: ToolContext, data: dict[str, Any] | None = None, training: dict[str, Any] | None = None) -> Any:
    """This run's recipes as the agent means them: a name, why, and the choices made. What was actually
    built and launched is recorded by data_build and job_start themselves."""
    from opentrain.recipes.recipe import get, intend

    if not data and not training:
        raise ToolError("give the data recipe, the training recipe, or both")
    # which design a recipe came from is written only by `recipe design` (it is what opens training and prices):
    # a `design` given here is dropped, so research cannot be skipped by naming one
    data = {k: v for k, v in (data or {}).items() if k != "design"} or None
    training = {k: v for k, v in (training or {}).items() if k != "design"} or None
    if not data and not training:
        raise ToolError("design is set by `recipe design` only; give the data recipe, the training recipe, or both")
    if data and data.get("recipe") is not None:  # the steps themselves: checked now, used by run dataset/build
        from opentrain.recipes.data.recipe import DataRecipe

        try:
            dr = DataRecipe.parse(data["recipe"], "dataset")
        except (ValueError, TypeError) as exc:  # a wrong shape is said back, never a raw error
            try:
                dr = DataRecipe.parse(data["recipe"])
            except (ValueError, TypeError):
                raise ToolError(f"data.recipe: {exc}") from None
        data = {**data, "recipe": dr.to_dict(), "recipe_hash": dr.hash()}
    before = get(ctx.project, ctx.session_id)
    if data:
        intend(ctx.project, ctx.session_id, "data", data)
    if training:
        intend(ctx.project, ctx.session_id, "training", training)
    out: dict[str, Any] = {}
    from opentrain.kernel.tools.data import credit_id, filed_design, recipe_changes

    pub = filed_design(ctx)
    now = get(ctx.project, ctx.session_id)
    if pub and now["training"].get("design") == pub.get("id") and (data or training):
        # a change to the designed recipe is a variant of it, named by what changed; changing it back is the design
        from opentrain.kernel.tools.recipe_design import show_variant
        from opentrain.recipes.recipe import vary

        t = now["training"]
        designed = pub.get("training") or {}
        if training and training.get("method") == designed.get("method") and "settings" not in training \
                and t.get("method") == designed.get("method") and before["training"].get("method") != t.get("method"):
            # back to the designed method: its designed settings come back with it
            intend(ctx.project, ctx.session_id, "training", {"settings": designed.get("settings") or {}})
            now = get(ctx.project, ctx.session_id)
            t = now["training"]
        changes = recipe_changes(pub, t.get("method"), t.get("settings"), (now.get("data") or {}).get("recipe"))
        vid = credit_id(pub, changes) if changes else None
        if vid != (before["training"].get("variant") or None):
            vary(ctx.project, ctx.session_id, vid, changes)
            show_variant(ctx, vid or pub["id"], changes, ran=False)
            out["variant"] = (f"{vid}: the designed recipe {pub['id']} with {', '.join(changes)} changed. Its runs are "
                              f"scored as {vid}; the Live page shows it." if vid else
                              f"back to the designed recipe {pub['id']} as filed")
            if vid:
                out["work"] = ("this changes a part research designed: when your version takes its place, mark that "
                               "item replaced (`plan item`, by: your version, with the result that led to it)")
    r = get(ctx.project, ctx.session_id)
    return {"data": r["data"], "training": r["training"], **out}


def _with_train_gpu(ctx: ToolContext, extra: dict[str, Any] | None, gpu: str | None) -> dict[str, Any] | None:
    """The training GPU the person chose: ``gpu`` on this call, else this chat's train gpu (or the Trainfile's), as the
    job's ``gpu`` setting (Modal and RunPod honour it; an H100 named on Modal is pinned, never upgraded)."""
    from opentrain.kernel import trainfile

    if not gpu and extra and isinstance(extra.get("gpu"), str):
        gpu = extra["gpu"]
    if gpu:
        try:
            names = trainfile.gpu_list(gpu)
        except trainfile.TrainfileError as exc:
            raise ToolError(str(exc).replace("serve gpu", "gpu")) from None
        return {**(extra or {}), "gpu": names}
    tf = trainfile.for_chat(ctx.project, ctx.session_id)  # this chat's train gpu, else the Trainfile's default
    if tf.train_gpus and not (extra or {}).get("gpu"):
        return {**(extra or {}), "gpu": tf.train_gpus}
    return extra


def train_estimate(ctx: ToolContext, epochs: int | None = None, lora_rank: int | None = None,
                   method: str | None = None, extra: dict[str, Any] | None = None,
                   max_tokens: int | None = None, gpu: str | None = None, batch_size: int | None = None,
                   learning_rate: float | None = None) -> Any:
    need_model(ctx)  # a price comes from the recipe: the model, data and method it picks
    extra = _with_train_gpu(ctx, extra, gpu)
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.kernel.spend import chat_summary
    from opentrain.recipes.backends import get_backend
    from opentrain.recipes.frameworks import NATIVE, capabilities, split_choice

    srv = _server(ctx)
    tf = srv.tf
    from opentrain.kernel.runspace import training_set
    from opentrain.recipes.service import data_check, training_token_cap

    data = training_set(ctx.project.state, tf_run_id(ctx))[0]
    cap = training_token_cap(tf.base_model, tf.trainer, max_tokens, data=data)
    examples = sum(1 for ln in data.read_text().splitlines() if ln.strip()) if data.exists() else 0
    backend = get_backend(tf.trainer, ctx.project.state)
    ok, why = backend.available()
    out: dict[str, Any] = {"trainer": tf.trainer, "base_model": tf.base_model, "examples": examples,
                           "max_tokens": cap, "backend_available": ok, "backend_detail": why,
                           "chat_spend_usd": chat_summary(ctx.project, ctx.session_id)["total_usd"],
                           "uploads": f"{examples} redacted training examples" if tf.trainer not in ("local", "fake")
                           else "nothing (trains on this machine)"}
    if examples and (method or "sft") == "sft" and tf.trainer != "fake" and (facts := data_check(data)):
        out["data_check"] = facts
    framework, settings = split_choice(extra, getattr(tf, "framework", ""))
    if examples and ok:
        from opentrain.kernel.plugs import trainer_defaults

        kw = {**trainer_defaults(tf.trainer, method),
              **{k: v for k, v in {"epochs": epochs, "lora_rank": lora_rank, "method": method,
                                   "learning_rate": learning_rate, "batch_size": batch_size,
                                   "extra": settings if extra is not None else None}.items() if v is not None}}
        spec = TrainSpec(base_model=tf.base_model, data=data, name="estimate", max_tokens=cap, framework=framework, **kw)
        if hasattr(backend, "quote"):  # every GPU that holds it, priced, in hardware.options' order
            smoke = last_smoke(ctx, spec)
            q = backend.quote(spec, smoke)
            out["estimate_usd"] = round(q["usd"], 2)
            out["estimate"] = {k: q[k] for k in ("note", "basis", "breakdown")}
            if q.get("warning"):  # a rule-of-thumb memory estimate past one GPU: said, never refused
                out["warning"] = q["warning"]
            if smoke:
                out["measured"] = smoke
            out["hardware"] = {"options": q["options"], "starts_on": q["gpus"][0],
                               "why": "the GPU chosen" if q.get("gpu_chosen") else
                               "no GPU chosen: the GPUs that hold it, by published peak until two are measured, then by measured $ x minutes; pass gpu= to choose another"}
            if q.get("memory"):
                out["hardware"]["memory"] = q["memory"]
            if q.get("framework"):  # the loop that trains: named, or the default where it runs the job as asked
                out["framework"] = q["framework"]
                framework = framework or (q["framework"]["name"] if q["framework"].get("default") else "")
        else:
            out["estimate_usd"] = round(backend.estimate(spec), 2)
        if hasattr(backend, "advice"):  # this machine: Unsloth where its package trains, else why not and the cloud
            out["framework"] = backend.advice(spec)
    if tf.trainer in NATIVE:  # what this trainer's loop runs, so a refused method or setting is no surprise
        runs = capabilities(framework or NATIVE[tf.trainer], tf.trainer)
        if runs is None:
            raise ValueError(f"framework {framework} does not run on trainer {tf.trainer}")
        out["trainer_runs"] = runs.public()
    elif not examples:
        out["note"] = "no training set yet: data_build from imported traces (no tasks required), or sample_run then data_build"
    return out


def _pace_shape(shape: dict[str, Any] | None) -> dict[str, Any] | None:
    """A run's shape (``measured.shape``) without the step count a smoke run cuts: what sets the pace of a step."""
    if not isinstance(shape, dict):
        return None
    return {**shape, "extra": {k: v for k, v in (shape.get("extra") or {}).items() if k != "steps"}}


def last_smoke(ctx: ToolContext, spec: Any) -> dict[str, Any] | None:
    """What this chat's newest passed smoke run of the same run measured (``seconds_per_step``, ``gpu``): the same
    base model, batch size and shape (method, rank, length, trainer loop, settings; ``measured.shape``). Anything
    else measured another run's pace, so nothing is reused (nor for a bare method name, which says too little)."""
    from opentrain.kernel.failures import smoke_passed
    from opentrain.recipes.measured import shape

    if isinstance(spec, str):
        return None
    want = _pace_shape(shape(spec))
    return next((j.get("smoke_result") for j in ctx.project.store.find("job", session_id=ctx.session_id,
                                                                        newest_first=True)
                 if smoke_passed(j) and j.get("base_model") == spec.base_model
                 and j.get("batch_size") == spec.batch_size and _pace_shape(j.get("shape")) == want), None)


# ---------------------------------------------------------------------- jobs


def _ways(ctx: ToolContext, method: str | None) -> str:
    """The ways the chat's model does train, for a launch that cannot go as asked: the agent picks one."""
    from opentrain.kernel import trainfile
    from opentrain.recipes.support import support

    try:
        tf = trainfile.for_chat(ctx.project, ctx.session_id)
        sup = support(tf.base_model, tf.trainer, method or "sft", look=False)
    except Exception:  # noqa: BLE001 - the error stands on its own
        return ""
    return f" Ways it trains: {sup.said()}" if sup.status == "route" else ""


def _smoke_gate(ctx: ToolContext) -> str:
    """Full runs in this chat that failed in a row with no passing smoke run since, as advice for the launch
    result (``failures.smoke_gate``); never a refusal. Empty when there is nothing to say."""
    from opentrain.kernel.failures import smoke_gate

    sids = {ctx.session_id, *(x["id"] for x in ctx.project.store.find("session", parent_id=ctx.session_id))}
    return smoke_gate([j for j in ctx.project.store.find("job") if j.get("session_id") in sids]) or ""


def _defaulted(ctx: ToolContext, method: str | None, given: dict[str, Any]) -> dict[str, Any]:
    """The settings a launch fills from defaults because neither the call nor the chat's design set them, with
    the value each gets (the trainer's, else the method's in ``recipes.defaults.DEFAULTS``, the one table): the
    launch trains with these and shows them in the result, so nobody takes them for a choice."""
    from opentrain.kernel import trainfile
    from opentrain.kernel.plugs import trainer_defaults
    from opentrain.recipes.defaults import DEFAULTS

    try:
        trainer = trainfile.for_chat(ctx.project, ctx.session_id).trainer
    except Exception:  # noqa: BLE001 - no Trainfile here: the method's defaults
        trainer = ""
    base = {k: v for k, v in DEFAULTS.get(method or "sft", DEFAULTS["sft"]).items() if k in given}
    base.update({k: v for k, v in trainer_defaults(trainer, method).items() if k in given})
    out = {k: v for k, v in base.items() if given.get(k) is None}
    if (method or "sft") != "sft":
        out.pop("epochs", None)  # the sampling loops run steps, not epochs
    return out


async def job_start(ctx: ToolContext, epochs: int | None = None, lora_rank: int | None = None,
                    learning_rate: float | None = None, method: str | None = None,
                    extra: dict[str, Any] | None = None, batch_size: int | None = None,
                    smoke: bool = False, max_tokens: int | None = None, gpu: str | None = None,
                    skip_reason: str | None = None, credit: bool = True, defaulted: dict[str, Any] | None = None,
                    step: str | None = None) -> ToolResult:
    """``credit``: score the run against the chat's designed recipe here (``run dataset`` does it itself, with what
    it knows of the call); ``defaulted``: the settings its caller filled from defaults (``run dataset``'s recipe),
    else worked out here; ``step``: the plan step its caller already took. None is an argument the agent sees."""
    need_model(ctx)  # a smoke run too: what it trains comes from the recipe
    failed_runs = "" if smoke else _smoke_gate(ctx)
    designed, unused = None, []
    asked = {k: v for k, v in (("epochs", epochs), ("lora_rank", lora_rank), ("learning_rate", learning_rate),
                               ("batch_size", batch_size)) if v is not None}  # what the call itself set
    from opentrain.recipes.defaults import canonical

    method = canonical(method)
    if method is None:  # `run train` itself: the chat's designed recipe is what trains (run dataset passes its own)
        from opentrain.kernel.tools.data import chat_training, designed_args, refuse_custom
        from opentrain.recipes.defaults import METHODS

        t = chat_training(ctx)
        if not smoke:
            refuse_custom(t, None, "the training set")
        if t.get("method") == "prompt" and not smoke:
            raise ToolError("Not started: this chat's recipe is the prompt method (a system prompt, no training). "
                            "Make that version with `run prompt`; to train instead, switch the recipe's method with "
                            "`recipe set training={method: sft}` (or rejection, rl, opd), then `run train`.")
        if t.get("method") in METHODS and t["method"] != "prompt":
            method = t["method"]
            top, unused = designed_args(t)
            epochs = epochs if epochs is not None else top.get("epochs")
            lora_rank = lora_rank if lora_rank is not None else top.get("lora_rank")
            learning_rate = learning_rate if learning_rate is not None else top.get("learning_rate")
            batch_size = batch_size if batch_size is not None else top.get("batch_size")
            max_tokens = max_tokens if max_tokens is not None else top.get("max_tokens")
            from opentrain.kernel.tools.data import designed_options

            opts = designed_options(ctx, t, method, extra)  # the recipe options this run's loop applies
            extra = {**opts, **(extra or {})} if opts else extra
            unused = [k for k in unused if k not in opts]
            designed = t.get("variant") or t.get("design") or t.get("name")
    extra = _with_train_gpu(ctx, extra, gpu)
    defaulted = _defaulted(ctx, method, {"epochs": epochs, "lora_rank": lora_rank, "learning_rate": learning_rate,
                                         "batch_size": batch_size}) if defaulted is None else defaulted
    epochs, lora_rank, learning_rate, batch_size = (v if v is not None else defaulted.get(k) for k, v in (
        ("epochs", epochs), ("lora_rank", lora_rank), ("learning_rate", learning_rate), ("batch_size", batch_size)))
    try:
        est = await asyncio.to_thread(train_estimate, ctx, epochs, lora_rank, method, extra, max_tokens, None,
                                      batch_size, learning_rate)
    except (ValueError, RuntimeError) as exc:  # a backend that cannot run this method says why, and the ways it can
        raise ToolError(str(exc) + _ways(ctx, method)) from None
    if not est.get("backend_available"):
        raise ToolError(f"trainer {est['trainer']} is not available here: {est['backend_detail']}")
    if not est.get("examples"):
        raise ToolError("no training set; run data_build from imported traces (no tasks required), or sample_run then data_build")
    step = _plan_step(ctx, "train", smoke=smoke) if step is None else step
    remote = est["trainer"] not in ("local", "fake")
    if remote:
        await ctx.ask("upload", [est["trainer"]], metadata={"what": est["uploads"], "trainer": est["trainer"]},
                      always=[est["trainer"]])
    await ctx.ask("spend", [f"${est.get('estimate_usd', 0):.2f} on {est['trainer']}"],
                  metadata={"usd": est.get("estimate_usd"), "trainer": est["trainer"],
                            "chat_spend_usd": est["chat_spend_usd"]}, always=[])
    await ctx.ask("job.start", [est["trainer"]], metadata={"base_model": est["base_model"]})
    srv = await asyncio.to_thread(_server, ctx)
    r = await asyncio.to_thread(_refuse(srv.t_train_launch), epochs, lora_rank, learning_rate, method, extra,
                                batch_size, smoke, max_tokens, None if smoke else est.get("measured"))
    title = f"{'smoke run: ' if smoke else ''}{est['base_model']} on {est['trainer']}"
    job = _jobs(ctx).track_backend(ctx.session_id, r["job_id"], est["trainer"], title, srv.run.run_id,
                                   r.get("estimate_usd"), smoke=smoke)
    fw_name = (est.get("trainer_runs") or {}).get("framework")
    ctx.project.store.update("job", job["id"], {"method": method or "sft", "epochs": epochs,  # smoke: method only
                                                "base_model": est["base_model"],
                                                **({"batch_size": r["batch_size"]} if r.get("batch_size") else {}),
                                                **({"estimate_minutes": r["estimate_minutes"]}
                                                   if r.get("estimate_minutes") else {}),
                                                **({"framework": fw_name} if fw_name else {}),
                                                **({"shape": r["shape"]} if r.get("shape") else {}),
                                                **({"skip_reason": skip_reason.strip()[:300]}
                                                   if (skip_reason or "").strip() else {})})
    _jobs(ctx).append_log(job["id"], rendering_note(est["base_model"], method or "sft", extra), own=True)
    from opentrain.recipes.recipe import used

    notes = after_launch(ctx, job["id"], "the plan link", _plan_link, ctx, step, job)
    if credit and not smoke:
        from opentrain.kernel.tools.data import record_credit

        notes += after_launch(ctx, job["id"], "the recipe credit", record_credit, ctx, job["id"], method or "sft",
                              asked)
    notes += after_launch(ctx, job["id"], "the training settings", used, ctx.project, ctx.session_id, "training", {
        "method": method or "sft", "base_model": est["base_model"], "trainer": est["trainer"],
        "framework": (est.get("trainer_runs") or {}).get("framework"), "epochs": epochs,
        "lora_rank": lora_rank, "learning_rate": learning_rate, "batch_size": batch_size,
        "max_tokens": est["max_tokens"],
        "settings": extra or None, "examples": est.get("examples"), "estimate_usd": r.get("estimate_usd"),
        "job_id": job["id"]})
    differs = [] if smoke else design_diff(ctx, job["id"], method or "sft", est["base_model"], {
        "epochs": epochs, "lora_rank": lora_rank, "learning_rate": learning_rate, "batch_size": batch_size,
        "max_tokens": max_tokens, **(extra or {})})
    why = f" Estimate: {r['estimate']}" if r.get("estimate") else ""
    if differs:
        why += " Differs from the filed design: " + "; ".join(differs) + "."
    if (graded := None if smoke else eval_of_design(ctx)):
        why += f" Eval: {graded}; check they are the same check."
    if designed:
        why += f" Trained with the recipe {designed}: {method}" + (
            f"; not used, this trainer has no place for them: {', '.join(unused)}" if unused else "") + "."
    if defaulted:
        why += " Defaulted, not chosen: " + ", ".join(f"{k} {v:g}" if isinstance(v, float) else f"{k} {v}"
                                                     for k, v in defaulted.items()) + "."
    if failed_runs:
        why += " " + failed_runs
    if est.get("data_check"):
        why += " " + est["data_check"]
    return ToolResult(f"Training {job['id']} launched on {est['trainer']} (backend id {r['job_id']}, estimated "
                      f"${r['estimate_usd']:.2f}, counted in this chat's spend).{why} You will get a system reminder "
                      "when it ends; end your turn now unless there is other work." + notes, title="training launched",
                      metadata={"job_id": job["id"], "estimate_usd": r["estimate_usd"],
                                **({"differs_from_design": differs} if differs else {})})


def eval_of_design(ctx: ToolContext) -> str | None:
    """The design's eval next to the grader that will score this run (``eval_against_design``), never a failure."""
    from opentrain.kernel.runspace import training_set
    from opentrain.kernel.tools.data import eval_against_design

    try:
        mpath = training_set(ctx.project.state, tf_run_id(ctx))[1]
        return eval_against_design(ctx, json.loads(mpath.read_text()) if mpath.is_file() else None)
    except Exception as e:  # noqa: BLE001 - a fact for the agent, never a reason to fail a paid launch
        logging.getLogger("opentrain").warning("eval comparison failed: %s", e)
        return None


def design_diff(ctx: ToolContext, job_id: str, method: str, base_model: str, ran: dict[str, Any]) -> list[str]:
    """How the run just launched differs from the chat's filed recipe design (``differs_from_design``), kept on
    the job. A fact for the agent: it never stops or fails the launch."""
    from opentrain.kernel.runspace import training_set
    from opentrain.kernel.tools.data import differs_from_design

    try:
        mpath = training_set(ctx.project.state, tf_run_id(ctx))[1]
        manifest = json.loads(mpath.read_text()) if mpath.is_file() else None
        out = differs_from_design(ctx, method, base_model, ran, manifest)
        if out:
            ctx.project.store.update("job", job_id, {"differs_from_design": out})
        return out
    except Exception as e:  # noqa: BLE001 - the job is running and paid for whatever went wrong here
        logging.getLogger("opentrain").warning("%s: design comparison failed: %s", job_id, e)
        return []


def rendering_note(base: str, method: str, extra: dict[str, Any] | None) -> str:
    """The job log's line on how the chat template renders this run (the thinking setting it is trained,
    scored and served with) and, for a sampling method, how long a sampled answer may be."""
    from opentrain.recipes.models import describe_thinking

    line = (f"chat template: thinking {describe_thinking(base, (extra or {}).get('thinking'))} in training"
            + (" and sampling" if method != "sft" else "") + ", as the version is scored and served")
    if method != "sft" and (extra or {}).get("environment") != "attempts":
        from opentrain.recipes.backends.algorithm import DEFAULTS

        new = {**DEFAULTS.get(method, {}), **(extra or {})}.get("max_new_tokens")
        line += f"; samples up to {new} new tokens" if new else ""
    return line


def jobs_list(ctx: ToolContext, active_only: bool = False) -> Any:
    from opentrain import scope
    from opentrain.kernel.jobs import seen_line

    return [{**{k: j.get(k) for k in ("id", "kind", "title", "state", "progress", "progress_of", "detail", "cost_usd", "version",
                                      "error")}, **({"seen": line} if (line := seen_line(j)) else {})}
            for j in [j for j in _jobs(ctx).list(active=active_only) if scope.ours(j.get("session_id"))][:20]]


RUNNING_NOTE = "Still running. Its result wakes you with its report when it ends."
RUNNING_ATTEMPTS_NOTE = ("Still running. `attempts` is how its attempts stand now (and `server`, its model server's own "
                         "load). Its end wakes you with its report, and `wake_on_attempts` says what wakes you before "
                         "that (`jobs watch` changes it).")


def _woken(ctx: ToolContext) -> bool:
    """A job's end wakes this chat with its report (not so for an outside agent, which waits with job_wait)."""
    try:
        from opentrain.kernel.plan import root_session

        return not (ctx.project.session(root_session(ctx.project, ctx.session_id)).get("metadata") or {}).get("outside")
    except Exception:  # noqa: BLE001 - unknown: say nothing about waking
        return False


def training_runs(ctx: ToolContext) -> Any:
    """This chat's training runs, a line each: what the person's Training page shows (``kernel.training_runs``)."""
    from opentrain.kernel import training_runs as tr

    found = tr.runs(ctx.project, ctx.session_id)
    if not found["runs"]:
        return "No training runs in this chat yet."
    return "\n".join([*(tr.said(r) for r in found["runs"]),
                      *([f"{len(found['other'])} other runs belong to no training run."] if found["other"] else [])])


def job_status(ctx: ToolContext, job_id: str) -> Any:
    """One job as it stands; for a running job, the fact that its result wakes the chat when it ends. What an ended Modal
    job saved is read again first when that is not known yet (``command.look_again``)."""
    from opentrain.kernel.tools.command import look_again

    try:
        look_again(_jobs(ctx), job_id)
    except Exception:  # noqa: BLE001 - the job as recorded is still an answer
        logging.getLogger("opentrain").exception("reading again what job %s saved", job_id)
    out = _job_view(ctx, job_id)
    if out.get("state") not in ("succeeded", "failed", "cancelled") and _woken(ctx):
        out = {**out, "note": RUNNING_ATTEMPTS_NOTE if out.get("attempts") else RUNNING_NOTE}
    return out


def job_watch(ctx: ToolContext, job_id: str, wake_on_attempts: str | int) -> Any:
    """What wakes the chat while a sampling or scoring job's attempts run, counted from now: ``first`` (once the
    next wave has finished), a number N (each time another N have finished), or ``none``. Its end wakes the chat
    either way."""
    j = _jobs(ctx).get(job_id)
    if not j:
        raise ToolError(f"no run {job_id}")
    _changeable(ctx, job_id)
    if j.get("state") in ("succeeded", "failed", "cancelled"):
        raise ToolError(f"{job_id} has ended ({j['state']}): nothing more will wake you from it")
    if not j.get("experiment") and j.get("kind") not in ("sample", "eval"):
        raise ToolError(f"{job_id} is a {j.get('kind')} run: it runs no attempts. A script run wakes you on its "
                        "metric lines (wake_on_metrics when it starts)")
    wake = wake_setting(wake_on_attempts)
    from opentrain.kernel.experiments import counts, summary

    exp = j.get("experiment")
    # counted from now: "first" wakes once the next wave finishes, a number N once N more have
    done = j.get("attempts_done")
    ctx.project.store.update("job", job_id, {"wake_on_attempts": wake, "wake_from": int(
        done if done is not None else (counts(exp)["completed"] if exp else 0))})

    return {"job_id": job_id, "wake_on_attempts": wake, "attempts": summary(j.get("experiment"))}


def _job_view(ctx: ToolContext, job_id: str) -> dict[str, Any]:
    j = _jobs(ctx).get(job_id)
    if j.get("backend_job") and j["state"] not in ("succeeded", "failed", "cancelled"):
        _jobs(ctx).refresh(job_id)
        j = _jobs(ctx).get(job_id)
    from opentrain.kernel.charts import for_agent

    out = {k: j.get(k) for k in ("id", "kind", "title", "state", "progress", "progress_of", "detail", "cost_usd", "estimate_usd",
                                 "estimate_minutes", "version", "error", "result", "time")}
    from opentrain.kernel.jobs import seen_line

    if line := seen_line(j):  # who last saw it in this state, and when: a record from before a restart says so
        out["seen"] = line
    if j.get("outputs_seen") and j["state"] not in ("succeeded", "failed", "cancelled"):
        out["outputs_seen"] = {k: v for k, v in j["outputs_seen"].items() if v is not None}  # what it has saved so far; once it ended, ``wrote`` says
    out.update({k: j[k] for k in ("outputs", "predictions", "lineage", "wrote", "kernels", "kernel_fallbacks",
                                  "wake_on_metrics") if j.get(k)})  # what it wrote, from what, on which kernels
    from opentrain.kernel.experiments import summary

    if attempts := summary(j.get("experiment")):  # a sampling or scoring job's attempts as they stand, as facts
        out["attempts"] = attempts
        out["wake_on_attempts"] = j.get("wake_on_attempts", "none")
    if j.get("metric_events"):  # the metric and result lines a script printed, newest last
        out["metric_events"] = j["metric_events"][-20:]
        out["metric_events_n"] = j.get("metric_events_n") or len(j["metric_events"])
    rt = j.get("runtime") or {}
    if j.get("observed") or rt:  # what the run measured about itself: pace, time left, GPU use, memory
        out["observed"] = {**(j.get("observed") or {}), **{k: rt[k] for k in ("settings", "notices", "versions")
                                                          if rt.get(k)}}
    charts = for_agent(j)
    if charts:
        out["charts"] = charts  # every series on its record with its trend, and what is shown
    from opentrain.kernel import views

    if printed := views.fields(ctx.project, j):  # everything it printed: what a graph can be drawn from
        out["fields"] = printed
    return out


def job_charts(ctx: ToolContext, job_id: str, view: list[dict[str, Any]] | None = None) -> ToolResult:
    """The job's graphs as the person sees them: a picture, and what they show as facts. ``view`` replaces them."""
    from opentrain.kernel import views

    j = _jobs(ctx).get(job_id)
    if view is not None:
        _changeable(ctx, job_id)
        graphs = views.check(view, lambda o: ctx.project.store.get("job", o) is not None)
        ctx.project.store.update("job", job_id, {"views": graphs})
        j = _jobs(ctx).get(job_id)
    shown = j.get("views") or []
    if not shown:
        return ToolResult(json.dumps({"graphs": [], "note": "you drew none for this run; Live shows a built-in "
                                      "trainer's loss or reward until you do", "fields": views.fields(ctx.project, j)},
                                     indent=1), title=f"graphs of {job_id}")
    seen = views.resolve(ctx.project, j, shown)
    path = views.picture(ctx.project, j, seen)
    text = (f"{'Redrawn' if view is not None else 'Shown now'}, from {seen['rows']} rows.\n" + views.facts_text(seen)
            + "\nFields printed:\n" + "\n".join(f"- {k}: {v}" for k, v in views.fields(ctx.project, j).items())
            + ("" if view is not None else "\nview: " + json.dumps(shown, ensure_ascii=False)))
    return ToolResult(text, title=f"graphs of {job_id}",
                      metadata={"image": {"path": str(path), "mime": "image/png"}} if path else {})


async def job_wait(ctx: ToolContext, job_id: str, timeout: int = 600) -> Any:
    """Block until a job ends, the chat has something to hear (news of any of its jobs, which comes with this result,
    ``Runner._news``; a message of the person), or ``timeout`` seconds pass (at most 15 minutes), then report the job. An agent outside OpenTrain gets no news, only
    the end or the timeout."""
    import json

    end = time.time() + max(5, min(int(timeout), 900))
    news = getattr(ctx.project.services.get("runner"), "has_news", lambda sid: False)
    first = True
    while True:
        j = await asyncio.to_thread(_job_view, ctx, job_id)
        over = j["state"] in ("succeeded", "failed", "cancelled")
        told = news(ctx.session_id)
        for _ in range(10):  # it ended while this waited: its report is written a moment later and belongs here
            if first or not over or told or j.get("kind") is None:
                break
            await asyncio.sleep(0.2)
            told = news(ctx.session_id)
        first = False
        if over or told or time.time() >= end or ctx.abort.is_set():
            waited = ("finished" if j["state"] != "running" else
                      "there is news for you; the run is still running" if told else
                      "the wait ended with the run still running")
            return ToolResult(json.dumps({**j, "waited": waited}, indent=1, default=str),
                              metadata={} if over else {"waited": True})
        await asyncio.sleep(3)


def job_logs(ctx: ToolContext, job_id: str, tail: int = 80) -> ToolResult:
    """The log's tail, cleaned of terminal decoration; when the log holds a crash, the crash, its kind and what
    that kind means come first, so a short tail never hides the line that matters."""
    from opentrain.kernel.failures import classify, crash_in_log
    from opentrain.ot import speak

    jobs = _jobs(ctx)
    lines = jobs.logs(job_id, max(1, min(int(tail), 1000)))
    head = ""
    whole = jobs.logs(job_id, 2000)
    crash = crash_in_log(whole, window=len(whole) or 1)
    if crash:
        f = classify(whole)
        head = f"Crash in this log: {crash}\nKind: {f['kind'].replace('_', ' ')}. About: {speak(f['about'])}\n\n"
    return ToolResult(head + ("\n".join(lines) or "(no log lines yet)"), title=f"logs {job_id}")


def _job_command(ctx: ToolContext, **kw: Any) -> ToolResult:
    from opentrain.kernel.tools.command import job_command

    return job_command(ctx, **kw)


def _changeable(ctx: ToolContext, job_id: str) -> None:
    from opentrain import scope

    if not scope.ours(_jobs(ctx).get(job_id).get("session_id")):
        raise ToolError(f"{job_id} is another chat's work: only that chat, or the person, changes or stops it")


def job_stop(ctx: ToolContext, job_id: str, keep: bool = True) -> Any:
    _changeable(ctx, job_id)
    j = _jobs(ctx).cancel(job_id, by="the agent (job_stop)", keep=bool(keep))
    return {"id": j["id"], "state": j["state"], "detail": j.get("detail")}


# ---------------------------------------------------------------------- evals and versions


def _project_root(state) -> str | None:
    """The project folder, so the evaluator reads that project's opentrain.json settings (kernel/settings)."""
    from opentrain.kernel.settings import project_root

    return project_root(state)


def evaluate_in_process(state: Path, version: str, run_id: str | None, job: JobContext | None = None,
                        where: str = "local", tf: Any = None) -> Any:
    """Run the evaluator as its own process; only scores come back. ``tf``: the chat's Trainfile, whose trainer
    and base model the evaluator uses (else the project's)."""
    import json
    import subprocess
    import sys

    argv = [sys.executable, "-m", "opentrain.evals.process", "--state", str(state), "--version", version]
    if run_id:
        argv += ["--run", run_id]
    if tf is not None:
        argv += ["--trainer", tf.trainer, *(["--base-model", tf.base_model] if tf.base_model else []),
                 "--serve-gpu", tf.serve_gpu or "auto"]
    import os
    import threading

    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
                            env={**os.environ, "OPENTRAIN_EVAL_WHERE": where,
                                 **({"OPENTRAIN_PROJECT_ROOT": root} if (root := _project_root(state)) else {})})
    tail: list[str] = []

    def pump() -> None:  # the evaluator's progress lines reach the job log as they happen
        for line in proc.stderr or []:
            line = line.rstrip()
            tail.append("evaluator diagnostic" if line and not line.startswith("OPENTRAIN_PROGRESS ") else "")
            tail[:] = tail[-100:]
            if job is not None and line.startswith("OPENTRAIN_LOG "):
                job.log(line[len("OPENTRAIN_LOG "):])
                tail[-1] = ""
                continue
            if job is not None and line.startswith("OPENTRAIN_PROGRESS "):
                try:
                    job.record_experiment(json.loads(line[len("OPENTRAIN_PROGRESS "):]))
                except ValueError:
                    pass
            # Arbitrary stderr may include sealed task content. Only reduced,
            # content-free snapshots cross back into the server's event stream.

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    import time as _time

    while proc.poll() is None:  # the evaluator prints one JSON line at the end, so stdout cannot fill up
        if job is not None and job.cancel_event.is_set():
            import signal

            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            job.check()
        _time.sleep(1)
    out = proc.stdout.read() if proc.stdout else ""
    reader.join(timeout=5)
    err = "\n".join(tail)
    try:
        result = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    except ValueError:
        result = {}
    if proc.returncode == 2 and result.get("error"):
        raise ToolError(result["error"])
    if proc.returncode != 0 or not result:
        raise ToolError(f"the evaluator failed (exit {proc.returncode}): {(err or '').strip()[-400:]}")
    return result


def _against_base(state: Any, version: str, r: dict) -> str:
    """The base's and this version's passes on the tasks both were graded on, as a fact ("" for the base itself)."""
    if version == "base":
        return ""
    try:
        from opentrain.web.api import version_scores

        base = version_scores(state, "base")
    except Exception:  # noqa: BLE001 - no base score is not an error here
        base = {}
    mine = {t["task_id"]: t["passed"] for t in r.get("per_task", []) if t.get("graded", True)}
    both = [t for t in mine if t in base and base[t].get("graded", True)]
    if not both:
        return "The base has no score on these tasks."
    pa, pb = sum(1 for t in both if base[t]["passed"]), sum(1 for t in both if mine[t])
    return f"On the {len(both)} tasks both were graded on: base {pa}/{len(both)}, {version} {pb}/{len(both)}."


def run_doctor(ctx: ToolContext, version: str | None = None) -> Any:
    """The run doctor on this chat's latest sampling, scoring and training: causes in its ranking (not a recommendation), their evidence and levers."""
    from opentrain.recipes import doctor

    signals, seen = doctor.gather(ctx.project, ctx.session_id, version)
    return doctor.report(doctor.diagnose(signals), seen)


def eval_request(ctx: ToolContext, version: str, where: str = "auto",
                 wake_on_attempts: str | int | None = None) -> ToolResult:
    need_model(ctx)
    srv = _server(ctx)
    wake = wake_setting(wake_on_attempts)
    state, run_id = ctx.project.state, srv.run.run_id
    where = _where(where, "base")
    step = _plan_step(ctx, "eval", about="base" if version == "base" else "version")
    fresh = None
    if srv.tf.trainer == "modal":  # the approved eval step covers the server it needs, a new one if the last was stopped
        from opentrain.recipes.backends import modal_backend

        fresh = modal_backend.allow_redeploy(srv.tf.base_model)

    def work(job: JobContext) -> Any:
        import contextlib

        if fresh:
            job.log(fresh)
        job.note(target=version, split="heldout", wake_on_attempts=wake)
        job.progress(None, f"scoring {version} on held-out tasks (evaluator process, {where})")
        stop = _metered(job, srv.tf, True)
        held = contextlib.nullcontext()
        if srv.tf.trainer == "modal":  # a stop from another chat refuses while this eval uses the shared server
            from opentrain.recipes.backends import modal_backend

            held = modal_backend.lease(srv.tf.base_model, str(state), job.job_id)
        try:
            with held:
                return evaluate_in_process(state, version, run_id, job, where=where, tf=srv.tf)
        finally:
            stop()

    def summary(r: Any) -> str:
        failed = [t["task_id"] for t in r.get("per_task", []) if not t["passed"]]
        head = (f"{version}: {r.get('passed')}/{r.get('tasks')} held-out tasks passed, median "
                f"{r.get('median_seconds')}s. Failed ids: {', '.join(failed[:20]) or 'none'}. ")
        return head + _against_base(state, version, r)

    job = _jobs(ctx).start_local(ctx.session_id, "eval", f"score {version} on held-out", work,
                                 run_id=srv.run.run_id, summarize=summary)
    _plan_link(ctx, step, job)
    return _started(job, f"scoring {version}", ctx, attempts=wake)


def version_propose(ctx: ToolContext, version: str) -> Any:
    from opentrain import scope
    from opentrain.evals.registry import Registry
    from opentrain.kernel.integrity import provenance

    srv = _server(ctx)
    if (v := next((v for v in Registry(ctx.project.state).versions() if v.version == version), None)) and scope.others_version(v):
        raise ToolError(f"{version} is another chat's model: only that chat, or the person on its page, decides on it")
    held = _dataset_evidence(ctx.project.state, version)
    if held:
        from opentrain.data.tasks import HeldoutStore

        if not HeldoutStore(ctx.project.state).ids():
            raise ToolError(f"version_propose is the gate on sealed coding tasks, and this project has none; "
                            f"{version} has held-out evals on {', '.join(held)}, which the dataset gate reads: "
                            f"dataset_promote version={version} on=<one of them>")
    flags = provenance(ctx.project.state, version, srv.tf.base_model, ctx.project.store)
    if flags:
        Registry(ctx.project.state).record_gate(version, "rejected: " + "; ".join(flags), {"provenance": flags})
        srv.run.add("gate", promote=False, version=version, reasons=flags, regressions=[], fixed=[],
                    summary={"provenance": flags})
        return {"promoted": False, "reasons": flags, "note": "integrity checks failed (see reasons), so the gate "
                                                             "cannot promote this version; fix what the reasons "
                                                             "name, then train and score a new version"}
    return _refuse(srv.t_version_propose)(version)


def _dataset_evidence(state: Path, version: str) -> list[str]:
    """The datasets ``version`` has held-out evals on, under any name it is recorded under."""
    from opentrain.evals.datasets import _records
    from opentrain.evals.registry import Registry, version_of

    if not (state / "models" / "registry.json").exists():
        return []
    names = Registry(state).names_map()
    who = names.get(version, version)
    return sorted({r["dataset"] for r in _records(state) if r.get("split") == "heldout"
                   and (version_of(r, names) or r.get("target")) == who})


def version_register(ctx: ToolContext, source: str, base_model: str | None = None, kind: str = "auto",
                     dataset: str | None = None, data: list[str] | None = None,
                     scored_as: list[str] | None = None) -> Any:
    from opentrain.kernel.tools.paths import guard, resolve

    files = [resolve(ctx.project, f) for f in data or []]
    for f in files:
        guard(ctx.project, f)
    names = [str(n) for n in ([scored_as] if isinstance(scored_as, str) else scored_as or [])]
    src = (source or "").strip()
    here = resolve(ctx.project, src) if src and not src.startswith(("/vol/", "/adapters/", "modal-volume://",
                                                                    "hf://", "http")) else None
    if here is not None and here.is_dir():  # a folder in the project, registered as it is
        guard(ctx.project, here)
        names, src = [src, *names], str(here)
    return _refuse(_server(ctx).t_version_register)(src, base_model, kind, dataset, [str(f) for f in files], names,
                                                    ctx.session_id)


def versions(ctx: ToolContext) -> Any:
    from opentrain import scope
    from opentrain.evals.registry import Registry
    from opentrain.serve.serving import live_version

    reg = Registry(ctx.project.state)
    cur = reg.current()
    return {"current": cur.version if cur else None, "pinned": live_version(ctx.project.state),
            "versions": [{"version": v.version, "decision": v.decision, "base_model": v.base_model,
                          "backend": v.backend, "run_id": v.run_id} for v in scope.own_versions(reg.versions())]}


def version_use(ctx: ToolContext, version: str) -> Any:
    from opentrain.evals.registry import Registry, RegistryError
    from opentrain.serve.serving import use_version

    if version == "previous":
        v = Registry(ctx.project.state).revert("reverted by the train agent")
        return {"current": v.version if v else None}
    if version != "current":
        reg = Registry(ctx.project.state)
        try:
            v = reg.get(version)
        except RegistryError as exc:
            raise ToolError(str(exc)) from None
        # serving is what the gate decides: only a promoted version, or one that was live before (a rollback)
        if v.decision != "promoted" and not reg.was_live(version):
            raise ToolError(f"{version} is not promoted (the gate said: {v.decision or 'nothing yet'}), so it "
                            "cannot be served as opentrain/current. Run it through the gate (version_propose), "
                            "or ask the person to switch it themselves (`opentrain model use`)")
    use_version(ctx.project.state, None if version == "current" else version, why="set by the train agent")
    return {"serving": version}


def export(ctx: ToolContext, out: str = "opentrain-export", version: str | None = None,
           push_to: str | None = None, public: bool = False) -> Any:
    from opentrain.data.export import export as do_export
    from opentrain.data.export import push_weights

    if push_to and not version:
        raise ToolError("push_to needs a version: name the version whose weights go to Hugging Face")
    p = Path(out).expanduser()
    p = p if p.is_absolute() else ctx.project.directory / p
    try:
        m = do_export(ctx.project.state, p, include_heldout=False, run_id=tf_run_id(ctx), version=version)
    except (ValueError, KeyError, ImportError) as exc:
        raise ToolError(f"could not export {version}'s weights: {exc}") from None
    except Exception as exc:  # noqa: BLE001 - the registry or Modal refused: say what and stop
        raise ToolError(f"could not export: {type(exc).__name__}: {exc}") from None
    res = {"out": str(p), **{k: m[k] for k in m if k in ("tasks", "examples", "files", "weights")}}
    if push_to:
        try:
            res["pushed"] = push_weights(Path(m["weights"]["folder"]), push_to, private=not public)
        except Exception as exc:  # noqa: BLE001 - the export stands; the upload is what failed
            res["push_error"] = f"{type(exc).__name__}: {exc}"
    return res


def tools() -> list[Tool]:
    from opentrain.kernel.worklist import STATUSES

    S = schema
    ids = {"type": "array", "items": {"type": "string"}}
    T = lambda *a, **k: Tool(*a, group="train", **k)  # noqa: E731
    return [
        T("status", "Policy (Trainfile), spend (this chat and the project), task counts, what is live, recent "
          "versions and runs still going.", S(), status),
        T("init", "Write a Trainfile for this project (only when none exists and the person wants one; nothing "
          "needs one). Pass only what they chose. Paid work still waits for the person's go-ahead on the plan.",
          S({"goal": {"type": "string", "description": "only for the command line's built-in recipes (speed, fix, "
                                                      "cost); leave it out: a chat's goal is recorded with `status goal`"},
             "trainer": {"type": "string"}, "base_model": {"type": "string"}, "heldout": {"type": "string"}}),
          init, changes_state=True),
        T("goal_set", "Record this chat's goal: what the model should get better at, in the user's words. Each chat "
          "has its own goal; the Trainfile (trainer, limits) is shared by the project and has none.",
          S({"goal": {"type": "string"}}, ["goal"]), goal_set, title=lambda a: a["goal"][:60], changes_state=True),
        T("problem_report", "Report a problem with OpenTrain or its environment. For example a tool that "
          "fails without saying why, a description that does not say what a call needs, a credential that does "
          "not work, a run or eval result that looks wrong.",
          S({"kind": {"type": "string", "enum": list(PROBLEMS)},
             "seen": {"type": "string", "description": "what you called, what came back, what you expected"},
             "tool": {"type": "string", "description": "the verb and action involved, e.g. eval dataset"},
             "job_id": {"type": "string"}}, ["kind", "seen"]),
          problem_report, title=lambda a: a.get("kind", "")),
        T("trainer_set", "Set where this chat trains (trainer: modal, runpod, fireworks, tinker, river, local), its base "
          "model and its GPUs. base_model: a Hugging Face id (org/name) within the project's allowed "
          "models; serve_gpu serves it for scoring and use (a deployed Modal server moves onto it now and restarts), "
          "train_gpu trains it. Only this chat changes: the Trainfile's defaults and gate stay. said: the person's "
          "own words choosing base_model, quoted from their message; only then is the model theirs and fixed, else "
          "the recipe may replace it.",
          S({"trainer": {"type": "string"}, "base_model": {"type": "string"}, "said": {"type": "string"},
             "serve_gpu": {"type": "string", "description": "a GPU name or fallback list: L4, A10, L40S, A100-40GB, "
                           "A100-80GB, H100, H200, B200 (e.g. 'L40S or H100'); 'auto': unset (the GPUs that hold it, highest published peak first)"},
             "train_gpu": {"type": "string", "description": "the same names, for training; an H100 on Modal is that "
                           "GPU exactly; 'auto': unset (every GPU that holds the run, shown with its minutes and $, by published peak until two are measured, then by measured $ x minutes)"}}), trainer_set,
          title=lambda a: " ".join(x for x in (a.get("trainer"), a.get("base_model"), a.get("serve_gpu"),
                                               a.get("train_gpu")) if x), changes_state=True),
        T("model_search", "Search every base model on the Hugging Face Hub, each with its size and how it trains on "
          "this chat's trainer. Originals (built by their org on its own repo) and repos of unknown lineage by "
          "default; finetunes=true adds community fine-tunes. "
          "kind: language (default), ranking (rerankers), embedding, classification, speech or vision. "
          "query: words in the id (empty: the most downloaded), also searched in model cards: by_card lists models "
          "whose card says it (a fine-tune built for this task, and the base it was built on); author: one org; "
          "sort: downloads, likes, trending or updated; max_b: largest size in billions; trainer: ask about another.",
          S({"query": {"type": "string"}, "author": {"type": "string"}, "sort": {"type": "string"},
             "finetunes": {"type": "boolean"},
             "kind": {"type": "string", "enum": ["language", "ranking", "embedding", "classification", "speech",
                                                 "vision"]},
             "max_b": {"type": "number"}, "limit": {"type": "integer"}, "trainer": {"type": "string"}}, []),
          model_search, title=lambda a: "models: " + (a.get("query") or a.get("author") or "most downloaded")),
        T("backends", "Trainer backends: whether each can run here, which methods its loop runs, and whether it "
                      "trains the base model. Also which recipe settings each applies per method, and other "
                      "frameworks that run there (TRL, Unsloth, ART, SkyRL on modal: pick one with settings "
                      "{\"framework\": name}), each with the runs it has measured on this machine.", S(),
          backends),
        T("record_query", "Past runs: triggers, data, recipes, spend, scores, gate decisions.",
          S({"run_id": {"type": "string"}, "last": {"type": "integer"}}), record_query),
        T("tasks_mine", "Background run: build verified tasks from the user's sessions (verifiers certified by controls), then "
          "split held-out by date.", S({"include_repairable": {"type": "boolean"}}), tasks_mine),
        T("tasks_list", "Training tasks (never held-out ones).", S({"family": {"type": "string"}}), tasks_list,
        verbatim=True),
        T("task_show", "One training task: instruction, test command, controls, folder.",
          S({"task_id": {"type": "string"}}, ["task_id"]), task_show, verbatim=True),
        T("task_add", "Register a task folder you built or repaired (Harbor layout). The server runs its controls "
          "and refuses it unless the reference passes and doing nothing fails.",
          S({"folder": {"type": "string"}}, ["folder"]), task_add, changes_state=True),
        T("tasks_lint", "Background run: re-run every stored verifier's controls on this machine (slow: minutes per ten "
          "tasks). Ids and reasons of broken ones when it ends.", S(), tasks_lint),
        T("run_doctor", "Diagnose this chat's latest sampling, eval and training from what was recorded: the likely "
          "causes, ranked (not a recommendation), each with its evidence and levers. Each lever says its trade-off. It reads how attempts ended, "
          "tool-call errors, loops in the trajectories, sealed scores against the base with a confidence interval, "
          "flaky verifiers, the run's state and spend; each cause has a kind (setup, format, budget, data, overfit, "
          "noise, verifier, infrastructure). Free: no model call.",
          S({"version": {"type": "string", "description": "the scored version to compare with the base (default: "
                                                          "the latest one scored in this chat)"}}), run_doctor),
        T("tasks_generate", "Background run: short coding tasks from one of the person's "
          "repos, all at one commit so one environment serves them. levels (default \"1,2\"): 1, bugs made in "
          "functions its tests cover (flip a comparison, drop a line, return None ...; half show the failure output, "
          "a quarter hold two bugs in one file); 2, small real commits (at most 3 non-test Python files and 60 added lines) "
          "from the last 300 undone at HEAD, the instruction being the person's session request or the commit "
          "message plus the tests that check it. Each kept only when its own tests pass clean three times and fail "
          "with it on an assertion. limit: tasks per level; minutes: time cap (default 10). Files the sealed eval "
          "uses are left alone. Python repos with pytest; no model, no cost.",
          S({"repo": {"type": "string", "description": "path of a local clone"}, "limit": {"type": "integer"},
             "commit": {"type": "string"}, "levels": {"type": "string"}, "minutes": {"type": "number"}}, ["repo"]),
          tasks_generate),
        T("tasks_pick", "Seal the eval, after the training data is built from every trace. A task whose answer the "
          "training data already holds (its session, or most of its added lines) stays in training. n: how many to seal. levels "
          "\"1,2\": up to n from generated bugs and small commits undone at HEAD (47% from small commits), one per "
          "function, files spread; then training tasks that copy a sealed one (the same function, or most of its "
          "answer's lines) are set aside, and those that only share a file are counted. No levels: mined tasks at "
          "the default tier mix (15% easy, 70% medium, 15% hard), newest first. Says what is short. dry_run=true only reports. Free; no model.",
          S({"n": {"type": "integer"}, "dry_run": {"type": "boolean"}, "levels": {"type": "string"}}, ["n"]), tasks_pick,
          changes_state=True),
        T("tasks_teach", "Background run: a teacher model attempts training tasks k times each in pi, in each task's own "
          "container, as the eval runs it, graded by the task's tests. Passing attempts are saved as training traces "
          "(`run build` takes them); each task gets solved k'/k, and one the teacher never solves is marked "
          "unsolvable. Before `tasks pick`, it also checks the eval candidates (the tasks the pick would seal for "
          "eval_n, with a margin) for solvability only: their attempts are graded and deleted, never kept; an "
          "unsolvable one is marked (meta `unsolvable`) for the eval pick to leave out. Sealed tasks are refused. "
          "teacher: auto (default: claude when an Anthropic key is set, else claude-code when a Claude subscription "
          "token is stored, else claude-local when Claude Code is installed on this machine, else it says what to "
          "set), claude (pi on the person's own Anthropic key, billed per token), anthropic/<model id>, claude-code "
          "(Claude Code in each task's container on a subscription token: no API charge, 3 attempts at a time, "
          "stops at the plan's limit and says how many were done; claude-code:<model id>), claude-local (the "
          "person's own signed-in Claude Code on this machine, on a fresh copy of each task, graded by its tests "
          "here: no token, nothing to ask, no API charge, Docker not needed; same plan limit; claude-local:<model "
          "id>, default sonnet), or modal:<Hugging Face id> (an open model served on their Modal account). "
          "estimate=true: the counts and the "
          "price only, free. Needs a `teach` step in the approved plan; its cost counts in the chat's spend.",
          S({"teacher": {"type": "string", "description": "auto (default), claude, anthropic/<model id>, "
                                                         "claude-code, claude-code:<model id>, claude-local, "
                                                         "claude-local:<model id>, or "
                                                         "modal:<Hugging Face id>"},
             "k": {"type": "integer", "description": "attempts per task (default 1)"},
             "task_ids": {**ids, "description": "only these training tasks (no eval candidates are checked then)"},
             "limit": {"type": "integer", "description": "most training tasks to teach, newest first (default 30)"},
             "eval_n": {"type": "integer", "description": "the eval size `tasks pick` will seal (default 15 with "
                                                         "levels, else 30): its candidates are checked, never "
                                                         "taught; 0 checks none"},
             "levels": {"type": "string", "description": "the levels `tasks pick` will seal from, e.g. \"1,2\" "
                                                         "; training tasks on those "
                                                         "candidates' files are not taught"},
             "where": {"type": "string", "description": "auto (default: Docker), docker, modal, daytona, e2b, ..."},
             "estimate": {"type": "boolean", "description": "only say what it would run and cost"},
             "gpu": {"type": "string", "description": "for a modal: teacher, the Modal GPU(s) to serve it on: one "
                                                     "name, a fallback list (\"H200 or H100\") or several for one "
                                                     "server (\"H200:2\"). Unset: the GPUs that hold it, from its "
                                                     "size on the Hub, highest published peak first. A GPU that "
                                                     "cannot hold it is refused before anything starts"}}),
          tasks_teach, permission=lambda a: []),
        T("tasks_prove", "Background run: prove training tasks again (the reference passes, doing nothing fails). `where`: auto "
          "(default: Docker when installed, else a fresh local box), local, docker, modal, daytona, e2b, runloop or ssh. "
          "Mining certified each task on this machine, which says nothing about a container; sampling there runs this "
          "check itself for tasks that never had it. Free locally and on docker; a cloud environment bills its own account.",
          S({"task_ids": {"type": "array", "items": {"type": "string"}}, "where": {"type": "string"},
             "limit": {"type": "integer"}}), tasks_prove),
        T("tasks_import", "Public coding task environments as training tasks: each task its own container, "
          "instruction, tests and reference solution. `dataset`: a Harbor registry name (swesmith, swe-gen-js, "
          "swebench_multilingual, swebenchpro, LiteCoder/LiteCoder-rl, ...; `harbor datasets list`), a local folder "
          "of Harbor tasks, any Hugging Face dataset of task rows (source huggingface; `data peek` it first), or task rows in any table "
          "(source kaggle with owner/name, or rows: a file, folder or archive here, a URL, s3:// or gs://). For "
          "rows, `mapping` says which column or template gives each part: id, instruction, image (a column or a "
          "template like \"swebench/sweb.eval.x86_64.{instance_id|replace:__:_1776_}\"), workdir (default /testbed), "
          "setup (commands run on the image, e.g. \"git checkout {instance_id}\"), reference (a diff column), "
          "reference_reverse, test_patch, fail_to_pass, pass_to_pass, test_command (with {tests}), timeout; the "
          "SWE-bench column names (problem_statement, patch, test_patch, FAIL_TO_PASS, docker_image, ...) are read "
          "without one. A wrong mapping fails its proof, never trains. `match`: comma-separated words, any of which a task's metadata, image or "
          "first line must contain (a language, a repo, a kind of work). `preview` true: what fits, free, nothing "
          "proved. Otherwise a run proves up to `limit` of them (spread over their repos) in `where` (docker or a "
          "cloud environment) and keeps the proved ones as training tasks: never sealed, for sampling, keep-what-"
          "passes and RL. Never import a benchmark you also report a score on.",
          S({"dataset": {"type": "string"}, "match": {"type": "string"}, "limit": {"type": "integer"},
             "where": {"type": "string"}, "preview": {"type": "boolean"},
             "names": {"type": "array", "items": {"type": "string"}, "description": "only these task folder names"},
             "source": {"type": "string", "enum": ["auto", "harbor", "folder", "huggingface", "kaggle", "rows"]},
             "file": {"type": "string", "description": "rows or kaggle: which table in a folder or archive"},
             "mapping": {"type": "object"}, "config": {"type": "string"}, "split": {"type": "string"},
             "rows": {"type": "integer", "description": "Hugging Face: rows to read (default 300)"},
             "rows_where": {"type": "string", "description": "Hugging Face: a dataset-viewer row filter"}},
            ["dataset"]), tasks_import,
          permission=lambda a: [("download", f"task dataset {a['dataset']}")], changes_state=True),
        T("plan_set", "Set this chat's plan: one step per paid or long run of the recipe you chose, in order; the "
          "person approves it once. Each step is {id?, kind: sample_base|sample_version|eval|train|prompt|ladder|teach|rewrite|command|serve|sample_frontier, "
          "label (a few words: what this step does in this recipe; title also works), note?, estimate_usd, minutes, "
          "then?, needs?, about?, priced_after?, approves?, "
          "data? (what the step learns from, by name: datasets, files, task ids, or tasks / traces for all here; name data "
          "that does not exist yet too: its review then waits for it instead of reading unrelated data), "
          "models? (models you picked for it: [{id, released?, why?}]; the plan shows each one's release date, the Hub's "
          "own where it knows it), "
          "method? (train steps: what it trains with, default the chat's recipe), rungs? (ladder steps), "
          "implements? (command steps: which parts of the filed design it runs: method, data, eval), "
          "script_why? (a command step that trains: what `run dataset` cannot do for it)}. Training is a train step, "
          "run with `run dataset`: a command step that trains with a method it has is planned as one, unless "
          "script_why says why it needs its own script. "
          "`about` (eval and command steps): base (the untrained model) or version (a trained or prompt version); left "
          "out, an eval before any training step is the base and one after it a version. Before the recipe files, "
          "only steps that measure the unchanged base plan: eval, sample_base, or command with about: base. `priced_after`: the step whose "
          "result prices this one (leave estimate_usd out): when it comes due, the person is asked once with the "
          "real price. `approves`: what else approving this step allows, by name: promote (put a version live), "
          "serve (change what opentrain serve answers), publish owner/name or publish public owner/name (upload "
          "weights to Hugging Face); without it each of those asks the person when it comes. "
          "`needs`: what the step needs that OpenTrain cannot infer, by name "
          "(docker, modal, runpod, an ssh box, anything); a train step's trainer and where tasks run are added for "
          "you. Every need is checked when the plan is set (`readiness` in the result): ready, later (you set it "
          "up yourself after approval, not the person), you (only the person can give it: a key, a sign-in) or "
          "unknown (check it before its step). Build the plan from what is ready or can be set up; never put "
          "setup chores in front of the person before they approve. `then` (optional): what you expect to do after the "
          "step, up to 4 {if: a result you could see, next: what you expect to do}; the page shows it to the person "
          "and nothing holds you to it. `goal`: its first sentence is the plan's title, so make it "
          "one short line (under 80 characters) that names the run; then what the person wants, folding in every "
          "correction so far; `brief`: the spec as four short lines the page shows as rows under the title: "
          "{for: what will call the model and on what, data: what it learns from (source, typical and longest "
          "length), limits: what it must fit and why, done: good enough, in terms they could check by hand, target: "
          "optional: {score, metric} for an absolute aim (what a recipe ladder stops at), {over_base, metric} for one "
          "relative to the base model's score (resolved once the base is scored), metric: the name the frozen test "
          "records, test: which frozen test, direction: lower for latency, size or cost, or words}; "
          "`assumes`: up to 5 short lines you took for granted (each one a click for the person to correct); `change`: "
          "on a revised plan, what changed and why, in a line. Where the chat filed a recipe design, the plan shows "
          "how its steps differ from it (`differs` in the result: method, base model, data recipe, designed parts "
          "left out); `differs_why`: the reason, in a line, shown beside them. The person sees "
          "it live beside the chat, can drop steps, and approves it once; until then nothing paid runs, and a "
          "dropped step cannot run. Setting it again replaces it and needs a new approval. Free steps (import, "
          "mining, building data) are not part of it. A plan with a training step also starts a review of its data by a "
          "separate agent (free checks): its verdict shows on the plan and reaches you as a reminder. A training step "
          "started before the verdict is held back once; the same call again goes ahead.",
          S({"recipe": {"type": "string"}, "goal": {"type": "string"}, "change": {"type": "string"},
             "brief": {"type": "object", "properties": {
                 **{k: {"type": "string"} for k in ("for", "data", "limits", "done")},
                 "target": {"type": ["object", "string"], "properties": {
                     "score": {"type": "number"}, "over_base": {"type": "number"},
                     "metric": {"type": "string", "description": "the name the frozen test records it under: "
                                "pass_rate or mean_score for a per-row test, a scorer test's own metric"},
                     "test": {"type": "string"}, "direction": {"type": "string", "enum": ["higher", "lower"]},
                     "unit": {"type": "string", "description": "the unit score/over_base are in, as the test states "
                              "it (a per-row test: fraction); compared only when it is the test's"},
                     "text": {"type": "string"}}}}},
             "assumes": {"type": "array", "items": {"type": "string"}}, "differs_why": {"type": "string"},
             "steps": {"type": "array", "items": {"type": "object"}}}, ["recipe", "steps"]), plan_set,
             changes_state=True),
        T("plan_approve", "Approve the plan for the person when their reply to it means go ahead, in any words "
          "('sounds good', 'yes', 'perfect, run it'). Not when they ask for a change, ask a question, or answer "
          "something else: change the plan (plan set) or answer. "
          "`quote`: their words that say go, copied exactly from that reply (at least two words, or their whole "
          "reply); the server checks it is theirs. `skip`: steps (ids or labels) the reply said to drop, as "
          "the plan's checkboxes in Live would.",
          S({"quote": {"type": "string"}, "skip": {"type": "array", "items": {"type": "string"}}}, ["quote"]),
          plan_approve, changes_state=True),
        T("plan_limit", "The most this chat may spend: nothing starts that would pass it, and running work stops when it is "
          "reached. Set it as soon as they give one ('$20 max', 'keep it under 50'), with "
          "`quote`: their words. Lowering is immediate; raising or removing it (`usd` left out) asks the person "
          "on a card only they answer. No limit unless they give one.",
          S({"usd": {"type": "number"}, "quote": {"type": "string"}}, []), plan_limit, changes_state=True),
        T("plan_item", "Record what happened to an item of this chat's work list (what the filed recipe proposed "
          "and its delivery step; `plan show` lists them). Runs set statuses themselves: give a paid call "
          "`item: <id>` and its item runs, then is scored (a recorded eval), done (succeeded, no eval) or failed "
          "with the run; a run is bound only by `item`, never by its name. The delivery step closes when its run's "
          "version is registered or shipped. Set any status yourself; not_run, deferred, replaced, inconclusive "
          "and failed take a one-sentence `reason`; `evidence` refs are optional. scored needs a recorded eval or "
          "a succeeded run behind it. `built`: what you actually built (\"598 rows, 1 epoch\"), shown beside the plan's numbers. "
          "`outcome`: won, lost, kept...; a loss `against` an eval within noise is recorded as inconclusive. `id` can also "
          "be a plan step whose run ended without its outcome being seen (its log ends in an error, or detached work "
          "stopped): done or failed is then what you judge of it from its output.",
          S({"id": {"type": "string"}, "status": {"type": "string", "enum": list(STATUSES)},
             "reason": {"type": "string"}, "evidence": {"type": "array", "items": {"type": "string"}},
             "by": {"type": "string"}, "outcome": {"type": "string"}, "against": {"type": "string"},
             "built": {"type": "string"}},
            ["id", "status"]), work_item, changes_state=True),
        T("plan_file", "Put a run of this chat on the plan step it is for, running or ended: when it is on no step yet, or on "
          "the wrong one. The board and the plan follow at once. Naming the step as you start a run (`item: <step id>`) "
          "makes this unnecessary.",
          S({"job": {"type": "string"}, "step": {"type": "string", "description": "the step's id, from `plan show`; none when it is for no step"}},
            ["job", "step"]), plan_file, changes_state=True),
        T("plan_end", "End this run yourself, with `reason`: what you judged from the evidence (in your own words). "
          "OpenTrain stops waking you after the plan is done; work you start later reopens the run. A reply in words "
          "does not end the run, so when the person asks you to stop, this is what stops it, with `person_asked` true "
          "(only when they did). A run they gave a time limit goes on to it unless they asked or you say the goal is met "
          "and checked (`goal_met` true): then it ends, and work still going is stopped. Whether it is met is your "
          "call; what the record says of the plan's target comes back with it.",
          S({"reason": {"type": "string"}, "person_asked": {"type": "boolean"}, "goal_met": {"type": "boolean"}},
            ["reason"]), work_end, changes_state=True),
        T("plan_show", "This chat's plan as it stands: each step's state, run, estimate, cost so far and result, "
          "whether it is approved, and the totals. A step's state is what all its runs come to (`all_runs`); `others`: what runs "
          "outside the steps. States: planned, skipped, ready, running, succeeded, failed, cancelled.", S(), plan_show,
          max_output=MAX_OUTPUT + 3 * (SHOWN + 100) // 2),
        T("sample_run", "Background run: attempt training tasks n times each, several at once, each in its own history-free box, "
          "then verify every attempt by the task's tests. teacher: base (the default: the untrained base model), a trained "
          "version id (v1, v2: a keep-what-passes round on its own passes), or frontier (the user's Claude Code/Codex: no "
          "dollars, but it counts against their plan's limits). "
          "where: auto (pi in each task's own container on Docker when available, else the local box), local, or a "
          "cloud Harbor environment (modal, daytona, e2b, ...) for many attempts at once. Metered in the chat's spend. "
          "In a container each task's own controls run there first, once per task (no model): one whose reference "
          "answer fails there, or that passes with nothing done, is set aside and named; check_tasks=false skips it.",
          S({"task_ids": ids, "n": {"type": "integer"},
             "teacher": {"type": "string", "description": "base (default), a version id like v1, or frontier (counts against the person's plan limits)"},
             "where": {"type": "string", "description": "auto (default), local, docker, modal, daytona, e2b, runloop, ssh"},
             "check_tasks": {"type": "boolean", "description": "default true: set aside tasks that do not work where they run"},
             "wake_on_attempts": {"type": ["string", "integer"], "description": "what wakes you before it ends: first (the default: once the first wave of attempts has finished), a number N (each time another N have finished), or none"}}),
          sample_run, permission=lambda a: []),
        T("rl_update", "Background run: one RL update from one batch of the model's own attempts (`sample`: the id sample_run returned), "
          "trainer modal or tinker. Each attempt scores 1 passed / 0 not by its task's tests, less its task's mean; "
          "tasks whose attempts all agree carry no signal. The update starts from the model that made the attempts "
          "(the base, or that version with its optimizer) and is registered as a new version. updates: small optimizer steps, a task's attempts together "
          "(default one per task); from a fresh optimizer they ramp up (warmup: over this many, 0 for none). learning_rate: 4e-5 unless set (reported as defaulted). "
          "timeouts: an attempt that ran out of time counts as a fail (fail, default: stalling to the cap is "
          "penalised) or is left out (skip: the cap is tight for the task), for all or per task {task_id: fail|skip, "
          "'*': ...}. summarised: an attempt whose agent ran out of context and summarised it is trained on window by "
          "window, each as the model was sent it (train, default), or left out (skip). "
          "efficiency: up to this much less reward for long passes. Needs the plan's train step.",
          S({"sample": {"type": "string", "description": "the id sample_run returned, whose attempts to learn from"},
             "learning_rate": {"type": "number"}, "updates": {"type": "integer"},
             "timeouts": {"description": "fail (default) or skip; or per task {task_id: fail|skip, '*': ...}"},
             "summarised": {"type": "string", "enum": ["train", "skip"]},
             "efficiency": {"type": "number"}, "warmup": {"type": "integer"}, "lora_rank": {"type": "integer"},
             "max_tokens": {"type": "integer"},
             "gpu": {"type": "string", "description": "Modal GPU for the update; unset: the GPUs that hold it, by published peak until two are measured, then by measured $ x minutes"}},
            ["sample"]),
          rl_update, permission=lambda a: []),
        T("attempt_show", "One saved attempt on a training task (the last, or `index`). It shows passed or not, how it ended "
          "(finished, stopped, out_of_tokens, max_steps, timed_out, model_error, crashed), the error, its settings, "
          "the patch and its last steps.",
          S({"task_id": {"type": "string"}, "index": {"type": "integer"}}, ["task_id"]), attempt_show, verbatim=True),
        T("recipe_set", "Write this run's recipes as you mean them: `data` (what the training set is made of and "
          "why) and/or `training` (how the model learns). data: a short name, the sources, what is left out and "
          "why, the size you aim for; training: name, method, base model, the settings that matter and why. `data.recipe` is the data "
          "recipe's steps, which training then uses: {preset} (a dataset: clean, graded, teacher_checked) or "
          "{filters: [dedup, near_dedup:0.9, decontaminate, format, min_chars:N, max_chars:N, grader, teacher, "
          "rejection:<train eval ids>], mix: {dataset: weight; traces: the person's agent sessions}, upsample, seed}. "
          "The source with the fewest rows for its weight sets the mix's size (the result says which); upsample: "
          "true repeats its rows instead of cutting the others. "
          "Changing the method, settings or data recipe of a designed recipe makes a variant of it (scored on its "
          "own; the Live page shows it). Each chat is one run with "
          "its own recipes; set them when you choose them and again when you change them. What run dataset, data_build and "
          "job_start actually used is recorded beside them by those tools, with the recipe's hash.",
          S({"data": {"type": "object", "description": "e.g. {name, why, sources, leave_out, aim, recipe}"},
             "training": {"type": "object", "description": "e.g. {name, why, method, base_model, settings}"}}),
          recipe_set, title=lambda a: "recipes", changes_state=True),
        T("recipe_skip", "Go without OpenTrain's research, only when the person said so: `quote` is their words in "
          "this chat, or the option they picked on a card, word for word. Until a recipe is filed, a plan that trains and every run that trains are held; "
          "this lifts that hold (and stops a design that runs). What they meant is read from the chat, so words about "
          "something else are refused. Never on your own judgment, except in "
          "autonomous mode after a design ended without a recipe: then without a quote.",
          S({"quote": {"type": "string"}}, []), recipe_skip, title=lambda a: "go without research",
          changes_state=True),
        T("data_build", "Build the training set from verified passes and imported sessions. "
          "SFT can use imported sessions without mined tasks: task_ids=[] selects traces only. Per task, the shortest verified pass from each model that passed it "
          "(the teacher's, and a trained version's own from a sampling round), plus "
          "imported trace examples (traces: auto|all|themes|none). Trace examples are scored 0 to 1 on evidence "
          "the work was good (its lines survived in the repo, checks passed, what the person said next; "
          "traces_score): auto keeps those at or above recipe traces.min_score (default 0.5), best first, plus any "
          "the person chose in Live's data; all keeps every one. Trace examples that touch a sealed task's work, or "
          "come from its session, are left out. Every example is written in pi's own format. "
          f"recipe: {{preset}} names a proven data recipe ({', '.join(PRESETS)}; the "
          "Recipes page lists them), and any other key given changes that part of it; or spell one out: "
          "{filters: [dedup, decontaminate, drop_tool_loops, max_turns:N, max_chars:N, edits_only], "
          "mix: {attempts: w, traces: w, public: w}, upsample, traces: {min_score, top}, seed}; default filters dedup, "
          "decontaminate, drop_tool_loops, max_turns:80. The result says what each step dropped and why, and the "
          "recipe's hash.",
          S({"task_ids": ids, "traces": {"type": "string", "enum": ["auto", "all", "themes", "none"]},
             "recipe": {"type": "object", "properties": {"preset": {"type": "string", "enum": list(PRESETS)},
                                                         "filters": {"type": "array", "items": {"type": "string"}},
                                                         "mix": {"type": "object"}, "seed": {"type": "integer"},
                                                         "upsample": {"type": "boolean"},
                                                         "traces": {"type": "object", "properties": {
                                                             "min_score": {"type": "number"},
                                                             "top": {"type": "integer"}}}}}}),
          data_build, changes_state=True),
        T("train_estimate", "Estimated cost of training on the current data, what would be uploaded, this chat's "
          "spend so far. "
          "On modal and runpod, `hardware.options`: minutes and dollars, start-up included, on each GPU that holds "
          "the run, by published peak until two are measured, then by measured $ x minutes (a measured GPU both slower and dearer than another measured one after those), each marked measured (a smoke run or earlier run of the same "
          "model and settings on that GPU) or estimated; `starts_on`: where it runs unless you pass gpu=.",
          S({"epochs": {"type": "integer"}, "lora_rank": {"type": "integer"},
             "gpu": {"type": "string", "description": "The GPU to train on, exactly: one name or a fallback list "
                     "(L4, A10, L40S, A100-40GB, A100-80GB, H100, H200, B200; 'H100 or H200'). When the person names a GPU, pass it: "
                     "on Modal an H100 is pinned, never upgraded. Otherwise yours to choose: the quote lists each GPU that "
                     "holds the run with its $/h and its time and $ range. Left out: the chat's `train gpu`, else "
                     "the GPUs that hold the run, by published peak until two are measured, then by measured $ x minutes."},
             "max_tokens": {"type": "integer", "minimum": 2, "description": "longest training example, in tokens (at most the base model's context); default: the trainer's usual length, or the full context for Inkling models on tinker"}}), train_estimate),
        T("job_start", "Launch training on the Trainfile's trainer and base model: a `train` step of the approved "
          "plan (it uploads the built examples, scrubbed). Returns at once; the run reports back. Before it: the pre-flight is in the plan step (model, data and split, input length, metric, where it runs, minutes with the cold start, cost)."
          " smoke=true runs it cut short: about 5 steps on the same GPU, batch and sequence length (only the length "
          "shrinks); it reports seconds per step and the first losses, and prices later runs of the same model and "
          "settings. The result names every setting filled by a default rather than chosen.",
          S({"epochs": {"type": "integer"}, "lora_rank": {"type": "integer"}, "learning_rate": {"type": "number"},
             "smoke": {"type": "boolean"}, "gpu": {"type": "string", "description": "The GPU to train on, exactly: one name or a fallback list "
                     "(L4, A10, L40S, A100-40GB, A100-80GB, H100, H200, B200; 'H100 or H200'). When the person names a GPU, pass it: "
                     "on Modal an H100 is pinned, never upgraded. Otherwise yours to choose: the quote lists each GPU that "
                     "holds the run with its $/h and its time and $ range. Left out: the chat's `train gpu`, else "
                     "the GPUs that hold the run, by published peak until two are measured, then by measured $ x minutes."},
             "max_tokens": {"type": "integer", "minimum": 2, "description": "longest training example, in tokens, as in train_estimate; give the same value to both"}}),
          job_start, permission=lambda a: []),
        T("jobs", "List runs (mining, sampling, scoring, training).", S({"active_only": {"type": "boolean"}}), jobs_list),
        T("training_runs", "This chat's training runs, newest first. A run is one attempt at a model: its smoke run, "
          "tries, resumes, merge and scoring together. Each line has its model, its score against the base on the same "
          "test, cost and the ids of its pieces, as the person sees them.", S(), training_runs),
        T("job_status", "One run's state, progress, cost and result. A sampling or scoring run also gives "
          "`attempts`: how many finished and how each ended (passed, failed, timed_out, ...), minutes against the "
          "attempt limit, tokens in and out, how long the running ones have gone, and `server`, its model server's "
          "own load (requests running and waiting, KV cache use, output and prompt tokens/s, prefix cache hits). "
          "Its result wakes you with its report when it ends.", S({"job_id": {"type": "string"}}, ["job_id"]),
          job_status),
        T("job_watch", "Set what wakes you while a sampling or scoring run's attempts are going, from now: first (once the next "
          "wave has finished), a number N (each time another N have finished), or none. Its end wakes you either way.", S({"job_id": {"type": "string"}, "wake_on_attempts": {"type": ["string", "integer"]}},
                               ["job_id", "wake_on_attempts"]), job_watch, changes_state=True),
        T("job_charts", "Look at the graphs the person sees for a run, as a picture with what they show as facts, and "
          "redraw them (`view`: all of its graphs, as you want them now). Any run, running or ended, a built-in "
          "training run too, as often as you like: a redraw uses every row already printed. Redraw when a graph does "
          "not answer its question, when the work changed, failed or started again (`start` counts the times it was "
          "run again; `jobs` brings in an earlier run's rows, over this one's or before them), or when a new "
          "question matters more. job_status `fields` lists what was printed.",
          S({"job_id": {"type": "string"},
             "view": {**VIEW, "description": "the graphs, in order; left out: only look"}}, ["job_id"]), job_charts),
        T("job_wait", "Wait for a run: until it ends, there is news of any of this chat's runs or a message from the "
          "person, or `timeout` seconds pass. Then returns what job_status returns for it (default 600, at most 900).", S({"job_id": {"type": "string"}, "timeout": {"type": "integer"}},
                                              ["job_id"]), job_wait),
        T("job_logs", "The last lines of a run's log.", S({"job_id": {"type": "string"}, "tail": {"type": "integer"}},
                                                         ["job_id"]), job_logs, verbatim=True),
        T("job_command", "In the background: run any command or script as a tracked run, or follow one already running (attach_pid). "
          "For example the user's own RL rollout, eval harness, training script, a Modal or cluster launch. Use it for "
          "anything long or paid that OpenTrain's own tools do not cover, never shell with nohup or &. It shows in "
          "Live and Runs with its log, progress and cost, job_stop ends the whole process group and the "
          "Modal apps it started, by id (cancel_command: the stop for any other provider), its cost counts in the chat's spend, and you are told when "
          "it ends. A paid one (cost_usd or usd_per_hour) must be an approved plan step of kind `command`. Progress: "
          "a line `OPENTRAIN_METRIC phase=<name> step=<n> total=<N>` it prints (with any other name=value numbers, "
          "charted), shown under its phase; other step lines in its output are shown as text, not as steps done; or "
          "progress_regex on its log lines (two groups done/total, or one group with `total`), or progress_files, a "
          "glob of files it writes, with `total`. log_path: a file it writes its log to, shown live. cost_command: when "
          "the bill can be read (a gateway's usage, the provider's CLI), the real cost replaces the estimate. The "
          "command runs with known crashes turned off (FlashInfer's sampler, DeepGEMM, hub kernels); a Modal image your script "
          "builds does not inherit that, so give it `.env(...)` with the same settings. Any model kind on a GPU: "
          "give gpu (and image, pip, apt as it needs) and the command is your entry point run on Modal; OpenTrain "
          "writes the Modal app, prices it, and you write only the script. That app runs detached: if this server "
          "restarts it keeps running and is followed again; if Modal starts its container again (a lost worker), "
          "you are told, $OT_ATTEMPT counts the starts and an entry that already ended is not run again. Every "
          "run gets an output folder, $OT_OUT (on Modal a volume folder that keeps what earlier starts saved; its "
          "small files come back here at the end). Write predictions there as "
          "predictions.jsonl, one {\"id\", \"answer\"} object a line per input item, for OpenTrain to score. A script that "
          "trains, merges or scores also writes outputs.json there: {\"model\": path or address of what it made, "
          "\"dataset\": path, \"scores\": [{\"metric\", \"value\", \"base\", \"higher_is_better\", \"rows\"}]}, each optional: "
          "that is how its model, data and scores get into its training run, where the person looks. "
          "Several can go at once; each one's end reaches you. Name its inputs and parent so the result traces "
          "back to its data and code. `view` is the graph the person watches: you design it, and nothing is drawn that "
          "you did not ask for. Decide what they should be able to see, have the script print those fields on "
          "OPENTRAIN_METRIC lines (text and file paths too, quotes around text with spaces or commas: `model=a words=22 secs=9.1 file=out/a_07.flac`), and "
          "draw them here.",
          S({"title": {"type": "string", "description": "a few words, shown in Live and Runs"},
             "view": {**VIEW, "description": "the graphs, in order: one or several, each with its own axes, marks and "
                      "layers. Nothing to draw: [{\"kind\": \"none\", \"note\": why}]. The run starts "
                      "whatever is wrong with them; jobs charts redraws them at any time"},
             "command": {"type": "string"}, "workdir": {"type": "string"},
             "cost_usd": {"type": "number", "description": "what you expect it to cost in all: the estimate the "
                          "person approves. Past it you and the person are told, and the run goes on"},
             "usd_per_hour": {"type": "number", "description": "for a cost that grows with time (a GPU): metered"},
             "expected_minutes": {"type": "number", "description": "how long you expect it to run; required for "
                                  "work a provider bills. Past it (and at 2x, 4x) you are told and must tell the "
                                  "person what it cost and whether it is still progressing. It is never stopped for it"},
             "until_stopped": {"type": "boolean", "description": "true for what has no end of its own (a page, a "
                               "server): nothing waits for it to finish"},
             "timeout_minutes": {"type": "number", "description": "a hard stop after this long. Left out, a Modal "
                                 "container (gpu=) stops at 6x expected_minutes (at least 1 h, at most 24 h) and "
                                 "other work runs until it ends or is stopped; a limit the person gave goes here"},
             "cost_source": {"type": "string", "description": "who bills it (modal, litellm, openai…)"},
             "method": {"type": "string", "description": "the training method the command runs, when it trains "
                        "(sft, rl or grpo, opd, rejection…): its measured cost is kept with runs of the same method, "
                        "model and GPU"},
             "progress_regex": {"type": "string"}, "progress_files": {"type": "string"}, "total": {"type": "integer"},
             "attach_pid": {"type": "integer"}, "log_path": {"type": "string"}, "cancel_command": {"type": "string"},
             "output_dir": {"type": "string", "description": "where a training script saves its weights or adapter: "
                            "checked when it ends (there, and of the recipe's base model)"},
             "cost_command": {"type": "string", "description": "a command printing the dollars this work has cost "
                              "so far, read from whoever bills it (a gateway's usage API, the provider's CLI). "
                              "Checked every minute and at the end; its number replaces the estimate"},
             "gpu": {"type": "string", "description": "run the command on this Modal GPU (T4, L4, A10, L40S, "
                     "A100-40GB, A100-80GB, H100, H200, B200; H100:2 for two). usd_per_hour is its price, and "
                     "cost_usd defaults to it times expected_minutes"},
             "image": {"type": "string", "description": "on Modal: a registry image to start from (default Debian "
                       "slim with Python 3.12)"},
             "pip": {"type": "array", "items": {"type": "string"}, "description": "on Modal: packages to install"},
             "apt": {"type": "array", "items": {"type": "string"}, "description": "on Modal: system packages"},
             "python": {"type": "string", "description": "on Modal: Python to add to an image that has none"},
             "inputs": {"type": "array", "items": {"type": "string"}, "description": "the data it reads: local "
                        "paths (hashed for its record; on Modal, ones outside workdir are at /root/inputs/<name>) or "
                        "ids such as a Hugging Face dataset"},
             "parent": {"type": "string", "description": "the checkpoint it starts from ($OT_PARENT)"},
             "secrets": {"type": "array", "items": {"type": "string"}, "description": "on Modal: names of "
                         "environment variables to pass into the container (HF_TOKEN always is)"},
             "base_model": {"type": "string", "description": "on Modal: the model the script loads (a Hugging "
                            "Face id; default: the filed recipe's base model). Its modeling code says which "
                            "optional kernel packages (causal-conv1d, flash-linear-attention, mamba-ssm…) it can "
                            "run its fast paths on; those are built once for the image's torch, CUDA and Python "
                            "on a CPU container, kept on the volume and installed before the entry runs, as for "
                            "the built-in trainer. Hub kernels stay off. job_status `kernels` says what was "
                            "installed and what was not, and why"},
             "kernels": {"type": "string", "enum": ["auto", "off", "refresh"], "description": "on Modal: the "
                         "kernel check above. auto (default), off (none installed), refresh (rebuild at the newest "
                         "releases)"},
             "wake_on_metrics": {"type": "array", "items": {"type": "string"}, "description": "names whose new "
                                 "values wake you while it runs: OPENTRAIN_METRIC name=value lines, or the "
                                 "metric of a {\"metric\": ..., \"value\": ...} result line; \"*\" for all. "
                                 "Default: none wake you. Every such line is a run event either way, in "
                                 "job_status `metric_events`"}},
            ["title"]), _job_command, judges=("view",)),
        T("job_stop", "Stop a run. Training ends at its next step and keeps what it trained as a version, where "
          "its trainer can (else it is cancelled); keep: false cancels it outright and leaves no version.",
          S({"job_id": {"type": "string"}, "keep": {"type": "boolean"}}, ["job_id"]), job_stop,
          permission=lambda a: [("job.stop", a["job_id"])], changes_state=True),
        T("eval_request", "Background run: the evaluator scores a version on held-out tasks (pass/fail and time per task id, "
          "never content). Capped per run. version='base' scores the untrained base model (Trainfile base_model, "
          "served on the modal or runpod trainer) as the baseline. where: auto (pi in each sealed task's own "
          "container on Docker when available, the same way attempts run, so base and trained are scored alike), local, "
          "or a cloud Harbor environment."
          " Score versions on the same tasks with the same settings, or the comparison means nothing; ungraded attempts (infrastructure) are not the model failing.", S({"version": {"type": "string"}, "where": {"type": "string"},
                                                "wake_on_attempts": {"type": ["string", "integer"], "description": "what wakes you before it ends: first (the default: once the first wave of attempts has finished), a number N (each time another N have finished), or none"}}, ["version"]),
          eval_request),
        T("version_propose", "Submit a scored version to the promotion gate. The gate decides and deploys.",
          S({"version": {"type": "string"}}, ["version"]), version_propose,
          permission=lambda a: [("promote", a["version"])], changes_state=True),
        T("versions", "Every model version, its gate decision, and what is live.", S(), versions),
        T("version_register", "Make weights trained outside OpenTrain a version, so dataset evals and the gate work "
          "on them. source: a Hugging Face model (merged or not) or LoRA adapter (org/name), or a folder holding "
          "either: on this machine (a path; served from here), or on the opentrain Modal volume "
          "(/vol/adapters/<name>, or where a run saved it; a whole model there is exported and run here, not yet "
          "scored from there); a folder with both registers as the adapter. Checks its weights are all there and "
          "records where it came from; an adapter needs its base_model unless its adapter_config.json names it, and a "
          "whole model takes one too (the model it was made from). data: the files it was trained on "
          "(what a job_command script read; rows with messages, or prompt and answer columns), kept with it so the "
          "gate checks held-out rows against them; without it the verdict says its training data is unknown. "
          "scored_as: names these weights were already scored under (the label a practice or final eval by a "
          "command used): those evals are recorded as this version's, so the gate, the comparison and the report "
          "read them; a name belongs to one version. Weights already registered keep their version and get the "
          "names. Spends nothing.",
          S({"source": {"type": "string"}, "base_model": {"type": "string"},
             "kind": {"type": "string", "enum": ["auto", "model", "adapter"]}, "dataset": {"type": "string"},
             "data": {"type": "array", "items": {"type": "string"}},
             "scored_as": {"type": "array", "items": {"type": "string"}}},
            ["source"]), version_register, changes_state=True),
        T("version_use", "Change what opentrain serve answers with: a version, 'current' (follow the gate) or "
          "'previous' (roll back).", S({"version": {"type": "string"}}, ["version"]), version_use,
          permission=lambda a: [("serve", a["version"])], changes_state=True),
        T("export", "Write tasks and the training set in open formats (Harbor, JSONL) for any trainer. With version: "
          "also download that version's weights (its LoRA adapter's PEFT files, or the whole model it was registered "
          "as) into <out>/weights/<version>; push_to (owner/name) uploads them to a Hugging Face model repo, private "
          "unless public is true. In the shell, `opentrain model export <version> --as merged|mlx|gguf` converts one "
          "and `opentrain model run <version>` serves it on this machine.",
          S({"out": {"type": "string"}, "version": {"type": "string"}, "push_to": {"type": "string"},
             "public": {"type": "boolean"}}), export,
          permission=lambda a: [("export", a.get("out") or "*")] + (
              [("upload", f"Hugging Face {a['push_to']}" + (" (PUBLIC: anyone can download it)" if a.get("public")
                                                            else " (private to your account)"),
                {"what": f"{a.get('version')}'s weights", "publish": a["push_to"],
                 "public": bool(a.get("public"))})] if a.get("push_to") else []), changes_state=True),
    ]
