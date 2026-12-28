"""Designing the training recipe: goal in, one recipe out (with the open choices worth piloting).

``recipe_design`` starts the design as a background job and returns at once; the chat's plans and training wait for
its recipe (``train.research_hold``), and the agent is told to wait for it rather than answer from its own reading.
It is optional: training, prices and data builds run with or without a filed recipe. The job hands a brief to the recipe agent, which
works in its own session: it finds datasets (``dataset_search``, ``dataset_peek``) and what papers and practice measured (``research_search``,
``paper_read``, ``page_read``), then compares that with the recipes that already exist (``recipe_library``)
and files one recipe with ``recipe_file``. The recipe lands as a page in the chat's Live view, is saved to the recipe library, and
becomes this chat's data and training recipe, so the run trains from it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any

from opentrain.kernel import requirements as REQ
from opentrain.kernel.tool import Tool, ToolError, ToolResult, schema
from opentrain.kernel.tools.research import RECIPE_AGENT, _sealed_texts, is_recipe_agent, leaves
from opentrain.recipes import design as D
from opentrain.recipes import library as L
from opentrain.recipes import research as R
from opentrain.recipes import searxng


def _chat(ctx) -> str:
    """The chat a recipe session works for (its parent), or this session when it is the chat."""
    from opentrain.kernel.plan import root_session

    return root_session(ctx.project, ctx.session_id)


def _meta(ctx, sid: str) -> dict[str, Any]:
    return dict((ctx.project.session(sid) or {}).get("metadata") or {})


def _model(ctx) -> tuple[str, str]:
    """This chat's base model and trainer: the model only once the chat picked one (the Trainfile's default is not
    a pick; until then the recipe chooses it from the evidence). Empty strings when there is no Trainfile."""
    try:
        from opentrain.kernel import trainfile

        tf = trainfile.for_chat(ctx.project, _chat(ctx))
        return (tf.base_model or "") if tf.chosen else "", tf.trainer or ""
    except Exception:  # noqa: BLE001 - a brief without the Trainfile still helps
        return "", ""


def _picked_by_recipe(ctx) -> bool:
    """The chat's model is open to the recipe: the main agent or an earlier recipe set it. Only a pick backed by
    the person's own words (``by="person"``: a `said` quote checked against their messages) is fixed; what they
    meant by their words is the agents' to read, never a name match here."""
    base, _ = _model(ctx)
    return bool(base) and (_meta(ctx, _chat(ctx)).get("model") or {}).get("by") != "person"


def _models_here(ctx, trainer: str) -> str:
    """For a chat with no model yet: the models it may train, with their size, for the recipe to choose from."""
    from opentrain.recipes.models import CATALOG, refusal

    try:
        from opentrain.kernel import trainfile

        tf = trainfile.for_chat(ctx.project, _chat(ctx))
        allowed = list(tf.allowed_models or [])
    except Exception:  # noqa: BLE001
        allowed = []
    if allowed:
        return "allowed in this project: " + ", ".join(allowed)
    from opentrain.recipes.support import HOSTED, hosted_models

    if trainer in HOSTED:  # a hosted trainer offers its own list, larger models included
        ok = hosted_models(trainer)
    else:
        ok = [f"{m.id} ({m.total_b:g}B)" for m in CATALOG if not refusal(m.id, trainer)]
    more = f" and {len(ok) - 24} more (`recipe models` lists them)" if len(ok) > 24 else ""
    return (f"OpenTrain has trained on {trainer or 'the trainer'}: " + ", ".join(ok[:24]) + more + ". Any other model on "
            "the Hugging Face Hub is open too (`recipe models` searches it, with sizes; originals from the labs by "
            "default, community fine-tunes only when the evidence favours one): choose what the evidence favours, "
            "whatever its size; training finds the way to run it")


def _kind(ctx) -> str:
    """The chat's kind of work, worked out fresh each time: the kind of its dataset (the one it trained on, else
    the newest), else coding when the project has mined tasks, else what the last recipe said. A redesign starts
    from the data, not from the old design's answer."""
    from opentrain.recipes.recipe import get

    data = get(ctx.project, _chat(ctx)).get("data") or {}
    try:
        from opentrain.data.datasets import Datasets, reference_of
        from opentrain.recipes.defaults import task_kind

        ds = Datasets(ctx.project.state)
        metas = ds.list()
        name = (data.get("used") or {}).get("dataset")
        if not (name and ds.exists(name)) and metas:
            name = max(metas, key=lambda m: float(m.get("created") or 0))["name"]
        if name and ds.exists(name):
            refs = [x for x in (reference_of(r) for r in ds.rows(name)[:500]) if x]
            return task_kind(ds.meta(name).get("grader"), refs)
    except Exception:  # noqa: BLE001 - no dataset readable: fall through
        pass
    try:
        from opentrain.data.tasks import Store

        if Store(ctx.project.state).ids():
            return "coding"
    except Exception:  # noqa: BLE001
        pass
    return str(data.get("kind") or "other")


def _goal(ctx, goal: str | None) -> str:
    if goal and goal.strip():
        return " ".join(goal.split())
    from opentrain.kernel.plan import show

    chat = _chat(ctx)
    try:
        g = (show(ctx.project, chat) or {}).get("goal")
    except Exception:  # noqa: BLE001
        g = None
    g = g or _meta(ctx, chat).get("goal")
    if not g:
        raise ToolError("goal: what the model should do, in one line, in your own words")
    return " ".join(str(g).split())


WITHHELD = "(withheld: this message repeats a sealed eval task's text)"


def brief(ctx, goal: str, tried: str = "", observations: str = "",
          meaning: list[str] | None = None) -> tuple[str, dict[str, Any]]:
    """What the recipe agent needs, each part labelled by who it comes from: the person's own messages (the only
    choices that are theirs), the main agent's goal summary and observations, what was tried, the model and
    trainer, and the data here. The recipes that already exist are left out on purpose: the agent searches first,
    then compares with them (``recipe_library``), so a past recipe does not decide what it looks for. Never the
    person's code or data rows: only shapes and sizes; of their files, only the prose that describes the task
    (``project_texts``)."""
    base, trainer = _model(ctx)
    kind = _kind(ctx)
    facts: dict[str, Any] = {"goal": goal, "base_model": base, "trainer": trainer, "kind": kind}
    lines = ["Recipe brief", *_heard(person_words(ctx))]
    if locked := REQ.brief_lines(ctx.project, _chat(ctx)):
        lines += ["", *locked]
    if steps := person_approvals(ctx, _chat(ctx)):
        lines.append("Plan steps the person approved (each backs an approved:<step words> source; a step they "
                     "dropped backs nothing): " + "; ".join(steps))
    if meaning:
        lines += ["", *meaning]
    lines += ["",
             f"Goal summary (the main agent's reading of the request; anything it adds to their words is its "
             f"interpretation, not their choice): {goal}"]
    if observations:
        lines.append(f"Observations (the main agent's; unverified unless one names the record it comes from): "
                     f"{observations}")
    lines.append(f"Task kind: {kind}.")
    if base and _picked_by_recipe(ctx):
        lines.append(f"Base model: {base} on {trainer}, set by the main agent or a past recipe: a guess, not a "
                     "choice. Choose again: the model the person chose in their own words (base_model, model_why "
                     "with said:<their words>), else "
                     "the one the evidence favours (keep this one if it still is). Filing makes it the chat's "
                     f"model. Models {_models_here(ctx, trainer)}. Built-in methods: prompt, sft, rejection, opd, "
                     "rl; anything else is custom.")
    elif base:
        from opentrain.recipes.defaults import teacher_for

        teacher = teacher_for(base, trainer)
        lines.append(f"Base model: {base} on {trainer}, LoRA (the person chose it: the recipe trains it; when the "
                     "evidence says another fits clearly better, name it in suggest_model with why). "
                     "Built-in methods: prompt, sft, rejection, rl"
                     + (f", opd (teacher {teacher})" if teacher else "") + "; anything else is custom.")
    else:
        lines.append("Base model: not picked yet. Choose it as part of the recipe, from the evidence (papers and "
                     "benchmarks for this task, past runs here, what the trainer here trains and serves), unless the "
                     "person named one: put it in base_model with model_why {why, url}; filing makes it the chat's "
                     f"model. Models {_models_here(ctx, trainer)}. Built-in methods: prompt, sft, rejection, opd, "
                     "rl; anything else is custom.")
    try:
        from opentrain.app import views

        ts = views.data(ctx.project, _chat(ctx)).get("training_set") or {}
        if ts.get("examples"):
            lines.append(f"Data here: {ts['examples']} examples ({ts.get('from_traces', 0)} from the person's "
                         f"traces, {ts.get('from_tasks', 0)} from solved tasks).")
    except Exception:  # noqa: BLE001
        pass
    here = project_data(ctx)
    if here:
        lines.append("The person's data here (cite as project:<name>): "
                     + "; ".join(f"{k} ({v})" for k, v in here.items()) + ".")
    lines.append("The person's project folder is open to read, glob and grep; cite a file or folder in it as "
                 "project:<path>, imported or not.")
    lines += machine_lines(ctx, data=False)
    lines += task_lines(ctx)
    if tried:
        lines.append(f"Tried so far: {tried}")
    try:
        from opentrain.kernel import worklist

        left = worklist.next_to_try(ctx.project)
    except Exception:  # noqa: BLE001 - a record beside the brief
        left = []
    if left:
        lines.append("Next to try, left from earlier recipes here (inconclusive, not run or deferred; worth "
                     "another look): " + "; ".join(f"{e['title']} ({e['status']})" for e in left))
    try:
        from opentrain.evals.frozen import screen_lines

        screen = screen_lines(ctx.project.state)
    except Exception:  # noqa: BLE001 - the brief is written without it
        screen = []
    if screen:
        facts["base_screen"] = screen
        lines += ["Base screen (OpenTrain's record: untrained models scored on the frozen test's practice slice; "
                  "their mistakes):", *screen]
    known = what_is_known(goal, kind, base)
    facts["known"] = known
    lines += ["", "Known already (decide from this what to search; nothing here is a reason to skip a part "
              "that has no source):",
              f"- Data: {known['data']}",
              f"- Method and settings: {known['method']}",
              "", "Search for the method and the data in the field's terms. A query may use the person's own name "
              "for what they want; never their full messages, code, repo names or data: " + known["context"],
              "", "Every choice in the recipe needs a source: what the person said or approved in the plan, a "
              "measured run, or a page or paper you opened or a search returned in this design; an OpenTrain default "
              "is marked as one. File with `recipe file`, then reply: the recommended recipe, what else you "
              "considered and why not, and what is least certain."]
    return "\n".join(lines), facts


def what_is_known(goal: str, kind: str, base: str) -> dict[str, str]:
    """For the brief: which parts of the recipe already have evidence here, so the agent searches what has none.
    Counts and names only, never a recipe to copy: the agent reads them with `recipe library`."""
    size = L.size_b(base) if base else None
    ex = L.existing(goal, kind, base)  # without a model: every size, so what exists still informs the choice
    runs = ex.get("past_runs") or []
    gained = [r for r in runs if (r.get("ci") or [0])[0] > 0]
    nearby = (ex.get("measured") or {}).get("nearby") or []
    saved = ex.get("saved") or []
    method = (f"{len(runs)} measured run{'s' if len(runs) != 1 else ''} of {kind} work on similar models here"
              + (f", {len(gained)} with a certain gain" if runs else "")
              + (f"; {len(nearby)} of OpenTrain's own measured runs fit" if nearby else "")
              + (f"; {len(saved)} saved recipe{'s' if len(saved) != 1 else ''} for similar goals" if saved else "")
              + " (`recipe library` shows them)") if (runs or nearby or saved) else "nothing measured for this kind of work yet"
    data = ("what is listed above as the person's data and files here, and what the observations say was looked "
            "at")
    context = (f"task kind {kind}" + (f", base model {base}" + (f" ({size:g}B)" if size else "") if base else "")
               + ". Add the field's own terms for the method and the data.")
    return {"data": data, "method": method, "context": context}


def research_on() -> bool:
    """Researchers answer the lead's questions before the recipe agent designs (``OPENTRAIN_RESEARCH=off`` skips)."""
    import os

    return os.environ.get("OPENTRAIN_RESEARCH", "on").lower() not in ("off", "0", "false")


FIRST_WAIT = 75.0   # the first search: some sources time out, the rest still come back
FIRST_RESULTS = 24  # leads shown to the lead and the researchers


def searched(asked: list[str]) -> list[str]:
    """The quotes that leave this machine as searches: the first few, each one sentence at most (``ASKED_WORDS``)."""
    return [q for q in asked if q.strip() and len(_words(q)) <= ASKED_WORDS][:SEARCHED]


def first_queries(asked: list[str], terms: dict[str, list[str]]) -> list[list[str]]:
    """What the code searches before anyone plans, in batches of at most four: the person's own sentences (the
    first few, ``searched``), each term in them as a model kind, and how the models carrying the term were
    trained."""
    own = searched(asked)
    named = [f"{t} model" for t in terms][:2]
    made = []
    for urls in list(terms.values())[:2]:
        if urls:
            made.append("how was " + urls[0].rstrip("/").split("huggingface.co/")[-1] + " trained")
    batches = [own, named + made]
    return [b for b in batches if b]


def _lead_rows(out: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    for p in out.get("papers") or []:
        rows.append({"title": str(p.get("title") or ""), "url": str(p.get("url") or ""),
                     "text": str(p.get("tldr") or p.get("abstract") or "")})
    for p in out.get("practice") or []:
        rows.append({"title": str(p.get("title") or ""), "url": str(p.get("url") or ""),
                     "text": str(p.get("snippet") or "")})
    return [r for r in rows if r["url"]]


MORE_LEADS = "What else it found, a line each:"


async def first_search(ctx, asked: list[str], terms: dict[str, list[str]], search=None) -> list[str]:
    """The brief's lines with what the first search found, run by the code on every design so the research starts
    from the person's words and today's web, not from what the model already believes."""

    more: dict[str, dict[str, None]] = {}  # the leads past the first few, a line each, by source

    def one(qs: list[str]) -> list[dict[str, str]]:
        if leaves(ctx, qs):
            return []
        out = (search or (lambda q: R.search(q, None, 6, fetch=R.FETCH, chase=lambda *a, **k: [])))(qs)
        for source, lines in (out.get("more_leads") or {}).items():
            more.setdefault(source, {}).update(dict.fromkeys(lines))
        return _lead_rows(out)

    batches = first_queries(asked, terms)
    if not batches:
        return []
    tasks = [asyncio.create_task(asyncio.to_thread(one, b)) for b in batches]
    await asyncio.wait(tasks, timeout=FIRST_WAIT)  # a slow batch does not throw away the ones that came back
    late = [b for b, t in zip(batches, tasks) if not t.done()]
    for t in tasks:
        if not t.done():
            t.cancel()
    seen: set[str] = set()
    rows = []
    for t in tasks:
        g = t.result() if t.done() and not t.cancelled() and t.exception() is None else []
        for r in g:
            if r["url"] not in seen:
                seen.add(r["url"])
                rows.append(r)
    slow = [f"The first search got no answer within {FIRST_WAIT:g} s for: {'; '.join(q for b in late for q in b)}."
            ] if late else []
    if not rows:
        return slow
    qs = "; ".join(q for b in batches if b not in late for q in b)
    out = [f"What a first search found (queries: {qs}). Leads, not evidence; things newer than you know are "
           "probably real:"]
    out += [f"- {r['title'][:120]} ({r['url']})" + (f": {' '.join(r['text'].split())[:220]}" if r["text"] else "")
            for r in rows[:FIRST_RESULTS]]
    if more:
        out.append(MORE_LEADS)
        out += [f"- {source}: {line}" for source, lines in list(more.items()) for line in list(lines)]
    return out + slow


def research_plan(ctx, questions: Any = None) -> ToolResult:
    """The lead's questions, one per researcher."""
    from opentrain.kernel.tools.research import LEAD_AGENT
    from opentrain.recipes.recipe import write_meta

    if getattr(getattr(ctx, "agent", None), "name", "") != LEAD_AGENT:
        raise ToolError("only the research lead files a plan")
    rows = [q for q in questions or [] if isinstance(q, dict) and str(q.get("question") or "").strip()]
    if not rows:
        raise ToolError("file at least one question, each {question, goal}")
    plan = [{"question": " ".join(str(q["question"]).split()), "goal": " ".join(str(q.get("goal") or "").split())}
            for q in rows]
    write_meta(ctx.project, ctx.session_id, {"research_plan": plan}, keys=("research_plan",))
    return ToolResult(f"Plan filed: {len(plan)} questions. Reply with them in one line each.",
                      title=f"plan: {len(plan)} questions")


REVIEW_ROUNDS = 2  # follow-up rounds after the first: each only when the lead finds a gap that changes the recipe
RESEARCH_PREFIX = "recipe: research "  # a researcher's session is described by this and its question's id ("1.2")
READS = ("research_search", "paper_read", "page_read", "dataset_search", "dataset_peek")


def _note(ctx, change) -> None:
    """Change the design job's ``research`` record in place (``change(research)``), so the app and the agent see how
    far it is from the job itself. Only a design's own job has one (``background`` sets ``design_job``)."""
    jid = getattr(ctx, "design_job", None)
    if not jid:
        return
    from opentrain.kernel.store import lock_for

    store = ctx.project.store
    with lock_for(f"research-note:{jid}"):
        j = store.get("job", jid)
        if j is None:
            return
        r = dict(j.get("research") or {})
        change(r)
        store.update("job", jid, {"research": r})


def stage(ctx, phase: str, said: str, questions: list[dict[str, Any]] | None = None) -> None:
    """Where the design is: ``phase`` (words, searching, planning, reading, reviewing, designing) and ``said``, the
    same in plain words. ``questions``: the round the researchers start, added to the ones before."""
    def change(r: dict[str, Any]) -> None:
        r.update(phase=phase, said=said, at=time.time())
        if questions:
            r["questions"] = [*(r.get("questions") or []), *questions]

    _note(ctx, change)


def answered(ctx, qid: str, state: str) -> None:
    """A researcher filed (``done``) or ended without findings (``failed``)."""
    def change(r: dict[str, Any]) -> None:
        r["questions"] = [{**q, "state": state} if q.get("id") == qid else q for q in r.get("questions") or []]

    _note(ctx, change)


def _seen_step(ctx, description: str, sid: str, part: dict[str, Any]) -> None:
    """One tool call of a subagent of the design, on its question (a researcher) or as the recipe agent's: its last
    step in words, and how many pages and searches it read."""
    t = part.get("tool") or {}
    did = " ".join(f"{t.get('name') or ''}: {t.get('title') or ''}".rstrip(": ").split())[:160]
    read = t.get("name") in READS

    def change(r: dict[str, Any]) -> None:
        r["reads"] = int(r.get("reads") or 0) + int(read)
        if description.startswith(RESEARCH_PREFIX):
            qid = description[len(RESEARCH_PREFIX):]
            r["questions"] = [{**q, "session": sid, "last": did, "reads": int(q.get("reads") or 0) + int(read)}
                              if q.get("id") == qid else q for q in r.get("questions") or []]
        elif description == "recipe: design":
            r["recipe"] = {"session": sid, "last": did}

    _note(ctx, change)


def research_review(ctx, follow_ups: Any = None, measure: Any = None, summary: str = "") -> ToolResult:
    """The lead's review of all findings so far: focused follow-ups for gaps a source could settle, what only a
    measurement can settle, and what it concludes."""
    from opentrain.kernel.tools.research import LEAD_AGENT
    from opentrain.recipes.recipe import write_meta

    if getattr(getattr(ctx, "agent", None), "name", "") != LEAD_AGENT:
        raise ToolError("only the research lead files a review")
    rows = [f for f in follow_ups or [] if isinstance(f, dict) and str(f.get("question") or "").strip()]
    asks = [{k: " ".join(str(f.get(k) or "").split()) for k in ("question", "known", "missing", "affects")}
            for f in rows]
    tests = [" ".join(str(m).split()) for m in measure or [] if str(m).strip()]
    write_meta(ctx.project, ctx.session_id, {"research_review": {"follow_ups": asks, "measure": tests,
                                                                 "summary": summary.strip()}},
               keys=("research_review",))
    return ToolResult(f"Review filed: {len(asks)} follow-ups. Reply in one line.", title=f"review: {len(asks)}")


def was_opened(url: str, pool: set[str]) -> bool:
    """Whether a link counts as opened (or seen) in this design: its own key is in ``pool``, or it is a GitHub
    repository or a Hugging Face page and a page inside it was read (its README, a file, its releases). The one rule
    every check uses, so a link one tool takes is never refused by the next."""
    from opentrain.recipes.research import link_key

    k = link_key(url)
    return bool(k) and (k in pool or (k.startswith(("github.com/", "huggingface.co/")) and k.count("/") >= 2
                                       and any(x.startswith(k + "/") for x in pool)))


FINDING_KEYS = {"finding": ("finding", "claim", "what", "text", "summary"), "url": ("url", "link", "source"),
                "quote": ("quote", "excerpt", "says")}
"""A finding's fields and the names researchers write them under (``recipe file`` sources say ``claim``)."""


def _finding(f: dict[str, Any]) -> dict[str, str]:
    return {k: " ".join(str(next((f[n] for n in names if f.get(n)), "")).split()) for k, names in FINDING_KEYS.items()}


def findings_file(ctx, findings: Any = None, unsettled: str = "") -> ToolResult:
    """A researcher's answer: each finding from a link it opened, with a quote."""
    from opentrain.kernel.tools.research import RESEARCHER_AGENT, seen_by
    from opentrain.recipes.recipe import write_meta

    if getattr(getattr(ctx, "agent", None), "name", "") != RESEARCHER_AGENT:
        raise ToolError("only a researcher files findings")
    rows = [_finding(f) for f in findings or [] if isinstance(f, dict)]
    opened = set(seen_by(ctx).get("opened") or [])
    problems = []
    if not rows:
        problems.append("file at least one finding: [{finding, url, quote}]")
    for i, f in enumerate(rows):
        if not f["finding"]:
            problems.append(f"findings[{i}] needs finding: what the source shows")
        if not was_opened(f["url"], opened):
            problems.append(f"findings[{i}] url {f['url'] or '?'} was not opened: open it (`research paper`, "
                            "`research page`, `data peek`) first; a search result is a lead, not evidence")
    if problems:
        raise ToolError("Not filed: " + "; ".join(problems) + ". Fix and file again.")
    kept = rows
    write_meta(ctx.project, ctx.session_id, {"research_found": {"findings": kept, "unsettled": unsettled.strip()}},
               keys=("research_found",))
    return ToolResult(f"Filed {len(kept)} findings. Reply in two lines: what you found, and what is unsettled.",
                      title=f"findings: {len(kept)}")


def _found_lines(plan: list[dict[str, str]], answers: list[dict[str, Any]]) -> list[str]:
    out = ["What the researchers found, each from a page they opened. Design from these findings and cite their "
           "links; say where none of them backs a choice:"]
    for q, a in zip(plan, answers):
        out.append(f"Question: {q['question']}" + (f" (goal: {q['goal']})" if q.get("goal") else ""))
        for f in a.get("findings") or []:
            out.append(f"- {f['finding']} ({f['url']})" + (f' "{f["quote"]}"' if f.get("quote") else ""))
        if not a.get("findings"):
            out.append("- (nothing filed)")
        if a.get("unsettled"):
            out.append(f"  Unsettled: {a['unsettled']}")
    return out


async def research(ctx, chat: str, terms_lines: list[str], terms: dict[str, list[str]], asked: list[str],
                   goal: str = "", observations: str = "") -> list[str]:
    """The research before the design: the code searches the person's words, the lead splits the work into
    questions, the researchers answer them at the same time, and the lead reviews everything they found, sending
    focused follow-ups (up to ``REVIEW_ROUNDS``) while a gap could change the recipe. The recipe is designed from
    every round: plans and training wait for it (``train.research_hold``), so nothing is built on a first look
    that a follow-up overturns. Returns the brief's lines."""

    from opentrain.kernel.tools.general import _subagent
    from opentrain.kernel.tools.research import LEAD_AGENT, RESEARCHER_AGENT
    from opentrain.recipes.recipe import write_meta

    def meta(res: Any, key: str) -> Any:
        sid = (getattr(res, "metadata", None) or {}).get("session_id") if not isinstance(res, BaseException) else None
        return dict((ctx.project.session(sid) or {}).get("metadata") or {}).get(key) if sid else None

    stage(ctx, "searching", "searching their words on the web and in papers")
    first = await first_search(ctx, asked, terms)
    locked = REQ.brief_lines(ctx.project, chat)
    scope = task_lines(ctx, goal, observations)
    known = [r for r in L.existing(" ".join(asked), _kind(ctx), "").get("saved") or [] if r.get("how")][:2]
    shelf = (["Recipes OpenTrain already has that may fit (a lead: check that its inputs, outputs, data and budget "
              "transfer; it never replaces researching):"]
             + [f"- library:{r['id']}: {r['goal']} How: {r['how']} Result: {r['result']} Code: {r.get('source')}"
                for r in known]) if known else []
    common = [*_heard(person_words(ctx)), *([""] + locked if locked else []), *([""] + scope if scope else []), *([""] + terms_lines if terms_lines else []),
              *([""] + first if first else []), *([""] + shelf if shelf else []), f"Task kind: {_kind(ctx)}.", "",

              *machine_lines(ctx)]
    stage(ctx, "planning", "the lead is splitting the work into questions")
    lead = await _subagent(ctx, LEAD_AGENT, "\n".join(["Research lead brief", *common]),
                           description="recipe: research plan")
    lead_sid = (lead.metadata or {}).get("session_id")
    plan = meta(lead, "research_plan") or []
    if not plan:
        return first

    # the lead weighed the long list; each researcher has one question and searches for it
    brief = [x for x in common if x not in set(first[first.index(MORE_LEADS):] if MORE_LEADS in first else [])]

    async def answer(asks: list[dict[str, str]], round_no: int) -> list[dict[str, Any]]:
        def task(q: dict[str, str]) -> str:
            lines = [f"Your question: {q['question']}"]
            lines += [f"{label}: {q[k]}" for k, label in (("goal", "Its goal"), ("known", "Already found"),
                                                          ("missing", "Still missing"), ("affects", "It decides"))
                      if q.get(k)]
            return "\n".join([*lines, "", *brief])

        async def one(i: int, q: dict[str, str]) -> Any:
            qid = f"{round_no}.{i + 1}"
            try:
                got = await _subagent(ctx, RESEARCHER_AGENT, task(q), description=f"{RESEARCH_PREFIX}{qid}")
            except BaseException:
                answered(ctx, qid, "failed")
                raise
            answered(ctx, qid, "done" if meta(got, "research_found") else "failed")
            return got

        stage(ctx, "reading", f"{len(asks)} researchers are reading" + (f" (follow-up round {round_no - 1})"
                                                                         if round_no > 1 else ""),
              questions=[{"id": f"{round_no}.{i + 1}", "question": str(q.get("question") or "")[:300],
                          "state": "working"} for i, q in enumerate(asks)])
        runs = await asyncio.gather(*[one(i, q) for i, q in enumerate(asks)], return_exceptions=True)
        return [meta(r, "research_found") or {} for r in runs]

    asked_qs, answers = list(plan), await answer(plan, 1)

    async def review(n: int) -> dict[str, Any]:
        text = ["Review brief: what the researchers found, from every round so far.", *_found_lines(asked_qs, answers),
                "", "Review with `research review`: for each gap that could change the recipe, a follow-up a source "
                "could settle, what only a measurement on their task can settle, and a summary. No "
                "follow-ups when nothing left would change the recipe. A finding's size, amount or cost is never "
                "cut on a belief about time or budget: price it (`research price`) or put it under measure, with "
                "a subset to try and the finding's numbers. The recipe is designed after your last review: "
                "nothing trains before it."]
        stage(ctx, "reviewing", "the lead is checking what was found" + (f" (round {n + 1})" if n else ""))
        rev = await _subagent(ctx, LEAD_AGENT, "\n".join(text), description=f"recipe: research review {n + 1}",
                              session_id=lead_sid)
        return meta(rev, "research_review") or {}

    def lines(last: dict[str, Any]) -> list[str]:
        links = [f["url"] for a in answers for f in a.get("findings") or []]
        write_meta(ctx.project, chat, {"recipe_found": {"links": links}}, keys=("recipe_found",))
        out = _found_lines(asked_qs, answers)
        if last.get("summary"):
            out.append(f"The lead's review: {last['summary']} (where it cuts an amount a finding gave, for a time or "
                       "cost nobody measured or priced, the finding's amount stays an option to measure on a subset)")
        if last.get("measure"):
            out.append("Only a measurement on their task can settle (propose the comparison in the recipe): "
                       + "; ".join(last["measure"]))
        return out

    last = await review(0)
    for n in range(1, REVIEW_ROUNDS + 1):  # the lead's follow-ups, before the recipe: it is designed from all of it
        if not (pending := last.get("follow_ups") or []):
            break
        asked_qs += pending
        answers += await answer(pending, n + 1)
        last = await review(n)
    return lines(last)


ASKED_WORDS = 40   # one sentence of theirs at most: it leaves this machine as a query
SEARCHED = 3       # of their sentences, the ones searched as written (asked_for's first); all go on the record
TERM_WAIT = 30.0
TERM_MODELS = 4    # models listed per term: enough to see what the term names today
_STOP = frozenset("""a an the and or but if so to of in on for with at by from as is are was were be been being it its
this that these those i me my mine we us our you your u ur he she they them their what which who whom how why when where
there here than then just only also very really actually too n can could should would will wont dont cant do does did
done have has had not no yes all any some each every more most much many few like about into out up down over under
again once get gets got make makes made want wants need needs give gives given im bro pls please ideally figure keep
keeps let lets try say says tell told know think""".split())
# a tag that names a task or a format (most models carry one) says nothing a person's term could mean
_TASK_TAGS = frozenset("""text-generation text2text-generation text-classification token-classification
question-answering summarization translation fill-mask feature-extraction sentence-similarity text-to-speech
speech-to-text automatic-speech-recognition text-to-image image-to-text image-text-to-text video audio image text
conversational chat instruct small-model fast safetensors gguf transformers pytorch lora peft""".split())


def _dictionary() -> frozenset[str]:
    """The machine's word list, when it has one: a single word outside it ("qlora", "orpo") may be a term."""
    import functools

    @functools.cache
    def words() -> frozenset[str]:
        for f in ("/usr/share/dict/words", "/usr/dict/words"):
            try:
                return frozenset(w.strip().lower() for w in open(f, encoding="utf-8", errors="ignore"))
            except OSError:
                continue
        return frozenset()

    return words()


def _plain(w: str, known: frozenset[str]) -> bool:
    """``w`` is an ordinary word: the dictionary has it, or its stem ("chats", "coding", "tasks")."""
    stems = {w, w[:-1] if w.endswith("s") else w, w[:-2] if w.endswith("es") else w,
             w[:-3] if w.endswith("ing") else w, w[:-3] + "e" if w.endswith("ing") else w,
             w[:-2] if w.endswith("ed") else w, w[:-1] if w.endswith("ed") else w}
    return any(s in known for s in stems)


def candidates(asked: list[str]) -> list[str]:
    """The phrases in the person's words that could be a term: every run of 2 or 3 words between stopwords ("decision
    model"), and a single word no dictionary has ("qlora"). No model chooses them: the code takes every one."""
    out: list[str] = []
    known = _dictionary()
    for text in asked:
        run: list[str] = []
        for w in [*re.findall(r"[a-z][a-z0-9.\-]*[a-z0-9]|[a-z]", text.lower()), ""]:
            if w and w not in _STOP:
                run.append(w)
                if known and len(w) >= 3 and w.isalpha() and not _plain(w, known):
                    out.append(w)
                continue
            out += [" ".join(run[i:i + n]) for n in (3, 2) for i in range(len(run) - n + 1)]
            run = []
    return list(dict.fromkeys(out))[:30]


def _tagged(phrase: str) -> list[dict[str, str]]:
    """The most liked models tagged with ``phrase`` on the Hub (its hyphenated form, the way tags are written)."""
    from opentrain.recipes import models

    tag = phrase.replace(" ", "-")
    if tag in _TASK_TAGS:
        return []
    try:
        rows = models._fetch(f"{models.HF}/api/models?{urllib.parse.urlencode({'filter': tag, 'sort': 'likes', 'limit': TERM_MODELS})}")
    except Exception:  # noqa: BLE001 - the Hub is unreachable: no term from this phrase
        return []
    return [{"id": m["id"], "url": f"{models.HF}/{m['id']}"} for m in rows or [] if isinstance(m, dict) and m.get("id")]


def _terms(asked: list[str]) -> dict[str, list[dict[str, str]]]:
    """Each phrase of theirs that at least two models on the Hub carry as a tag: a name people use today."""
    from concurrent.futures import ThreadPoolExecutor

    phrases = candidates(asked)
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(_tagged, phrases))
    return {p: rows for p, rows in zip(phrases, found) if len(rows) >= 2}


def own_sentences(messages: list[str]) -> list[str]:
    """Each sentence of the person's messages, as they wrote it (three words or more: "ok, go" asks for nothing),
    in order. A message withheld for repeating a sealed task gives none."""
    out = []
    for m in messages:
        if m == WITHHELD:
            continue
        for part in re.split(r"(?<=[.!?])\s+|\n+", m):
            if len(_words(q := " ".join(part.split()))) >= 3:
                out.append(q)
    return list(dict.fromkeys(out))


def _asked(ctx, asked_for: Any) -> tuple[list[str], list[str]]:
    """The quotes the agent named (``asked_for``) as the person's words for what they want. Only what an agent
    names becomes a request: their messages are kept whole (the first search also reads their own sentences,
    ``own_sentences``, but those never become requests). A named quote
    that is not their words, word for word, is left out with a note. Returns (quotes, notes)."""
    given = [" ".join(str(a).split()) for a in ([asked_for] if isinstance(asked_for, str) else asked_for or [])]
    heard = person_words(ctx)
    if not heard:
        return [], []
    notes, kept = [], []
    sealed = _sealed_texts(ctx)
    for a in dict.fromkeys(a for a in given if a):
        if not quoted(heard, a):
            notes.append(f"asked_for \"{a}\" is not in their messages word for word: left out (their "
                         "sentences are quoted as they wrote them)")
        elif R.leaks([a], sealed):
            notes.append("an asked_for quote repeats text from a sealed task: left out")
        else:
            kept.append(a)
    return kept, notes


def sentences(text: str) -> list[str]:
    """A message cut into its sentences (or lines), each as the person wrote it."""
    parts = re.split(r"(?<=[.!?。！？])\s+|\n+", text or "")
    return [" ".join(p.split()) for p in parts if p.strip()]


def _copy_from(heard: list[str]) -> str:
    """How to fix ``asked_for`` in one try: up to three sentences of theirs, newest message first, each short
    enough to pass as it is, to copy exactly (one to three of them, each a separate item)."""
    picks = [x for m in reversed(heard) if m != WITHHELD for x in sentences(m) if len(_words(x)) <= ASKED_WORDS][:3]
    if not picks:
        return ""
    return (" Copy one to three of their sentences exactly as they wrote them, each its own item (case, spacing and "
            "punctuation are ignored; the words and their order are not), for example: "
            + json.dumps(picks, ensure_ascii=False))


async def meaning(asked: list[str], find=None) -> tuple[list[str], dict[str, list[str]]]:
    """The brief's lines with the terms in the person's own words, found by the code every time, so finding out what
    a term means today never waits on the agent noticing it does not know; and each term's links, which `meant`
    must cite."""

    if not asked:
        return [], {}
    try:
        found = await asyncio.wait_for(asyncio.to_thread(find or _terms, asked), TERM_WAIT)
    except Exception:  # noqa: BLE001 - too slow or down: no terms
        return [], {}
    if not found:
        return [], {}
    lines = ["Terms in their own words that models on Hugging Face carry as a tag: names people use today, which "
             "may mean something newer than you know. Before you design, open these models, find out what each "
             "term means now and which one names what they want, and file that in `meant` {term, means, url}, its "
             "url one of that term's models below (term \"none\", with why, when none of them names it):"]
    for term, rows in found.items():
        lines.append(f'- "{term}": ' + ", ".join(f"{r['id']} ({r['url']})" for r in rows))
    return lines, {term: [r["url"] for r in rows] for term, rows in found.items()}


def _running_design(ctx, chat: str) -> dict[str, Any] | None:
    """The chat's recipe design that is still running, if one is."""
    jobs = ctx.project.services["jobs"]
    return next((j for j in jobs.list(chat, active=True) if j.get("recipe_design")), None)


def background(ctx, chat: str, title: str, make: Any, mark: str = "recipe_design") -> dict[str, Any]:
    """Run ``make(bg)`` (a coroutine on a copy of ``ctx``) as a background job of the chat, marked ``mark`` (the
    design's ``recipe_design``, so `recipe design` sees it running), and return the job at once. Its result reaches the chat as a reminder
    that wakes it; its subagents' tool calls show as the job's progress; job_stop and the person's Stop stop it."""
    import concurrent.futures
    import copy
    import threading

    from opentrain.kernel.jobs import JobCancelled

    runner = ctx.project.services["runner"]
    loop = getattr(runner, "loop", None) or asyncio.get_running_loop()
    project = ctx.project

    def work(job: Any) -> str:
        followed: list[str] = []
        named: dict[str, str] = {}  # each subagent's session: what it was started as ("recipe: research 1.2")
        bg = copy.copy(ctx)  # the turn that called it ends now: the design reports to its job, not to that call
        bg.part_id = ""
        bg.cancelled = job.cancel_event.is_set  # a stopped design stops its subagents and starts no more
        bg.design_job = job.job_id if mark == "recipe_design" else None  # where its progress is recorded

        def started(**m: Any) -> None:
            if sid := m.get("session_id"):
                followed.append(sid)
                named[sid] = str(m.get("description") or "")
            job.log(f"started {m.get('agent') or 'subagent'} (session {m.get('session_id')})")

        bg.progress = started
        ended = threading.Event()

        async def run() -> ToolResult:
            try:
                return await make(bg)
            finally:
                ended.set()

        fut = asyncio.run_coroutine_threadsafe(run(), loop)
        seen: set[str] = set()
        while True:
            try:
                return fut.result(timeout=0.5).output
            except concurrent.futures.TimeoutError:
                pass
            except concurrent.futures.CancelledError:  # stopped from inside (its job's cancel, a server stop)
                raise JobCancelled() from None
            if job.cancel_event.is_set():
                fut.cancel()
                ended.wait(60)
                raise JobCancelled()
            for sid in list(followed):  # what its subagents do, so the job shows it is moving
                for part in project.store.find("part", session_id=sid):
                    if part["id"] not in seen and part.get("type") == "tool":
                        seen.add(part["id"])
                        t = part.get("tool") or {}
                        did = f"{t.get('name')}: {t.get('title') or ''}".rstrip(": ")
                        job.log(did)
                        job.progress(detail=did[:120])
                        try:
                            _seen_step(bg, named.get(sid, ""), sid, part)
                        except Exception:  # noqa: BLE001 - what the app shows is never why the design fails
                            logging.getLogger("opentrain").warning("research progress not recorded", exc_info=True)

    job = project.services["jobs"].start_local(chat, "subagent", title, work,
                                               summarize=lambda r: f"Its result:\n{r}")
    project.store.update("job", job["id"], {mark: True})
    return job


async def recipe_design(ctx, goal: str | None = None, tried: str = "",
                        observations: str = "", asked_for: Any = None) -> ToolResult:
    """The `recipe design` tool: starts the whole design (``design``: the meaning lookups, the research
    subagents, the recipe agent) as a background job and returns at once, so the turn goes on meanwhile. When
    it ends, its result (the filed recipe, or the note that none was) reaches the chat as a reminder that wakes it.
    While one runs for the chat, another call returns that one. The person's Stop stops it (``Runner.stop``)."""
    from opentrain.ot import speak

    chat = _chat(ctx)
    if running := _running_design(ctx, chat):
        from opentrain.kernel.tools.train import WAIT, _researching

        return ToolResult(speak(f"OpenTrain's research is already running for this chat as job {running['id']} "
                                f"({_researching(running)}). " + WAIT + f" job_stop {running['id']} stops it."),
                          title="recipe: researching", metadata={"job_id": running["id"]})
    if not getattr(ctx.agent, "primary", True) or (ctx.project.session(ctx.session_id) or {}).get("parent_id"):
        raise ToolError("subagents cannot start subagents")
    said = _goal(ctx, goal)  # a brief that repeats a sealed task is refused now, not in a reminder later
    if R.leaks([said, tried or "", observations or ""], _sealed_texts(ctx)):
        raise ToolError("the brief repeats text from a sealed task; say what the model should do in your own words")
    job = background(ctx, chat, "recipe: " + (said or "design")[:60],
                     lambda bg: design(bg, goal, tried, observations, asked_for))
    waits = (f" It waits up to {MAP_WAIT / 60:.0f} minutes for map job {on['id']}, and starts from its table if one is "
             "filed.") if (on := _map_running(ctx, chat)) else ""
    from opentrain.kernel.tools.train import RESEARCH_TAKES, WAIT

    return ToolResult(speak(f"OpenTrain's research started as job {job['id']}: a lead splits the work into questions, "
                            "researchers read in parallel, the lead reviews what they found and sends follow-ups, and "
                            f"the recipe agent files the recipe ({RESEARCH_TAKES}). Plans and training are held until "
                            "it is filed." + waits + " " + WAIT + f" job_stop {job['id']} stops it."),
                      title="recipe: researching", metadata={"job_id": job["id"]})


MAP_WAIT = 600.0
"""Seconds a design waits at most for a map that is still running (one takes about 4 minutes)."""


def _map_running(ctx, chat: str) -> dict[str, Any] | None:
    jobs = ctx.project.services.get("jobs")
    return next((j for j in jobs.list(chat, active=True) if j.get("field_map")), None) if jobs is not None else None


async def design(ctx, goal: str | None = None, tried: str = "",
                 observations: str = "", asked_for: Any = None) -> ToolResult:
    """The design itself, start to end, as ``recipe_design``'s job runs it: the terms in the person's words, the
    research, then the recipe agent's brief and its filing. Returns what the chat is told: the
    filed recipe with its page and next steps, or that none was filed."""
    from opentrain.kernel.tools.general import _subagent

    goal = _goal(ctx, goal)
    if R.leaks([goal, tried or "", observations or ""], _sealed_texts(ctx)):
        raise ToolError("the brief repeats text from a sealed task; say what the model should do in your own words")
    asked, asked_notes = _asked(ctx, asked_for)
    chat = _chat(ctx)
    for q in asked:  # the quotes the agent named go on the request record before anyone reads them
        REQ.lock(ctx.project, chat, q, by="main")

    def theirs() -> list[str]:  # what is searched: the person's words, those the agent named first
        return list(dict.fromkeys([*asked, *own_sentences(person_words(ctx))]))

    started, words = time.time(), theirs()
    stage(ctx, "words", "looking up the terms in their words")
    lines, terms = await meaning(searched(words))
    while time.time() < started + MAP_WAIT and _map_running(ctx, chat):  # its table is where this starts. Looked for
        await asyncio.sleep(1)  # after the terms: a map called right after this design is running by now
    if (now := theirs()) != words:  # they wrote meanwhile
        words = now
        lines, terms = await meaning(searched(words))
    from opentrain.recipes.recipe import write_meta

    write_meta(ctx.project, chat, {"recipe_terms": {"at": started, "terms": terms}, "recipe_found": {}},
               keys=("recipe_terms", "recipe_found"))
    field = _meta(ctx, chat).get("recipe_map") or {}
    if mapped := _map_lines(field):  # `research map` ran here: start from it
        lines = [*lines, *([""] if lines else []), *mapped]
    if research_on():
        found = await research(ctx, chat, lines, terms, words, goal, observations)
        lines = [*lines, *([""] if lines else []), *found]
        if (late := _meta(ctx, chat).get("recipe_map") or {}).get("at") != field.get("at"):  # filed meanwhile
            lines = [*lines, "", *_map_lines(late)]
    text, _facts = brief(ctx, goal, tried, observations, lines)
    if R.leaks([text], _sealed_texts(ctx)):  # the whole brief, as the recipe agent would read it
        raise ToolError("the brief repeats text from a sealed task; say what the model should do in your own words")
    searxng.address()  # warm the local web search while the agent looks at datasets; never waits
    stage(ctx, "designing", "the recipe agent is choosing data, model and method")
    res = await _subagent(ctx, RECIPE_AGENT, text, description="recipe: design")
    filed = _meta(ctx, chat).get("recipe_design") or {}
    if not filed or filed.get("at", 0) < started:
        return ToolResult(res.output + "\n\nNo recipe was filed: these are notes, not a recipe; tell the person so." + "".join(f"\n{n}" for n in asked_notes),
                          title="recipe: none filed", metadata=res.metadata)
    fit = filed.get("fit") or {}
    from opentrain.kernel import worklist

    work = worklist.shown(ctx.project, chat)
    out = {"recipe": filed["recipe"], "page": filed["page"], **({"asked_for": asked_notes} if asked_notes else {}),
           **({"work": {"items": [f"{i['id']} {i['title']}: {i['status']}" for i in work["items"]],
                        "note": "Research proposed these; `plan item` records what each one showed."}}
              if work else {}),
           **({"runs_here": {k: fit.get(k) for k in ("summary", "constraints", "options", "next")}}
              if fit and not fit.get("ok") else {}),
           "next": "This is OpenTrain's recommendation: report it as that, never as your own reading or beside one of "
                   "yours. Reply with it in two lines (what it trains on, how), what else was considered "
                   "and why not, in a line, and that they can ask for another"
                   + (f"; it suggests {sm['model']}: if that is a model the person asked for, switch to it with "
                      f"`recipe trainer base_model={sm['model']}`, else mention it in a line"
                      if isinstance(sm := filed["recipe"].get("suggest_model"), dict) and sm.get("model") else "")
                   + (", and runs_here.summary with what you will do about it, in a line" if fit and
                      not fit.get("ok") else "")
                   + (f"; import {', '.join(local)} as datasets (data import) before training: the recipe uses "
                      "them" if (local := [d["url"][8:] for d in filed["recipe"].get("datasets") or []
                                           if str(d.get("url", "")).startswith("project:")
                                           and local_path(ctx, d["url"][8:])
                                           and d["url"][8:] not in project_data(ctx)]) else "")
                   + ". Then plan from it: the chat's data and training recipe are set from it, and "
                   + _runs_with((filed["recipe"].get("training") or {}).get("method"))}
    return ToolResult(json.dumps(out, indent=1, default=str), title="recipe: designed",
                      metadata={**(res.metadata or {}), "artifact": filed["page"]})


def _runs_with(method: Any) -> str:
    """What runs the filed recipe's method: `run dataset` for a built-in one, the design's own script otherwise (it
    refuses a custom method, so saying it trains everything sent custom designs back to SFT)."""
    from opentrain.recipes.defaults import METHODS

    if method in METHODS:
        return ("`run recipe` runs it end to end once the plan's training step is approved: it scores the base, "
                "trains with its method and settings, scores the new version and makes the comparison page, waking "
                "you once; `run dataset` trains alone.")
    return (f"its method ({method or 'custom'}) is not a built-in one: its own script runs with `run command`, "
            "built from the recipe's `how` and `data_steps`, or as the custom rung of `run ladder`, scored on the same "
            "dev slice as the other rungs; `run dataset` runs only the built-in methods.")


def recipe_library(ctx, goal: str | None = None, kind: str | None = None) -> Any:
    """The recipes that already exist for this goal: measured, past runs here, saved, each with how it did."""
    from opentrain.kernel.tools.research import note_links

    base, _ = _model(ctx)
    try:
        g = _goal(ctx, goal)
    except ToolError:
        g = goal or ""
    out = L.existing(g, kind or _kind(ctx), base)
    cites = [r["cite"] for r in out.get("past_runs") or [] if r.get("cite")]
    cites += [f"measured:{n}" for n in (out.get("measured") or {}).get("nearby") or []]
    note_links(ctx, {}, None, None, cites)  # what a run: or measured: source may cite
    return out


def explore_file(ctx, approaches: Any = None, unsettled: str = "", only_one: str = "") -> ToolResult:
    """The explorer's map: every approach with links it opened. Checked here, so the map is of a field that was
    explored, not of what the first search returned."""
    from opentrain.kernel.tools.research import EXPLORE_AGENT, seen_by

    if getattr(getattr(ctx, "agent", None), "name", "") != EXPLORE_AGENT:
        raise ToolError("only the explorer files a map")
    chat = _chat(ctx)
    rows = [{**a, "evidence": [a["evidence"]] if isinstance(a.get("evidence"), str) else a.get("evidence")}
            for a in approaches or [] if isinstance(a, dict)]
    opened = set(seen_by(ctx).get("opened") or [])
    problems: list[str] = []
    if not rows:
        problems.append("map at least one approach")
    for i, a in enumerate(rows):
        name = " ".join(str(a.get("approach") or "").split())
        links = [str(u) for u in a.get("evidence") or []]
        if not name or not str(a.get("how") or "").strip():
            problems.append(f"approaches[{i}] needs approach (its name) and how (how it works and is trained)")
        if unread := [u for u in links if not was_opened(u, opened)] or ([] if links else ["none given"]):
            problems.append(f"approaches[{i}] \"{name or '?'}\": evidence holds only links you opened (`research paper`, "
                            f"`research page`, `data peek`); not opened: {', '.join(unread)}")
    # a later design's brief carries the map, and may not repeat a sealed task: said now, while it can be reworded
    if R.leaks([str(a.get(k) or "") for a in rows for k in ("approach", "how", "model", "measured", "fit")]
               + [unsettled, only_one], _sealed_texts(ctx)):
        problems.append("the map repeats text from a sealed task: say it in your own words")
    if problems:
        raise ToolError("Not filed: " + "; ".join(problems) + ". Fix and file again.")
    mapped = [{"approach": " ".join(str(a["approach"]).split()), "how": str(a.get("how") or "").strip(),
               "model": str(a.get("model") or "").strip(),
               "evidence": [str(u) for u in a.get("evidence") or []], "measured": str(a.get("measured") or "").strip(),
               "fit": str(a.get("fit") or "").strip()} for a in rows]
    from opentrain.recipes.recipe import write_meta

    seen = seen_by(ctx)
    write_meta(ctx.project, chat, {"recipe_map": {"at": time.time(), "approaches": mapped,
                                                  "found": len(seen.get("links") or []), "opened": len(opened),
                                                  "unsettled": unsettled.strip(), "only_one": only_one.strip()}},
               keys=("recipe_map",))
    return ToolResult(f"Map filed: {len(mapped)} approaches. Reply in two lines: the approaches, and what is unsettled.",
                      title=f"map: {len(mapped)} approaches")


def _opened_for(ctx, chat: str) -> set[str]:
    """Links the explorer or the researchers opened for this design: the recipe agent may cite them."""
    from opentrain.recipes.research import link_key

    m = _meta(ctx, chat)
    urls = [u for a in (m.get("recipe_map") or {}).get("approaches") or [] for u in a.get("evidence") or []]
    urls += (m.get("recipe_found") or {}).get("links") or []
    return {link_key(str(u)) for u in urls}


def _map_lines(m: dict[str, Any]) -> list[str]:
    """The chat's map of the field, for a brief."""
    if not m.get("approaches"):
        return []
    about = f" for \u201c{m['question']}\u201d" if m.get("question") else ""
    out = [f"How others do this, as mapped earlier in this chat{about} (each link was opened, and may be cited; the map "
           "may be about something else than this recipe):"]
    for a in m["approaches"]:
        out.append(f"- {a['approach']}: {a['how']}" + (f" Model: {a['model']}." if a.get("model") else "") + (f" Measured: {a['measured']}." if a.get("measured") else "")
                   + (f" Fit: {a['fit']}." if a.get("fit") else "") + " Evidence: " + ", ".join(a["evidence"]))
    if m.get("unsettled"):
        out.append(f"Unsettled: {m['unsettled']}")
    return out


def _map_table(m: dict[str, Any]) -> str:
    """The map as the chat gets it: one row per approach with its links, then what is open and how much was read."""
    cell = lambda x: " ".join(str(x or "").split()).replace("|", "\\|") or "not found"  # noqa: E731
    rows = [f"| {cell(a['approach'])} | {cell(a.get('model'))} | {cell(a['how'])} | {cell(a.get('measured'))} | "
            f"{cell(a.get('fit'))} | {' '.join(a['evidence'])} |" for a in m["approaches"]]
    return "\n".join(["| Approach | Model, and what it was trained on | How it works | Measured | Fit | Opened |",
                      "|---|---|---|---|---|---|", *rows, "",
                      *([f"Not settled: {m['unsettled']}"] if m.get("unsettled") else []),
                      f"The explorer saw {m.get('found') or 0} links and opened {m.get('opened') or 0}."])


async def field_map(ctx, question: str = "") -> ToolResult:
    """The `research map` tool: the explorer maps how others do what the person asked about, as a background job
    (``map_field``). While one runs for the chat, another call returns that one."""
    from opentrain.ot import speak

    chat = _chat(ctx)
    if not getattr(ctx.agent, "primary", True) or (ctx.project.session(ctx.session_id) or {}).get("parent_id"):
        raise ToolError("subagents cannot start subagents")
    if running := _map_running(ctx, chat):
        return ToolResult(f"A map is already running for this chat as job {running['id']}. You will get a "
                          "system reminder with its table.", title="map: already running", metadata={"job_id": running["id"]})
    question = " ".join(question.split())
    if not question and not person_words(ctx):
        raise ToolError("give question: what to map, in a line")
    if why := leaves(ctx, [question]):
        raise ToolError(why)
    job = background(ctx, chat, "map: " + (question or "how others do this")[:60], lambda bg: map_field(bg, question),
                     mark="field_map")
    return ToolResult(speak(f"The map started as job {job['id']}: an explorer searches and opens sources in the "
                            "background. You will get a system reminder with its table. Every other tool stays "
                            f"open meanwhile, and you can answer now with what you know. job_stop {job['id']} stops it."),
                      title="map: exploring", metadata={"job_id": job["id"]})


async def map_field(ctx, question: str = "") -> ToolResult:
    """The map, start to end, as ``field_map``'s job runs it: a first search on the person's words, then the
    explorer, which files only what it opened (``explore_file``). Returns the table for the chat, or that none was
    filed."""
    from opentrain.kernel.tools.general import _subagent
    from opentrain.kernel.tools.research import EXPLORE_AGENT
    from opentrain.recipes.recipe import write_meta

    chat, started = _chat(ctx), time.time()
    heard = person_words(ctx)
    words = own_sentences(heard)
    terms_lines, terms = await meaning(searched(words))
    first = await first_search(ctx, [*([question] if question else []), *words], terms)
    text = "\n".join(["Explore brief", *([f"The question: {question}"] if question else []), *_heard(heard),
                      *([""] + terms_lines if terms_lines else []), *([""] + first if first else []), "",
                      "Their project folder is open to read, glob and grep; never put what is in it in a query.",
                      *machine_lines(ctx, data=False)])
    if R.leaks([text], _sealed_texts(ctx)):
        raise ToolError("the brief repeats text from a sealed task; ask the question in your own words")
    res = await _subagent(ctx, EXPLORE_AGENT, text, description="map: explore")
    m = _meta(ctx, chat).get("recipe_map") or {}
    if m.get("at", 0) < started:
        return ToolResult(res.output + "\n\nNo map was filed: these are notes; tell the person so.",
                          title="map: none filed", metadata=res.metadata)
    if question:
        write_meta(ctx.project, chat, {"recipe_map": {**m, "question": question}}, keys=("recipe_map",))
    return ToolResult(_map_table(m) + "\n\nThe person has not seen this table. A `recipe design` in this chat "
                      "starts from it.", title=f"map: {len(m['approaches'])} approaches", metadata=res.metadata)


def _shown(ctx, chat: str) -> set[str]:
    """Links opened in this design, by the recipe agent or its researchers: what can show a reason."""
    from opentrain.kernel.tools.research import seen_by

    return set(seen_by(ctx).get("opened") or []) | _opened_for(ctx, chat)


def tag_alternatives(ctx, r: D.Recipe, chat: str) -> None:
    """Each option not picked is marked by what its why_not rests on: a source opened here (shown), or an
    expectation no source showed. The card says which, so a guess never reads like a finding."""
    shown = _shown(ctx, chat)
    for a in r.alternatives:
        text = f"{a.get('option', '')} {a.get('why_not', '')}"
        links = _links(text) | {f"arxiv:{x}" for x in re.findall(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b", text)}
        a["evidence"] = "shown" if links & shown else "expected"


def against_quotes(ctx, r: D.Recipe, chat: str) -> list[str]:
    """The filed recipe on the request record: each quote it answers, with what it builds for it (as asked, or an
    alternative), so a reading that swaps what their words name shows against the words themselves."""
    if not r.asked_for:
        return []
    hit = REQ.built(ctx.project, chat, r.id, r.asked_for, r.meant, ids=r.asked_for.get("quotes") or [])
    return [f"{REQ.words(e)}: {REQ.built_words(e)}." for e in hit]


def request_lock(ctx, quote: str = "", reading: str = "", source: str = "", ambiguous: Any = None,
                 check: str = "", supersedes: str = "", measure: Any = None) -> Any:
    """Lock the person's words on the request record, or add a reading (with its source) or a check to a locked
    quote. A quote is never rewritten or removed; a later message of theirs can replace it (``supersedes``)."""
    chat = _chat(ctx)
    if not str(quote or "").strip():
        return {"entries": REQ.entries(ctx.project, chat), "asked_versus_built": REQ.asked_lines(ctx.project, chat)}
    if R.leaks([quote, reading, check], _sealed_texts(ctx)):
        raise ToolError("the record repeats text from a sealed task: lock only what they asked for")
    by = getattr(getattr(ctx, "agent", None), "name", "") or "main"
    amb = None if ambiguous in (None, "") else (ambiguous if isinstance(ambiguous, bool)
                                               else str(ambiguous).strip().lower() in ("true", "yes", "1"))
    opened = None
    if source.startswith(("http://", "https://")):
        opened = was_opened(source, _shown(ctx, chat))
    try:
        e = REQ.lock(ctx.project, chat, quote, by=by, supersedes=supersedes)
        if reading or check or measure or amb is not None:
            e = REQ.note(ctx.project, chat, e["id"], by=by, reading=reading, source=source.strip(),
                         ambiguous=amb, check=check, opened=opened, measure=measure)
    except REQ.RequestError as exc:
        raise ToolError(f"Not recorded: {exc}.") from None
    nudge = ""
    if opened is False:
        nudge = " The source was not opened in this design: open it, so the reading rests on what it says."
    return {"entry": e, "next": "Recorded." + nudge}


def recipe_file(ctx, **payload: Any) -> ToolResult:
    if not is_recipe_agent(ctx):
        raise ToolError("only the recipe agent files a recipe: use recipe design")
    from opentrain.recipes.recipe import get as chat_recipe

    chat = _chat(ctx)
    before = (chat_recipe(ctx.project, chat).get("training") or {}).get("design")
    base, trainer = _model(ctx)  # a picked model is the one trained: another one the evidence favours is a suggestion
    asked = " ".join(str(payload.get("base_model") or "").split())
    switch, kept = False, ""
    if base and asked and asked.lower() != base.lower():
        mw = payload.get("model_why") if isinstance(payload.get("model_why"), dict) else {}
        if _picked_by_recipe(ctx):
            switch = True  # the agent's or an earlier recipe's pick is not the person's: this recipe chooses again
        else:  # the chat's pick stays: another model is a suggestion, and the main agent switches if they want it
            if not payload.get("suggest_model") and mw.get("why") and mw.get("url"):
                payload = {**payload, "suggest_model": {"model": asked, "why": mw["why"], "url": mw["url"]}}
            kept = (f" The chat's model {base} is kept and {asked} is shown as a suggestion: if the person wants "
                    f"{asked}, the main agent switches it with `recipe trainer base_model=<id>`.")
    if base and not switch:
        payload = {**payload, "base_model": base}
        sm = payload.get("suggest_model")
        if isinstance(sm, dict) and str(sm.get("model") or "").strip().lower() == base.lower():
            payload.pop("suggest_model")
    try:
        r = D.check({**payload, "replaces": before or ""})
    except D.RecipeError as exc:
        raise ToolError(f"{exc}. Fix it and file again.") from None
    problems = []  # every one at once, so one more filing fixes them all
    if not base and not (r.base_model and r.model_why):
        problems.append("this chat has no model yet, so the recipe chooses it: base_model, and model_why {why, url} "
                        "saying why it fits (a paper or benchmark you saw, a past run here, or "
                        "said:<their words> when the person named it)")
    # where the model trains is training's question, not the design's: the fit below says it, never a refusal
    problems += unmixable(ctx, r)
    if missing := unsourced(ctx, r, chat):
        problems.append("; ".join(missing) + ". Cite what you opened or a search returned in this design or the "
                        "person gave, what they said (said:<their words>) or approved in the plan (approved:<step "
                        "words>), their data (project:<name>), a saved recipe or a run `recipe library` listed "
                        "(library:, run:, measured:), or mark it an OpenTrain default (default:<what>)")
    if problems:
        raise ToolError("Not filed: " + "; ".join(problems) + ". Fix and file again.")
    tag_alternatives(ctx, r, chat)
    theirs = str((r.model_why or {}).get("url") or "").startswith("said:")  # unsourced checked the quote
    if not base or switch or (theirs and _picked_by_recipe(ctx)):  # it becomes this chat's model, fixed if theirs
        from opentrain.kernel.tools.train import trainer_set

        trainer_set(ctx, base_model=r.base_model, by="person" if theirs else "recipe")
    if r.replaces == r.id or (L.find(r.replaces) or {}).get("replaces") == r.id:  # filing A again after B: no loop
        r.replaces = ""
    from opentrain.app import artifacts as art
    from opentrain.recipes.recipe import intend, write_meta

    if REQ.swaps(r.asked_for):  # another kind than their words name is an alternative, never the thing asked for
        r.asked_for["main"] = False
    against = against_quotes(ctx, r, chat)
    fit = recipe_fit_of(ctx, r)
    p = D.page(r)
    blocks = with_fit(p["blocks"], fit)
    if against:
        blocks = [{"type": "callout", "tone": "warn" if not r.asked_for.get("main", True) else "info",
                   "title": "Against their words", "text": " ".join(against)}, *blocks]
    a = art.save(ctx.project.state, kind=p["kind"], title=p["title"], blocks=blocks,
                 summary=p["summary"], session_id=chat, tab="live")
    pub = r.public()
    meta = _meta(ctx, chat)
    meta["recipe_design"] = {"recipe": pub, "page": a["id"], "version": a["version"], "at": time.time(),
                             **({"fit": fit} if fit else {})}
    write_meta(ctx.project, chat, meta)  # exactly this recipe: nothing of the one it replaces is kept
    L.save({**pub, "page": a["id"], "version": a["version"], "state": str(ctx.project.state),
            "project": ctx.project.directory.name})
    # a design is the whole recipe: the one before it (its settings, filters, mix, what it used) is replaced
    intend(ctx.project, chat, "data", {"name": r.id, "kind": r.kind, "why": r.goal, "design": r.id,
                                       "datasets": [f"{d.name} ({d.url})" for d in r.datasets],
                                       "recipe": r.data_recipe, "steps": r.data_steps}, replace=True)
    intend(ctx.project, chat, "training", {"name": r.id, "method": r.method, "settings": r.settings,
                                           "why": r.why, "design": r.id, "base_model": r.base_model}, replace=True)
    try:
        from opentrain.kernel import worklist

        worklist.build(ctx.project, chat, pub, fit)
    except Exception as e:  # noqa: BLE001 - the work list is a record beside the recipe, never a reason filing fails
        import logging

        logging.getLogger("opentrain").warning("work list not built: %s", e)
    runs = f"\n\nHow it runs here (training reads it; nothing to fix in the recipe): {fit['summary']}" \
        if fit and not fit.get("ok") else ""
    lock = ("\n\n**Against their words:** " + " ".join(against)) if against else ""
    return ToolResult(D.render(r) + lock + "\n\nFiled in the chat's Live view and saved to the recipe library." + kept + runs
                      + " Now reply: the recommended recipe (what it trains on, how), what else you considered and why "
                      "not, and what is least certain.",
                      title="recipe filed", metadata={"artifact": a["id"], "recipe": r.id})


def recipe_fit_of(ctx, r: D.Recipe) -> dict[str, Any] | None:
    """How the recipe runs on this chat's model and trainer (``recipes.fit``); None when that cannot be read."""
    from opentrain.recipes.fit import fit

    try:
        from opentrain.kernel import trainfile

        tf = trainfile.for_chat(ctx.project, _chat(ctx))
        return fit({"method": r.method, "settings": r.settings}, r.base_model or tf.base_model, tf.trainer,
                   kind=r.kind, framework=getattr(tf, "framework", "") or "")
    except Exception:  # noqa: BLE001 - the fit is a note on the recipe, never a reason filing fails
        return None


def with_fit(blocks: list[dict[str, Any]], fit: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The page with one short note (one to three sentences) when the recipe does not run as designed here. Nothing
    is added when it runs as designed."""
    if not fit or fit.get("ok") or not fit.get("summary"):
        return blocks
    return [*blocks, {"type": "callout", "tone": "info", "title": "How it runs here",
                      "text": fit["summary"]}]


def recipe_fit(ctx, framework: str | None = None, trainer: str | None = None, base_model: str | None = None) -> Any:
    """How this chat's recipe runs here: which settings reach the trainer, which do not and where they would, whether
    the model trains on the trainer, and what to do next. ``framework``/``trainer``/``base_model``: ask about another
    choice before switching to it."""
    from opentrain.kernel import trainfile
    from opentrain.recipes.fit import fit
    from opentrain.recipes.recipe import get

    filed = _current(ctx)
    r = D.check(filed["recipe"])
    tf = trainfile.for_chat(ctx.project, _chat(ctx))
    t = get(ctx.project, _chat(ctx)).get("training") or {}
    training = {"method": t.get("method") or r.method, "settings": t.get("settings") or r.settings}
    model = base_model or tf.base_model or r.base_model
    if not model:  # nothing to fit the recipe to yet: said, not a crash
        return {"model": None, "trainer": trainer or tf.trainer, "ok": False,
                "said": trainfile.NO_BASE_MODEL[0].upper() + trainfile.NO_BASE_MODEL[1:]}
    return fit(training, model, trainer or tf.trainer, kind=r.kind,
               framework=framework or getattr(tf, "framework", "") or "")


def show_variant(ctx, vid: str, changes: dict[str, Any], ran: bool = True) -> None:
    """What the chat runs now, on its Live page (updated in place): a variant of the designed recipe, with what
    changed, or the design itself again. The library keeps each variant for its own score."""
    from opentrain.app import artifacts as art

    chat = _chat(ctx)
    filed = _meta(ctx, chat).get("recipe_design") or {}
    if not filed.get("recipe"):
        return
    try:
        r = D.check(filed["recipe"])
    except D.RecipeError:
        return
    p = D.page(r)
    blocks, summary = with_fit(p["blocks"], filed.get("fit")), p["summary"]
    if changes and vid != r.id:
        said = ", ".join(_change_words(r, changes))
        try:  # the page shows the recipe as it runs now: the variant's method and settings, not the design's
            t = {**(filed["recipe"].get("training") or {})}
            if "method" in changes:
                t = {**t, "method": changes["method"], "settings": {}}
            from opentrain.kernel.tools.data import changed_settings, with_settings

            if moved := changed_settings(changes):
                t["settings"] = with_settings(t.get("settings"), moved)
            data = changes["data_recipe"] if isinstance(changes.get("data_recipe"), dict) else filed["recipe"].get("data_recipe")
            p = D.page(D.check({**filed["recipe"], "training": t, "data_recipe": data}))
            blocks = with_fit(p["blocks"], filed.get("fit"))
        except (D.RecipeError, KeyError, TypeError, ValueError):
            pass
        blocks = [{"type": "callout", "tone": "info", "title": f"Changed from the recipe as designed: {said}",
                   "text": "Everything else is the recipe as designed. This variant's runs get their own score, so "
                           "the two can be compared."}, *blocks]
        summary = f"Variant: {said}"
    a = art.save(ctx.project.state, kind=p["kind"], title=p["title"], blocks=blocks, summary=summary,
                 session_id=chat, tab="live")
    if changes and vid != r.id and ran:  # the library keeps variants that trained, each with its score and the
        # page version that shows it; a planned change is only shown
        L.add_variant(r.id, {"id": vid, "changes": changes, "page": a["id"], "version": a["version"],
                             "state": str(ctx.project.state)})


def _change_words(r, changes: dict[str, Any]) -> list[str]:
    """A variant's changes as a person reads them: "epochs 2 → 3", "method sft → rl", "data recipe changed"."""
    out = []
    if "method" in changes:
        out.append(f"method {r.method} → {changes['method']}")
    from opentrain.kernel.tools.data import _SETTING, changed_settings

    design = {_SETTING.get(str(k).lower(), str(k)): v for k, v in (r.settings or {}).items()}
    for k, v in changed_settings(changes).items():
        was = None if "method" in changes else design.get(_SETTING.get(k.lower(), k))
        out.append(f"{k.replace('_', ' ')} {was} → {v}" if was is not None else f"{k.replace('_', ' ')} {v}")
    if "data_recipe" in changes:
        out.append("data recipe changed")
    return out or ["no change"]


def person_messages(ctx, chat: str) -> list[str]:
    """What the person typed in this chat, oldest first: the only words `said:` may quote. Never the agent's
    replies, a job's or subagent's report delivered into the chat (role ``synthetic``), a compaction summary or a
    tool's output; of a message the app wrote around their words (a decision clicked, a plan approved, a command,
    autonomy turned on), only what they typed (``said``, ``Runner.prompt``). What they typed on a question card is
    theirs too, in its place among the messages; an option they picked is not: the agent wrote it."""
    return [text for _, text in person_said(ctx, chat)]


def message_said(m: dict[str, Any]) -> str:
    """A message's words; of one the app wrote around the person's, only what they typed."""
    return (m["said"] if "said" in m else "\n".join(p.get("text") or "" for p in m["parts"] if p["type"] == "text")).strip()


def person_said(ctx, chat: str) -> list[tuple[float, str]]:
    """``person_messages``, each with when it was written."""
    from opentrain.kernel.questions import answers

    out, at = [], 0.0
    for m in ctx.project.messages(chat):
        if m["role"] != "user":
            continue
        at = float((m.get("time") or {}).get("created") or at)
        if text := message_said(m):
            out.append((at, text))
    out += [(a["at"], a["quote"]) for a in answers(ctx.project, chat) if "quote" in a]
    return sorted(out, key=lambda x: x[0])


def person_words(ctx) -> list[str]:
    """The person's messages in the chat this session works for, as the recipe agent reads them (the brief,
    ``chat_read``): one that repeats a sealed task's text is withheld, like the arguments are."""
    sealed = _sealed_texts(ctx)
    return [WITHHELD if R.leaks([m], sealed) else m for m in person_messages(ctx, _chat(ctx))]


def chat_read(ctx, offset: int = 1, limit: int = 20) -> Any:
    """The person's own messages in full, numbered as the brief numbers them, from ``offset``, ``limit`` at a time;
    and the plan steps they approved."""
    heard, first = person_words(ctx), max(1, int(offset))
    page = heard[first - 1:first - 1 + max(1, int(limit))]
    out = {"messages": [{"n": n, "text": t} for n, t in enumerate(page, first)], "of": len(heard),
           "approved": person_approvals(ctx, _chat(ctx))}
    if first - 1 + len(page) < len(heard):
        out["next_offset"] = first + len(page)
    return out


def person_approvals(ctx, chat: str) -> list[str]:
    """The plan steps the person approved in this chat, oldest first, as labelled: the only words `approved:` may
    quote. A step they dropped is in none (``Runner.prompt``)."""
    return [s for m in ctx.project.messages(chat) if m["role"] == "user" for s in m.get("approved") or []]


HEARD_CHARS, HEARD_BUDGET, HEARD_SHORT = 2000, 12_000, 40
"""The brief shows every message the person wrote, each clipped to ``HEARD_CHARS``, up to ``HEARD_BUDGET``
characters in all; past it, messages between the first and the latest are left out, short ones (``HEARD_SHORT``:
"ok", "go on") and older ones first, and the brief says which. A `said:` quote is checked against every message in
full."""


def _heard(messages: list[str]) -> list[str]:
    """The brief's lines with the person's own messages, oldest first."""
    if not messages:
        return ["The person's own words: none in this chat. Nothing in this brief is their choice, so nothing can "
                "be cited as said:."]
    shown = {n: t if len(t) <= HEARD_CHARS else t[:HEARD_CHARS] + "…" for n, t in enumerate(messages, 1)}
    size = sum(map(len, shown.values()))
    for n in sorted(list(shown)[1:-1], key=lambda n: (len(shown[n]) > HEARD_SHORT, n)):
        if size <= HEARD_BUDGET:
            break
        size -= len(shown.pop(n))
    out = ["The person's own words, oldest first. Only these back a said: source, and only for a choice they "
           "made: a question asks, a \"don't\" rules out, a later message overrides an earlier one, and a choice "
           "keeps the scope they gave it."]
    gap: list[int] = []
    for n in range(1, len(messages) + 1):
        if n not in shown:
            gap.append(n)
            continue
        if gap:
            span = f"message {gap[0]}" if len(gap) == 1 else f"messages {gap[0]}–{gap[-1]}"
            out.append(f"({span} not shown; read with `recipe chat offset={gap[0]}`)")
            gap = []
        out.append(f"{n}. " + " ".join(shown[n].split()))
    return out


def quoted(messages: list[str], quote: str) -> bool:
    """``quote`` is the person's own words: they appear, in order, in one of their messages. What they meant by
    them (a question, a choice, something ruled out) is the recipe agent's to read, never the server's."""
    words = " ".join(_words(quote))
    return bool(words) and any(f" {words} " in f" {' '.join(_words(m))} " for m in messages)


def _words(text: str) -> list[str]:
    """Words in any script (Japanese, Arabic, Hindi too): a quote is checked against what the person said."""
    return re.findall(r"\w+", (text or "").lower())


def machine_lines(ctx, data: bool = True) -> list[str]:
    """What this machine can use (``walls.capabilities``): keys by name, logins, GPU accounts, open-model serving,
    the project's datasets (``data``) and the chat's money and time left, as a few lines for a brief."""
    from opentrain.kernel import walls

    caps = walls.capabilities(ctx.project, _chat(ctx))
    if not data:
        caps.pop("data", None)
    return walls.lines(caps)


def project_data(ctx) -> dict[str, str]:
    """The person's own data here, as `project:<name>` sources: each dataset by name, and a coding project's
    traces, agent attempts and mined tasks. Name -> its size, as counts (never rows)."""
    out: dict[str, str] = {}
    state = ctx.project.state
    try:
        from opentrain.data.datasets import Datasets

        for m in Datasets(state).list():
            c = m.get("counts") or {}
            out[m["name"]] = f"{c.get('train', 0)} rows, {c.get('heldout', 0)} held out"
    except Exception:  # noqa: BLE001 - no datasets here
        pass
    try:
        from opentrain.data.tasks import Store

        if n := len(Store(state).ids()):
            out["tasks"] = f"{n} mined tasks"
    except Exception:  # noqa: BLE001
        pass
    try:
        from opentrain.evals.sample import load_attempts

        if n := len(list(load_attempts(state))):
            out["attempts"] = f"{n} agent attempts at the tasks"
    except Exception:  # noqa: BLE001
        pass
    try:
        with (Path(state) / "traces" / "examples.jsonl").open("rb") as f:
            if n := sum(1 for line in f if line.strip()):
                out["traces"] = f"{n} examples from the person's sessions"
    except OSError:
        pass
    return out


PROSE = (".md", ".markdown", ".txt", ".rst", ".adoc", ".org")
"""Text files at the project root that describe things in words: read whole into the research briefs."""
TEXT_CHARS, TEXTS_BUDGET, TEXT_BYTES = 6000, 16_000, 64_000
"""Each of the person's task files is shown up to ``TEXT_CHARS``, all of them up to ``TEXTS_BUDGET``; a file over
``TEXT_BYTES`` is data, not a description, and is left out."""


def _pointed_at(ctx, messages: list[str]) -> list[Path]:
    """Files in the project folder the person named in their messages ("read BRIEF.md", "see docs/task.txt")."""
    root = Path(ctx.project.directory).resolve()
    out = []
    for m in messages:
        for tok in re.findall(r"[\w][\w./-]*", m or ""):
            tok = tok.rstrip("./-")
            if ("." in tok or "/" in tok) and local_path(ctx, tok) and (root / tok).is_file():
                out.append((root / tok).resolve())
    return list(dict.fromkeys(out))


def project_texts(ctx, messages: list[str] | None = None) -> list[tuple[str, str]]:
    """The person's own files that describe the task, as (path, text): the files they pointed at in their
    messages, then the small prose files at the project root (a readme, a brief, notes), chosen by what they are
    (text, small, at the root, or named by the person), never by name. Sealed files, a file repeating a sealed
    task's text, OpenTrain's own code and files that do not read as text are left out; each is clipped to ``TEXT_CHARS``, all to ``TEXTS_BUDGET``."""
    root = Path(ctx.project.directory).resolve()
    picked = _pointed_at(ctx, person_messages(ctx, _chat(ctx)) if messages is None else messages)
    try:
        here = sorted(p for p in root.iterdir() if p.is_file() and not p.name.startswith(".")
                      and p.suffix.lower() in PROSE)
    except OSError:
        here = []
    picked += [p.resolve() for p in here if local_path(ctx, p.name)]
    out, left, sealed = [], TEXTS_BUDGET, _sealed_texts(ctx)
    for p in dict.fromkeys(picked):
        try:
            if p.stat().st_size > TEXT_BYTES:
                continue
            text = p.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        text = text.strip()
        if not text or "\x00" in text or left <= 0 or R.leaks([text], sealed):  # a sealed task's text stays out
            continue
        cut = min(TEXT_CHARS, left)
        shown = text if len(text) <= cut else text[:cut] + "… (clipped; the file reads on)"
        left -= len(shown)
        out.append((str(p.relative_to(root)), shown))
    return out


def task_lines(ctx, goal: str = "", observations: str = "") -> list[str]:
    """The brief's lines with what the task is, beyond the person's messages: the main agent's goal and
    observations, and the person's own files that describe it (``project_texts``), so research is scoped to what
    they will measure, not to what a name suggests."""
    lines = []
    if goal:
        lines.append(f"Goal summary (the main agent's reading of the request, not their choice): {goal}")
    if observations:
        lines.append(f"Observations (the main agent's; unverified unless one names the record it comes from): "
                     f"{observations}")
    texts = project_texts(ctx)
    if texts:
        lines += ["", "The person's files that describe the task (what is measured, what is in and out of scope, "
                  "the rules; they outrank what a benchmark or task name suggests). Research what they measure; "
                  "never put their text in a query:"]
        for path, text in texts:
            lines += [f"--- project:{path}", text]
        lines.append("---")
    return lines


def local_path(ctx, name: str) -> bool:
    """``project:<name>`` names a file or folder of the person's in the project folder (not imported yet)."""
    from opentrain.kernel.tools.paths import reads_own_source, sealed

    name = name.strip()
    if not name or name.startswith(("/", "~")) or ".." in Path(name).parts:
        return False
    root = Path(ctx.project.directory).resolve()
    p = (root / name).resolve()
    try:
        p.relative_to(root)
    except ValueError:
        return False
    return p.exists() and not sealed(ctx.project, p) and not reads_own_source(ctx.project, str(p))


def _links(text: str) -> set[str]:
    from opentrain.recipes.research import link_key

    # a link ends where URL characters end: at a space, a quote, a bracket, or punctuation in any script (。、，)
    out = set()
    for u in re.findall(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+", text or ""):
        u = u.rstrip(".,;:!?'")
        while u.endswith(")") and u.count(")") > u.count("("):  # "(see https://x/y)": the bracket is the sentence's
            u = u[:-1]
        out.add(link_key(u))
    return out


def unsourced(ctx, r: D.Recipe, chat: str) -> list[str]:
    """What in the recipe claims a source the design never saw: a link no search returned, nothing opened and the
    person did not give, a `said:` that is no choice they made in their messages, data that is not here, a saved
    recipe that does not exist, a measured run `recipe library` never showed. Empty when every source is real."""
    from opentrain.kernel.tools.research import seen_by

    seen_meta = seen_by(ctx)
    seen = set(seen_meta.get("links") or [])
    cites = [str(c) for c in seen_meta.get("cites") or []]
    heard, approved = person_messages(ctx, chat), person_approvals(ctx, chat)
    given = set().union(*map(_links, heard))
    given |= _opened_for(ctx, chat)  # the explorer or the researchers opened them for this design
    saved = {x.get("id") for x in L.saved()}
    here = project_data(ctx)
    out = []

    def bad(url: str) -> str | None:
        if url.startswith(("http://", "https://")):
            ok = was_opened(url, seen | given)  # the same rule as findings and the explorer's map
            return None if ok else "was not returned by a search, opened in this design, or given by the person"
        if url.startswith("said:"):
            return None if quoted(heard, url[5:]) else "is not in any message the person wrote"
        if url.startswith("approved:"):
            return None if quoted(approved, url[9:]) else "is not a plan step the person approved"
        if url.startswith("project:"):
            name = url[8:].strip()
            if name in here or local_path(ctx, name):
                return None
            return (f"is not data or a file in this project (datasets here: {', '.join(here) or 'none'}; a file or "
                    "folder is its path inside the project folder)")
        if url.startswith("library:"):
            return None if url[8:].strip() in saved else "is not a saved recipe"
        if url.startswith("run:"):
            ok = url.strip().lower() in {c.lower() for c in cites if c.startswith("run:")}
            return None if ok else "is not a run `recipe library` showed: cite the run: it lists, as written"
        if url.startswith("measured:"):
            quote = " ".join(_words(url[9:]))
            notes = [" ".join(_words(c[9:])) for c in cites if c.startswith("measured:")]
            # the note as listed, or its start: a stray fragment ("4 labels") could be anything
            ok = bool(quote) and any(n == quote or (n.startswith(quote) and len(quote.split()) >= 4) for n in notes)
            return None if ok else "is not a measured run `recipe library` showed: cite the measured: it lists"
        return None  # default: (shown as an OpenTrain default); generated: (data the recipe makes)

    for i, d in enumerate(r.datasets):
        if why := bad(d.url):
            out.append(f"datasets[{i}] {d.url} {why}")
    for i, x in enumerate(r.sources):
        if why := bad(x.url):
            out.append(f"sources[{i}] {x.url} {why}")
    if r.starts_from and (why := bad(r.starts_from)):
        out.append(f"starts_from {r.starts_from} {why}")
    if r.model_why and (why := bad(r.model_why["url"])):
        out.append(f"model_why.url {r.model_why['url']} {why}")
    if r.suggest_model and (why := bad(r.suggest_model["url"])):
        out.append(f"suggest_model.url {r.suggest_model['url']} {why}")
    return out


def unmixable(ctx, r: D.Recipe) -> list[str]:
    """Mix names the run could not find. A dataset run's mix draws rows by name: the person's datasets here, the
    recipe's own datasets (named as they will be imported), and ``traces``, the person's agent sessions already
    turned into chat examples. Mined tasks and attempts are not rows (a task is a repo and its tests): they train
    through the coding run, ``run build``."""
    from opentrain.data.datasets import NAME

    mix = (r.data_recipe or {}).get("mix") or {}
    if not mix or r.kind == "coding":  # a coding mix weighs sources (attempts, traces, public), not datasets
        return []
    here = project_data(ctx)
    listed = {d.name for d in r.datasets}
    out = []
    for n in mix:
        if n in ("tasks", "attempts") and n in here and not _is_dataset(ctx, n):
            out.append(f"mix {n!r}: mined tasks and attempts are not rows of a dataset; they train through the coding "
                       "run (data build), or leave them out of this mix")
        elif n in here:
            continue
        elif n not in listed:
            out.append(f"mix {n!r} is neither the person's data here ({', '.join(sorted(here)) or 'none'}) nor "
                       "a dataset this recipe lists")
        elif n.startswith("project:"):
            out.append(f"mix {n!r}: project:<path> is where a dataset comes from (its url), not its name; name it "
                       f"(e.g. {re.sub(r'[^a-z0-9._-]+', '-', n[8:].lower()).strip('-.') or 'data'!r}) in datasets and the mix")
        elif not NAME.match(n):
            out.append(f"mix {n!r}: a dataset is imported under a lowercase name (letters, digits, . - _): name "
                       "it so in datasets and the mix")
    return out


def _is_dataset(ctx, name: str) -> bool:
    try:
        from opentrain.data.datasets import Datasets

        return Datasets(ctx.project.state).exists(name)
    except Exception:  # noqa: BLE001
        return False


def _current(ctx) -> dict[str, Any]:
    filed = _meta(ctx, _chat(ctx)).get("recipe_design") or {}
    if not filed:
        raise ToolError("no recipe designed in this chat yet: recipe design")
    return filed


def recipe_show(ctx) -> Any:
    """The recipe designed for this chat, and what the run has used of it so far."""
    from opentrain.recipes.recipe import get

    filed = _current(ctx)
    r = get(ctx.project, _chat(ctx))
    t = r.get("training") or {}
    return {"recipe": filed["recipe"], "page": filed["page"],
            **({"asked_versus_built": asked} if (asked := REQ.asked_lines(ctx.project, _chat(ctx))) else {}),
            **({"running": {"variant": t["variant"], "changes": t.get("changes"), "method": t.get("method"),
                            "settings": t.get("settings")}} if t.get("variant") else {}),
            "used": {p: (r.get(p) or {}).get("used") for p in ("data", "training")}}


def recipe_export(ctx, out: str = "recipes") -> Any:
    """Write this chat's recipe as Markdown and JSON into the project, to share or publish. Recipes hold no data
    rows: only dataset links, steps, settings and sources."""
    filed = _current(ctx)
    pub = filed["recipe"]
    d = Path(out).expanduser()
    d = d if d.is_absolute() else ctx.project.directory / d
    d.mkdir(parents=True, exist_ok=True)
    r = D.check(pub)
    name = re.sub(r"[^a-z0-9-]", "", r.id) or "recipe"
    md, js = d / f"{name}.md", d / f"{name}.json"
    md.write_text(D.render(r) + "\n")
    js.write_text(json.dumps(pub, indent=1, default=str) + "\n")
    return {"files": [str(md), str(js)], "id": r.id}


def tools() -> list[Tool]:
    S = schema
    T = lambda *a, **k: Tool(*a, group="train", **k)  # noqa: E731
    obj, arr = {"type": "object"}, {"type": "array", "items": {"type": "object"}}
    strs = {"type": "array", "items": {"type": "string"}}
    return [
        T("recipe_design", "Design a training recipe with its sources. A subagent with "
          "its own context finds datasets on Hugging Face and Kaggle and what papers and practice measured, "
          "compares that with the recipes that already exist (measured runs, past runs here, saved recipes), "
          "and files one recipe (datasets, data steps, method and settings, eval), every choice "
          "with its source. The recipe becomes this chat's data and training recipe (its settings the starting points "
          "for its method's rung) and a page in Live. "
          "It returns at once: the research runs in the background as a job (often 10 to 40 minutes), and the recipe "
          "wakes you when it is filed (one design runs per chat at a time). Until then a plan that trains and every "
          "job that trains are held: tell the person it is running and end your turn; the recipe is OpenTrain's "
          "answer, so give none of your own meanwhile. "
          "The recipe agent reads the person's own messages in this chat: only those make a choice theirs. "
          "Their messages are kept whole. `asked_for` (optional): the sentence(s) that say what they want, copied "
          "word for word; these go on the request record and are searched as written first (then their other "
          "sentences, and the terms in them on the Hugging Face Hub). Never a project, company or person's name. "
          "`goal`: what the model should do, in a line (defaults to the chat's goal), keeping their name for the "
          "thing. Never a plan of your own: it researches first. `observations`: what you checked, each "
          "with where (a file, a run, a tool's result). Never their code, repo names or data rows. `tried`: after "
          "a run fell short, what ran and the numbers.",
          S({"asked_for": {"type": "array", "items": {"type": "string"}}, "goal": {"type": "string"},
             "observations": {"type": "string"}, "tried": {"type": "string"}}), recipe_design,
          title=lambda a: "recipe: " + (a.get("goal") or "design")[:60]),
        T("field_map", "Map how others do something, from sources that are opened: who built what, on which model, how it "
          "was trained, what was measured, with links. For an open question about a field (how are people doing this, "
          "what exists, ideas), where a few searches show titles. It picks no recipe and trains nothing. It returns at "
          "once: an explorer works in the background as a job, usually for some minutes, on the person's model "
          "account, and its table reaches you as a reminder. `question`: what to map, in a line, without their code, "
          "repo names or data; by default the person's own messages in this chat.",
          S({"question": {"type": "string"}}), field_map,
          title=lambda a: "map: " + (a.get("question") or "how others do this")[:60]),
        T("explore_file", "File the map of approaches (explorer only). `approaches` [{approach, model: the model it "
          "runs and what it was trained on, or that it was not trained, how, evidence: "
          "[links you opened], measured, fit}] (`only_one`: why only one exists, when you map one); `unsettled`: what you could not settle.",
          S({"approaches": arr, "unsettled": {"type": "string"}, "only_one": {"type": "string"}}, ["approaches"]),
          explore_file, title=lambda a: f"map: {len(a.get('approaches') or [])} approaches"),
        T("research_plan", "File the research questions (research lead only). `questions` [{question, goal}], "
          "one per researcher.",
          S({"questions": arr}, ["questions"]), research_plan,
          title=lambda a: f"plan: {len(a.get('questions') or [])} questions"),
        T("research_review", "Review all findings so far (research lead only). `follow_ups` [{question, known, "
          "missing, affects}], each a gap a source could settle that could change the recipe; "
          "`measure`: what only a measurement on their task can settle; `summary`: what you conclude.",
          S({"follow_ups": arr, "measure": {"type": "array", "items": {"type": "string"}},
             "summary": {"type": "string"}}, []), research_review,
          title=lambda a: f"review: {len(a.get('follow_ups') or [])} follow-ups"),
        T("findings_file", "File your findings as [{finding, url, quote}] (researcher only). Each url a link you "
          "opened, quote a short line from it; `unsettled`: what you could not settle.",
          S({"findings": {"type": "array", "items": {"type": "object", "properties": {
              "finding": {"type": "string", "description": "what the source shows (claim also works)"},
              "url": {"type": "string", "description": "a link you opened"},
              "quote": {"type": "string", "description": "a short line from it"}}, "required": ["finding", "url"]}},
             "unsettled": {"type": "string"}}, ["findings"]), findings_file,
          title=lambda a: f"findings: {len(a.get('findings') or [])}"),
        T("recipe_library", "The recipes that already exist for a goal: OpenTrain's measured runs, past runs on this "
          "machine with their gain, and the closest saved recipes with how they did. Candidates to compare with "
          "what you find, and sources (library:<id>, run:<name>) when one fits.",
          S({"goal": {"type": "string"}, "kind": {"type": "string"}}, []), recipe_library),
        T("recipe_file", "File the designed recipe (recipe agent only). It becomes the recipe that runs: "
          "`data_recipe` is the data builder's own recipe {filters, mix} and `training` {method: "
          "prompt|sft|rejection|opd|rl|custom, settings, why} is what `run dataset` trains with. Also: goal, kind, "
          "base_model (the chat's model when it has one), datasets [{name, url, size, use}], how (custom: how it "
          "runs) and data_steps [str] (how the training data is made and prepared, in order, each from a source: the "
          "train agent builds them before training), options [{choice, values, why, compare}] (choices only a "
          "measurement settles, its pick first), sources [{claim, url}], eval, starts_from (the existing recipe it reuses), "
          "alternatives [{option, why_not}] (shown as 'Also considered', each marked shown when its why_not links "
          "a source opened here, else expected), "
          "meant {term, means, url} (optional: what you took a term of theirs to mean, and where it says so), "
          "asked_for {what, main, instead, url, quotes} (the kind their words name, whether this builds it, and if "
          "not why; quotes: the request record ids it answers, from the brief; shown beside those words), baseline {option, why} (the conventional option "
          "the eval compares with), keep (which one is kept, by what measure), "
          "suggest_model {model, why, url} (optional: another model the evidence favours, shown as a suggestion), "
          "model_why {why, url} (when the chat has no model yet: why the recipe chose base_model), "
          "gaps. A url is a link this design opened or a search returned or the person gave (arXiv:<id>, a "
          "Hugging Face id or a bare address work too), said:<the person's words>, approved:<a plan step they "
          "approved>, project:<name> (their data here), library:<id>, a run: or measured: as `recipe library` "
          "lists it, or default:<what> for an OpenTrain default. Refused, with the reason, when a dataset has no "
          "link, a mix names data that is not here or listed, or a source was never seen; every problem is listed "
          "at once. No length limits: write each field as short as it can be and as long as it needs.",
          S({"goal": {"type": "string"}, "kind": {"type": "string"}, "base_model": {"type": "string"},
             "datasets": arr, "data_recipe": obj, "data_steps": strs, "training": obj, "how": {"type": "string"},
             "options": {"type": "array", "items": obj},
             "sources": arr,
             "eval": {"type": "string"}, "starts_from": {"type": "string"}, "alternatives": arr,
             "gaps": {"type": "string"}, "suggest_model": obj, "model_why": obj, "meant": {"type": ["object", "array"]},
             "asked_for": obj, "baseline": obj, "keep": {"type": "string"}},
            ["goal", "datasets", "training", "sources", "eval"]),
          recipe_file),
        T("chat_read", "The person's own messages in this chat in full, numbered as the recipe brief numbers them, "
          "and the plan steps they approved: what the brief left out or clipped. `offset`: the first message's "
          "number; `limit`: how many.",
          S({"offset": {"type": "integer"}, "limit": {"type": "integer"}}, []), chat_read),
        T("request_lock", "Lock the person's exact words on the request record, or add a reading or a check to them. "
          "`quote`: their words, copied from one of their messages (checked; never rewritten or removed); "
          "`reading`: what you take them to mean; `source`: where that reading came from (a model card, paper or "
          "docs you opened; plain words need none); `ambiguous`: true when they can fairly be read more than one "
          "way; `check`: how the delivered model will be tested against them, in words; `measure`: the same check "
          "as numbers OpenTrain compares itself ({op: < <= > >= or beats_base, "
          "metric: as the test records it, pass_rate or mean_score for a per-row test; value: in that metric's own units; unit: what value is counted in, as the test records it, needed for the check to be compared (a per-row test's pass rate and score are fractions 0-1); a unit that differs from the test's leaves the check unverified}); `supersedes`: the entry a later message of theirs replaces. No "
          "quote: the record, with asked versus built.",
          S({"quote": {"type": "string"}, "reading": {"type": "string"}, "source": {"type": "string"},
             "ambiguous": {"type": "boolean"}, "check": {"type": "string"}, "supersedes": {"type": "string"},
             "measure": {"type": "object", "properties": {
                 "metric": {"type": "string"}, "op": {"type": "string", "enum": ["<", "<=", ">", ">=", "beats_base"]},
                 "value": {"type": "number"}, "unit": {"type": "string"}}, "required": ["metric", "op"]}}, []),
          request_lock, title=lambda a: "request: " + (a.get("quote") or "record")[:60]),
        T("recipe_show", "The recipe designed for this chat and what the run has used of it.", S({}, []), recipe_show),
        T("recipe_fit", "How this chat's recipe runs here: the settings that reach the trainer and those that do not, "
          "whether the model trains on this trainer, and the next step. It also says where else it trains. Pass "
          "trainer, base_model or framework to ask about another choice before switching.",
          S({"trainer": {"type": "string"}, "base_model": {"type": "string"}, "framework": {"type": "string"}}, []),
          recipe_fit),
        T("recipe_export", "Write this chat's recipe into the project as Markdown and JSON, to share or publish (no data "
          "rows: dataset links, steps, settings, sources). `out`: folder, default recipes/.",
          S({"out": {"type": "string"}}, []), recipe_export),
    ]
