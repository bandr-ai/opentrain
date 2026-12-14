"""Designing the training recipe: goal in, one recipe out, before the first training run.

``recipe_design`` hands a brief to the recipe agent, which works in its own session: it finds datasets
(``dataset_search``, ``dataset_peek``) and what papers and practice measured (``research_search``,
``paper_read``, ``page_read``), then compares that with the recipes that already exist (``recipe_library``)
and files one recipe with ``recipe_file``. The recipe lands as a page on the chat's Live tab, is saved to the recipe library, and
becomes this chat's data and training recipe, so the run trains from it.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from opentrain.kernel.tool import Tool, ToolError, ToolResult, schema
from opentrain.kernel.tools.research import RECIPE_AGENT, _sealed_texts, is_recipe_agent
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
    """This chat's base model and trainer, or empty strings when there is no Trainfile."""
    try:
        from opentrain.kernel import trainfile

        tf = trainfile.for_chat(ctx.project, _chat(ctx))
        return tf.base_model or "", tf.trainer or ""
    except Exception:  # noqa: BLE001 - a brief without the Trainfile still helps
        return "", ""


def _kind(ctx) -> str:
    from opentrain.recipes.recipe import get

    kind = (get(ctx.project, _chat(ctx)).get("data") or {}).get("kind")
    if kind:
        return str(kind)
    try:
        from opentrain.data.tasks import Store

        if Store(ctx.project.state).ids():
            return "coding"
    except Exception:  # noqa: BLE001
        pass
    return "other"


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


def brief(ctx, goal: str, tried: str = "") -> tuple[str, dict[str, Any]]:
    """What the recipe agent needs: the goal, the model and trainer, the budget, the data here and what was tried.
    The recipes that already exist are left out on purpose: the agent searches first, then compares with them
    (``recipe_library``), so a past recipe does not decide what it looks for. Never the person's code, data rows or task text: only shapes and sizes."""
    base, trainer = _model(ctx)
    kind = _kind(ctx)
    facts: dict[str, Any] = {"goal": goal, "base_model": base, "trainer": trainer, "kind": kind}
    lines = ["Recipe brief", f"Goal: {goal}", f"Task kind: {kind}."]
    if base:
        from opentrain.recipes.defaults import teacher_for

        teacher = teacher_for(base, trainer)
        lines.append(f"Base model: {base} on {trainer}, LoRA. Built-in methods: prompt, sft, rejection, rl"
                     + (f", opd (teacher {teacher})" if teacher else "") + "; anything else is custom.")
    try:
        from opentrain.kernel import trainfile
        from opentrain.kernel.budget import budget_left

        tf = trainfile.for_chat(ctx.project, _chat(ctx))
        lines.append(f"Budget left: ${budget_left(ctx.project, _chat(ctx)):.2f} of {tf.budget.describe()}.")
    except Exception:  # noqa: BLE001
        pass
    try:
        from opentrain.app import views

        ts = views.data(ctx.project, _chat(ctx)).get("training_set") or {}
        if ts.get("examples"):
            lines.append(f"Data here: {ts['examples']} examples ({ts.get('from_traces', 0)} from the person's "
                         f"traces, {ts.get('from_tasks', 0)} from solved tasks).")
    except Exception:  # noqa: BLE001
        pass
    if tried:
        lines.append(f"Tried so far: {tried}")
    known = what_is_known(goal, kind, base)
    facts["known"] = known
    lines += ["", "Known already (decide from this what to search; nothing here is a reason to skip a part "
              "that has no source):",
              f"- Data: {known['data']}",
              f"- Method and settings: {known['method']}",
              "", "Search with these facts, never the person's code, repo names or data: " + known["context"],
              "", "Every choice in the recipe needs a source: what the person said, a measured run, or a page or "
              "paper you opened or a search returned in this design; an OpenTrain default is marked as one. File "
              "with `recipe file`, then reply: the recommended recipe, what else you considered and why not, and "
              "what is least certain."]
    return "\n".join(lines), facts


def what_is_known(goal: str, kind: str, base: str) -> dict[str, str]:
    """For the brief: which parts of the recipe already have evidence here, so the agent searches what has none.
    Counts and names only, never a recipe to copy: the agent reads them with `recipe library`."""
    size = L.size_b(base) if base else None
    ex = L.existing(goal, kind, base) if base else {"measured": {}, "past_runs": [], "saved": []}
    runs = ex.get("past_runs") or []
    gained = [r for r in runs if (r.get("ci") or [0])[0] > 0]
    nearby = (ex.get("measured") or {}).get("nearby") or []
    saved = ex.get("saved") or []
    method = (f"{len(runs)} measured run{'s' if len(runs) != 1 else ''} of {kind} work on similar models here"
              + (f", {len(gained)} with a certain gain" if runs else "")
              + (f"; {len(nearby)} of OpenTrain's own measured runs fit" if nearby else "")
              + (f"; {len(saved)} saved recipe{'s' if len(saved) != 1 else ''} for similar goals" if saved else "")
              + " (`recipe library` shows them)") if (runs or nearby or saved) else "nothing measured for this kind of work yet"
    data = "nothing named; see `Data here` above for what this project has"
    context = (f"task kind {kind}" + (f", base model {base}" + (f" ({size:g}B)" if size else "") if base else "")
               + ". Add the field's own terms for the method and the data.")
    return {"data": data, "method": method, "context": context}


def refuse_undesigned(ctx: Any, skip_reason: str | None) -> None:
    """Training starts from a designed recipe: `run train`, `run dataset` and `run ladder` refuse without one, unless
    ``skip_reason`` says why (recorded with the run). A smoke run is a check and is never refused here."""
    from opentrain.recipes.recipe import get as chat_recipe

    if (skip_reason or "").strip():
        return
    if (chat_recipe(ctx.project, ctx.session_id).get("training") or {}).get("design"):
        return
    raise ToolError("Not started: this chat has no designed recipe. Run `recipe design` with the goal and what the "
                    "person said first: it keeps their choices and fills in the rest, and when they gave the whole "
                    "recipe it only checks it runs. If the person asked to train now without one, pass skip_reason "
                    "quoting them: it is recorded with the run.")


async def recipe_design(ctx, goal: str | None = None, tried: str = "") -> ToolResult:
    from opentrain.kernel.tools.general import _subagent

    goal = _goal(ctx, goal)
    if R.leaks([goal, tried or ""], _sealed_texts(ctx)):
        raise ToolError("the goal repeats text from a sealed task; say what the model should do in your own words")
    chat = _chat(ctx)
    started = time.time()
    meta = _meta(ctx, chat)
    meta["recipe_said"] = goal  # what the person said, in their words: `said:` sources are checked against it
    ctx.project.store.update("session", chat, {"metadata": meta})
    text, _facts = brief(ctx, goal, tried)
    searxng.address()  # warm the local web search while the agent looks at datasets; never waits
    res = await _subagent(ctx, RECIPE_AGENT, text, description="recipe: design")
    filed = _meta(ctx, chat).get("recipe_design") or {}
    if not filed or filed.get("at", 0) < started:
        return ToolResult(res.output + "\n\nNo recipe was filed: these are notes, not a recipe. Say so, and do not "
                          "build a plan step on them.", title="recipe: none filed", metadata=res.metadata)
    out = {"recipe": filed["recipe"], "page": filed["page"],
           "next": "Reply with the recommended recipe in two lines (what it trains on, how), what else was considered "
                   "and why not, in a line, and that they can ask for another. Then plan from it: the chat's data and "
                   "training recipe are set from it, and `run dataset` trains with its method and settings."}
    return ToolResult(json.dumps(out, indent=1, default=str), title="recipe: designed",
                      metadata={**(res.metadata or {}), "artifact": filed["page"]})


def recipe_library(ctx, goal: str | None = None, kind: str | None = None) -> Any:
    """The recipes that already exist for this goal: measured, past runs here, saved, each with how it did."""
    base, _ = _model(ctx)
    try:
        g = _goal(ctx, goal)
    except ToolError:
        g = goal or ""
    return L.existing(g, kind or _kind(ctx), base)


def recipe_file(ctx, **payload: Any) -> ToolResult:
    if not is_recipe_agent(ctx):
        raise ToolError("only the recipe agent files a recipe: use recipe design")
    from opentrain.recipes.recipe import get as chat_recipe

    chat = _chat(ctx)
    before = (chat_recipe(ctx.project, chat).get("training") or {}).get("design")
    try:
        r = D.check({**payload, "replaces": before or ""})
    except D.RecipeError as exc:
        raise ToolError(f"{exc}. Fix it and file again.") from None
    if missing := unsourced(ctx, r, chat):
        raise ToolError("Not filed: " + "; ".join(missing) + ". Cite what you opened or a search returned in this "
                        "design, what the person said (said:<their words>), a saved recipe or measured run "
                        "(library:, run:, measured:), or mark it an OpenTrain default (default:<what>). Then file again.")
    if r.replaces == r.id:
        r.replaces = ""
    from opentrain.app import artifacts as art
    from opentrain.recipes.recipe import intend

    p = D.page(r)
    a = art.save(ctx.project.state, kind=p["kind"], title=p["title"], blocks=p["blocks"], summary=p["summary"],
                 session_id=chat, tab="live")
    pub = r.public()
    meta = _meta(ctx, chat)
    meta["recipe_design"] = {"recipe": pub, "page": a["id"], "at": time.time()}
    ctx.project.store.update("session", chat, {"metadata": meta})
    L.save({**pub, "page": a["id"], "state": str(ctx.project.state), "project": ctx.project.directory.name})
    intend(ctx.project, chat, "data", {"name": r.id, "kind": r.kind, "why": r.goal, "design": r.id,
                                       "datasets": [f"{d.name} ({d.url})" for d in r.datasets],
                                       "recipe": r.data_recipe, "steps": r.data_steps})
    intend(ctx.project, chat, "training", {"name": r.id, "method": r.method, "settings": r.settings,
                                           "why": r.why, "design": r.id})
    return ToolResult(D.render(r) + "\n\nFiled on the chat's Live tab and saved to the recipe library. Now reply: "
                      "the recommended recipe (what it trains on, how), what else you considered and why not, and "
                      "what is least certain.",
                      title="recipe filed", metadata={"artifact": a["id"], "recipe": r.id})


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def unsourced(ctx, r: D.Recipe, chat: str) -> list[str]:
    """What in the recipe claims a source the design never saw: a link no search returned and nothing opened, a
    `said:` the person did not say, a saved recipe that does not exist. Empty when every source is real."""
    from opentrain.kernel.tools.research import seen_by
    from opentrain.recipes.research import link_key

    seen = set(seen_by(ctx).get("links") or [])
    said = " ".join(_words(_meta(ctx, chat).get("recipe_said") or ""))
    saved = {x.get("id") for x in L.saved()}
    out = []

    def bad(url: str) -> str | None:
        if url.startswith(("http://", "https://")):
            return None if link_key(url) in seen else "was not returned by a search or opened in this design"
        if url.startswith("said:"):
            quote = " ".join(_words(url[5:]))
            return None if quote and quote in said else "is not what the person said"
        if url.startswith("library:"):
            return None if url[8:].strip() in saved else "is not a saved recipe"
        return None  # run:, measured: (from recipe library), default: (shown as a default)

    for i, d in enumerate(r.datasets):
        if why := bad(d.url):
            out.append(f"datasets[{i}] {d.url} {why}")
    for i, x in enumerate(r.sources):
        if why := bad(x.url):
            out.append(f"sources[{i}] {x.url} {why}")
    if r.starts_from and (why := bad(r.starts_from)):
        out.append(f"starts_from {r.starts_from} {why}")
    return out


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
    return {"recipe": filed["recipe"], "page": filed["page"],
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
        T("recipe_design", "Design this run's training recipe before the first training run, in a subagent with "
          "its own context: it finds datasets on Hugging Face and Kaggle and what papers and practice measured, "
          "compares that with the recipes that already exist (measured runs, past runs here, saved recipes), "
          "and files one recipe (datasets, data steps, method and settings, eval), every choice "
          "with its source. The recipe becomes this chat's data and training recipe and a page on the Live tab. "
          "`goal`: what the model should do, plus anything they said about the data, method or settings, in their "
          "words; never their code, repo names or data rows (defaults to the chat's goal). `tried`: after a run fell short, what ran and the numbers.",
          S({"goal": {"type": "string"}, "tried": {"type": "string"}}, []), recipe_design,
          title=lambda a: "recipe: " + (a.get("goal") or "design")[:60]),
        T("recipe_library", "The recipes that already exist for a goal: OpenTrain's measured runs, past runs on this "
          "machine with their gain, and the closest saved recipes with how they did. Candidates to compare with "
          "what you find, and sources (library:<id>, run:<name>) when one fits.",
          S({"goal": {"type": "string"}, "kind": {"type": "string"}}, []), recipe_library),
        T("recipe_file", "File the designed recipe (recipe agent only). It becomes the recipe that runs: "
          "`data_recipe` is the data builder's own recipe {filters, mix} and `training` {method: "
          "prompt|sft|rejection|opd|rl|custom, settings, why} is what `run dataset` trains with. Also: goal, kind, "
          "base_model, datasets [{name, url, license, size, use}], how and data_steps [str] (custom only: what its "
          "own script does), sources [{claim, url}], eval, starts_from (the existing recipe it reuses), "
          "alternatives [{option, why_not}] (shown as 'Also considered'), gaps. A url is a link this design "
          "opened or a search returned, said:<the person's words>, library:<id>, run:<name>, measured:<note>, or "
          "default:<what> for an OpenTrain default. Refused, with the reason, when a dataset has no link, licence "
          "or size, or a source was never seen.",
          S({"goal": {"type": "string"}, "kind": {"type": "string"}, "base_model": {"type": "string"},
             "datasets": arr, "data_recipe": obj, "data_steps": strs, "training": obj, "how": {"type": "string"},
             "sources": arr,
             "eval": {"type": "string"}, "starts_from": {"type": "string"}, "alternatives": arr,
             "gaps": {"type": "string"}}, ["goal", "base_model", "datasets", "training", "sources", "eval"]),
          recipe_file),
        T("recipe_show", "The recipe designed for this chat and what the run has used of it.", S({}, []), recipe_show),
        T("recipe_export", "Write this chat's recipe into the project as Markdown and JSON, to share or publish (no data "
          "rows: dataset links, steps, settings, sources). `out`: folder, default recipes/.",
          S({"out": {"type": "string"}}, []), recipe_export),
    ]
