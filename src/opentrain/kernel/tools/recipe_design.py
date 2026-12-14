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
    lines.append("Search datasets and papers first. Then compare what you found with the recipes that already "
                 "exist (`recipe library`), pick one, file it with `recipe file`, then three lines.")
    return "\n".join(lines), facts


async def recipe_design(ctx, goal: str | None = None, tried: str = "") -> ToolResult:
    from opentrain.kernel.tools.general import _subagent

    goal = _goal(ctx, goal)
    if R.leaks([goal, tried or ""], _sealed_texts(ctx)):
        raise ToolError("the goal repeats text from a sealed task; say what the model should do in your own words")
    chat = _chat(ctx)
    started = time.time()
    text, _facts = brief(ctx, goal, tried)
    searxng.address()  # warm the local web search while the agent looks at datasets; never waits
    res = await _subagent(ctx, RECIPE_AGENT, text, description="recipe: design")
    filed = _meta(ctx, chat).get("recipe_design") or {}
    if not filed or filed.get("at", 0) < started:
        return ToolResult(res.output + "\n\nNo recipe was filed: these are notes, not a recipe. Say so, and do not "
                          "build a plan step on them.", title="recipe: none filed", metadata=res.metadata)
    out = {"recipe": filed["recipe"], "page": filed["page"],
           "next": "Reply in two lines: what the recipe trains on and how. Plan its steps from it; the chat's data "
                   "and training recipe are already set from it (`recipe show`)."}
    return ToolResult(json.dumps(out, indent=1, default=str), title="recipe: designed",
                      metadata={**(res.metadata or {}), "artifact": filed["page"]})


def recipe_library(ctx, goal: str | None = None, kind: str | None = None) -> Any:
    """The recipes that already exist for this goal: measured, past runs here, saved. The recipe agent sees them
    only after it has searched, so they are compared with what it found rather than deciding what it looks for."""
    if is_recipe_agent(ctx) and not R.Budget.load(_meta(ctx, ctx.session_id)).calls:
        raise ToolError("search first: datasets (data search) and papers (research search), then compare what you "
                        "found with the recipes that already exist")
    base, _ = _model(ctx)
    try:
        g = _goal(ctx, goal)
    except ToolError:
        g = goal or ""
    return L.existing(g, kind or _kind(ctx), base)


def recipe_file(ctx, **payload: Any) -> ToolResult:
    if not is_recipe_agent(ctx):
        raise ToolError("only the recipe agent files a recipe: use recipe design")
    try:
        r = D.check(payload)
    except D.RecipeError as exc:
        raise ToolError(f"{exc}. Fix it and file again.") from None
    from opentrain.app import artifacts as art
    from opentrain.recipes.recipe import intend

    chat = _chat(ctx)
    p = D.page(r)
    a = art.save(ctx.project.state, kind=p["kind"], title=p["title"], blocks=p["blocks"], summary=p["summary"],
                 session_id=chat, tab="live")
    pub = r.public()
    meta = _meta(ctx, chat)
    meta["recipe_design"] = {"recipe": pub, "page": a["id"], "at": time.time()}
    ctx.project.store.update("session", chat, {"metadata": meta})
    L.save(pub)
    intend(ctx.project, chat, "data", {"name": r.id, "kind": r.kind, "why": r.goal, "design": r.id,
                                       "datasets": [f"{d.name} ({d.url})" for d in r.datasets],
                                       "steps": r.data_steps})
    intend(ctx.project, chat, "training", {"name": r.id, "method": r.method, "settings": r.settings,
                                           "why": r.why, "design": r.id})
    return ToolResult(D.render(r) + "\n\nFiled on the chat's Live tab and saved to the recipe library. Now end "
                      "with three lines: what it trains on, how, and what is least certain.",
                      title="recipe filed", metadata={"artifact": a["id"], "recipe": r.id})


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
          "machine with their gain, and the closest saved recipes.",
          S({"goal": {"type": "string"}, "kind": {"type": "string"}}, []), recipe_library),
        T("recipe_file", "File the designed recipe (recipe agent only): goal, kind, base_model, datasets [{name, url, "
          "license, size, use}], data_steps [str], training {method: prompt|sft|rejection|opd|rl|custom, settings, "
          "why}, how (custom only), sources [{claim, url}] (url https://..., library:<id> or run:<name>), eval, "
          "starts_from (the existing recipe it reuses), alternatives [{option, why_not}], gaps. Refused, with the "
          "reason, when a dataset has no link, licence or size, or a choice has no source.",
          S({"goal": {"type": "string"}, "kind": {"type": "string"}, "base_model": {"type": "string"},
             "datasets": arr, "data_steps": strs, "training": obj, "how": {"type": "string"}, "sources": arr,
             "eval": {"type": "string"}, "starts_from": {"type": "string"}, "alternatives": arr,
             "gaps": {"type": "string"}}, ["goal", "base_model", "datasets", "training", "sources", "eval"]),
          recipe_file),
        T("recipe_show", "The recipe designed for this chat and what the run has used of it.", S({}, []), recipe_show),
        T("recipe_export", "Write this chat's recipe into the project as Markdown and JSON, to share or publish (no data "
          "rows: dataset links, steps, settings, sources). `out`: folder, default recipes/.",
          S({"out": {"type": "string"}}, []), recipe_export),
    ]
