"""Agent tools for artifacts: the pages that lead post-training (see ``opentrain.app.artifacts``)."""

from __future__ import annotations

from typing import Any

from opentrain.app import artifacts as art
from opentrain.kernel.tool import Tool, ToolError, schema


def _state(ctx):
    return ctx.project.state


def _out(a: dict[str, Any]) -> dict[str, Any]:
    d = a.get("decision") or {}
    return {"id": a["id"], "kind": a["kind"], "version": a["version"], "title": a["title"], "summary": a["summary"],
            "open": f"#/a/{a['id']}", "decision": d.get("question"), "options": d.get("options"),
            "chosen": d.get("chosen"), "approves": d.get("approves"),
            "shown_in": "Live, beside the chat" if a.get("tab") else "the project's pages"}


def _guard(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except art.ArtifactError as exc:
        raise ToolError(str(exc)) from None


def data_card(ctx, dataset: str | None = None) -> Any:
    return _out(_guard(art.data_card, _state(ctx), session_id=ctx.session_id, dataset=dataset))


def eval_comparison(ctx, after: str, before: str = "base", links: list[str] | None = None) -> Any:
    return _out(_guard(art.eval_comparison, _state(ctx), before=before, after=after, links=links,
                       session_id=ctx.session_id))


def artifact_make(ctx, kind: str, title: str, blocks: list[dict[str, Any]], summary: str = "",
                  decision: dict[str, Any] | None = None, links: list[str] | None = None,
                  id: str | None = None, tab: str | None = None) -> Any:
    if kind in art.BUILTIN:
        raise ToolError(f"a {kind} page is built from the project's own data, not by hand: call {kind} instead")
    if kind.lower().startswith("research"):  # whatever tab it names; a page on anything else is made
        from opentrain.kernel.tools.research import team_reading

        if why := team_reading(ctx):  # a write-up of its own now would stand beside the team's, before it has read
            raise ToolError(why.replace("Not read:", "Not made:", 1)
                            + " The recipe files its own page in Live; every other kind of page stays open.")
    links = [x.split("#/a/")[-1] for x in links or []]  # the page's open link works as well as its id
    a = _guard(art.save, _state(ctx), kind=kind, title=title, blocks=blocks, summary=summary,
               decision=decision, links=links, id=id, session_id=ctx.session_id, tab=tab)
    from opentrain.kernel import autonomy

    if decision and autonomy.is_on(ctx.project, ctx.session_id):  # the go-ahead is chosen for the person
        a = _guard(art.decide, _state(ctx), a["id"], a["decision"]["options"][0], autonomy.APPROVED,
                   by="autonomous")
        autonomy.grant_page(ctx.project, a)
        return {**_out(a), "decided": a["decision"],
                "note": f"Autonomous mode: '{a['decision']['chosen']}' was chosen automatically. Go ahead with it "
                        "now; do not wait for the person."}
    return _out(a)


def _mine(ctx, a: dict[str, Any]) -> bool:
    """A page this chat made, or one that belongs to the whole project (no chat: the data card)."""
    return not a.get("session_id") or a["session_id"] == ctx.session_id or a["session_id"] == _parent(ctx)


def _parent(ctx) -> str | None:
    s = ctx.project.session(ctx.session_id) or {}
    return s.get("parent_id")


def artifacts_list(ctx) -> Any:
    """This chat's pages and the project-wide ones. Other chats' pages are their own experiments."""
    mine = [a for a in art.list_all(_state(ctx)) if _mine(ctx, a)]
    return {"artifacts": [{**a, "open": f"#/a/{a['id']}"} for a in mine]}


def artifact_show(ctx, id: str, version: int | None = None) -> Any:
    a = _guard(art.get, _state(ctx), id, version)
    out = {**_out(a), "links": a["links"], "decided": a.get("decision"), "blocks": a["blocks"]}
    if not _mine(ctx, a):  # readable as evidence, but its decision was made for another chat's run
        out["decided"] = None
        out["note"] = ("This page belongs to another chat. Its decision (for example a plan's Run it) does not "
                       "approve anything here: make this chat's own plan page and wait for its answer.")
    return out


BLOCK = {"type": "object", "description": "One block: {type: flow|funnel|stats|bars|split|matrix|chart|table|samples|text|list|"
         "callout|html, title?, ...}. flow: {steps:[{label, note?, cost?, time?, state?: done|running|todo|skip}]} "
         "(a plan, with state; leave state out for parts such as files and what is made from what); funnel: {items:[{label, value, note?}]} (counts that narrow, largest "
         "first); stats: {items:[{label,value,note?,tone?}]}; bars: {items:[{label,value,text?,max?,note?,tone?}]} (value sets "
         "the length and is the one number shown, or text in its place such as '4.47 / 5'; note is a line under the "
         "name); split: {items:[{label,value,note?,tone?}], total?} (one whole in up to 6 parts); matrix: {rows, "
         "columns, values:[[n,..],..], x_label?, y_label?, diagonal?, totals?, unit?, note?} (counts of one thing "
         "against another, shaded by size); chart: {kind: line|bar, series:[{name, points:[[x,y],..]}], unit?, "
         "x_label?, y_label?, note?, max?, zero?, highlight?:[x,..]} (highlight: the bars the chart is about); "
         "table: {columns, rows}; samples: {items:[{title?,left_label,left,right_label,right}]}; text: {text}; list: "
         "{items:[..]}; callout: {tone: good|warn|bad|info, title?, text}; html: {html} (static HTML and CSS, no "
         "scripts or outside files). tone is good|warn|bad|info. Prefer pictures to prose: a page usually reads "
         "best as a short summary, one or two pictures and a line of text; write more only when the page needs it."}


def tools() -> list[Tool]:
    S = schema
    T = lambda *a, **k: Tool(*a, group="train", **k)  # noqa: E731
    strs = {"type": "array", "items": {"type": "string"}}
    return [
        T("data_card", "Make (or refresh) the data card: the artifact that shows what the model will learn from. "
          "For imported traces: sources, repos, requests that ended well and are trained, what was left out and why, "
          "tool mix, moments, one example; for a dataset (`dataset`): rows, references, grader, lengths, one "
          "example. It asks nothing.", S({"dataset": {"type": "string"}}), data_card),
        T("eval_comparison", "Make the eval comparison: the artifact that shows whether a version got better than "
          "`before` (default the untrained base) on the held-out tasks. Task by task, regressions first; it asks "
          "ship / improve the data / roll back; `links` link other pages (the data card, the recipe plan). Its one question is whether to ship; choosing Ship it approves promoting "
          "this version, so do not ask again.",
          S({"after": {"type": "string"}, "before": {"type": "string"}, "links": strs}, ["after"]), eval_comparison,
          changes_state=True),
        T("artifact_make", "Make an artifact of any other kind, or a new version of one (pass its id): a page of "
          "blocks that leads one step. Put it where it belongs with `tab`: `data` (what the training set is made of, "
          "what was held back, how examples look), `metrics` (scores, comparisons, curves: did it work), `runs` "
          "(compute, settings, cost of the jobs), `live` (your notes: why this approach, what was found, what it means; Live shows the plan, jobs, "
          "progress and results itself). "
          "Live, beside the chat, shows each in its part, the newest open and the rest folded. Making the same kind again in this chat updates it in place: "
          "keep one page per kind and tab current instead of making new ones. Left out, the tab follows the kind "
          "(data_* in data, eval_*/score_* in metrics, run_*/release in runs, the rest in live). Kinds: recipe_plan (base model, method stages, "
          "settings, trainer, cost and time, which tests gate it; before spending: the one page that asks to "
          "spend, with approves), "
          "run_page (curves as steps and loss, cost so far), release (scores, limits, download and serving), "
          "cost_ledger, or a new kind. The artifact/design skill describes the page layout. Never put held-out task content or answers in an artifact.",
          S({"kind": {"type": "string", "description": "snake_case: recipe_plan, run_page, release, cost_ledger, ..."},
             "tab": {"type": "string", "enum": ["live", "data", "metrics", "runs"],
                     "description": "the part of Live this page belongs in"},
             "title": {"type": "string"}, "summary": {"type": "string"},
             "blocks": {"type": "array", "items": BLOCK},
             "decision": {"type": "object", "description": "Only for what the person must decide: spending, "
                          "sending data out, what goes live. Leave it out otherwise and decide yourself. "
                          "{question, options: [2-4 short labels, the go-ahead first], approves?: {needs: [spend, "
                          "upload, job.start, ...], cost_usd}}. With approves, choosing the first option approves "
                          "the whole plan: everything it needs up to about cost_usd runs without asking again, so "
                          "do not propose those steps. A recipe_plan always has approves with the plan's total."},
             "links": strs, "id": {"type": "string", "description": "an existing artifact's id: save a new version"}},
            ["kind", "title", "blocks"]), artifact_make, changes_state=True),
        T("artifacts", "The project's artifacts, newest first, with the decision each one asks and what the person "
          "chose.", S(), artifacts_list),
        T("artifact_show", "One artifact in full (a version, default the latest), including the person's decision "
          "and note.", S({"id": {"type": "string"}, "version": {"type": "integer"}}, ["id"]), artifact_show,
          verbatim=True),
    ]
