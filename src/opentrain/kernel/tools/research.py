"""Research tools: search the literature and what practitioners report, read only what answers, and hand
back recipes.

The main agent does not read papers itself. ``research_recipes`` hands a brief to the research subagent,
which works in its own session: ``research_search``, ``paper_read`` and ``page_read`` (model and dataset
cards, a repository's README) within a reading budget, then ``recipes_report`` files the ranked table, which
lands as a page in the chat's Live tab. The main agent gets the rows back and cites them in the plan.
"""

from __future__ import annotations

import json
import time
from typing import Any

from opentrain.kernel.tool import Tool, ToolError, ToolResult, schema
from opentrain.recipes import research as R
from opentrain.recipes import research_recipes as RR

RESEARCH_AGENT = "research"
PAGE_CHARS = 6000


def _sealed_texts(ctx) -> list[str]:
    """The sealed tasks' instructions, read here in the server (never shown to the agent) to keep them out of
    outbound queries."""
    from opentrain.data.tasks import HeldoutStore

    try:
        root = HeldoutStore(ctx.project.state)
        return [(root.folder(i) / "instruction.md").read_text(errors="replace") for i in root.ids()]
    except Exception:  # noqa: BLE001 - no sealed tasks (or none readable): nothing to compare against
        return []


def _is_research(ctx) -> bool:
    return getattr(getattr(ctx, "agent", None), "name", "") == RESEARCH_AGENT


def _budgeted(ctx, tool: str, args: dict[str, Any], read) -> Any:
    """Run a read under the research session's budget. The main agent's own reads are not budgeted here."""
    if not _is_research(ctx) or not getattr(ctx, "session_id", None):
        return read()
    meta = dict((ctx.project.session(ctx.session_id) or {}).get("metadata") or {})
    budget = RR.Budget.load(meta)
    why = budget.refuse(tool, args)
    if why:
        raise ToolError(why)
    out = read()
    note = budget.charge(tool, args, len(json.dumps(out, default=str)))
    meta["research_budget"] = budget.dump()
    ctx.project.store.update("session", ctx.session_id, {"metadata": meta})
    if note and isinstance(out, dict):
        out = {**out, "budget": note}
    return out


def research_search(ctx, queries: list[str] | str, sources: list[str] | None = None, limit: int = 10,
                    since_year: int | None = None) -> Any:
    qs = [queries] if isinstance(queries, str) else [q for q in queries if q and q.strip()]
    if not qs:
        raise ToolError("give one to four queries")
    if R.leaks(qs, _sealed_texts(ctx)):
        raise ToolError("a query repeats text from a sealed task; describe the method and the failure in your own "
                        "words, without the task's wording")
    bad = [s for s in sources or [] if s not in R.SOURCES]
    if bad:
        raise ToolError(f"unknown source {', '.join(bad)}; use any of {', '.join(R.SOURCES)}")
    n = max(3, min(int(limit), 20))
    return _budgeted(ctx, "research_search", {"queries": qs, "sources": sources, "since_year": since_year},
                     lambda: R.search(qs, sources, n, since_year))


def paper_read(ctx, paper: str, sections: list[str] | None = None) -> Any:
    def read() -> Any:
        try:
            return R.read(paper, sections)
        except ValueError as exc:
            raise ToolError(str(exc)) from None

    return _budgeted(ctx, "paper_read", {"paper": paper, "sections": sections}, read)


def page_read(ctx, url: str) -> Any:
    """The start of a model card, a dataset card or a repository's README, as plain text."""
    if not url.startswith(("http://", "https://")):
        raise ToolError("url is a link (https://...) to a model card, a dataset card or a README")

    def read() -> Any:
        try:
            raw = R._get(url, timeout=20).decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001 - a page that does not answer is said plainly, not a crash
            raise ToolError(f"{url} did not answer: {str(exc)[:160]}") from None
        text = " ".join(R._strip(raw).split()) if "<" in raw[:500] else raw
        return {"url": url, "text": text[:PAGE_CHARS], "clipped": len(text) > PAGE_CHARS}

    return _budgeted(ctx, "page_read", {"url": url}, read)


# ------------------------------------------------------------------ the report and the brief


def _chat(ctx) -> str:
    """The chat a research session works for (its parent), or this session when it is the chat."""
    from opentrain.kernel.plan import root_session

    return root_session(ctx.project, ctx.session_id)


def recipes_report(ctx, question: str, rows: list[dict[str, Any]], try_first: str, thin: str = "",
                   dropped: str = "", trigger: str = "before_first_run") -> ToolResult:
    if not _is_research(ctx):
        raise ToolError("only the research subagent files a recipes report: use research_recipes")
    try:
        report = RR.check_report({"question": question, "rows": rows, "try_first": try_first, "thin": thin,
                                  "dropped": dropped, "trigger": trigger})
    except RR.ReportError as exc:
        raise ToolError(f"{exc}. Fix it and file again.") from None
    from opentrain.app import artifacts as art

    chat = _chat(ctx)
    p = RR.page(report)
    a = art.save(ctx.project.state, kind=p["kind"], title=p["title"], blocks=p["blocks"], summary=p["summary"],
                 session_id=chat, tab="live")
    meta = dict((ctx.project.session(chat) or {}).get("metadata") or {})
    meta["research"] = {**report.public(), "page": a["id"], "at": time.time()}
    ctx.project.store.update("session", chat, {"metadata": meta})
    return ToolResult(RR.render(report) + "\n\nFiled on the chat's Live tab. Now end with three lines: the first "
                      "pick and why, what to watch for when it runs, and how thin the evidence is.",
                      title="recipes filed", metadata={"artifact": a["id"], "rows": len(report.rows)})


def _guess_kind(project: Any) -> str:
    """``coding`` when the project's work is coding tasks, else unknown."""
    try:
        from opentrain.data.tasks import Store

        if Store(project.state).ids():
            return "coding"
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


def brief(ctx, question: str, trigger: str, kind: str | None = None, tried: str = "") -> tuple[str, dict[str, Any]]:
    """What the research subagent needs to know, from what this chat and project already hold: the goal, the
    model and trainer, the task kind, the data's shape and size, what was measured here and what was tried.
    Never their code, data rows or task text: only shapes, sizes and outcomes."""
    from opentrain.kernel import trainfile
    from opentrain.kernel.plan import show
    from opentrain.recipes.recipe import get as recipes

    project, chat = ctx.project, _chat(ctx)
    facts: dict[str, Any] = {"trigger": trigger}
    when = "after a run that fell short" if trigger == "after_failure" else "before the first paid run"
    lines = [f"Research brief ({when})", f"Question: {question.strip()}"]
    meta = (project.session(chat) or {}).get("metadata") or {}
    try:
        goal = (show(project, chat) or {}).get("goal")
    except Exception:  # noqa: BLE001
        goal = None
    goal = goal or meta.get("goal")
    if goal:
        lines.append(f"Goal: {goal}")
    try:
        from opentrain.kernel.budget import Ledger
        from opentrain.recipes.defaults import teacher_for

        tf = trainfile.for_project(project.directory)
        facts.update(base_model=tf.base_model, trainer=tf.trainer)
        teacher = teacher_for(tf.base_model, tf.trainer)
        lines.append(f"Base model: {tf.base_model} on {tf.trainer}, LoRA; methods here: sft, rejection, rl"
                     + (f", opd (teacher {teacher})" if teacher else "") + ".")
        lines.append(f"Budget left: ${Ledger(project.state, tf.budget).remaining():.2f} of {tf.budget.describe()}.")
    except Exception:  # noqa: BLE001 - a brief without the Trainfile still helps
        pass
    rec = recipes(project, chat)
    kind = kind or (rec.get("data") or {}).get("kind") or _guess_kind(project)
    facts["kind"] = kind
    lines.append(f"Task kind: {kind}.")
    try:
        from opentrain.app import views

        ts = views.data(project, chat).get("training_set") or {}
        if ts.get("examples"):
            sizes = sorted(ts.get("sizes") or [])
            spread = (f"; example size p50 {sizes[len(sizes) // 2]}, p95 {sizes[max(0, int(len(sizes) * 0.95) - 1)]} "
                      "tokens" if len(sizes) >= 5 else "")
            lines.append(f"Data built for this chat: {ts['examples']} examples ({ts.get('from_traces', 0)} from the "
                         f"person's traces, {ts.get('from_tasks', 0)} from solved tasks){spread}.")
    except Exception:  # noqa: BLE001
        pass
    m = RR.measured(kind, facts.get("base_model", ""))
    facts["measured"] = m["measured"]
    lines.append("Measured here: " + ("a recipe that worked at this size" if m["measured"]
                                     else "nothing that worked for this kind at this size")
                 + (f" (nearby: {'; '.join(m['nearby'])})" if m["nearby"] else "") + ".")
    done = [h for h in (rec.get("history") or [])[-4:] if h.get("part") == "training"]
    tried_parts = [json.dumps(h.get("change") or h, default=str)[:200] for h in done] + ([tried] if tried else [])
    if tried_parts:
        lines.append("Tried so far: " + "; ".join(tried_parts))
    lines.append("Return: file recipes_report (at most 6 rows, best first, each a measured result tied to its "
                 "recipe), then three lines.")
    return "\n".join(lines), facts


async def research_recipes(ctx, question: str, trigger: str = "before_first_run", kind: str | None = None,
                           tried: str = "") -> ToolResult:
    if trigger not in ("before_first_run", "after_failure"):
        raise ToolError("trigger is before_first_run or after_failure")
    if not question or not question.strip():
        raise ToolError("question: what to find out, in one line and your own words (no code, repo names or data)")
    if R.leaks([question, tried or ""], _sealed_texts(ctx)):
        raise ToolError("the question repeats text from a sealed task; describe the method and the failure instead")
    from opentrain.kernel.tools.general import _subagent

    chat = _chat(ctx)
    started = time.time()
    text, facts = brief(ctx, question, trigger, kind, tried)
    res = await _subagent(ctx, RESEARCH_AGENT, text, description="research: recipes")
    filed = ((ctx.project.session(chat) or {}).get("metadata") or {}).get("research") or {}
    if not filed or filed.get("at", 0) < started:
        return ToolResult(res.output + "\n\nNo recipe table was filed: these are notes, not recipes. Say so, and "
                          "do not build a plan step on them.", title="research: no table", metadata=res.metadata)
    rows = [{"cite": RR.label(i), "source": r["source"], "url": r["url"], "result": r["result"],
             "run_as": r["run_as"], "evidence": r["evidence"], "format_match": r["format_match"]}
            for i, r in enumerate(filed["rows"])]
    out = {"page": filed["page"], "try_first": filed["try_first"], "thin": filed.get("thin") or "", "rows": rows,
           "measured_here": facts.get("measured"),
           "next": "Reply in two lines: the first pick and what it changes. Its recipe goes in the training step's "
                   "note as part of the pre-flight, citing the row (R1), with `then` rules; recipe_set the idea."}
    return ToolResult(json.dumps(out, indent=1), title="research: recipes",
                      metadata={**(res.metadata or {}), "artifact": filed["page"]})


def tools() -> list[Tool]:
    S = schema
    T = lambda *a, **k: Tool(*a, group="train", **k)  # noqa: E731
    strs = {"type": "array", "items": {"type": "string"}}
    return [
        T("research_search", "Search papers and practice at once, free and keyless: arXiv, Hugging Face Papers, "
          "OpenAlex, OpenReview, Semantic Scholar (papers, merged across sources and ranked by agreement, code, "
          "citations, upvotes, venue, recency), plus GitHub, Hacker News and the web, X and Reddit (practice: leads, "
          "not evidence). Give 2 to 4 short queries from different angles (the method, the symptom, the setting), "
          "each describing the technique and the failure, never the person's code, repo names or data. Rows are "
          "compact: title, year, venue, citations, code, a two-sentence TL;DR. Read abstracts here before reading "
          "any paper. `unavailable` lists sources that did not answer.",
          S({"queries": strs, "sources": strs, "limit": {"type": "integer"},
             "since_year": {"type": "integer"}}, ["queries"]), research_search),
        T("paper_read", "Read one paper cheaply: without `sections`, its title, abstract, code links and outline "
          "(section names and sizes); then call again with `sections` (words from the outline: \"method\", "
          "\"ablation\", \"limitations\", \"4.2\") for only those. arXiv ids or URLs, Hugging Face paper URLs; "
          "OpenReview forums when OpenReview allows it. Never read a whole paper.",
          S({"paper": {"type": "string"}, "sections": strs}, ["paper"]), paper_read),
        T("page_read", "Read the start of one web page as text: a model card, a dataset card, a repository's "
          "README (training settings are often there). For the research subagent.",
          S({"url": {"type": "string"}}, ["url"]), page_read, title=lambda a: a.get("url", "")),
        T("recipes_report", "File the research result: the question, up to 6 recipe rows best first, the first pick "
          "and why, and what is thin. Each row: source (short name), url, result (the measured number, on what, "
          "from what), data (kind, size), format_match (yes|partly|no: their data has our shape?), method (as the "
          "source states it, with settings), why (what made it work, from their ablation), run_as {method: "
          "sft|rejection|opd|rl, rank?, lr?, epochs?, max_tokens?, trainer?, teacher?, notes?}, evidence "
          "(strong|medium|weak). Under 800 words in all. Refused, with the reason, when a row has no link, no "
          "number or no mapping.",
          S({"question": {"type": "string"}, "rows": {"type": "array", "items": {"type": "object"}},
             "try_first": {"type": "string"}, "thin": {"type": "string"}, "dropped": {"type": "string"},
             "trigger": {"type": "string"}}, ["question", "rows", "try_first"]), recipes_report),
        T("research_recipes", "Find recipes that worked elsewhere for this job, in a research subagent with its own "
          "context: it reads papers and model and dataset cards and returns a ranked table, each row a measured "
          "result tied to its recipe and mapped onto OpenTrain's methods, filed as a page in the Live tab. Use it "
          "before the first paid run when nothing measured here fits the task kind and model size, and after a run "
          "that fell short and is not noise (run_doctor says weak). `question`: what to find out, one line, in your "
          "own words, never their code, repo names or data. `trigger`: before_first_run | after_failure. `tried`: "
          "what ran and how it fell short, with numbers. No dollars; it uses the subagent's model and a few minutes.",
          S({"question": {"type": "string"}, "trigger": {"type": "string"}, "kind": {"type": "string"},
             "tried": {"type": "string"}}, ["question"]), research_recipes,
          title=lambda a: "research: " + (a.get("question") or "")[:60]),
    ]
