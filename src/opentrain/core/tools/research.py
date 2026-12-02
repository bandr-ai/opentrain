"""Research tools: search the literature and what practitioners report, then read only what answers."""

from __future__ import annotations

from typing import Any

from ... import research as R
from ..tool import Tool, ToolError, schema


def _sealed_texts(ctx) -> list[str]:
    """The sealed tasks' instructions, read here in the server (never shown to the agent) to keep them out of
    outbound queries."""
    from ...tasks import HeldoutStore

    try:
        root = HeldoutStore(ctx.project.state)
        return [(root.folder(i) / "instruction.md").read_text(errors="replace") for i in root.ids()]
    except Exception:  # noqa: BLE001 - no sealed tasks (or none readable): nothing to compare against
        return []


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
    return R.search(qs, sources, max(3, min(int(limit), 20)), since_year)


def paper_read(ctx, paper: str, sections: list[str] | None = None) -> Any:
    try:
        return R.read(paper, sections)
    except ValueError as exc:
        raise ToolError(str(exc)) from None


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
    ]
