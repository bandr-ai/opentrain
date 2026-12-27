"""Search tools: papers and what practitioners report, one paper's sections, one page (a model or dataset card,
a README), and read-only prices for sizing a recipe (``research_price``). The recipe agent's reads are counted (none twice, no limit); the main agent uses ``research_search``
for an error it has not seen.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
from pathlib import Path
from typing import Any

from opentrain.kernel.tool import MAX_OUTPUT, Tool, ToolError, schema
from opentrain.recipes import research as R

RECIPE_AGENT = "recipe"
PAGE_CHARS = 24_000
"""A page is read this much at a time: an article, card or README comes whole. Its result stays under
``tool.MAX_OUTPUT``, past which the middle would be cut out (``_window``)."""
SEARCH_CHARS = 80_000
"""A search's result: every lead of four queries on every source, in a line each (the engines' own cap on a tool's
result, ``tool.ENGINE_TOKENS``, is above it)."""


def _sealed_texts(ctx) -> list[str]:
    """The sealed tasks' instructions, read here in the server (never shown to the agent) to keep them out of
    outbound queries."""
    from opentrain.data.tasks import HeldoutStore

    try:
        root = HeldoutStore(ctx.project.state)
        return [(root.folder(i) / "instruction.md").read_text(errors="replace") for i in root.ids()]
    except Exception:  # noqa: BLE001 - no sealed tasks (or none readable): nothing to compare against
        return []


FRAMEWORK_AGENT = "framework"
EXPLORE_AGENT = "explore"
LEAD_AGENT = "lead"
RESEARCHER_AGENT = "researcher"
READERS = (RECIPE_AGENT, FRAMEWORK_AGENT, EXPLORE_AGENT, RESEARCHER_AGENT)
"""The subagents whose reads are counted (none twice), and whose filed sources must be things they read."""


def is_recipe_agent(ctx) -> bool:
    return getattr(getattr(ctx, "agent", None), "name", "") == RECIPE_AGENT


def is_reader(ctx) -> bool:
    return getattr(getattr(ctx, "agent", None), "name", "") in READERS


MAX_LINKS = 4000

def session_lock(sid: str):
    """One lock per recipe session: reads run in parallel (one step can open four pages), and each one reads,
    changes and writes the session's metadata; without it the last write drops the others' links and charges."""
    from opentrain.kernel.store import lock_for

    return lock_for(sid)


def _update_meta(ctx, change) -> Any:
    """Change the session's metadata under its lock: ``change(meta)`` edits it in place and returns a value."""
    with session_lock(ctx.session_id):
        meta = dict((ctx.project.session(ctx.session_id) or {}).get("metadata") or {})
        out = change(meta)
        ctx.project.store.update("session", ctx.session_id, {"metadata": meta})
        return out


def note_links(ctx, out: Any, args: dict[str, Any] | None = None, kind: str | None = None,
               cites: list[str] | None = None, opened: bool = False) -> None:
    """Remember, on the recipe agent's session, every link a read returned or opened, and which kinds of search
    ran (``data``, ``papers``): `recipe file` accepts a source only when the design saw it. ``cites``: the
    ``run:`` and ``measured:`` sources `recipe library` showed."""
    if not is_reader(ctx) or not getattr(ctx, "session_id", None):
        return
    found = sorted(R.links_in(out, args))

    def add(meta: dict[str, Any]) -> None:
        seen = dict(meta.get("recipe_seen") or {})
        links = list(dict.fromkeys([*(seen.get("links") or []), *found]))[-MAX_LINKS:]
        kinds = sorted({*(seen.get("kinds") or []), *([kind] if kind else [])})
        known = list(dict.fromkeys([*(seen.get("cites") or []), *(cites or [])]))[-500:]
        read = list(dict.fromkeys([*(seen.get("opened") or []), *(R.links_in({}, args) if opened else [])]))[-MAX_LINKS:]
        meta["recipe_seen"] = {"links": links, "kinds": kinds, **({"cites": known} if known else {}),
                               **({"opened": read} if read else {})}

    _update_meta(ctx, add)


def seen_by(ctx) -> dict[str, Any]:
    return dict((ctx.project.session(ctx.session_id) or {}).get("metadata") or {}).get("recipe_seen") or {}


def noting(fn, kind: str | None = None):
    """A data tool that also records what the recipe agent saw (``note_links``)."""
    import functools
    import inspect

    opened = fn.__name__ == "dataset_peek"  # a peek opens the dataset; a search only lists leads
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def run(ctx, *a, **kw):
            out = await fn(ctx, *a, **kw)
            note_links(ctx, out, kw, kind, opened=opened)
            return out
    else:
        @functools.wraps(fn)
        def run(ctx, *a, **kw):
            out = fn(ctx, *a, **kw)
            note_links(ctx, out, kw, kind, opened=opened)
            return out
    return run


TEAM = ("a recommendation (which method, model, data or recipe) comes from `recipe design`: a lead plans the "
        "questions, researchers read in parallel and a review checks each claim against a page they opened. How "
        "others do something, compared, comes from `research map`: an explorer opens the sources. This read checks one "
        "fact.")
"""Said with the main agent's own reads in a chat with no recipe yet, so research asked for as research goes to the
team and not to one agent's searches."""


def _routed(ctx, out: Any) -> Any:
    """The main agent's read, with ``TEAM`` beside it while the chat has no recipe."""
    from opentrain.kernel.tools import train

    if isinstance(out, dict) and out.get("via") == "local":  # its own server or a tool's page: no research
        return out
    if is_reader(ctx) or not getattr(ctx, "session_id", None) or not isinstance(out, dict):
        return out
    if train.has_recipe(ctx.project, ctx.session_id):
        return out
    return {**out, "research_team": TEAM}


def _the_persons(ctx, url: str) -> bool:
    """``url`` is a link the person wrote in this chat: reading it is their request, not the agent's research."""
    from opentrain.kernel.plan import root_session
    from opentrain.kernel.tools.recipe_design import person_messages

    def plain(u: str) -> str:
        return re.sub(r"^https?://(www\.)?", "", u.strip().lower()).rstrip("/")

    links = {plain(u.rstrip(".,;:!?")) for m in person_messages(ctx, root_session(ctx.project, ctx.session_id))
             for u in re.findall(r"https?://[^\s<>\"'`)\]]+", m)}
    return plain(url) in links


def team_reading(ctx) -> str | None:
    """Why the main agent does not read papers and pages itself now: OpenTrain's research team is reading for this
    chat (`recipe design` runs). Its own reading then ends in a recommendation of its own beside the team's, written
    before the team has read anything (2026-12-27: "my own write-up", then "I'll compare it with the recipe")."""
    from opentrain.kernel.tools import train

    if is_reader(ctx) or not getattr(ctx, "session_id", None):
        return None
    if (ctx.project.session(ctx.session_id) or {}).get("parent_id"):  # a subagent does what it was started for
        return None
    running = train.design_running(ctx.project, ctx.session_id)
    if not running:
        return None
    return (f"Not read: OpenTrain's research team is reading for this chat now (job {running['id']}, "
            f"{train._researching(running)}), and its recipe answers what to train and how. " + train.WAIT)


def _budgeted(ctx, tool: str, args: dict[str, Any], read, local: bool = False) -> Any:
    """Run and count one of the recipe agent's reads (``R.Budget``: no limit, the same read twice refused). The main
    agent's own reads are not counted here, and wait while the team reads (``team_reading``; ``local``: an address on
    this machine, which is no research; nor is a link the person gave). The read is counted before it runs (so reads in parallel each count,
    and the same read twice in one step is refused) and handed back if it fails."""
    if not is_reader(ctx) or not getattr(ctx, "session_id", None):
        if not local and (why := team_reading(ctx)) and not (tool == "page_read" and _the_persons(ctx, args["url"])):
            raise ToolError(why)
        return _routed(ctx, read())

    def take(meta: dict[str, Any]) -> str | None:
        budget = R.Budget.load(meta)
        why = budget.refuse(tool, args)
        if not why:
            budget.charge(tool, args, 0)
            meta["research_budget"] = budget.dump()
        return why

    if why := _update_meta(ctx, take):
        raise ToolError(why)
    try:
        out = read()
    except BaseException:
        def give_back(meta: dict[str, Any]) -> None:
            meta["research_budget"] = R.Budget.load(meta).refund(tool, args).dump()

        _update_meta(ctx, give_back)
        raise
    size = len(json.dumps(out, default=str))

    def count(meta: dict[str, Any]) -> str:
        budget = R.Budget.load(meta)
        budget.chars += size
        meta["research_budget"] = budget.dump()
        return budget.note()

    note = _update_meta(ctx, count)
    note_links(ctx, out, args, "papers" if tool == "research_search" else None, opened=tool != "research_search" and not (isinstance(out, dict) and out.get("via") == "bot-check"))
    if note and isinstance(out, dict):
        out = {**out, "budget": note}
    return out


SEEN_MAX = 200_000
"""How many phrases of the person's rows the recipe agent read are kept for the outbound check (one `data sample`
adds a few thousand); past it, the oldest go."""


def _phrase(gram: str) -> str:
    return hashlib.blake2b(gram.encode(), digest_size=8).hexdigest()


def rows_seen(ctx, texts: list[str] | None = None) -> set[str]:
    """Every 6-word phrase (hashed) of the person's rows the recipe agent read here (``data sample``), kept so no
    query carries them off this machine; ``texts`` adds to them."""
    if not getattr(ctx, "session_id", None):
        return set()
    f = Path(ctx.project.state) / "recipe-seen" / f"{ctx.session_id}.txt"
    with session_lock(ctx.session_id):
        kept = f.read_text().split() if f.is_file() else []
        if texts:
            kept = list(dict.fromkeys([*kept, *(_phrase(g) for t in texts for g in R._shingles(t))]))[-SEEN_MAX:]
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("\n".join(kept))
    return set(kept)


def leaves(ctx, queries: list[str]) -> str | None:
    """Why ``queries`` must not leave this machine, or None: they repeat a sealed task's text or a row of the
    person's data the recipe agent read."""
    if R.leaks(queries, _sealed_texts(ctx)):
        return ("a query repeats text from a sealed task; describe the method and the failure in your own words, "
                "without the task's wording")
    if {_phrase(g) for q in queries for g in R._shingles(q)} & rows_seen(ctx):
        return "a query repeats a row of the person's data; describe the task in your own words"
    return None


def research_search(ctx, queries: list[str] | str, sources: list[str] | None = None, limit: int = 10,
                    since_year: int | None = None) -> Any:
    qs = [queries] if isinstance(queries, str) else [q for q in queries if q and q.strip()]
    if not qs:
        raise ToolError(f"give one to {R.MAX_QUERIES} queries")
    if why := leaves(ctx, qs):
        raise ToolError(why)
    bad = [s for s in sources or [] if s not in R.SOURCES]
    if bad:
        raise ToolError(f"unknown source {', '.join(bad)}; use any of {', '.join(R.SOURCES)}")
    n = max(3, min(int(limit), 20))
    return _budgeted(ctx, "research_search", {"queries": qs, "sources": sources, "since_year": since_year},
                     lambda: R.search(qs, sources, n, since_year))


def paper_read(ctx, paper: str, sections: list[str] | None = None, offset: int = 0) -> Any:
    def read() -> Any:
        try:
            return R.read(paper, sections, **({"offset": int(offset)} if offset else {}))
        except ValueError as exc:
            raise ToolError(str(exc)) from None

    args = {"paper": paper, "sections": sections, **({"offset": int(offset)} if offset else {})}
    return _budgeted(ctx, "paper_read", args, read)


def _window(text: str, start: int) -> int:
    """Where the part of ``text`` from ``start`` ends: ``PAGE_CHARS`` on, or sooner when it grows as JSON (quotes,
    line breaks, other scripts) past what a result shows whole."""
    end, room = min(len(text), start + PAGE_CHARS), MAX_OUTPUT - 3000
    while (size := len(json.dumps(text[start:end]))) > room:
        end = start + (end - start) * room // (size + 1)
    return end


def page_read(ctx, url: str, find: str = "", offset: int = 0, local: bool = False) -> Any:
    """A page as plain text: a model card, dataset card, README, file, blog post, Reddit thread or X post. ``find``
    starts at the first place the page says it (a "Training" section past the first screen), ``offset`` at a
    character: a long page is read in parts, not cut off. ``local``: an address on this machine too (``webfetch``)."""
    if not url.startswith(("http://", "https://")):
        raise ToolError("url is a link (https://...) to a page: a card, a README, a post, a thread")
    parts = urllib.parse.urlsplit(url)
    if why := leaves(ctx, [urllib.parse.unquote_plus(f"{parts.path} {parts.query}")]):
        raise ToolError(why)

    def read() -> Any:
        try:
            text, via = R.read_page(url, **({"local": True} if local else {}))
        except Exception as exc:  # noqa: BLE001 - a page that does not answer is said plainly, not a crash
            raise ToolError(f"{url} did not answer: {str(exc)[:160]}") from None
        # the text always comes back: whether it is worth reading is the agent's call; a page that looks like
        # navigation or embedded JSON carries a warning saying so (a card as its author wrote it, a post or a
        # thread read through its API never does)
        why = None if via in ("hf-raw-card", "hf-card-data", "fxtwitter", "arctic-shift") else R.unusable(text)
        start = max(0, min(int(offset or 0), len(text)))
        missing = None
        if find and find.strip():
            at = text.lower().find(find.strip().lower(), start)
            if at < 0:
                missing = f"{find!r} is not on this page"
            else:
                start = max(0, at - 200)
        end = _window(text, start)
        more = {"next_offset": end} if len(text) > end else {}
        return {"url": url, "via": via, "text": text[start:end], "offset": start, "length": len(text),
                "clipped": len(text) > end, **more, **({"not_found": missing} if missing else {}),
                **({"warning": why} if why else {})}

    args = {"url": url, **({"find": find} if find else {}), **({"offset": int(offset)} if offset else {})}
    here = local and (parts.hostname or "") in ("localhost", "127.0.0.1", "::1")  # this machine: no research
    return _budgeted(ctx, "page_read", args, read, local=here)


PRICE_SAMPLE = 20_000
"""Rows a training quote is worked out on; a larger size is scaled from it (its run time grows with the rows)."""
PRICE_NOTE = ("Estimates before anything ran, often off by several times either way; a run's real numbers (shown "
              "in job results) replace them.")


def research_price(ctx, base_model: str | None = None, rows: int | None = None, tokens_per_row: int | None = None,
                   method: str = "sft", epochs: int | None = None, gpu: str | None = None, teacher: str | None = None,
                   generate_rows: int | None = None, max_tokens: int | None = None) -> Any:
    """Read-only prices for sizing a recipe: a training run of ``rows`` rows on Modal GPUs, ``generate_rows`` answers
    from ``teacher``, every GPU's hourly price, and what work in this project measured to cost. Nothing runs, nothing
    is spent, and it needs no recipe: research prices scale before the recipe picks one."""
    from opentrain.kernel import costs
    from opentrain.recipes.backends.modal_backend import RATES, rate
    from opentrain.recipes.defaults import ALIASES, METHODS, canonical

    method = canonical(method or "sft")
    if base_model and rows and method not in METHODS:
        raise ToolError(f"method {method!r} is not one OpenTrain prices: one of {', '.join(METHODS)} (also "
                        f"{', '.join(f'{a} for {m}' for a, m in ALIASES.items())})")
    missing = ([k for k, v in (("tokens_per_row", tokens_per_row), ("epochs", epochs)) if not v]
               if base_model and rows else []) + (["max_tokens"] if teacher and generate_rows and not max_tokens else [])
    if missing:  # a quote at a size nobody chose is no price: the agent states every number it prices
        raise ToolError(f"give {', '.join(missing)}: the quote is priced at exactly the numbers you state")
    out: dict[str, Any] = {"gpu_usd_per_hour": {g: round(rate(g) * 3600, 2) for g in RATES}}
    if base_model and rows:
        out["train"] = _train_price(base_model, int(rows), int(tokens_per_row), method, int(epochs), gpu)
        seen = costs.measured_for(ctx.project, method, base_model)
        for o in out["train"].get("options") or []:  # each GPU's quote says what it stands on
            here = {costs.name(u, r.get("title")): r for u, r in seen.items() if u.split(costs.SEP)[3] == o["gpu"]}
            o["source"] = ("formula; what jobs of this method, model and GPU cost here (at their own sizes) is in "
                           "measured_here" if here else "formula, not measured")
            if here:
                o["measured_here"] = here
    if teacher and generate_rows:
        from opentrain.kernel.tools.data import usd_estimate

        usd = usd_estimate(ctx.project.state, teacher, int(generate_rows), int(max_tokens))
        out["generate"] = {"teacher": teacher, "rows": int(generate_rows), "max_tokens": int(max_tokens),
                           "usd": usd, **({"note": "no list price for this model: it cannot be priced before it runs"}
                                          if usd is None else {})}
    out["measured_here"] = {costs.name(u, r.get("title")): r for u, r in costs.measured(ctx.project).items()}
    if base_model:
        from opentrain.recipes import measured

        if seen := measured.best(base_model, method, tokens_per_row):
            out["measured_pace"] = {k: seen[k] for k in ("tokens_per_s", "gpu", "evidence") if k in seen}
    out["note"] = PRICE_NOTE
    return out


def _train_price(base_model: str, rows: int, tokens_per_row: int, method: str, epochs: int, gpu: str | None
                 ) -> dict[str, Any]:
    """``modal_backend.quote`` for ``rows`` synthetic rows of ``tokens_per_row`` tokens: what a run of that size
    costs and takes on each GPU that holds it."""
    from pathlib import Path

    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends.modal_backend import quote

    n = max(1, min(rows, PRICE_SAMPLE))
    chars = max(8, tokens_per_row * 4)
    row = {"messages": [{"role": "user", "content": "x" * (chars // 4)},
                        {"role": "assistant", "content": "x" * (chars - chars // 4)}]}
    spec = TrainSpec(base_model=base_model, data=Path("price"), method=method, epochs=max(1, epochs),  # type: ignore[arg-type]
                     max_tokens=max(2048, tokens_per_row * 2), extra={"gpu": gpu} if gpu else {})
    try:
        q = quote(spec, rows=[row] * n)
    except Exception as exc:  # noqa: BLE001 - a size or model it cannot price is said, not raised
        return {"error": str(exc)[:300]}
    scale = rows / n
    fixed = {o["gpu"]: o["startup_min"] + (q.get("breakdown") or {}).get("setup_s", 0) / 60 for o in q["options"]}

    def scaled(o: dict[str, Any]) -> dict[str, Any]:
        mins = fixed[o["gpu"]] + (o["minutes"] - fixed[o["gpu"]]) * scale
        return {"gpu": o["gpu"], "minutes": round(mins, 1), "usd": round(o["usd"] * mins / max(o["minutes"], 1e-9), 2)}

    opts = [scaled(o) for o in q["options"]]
    return {"base_model": base_model, "method": method, "rows": rows, "tokens_per_row": tokens_per_row,
            "epochs": epochs, "options": opts, "basis": q.get("basis"),
            **({"assumed": q["assumed"]} if q.get("assumed") else {}),
            **({"scaled_from_rows": n} if scale > 1 else {})}


def web_search_engine(ctx, on: bool | None = None) -> Any:
    from opentrain.recipes import searxng

    if is_recipe_agent(ctx) and on is not None:
        raise ToolError("only the person turns web search on or off")
    note = searxng.set_enabled(bool(on)) if on is not None else None
    return {**searxng.engines(), **({"done": note} if note else {})}


def tools() -> list[Tool]:
    S = schema
    T = lambda *a, **k: Tool(*a, group="train", **k)  # noqa: E731
    strs = {"type": "array", "items": {"type": "string"}}
    return [
        T("research_search", "Search papers and practice at once, free and keyless. Papers: Hugging Face Papers, "
          "OpenAlex, OpenReview, Semantic Scholar (papers, merged across sources and ranked by agreement, code, citations, "
          "upvotes, venue, recency; arXiv's own word search only when named in `sources`), plus GitHub, models on the "
          "Hugging Face Hub (`models`), Hacker News, the web, X, Reddit, blogs (Substack) and Bluesky (practice: leads, "
          "not evidence). `practice` gives the first `limit` leads with their text, one source after another and not "
          "by importance; `more_leads` lists every other one, by source, in a line with its link. `foundations`: the papers most of the results "
          "cite, which is where the original method paper turns up when the results are its follow-ups. Give up to "
          "four short queries, each for a question that could change the recipe, never the person's code, repo "
          "names or data (more are dropped: `queries_dropped` says which). Rows are compact: title, year, venue, "
          "citations, code, a two-sentence TL;DR. `unavailable` lists sources that did "
          "not answer; `providers` gives each source's status (ok, empty, failed, challenge: a bot check) with rows "
          "returned and kept.",
          S({"queries": strs, "sources": strs, "limit": {"type": "integer"},
             "since_year": {"type": "integer"}}, ["queries"]), research_search, verbatim=True, max_output=SEARCH_CHARS,
          title=lambda a: "; ".join(a.get("queries") or []) if isinstance(a.get("queries"), list) else str(a.get("queries") or "")),
        T("paper_read", "Read one paper. Without `sections`, its title, abstract, code links and outline "
          "(section names and sizes); then call again with `sections` (words from the outline: \"method\", "
          "\"ablation\", \"limitations\", \"4.2\") for only those. arXiv ids or URLs, Hugging Face paper URLs; "
          "OpenReview forums when OpenReview allows it. A long section "
          "says `next_offset`: read on with `offset`; `unread` names sections asked for that did not fit.",
          S({"paper": {"type": "string"}, "sections": strs, "offset": {"type": "integer"}}, ["paper"]), paper_read,
          verbatim=True,
          title=lambda a: str(a.get("paper") or "")),
        T("page_read", "Read one web page as text, up to 24,000 characters at a time. A model card, a dataset card, a "
          "repository's README or one of its files (a raw.githubusercontent.com link: training code and configs), "
          "a blog post, a Reddit thread (the post and its top comments by score) or an X post. A long page says "
          "`next_offset`: read on with `offset`, or jump to a part with `find` (e.g. \"Training\"). Sites that "
          "refuse plain readers are read through free public readers.",
          S({"url": {"type": "string"}, "find": {"type": "string"}, "offset": {"type": "integer"}}, ["url"]),
          page_read, title=lambda a: a.get("url", "") + (f" · {a['find']}" if a.get("find") else ""),
          verbatim=True),
        T("research_price", "What a scale costs, free and read-only (nothing runs or is spent, no "
          "recipe needed). `base_model` + `rows` + `tokens_per_row` + `epochs` (+ `method`, `gpu`): a training run's "
          "minutes and dollars on each Modal GPU that holds it. `teacher` + `generate_rows` + `max_tokens`: what "
          "that many teacher answers cost. Always: every GPU's hourly price and what work in this project measured "
          "to cost. Estimates can be off several times; real job numbers replace them.",
          S({"base_model": {"type": "string"}, "rows": {"type": "integer"}, "tokens_per_row": {"type": "integer"},
             "method": {"type": "string"}, "epochs": {"type": "integer"}, "gpu": {"type": "string"},
             "teacher": {"type": "string"}, "generate_rows": {"type": "integer"}, "max_tokens": {"type": "integer"}},
            []), research_price,
          title=lambda a: " · ".join(str(x) for x in (a.get("base_model"), a.get("rows"), a.get("teacher")) if x)),
        T("web_search_engine","What web search is using, and turn the local SearXNG on or off when the person asks. "
          "SearXNG runs in Docker and asks Google, Bing, Brave and others, plus DuckDuckGo; off stops its container and search goes on with DuckDuckGo alone. Without `on`, only "
          "says what is in use.",
          S({"on": {"type": "boolean"}}, []), web_search_engine),
    ]
