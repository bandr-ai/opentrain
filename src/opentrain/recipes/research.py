"""Search for the recipe agent (and for the main agent on an unknown error): find what others tried, read only
what matters.

No keys, no paid search. The open scholarly sources and community sources are queried in parallel:

- papers: arXiv, Hugging Face Papers (semantic search, upvotes, linked code), OpenAlex (citations,
  venue), OpenReview (peer-reviewed venues and their reviews), Semantic Scholar (TL;DRs; keyless calls
  share a rate limit, so it is skipped when busy; ``S2_API_KEY`` lifts it);
- code: GitHub repositories;
- practice: Hacker News, and the open web through DuckDuckGo (``site:x.com`` and ``site:reddit.com``
  for what practitioners report).

The shape follows the open deep-research agents (Open Deep Research, STORM, PaperQA2): search wide
from several angles, merge and rank, read abstracts before papers, and read only the sections that
answer the question. The agent is the reasoner; this module is the retrieval, kept small in tokens:
compact rows, a paper's outline first, then only the sections asked for.

Queries leave this machine: they describe the method and the failure, never the person's code or data.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

UA = "opentrain-research/1.0 (+https://github.com/bandr-ai/opentrain)"
PAPERS = ("arxiv", "hf", "openalex", "openreview", "s2")
PRACTICE = ("github", "hn", "web", "x", "reddit")
SOURCES = PAPERS + PRACTICE


MAX_BYTES = 8 << 20  # a paper's HTML is a few MB; nothing read here needs more


def _get(url: str, timeout: float = 15, headers: dict[str, str] | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https hosts
        if not r.geturl().startswith("https://"):
            raise RuntimeError(f"redirected off https: {r.geturl()[:80]}")
        return r.read(MAX_BYTES)


def _json(url: str, **kw: Any) -> Any:
    return json.loads(_get(url, **kw))


def _q(s: str) -> str:
    return urllib.parse.quote(s)


def _clip(s: str | None, n: int) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[: n - 1].rsplit(" ", 1)[0] + "…"


def _tldr(abstract: str | None, n: int = 320) -> str:
    sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", abstract or "").strip())
    return _clip(" ".join(sents[:2]), n)


def _key(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (title or "").lower())[:80]


_STOP = set("a an and are as at be by does doesn't did do for from has have how in into is it its of on or "
             "than that the this to was were what when which while why with without not no our we small".split())


def _keywords(q: str, k: int) -> str:
    """Keyword engines (GitHub, Hacker News, arXiv) AND every term: give them the few that carry the query."""
    words = [w for w in re.findall(r"[\w-]+", q) if w.lower() not in _STOP and len(w) > 1]
    return " ".join(words[:k])


def _arxiv_id(s: str) -> str | None:
    m = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", s or "")
    return m.group(1) if m else None


# ---------------------------------------------------------------- sources: papers

def _arxiv(q: str, n: int, get: Callable = _get) -> list[dict]:
    terms = _keywords(q, 5).split()
    query = " AND ".join(f"all:{t}" for t in terms) or f"all:{q}"
    return _arxiv_entries(get(f"https://export.arxiv.org/api/query?search_query={_q(query)}&max_results={n}"
                              "&sortBy=relevance"))


def _arxiv_entries(raw: bytes) -> list[dict]:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(raw).findall("a:entry", ns):
        aid = _arxiv_id(e.findtext("a:id", "", ns)) or ""
        out.append({"id": f"arxiv:{aid}", "arxiv": aid, "title": _clip(e.findtext("a:title", "", ns), 200),
                    "year": int((e.findtext("a:published", "", ns) or "0")[:4] or 0) or None,
                    "abstract": e.findtext("a:summary", "", ns), "url": f"https://arxiv.org/abs/{aid}"})
    return out


def _hf(q: str, n: int, get: Callable = _json) -> list[dict]:
    out = []
    for r in (get(f"https://huggingface.co/api/papers/search?q={_q(q)}&limit={n}") or [])[:n]:
        p = r.get("paper") or r
        aid = p.get("id") or ""
        out.append({"id": f"arxiv:{aid}", "arxiv": aid, "title": _clip(p.get("title"), 200),
                    "year": int((p.get("publishedAt") or "0")[:4] or 0) or None,
                    "abstract": p.get("ai_summary") or p.get("summary"), "upvotes": p.get("upvotes"),
                    "code": p.get("githubRepo"), "url": f"https://huggingface.co/papers/{aid}"})
    return out


def _openalex(q: str, n: int, get: Callable = _json) -> list[dict]:
    fields = "title,publication_year,cited_by_count,doi,ids,primary_location,abstract_inverted_index"
    d = get(f"https://api.openalex.org/works?search={_q(q)}&per-page={n}&select={fields}")
    out = []
    for w in d.get("results") or []:
        inv = w.get("abstract_inverted_index") or {}
        words = sorted(((i, wd) for wd, idx in inv.items() for i in idx))
        loc = (w.get("primary_location") or {}).get("source") or {}
        aid = _arxiv_id(json.dumps(w.get("ids") or {}) + (w.get("doi") or ""))
        out.append({"id": f"arxiv:{aid}" if aid else (w.get("doi") or w.get("title")), "arxiv": aid,
                    "title": _clip(w.get("title"), 200), "year": w.get("publication_year"),
                    "abstract": " ".join(wd for _, wd in words), "citations": w.get("cited_by_count"),
                    "venue": loc.get("display_name"), "url": w.get("doi") or ""})
    return out


def _openreview(q: str, n: int, get: Callable = _json) -> list[dict]:
    d = get(f"https://api2.openreview.net/notes/search?term={_q(q)}&limit={n * 3}&source=forum")
    out, seen = [], set()
    ratings: dict[str, list[str]] = {}
    for note in d.get("notes") or []:
        r = ((note.get("content") or {}).get("rating") or {}).get("value")
        if r is not None and note.get("forum") != note.get("id"):
            ratings.setdefault(note.get("forum"), []).append(str(r).split(":")[0].split(" ")[0])
    for note in d.get("notes") or []:
        c = note.get("content") or {}
        title = (c.get("title") or {}).get("value")
        if not title or note.get("forum") in seen:
            continue
        seen.add(note.get("forum"))
        venue = (c.get("venue") or {}).get("value") or ""
        out.append({"id": f"openreview:{note.get('forum')}", "openreview": note.get("forum"),
                    "title": _clip(title, 200), "abstract": (c.get("abstract") or {}).get("value"),
                    "venue": venue, "year": int(m.group()) if (m := re.search(r"20\d\d", venue)) else None,
                    "ratings": ratings.get(note.get("forum")),
                    "url": f"https://openreview.net/forum?id={note.get('forum')}"})
        if len(out) >= n:
            break
    return out


def _s2(q: str, n: int, get: Callable = _json) -> list[dict]:
    key = os.environ.get("S2_API_KEY")
    fields = "title,year,venue,citationCount,tldr,externalIds,abstract"
    url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={_q(q)}&limit={n}&fields={fields}"
    d = get(url, headers={"x-api-key": key} if key else None)
    out = []
    for p in d.get("data") or []:
        aid = (p.get("externalIds") or {}).get("ArXiv")
        out.append({"id": f"arxiv:{aid}" if aid else p.get("paperId"), "arxiv": aid,
                    "title": _clip(p.get("title"), 200), "year": p.get("year"), "venue": p.get("venue") or None,
                    "citations": p.get("citationCount"),
                    "abstract": ((p.get("tldr") or {}).get("text")) or p.get("abstract"),
                    "url": f"https://www.semanticscholar.org/paper/{p.get('paperId')}"})
    return out


# ---------------------------------------------------------------- sources: code and practice

def _github(q: str, n: int, get: Callable = _json) -> list[dict]:
    terms = _keywords(q, 3) + " stars:>20"
    d = get(f"https://api.github.com/search/repositories?q={_q(terms)}&per_page={n}")
    return [{"title": r["full_name"], "url": r["html_url"], "snippet": _clip(r.get("description"), 200),
             "stars": r.get("stargazers_count"), "updated": (r.get("pushed_at") or "")[:10]}
            for r in (d.get("items") or [])[:n]]


def _hn(q: str, n: int, get: Callable = _json) -> list[dict]:
    d = get(f"https://hn.algolia.com/api/v1/search?query={_q(_keywords(q, 3))}&hitsPerPage={n}")
    return [{"title": h.get("title") or _clip(h.get("comment_text"), 120),
             "url": h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}",
             "points": h.get("points"), "snippet": _clip(h.get("story_text") or h.get("comment_text"), 200),
             "updated": (h.get("created_at") or "")[:10]} for h in (d.get("hits") or [])[:n]]


_DDG_A = re.compile(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_DDG_S = re.compile(r'class="result__snippet"[^>]*>(.*?)</a>', re.S)


def _strip(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or ""))


def _searxng(base: str, q: str, n: int, get: Callable = _json) -> list[dict]:
    d = get(f"{base.rstrip('/')}/search?q={_q(q)}&format=json")
    return [{"title": _clip(r.get("title"), 160), "url": r.get("url"), "snippet": _clip(r.get("content"), 220)}
            for r in (d.get("results") or [])[:n]]


def _ddg(q: str, n: int, get: Callable = _get) -> list[dict]:
    """The open web: the person's own SearXNG when ``OPENTRAIN_SEARXNG`` names one (open source, keyless,
    many engines), else DuckDuckGo's HTML page, which blocks automated callers at times."""
    if base := os.environ.get("OPENTRAIN_SEARXNG"):
        return _searxng(base, q, n)
    page = get(f"https://html.duckduckgo.com/html/?q={_q(q)}").decode(errors="replace")
    links, snips = _DDG_A.findall(page), _DDG_S.findall(page)
    if not links and "result" not in page[:20000]:
        raise RuntimeError("DuckDuckGo refused an automated search; set OPENTRAIN_SEARXNG to a SearXNG instance")
    out = []
    for i, (href, title) in enumerate(links[:n]):
        u = urllib.parse.parse_qs(urllib.parse.urlparse(html.unescape(href)).query).get("uddg", [href])[0]
        out.append({"title": _clip(_strip(title), 160), "url": u,
                    "snippet": _clip(_strip(snips[i]) if i < len(snips) else "", 220)})
    return out


def _web(q: str, n: int, get: Callable = _get) -> list[dict]:
    return _ddg(q, n, get)


def _x(q: str, n: int, get: Callable = _get) -> list[dict]:
    return _ddg(f"site:x.com {q}", n, get)


def _reddit(q: str, n: int, get: Callable = _get) -> list[dict]:
    return _ddg(f"site:reddit.com {q}", n, get)


FETCH: dict[str, Callable[[str, int], list[dict]]] = {
    "arxiv": _arxiv, "hf": _hf, "openalex": _openalex, "openreview": _openreview, "s2": _s2,
    "github": _github, "hn": _hn, "web": _web, "x": _x, "reddit": _reddit}


# ---------------------------------------------------------------- search: fan out, merge, rank

# semantic sources rank by meaning, keyword ones by matching words: trust the first kind's order more
WEIGHT = {"hf": 1.3, "s2": 1.3, "openalex": 1.0, "arxiv": 0.9, "openreview": 0.7}


def _merge_papers(found: dict[str, list[dict]], since: int | None) -> list[dict]:
    """One row per paper across sources; ranked by reciprocal rank (agreement across sources) plus small
    boosts for code, citations, upvotes, a peer-reviewed venue and recency."""
    rows: dict[str, dict] = {}
    alias: dict[str, str] = {}  # a title, and an arXiv id, both lead to the same row
    for src, items in found.items():
        for rank, it in enumerate(items):
            keys = [k for k in (it.get("arxiv"), _key(it.get("title", ""))) if k]
            if not keys:
                continue
            k = next((alias[x] for x in keys if x in alias), keys[0])
            for x in keys:
                alias[x] = k
            r = rows.setdefault(k, {"sources": [], "score": 0.0})
            if src not in r["sources"]:
                r["sources"].append(src)
                r["score"] += WEIGHT.get(src, 1.0) / (rank + 3)
            for f in ("id", "arxiv", "openreview", "title", "year", "venue", "citations", "upvotes", "code", "ratings",
                      "url"):
                if it.get(f) and not r.get(f):
                    r[f] = it[f]
            if it.get("abstract") and (not r.get("abstract") or src == "s2"):
                r["abstract"] = it["abstract"]
    this_year = time.gmtime().tm_year
    out = []
    for r in rows.values():
        if since and r.get("year") and r["year"] < since:
            continue
        cites = r.get("citations") or 0
        r["score"] += (0.15 if r.get("code") else 0) + min(cites, 500) / 2500 + min(r.get("upvotes") or 0, 100) / 500
        r["score"] += 0.1 if r.get("openreview") or re.search(r"ICLR|NeurIPS|ICML|ACL|EMNLP|COLM", r.get("venue") or "") else 0
        r["score"] += 0.1 if r.get("year") and r["year"] >= this_year - 1 else 0
        r["tldr"] = _tldr(r.pop("abstract", ""))
        out.append(r)
    out.sort(key=lambda r: -r["score"])
    for r in out:
        r["score"] = round(r["score"], 3)
    return out


def _shingles(text: str, n: int = 6) -> set[str]:
    w = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def leaks(queries: list[str], sealed_texts: list[str], n: int = 6) -> bool:
    """A query that shares a run of ``n`` words with a sealed task's text would carry it off this machine."""
    q = set().union(*(_shingles(x, n) for x in queries)) if queries else set()
    return bool(q) and any(q & _shingles(t, n) for t in sealed_texts)


def search(queries: list[str], sources: list[str] | None = None, limit: int = 10, since: int | None = None,
           fetch: dict[str, Callable] | None = None) -> dict[str, Any]:
    """Every query on every source at once; papers merged and ranked, practice kept as leads."""
    fetch = fetch or FETCH
    srcs = [s for s in (sources or SOURCES) if s in fetch]
    per = max(5, min(12, limit))
    jobs = [(s, q) for q in queries[:4] for s in srcs]
    found: dict[str, list[dict]] = {}
    leads: list[dict] = []
    errors: dict[str, str] = {}

    def one(sq: tuple[str, str]) -> tuple[str, list[dict] | Exception]:
        s, q = sq
        try:
            return s, fetch[s](q, per)
        except Exception as exc:  # noqa: BLE001 - one source down never stops the search
            return s, exc

    with ThreadPoolExecutor(max_workers=8) as pool:
        for s, r in pool.map(one, jobs):
            if isinstance(r, Exception):
                msg = str(r)
                errors[s] = "rate-limited (set S2_API_KEY to lift it)" if s == "s2" and "429" in msg else _clip(msg, 120)
            elif s in PAPERS:
                found.setdefault(s, []).extend(r)
            else:
                leads += [{**x, "source": s} for x in r]
    papers = _merge_papers(found, since)[:limit]
    seen, practice = set(), []
    for x in leads:
        if x["url"] in seen:
            continue
        seen.add(x["url"])
        practice.append(x)
    return {"papers": papers, "practice": practice[: max(6, limit)],
            "unavailable": errors or None}


# ---------------------------------------------------------------- read: outline first, then sections

_HEAD = re.compile(r'<h([2-4])[^>]*class="ltx_title[^"]*"[^>]*>(.*?)</h\1>', re.S)


def _sections(page: str) -> list[tuple[str, str]]:
    """(heading, text) per section; a section's text includes its subsections."""
    page = re.sub(r"<(script|style|math)[^>]*>.*?</\1>", " ", page, flags=re.S)
    marks = list(_HEAD.finditer(page))
    out = []
    for i, m in enumerate(marks):
        level = int(m.group(1))
        end = next((n.start() for n in marks[i + 1:] if int(n.group(1)) <= level), len(page))
        body = page[m.end(): end]
        text = re.sub(r"\s+", " ", _strip(re.sub(r"</(p|div|tr|li|figcaption)>", "\n", body))).strip()
        out.append((_clip(_strip(m.group(2)), 120), text))
    return out


def read(paper: str, sections: list[str] | None = None, max_chars: int = 5000,
         get: Callable = _get, get_json: Callable = _json) -> dict[str, Any]:
    """A paper's outline and abstract (cheap), or only the sections asked for. arXiv ids and URLs, Hugging
    Face paper URLs, and OpenReview forums (which also give the reviewers' ratings and weaknesses)."""
    paper = paper.strip()
    orid = re.search(r"openreview(?:\.net/forum\?id=|:)([\w-]+)", paper)
    if orid:
        return _read_openreview(orid.group(1), get_json)
    aid = _arxiv_id(paper)
    if not aid:
        raise ValueError("give an arXiv id or URL, a Hugging Face paper URL, or an OpenReview forum id")
    try:
        page = get(f"https://arxiv.org/html/{aid}", timeout=30).decode(errors="replace")
    except Exception:  # noqa: BLE001 - older papers have no HTML version
        page = ""
    secs = _sections(page) if page else []
    title = _clip(_strip(m.group(1)), 200) if (m := re.search(r"<title>(.*?)</title>", page, re.S)) else ""
    refs = re.search(r'class="ltx_title[^"]*"[^>]*>\s*(References|Bibliography)', page)
    head = page[: min(max(len(page) // 6, 20000), refs.start() if refs else len(page))]  # its own code, not cited code
    code = sorted({u.rstrip(".") for u in re.findall(r"https?://github\.com/[\w.-]+/[\w.-]+", head)
                   if not re.search(r"github\.com/(arXiv|brucemiller)/", u)})[:3]
    if not secs:
        meta = _arxiv_entries(get(f"https://export.arxiv.org/api/query?id_list={aid}"))
        abstract = meta[0]["abstract"] if meta else ""
        return {"arxiv": aid, "title": meta[0]["title"] if meta else title, "abstract": _clip(abstract, 2000),
                "sections": None, "note": "no HTML version: the abstract only; the PDF is at "
                f"https://arxiv.org/pdf/{aid}"}
    abstract = next((t for h, t in secs if h.lower().startswith("abstract")), "")
    if not abstract and (m := re.search(r'<div[^>]*class="ltx_abstract"[^>]*>(.*?)</div>', page, re.S)):
        abstract = re.sub(r"^\s*Abstract\s*", "", re.sub(r"\s+", " ", _strip(m.group(1))).strip())
    if not sections:
        return {"arxiv": aid, "title": title, "abstract": _clip(abstract, 2000), "code": code or None,
                "outline": [{"section": h, "chars": len(t)} for h, t in secs if t],
                "next": "read only the sections that answer your question (sections=[...])"}
    want = [s.lower() for s in sections]
    picked, budget = [], max_chars * 3
    for h, t in secs:
        if any(w in h.lower() for w in want) and budget > 0:
            picked.append({"section": h, "text": _clip(t, min(max_chars, budget))})
            budget -= len(picked[-1]["text"])
    return {"arxiv": aid, "title": title, "sections": picked or None, "code": code or None,
            "missing": None if picked else [h for h, _ in secs][:40]}


def _read_openreview(forum: str, get_json: Callable = _json) -> dict[str, Any]:
    try:
        d = get_json(f"https://api2.openreview.net/notes?forum={_q(forum)}&limit=100")
    except Exception:  # noqa: BLE001 - OpenReview puts direct reads behind a browser check at times
        return {"openreview": forum, "note": "OpenReview asked for a browser check, so the forum could not be "
                "read here. research_search rows carry its venue and reviewers' ratings; the PDF is at "
                f"https://openreview.net/pdf?id={forum}, and an arXiv version, if any, reads section by section."}
    notes = d.get("notes") or []
    main = next((n for n in notes if n.get("id") == forum), notes[0] if notes else {})
    c = main.get("content") or {}
    v = lambda x, k: ((x.get("content") or {}).get(k) or {}).get("value")  # noqa: E731
    ratings, weak, decision = [], [], None
    for n in notes:
        if v(n, "decision"):
            decision = v(n, "decision")
        r = v(n, "rating") or v(n, "recommendation")
        if r is not None:
            ratings.append(str(r).split(":")[0].split(" ")[0])
            if v(n, "weaknesses"):
                weak.append(_clip(v(n, "weaknesses"), 400))
    return {"openreview": forum, "title": (c.get("title") or {}).get("value"),
            "venue": (c.get("venue") or {}).get("value"), "decision": decision,
            "abstract": _clip((c.get("abstract") or {}).get("value"), 2000), "ratings": ratings or None,
            "weaknesses": weak[:4] or None, "pdf": f"https://openreview.net/pdf?id={forum}"}


# ------------------------------------------------------------------ the session's reading budget


@dataclass
class Budget:
    """What one recipe-agent session may read. Kept on the session (``metadata.research_budget``), so it holds
    whichever engine runs the subagent. Every read counts; past the warning share each result says how much
    is left; at the limit reads are refused and only filing the recipe remains. The same read twice is
    refused: the first result is already in the agent's context."""

    calls: int = 0
    chars: int = 0
    seen: list[str] = field(default_factory=list)

    MAX_CALLS = 30
    MAX_CHARS = 180_000
    WARN = 0.75

    @classmethod
    def load(cls, meta: dict[str, Any] | None) -> Budget:
        d = (meta or {}).get("research_budget") or {}
        return cls(calls=int(d.get("calls") or 0), chars=int(d.get("chars") or 0), seen=list(d.get("seen") or []))

    def dump(self) -> dict[str, Any]:
        return {"calls": self.calls, "chars": self.chars, "seen": self.seen[-200:]}

    @staticmethod
    def key(tool: str, args: dict[str, Any]) -> str:
        norm = json.dumps({k: v for k, v in sorted(args.items()) if v not in (None, "", [])}, sort_keys=True,
                          default=str).lower()
        return hashlib.sha1(f"{tool}:{norm}".encode()).hexdigest()[:16]

    def used(self) -> float:
        return max(self.calls / self.MAX_CALLS, self.chars / self.MAX_CHARS)

    def refuse(self, tool: str, args: dict[str, Any]) -> str | None:
        """Why this read may not run, or None."""
        if self.used() >= 1:
            return ("Reading budget spent. File the recipe now with what you have (recipe file); say in `gaps` "
                    "what you could not confirm.")
        if self.key(tool, args) in self.seen:
            return "You already read exactly this; its result is above. Use it, or read something else."
        return None

    def charge(self, tool: str, args: dict[str, Any], chars: int) -> str:
        """Count a read; return the note to add to its result (empty while there is room)."""
        self.calls += 1
        self.chars += max(0, int(chars))
        self.seen.append(self.key(tool, args))
        u = self.used()
        left = max(0, self.MAX_CALLS - self.calls)
        if u >= 1:
            return "Reading budget spent with this read. File the recipe now (recipe file)."
        if u >= 0.9:
            return f"About 10% of the reading budget left ({left} reads). Stop searching; file the recipe next."
        if u >= self.WARN:
            return f"A quarter of the reading budget left ({left} reads). Read only what decides the recipe."
        return ""
