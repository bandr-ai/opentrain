"""Search for the recipe agent (and for the main agent on an unknown error): find what others tried, read only
what matters.

No keys, no paid search. The open scholarly sources and community sources are queried in parallel:

- papers: arXiv, Hugging Face Papers (semantic search, upvotes, linked code), OpenAlex (citations,
  venue), OpenReview (peer-reviewed venues and their reviews), Semantic Scholar (TL;DRs; keyless calls
  share a rate limit, so it is skipped when busy; ``S2_API_KEY`` lifts it);
- code: GitHub repositories;
- practice: Hacker News, and the open web through a local SearXNG (started when Docker is here; see
  ``searxng.py``) and DuckDuckGo together, with ``site:x.com`` and ``site:reddit.com`` for what practitioners
  report. Reddit's and X's own search refuse logged-out callers, so they are reached through the web engines.

The shape follows the open deep-research agents (Open Deep Research, STORM, PaperQA2): search wide
from several angles, merge and rank, read abstracts before papers, and read only the sections that
answer the question. The agent is the reasoner; this module is the retrieval, kept small in tokens:
compact rows, a paper's outline first, then only the sections asked for.

Queries leave this machine: they describe the method and the failure, never the person's code or data.
"""

from __future__ import annotations

import hashlib
import html
import ipaddress
import itertools
import json
import os
import re
import socket
import string
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from opentrain import jsonl

UA = "opentrain-research/1.0 (+https://github.com/bandr-ai/opentrain)"
PAPERS = ("arxiv", "hf", "openalex", "openreview", "s2")
PRACTICE = ("github", "models", "hn", "web", "x", "reddit", "blogs", "bluesky")
SOURCES = PAPERS + PRACTICE
DEFAULT = tuple(x for x in SOURCES if x != "arxiv")
"""What a search asks when no sources are named. arXiv's own search matches words, not meaning, and blocks a machine
for an hour after a burst; Hugging Face Papers, OpenAlex and Semantic Scholar list the same arXiv papers with better
search. arXiv stays available by name, and is where papers are read."""


MAX_BYTES = 8 << 20  # a paper's HTML is a few MB; nothing read here needs more


_GH_TOKEN: list[str | None] = []


def github_token() -> str | None:
    """A GitHub token for the API: ``GITHUB_TOKEN`` / ``GH_TOKEN``, else the gh CLI's login (``gh auth token``) when
    gh is installed and logged in. Unsigned, GitHub allows 10 searches and 60 calls an hour; signed, 30 searches a
    minute and 5,000 calls an hour. Asked once per process."""
    if env := os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"):
        return env
    if not _GH_TOKEN:
        import shutil
        import subprocess

        token = None
        if gh := shutil.which("gh"):
            try:
                r = subprocess.run([gh, "auth", "token"], capture_output=True, text=True, timeout=5, check=False)
                token = r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None
            except (OSError, subprocess.TimeoutExpired):
                token = None
        _GH_TOKEN.append(token)
    return _GH_TOKEN[0]


def _get(url: str, timeout: float = 15, headers: dict[str, str] | None = None) -> bytes:
    url = urllib.parse.quote(url, safe=string.punctuation)  # a non-ASCII path (zh.wikipedia.org/wiki/机器学习) encoded
    headers = dict(headers or {})
    if urllib.parse.urlparse(url).hostname == "api.github.com" and "Authorization" not in headers and \
            (token := github_token()):
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers={"User-Agent": UA, **headers})
    with _PUBLIC.open(req, timeout=timeout) as r:
        if url.startswith("https://") and not r.geturl().startswith("https://"):
            raise RuntimeError(f"redirected off https: {r.geturl()[:80]}")
        return r.read(MAX_BYTES)


def _on_this_network(url: str) -> bool:
    """Whether ``url`` leads to this machine or its private network, by the addresses its host resolves to: a name
    says nothing (``127.1``, an intranet's ``wiki.corp.example.com``). A name that does not resolve here goes by its
    ending."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower().rstrip(".")
    if "." not in host and ":" not in host or host.endswith((".localhost", ".local", ".internal", ".lan")):
        return True
    try:
        found = {ipaddress.ip_address(a[4][0].split("%")[0]) for a in socket.getaddrinfo(host, None)}
    except (OSError, UnicodeError):
        return False
    # a VPN client that answers DNS itself gives every public name an address in 198.18.0.0/15, and often one in fc00::/7
    made_up = _VPN_NAMES if any(a in _VPN_NAMES[0] for a in found) else ()
    return any(not a.is_global and not any(a in net for net in made_up) for a in found)


_VPN_NAMES = (ipaddress.ip_network("198.18.0.0/15"), ipaddress.ip_network("fc00::/7"))


class _PublicRedirects(urllib.request.HTTPRedirectHandler):
    """A public page may not send the reader on to this machine or its network."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201
        if _on_this_network(newurl):
            raise RuntimeError("it redirects to a private address")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_PUBLIC = urllib.request.build_opener(_PublicRedirects)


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
    """The few words that carry the query, for keyword engines (GitHub and Hacker News AND every term)."""
    words = [w for w in re.findall(r"[\w-]+", q) if w.lower() not in _STOP and len(w) > 1]
    return " ".join(words[:k])


_ARXIV_ALONE = re.compile(r"\s*(?:arxiv[:\s]\s*)?(\d{4}\.\d{4,5})(?:v\d+)?\s*", re.I)
_ARXIV_IN = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html|format)/|huggingface\.co/papers/|10\.48550/arxiv\.|\barxiv:\s*)"
                       r"(\d{4}\.\d{4,5})(?!\d)", re.I)


def _arxiv_id(s: str) -> str | None:
    """An arXiv id only where something says it is one: the id alone (``2501.00001``, ``arXiv:2501.00001v2``), an
    arxiv.org or Hugging Face Papers link, or arXiv's DOI (``10.48550/arXiv.2501.00001``). Digits that only look like
    one are not: DOI ``10.1145/3673791.3698415`` is no arXiv paper."""
    s = s or ""
    m = _ARXIV_ALONE.fullmatch(s) or _ARXIV_IN.search(s)
    return m.group(1) if m else None


def _arxiv_from(*values: Any) -> str | None:
    """The arXiv id among a record's fields (a DOI, an ids dict, a URL), each read on its own."""
    for v in values:
        for x in (v.values() if isinstance(v, dict) else [v]):
            if isinstance(x, str) and (aid := _arxiv_id(x)):
                return aid
    return None


# ---------------------------------------------------------------- sources: papers

def _stem(w: str) -> str:
    w = w.lower()
    for suf in ("ing", "ies", "es", "ed", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


_ARXIV_GAP = 3.0
"""arXiv's API terms: one request every three seconds. Faster, and it answers 429 for a while."""
_ARXIV_COOL = 120.0
_arxiv_lock = threading.Lock()
_arxiv_at = {"last": 0.0, "blocked_until": 0.0}


def _arxiv_get(url: str, get: Callable) -> bytes:
    """One arXiv API call at a time, three seconds apart. After a 429 arXiv is skipped for two minutes (Hugging Face
    Papers, Semantic Scholar and OpenAlex still return arXiv papers) instead of every query waiting on it."""
    with _arxiv_lock:
        now = time.time()
        if now < _arxiv_at["blocked_until"]:
            raise RuntimeError("arXiv rate-limited this machine; skipped for now (other sources still list its papers)")
        time.sleep(max(0.0, _arxiv_at["last"] + _ARXIV_GAP - now))
        try:
            return get(url, timeout=30)
        except Exception as exc:
            if "429" in str(exc):
                _arxiv_at["blocked_until"] = time.time() + _ARXIV_COOL
            raise
        finally:
            _arxiv_at["last"] = time.time()


def _arxiv(q: str, n: int, get: Callable = _get) -> list[dict]:
    """arXiv's own search matches words, not meaning, and ANDing every word drops a paper that words one of them
    differently. So: any of the query's terms (up to 8), ranked by relevance, over-fetched, then kept only when the
    title and abstract share at least two of them, the papers that share the most first: a paper worded differently
    still makes the list, below the closer matches."""
    terms = _keywords(q, 8).split()
    if not terms:
        return []
    query = " OR ".join(f"all:{t}" for t in terms)
    rows = _arxiv_entries(_arxiv_get(f"https://export.arxiv.org/api/query?search_query={_q(query)}"
                                     f"&max_results={min(3 * n, 30)}&sortBy=relevance", get))
    want = {_stem(t) for t in terms}
    need = min(len(want), 2)  # two shared words keep a paper worded differently; one is mostly noise

    def hits(r: dict) -> int:
        text = {_stem(w) for w in re.findall(r"[\w-]+", f"{r.get('title') or ''} {r.get('abstract') or ''}")}
        return len(want & text)

    scored = [(hits(r), i, r) for i, r in enumerate(rows)]
    return [r for h, _, r in sorted(scored, key=lambda x: (-x[0], x[1])) if h >= need][:n]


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


def _oa(url: str) -> str:
    """OpenAlex answers without a key from a small daily budget shared by everyone on this IP; a free key
    (``OPENALEX_API_KEY``, openalex.org) gives this machine its own."""
    key = os.environ.get("OPENALEX_API_KEY")
    return f"{url}&api_key={_q(key)}" if key else url


def _openalex(q: str, n: int, get: Callable = _json) -> list[dict]:
    fields = "title,publication_year,cited_by_count,doi,ids,primary_location,abstract_inverted_index"
    d = get(_oa(f"https://api.openalex.org/works?search={_q(q)}&per-page={n}&select={fields}"))
    out = []
    for w in d.get("results") or []:
        inv = w.get("abstract_inverted_index") or {}
        words = sorted(((i, wd) for wd, idx in inv.items() for i in idx))
        loc = (w.get("primary_location") or {}).get("source") or {}
        aid = _arxiv_from(w.get("ids") or {}, w.get("doi"))
        out.append({"id": f"arxiv:{aid}" if aid else (w.get("doi") or w.get("title")), "arxiv": aid,
                    "title": _clip(w.get("title"), 200), "year": w.get("publication_year"),
                    "abstract": " ".join(wd for _, wd in words), "citations": w.get("cited_by_count"),
                    "venue": loc.get("display_name"), "url": w.get("doi") or ""})
    return out


_OR_PAPERS: dict[str, dict[str, str]] = {}
"""Each OpenReview paper a search returned in this process, by forum id: its title and abstract. OpenReview puts
direct reads of a forum behind a browser check (since late 2026); its search still answers, so the reader finds a
paper's reviews by searching what they say about it."""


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
        _OR_PAPERS[note.get("forum")] = {"title": title, "abstract": (c.get("abstract") or {}).get("value") or "",
                                         "venue": venue}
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


# ---------------------------------------------------------------- page text and bot checks

class Challenge(RuntimeError):
    """A source answered with a bot check (a CAPTCHA, an anomaly page) instead of results."""


class Rows(list):
    """A source's rows, with what it said besides them (``notes``): one engine of two refusing, say."""

    notes: list[str]

    def __init__(self, rows: Any = (), notes: list[str] | None = None) -> None:
        super().__init__(rows)
        self.notes = list(notes or [])


_CHALLENGE_TITLE = (("just a moment", "Cloudflare's browser check"),
                    ("attention required! | cloudflare", "Cloudflare's browser check"),
                    ("are you a robot", "a robot check"))
_CHALLENGE_MARKUP = (
    ("anomaly-modal", "DuckDuckGo's anomaly page"), ("bots use duckduckgo", "DuckDuckGo's anomaly page"),
    ("cf_chl_opt", "Cloudflare's browser check"), ("cf-chl-", "Cloudflare's browser check"),
    ('id="challenge-', "Cloudflare's browser check"), ("challenge-form", "a challenge form"),
    ('class="g-recaptcha"', "a reCAPTCHA"), ('class="h-captcha"', "an hCaptcha"))
_CHALLENGE_TEXT = (("verify you are human", "a human check"), ("unusual traffic", "an unusual-traffic check"),
                   ("are you a robot", "a robot check"))
_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)


def challenge(page: str) -> str | None:
    """What bot check a page is, when it is one: recognised by its title, the markup only a check page has, or what
    it asks the reader, never by a word a normal page's scripts or config mention (``hcaptcha`` in Wikipedia's
    settings, Cloudflare's ``challenge-platform`` script on any page it serves) or by an empty result list."""
    page = (page or "")[:60000]
    low = page.lower()
    title = (m.group(1) if (m := _TITLE.search(page)) else "").strip().lower()
    text = page_text(page).lower()
    return next((said for marks, where in ((_CHALLENGE_TITLE, title), (_CHALLENGE_MARKUP, low), (_CHALLENGE_TEXT, text))
                 for mark, said in marks if mark in where), None)


class _Text(HTMLParser):
    """Text of HTML. Attribute values never leak into it (a ``>`` inside ``data-props`` is still an attribute),
    entities are decoded, scripts and styles are dropped; for a whole page, the site's navigation and footer too, and
    ``main`` / ``article`` is kept apart so the content can be preferred."""

    SKIP = {"script", "style", "noscript", "svg", "template", "iframe", "canvas", "object", "select", "math"}
    CHROME = {"nav", "footer", "aside", "header"}
    MAIN = {"main", "article"}
    BLOCK = {"p", "div", "br", "li", "tr", "td", "th", "dd", "dt", "h1", "h2", "h3", "h4", "h5", "h6", "pre",
             "blockquote", "section", "table", "ul", "ol", "hr", "figcaption", "main", "article", "header", "footer"}

    def __init__(self, page: bool) -> None:
        super().__init__(convert_charrefs=True)
        self.page = page
        self.skip = self.chrome = self.main = 0
        self.role_main: list = []  # [tag, depth] of a <div role="main">-style element: closed by its own end tag
        self.all: list[str] = []
        self.content: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self.skip += 1
        elif self.page and tag in self.MAIN:
            self.main += 1
        elif self.page and not self.role_main and dict(attrs).get("role") == "main":
            self.main += 1
            self.role_main = [tag, 1]
        elif self.role_main and tag == self.role_main[0]:
            self.role_main[1] += 1
        elif self.page and tag in self.CHROME and not self.main:
            self.chrome += 1
        if tag in self.BLOCK:
            self._add("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.BLOCK:
            self._add("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif self.page and tag in self.MAIN:
            self.main = max(0, self.main - 1)
        elif self.role_main and tag == self.role_main[0]:
            self.role_main[1] -= 1
            if not self.role_main[1]:
                self.main, self.role_main = max(0, self.main - 1), []
        elif self.page and tag in self.CHROME and self.chrome:
            self.chrome -= 1
        if tag in self.BLOCK:
            self._add("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self._add(data)

    def _add(self, t: str) -> None:
        if self.skip:
            return
        if not self.chrome or self.main:
            self.all.append(t)
        if self.main:
            self.content.append(t)


def _strip(s: str) -> str:
    """Text of an HTML fragment (a title, a snippet, a section): tags dropped, entities decoded."""
    if not s or ("<" not in s and "&" not in s):
        return s or ""
    p = _Text(page=False)
    p.feed(s)
    p.close()
    return "".join(p.all)


def _lines(parts: list[str]) -> str:
    return "\n".join(x for x in (" ".join(line.split()) for line in "".join(parts).split("\n")) if x)


def page_text(page: str) -> str:
    """The readable text of a whole HTML page: its ``main`` or ``article`` when that holds the content, else the body
    without navigation, header, footer, scripts or styles. Parsed before any clipping, so attributes and embedded
    JSON never fill the window."""
    p = _Text(page=True)
    p.feed(page)
    p.close()
    content = _lines(p.content)
    return content if len(content.split()) >= 40 else _lines(p.all)


_AROUND = "()\"'“”‘’「」『』（）《》.,;:!?…"
_WORDS = re.compile(r"[\s，。、；：！？]+")  # Chinese and Japanese write no spaces between words: their clauses count


def _prose(word: str) -> bool:
    """A word of a sentence, in any script: letters (a capital only first), maybe an apostrophe or hyphen, and
    punctuation around it."""
    core = word.strip(_AROUND)
    return bool(core) and core[0].isalpha() and all(c in "'’-" or c.isalpha() and not c.isupper() for c in core[1:])


def unusable(text: str) -> str | None:
    """Why an extract is not worth reading, or None: almost no text, or mostly JSON and template code (``{%``,
    ``"key":``) rather than sentences. Letters of any script count, so Chinese prose is prose."""
    letters = sum(c.isalpha() for c in text or "")
    if letters < 100:
        return f"only {letters} letters of text: the page's content did not come through (it may load it by script)"
    words = [w for w in _WORDS.split(text) if w]
    prose = sum(map(_prose, words)) / len(words)
    code = sum(text.count(c) for c in '{}[]"<>|\\=%') / max(1, len(text))
    if prose < 0.35 or (code > 0.06 and prose < 0.6):
        return (f"mostly code or data, not prose ({round(prose * 100)}% words, {round(code * 100)}% JSON/template "
                "symbols): the page holds no readable card or article")
    return None


# ---------------------------------------------------------------- sources: code and practice

def _github(q: str, n: int, get: Callable = _json) -> list[dict]:
    terms = _keywords(q, 3) + " stars:>20"
    d = get(f"https://api.github.com/search/repositories?q={_q(terms)}&per_page={n}")
    return [{"title": r["full_name"], "url": r["html_url"], "snippet": _clip(r.get("description"), 200),
             "stars": r.get("stargazers_count"), "updated": (r.get("pushed_at") or "")[:10]}
            for r in (d.get("items") or [])[:n]]


def _models(q: str, n: int, get: Callable = _json, cards: Callable | None = None) -> list[dict]:
    """Models on the Hugging Face Hub: those whose card says the query (``models.search_cards``), then those whose id
    holds its core phrase, most downloaded first. What someone trained for the job is often only there, with no
    paper or post. One list failing leaves the other."""
    from opentrain.recipes import models

    def by_card() -> list[dict]:
        return [{"title": m["id"], "url": m["url"], "updated": m.get("updated"), "likes": m.get("likes"),
                 "snippet": _clip("; ".join(x for x in (
                     f"on {', '.join(m['base_model'])}" if m.get("base_model") else "",
                     ", ".join(m.get("tags") or [])[:80], m.get("card") or "") if x), 220)}
                for m in (cards or models.search_cards)(q, limit=n)]

    def by_id() -> list[dict]:
        rows = get(f"{models.HF}/api/models?search={_q(_phrase(q))}&sort=downloads&direction=-1&limit={n}")
        return [{"title": m["id"], "url": f"{models.HF}/{m['id']}", "likes": m.get("likes"),
                 "updated": (m.get("lastModified") or m.get("createdAt") or "")[:10] or None,
                 "snippet": _clip(", ".join(t for t in m.get("tags") or [] if ":" not in t), 120)}
                for m in rows or [] if m.get("id")]

    lists, errors = [], []
    for f in (by_card, by_id):
        try:
            lists.append(f())
        except (OSError, ValueError) as exc:
            errors.append(_clip(str(exc), 80))
    if not lists:
        raise RuntimeError("; ".join(errors))
    rows: dict[str, dict] = {}
    for r in _interleave(lists):
        rows.setdefault(r["url"], r)
    return Rows(list(rows.values())[:n], errors)


def _hn(q: str, n: int, get: Callable = _json) -> list[dict]:
    """Hacker News stories and comments. Algolia returns comment and story text as HTML (``<p>``, ``&gt;``); the
    rows carry plain text. ``thread``: the story a comment belongs to, so one discussion fills one row."""
    d = get(f"https://hn.algolia.com/api/v1/search?query={_q(_keywords(q, 3))}&hitsPerPage={n}")
    out = []
    for h in (d.get("hits") or [])[:n]:
        body = _strip(h.get("story_text") or h.get("comment_text") or "")
        story = h.get("story_id") or h.get("objectID")
        title = h.get("title") or (f"Comment on: {_strip(h['story_title'])}" if h.get("story_title") else body)
        out.append({"title": _clip(title, 120),
                    "url": h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}",
                    "points": h.get("points"), "snippet": _clip(body, 200),
                    "updated": (h.get("created_at") or "")[:10], "thread": f"hn:{story}"})
    return out


_DDG_A = re.compile(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_DDG_S = re.compile(r'class="result__snippet"[^>]*>(.*?)</a>', re.S)
_DDG_NONE = re.compile(r"no-results|No results found|No more results", re.I)


def _real(url: str | None) -> bool:
    """A link a person can open: SearXNG passes some engines' redirect stubs through (Brave's ``http:///go/v1/...``)."""
    p = urllib.parse.urlparse(url or "")
    return p.scheme in ("http", "https") and bool(p.netloc)


def _local_json(url: str, timeout: float = 30) -> Any:
    """GET from the local SearXNG: plain http to this machine, which ``_get`` refuses for every other host."""
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - the person's own SearXNG
        return json.loads(r.read(MAX_BYTES))


_BRAVE_TO = re.compile(r'class="destination[^"]*"\s+href="(https?://[^"]+)"')


def _unbrave(rows: list[dict], n: int, get: Callable = _get) -> list[dict]:
    """Brave's results arrive through SearXNG as its redirect pages (``http:///go/v1/...``, no host): read the real
    link from each page (its ``destination`` anchor), side by side. Stubs whose page says nothing are dropped."""
    def real(path: str) -> str | None:
        try:
            m = _BRAVE_TO.search(get(f"https://search.brave.com{path}", timeout=8).decode(errors="replace"))
        except Exception:  # noqa: BLE001 - one stub unread: the others still count
            return None
        return html.unescape(m.group(1)) if m else None

    # only as many as the search keeps: each is one more request to Brave, which rate-limits a busy machine
    stubs = [r for r in rows if not _real(r["url"]) and urllib.parse.urlparse(r["url"] or "").path.startswith("/go/")]
    stubs = stubs[: max(0, n - sum(1 for r in rows if _real(r["url"])))]
    if stubs:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for r, u in zip(stubs, pool.map(lambda r: real(urllib.parse.urlparse(r["url"]).path), stubs)):
                r["url"] = u
    return [r for r in rows if _real(r["url"])][:n]


_SX_GAP, _SX_KEEP = 1.0, 600.0
"""The local SearXNG is asked one search at a time, a second apart: every search goes to all its engines, and a
burst (a research search runs up to four queries over web, X and Reddit at once) is what gets engines rate-limited.
A query's answer is reused for ten minutes."""
_sx_lock = threading.Lock()
_sx_at = {"last": 0.0}
_sx_cache: dict[str, tuple[float, Any]] = {}


def _searxng_get(url: str, get: Callable) -> Any:
    with _sx_lock:
        now = time.time()
        hit = _sx_cache.get(url)
        if hit and now - hit[0] < _SX_KEEP:
            return hit[1]
        time.sleep(max(0.0, _sx_at["last"] + _SX_GAP - now))
        try:
            d = get(url)
        finally:
            _sx_at["last"] = time.time()
        if d.get("results"):
            _sx_cache[url] = (time.time(), d)
            for k in [k for k, (t, _) in _sx_cache.items() if time.time() - t > _SX_KEEP]:
                _sx_cache.pop(k, None)
        return d


def _searxng(base: str, q: str, n: int, get: Callable = _local_json, page: Callable = _get,
             engines: str | None = None) -> list[dict]:
    from . import searxng

    local = base.rstrip("/") == searxng.LOCAL
    engines = f"&engines={_q(engines or searxng.ENGINES)}" if local or engines else ""
    url = f"{base.rstrip('/')}/search?q={_q(q)}{engines}&format=json"
    d = _searxng_get(url, get) if local and get is _local_json else get(url)
    rows = [{"title": _clip(_strip(r.get("title")), 160), "url": r.get("url"),
             "snippet": _clip(_strip(r.get("content")), 220)} for r in (d.get("results") or [])][: n * 2]
    rows = _unbrave(rows, n, page)
    checks = [str(e[0]) for e in d.get("unresponsive_engines") or []
              if isinstance(e, (list, tuple)) and len(e) > 1 and re.search(r"captcha|denied|blocked", str(e[1]), re.I)]
    if not rows and checks:
        raise Challenge(f"SearXNG's engines showed bot checks ({', '.join(checks[:4])})")
    return Rows(rows, [f"bot checks on {', '.join(checks[:4])}"] if checks else None)


_DDG_COOL = 600.0
_ddg_at = {"down_until": 0.0}


def _ddg(q: str, n: int, get: Callable = _get) -> list[dict]:
    """DuckDuckGo's HTML page: keyless, and it refuses automated callers at times (its anomaly page: a bot check,
    said as such). A page of no results is an empty answer, not a refusal. Some networks cannot reach it at all:
    after a timeout it is skipped for ten minutes instead of every search waiting on it."""
    if time.time() < _ddg_at["down_until"]:
        raise RuntimeError("unreachable from this network a moment ago; skipped for now")
    try:
        page = get(f"https://html.duckduckgo.com/html/?q={_q(q)}").decode(errors="replace")
    except Exception as exc:
        if "timed out" in str(exc).lower() or isinstance(exc, TimeoutError):
            _ddg_at["down_until"] = time.time() + _DDG_COOL
        raise
    links, snips = _DDG_A.findall(page), _DDG_S.findall(page)
    if not links:
        if said := challenge(page):
            raise Challenge(f"DuckDuckGo refused an automated search: {said}")
        if _DDG_NONE.search(page):
            return []
        raise RuntimeError("DuckDuckGo refused an automated search: the page had no results list")
    out = []
    for i, (href, title) in enumerate(links[:n]):
        u = urllib.parse.parse_qs(urllib.parse.urlparse(html.unescape(href)).query).get("uddg", [href])[0]
        if _real(u):
            out.append({"title": _clip(_strip(title), 160), "url": u,
                        "snippet": _clip(_strip(snips[i]) if i < len(snips) else "", 220)})
    return out


def _claude_web(q: str, n: int, domains: tuple[str, ...] = ()) -> list[dict]:
    """The last web search: Claude Code's own WebSearch, run as ``claude -p`` with that one tool, under the person's
    Claude Code login. Used when SearXNG and DuckDuckGo found fewer than ``THIN`` rows. The query is the same as every other
    engine's (never the person's data). ``domains``: only those sites (its ``allowed_domains``; it ignores
    ``site:``). Off when ``OPENTRAIN_CLAUDE_WEB=off`` or Claude Code is not installed."""
    import shutil
    import subprocess

    claude = shutil.which("claude")
    if not claude or (os.environ.get("OPENTRAIN_CLAUDE_WEB") or "").lower() in ("off", "0", "false", "no"):
        raise RuntimeError("Claude Code is not installed" if not claude else "off (OPENTRAIN_CLAUDE_WEB=off)")
    only = f" and allowed_domains {json.dumps(list(domains))}" if domains else ""
    prompt = f"Use WebSearch exactly once with this query{only}, then reply OK.\nQuery: {q}"
    try:
        r = subprocess.run([claude, "-p", prompt, "--tools", "WebSearch", "--allowedTools", "WebSearch",
                            "--setting-sources", "", "--strict-mcp-config", "--model", "haiku", "--max-turns", "3",
                            "--output-format", "stream-json", "--verbose"],
                           capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Claude Code's web search timed out") from exc
    out: list[dict] = []
    for line in jsonl.lines(r.stdout):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        found = ev.get("tool_use_result") if isinstance(ev, dict) else None
        blocks = found.get("results") if isinstance(found, dict) else None
        for block in blocks if isinstance(blocks, list) else []:
            for hit in (block.get("content") or []) if isinstance(block, dict) else []:
                if isinstance(hit, dict) and _real(hit.get("url")):
                    out.append({"title": _clip(_strip(hit.get("title")), 160), "url": hit["url"], "snippet": ""})
    if not out:
        raise RuntimeError(f"Claude Code's web search found nothing ({_clip(r.stderr, 80) or 'no results'})")
    return out[:n]


THIN = 3
"""Fewer web results than this and Claude Code's web search is asked too (about $0.01 a search): from this machine
on 2026-12-17 Google refused SearXNG outright, Brave rate-limited it and Bing answered with unrelated pages, so the free engines alone can come
back with one or two rows."""


def _open_web(q: str, n: int, get: Callable = _get, searx: Callable | None = None,
              base: str | None = None, last: Callable[[str, int], list[dict]] | None = None) -> list[dict]:
    """The open web from every keyless engine at once: the local SearXNG (``searxng.ENGINES``; the search waits
    for it to be up) and DuckDuckGo, interleaved and deduplicated. When they find fewer than ``THIN``, Claude Code's
    own web search too (``_claude_web``, or ``last``). One of them refusing is fine (said in the rows' ``notes``); all
    refusing is the error (a ``Challenge`` when a bot check was one of the reasons)."""
    from . import searxng

    base = base if base is not None else searxng.address(wait=searxng.WAIT)
    errors: list[str] = []
    notes: list[str] = []
    checked = False

    def ask(name: str, f: Callable[[], list[dict]]) -> list[dict]:
        nonlocal checked
        try:
            got = f()
        except Exception as exc:  # noqa: BLE001
            checked = checked or isinstance(exc, Challenge)
            errors.append(f"{name}: {_clip(str(exc), 80)}")
            return []
        notes.extend(f"{name}: {x}" for x in getattr(got, "notes", []))
        return list(got)

    def searx_ask() -> list[dict]:
        try:
            return _searxng(base, q, n, searx or _local_json, get)
        except (OSError, ValueError):  # the local one went away (its process ended, Docker quit): start it, ask again
            if base != searxng.LOCAL or searx is not None:
                raise
            searxng.lost()
            again = searxng.address(wait=searxng.WAIT)
            if not again:
                raise
            return _searxng(again, q, n, _local_json, get)

    asks: list[tuple[str, Callable[[], list[dict]]]] = [("duckduckgo", lambda: _ddg(q, n, get))]
    if base:
        asks.insert(0, ("searxng", searx_ask))
    with ThreadPoolExecutor(max_workers=len(asks)) as pool:
        lists = list(pool.map(lambda a: ask(*a), asks))
    out, seen = [], set()
    lists = [_relevant(x, q) for x in lists]
    for row in (r for group in zip(*[x + [None] * (n - len(x)) for x in lists]) for r in group if r):
        key = row["url"].split("#")[0].rstrip("/")
        if key not in seen:
            seen.add(key)
            out.append(row)
    if len(out) < min(THIN, n):  # the keyless engines refused or found next to nothing: Claude Code's web search
        for row in ask("claude code web search", lambda: (last or _claude_web)(q, n)):
            key = row["url"].split("#")[0].rstrip("/")
            if key not in seen:
                seen.add(key)
                out.append(row)
    if not out and errors:
        why = "; ".join(errors + ([] if base else [searxng.status()]))
        raise (Challenge if checked else RuntimeError)(why)
    return Rows(out[:n], errors + notes)


def _web(q: str, n: int, get: Callable = _get) -> list[dict]:
    return _open_web(q, n, get)


def _on(rows: list[dict], n: int, *hosts: str, path: str = "") -> list[dict]:
    """The first ``n`` rows on these sites (and, with ``path``, pages whose path matches it: an X post, not a
    profile): some engines ignore ``site:`` and return the rest of the web."""
    def ok(u: str) -> bool:
        p = urllib.parse.urlparse(u)
        h = (p.hostname or "").lower()
        return any(h == x or h.endswith("." + x) for x in hosts) and (not path or bool(re.search(path, p.path)))

    return Rows([r for r in rows if ok(r["url"])][:n], getattr(rows, "notes", None))


def _relevant(rows: list[dict], q: str) -> list[dict]:
    """The rows that are about the query: a bare home page (github.com/, x.com/) or a page whose title, snippet and
    address share no word with the query is dropped. Engines that cannot honour a query return such filler."""
    words = {_stem(w) for w in re.findall(r"[a-z0-9]+", _keywords(re.sub(r"site:\S+", "", q), 8).lower())
             if len(w) > 2}
    out = []
    for r in rows:
        p = urllib.parse.urlparse(r.get("url") or "")
        if p.path.strip("/") == "" and not p.query:
            continue
        text = f"{r.get('title') or ''} {r.get('snippet') or ''} {p.path}".lower()
        if not words or words & {_stem(w) for w in re.findall(r"[a-z0-9]+", text)}:
            out.append(r)
    return out


def _site(q: str, n: int, get: Callable, hosts: tuple[str, ...], path: str) -> list[dict]:
    """One site's pages through the web search (``site:``), kept only when they are that site's posts; too few, and
    Claude Code's web search is asked for that site too."""
    rows = _on(_open_web(f"site:{hosts[0]} {q}", n * 2, get), n, *hosts, path=path)
    notes = list(getattr(rows, "notes", []))
    if len(rows) < min(THIN, n):
        try:
            seen = {r["url"] for r in rows}
            rows = [*rows, *(r for r in _on(_claude_web(q, n * 2, hosts), n, *hosts, path=path)
                             if r["url"] not in seen)]
        except Exception as exc:  # noqa: BLE001 - what the free engines found still counts
            notes.append(f"claude code web search: {_clip(str(exc), 80)}")
    return Rows(rows[:n], notes)


NITTER = os.environ.get("OPENTRAIN_NITTER") or "https://ruf.st"
"""A Nitter instance (a free X front end) whose search answers logged-out callers. On 2026-12-17 it was the one
instance the Nitter status tracker listed as up; its search matches one or two words best."""
_NITTER_GAP, _NITTER_COOL = 2.0, 120.0
_nitter_lock = threading.Lock()
_nitter_at = {"last": 0.0, "blocked_until": 0.0}
_ITEM = re.compile(r"<item>(.*?)</item>", re.S)


def _tag(item: str, name: str) -> str:
    m = re.search(rf"<{name}>(.*?)</{name}>", item, re.S)
    v = m.group(1).strip() if m else ""
    return html.unescape(v[9:-3] if v.startswith("<![CDATA[") else v)


def _nitter(q: str, n: int, get: Callable = _get) -> list[dict]:
    """X posts from ``NITTER``'s search feed, 2 s apart (it rate-limits bursts; a 429 skips it for two minutes):
    the query's two key words, then its one key word when those find nothing."""
    out: list[dict] = []
    for words in dict.fromkeys(w for w in (_phrase(q), _keywords(q, 1)) if w):
        with _nitter_lock:
            if time.time() < _nitter_at["blocked_until"]:
                raise RuntimeError("the Nitter instance asked to slow down; skipped for two minutes")
            time.sleep(max(0.0, _nitter_at["last"] + _NITTER_GAP - time.time()))
            try:
                feed = get(f"{NITTER.rstrip('/')}/search/rss?f=tweets&q={_q(words)}", timeout=20).decode(errors="replace")
            except Exception as exc:
                if re.search(r"\b429\b", str(exc)):
                    _nitter_at["blocked_until"] = time.time() + _NITTER_COOL
                raise
            finally:
                _nitter_at["last"] = time.time()
        for item in _ITEM.findall(feed):
            m = re.search(r"/([^/]+)/status/(\d+)", _tag(item, "link"))
            if not m:
                continue
            when = _tag(item, "pubDate")
            try:
                when = time.strftime("%Y-%m-%d", time.strptime(when[5:16], "%d %b %Y"))
            except ValueError:
                when = None
            text = _strip(_tag(item, "description")) or _tag(item, "title")
            out.append({"title": _clip(f"@{m.group(1)}: {text}", 160), "url": f"https://x.com/{m.group(1)}/status/{m.group(2)}",
                        "snippet": _clip(text, 220), "updated": when})
        if out:
            break
    return _relevant(out, q)[:n]


def _x(q: str, n: int, get: Callable = _get) -> list[dict]:
    """X posts on the query. X has no keyless search of its own: a Nitter instance's search (``_nitter``), then the
    web's ``site:x.com`` posts (not profiles) and Claude Code's web search when those are few."""
    notes: list[str] = []
    try:
        rows = _nitter(q, n, get)
    except Exception as exc:  # noqa: BLE001 - the web's X posts next
        rows, notes = [], [f"nitter: {_clip(str(exc), 80)}"]
    if len(rows) >= min(THIN, n):
        return Rows(rows, notes)
    seen = {r["url"] for r in rows}
    web = _site(q, n, get, ("x.com", "twitter.com"), r"/status/\d+")
    rows = [*rows, *(r for r in web if r["url"] not in seen)]
    return Rows(rows[:n], notes + list(getattr(web, "notes", [])))


def _bluesky(q: str, n: int, get: Callable = _get) -> list[dict]:
    """Bluesky posts on the query, from its public search API (keyless). Many ML researchers post there; some
    accounts are bots announcing model uploads, so the posts with replies or reposts come first."""
    d = json.loads(get(f"https://api.bsky.app/xrpc/app.bsky.feed.searchPosts?q={_q(_keywords(q, 4))}&limit={min(max(n * 2, 10), 50)}",
                       timeout=20))
    out = []
    for p in d.get("posts") or []:
        who, rec = (p.get("author") or {}).get("handle") or "", p.get("record") or {}
        rkey = str(p.get("uri") or "").rsplit("/", 1)[-1]
        if not who or not rkey:
            continue
        out.append({"title": _clip(f"@{who}: {rec.get('text') or ''}", 160),
                    "url": f"https://bsky.app/profile/{who}/post/{rkey}", "snippet": _clip(rec.get("text"), 220),
                    "points": p.get("likeCount"), "comments": p.get("replyCount"),
                    "updated": (rec.get("createdAt") or "")[:10] or None,
                    "_talk": (p.get("replyCount") or 0) + (p.get("repostCount") or 0)})
    out = _relevant(out, q)
    out.sort(key=lambda r: -r.pop("_talk"))
    return out[:n]


_ARCTIC = "https://arctic-shift.photon-reddit.com/api"
REDDIT_SUBS = ("MachineLearning", "LocalLLaMA", "learnmachinelearning")
"""The subreddits searched in the archive. Arctic Shift (a free public archive of Reddit, current to the day) searches
titles within one subreddit at a time; Reddit itself refuses logged-out search since 2026, and Claude Code's web
search finds nothing on reddit.com."""
_ARCTIC_GAP, _ARCTIC_COOL = 1.5, 60.0
_arctic_lock = threading.Lock()
_arctic_at = {"last": 0.0, "blocked_until": 0.0}


def _arctic_get(url: str, get: Callable = _get) -> Any:
    """One Arctic Shift call at a time, 1.5 s apart. A 429 (rate limit) skips it for a minute; a 422 is its server
    dropping a slow query (its maintainer: not a limit, ask something lighter), raised for the caller."""
    with _arctic_lock:
        if time.time() < _arctic_at["blocked_until"]:
            raise RuntimeError("Arctic Shift (the Reddit archive) asked to slow down; skipped for a minute")
        time.sleep(max(0.0, _arctic_at["last"] + _ARCTIC_GAP - time.time()))
        try:
            return json.loads(get(url, timeout=30))
        except Exception as exc:
            if re.search(r"\b429\b", str(exc)):
                _arctic_at["blocked_until"] = time.time() + _ARCTIC_COOL
            raise
        finally:
            _arctic_at["last"] = time.time()


def _phrase(q: str) -> str:
    """The query's first two neighbouring words that carry it ("fine-tune a small invoice tagger": "invoice
    tagger"), for a title search that needs every word; else its two key words."""
    toks = re.findall(r"[\w-]+", q)
    keep = [w.lower() not in _STOP and len(w) > 2 for w in toks]
    for a in range(len(toks) - 1):
        if keep[a] and keep[a + 1]:
            return f"{toks[a]} {toks[a + 1]}"
    return _keywords(q, 2)


def _about(text: str, q: str) -> bool:
    """Whether the text has every word of the query's core phrase (``_phrase``: "invoice tagger"), in any form."""
    need = {_stem(w) for w in re.findall(r"[a-z0-9]+", _phrase(q).lower())}
    return need <= {_stem(w) for w in re.findall(r"[a-z0-9]+", (text or "").lower())}


_SLUG = re.compile(r"/r/([^/]+)/comments/([a-z0-9]+)(?:/([^/?#]+))?", re.I)


def _reddit_web(q: str, n: int) -> list[dict]:
    """Reddit posts from the local SearXNG's Yandex, which honours ``site:reddit.com`` (the other engines either
    refuse or ignore it). Yandex gives no title for them, so the post's address names it; its index runs months
    behind."""
    from . import searxng

    base = searxng.address(wait=searxng.WAIT)
    if not base:
        raise RuntimeError(searxng.status())
    found = _searxng(base, f"site:reddit.com {_keywords(q, 5)}", n * 2, engines="yandex")
    out, seen = [], set()
    for r in found:
        m = _SLUG.search(urllib.parse.urlparse(r.get("url") or "").path)
        if not m or m.group(2).lower() in seen:
            continue
        seen.add(m.group(2).lower())
        title = (m.group(3) or "").replace("_", " ").strip() or r.get("title") or ""
        out.append({"title": _clip(f"r/{m.group(1)}: {title}", 160),
                    "url": f"https://www.reddit.com/r/{m.group(1)}/comments/{m.group(2)}/{m.group(3) or ''}",
                    "snippet": r.get("snippet") or "", "thread": f"reddit:{m.group(2).lower()}"})
    return Rows([r for r in out if _about(r["title"], q)][:n], getattr(found, "notes", None))


def _arctic_rows(posts: list[dict], sub: str) -> list[dict]:
    return [{"title": _clip(p.get("title"), 160), "points": p.get("score"),
             "url": f"https://www.reddit.com/r/{p.get('subreddit') or sub}/comments/{p.get('id')}/",
             "snippet": _clip(_strip(p.get("selftext") or ""), 200), "comments": p.get("num_comments"),
             "updated": time.strftime("%Y-%m-%d", time.gmtime(p["created_utc"]))
             if isinstance(p.get("created_utc"), (int, float)) else None,
             "thread": f"reddit:{str(p.get('id')).lower()}"} for p in posts]


def _reddit_archive(q: str, n: int, get: Callable = _get) -> list[dict]:
    """Recent Reddit posts from Arctic Shift over ``REDDIT_SUBS``: its title search over the last six months; when
    that times out (a 422: its server dropped the query, common when it is busy), the subreddit's newest hundred
    posts with the query's core phrase in the title."""
    title = _phrase(q)
    rows, errors = [], []
    fields = "&fields=id,title,subreddit,score,num_comments,created_utc,selftext"
    after = time.strftime("%Y-%m-%d", time.gmtime(time.time() - 180 * 86400))
    for sub in REDDIT_SUBS if title else ():
        try:
            d = _arctic_get(f"{_ARCTIC}/posts/search?subreddit={sub}&title={_q(title)}&after={after}&limit={n}{fields}", get)
            rows += _arctic_rows((d or {}).get("data") or [], sub)
            continue
        except Exception as exc:  # noqa: BLE001 - the newest posts, filtered here
            if not re.search(r"\b422\b", str(exc)):
                errors.append(f"r/{sub}: {_clip(str(exc), 80)}")
                continue
        try:
            d = _arctic_get(f"{_ARCTIC}/posts/search?subreddit={sub}&limit=100{fields}", get)
        except Exception as exc:  # noqa: BLE001 - the other subreddits, then the web
            errors.append(f"r/{sub}: {_clip(str(exc), 80)}")
            continue
        rows += _arctic_rows([p for p in (d or {}).get("data") or [] if _about(p.get("title"), q)], sub)
    rows.sort(key=lambda r: -((r.get("points") or 0) + 2 * (r.get("comments") or 0)))
    return Rows(rows[:n], errors)


def _reddit(q: str, n: int, get: Callable = _get) -> list[dict]:
    """Reddit posts on the query: the archive's recent posts (``_reddit_archive``, most upvoted first) and Yandex's
    reddit threads (``_reddit_web``), both asked at once; Claude Code's web search for reddit.com when both find
    nothing."""
    notes: list[str] = []

    def ask(name: str, f: Callable[[], list[dict]]) -> list[dict]:
        try:
            got = f()
        except Exception as exc:  # noqa: BLE001
            notes.append(f"{name}: {_clip(str(exc), 80)}")
            return []
        notes.extend(f"{name}: {x}" for x in getattr(got, "notes", None) or [])
        return list(got)

    with ThreadPoolExecutor(max_workers=2) as pool:
        archive, web = pool.map(lambda a: ask(*a), [("arctic shift", lambda: _reddit_archive(q, n, get)),
                                                     ("yandex", lambda: _reddit_web(q, n))])
    rows, seen = [], set()
    for r in archive + web:
        if r.get("thread") not in seen:
            seen.add(r.get("thread"))
            rows.append(r)
    if not rows:
        rows = ask("claude code web search", lambda: _on(_claude_web(q, n * 2, ("reddit.com",)), n, "reddit.com",
                                                          path=r"/comments/"))
    if not rows and notes:
        raise RuntimeError("; ".join(notes))
    return Rows(rows[:n], notes)


def _blogs(q: str, n: int, get: Callable = _get) -> list[dict]:
    """Blog posts and newsletters on Substack, where many ML practitioners write (its platform-wide search, keyless),
    the newest first among the matches."""
    d = json.loads(get(f"https://substack.com/api/v1/post/search?query={_q(_keywords(q, 4))}"
                       "&includePlatformResults=true&page=0", timeout=20))
    out = []
    for p in (d.get("results") or [])[: n * 2]:
        if not _real(p.get("canonical_url")):
            continue
        by = ", ".join(b.get("name") for b in p.get("publishedBylines") or [] if isinstance(b, dict) and b.get("name"))
        out.append({"title": _clip(p.get("title"), 160), "url": p["canonical_url"],
                    "snippet": _clip(" · ".join(x for x in (by, p.get("subtitle") or p.get("description")) if x), 220),
                    "points": p.get("reaction_count"), "updated": (p.get("post_date") or "")[:10] or None})
    return sorted(out, key=lambda r: r.get("updated") or "", reverse=True)[:n]



FETCH: dict[str, Callable[[str, int], list[dict]]] = {
    "arxiv": _arxiv, "hf": _hf, "openalex": _openalex, "openreview": _openreview, "s2": _s2,
    "github": _github, "models": _models, "hn": _hn, "web": _web, "x": _x, "reddit": _reddit, "blogs": _blogs,
    "bluesky": _bluesky}


# ---------------------------------------------------------------- read a page a search found

_REDDIT = re.compile(r"^https?://(?:www\.|old\.|new\.)?reddit\.com/r/[^/]+/comments/([a-z0-9]+)", re.I)
_TWEET = re.compile(r"^https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/([^/]+)/status/(\d+)", re.I)


def _reddit_thread(post: str, get: Callable = _json) -> str:
    """Reddit refuses logged-out readers; Arctic Shift, a free public archive of Reddit, serves the post and its
    comments. The comments are listed by score, so what the thread agreed on comes first."""
    base = "https://arctic-shift.photon-reddit.com/api"
    p = ((get(f"{base}/posts/ids?ids={post}") or {}).get("data") or [{}])[0]
    try:
        cs = (get(f"{base}/comments/search?link_id={post}&limit=100&fields=body,score,author") or {}).get("data") or []
    except Exception:  # noqa: BLE001 - the post alone still reads
        cs = []
    cs = sorted((c for c in cs if (c.get("body") or "") not in ("[deleted]", "[removed]")),
                key=lambda c: -(c.get("score") or 0))
    head = f"r/{p.get('subreddit')} · {p.get('score')} points · {p.get('num_comments')} comments\n{p.get('title')}\n\n"
    return head + (p.get("selftext") or "") + "\n\nTop comments:\n" + "\n".join(
        f"[{c.get('score')}] {' '.join((c.get('body') or '').split())}" for c in cs)


def _tweet(user: str, status: str, get: Callable = _json) -> str:
    """X refuses logged-out readers; FxTwitter, a free public embed service, serves a post as JSON: its whole thread
    and top replies (``/2/conversation``), else the post alone; X's own embed service when FxTwitter is down."""
    try:
        c = get(f"https://api.fxtwitter.com/2/conversation/{status}") or {}
    except Exception:  # noqa: BLE001 - the post alone still reads
        c = {}
    if (s := c.get("status")) and s.get("text"):
        who = (s.get("author") or {}).get("screen_name") or user
        thread = [x.get("text") or "" for x in c.get("thread") or [] if x.get("id") != s.get("id")]
        replies = sorted(c.get("replies") or [], key=lambda r: -(r.get("likes") or 0))[:15]
        return (f"@{who} · {s.get('created_at')} · {s.get('likes')} likes\n{s.get('text')}"
                + ("\n\nThread:\n" + "\n\n".join(thread) if thread else "")
                + ("\n\nTop replies:\n" + "\n".join(
                    f"[{r.get('likes')}] @{(r.get('author') or {}).get('screen_name')}: {' '.join((r.get('text') or '').split())}"
                    for r in replies) if replies else ""))
    try:
        t = (get(f"https://api.fxtwitter.com/{user}/status/{status}") or {}).get("tweet") or {}
    except Exception:  # noqa: BLE001 - X's own embed service next
        t = {}
    if not t:
        e = get(f"https://cdn.syndication.twimg.com/tweet-result?id={status}&token=a") or {}
        if not e.get("text"):
            raise RuntimeError("the post is gone or private")
        t = {"text": e.get("text"), "created_at": e.get("created_at"), "likes": e.get("favorite_count"),
             "author": {"screen_name": (e.get("user") or {}).get("screen_name")},
             "quote": {"text": (e.get("quoted_tweet") or {}).get("text")}}
    quote = (t.get("quote") or {}).get("text")
    return (f"@{(t.get('author') or {}).get('screen_name') or user} · {t.get('created_at')} · {t.get('likes')} likes\n"
            f"{t.get('text') or ''}" + (f"\n\nQuoting: {quote}" if quote else ""))


def _jina(url: str, get: Callable = _get) -> str:
    """Jina Reader: a free reader that loads a page the way a browser does and returns it as text. Used when a site
    refuses a plain request, or serves a PDF."""
    return get(f"https://r.jina.ai/{url}", timeout=40).decode("utf-8", errors="replace")


_SECRET_NAME = re.compile(r"(?:^|[^a-z])(?:[a-z]*key|code|sig|sign|pw|pwd|pass|auth|oauth|jwt|sid|otp|share|invite|hash|hmac|"
                          r"ticket|magic|bearer|creds?)(?:$|[^a-z])"
                          r"|token|secret|signature|passw|credential|session|policy", re.I)
_UUID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", re.I)
_PUBLIC_HOSTS = ("arxiv.org", "openreview.net", "neurips.cc", "nips.cc", "iclr.cc", "semanticscholar.org", "sciencedirect.com",
                 "cdn.openai.com", "www-cdn.anthropic.com", "assets.anthropic.com")
"""Paper and report hosts: their public links hold a long hash."""
_SHARE_HOSTS = ("hooks.slack.com", "dropbox.com", "overleaf.com", "we.tl", "share.icloud.com")
"""Hosts where whoever has the link has the page, however short it is."""


def _random(run: str) -> bool:
    """Letters and digits mixed as in a key, not words and numbers joined up (``Segment_Anything_CVPR_2023_paper``)."""
    odd = [w for w in re.split(r"[-_]", run) if not re.fullmatch(r"[A-Z]?[a-z]+|[A-Z]+|\d+", w)]
    return bool(re.search(r"\d", run)) and sum(map(len, odd)) >= 16


def _may_be_private(url: str) -> bool:
    """Whether a link may itself be the key to its page: a password in it, a parameter named for a secret, or a long
    random-looking part (a signed download, a share link). When in doubt it is: such a link goes to nobody but its
    own site."""
    from opentrain.data.traces.scrub import scrub

    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()

    def among(hosts: tuple[str, ...]) -> bool:
        return any(host == h or host.endswith("." + h) for h in hosts)

    if "@" in parts.netloc or among(_SHARE_HOSTS) or len(url) > 2000:
        return True
    path, query = parts.path, parts.query
    for _ in range(3):  # a link inside a link is encoded again
        path, query = urllib.parse.unquote(path), urllib.parse.unquote(query)
    rest = f"{path}?{query}"
    names = (re.sub(r"(?<=[a-z])(?=[A-Z])", "_", n) for n in re.findall(r"([^?&;=/]+)=", rest))
    if scrub(rest) != rest or any(map(_SECRET_NAME.search, names)):
        return True
    return not among(_PUBLIC_HOSTS) and (
        bool(_UUID.search(rest)) or any(map(_random, re.findall(r"[A-Za-z0-9_+~-]{16,}", rest))))


class _NotSent(RuntimeError):
    """The link was not handed to an outside reader."""


_GITHUB = re.compile(r"^https?://(?:www\.)?github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?"
                     r"(?:/(blob|tree|releases/tag)/([^/?#]+)(?:/([^?#]*))?)?/?(?:[?#].*)?$")


def _github_page(url: str, get: Callable = _get, get_json: Callable = _json) -> tuple[str, str] | None:
    """A GitHub repo page through GitHub's own API and raw files, at the version the link names: a file
    (``blob/<ref>/<path>``) as its raw text, a folder (``tree/<ref>/<path>``) as its listing, a release
    (``releases/tag/<tag>``) as its notes, a repo as its README. The rendered page loads these by script, so a
    plain read of it comes back nearly empty. None for any other GitHub link."""
    m = _GITHUB.match(url)
    if not m:
        return None
    owner, repo, what, ref, path = m.groups()
    api = f"https://api.github.com/repos/{owner}/{repo}"
    if what == "blob" and path:
        return get(f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{path}", timeout=20).decode(
            "utf-8", errors="replace"), "github-raw"
    if what == "tree":
        items = get_json(f"{api}/contents/{urllib.parse.quote(path or '')}?ref={urllib.parse.quote(ref)}")
        rows = [f"{i.get('type', '')[:3]}  {i.get('path')}" for i in items if isinstance(i, dict)] \
            if isinstance(items, list) else []
        return f"{owner}/{repo} at {ref}: {path or '/'}\n" + "\n".join(rows[:400]), "github-api"
    if what == "releases/tag":
        rel = get_json(f"{api}/releases/tags/{urllib.parse.quote(ref)}")
        return f"{rel.get('name') or ref} ({(rel.get('published_at') or '')[:10]})\n\n{rel.get('body') or ''}", \
            "github-api"
    if what is None:
        readme = get(f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/README.md", timeout=20)
        return readme.decode("utf-8", errors="replace"), "github-raw"
    return None


_HF_REPO = re.compile(r"^https?://(?:www\.)?huggingface\.co/(datasets/)?([\w.-]+)/([\w.-]+)/?(?:[?#].*)?$")
_HF_NOT_ORG = {"papers", "spaces", "docs", "blog", "models", "datasets", "collections", "organizations", "api",
               "learn", "settings", "join", "login", "pricing", "tasks", "posts", "chat", "new", "enterprise"}


def _hf_card(dataset: bool, rid: str, get: Callable = _get, get_json: Callable = _json) -> tuple[str, str]:
    """A Hugging Face model or dataset card as its author wrote it: the repo's raw README.md. The rendered page
    carries the config and chat template in ``data-props`` attributes, which fill a reading window before any of the
    card's prose. Without a README, the Hub's card metadata (``cardData``) says what there is."""
    kind = "datasets/" if dataset else ""
    try:
        text = get(f"https://huggingface.co/{kind}{rid}/raw/main/README.md", timeout=20).decode("utf-8", "replace")
        if text.strip() and not text.lstrip().lower().startswith(("<!doctype", "<html")):
            return text, "hf-raw-card"
    except Exception:  # noqa: BLE001 - no README (or gated): the Hub's metadata next
        pass
    info = get_json(f"https://huggingface.co/api/{'datasets' if dataset else 'models'}/{rid}") or {}
    card = info.get("cardData") or {}
    facts = {"pipeline": info.get("pipeline_tag"), "library": info.get("library_name"),
             "downloads": info.get("downloads"), "likes": info.get("likes"), "gated": info.get("gated"),
             "tags": ", ".join(t for t in info.get("tags") or [] if ":" not in t)[:400] or None}
    lines = [f"{k}: {v if isinstance(v, str) else json.dumps(v, default=str)}"
             for k, v in {**card, **facts}.items() if v not in (None, "", [], {})]
    if not lines:
        raise RuntimeError("the repo has no card and the Hub listed nothing about it")
    return f"{rid}: no README card could be read; what the Hub lists about it:\n" + "\n".join(lines), "hf-card-data"


THIN = 300
"""Fewer letters (some 60 words) than this in a page read directly, and its content did not come through (a bot
check, a shell its script fills): Jina Reader reads it instead."""


def _get_local(url: str) -> str:
    """A page on this machine or network, over http or https, as text."""
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=20) as r:  # noqa: S310
        text = r.read(MAX_BYTES).decode("utf-8", errors="replace")
        return page_text(text) if "html" in (r.headers.get("Content-Type") or "") else text


def read_page(url: str, get: Callable = _get, get_json: Callable = _json, local: bool = False) -> tuple[str, str]:
    """A page as plain text, and how it was read. Reddit threads through Arctic Shift, X posts through FxTwitter,
    Hugging Face model and dataset pages as their raw card, everything else directly (the page's main content,
    parsed before any clipping), then through Jina Reader when the site refuses, the page is a PDF, or too little of
    its text came through (``THIN``); a thin page Jina Reader cannot read either comes back as read, with a note
    saying so (and naming the bot check, when it is one: read as ``bot-check``, so it never counts as opened). ``unusable`` says whether the text is worth reading.
    ``local`` (``webfetch``): an address on this machine or network is read too, and no page goes through Jina Reader.
    A link that may be private (``_may_be_private``) never does."""
    def outside() -> str:
        if _may_be_private(url):
            raise _NotSent("the link may hold a key, so it was not sent to an outside reader")
        if local:
            raise _NotSent("webfetch uses no outside reader; `research page` does")
        return _jina(url, get)

    if _on_this_network(url):
        if not local:
            raise RuntimeError("it is on this machine or its network, not a public page")
        return _get_local(url), "local"
    if m := _REDDIT.match(url):
        return _reddit_thread(m.group(1), get_json), "arctic-shift"
    if m := _TWEET.match(url):
        return _tweet(m.group(1), m.group(2), get_json), "fxtwitter"
    if (m := _HF_REPO.match(url)) and (m.group(1) or m.group(2).lower() not in _HF_NOT_ORG):
        try:
            return _hf_card(bool(m.group(1)), f"{m.group(2)}/{m.group(3)}", get, get_json)
        except Exception:  # noqa: BLE001 - the page itself next
            pass
    thin, via = "", "direct"  # the page's text, when too little of it came through
    try:
        if (gh := _github_page(url, get, get_json)) and gh[0].strip():
            return gh
    except Exception:  # noqa: BLE001 - the page itself next
        pass
    try:
        raw = get(url, timeout=20)
        if raw[:5] == b"%PDF-":
            raise RuntimeError("a PDF")
        text = raw.decode("utf-8", errors="replace")
        if "<" in text[:500]:
            body = page_text(text)
            if (why := unusable(body)) or sum(map(str.isalpha, body)) < THIN:
                thin, said = body, challenge(text)
                via = "bot-check" if said else via
                raise RuntimeError(f"the page looked like a bot check (the site showed {said})" if said
                                   else why or "too little of the page's text came through")
            text = body
        if unusable(text):  # a page that loads its content by script: a reader that runs it may get the text
            try:
                better = outside()
                if not unusable(better):
                    return better, "jina-reader"
            except Exception:  # noqa: BLE001 - keep what came back
                pass
        return text, "direct"
    except Exception as first:  # noqa: BLE001
        try:
            return outside(), "jina-reader"
        except _NotSent as exc:
            if thin:
                return f"[Read directly: {first}; {exc}.]\n\n{thin}", via
            raise RuntimeError(f"{_clip(str(first), 80)}; {exc}") from None
        except Exception as exc:  # noqa: BLE001
            if thin:
                return f"[Read directly: {first} and Jina Reader failed ({_clip(str(exc), 80)}).]\n\n{thin}", via
            raise RuntimeError(f"{_clip(str(first), 80)}; Jina Reader: {_clip(str(exc), 80)}") from None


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


def _oa_id(url: str) -> str:
    return (url or "").rsplit("/", 1)[-1]


def foundations(papers: list[dict], n: int = 5, at_least: int = 3, get: Callable = _json) -> list[dict]:
    """The papers the search's results build on: what most of the top results cite. A search by words or meaning
    returns many follow-ups of a method and often not the method's own paper (ten DPO variants, not DPO); the
    follow-ups all cite it, so counting their references finds it. Cited by ``at_least`` of the top results."""
    aids = [p["arxiv"] for p in papers if p.get("arxiv")][:15]
    if len(aids) < at_least:
        return []
    dois = "|".join(f"10.48550/arxiv.{a}" for a in aids)
    d = get(_oa(f"https://api.openalex.org/works?filter=doi:{_q(dois)}&per-page=25&select=id,referenced_works"))
    have = {_oa_id(w.get("id")) for w in d.get("results") or []}
    counts: dict[str, int] = {}
    for w in d.get("results") or []:
        for ref in dict.fromkeys(w.get("referenced_works") or []):  # in order: ties rank the same every run
            counts[_oa_id(ref)] = counts.get(_oa_id(ref), 0) + 1
    top = sorted((k for k, c in counts.items() if c >= at_least and k not in have), key=lambda k: -counts[k])[:n]
    if not top:
        return []
    fields = "id,title,publication_year,cited_by_count,doi,ids,abstract_inverted_index"
    t = get(_oa(f"https://api.openalex.org/works?filter=openalex:{'|'.join(top)}&per-page={len(top)}&select={fields}"))
    by = {_oa_id(w.get("id")): w for w in t.get("results") or []}
    out = []
    for k in top:
        w = by.get(k)
        if not w:
            continue
        inv = w.get("abstract_inverted_index") or {}
        words = sorted((i, wd) for wd, idx in inv.items() for i in idx)
        aid = _arxiv_from(w.get("ids") or {}, w.get("doi"))
        out.append({"id": f"arxiv:{aid}" if aid else (w.get("doi") or w.get("title")), "arxiv": aid,
                    "title": _clip(w.get("title"), 200), "year": w.get("publication_year"),
                    "citations": w.get("cited_by_count"), "cited_by_results": counts[k],
                    "tldr": _tldr(" ".join(wd for _, wd in words)),
                    "url": f"https://arxiv.org/abs/{aid}" if aid else (w.get("doi") or "")})
    return out


def _thread(row: dict) -> str:
    """What discussion or page a lead is: an HN story for each of its comments, a Reddit post for each permalink,
    else the link itself."""
    if row.get("thread"):
        return str(row["thread"])
    return link_key(row.get("url") or "")


def _interleave(lists: list[list[dict]]) -> list[dict]:
    """The first of every list, then the second of every list, and so on."""
    return [x for group in itertools.zip_longest(*lists) for x in group if x is not None]


def _lead_line(row: dict) -> str:
    """A lead in one line: what it is, its stars, likes or points, when it changed, and its link. A title its link
    already says (a repo's or model's name) gives way to what the source says about it."""
    title, url = row.get("title") or "", row.get("url") or ""
    what = row.get("snippet") if title and title in url and row.get("snippet") else title
    facts = [f"{row[k]} {k}" for k in ("stars", "likes", "points") if row.get(k)]
    return " ".join(x for x in (_clip(" ".join(str(what).split()), 140),
                                f"({', '.join([*facts, *([row['updated']] if row.get('updated') else [])])})"
                                if facts or row.get("updated") else "", url) if x)


def _practice(buckets: dict[tuple[str, int], list[dict]], srcs: list[str], cap: int
              ) -> tuple[list[dict], dict[str, list[str]], int]:
    """Practice leads that stay diverse: each source's rows interleaved across the queries, then the sources
    interleaved, one row per thread or link (``more_in_thread`` counts the rest). Returns the first ``cap`` rows,
    every other lead as one line under its source (``_lead_line``), and how many rows repeated a lead: which leads
    matter is the reader's call, so none is left out."""
    per_source = [_interleave([b for (s, _), b in sorted(buckets.items(), key=lambda kv: kv[0][1]) if s == src])
                  for src in srcs]
    kept, more, by_thread, repeats = [], {}, {}, 0
    for row in _interleave([x for x in per_source if x]):
        t = _thread(row)
        if t in by_thread:
            by_thread[t]["more_in_thread"] = by_thread[t].get("more_in_thread", 0) + 1
            repeats += 1
            continue
        if len(kept) >= cap:
            more.setdefault(row["source"], []).append(_lead_line(row))
            by_thread[t] = {}
            continue
        row = {k: v for k, v in row.items() if k != "thread"}
        by_thread[t] = row
        kept.append(row)
    return kept, more, repeats


def _status(s: str, outcomes: list[list[dict] | Exception], kept: list[dict], more: int = 0) -> dict[str, Any]:
    """One source over every query: ``ok`` (rows came back, even if some queries failed), ``empty`` (it answered,
    with nothing), ``challenge`` (a bot check stood in the way) or ``failed`` (with the reason); how many rows it
    returned and how many made the result (``more`` of them as one line); how many kept rows had their text clipped."""
    rows = [o for o in outcomes if not isinstance(o, Exception)]
    fails = [o for o in outcomes if isinstance(o, Exception)]
    n = sum(len(o) for o in rows)
    status = "ok" if n else "empty" if not fails else "challenge" if any(isinstance(f, Challenge) for f in fails) \
        else "failed"
    out: dict[str, Any] = {"status": status, "returned": n, "kept": len(kept) + more}
    if fails:
        msg = str(fails[0])
        out["reason"] = ("rate-limited (set S2_API_KEY to lift it)" if s == "s2" and "429" in msg
                         else _clip(msg, 120))
        out["failed_queries"] = len(fails)
    if clipped := sum(1 for r in kept if str(r.get("tldr") or r.get("snippet") or "").endswith("…")):
        out["clipped"] = clipped
    if notes := sorted({x for o in rows for x in getattr(o, "notes", [])}):
        out["notes"] = [_clip(x, 120) for x in notes]
    return out


MAX_QUERIES = 4
"""Queries one search runs (each fans out to every source); the rest are dropped and named (``queries_dropped``)."""


def search(queries: list[str], sources: list[str] | None = None, limit: int = 10, since: int | None = None,
           fetch: dict[str, Callable] | None = None, chase: Callable | None = None) -> dict[str, Any]:
    """Every query on every source at once; papers merged and ranked, then the papers most of them cite
    (``foundations``); practice as diverse leads, the first ``limit`` in full and the rest in one line each
    (``_practice``, ``more_leads``). ``providers``: each source's status and counts; ``unavailable`` (each source that
    failed a query, and why) and ``queries_dropped`` (past ``MAX_QUERIES``) say what is missing."""
    if chase is None and fetch is None:
        chase = foundations
    fetch = fetch or FETCH
    srcs = [s for s in (sources or DEFAULT) if s in fetch]
    per = max(5, min(12, limit))
    queries, over = list(queries[:MAX_QUERIES]), list(queries[MAX_QUERIES:])
    jobs = [(s, qi, q) for qi, q in enumerate(queries) for s in srcs]
    found: dict[str, list[dict]] = {}
    buckets: dict[tuple[str, int], list[dict]] = {}
    outcomes: dict[str, list[list[dict] | Exception]] = {s: [] for s in srcs}
    errors: dict[str, str] = {}

    def one(job: tuple[str, int, str]) -> list[dict] | Exception:
        s, _, q = job
        try:
            return fetch[s](q, per)
        except Exception as exc:  # noqa: BLE001 - one source down never stops the search
            return exc

    with ThreadPoolExecutor(max_workers=8) as pool:
        for (s, qi, _), r in zip(jobs, pool.map(one, jobs)):
            outcomes[s].append(r)
            if isinstance(r, Exception):
                msg = str(r)
                errors[s] = "rate-limited (set S2_API_KEY to lift it)" if s == "s2" and "429" in msg else _clip(msg, 120)
            elif s in PAPERS:
                found.setdefault(s, []).extend(r)
            else:
                buckets[(s, qi)] = [{**x, "source": s} for x in r]
    merged = _merge_papers(found, since)
    papers = merged[:limit]
    base: list[dict] = []
    if chase and merged:
        try:
            listed = {p.get("arxiv") for p in papers}
            base = [f for f in chase(merged) if f.get("arxiv") not in listed or not f.get("arxiv")]
        except Exception as exc:  # noqa: BLE001 - the search stands without its foundations
            errors["foundations"] = _clip(str(exc), 120)
    practice, more, repeats = _practice(buckets, srcs, max(6, limit))
    providers = {s: _status(s, outcomes[s], [p for p in papers if s in p["sources"]] if s in PAPERS
                            else [x for x in practice if x["source"] == s], len(more.get(s) or [])) for s in srcs}
    return {"papers": papers, "foundations": base or None, "practice": practice,
            "more_leads": more or None, "practice_repeats": repeats or None, "providers": providers, "unavailable": errors or None,
            **({"queries_dropped": {"count": len(over), "queries": over}} if over else {})}


# ---------------------------------------------------------------- read: outline first, then sections

_HEAD = re.compile(r'<h([2-4])[^>]*class="ltx_title[^"]*"[^>]*>(.*?)</h\1>', re.S)


def _math(m: re.Match) -> str:
    """A formula as its LaTeX (``alttext``: "1\\times 10^{-6}"), so a setting typeset as math is not lost."""
    alt = re.search(r'\balttext="([^"]*)"', m.group(1))
    return f" {alt.group(1)} " if alt else " "


def _row(m: re.Match) -> str:
    """A table row on its own line, its cells apart ("7B | 42.1 | 38.0"), so a number keeps its row's label."""
    cells = [re.sub(r"\s+", " ", _strip(c)).strip()
             for c in re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", m.group(0), re.S)]
    if "ltx_eqn" in m.group(0)[:200]:  # an equation LaTeXML lays out as a row: the formula and its number
        text = " ".join(c for c in cells if c)
    else:
        text = " | ".join(cells)
    return f"\n{html.escape(text, quote=False)}\n"


def _sections(page: str) -> list[tuple[str, str]]:
    """(heading, text) per section; a section's text includes its subsections. Paragraphs and table rows keep their
    own lines; formulas are kept as their LaTeX."""
    page = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", page, flags=re.S)
    page = re.sub(r"<math\b([^>]*)>.*?</math>", _math, page, flags=re.S)
    page = re.sub(r"<tr\b[^>]*>.*?</tr>", _row, page, flags=re.S)
    marks = list(_HEAD.finditer(page))
    out = []
    for i, m in enumerate(marks):
        level = int(m.group(1))
        end = next((n.start() for n in marks[i + 1:] if int(n.group(1)) <= level), len(page))
        body = page[m.end(): end]
        lines = _strip(re.sub(r"</(p|div|li|figcaption)>", "\n", body)).split("\n")
        text = "\n".join(t for t in (re.sub(r"[^\S\n]+", " ", x).strip() for x in lines) if t)
        out.append((_clip(_strip(m.group(2)), 120), text))
    return out


def read(paper: str, sections: list[str] | None = None, max_chars: int = 5000,
         get: Callable = _get, get_json: Callable = _json, offset: int = 0) -> dict[str, Any]:
    """A paper's outline and abstract (cheap), or only the sections asked for. arXiv ids and URLs, Hugging
    Face paper URLs, and OpenReview forums (which also give the reviewers' ratings and weaknesses). A section
    longer than ``max_chars`` is read in parts: each part says ``next_offset``, and ``offset`` reads on from
    there, so a results table late in a long section is reachable."""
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
    picked, unread, budget = [], [], max_chars * 3
    for h, t in secs:
        if not any(w in h.lower() for w in want):
            continue
        if budget <= 0:
            unread.append(h)
            continue
        start = max(0, min(int(offset or 0), len(t)))
        end = start + min(max_chars, budget)
        text = t[start:end]
        picked.append({"section": h, "text": text, "offset": start, "length": len(t),
                       "clipped": len(t) > end, **({"next_offset": end} if len(t) > end else {})})
        budget -= len(text)  # what it returned: short sections leave room for more
    if not picked:  # none of the names matched a heading: the abstract and the outline to ask again from
        return {"arxiv": aid, "title": title, "sections": None, "abstract": _clip(abstract, 2000), "code": code or None,
                "outline": [h for h, t in secs if t][:40],
                "next": "none of those names is a heading here: ask again with headings from outline"
                        + (", or page_read its code" if code else "")}
    return {"arxiv": aid, "title": title, "sections": picked, "code": code or None,
            **({"unread": unread} if unread else {})}


def _forum(forum: str, main: dict[str, Any], notes: list[dict]) -> dict[str, Any]:
    """A forum read: the paper, its decision, the reviewers' ratings and their main weaknesses."""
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
    val = lambda k: (c.get(k) or {}).get("value") if isinstance(c.get(k), dict) else c.get(k)  # noqa: E731
    return {"openreview": forum, "title": val("title"), "venue": val("venue"), "decision": decision,
            "abstract": _clip(val("abstract"), 2000), "ratings": ratings or None,
            "weaknesses": weak[:4] or None, "pdf": f"https://openreview.net/pdf?id={forum}"}


_ACRONYM = re.compile(r"\b[A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9-]*\b")


def _forum_by_search(forum: str, paper: dict[str, str], get_json: Callable) -> list[dict]:
    """The forum's reviews and comments through OpenReview's search, which still answers when reading the forum
    asks for a browser check: replies matching the title, its key words and the paper's own acronyms, kept when
    they are in this forum."""
    title = paper.get("title") or ""
    names = [w for w in dict.fromkeys(_ACRONYM.findall(f"{title} {paper.get('abstract') or ''}"))
             if 3 <= len(w) <= 12][:3]  # ADPO, LoRA, GRPO: what reviewers call the method
    terms = list(dict.fromkeys([title, _keywords(title, 3), *names]))
    found: dict[str, dict] = {}
    for term in [t for t in terms if t][:5]:
        try:
            d = get_json(f"https://api2.openreview.net/notes/search?term={_q(term)}&source=reply&limit=100")
        except Exception:  # noqa: BLE001 - the other terms still search
            continue
        for note in d.get("notes") or []:
            if note.get("forum") == forum and note.get("id"):
                found[note["id"]] = note
    return list(found.values())


def _read_openreview(forum: str, get_json: Callable = _json) -> dict[str, Any]:
    try:
        d = get_json(f"https://api2.openreview.net/notes?forum={_q(forum)}&limit=100")
    except Exception:  # noqa: BLE001 - OpenReview puts direct reads behind a browser check
        paper = _OR_PAPERS.get(forum)
        if not paper:
            return {"openreview": forum, "note": "OpenReview asked for a browser check, so the forum could not be "
                    "read directly. Search for the paper (research_search, sources openreview) and read it again: "
                    "its reviews are then found through OpenReview's search. An arXiv version, if any, reads "
                    "section by section."}
        notes = _forum_by_search(forum, paper, get_json)
        out = _forum(forum, {"content": paper}, notes)
        out["note"] = (f"OpenReview asked for a browser check, so its search found these {len(notes)} reviews and "
                       "comments instead: some may be missing. An arXiv version, if any, reads section by section."
                       if notes else "OpenReview asked for a browser check and its search found no reviews of this "
                       "paper: it may have none yet.")
        return out
    notes = d.get("notes") or []
    return _forum(forum, next((n for n in notes if n.get("id") == forum), notes[0] if notes else {}), notes)


# ------------------------------------------------------------------ what a design actually saw

_URL = re.compile(r"https?://[^\s\"'<>)\]\\]+")
_ARXIV_FIELD = re.compile(r'"arxiv":\s*"(\d{4}\.\d{4,5})')


_TRACKING = re.compile(r"(?i)^(utm_\w+|fbclid|gclid|ref|ref_src|share|si|igsh)$")


def link_key(url: str) -> str:
    """One key per thing a link points at: every arXiv form of a paper (abs, pdf, html, Hugging Face Papers) is the
    paper, as is every form of an OpenReview one, and every form of a Reddit thread or X post is that post; otherwise the host, path and query (``item?id=1`` is
    not ``item?id=2``), without scheme, www, fragment, trailing slash or what only says where a click came from."""
    if aid := _arxiv_id(url):
        return f"arxiv:{aid}"
    if m := _REDDIT.match(url.strip()):
        return f"reddit:{m.group(1).lower()}"
    if m := _TWEET.match(url.strip()):
        return f"x:{m.group(2)}"
    p = urllib.parse.urlparse(url.strip())
    host = (p.netloc or "").lower().removeprefix("www.")
    if host == "openreview.net" and (paper := urllib.parse.parse_qs(p.query).get("id")):
        return f"openreview:{paper[0]}"
    # GitHub and Hugging Face name a page by its path alone; their query picks a tab or a sort
    query = "" if host in ("github.com", "huggingface.co") else urllib.parse.urlencode(sorted(
        (k, v) for k, v in urllib.parse.parse_qsl(p.query, keep_blank_values=True) if not _TRACKING.match(k)))
    return f"{host}{p.path.rstrip('/')}{'?' + query if query else ''}".lower()


def links_in(out: Any, args: dict[str, Any] | None = None) -> set[str]:
    """Every link a read returned or opened: URLs, arXiv ids, and the dataset pages of Hugging Face and Kaggle rows."""
    text = json.dumps(out, default=str)
    keys = {link_key(u) for u in _URL.findall(text)} | {f"arxiv:{a}" for a in _ARXIV_FIELD.findall(text)}

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            src, rid = x.get("source"), x.get("id")
            if isinstance(rid, str) and src in ("hf", "huggingface"):
                keys.add(link_key(f"https://huggingface.co/datasets/{rid}"))
            elif isinstance(rid, str) and src == "kaggle":
                keys.add(link_key(f"https://www.kaggle.com/datasets/{rid}"))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(out)
    a = args or {}
    for k in ("url", "paper"):
        if isinstance(a.get(k), str) and a[k].startswith("http"):
            keys.add(link_key(a[k]))
    if isinstance(a.get("paper"), str) and (aid := _arxiv_id(a["paper"])):
        keys.add(f"arxiv:{aid}")
    if isinstance(a.get("paper"), str) and a["paper"].startswith("openreview:"):
        keys.add(a["paper"])
    if isinstance(a.get("hf"), str):
        keys.add(link_key(f"https://huggingface.co/datasets/{a['hf']}"))
    if isinstance(a.get("kaggle"), str):
        keys.add(link_key(f"https://www.kaggle.com/datasets/{a['kaggle']}"))
    return keys


# ------------------------------------------------------------------ the session's reads


@dataclass
class Budget:
    """What one recipe-agent session read, kept on the session (``metadata.research_budget``) so it holds whichever
    engine runs the subagent. No limit: research goes on until new searches stop turning up new sources (a cap of
    30 reads and 180,000 characters stopped designs mid-research until 2026-12-17). The same read twice is
    refused: the first result is already in the agent's context."""

    calls: int = 0
    chars: int = 0
    seen: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, meta: dict[str, Any] | None) -> Budget:
        d = (meta or {}).get("research_budget") or {}
        return cls(calls=int(d.get("calls") or 0), chars=int(d.get("chars") or 0), seen=list(d.get("seen") or []))

    def dump(self) -> dict[str, Any]:
        return {"calls": self.calls, "chars": self.chars, "seen": self.seen[-500:]}

    @staticmethod
    def key(tool: str, args: dict[str, Any]) -> str:
        norm = json.dumps({k: v for k, v in sorted(args.items()) if v not in (None, "", [])}, sort_keys=True,
                          default=str).lower()
        return hashlib.sha1(f"{tool}:{norm}".encode()).hexdigest()[:16]

    def refuse(self, tool: str, args: dict[str, Any]) -> str | None:
        """Why this read may not run (it ran already), or None."""
        if self.key(tool, args) in self.seen:
            return "You already read exactly this; its result is above. Use it, or read something else."
        return None

    def charge(self, tool: str, args: dict[str, Any], chars: int) -> str:
        """Count a read."""
        self.calls += 1
        self.chars += max(0, int(chars))
        self.seen.append(self.key(tool, args))
        return ""

    def refund(self, tool: str, args: dict[str, Any]) -> Budget:
        """Hand back a read that failed: it may be tried again."""
        key = self.key(tool, args)
        if key in self.seen:
            self.seen.reverse()
            self.seen.remove(key)
            self.seen.reverse()
            self.calls = max(0, self.calls - 1)
        return self

    def note(self) -> str:
        """Nothing: reads are not limited."""
        return ""
