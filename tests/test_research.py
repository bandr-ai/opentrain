"""Research: many sources merged into a few ranked rows, papers read outline-first, a flat score points to it."""

from __future__ import annotations

import pytest

from opentrain.recipes import research as R


def _src(rows):
    return lambda q, n: rows


def test_a_paper_found_by_several_sources_is_one_row_ranked_above_a_single_source_hit():
    fetch = {
        "hf": _src([{"arxiv": "2501.00001", "id": "arxiv:2501.00001", "title": "Keep What Passes", "year": 2025,
                     "abstract": "We train on passing attempts. It helps small models. More text.", "code": "gh/x"}]),
        "openalex": _src([{"arxiv": None, "title": "Unrelated thing", "year": 2024},
                          {"arxiv": "2501.00001", "title": "Keep what passes!", "citations": 40}]),
        "openreview": _src([{"title": "KEEP WHAT PASSES", "openreview": "abc", "venue": "ICLR 2026"}]),
        "s2": lambda q, n: (_ for _ in ()).throw(RuntimeError("HTTP Error 429: Too Many Requests")),
        "hn": _src([{"title": "a post", "url": "https://x/1"}, {"title": "a post", "url": "https://x/1"}]),
    }
    r = R.search(["q1", "q2"], fetch=fetch, limit=5)
    top = r["papers"][0]
    assert top["arxiv"] == "2501.00001" and set(top["sources"]) == {"hf", "openalex", "openreview"}
    assert top["citations"] == 40 and top["code"] == "gh/x" and top["openreview"] == "abc"
    assert top["tldr"] == "We train on passing attempts. It helps small models."
    assert [p["title"] for p in r["papers"]].count("Unrelated thing") == 1
    assert len(r["practice"]) == 1 and r["practice"][0]["source"] == "hn"
    assert "rate-limited" in r["unavailable"]["s2"]
    assert "queries_dropped" not in r


def test_keyword_engines_get_the_words_that_carry_the_query():
    assert R._keywords("why does SFT on the agent traces not help a small model", 3) == "SFT agent traces"


PAGE = """<html><title>Keep What Passes</title><body>
<p>code: https://github.com/lab/keep-what-passes</p>
<h2 class="ltx_title ltx_title_abstract">Abstract</h2><p>We keep passing attempts.</p>
<h2 class="ltx_title ltx_title_section">3 Method</h2><p>Overview.</p>
<h3 class="ltx_title ltx_title_subsection">3.1 Sampling</h3><p>Sample n=4.</p>
<h2 class="ltx_title ltx_title_section">4 Results</h2><p>From 20% to 31%.</p>
<h2 class="ltx_title ltx_title_section">References</h2><p>https://github.com/other/cited-repo</p>
""" + "<p>filler</p>" * 4000 + "</body></html>"


def test_a_paper_is_read_outline_first_then_only_the_sections_asked_for():
    get = lambda url, timeout=30: PAGE.encode()  # noqa: E731
    o = R.read("https://arxiv.org/abs/2501.00001v2", get=get)
    assert o["abstract"] == "We keep passing attempts." and "sections" not in o
    assert [x["section"] for x in o["outline"]][:3] == ["Abstract", "3 Method", "3.1 Sampling"]
    assert o["code"] == ["https://github.com/lab/keep-what-passes"]
    s = R.read("2501.00001", sections=["method"], get=get)
    assert [x["section"] for x in s["sections"]] == ["3 Method"] and "Sample n=4." in s["sections"][0]["text"]
    assert "From 20%" not in s["sections"][0]["text"]


def test_a_long_section_reads_on_with_its_tables_by_row_and_its_formulas_kept():
    """Sections were cut at 5,000 characters with no way to read on, table cells ran together so a number lost its
    row's label (3B read as 7B), and formulas were dropped, so a learning rate typeset as math vanished."""
    table = ('<table class="ltx_tabular"><tr><th>Model</th><th>Accuracy</th></tr>'
             '<tr><td>3B</td><td>41.2</td></tr><tr><td>7B</td><td>55.8</td></tr></table>')
    eq = ('<table class="ltx_equation ltx_eqn_table"><tr class="ltx_equation ltx_eqn_row"><td></td><td>'
          '<math alttext="\\beta=0.04" display="block"><mi>β</mi></math></td><td></td><td>(2)</td></tr></table>')
    page = ('<title>A paper</title><h2 class="ltx_title ltx_title_section">4 Results</h2>'
            + "<p>Setup.</p>" + "<p>" + "words " * 1200 + "</p>"
            + '<p>We use a learning rate of <math alttext="1\\times 10^{-6}"><mn>1</mn></math> and</p>'
            + eq + table)
    get = lambda url, timeout=30: page.encode()  # noqa: E731
    first = R.read("2501.00001", ["results"], get=get, max_chars=5000)["sections"][0]
    assert first["clipped"] and first["next_offset"] == 5000 and "41.2" not in first["text"]
    rest = R.read("2501.00001", ["results"], get=get, max_chars=5000, offset=first["next_offset"])["sections"][0]
    assert rest["offset"] == 5000 and not rest["clipped"] and "next_offset" not in rest
    assert "learning rate of 1\\times 10^{-6} and" in rest["text"]
    assert "\\beta=0.04 (2)" in rest["text"]
    assert "Model | Accuracy\n3B | 41.2\n7B | 55.8" in rest["text"]
    assert first["text"].startswith("Setup.\nwords words")


def test_short_sections_are_charged_what_they_return_so_more_of_them_fit():
    page = "<title>A paper</title>" + "".join(
        f'<h2 class="ltx_title ltx_title_section">{i} Part</h2><p>{"x" * 300}</p>' for i in range(1, 6))
    got = R.read("2501.00001", ["part"], get=lambda url, timeout=30: page.encode(), max_chars=500)
    # five 300-character sections fit the 1,500 characters a read returns (3x max_chars); none is left unread
    assert len(got["sections"]) == 5 and "unread" not in got
    long = "<title>A paper</title>" + "".join(
        f'<h2 class="ltx_title ltx_title_section">{i} Part</h2><p>{"x" * 900}</p>' for i in range(1, 6))
    got = R.read("2501.00001", ["part"], get=lambda url, timeout=30: long.encode(), max_chars=500)
    assert len(got["sections"]) == 3 and got["unread"] == ["4 Part", "5 Part"]


def test_paper_read_passes_its_offset_on(monkeypatch):
    from opentrain.kernel.tools import research as KR

    calls = []
    monkeypatch.setattr(R, "read", lambda paper, sections, offset=0: calls.append(offset) or {"sections": []})
    KR.paper_read(None, "2501.00001", ["results"], offset=5000)
    assert calls == [5000]


def test_paper_read_refuses_what_it_cannot_read():
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.research import paper_read, research_search

    with pytest.raises(ToolError):
        paper_read(None, "a blog post")
    with pytest.raises(ToolError):
        research_search(None, ["x"], sources=["google"])


def test_a_scored_version_states_the_base_and_itself_on_shared_tasks_and_no_next_step(monkeypatch):
    from opentrain.kernel.tools import train
    from opentrain.web import api

    base = {"t1": {"passed": True}, "t2": {"passed": False}, "t3": {"passed": False}}
    monkeypatch.setattr(api, "version_scores", lambda state, v: base)
    flat = {"per_task": [{"task_id": "t1", "passed": True}, {"task_id": "t2", "passed": False},
                         {"task_id": "t3", "passed": False}]}
    msg = train._against_base(None, "v1", flat)
    assert msg == "On the 3 tasks both were graded on: base 1/3, v1 1/3."
    for word in ("Next", "not better", "recipe_design", "run_doctor", "version_propose"):
        assert word not in msg
    assert train._against_base(None, "base", flat) == ""


def test_a_query_that_repeats_a_sealed_task_is_caught_and_an_endpoint_error_keeps_only_its_head():
    from opentrain.evals.evaluator import _endpoint_said

    sealed = ["Please fix the flaky retry in the payments webhook handler so it stops double charging"]
    assert R.leaks(["fix the flaky retry in the payments webhook handler"], sealed)
    assert not R.leaks(["rejection sampling fine-tuning coding agents"], sealed)
    said = _endpoint_said('HTTP 400: prompt "' + "the sealed task text " * 4 + '" is too long\ntrace')
    assert said == 'HTTP 400: prompt "…" is too long'
    assert _endpoint_said('HTTP 401: {"error": "X-Api-Key token is empty"}') == 'HTTP 401: {"error": "X-Api-Key token is empty"}'


def _atom(*papers):
    entries = "".join(f"<entry><id>http://arxiv.org/abs/2501.0000{i}v1</id><title>{t}</title><published>2025-01-01"
                      f"</published><summary>{a}</summary></entry>" for i, (t, a) in enumerate(papers, 1))
    return f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'.encode()


def test_arxiv_matches_any_term_and_keeps_the_papers_that_cover_most_of_the_query(monkeypatch):
    monkeypatch.setattr(R, "_ARXIV_GAP", 0)
    asked = []

    def get(url, timeout=15):
        asked.append(url)
        return _atom(("Weather forecasting", "rain and models"),
                     ("Few-shot speaker adaptation", "speech synthesis from a few hours of a new voice"),
                     ("Speaker adaptation for TTS", "fine-tuning voice cloning with few hours of speech"),
                     ("Voice cloning for support calls", "TTS voice cloning trained on hours of call audio"))

    got = R._arxiv("TTS support call voice cloning hours", 8, get=get)
    assert "OR" in asked[0] and "AND" not in asked[0]  # one word worded differently no longer drops a paper
    assert [r["title"] for r in got] == ["Voice cloning for support calls", "Speaker adaptation for TTS",
                                         "Few-shot speaker adaptation"]  # worded differently: kept, ranked last


def test_arxiv_calls_wait_their_turn_and_a_429_skips_arxiv_for_a_while(monkeypatch):
    monkeypatch.setattr(R, "_ARXIV_GAP", 0)
    monkeypatch.setitem(R._arxiv_at, "blocked_until", 0.0)
    calls = []

    def limited(url, timeout=15):
        calls.append(url)
        raise RuntimeError("HTTP Error 429: Too Many Requests")

    with pytest.raises(RuntimeError, match="429"):
        R._arxiv("rejection sampling coding agents", 5, get=limited)
    with pytest.raises(RuntimeError, match="rate-limited"):
        R._arxiv("rejection sampling coding agents", 5, get=limited)
    assert len(calls) == 1  # the second query did not hit arXiv again
    monkeypatch.setitem(R._arxiv_at, "blocked_until", 0.0)


def test_foundations_are_what_most_results_cite_and_the_search_lists_them(monkeypatch):
    followups = [{"arxiv": f"2410.0000{i}", "title": f"DPO variant {i}"} for i in range(5)]
    refs = {f"W{i}": ["https://openalex.org/WDPO", "https://openalex.org/WRLHF"] + (["https://openalex.org/WX"] if i == 0
                                                                                   else []) for i in range(5)}

    def get(url, **kw):
        if "filter=doi:" in url:
            return {"results": [{"id": f"https://openalex.org/W{i}", "referenced_works": refs[f"W{i}"]}
                                for i in range(5)]}
        assert "WX" not in url  # cited by one result only: not a foundation
        return {"results": [{"id": "https://openalex.org/WDPO", "title": "Direct Preference Optimization",
                             "publication_year": 2023, "cited_by_count": 13000, "ids": {"doi": "10.48550/arXiv.2305.18290"},
                             "abstract_inverted_index": {"DPO": [0], "works": [1]}},
                            {"id": "https://openalex.org/WRLHF", "title": "InstructGPT", "publication_year": 2022,
                             "cited_by_count": 30000, "ids": {"doi": "10.48550/arXiv.2203.02155"}}]}

    got = R.foundations(followups, get=get)
    assert {f["title"] for f in got} == {"Direct Preference Optimization", "InstructGPT"}
    assert got[0]["cited_by_results"] == 5 and got[0]["url"].startswith("https://arxiv.org/abs/")
    out = R.search(["preference tuning"], sources=["hf"], fetch={"hf": lambda q, n: followups},
                   chase=lambda merged: got)
    assert [f["arxiv"] for f in out["foundations"]] == ["2305.18290", "2203.02155"]
    assert R.search(["x"], sources=["hf"], fetch={"hf": lambda q, n: followups})["foundations"] is None  # no chase


def test_arxiv_word_search_is_only_asked_by_name():
    assert "arxiv" not in R.DEFAULT and "hf" in R.DEFAULT and "arxiv" in R.SOURCES


# ---------------------------------------------------------------- the open web: SearXNG and DuckDuckGo together

_DDG_PAGE = (b'<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2Fpost">A post</a>'
             b'<a class="result__snippet" href="x">about grpo</a>'
             b'<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fshared.example%2Fgrpo">Shared</a>'
             b'<a class="result__snippet" href="x">both found it</a>')


def test_open_web_merges_searxng_and_duckduckgo_and_drops_redirect_stubs():
    def searx(url):
        assert url.startswith("http://127.0.0.1:8899/search?q=") and url.endswith("&format=json")
        return {"results": [{"title": "Shared", "url": "https://shared.example/grpo", "content": "x"},
                            {"title": "Brave stub", "url": "http:///go/v1/abc", "content": "x"},
                            {"title": "B thread", "url": "https://www.reddit.com/r/LocalLLaMA/comments/1/",
                             "content": "grpo on small models"},
                            {"title": "Filler", "url": "https://github.com/", "content": "grpo"},
                            {"title": "Off topic", "url": "https://sec.gov/filing/1", "content": "annual report"}]}

    rows = R._open_web("grpo small models", 5, get=lambda url: _DDG_PAGE, searx=searx, base="http://127.0.0.1:8899")
    urls = [r["url"] for r in rows]
    assert urls == ["https://shared.example/grpo", "https://a.example/post",
                    "https://www.reddit.com/r/LocalLLaMA/comments/1/"]  # interleaved, the shared link once, no stub,
    # no bare home page, nothing that shares no word with the query


def test_open_web_keeps_going_when_one_engine_refuses():
    def refused(url):
        return b"<html>are you a robot</html>"

    rows = R._open_web("grpo", 5, get=refused, base="http://127.0.0.1:8899",
                       searx=lambda url: {"results": [{"title": "GRPO", "url": "https://t.example/a", "content": ""}]})
    assert [r["url"] for r in rows] == ["https://t.example/a"]
    with pytest.raises(RuntimeError, match="duckduckgo: DuckDuckGo refused"):
        R._open_web("grpo", 5, get=refused, base="")


def test_searxng_off_starts_nothing(monkeypatch):
    from opentrain.recipes import searxng

    monkeypatch.setattr(searxng.threading, "Thread", lambda *a, **k: pytest.fail("started a container"))
    assert searxng.address() is None  # conftest sets OPENTRAIN_SEARXNG=off
    monkeypatch.setenv("OPENTRAIN_SEARXNG", "http://10.0.0.5:8080/")
    assert searxng.address() == "http://10.0.0.5:8080"


def test_searxng_start_never_waits_and_says_why_it_failed(monkeypatch):
    from opentrain.recipes import searxng

    monkeypatch.delenv("OPENTRAIN_SEARXNG")
    monkeypatch.setattr(searxng, "_state", {"ready": False, "starting": False, "failed_at": 0.0, "why": None})
    monkeypatch.setattr(searxng, "_answers", lambda base, timeout=3: False)
    monkeypatch.setattr(searxng.shutil, "which", lambda name: None)
    started = []

    class Now:
        def __init__(self, target, **kw):
            started.append(target)

        def start(self):
            started[-1]()  # run it here so the test can read the outcome

    monkeypatch.setattr(searxng.threading, "Thread", Now)
    assert searxng.address() is None
    assert "Docker is not installed" in searxng.status()
    assert searxng.address() is None and len(started) == 1  # no second try inside the retry window


# ---------------------------------------------------------------- reading what the web search found

def test_read_page_reads_reddit_threads_from_the_archive_top_comments_first():
    def get_json(url):
        if "/posts/ids?ids=1iv9oio" in url:
            return {"data": [{"subreddit": "LocalLLaMA", "score": 120, "num_comments": 3,
                              "title": "GRPO on small models", "selftext": "Tried it on 1.5B."}]}
        assert "/comments/search?link_id=1iv9oio" in url
        return {"data": [{"body": "meh", "score": 1}, {"body": "[deleted]", "score": 99},
                         {"body": "lr 1e-6 worked, 5e-6 collapsed", "score": 40}]}

    text, via = R.read_page("https://www.reddit.com/r/LocalLLaMA/comments/1iv9oio/grpo_on_small/",
                            get=lambda *a, **k: pytest.fail("asked Reddit itself"), get_json=get_json)
    assert via == "arctic-shift" and "GRPO on small models" in text and "[deleted]" not in text
    assert text.index("lr 1e-6 worked") < text.index("meh")


def test_read_page_reads_x_posts_through_fxtwitter():
    def get_json(url):
        assert url == "https://api.fxtwitter.com/burkov/status/1895540325772300327"
        return {"tweet": {"text": "GRPO from scratch on Qwen 1.5B: 90% GSM8K", "likes": 999,
                          "author": {"screen_name": "burkov"}, "created_at": "Fri Feb 28 2025"}}

    text, via = R.read_page("https://x.com/burkov/status/1895540325772300327", get_json=get_json)
    assert via == "fxtwitter" and "90% GSM8K" in text and "999 likes" in text


def test_read_page_falls_back_to_jina_reader_when_refused_or_a_pdf():
    def get(url, timeout=20):
        if url.startswith("https://r.jina.ai/"):
            return b"Title: The paper\n\nMarkdown Content: we train for 3 epochs"
        if url.endswith(".pdf"):
            return b"%PDF-1.7 binary"
        raise RuntimeError("HTTP Error 403: Forbidden")

    for url in ("https://blocked.example/post", "https://aclanthology.org/2024.x.pdf"):
        text, via = R.read_page(url, get=get)
        assert via == "jina-reader" and "3 epochs" in text
    plain = "We fine-tuned a 7B model with LoRA for three epochs and the held-out score went up. " * 5
    page = f"<html><p>{plain.strip()}</p></html>".encode()
    text, via = R.read_page("https://ok.example/", get=lambda url, timeout=20: page)
    assert (text, via) == (plain.strip(), "direct")  # a page whose text came through is read directly


def test_turning_web_search_on_says_so_only_when_it_is(monkeypatch, tmp_path):
    """NEON's server (Dec 31) ran with OPENTRAIN_SEARXNG=off: the switch answered "is on", and search stayed off."""
    from opentrain.recipes import searxng

    monkeypatch.setattr(searxng, "home", lambda: tmp_path)
    monkeypatch.setenv("OPENTRAIN_SEARXNG", "off")
    said = searxng.set_enabled(True)
    assert "OPENTRAIN_SEARXNG=off" in said and "is on" not in said
    monkeypatch.delenv("OPENTRAIN_SEARXNG")
    assert "is on" in searxng.set_enabled(True)
