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


def test_paper_read_refuses_what_it_cannot_read():
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.research import paper_read, research_search

    with pytest.raises(ToolError):
        paper_read(None, "a blog post")
    with pytest.raises(ToolError):
        research_search(None, ["x"], sources=["google"])


def test_a_trained_version_that_does_not_beat_the_base_points_to_research(monkeypatch):
    from opentrain.kernel.tools import train
    from opentrain.web import api

    base = {"t1": {"passed": True}, "t2": {"passed": False}, "t3": {"passed": False}}
    monkeypatch.setattr(api, "version_scores", lambda state, v: base)
    flat = {"per_task": [{"task_id": "t1", "passed": True}, {"task_id": "t2", "passed": False},
                         {"task_id": "t3", "passed": False}]}
    msg = train._next_after_score(None, "v1", flat)
    assert "not better" in msg and "recipe_design" in msg
    better = {"per_task": [{"task_id": "t1", "passed": True}, {"task_id": "t2", "passed": True},
                           {"task_id": "t3", "passed": False}]}
    assert "version_propose v1" in train._next_after_score(None, "v1", better)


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
