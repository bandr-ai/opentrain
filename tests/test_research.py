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
    assert "not better" in msg and "research/after-failure" in msg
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
