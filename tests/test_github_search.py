"""GitHub as a dataset source: repositories that hold datasets, for data on neither hub."""

from __future__ import annotations

import asyncio
import urllib.parse

import pytest

from opentrain.data.datasets import DatasetError, search_github


def _repo(name, stars=0, **kw):
    return {"full_name": name, "html_url": f"https://github.com/{name}", "stargazers_count": stars,
            "description": "  rows  of tickets ", "license": {"spdx_id": "MIT"}, "pushed_at": "2026-01-02T00:00:00Z",
            "topics": ["nlp"], **kw}


def test_search_github_interleaves_queries_and_skips_archived():
    seen = []

    def fetch(url):
        seen.append(urllib.parse.unquote(url))
        if "tickets" in seen[-1]:
            return {"items": [_repo("a/one", 5), _repo("a/old", 900, archived=True), _repo("a/two", 1)]}
        return {"items": [_repo("b/one", 50), _repo("a/one", 5)]}

    out = search_github(["support tickets", "helpdesk"], 5, fetch)
    assert [r["id"] for r in out] == ["a/one", "b/one", "a/two"]
    assert out[0] == {"source": "github", "id": "a/one", "url": "https://github.com/a/one", "stars": 5,
                      "license": "MIT", "updated": "2026-01-02", "topics": ["nlp"], "about": "rows of tickets"}
    assert all("dataset in:name,description,topics" in u and "readme" not in u and "sort=" not in u for u in seen)


def test_search_github_says_when_it_fails():
    def fetch(url):
        raise DatasetError("GitHub answered HTTP 403")

    with pytest.raises(DatasetError, match="GitHub search failed"):
        search_github("x", 3, fetch)


def test_dataset_search_sources(monkeypatch):
    from opentrain.data import datasets
    from opentrain.kernel.tools import data

    monkeypatch.setattr(datasets, "search_hf", lambda *a, **k: [{"id": "h/x"}])
    monkeypatch.setattr(datasets, "search_kaggle", lambda *a, **k: [{"id": "k/x"}])
    monkeypatch.setattr(datasets, "search_github", lambda *a, **k: [{"id": "g/x"}])
    monkeypatch.setattr(datasets, "_first_row", lambda d, fetch: {"question": "q", "answer": "a"})
    run = lambda **k: asyncio.run(data.dataset_search(None, query="tickets", **k))  # noqa: E731
    ids = lambda out: {c["source"]: c["id"] for c in out["candidates"]}  # noqa: E731

    assert ids(run()) == {"hf": "h/x", "kaggle": "k/x"}
    gh = run(source="github")
    assert ids(gh) == {"github": "g/x"} and "dataset_import path=" in gh["next"]
    assert set(ids(run(source="all"))) == {"hf", "kaggle", "github"}
    with pytest.raises(Exception, match="source is one of"):
        run(source="gitlab")
