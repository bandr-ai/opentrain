"""Kaggle: search with its filters, a look before importing, and agent trajectories through the generic converter."""

from __future__ import annotations

import json

import pytest

from opentrain.data.datasets import DatasetError, kaggle_license, peek_kaggle, search_kaggle
from opentrain.kernel.tools.coding import import_kaggle


def _hit(ref, votes=0):
    return {"ref": ref, "titleNullable": ref.split("/")[1], "voteCount": votes, "licenseNameNullable": "CC0",
            "subtitleNullable": "about it"}


def test_search_interleaves_queries_by_rank_and_passes_filters():
    seen = []

    def fetch(url):
        seen.append(url)
        return [_hit("a/one", 1), _hit("a/two", 900)] if "support" in url else [_hit("b/one", 5), _hit("a/one")]

    out = search_kaggle(["support tickets", "helpdesk"], 4, fetch, filetype="csv", license="cc-by-4.0")
    assert [r["id"] for r in out] == ["a/one", "b/one", "a/two"]  # rank order, not votes
    assert all("filetype=csv" in u and "license=cc" in u and "sortBy=hottest" in u for u in seen)
    assert kaggle_license("mit") is None and kaggle_license("ODbL") == "odb"


def test_peek_shows_license_description_and_files():
    def fetch(url):
        if "/view/" in url:
            return {"ref": "o/d", "licenseName": "CC BY 4.0", "totalBytes": 10, "description": "Rows of  tickets.",
                    "tags": [{"name": "nlp"}], "url": "https://kaggle.com/o/d"}
        return {"datasetFiles": [{"name": "train.csv", "totalBytes": 9}]}

    p = peek_kaggle("o/d", fetch)
    assert p["license"] == "CC BY 4.0" and p["description"] == "Rows of tickets." and p["tags"] == ["nlp"]
    assert p["files"] == [{"name": "train.csv", "bytes": 9}]
    with pytest.raises(DatasetError):
        peek_kaggle("not-an-id", fetch)


def test_kaggle_trajectories_go_through_the_generic_converter(tmp_path):
    msgs = [{"role": "user", "content": "fix the failing test in utils"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "bash", "arguments": json.dumps({"command": "pytest -q tests/test_utils.py"})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "1 failed"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {
                "name": "str_replace_editor", "arguments": json.dumps(
                    {"command": "str_replace", "path": "utils.py", "old_str": "a", "new_str": "b"})}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "edited"},
            {"role": "assistant", "content": "Fixed: the test passes now."}]
    rows = [{"messages": json.dumps(msgs), "resolved": 1}, {"messages": json.dumps(msgs), "resolved": 0}]
    r = import_kaggle(tmp_path, "o/agent-runs", "runs.csv", 10, read=lambda d, file, limit: (rows, {}),
                      peek=lambda d: {"license": "Apache 2.0"})
    assert r["rows"] == 2 and r["converted"] == 1 and r["not_converted"] == {"not resolved": 1}
    assert r["license"] == "Apache 2.0" and (tmp_path / "public-kaggle__o__agent-runs.jsonl").exists()


def test_a_kaggle_file_with_no_trajectories_is_refused_with_the_reason(tmp_path):
    with pytest.raises(DatasetError, match="nothing to train on"):
        import_kaggle(tmp_path, "o/sales", None, 10, read=lambda d, file, limit: ([{"price": 1}], {}),
                      peek=lambda d: {})
