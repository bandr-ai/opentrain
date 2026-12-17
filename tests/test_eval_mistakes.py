"""Error analysis of a visible eval groups failed training rows by what can be seen, with denominators and data
advice; a held-out eval is refused, and ungraded or relabelled rows are never counted as failures."""

from __future__ import annotations

import json

import pytest

from opentrain.data.datasets import DatasetError, Datasets, reference_hash
from opentrain.evals import datasets as ds
from opentrain.evals.mistakes import analyse, said


def _setup(state, rows, results, split="train", max_tokens=100):
    d = Datasets(state)
    d.add("d", rows, heldout=0.0)
    stored = {r["id"]: r for r in d.rows("d")}
    eid = "eval_0001_x"
    rec = {"id": eid, "dataset": "d", "target": "m", "split": split, "time": 1, "grader": {"type": "exact"},
           "inference": {"max_tokens": max_tokens}, "summary": {},
           "rows": [{"id": r["id"], "score": r.get("score"), "passed": r.get("passed"), "tokens": r.get("tokens"),
                     "error": r.get("error"), "ref": r.get("ref", reference_hash(stored[r["id"]]))} for r in results]}
    ds._dir(state).mkdir(parents=True, exist_ok=True)
    (ds._dir(state) / f"{eid}.json").write_text(json.dumps(rec))
    (ds._dir(state) / "answers").mkdir(exist_ok=True)
    (ds._dir(state) / "answers" / f"{eid}.jsonl").write_text(
        "\n".join(json.dumps({"id": r["id"], "answer": r.get("answer", "")}) for r in results))
    return eid


def _rows(n, topic=lambda i: "algebra" if i < 6 else "geometry"):
    return [{"id": f"r{i}", "prompt": f"question {i} " + "x" * (i * 5), "answer": f"the answer is {i}",
             "topic": topic(i)} for i in range(n)]


def test_patterns_have_denominators_and_advice(tmp_path):
    results = []
    for i in range(12):
        ok = i >= 6  # every algebra row fails, every geometry row passes
        ans = f"the answer is {i}" if ok else f"the answer is {i + 100}"
        results.append({"id": f"r{i}", "score": float(ok), "passed": ok, "tokens": 10, "answer": ans})
    rep = analyse(tmp_path, _setup(tmp_path, _rows(12), results))
    assert rep["graded"] == 12 and rep["failed"] == 6
    by = {p["pattern"]: p for p in rep["patterns"]}
    assert by["topic = algebra"]["failed"] == 6 and by["topic = algebra"]["of"] == 6
    assert "topic = geometry" not in by  # passes everywhere: not a failure pattern
    assert by["final number differs from the reference's"]["of"] == 6
    assert all(p["advice"] and p["examples"] for p in rep["patterns"])
    text = said(rep)
    assert "6 of 12 graded rows failed" in text and "6/6 failed" in text and "Only 12 graded rows" in text


def test_truncated_and_empty_answers_are_named(tmp_path):
    results = [{"id": f"r{i}", "score": 0.0, "passed": False, "tokens": 100 if i < 4 else 5,
                "answer": "" if i >= 8 else "word " * 50} for i in range(12)]
    by = {p["kind"]: p for p in analyse(tmp_path, _setup(tmp_path, _rows(12), results))["patterns"]}
    assert by["hit_limit"]["failed"] == 4 and by["empty"]["failed"] == 4 and by["too_long"]["failed"] == 8


def test_short_answers_and_wrong_numbers_against_message_rows(tmp_path):
    parts = lambda i: [{"type": "text", "text": "a long " * 20 + str(i)}]  # noqa: E731
    rows = [{"id": f"r{i}", "messages": [{"role": "user", "content": f"question {i}"},
                                          {"role": "assistant", "content": parts(i)}]} for i in range(4)]
    results = [{"id": f"r{i}", "score": 0.0, "passed": False, "tokens": 5, "answer": "7"} for i in range(4)]
    by = {p["kind"]: p for p in analyse(tmp_path, _setup(tmp_path, rows, results))["patterns"]}
    assert by["too_short"]["pattern"] == "answer a third or less of the reference's length"
    assert by["wrong_number"]["failed"] == 4


def test_ungraded_and_relabelled_rows_are_not_failures(tmp_path):
    results = [{"id": "r0", "error": "timed out"}, {"id": "r1", "score": 0.0, "passed": False, "ref": "old"},
               *({"id": f"r{i}", "score": 1.0, "passed": True, "answer": f"the answer is {i}"} for i in range(2, 6))]
    rep = analyse(tmp_path, _setup(tmp_path, _rows(6), results))
    assert (rep["graded"], rep["failed"], rep["ungraded"], rep["stale"]) == (4, 0, 1, 1)
    assert rep["patterns"] == []


def test_heldout_evals_are_refused(tmp_path):
    results = [{"id": "r0", "score": 0.0, "passed": False}]
    eid = _setup(tmp_path, _rows(1), results, split="heldout")
    with pytest.raises(DatasetError, match="seal"):
        analyse(tmp_path, eid)


def test_the_tool_is_an_eval_action():
    from opentrain.ot import READS, VERBS

    assert VERBS["eval"][1]["mistakes"] == "eval_mistakes" and "eval_mistakes" in READS
