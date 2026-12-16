"""A finished eval says how it compares with the last other model on the same data: which conditions differ,
or, when none do, the paired result and whether it is beyond noise. The same for any task: it reads only the
two records."""

from __future__ import annotations

import json

from opentrain.evals import datasets as ds


def _save(state, eid, target, passed, t, split="train", grader=None, inference=None, sha=None):
    d = ds._dir(state)
    d.mkdir(parents=True, exist_ok=True)
    eid = f"eval_{t:04d}_{eid}"  # saved eval ids sort by time
    rec = {"id": eid, "dataset": "d", "target": target, "split": split, "time": t,
           "grader": grader or {"type": "exact"}, "inference": inference or {}, "summary": {},
           **({"heldout_sha": sha} if sha else {}),
           "rows": [{"id": f"r{i}", "score": float(p), "passed": bool(p)} for i, p in enumerate(passed)]}
    (d / f"{eid}.json").write_text(json.dumps(rec))
    return rec


def test_a_one_row_lead_on_a_small_set_is_called_noise(tmp_path):
    _save(tmp_path, "e1", "base", [1] * 11 + [0] * 5, 1)
    rec = _save(tmp_path, "e2", "tuned", [1] * 12 + [0] * 4, 2)
    said = ds.against_previous(tmp_path, rec)
    assert "base (eval_0001_e1)" in said and "16 rows both graded" in said and "1 rows better, 0 worse" in said
    assert "within noise" in said and "need ~" in said


def test_a_clear_gain_on_enough_rows_is_beyond_noise(tmp_path):
    _save(tmp_path, "e1", "base", [0] * 100, 1)
    rec = _save(tmp_path, "e2", "tuned", [1] * 40 + [0] * 60, 2)
    assert "beyond noise" in ds.against_previous(tmp_path, rec)


def test_different_conditions_are_named_instead_of_compared(tmp_path):
    _save(tmp_path, "e1", "base", [1, 0, 1], 1, grader={"type": "judge"}, inference={"max_tokens": 512})
    rec = _save(tmp_path, "e2", "tuned", [1, 1, 1], 2, grader={"type": "exact"}, inference={"max_tokens": 2048})
    said = ds.against_previous(tmp_path, rec)
    assert said.startswith("Against base (eval_0001_e1): not comparable") and "grader" in said and "max_tokens 512" in said


def test_nothing_to_compare_says_nothing(tmp_path):
    assert ds.against_previous(tmp_path, _save(tmp_path, "e1", "base", [1], 1)) is None
    _save(tmp_path, "e0", "base", [1], 0, split="heldout", sha="x")
    assert ds.against_previous(tmp_path, _save(tmp_path, "e2", "base", [0], 2)) is None  # the same model
