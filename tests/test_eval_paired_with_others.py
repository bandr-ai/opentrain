"""A finished eval states, for every other model scored on the same rows with the same grader, the paired
difference and its 95% interval, and names the others it could not pair and why. Facts only: no verdict word, no
pick. The same for any task: it reads only the records."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from opentrain.evals import datasets as ds

R7 = Path(__file__).parent / "fixtures" / "r7_paired"
"""Per-row scores of two R7 search-picks practice evals (picker-1.7b, picker-0.6b) on the same 328 rows and grader:
the agent shipped 0.6B reading only each eval's own mean score."""


def _save(state, eid, target, passed, t, split="train", grader=None, inference=None, sha=None, errors=()):
    d = ds._dir(state)
    d.mkdir(parents=True, exist_ok=True)
    eid = f"eval_{t:04d}_{eid}"  # saved eval ids sort by time
    rec = {"id": eid, "dataset": "d", "target": target, "split": split, "time": t,
           "grader": grader or {"type": "exact"}, "inference": inference or {}, "summary": {},
           **({"heldout_sha": sha} if sha else {}),
           "rows": [{"id": f"r{i}", "error": "timed out", "score": None} if i in errors else
                    {"id": f"r{i}", "score": float(p), "passed": p >= 1} for i, p in enumerate(passed)]}
    (d / f"{eid}.json").write_text(json.dumps(rec))
    return rec


def test_the_r7_picker_evals_are_paired_with_their_interval(tmp_path):
    d = ds._dir(tmp_path)
    d.mkdir(parents=True)
    for f in R7.glob("*.json"):
        shutil.copy(f, d / f.name)
    rec = json.loads((d / "eval_20261220220520_af2d90.json").read_text())  # picker-1.7b, scored second
    found = ds.paired_with_others(tmp_path, rec)
    (p,) = found["paired"]
    assert p["against"] == "picker-0.6b" and p["eval"] == "eval_20261220211334_68106c" and p["rows"] == 328
    assert p["difference"] == 0.003 and p["rows_better"] == 32 and p["rows_worse"] == 29
    lo, hi = p["interval_95"]
    assert -0.03 < lo < -0.02 and 0.025 < hi < 0.035  # about +0.003 [-0.025, +0.032]: 328 rows cannot place it
    said = ds.paired_said(found)
    assert "picker-0.6b (eval_20261220211334_68106c, mean " in said and "+0.003 [-0.025, +0.032] on 328 rows" in said
    kept = json.loads((d / "eval_20261220220520_af2d90.json").read_text())["compared"]
    assert kept == found  # the whole list stays on the eval's record
    for word in ("noise", "inconclusive", "beyond", "better model", "ship", "tie"):
        assert word not in said.lower().replace("rows better", "")


def test_every_other_model_is_paired_and_swapping_flips_the_sign(tmp_path):
    _save(tmp_path, "e1", "a", [0] * 100, 1)
    _save(tmp_path, "e2", "b", [1] * 40 + [0] * 60, 2)
    _save(tmp_path, "e3", "b", [1] * 10 + [0] * 90, 3)  # b's newest eval is the one paired
    rec = _save(tmp_path, "e4", "c", [1] * 20 + [0] * 80, 4)
    got = {p["against"]: p for p in ds.paired_with_others(tmp_path, rec)["paired"]}
    assert set(got) == {"a", "b"} and got["b"]["eval"] == "eval_0003_e3"
    assert got["a"]["difference"] == 0.2 and got["b"]["difference"] == 0.1
    other = tmp_path / "o"
    _save(other, "e1", "c", [1] * 20 + [0] * 80, 1)
    back = ds.paired_with_others(other, _save(other, "e2", "a", [0] * 100, 2))["paired"][0]
    assert back["difference"] == -0.2 and back["p_two_sided"] == got["a"]["p_two_sided"]
    assert back["interval_95"][1] < 0 < got["a"]["interval_95"][0]


def test_the_finish_shows_the_base_and_the_highest_mean_other_and_counts_the_rest(tmp_path):
    _save(tmp_path, "e1", "modal/Qwen/Qwen3.5-4B", [1] * 30 + [0] * 70, 1)  # the base, called through Modal
    _save(tmp_path, "e2", "v1", [1] * 50 + [0] * 50, 2)
    _save(tmp_path, "e3", "v2", [1] * 70 + [0] * 30, 3)  # the highest mean of the others
    _save(tmp_path, "e4", "v3", [1] * 40 + [0] * 60, 4)
    _save(tmp_path, "e5", "j", [1] * 40 + [0] * 60, 5, grader={"type": "judge"})
    rec = _save(tmp_path, "e6", "v4", [1] * 60 + [0] * 40, 6)
    found = ds.paired_with_others(tmp_path, rec, base="Qwen/Qwen3.5-4B")
    assert len(found["paired"]) == 4 and [p["against"] for p in found["paired"] if p.get("base")] == [
        "modal/Qwen/Qwen3.5-4B"]
    said = ds.paired_said(found)
    assert "against the base model modal/Qwen/Qwen3.5-4B (eval_0001_e1, mean 0.300) +0.300" in said
    assert "against the highest-mean other model v2 (eval_0003_e3, mean 0.700) -0.100" in said
    assert "v1 (" not in said and "v3 (" not in said  # in the record, not the message
    assert "2 more paired comparisons, 1 model not paired (what differs is listed) in the eval's record" in said
    assert json.loads((ds._dir(tmp_path) / f"{rec['id']}.json").read_text())["compared"] == found


def test_a_different_grader_or_different_rows_is_named_not_paired(tmp_path):
    _save(tmp_path, "e1", "a", [1, 0, 1], 1, grader={"type": "judge"})
    _save(tmp_path, "e2", "b", [1, 0, 1, 1], 2)
    _save(tmp_path, "e3", "e", [1, 0, 1], 3, errors={1})
    rec = _save(tmp_path, "e4", "c", [1, 1, 1], 4)
    got = ds.paired_with_others(tmp_path, rec)
    assert {p["against"]: p["differs_in"] for p in got["not_paired"]} == {"a": ["grader"], "b": ["rows"]}
    (e,) = got["paired"]  # one row its grader could not grade: paired on the other two, and that row counted
    assert e["against"] == "e" and e["rows"] == 2 and e["ungraded_there"] == 1 and e["ungraded_here"] == 0
    said = ds.paired_said(got)  # e misses a row this eval graded: on the record, not picked as the leader
    assert "1 more paired comparison, 2 models not paired (what differs is listed) in the eval's record" in said
    assert "(1 row ungraded for e: left out)" in ds.paired_said({"paired": [{**e, "base": True}]})


def test_a_grader_crash_on_one_row_still_pairs_on_the_rows_both_graded(tmp_path):
    _save(tmp_path, "e1", "a", [1] * 80 + [0] * 20, 1)
    rec = _save(tmp_path, "e2", "b", [1] * 85 + [0] * 15, 2, errors={99})
    (p,) = ds.paired_with_others(tmp_path, rec)["paired"]
    assert p["rows"] == 99 and p["ungraded_here"] == 1 and p["ungraded_there"] == 0
    assert "(1 row ungraded here: left out)" in ds.paired_said({"paired": [p]})


def test_different_answer_settings_are_paired_and_said(tmp_path):
    _save(tmp_path, "e1", "a", [1, 0, 1], 1, inference={"max_tokens": 512})
    rec = _save(tmp_path, "e2", "b", [1, 1, 1], 2, inference={"max_tokens": 2048})
    (p,) = ds.paired_with_others(tmp_path, rec)["paired"]
    assert "max_tokens 2048" in p["settings"] and "max_tokens 512" in p["settings"]


def test_nothing_to_pair_says_nothing(tmp_path):
    assert ds.paired_with_others(tmp_path, _save(tmp_path, "e1", "base", [1], 1)) == {}
    _save(tmp_path, "e0", "base", [1], 0, split="heldout", sha="x")
    assert ds.paired_with_others(tmp_path, _save(tmp_path, "e2", "base", [0], 2)) == {}  # the same model


def test_the_scorer_check_reports_how_the_grader_treats_case_and_spacing_and_never_rules():
    from opentrain.evals.graders import variants

    cases = [("r1", "q", "Paris"), ("r2", "q", "New York"), ("r3", "q", "42")]
    exact = variants({"type": "exact"}, cases)
    assert exact["reference"] == "3/3 pass" and exact["controls"].startswith("empty and wrong answers fail")
    assert "case changed" in exact and "spacing changed" in exact  # reported, whatever the task's rule is
    strict = variants({"type": "regex", "ignore_case": False}, cases)  # a case-sensitive match of the reference
    assert exact["case changed"] == "2/2 pass" and strict["case changed"] == "0/2 pass"
    assert variants({"type": "judge"}, cases) is None  # a judge costs a call per check: not tried


def test_the_highest_mean_pick_compares_means_over_the_same_rows(tmp_path):
    _save(tmp_path, "e1", "full", [1] * 85 + [0] * 15, 1)
    _save(tmp_path, "e2", "half", [1] * 45 + [0] * 5 + [0] * 50, 2, errors=set(range(50, 100)))  # 90% of 50 graded
    rec = _save(tmp_path, "e3", "me", [1] * 60 + [0] * 40, 3)
    said = ds.paired_said(ds.paired_with_others(tmp_path, rec))
    assert "against the highest-mean other model full (" in said and "half (" not in said
