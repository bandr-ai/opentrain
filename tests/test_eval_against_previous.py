"""A finished eval says how it compares with the last other model on the same data: which conditions differ,
or, when none do, the paired result with a two-sided test, how much of the set it covers, and whether it is
beyond noise or inconclusive. The same for any task: it reads only the
two records."""

from __future__ import annotations

import json

from opentrain.evals import datasets as ds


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


def test_a_one_row_lead_on_a_small_set_is_called_noise(tmp_path):
    _save(tmp_path, "e1", "base", [1] * 11 + [0] * 5, 1)
    rec = _save(tmp_path, "e2", "tuned", [1] * 12 + [0] * 4, 2)
    said = ds.against_previous(tmp_path, rec)
    assert "base (eval_0001_e1)" in said and "16 rows both graded" in said and "1 rows better, 0 worse" in said
    assert "inconclusive" in said and "two-sided p 1.00" in said and "needs ~" in said
    # the gap it saw is the one sized (6 points), never a stand-in size, and what 16 rows can tell apart is said
    assert "observed 6.2-point gap needs ~" in said and "16 rows compared, which tell apart a gap of about" in said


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


def _p(said: str) -> float:
    return float(said.split("two-sided p ")[1].split(":")[0])


def test_one_row_either_way_is_inconclusive_and_swapping_the_models_keeps_the_evidence(tmp_path):
    # the review's case: 15 ties and one changed row. Neither direction is evidence of anything
    _save(tmp_path, "e1", "a", [0] * 16, 1)
    loss = ds.against_previous(tmp_path, _save(tmp_path, "e2", "b", [1] + [0] * 15, 2))
    assert "inconclusive" in loss and "beyond noise" not in loss
    other = tmp_path / "other"
    _save(other, "e1", "b", [1] + [0] * 15, 1)
    gain = ds.against_previous(other, _save(other, "e2", "a", [0] * 16, 2))
    assert "inconclusive" in gain and _p(gain) == _p(loss)  # the same evidence, the sign flipped
    assert "+0.062" in loss and "-0.062" in gain


def test_ties_only_are_inconclusive(tmp_path):
    _save(tmp_path, "e1", "a", [1, 0] * 10, 1)
    said = ds.against_previous(tmp_path, _save(tmp_path, "e2", "b", [1, 0] * 10, 2))
    assert "inconclusive" in said and "0 rows better, 0 worse" in said and _p(said) == 1.0


def test_clear_gains_and_clear_losses_read_the_same_way_round(tmp_path):
    _save(tmp_path, "e1", "a", [0] * 100, 1)
    up = ds.against_previous(tmp_path, _save(tmp_path, "e2", "b", [1] * 40 + [0] * 60, 2))
    other = tmp_path / "o"
    _save(other, "e1", "b", [1] * 40 + [0] * 60, 1)
    down = ds.against_previous(other, _save(other, "e2", "a", [0] * 100, 2))
    assert "a gain beyond noise" in up and "a loss beyond noise" in down and _p(up) == _p(down) < 0.05


def test_continuous_scores_where_most_rows_win_but_the_mean_falls_say_so(tmp_path):
    base = [0.5] * 30
    cand = [0.55] * 20 + [0.0] * 10  # 20 rows a little better, 10 rows much worse
    _save(tmp_path, "e1", "a", base, 1)
    said = ds.against_previous(tmp_path, _save(tmp_path, "e2", "b", cand, 2))
    assert "20 rows better, 10 worse" in said and "yet the mean fell" in said and "-0.133" in said


def test_a_comparison_on_part_of_the_set_says_how_much_it_covers(tmp_path):
    _save(tmp_path, "e1", "a", [0] * 100, 1)
    rec = _save(tmp_path, "e2", "b", [1] * 100, 2, errors=set(range(20, 100)))  # 80 rows errored
    said = ds.against_previous(tmp_path, rec)
    assert "covers only 20 of 100 rows" in said and "b graded 20 of 100" in said and "a 100 of 100" in said
    other = tmp_path / "o"
    _save(other, "e1", "a", [0] * 100, 1)
    assert "covers only" not in ds.against_previous(other, _save(other, "e2", "c", [1] * 100, 2))


def test_no_overlap_and_no_other_model(tmp_path):
    _save(tmp_path, "e1", "a", [1, 1], 1, errors={0, 1})
    said = ds.against_previous(tmp_path, _save(tmp_path, "e2", "b", [1, 1], 2))
    assert "not comparable" in said and "none graded in both" in said
    assert ds.against_previous(tmp_path / "x", _save(tmp_path / "x", "e1", "a", [1], 1)) is None


def test_a_version_is_also_read_against_the_untrained_model_and_many_tries_are_flagged(tmp_path):
    _save(tmp_path, "e1", "org/Base-4B", [0] * 50, 1)
    for i, v in enumerate(("v1", "v2", "v3")):
        _save(tmp_path, f"e{i + 2}", v, [1] * (5 + i) + [0] * (45 - i), i + 2)
    said = ds.against_previous(tmp_path, _save(tmp_path, "e9", "v4", [1] * 30 + [0] * 20, 9))
    assert said.startswith("Against v3 (") and "Against the untrained org/Base-4B (" in said
    assert "3 other versions were read" in said and "held-out gate decides" in said


def test_the_scorer_check_reports_how_the_grader_treats_case_and_spacing_and_never_rules():
    from opentrain.evals.graders import variants

    cases = [("r1", "q", "Paris"), ("r2", "q", "New York"), ("r3", "q", "42")]
    exact = variants({"type": "exact"}, cases)
    assert exact["reference"] == "3/3 pass" and exact["controls"].startswith("empty and wrong answers fail")
    assert "case changed" in exact and "spacing changed" in exact  # reported, whatever the task's rule is
    strict = variants({"type": "regex", "ignore_case": False}, cases)  # a case-sensitive match of the reference
    assert exact["case changed"] == "2/2 pass" and strict["case changed"] == "0/2 pass"
    assert variants({"type": "judge"}, cases) is None  # a judge costs a call per check: not tried
