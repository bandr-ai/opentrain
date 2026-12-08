"""The before/after page finds the base model's scores where the evaluator saved them (#15)."""

from __future__ import annotations

from opentrain.app.artifacts import eval_comparison
from opentrain.evals.evaluator import Evaluator
from opentrain.evals.gate import Score
from opentrain.evals.scores import full_name, path


def test_comparison_reads_the_base_scores_the_evaluator_saved(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "Trainfile").write_text("goal  x\nbase model   Qwen/Qwen3.8-27B\n")
    state = proj / ".opentrain"
    ev = Evaluator(state, cap=8)
    base = full_name(state, "base")
    assert base == "base:Qwen/Qwen3.8-27B"
    ev.save_scores(base, [Score("t1", False, 10.0, 100), Score("t2", True, 12.0, 120)])
    ev.save_scores("v1", [Score("t1", True, 9.0, 90), Score("t2", True, 11.0, 80)])
    assert path(state, "base").exists()
    page = eval_comparison(state, before="base", after="v1")
    assert "1 more" in page["blocks"][0]["text"] or "fixes" in page["summary"] or "passes 2/2" in page["summary"]
    assert page["summary"].startswith("v1 passes 2/2") and "base 1/2" in page["summary"]
