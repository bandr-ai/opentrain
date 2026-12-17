"""Coverage of a visible target (dev) set by a training set: what is missing, how much to add, nothing sealed read."""

from __future__ import annotations

import types

import pytest

from opentrain.data.coverage import coverage
from opentrain.data.datasets import Datasets


def _row(prompt: str, answer: str) -> dict:
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}


def _ctx(tmp_path):
    from opentrain.kernel.project import Project

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    return types.SimpleNamespace(project=p, session_id=sid, agent=types.SimpleNamespace(name="train"))


def test_a_label_missing_from_training_is_named_with_rows_to_add_and_short_labels_flagged():
    labels = ["billing", "refund", "age_limit"]
    target = [_row(f"request {i} about thing {i}", labels[i % 3]) for i in range(30)]
    train = [_row(f"train {i} about thing {i}", labels[i % 2]) for i in range(40)]  # no age_limit
    out = coverage(train, target)
    lab = out["labels"]
    assert lab["missing_from_train"] == ["age_limit"] and lab["target_labels"] == 3
    row = next(r for r in lab["per_label"] if r["label"] == "age_limit")
    assert row["short"] and row["target_rows"] == 10 and row["train_rows"] == 0
    says = " ".join(out["suggestions"])
    assert "'age_limit'" in says and "min_chars" in says
    assert "add about 20 training rows answered 'age_limit'" in says  # 20/(40+20) = one third, the target's share


def test_long_target_prompts_training_lacks_are_an_under_covered_bin():
    target = [_row("word " * (5 if i % 2 else 200), "ok") for i in range(20)]
    train = [_row("word " * 5, "ok") for _ in range(20)]
    out = coverage(train, target)
    gaps = [b for b in out["prompt_length_bins"] if b["under_covered"]]
    assert gaps and gaps[0]["words"].endswith("-200") and gaps[0]["train_rows"] == 0
    assert any("prompt is" in s and "200 words" in s for s in out["suggestions"])
    assert out["rows"] == {"train": 20, "target": 20, "train_answered": 20, "target_answered": 20}
    assert "labels" not in out  # one answer is not a label set


def test_a_matching_training_set_reports_no_gap():
    rows = [_row(f"question number {i} " + "x " * (i % 7), f"answer {i}") for i in range(30)]
    out = coverage(rows, rows)
    assert out["suggestions"] == ["no gap found: training covers the target's lengths and labels"]


def test_the_tool_reads_visible_rows_only_and_refuses_an_all_sealed_target(tmp_path):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.data import dataset_coverage

    ctx = _ctx(tmp_path)
    ds = Datasets(ctx.project.state)
    ds.add("train", [{"prompt": f"p{i} hello", "completion": "a" if i % 2 else "b"} for i in range(30)], heldout=0)
    ds.add("dev", [{"prompt": f"d{i} hello", "completion": "abc"[i % 3]} for i in range(30)], heldout=0)
    ds.add("bench", [{"prompt": f"s{i} secret", "completion": "zzz_sealed"} for i in range(10)], heldout=1)
    out = dataset_coverage(ctx, "train", "dev")
    assert out["labels"]["missing_from_train"] == ["c"] and "sealed" in out["note"]
    with pytest.raises(ToolError, match="sealed"):
        dataset_coverage(ctx, "train", "bench")
    with pytest.raises(ToolError, match="no dataset 'nope'"):  # unknown, not "sealed"
        dataset_coverage(ctx, "train", "nope")
    with pytest.raises(ToolError, match="no dataset 'nope'"):
        dataset_coverage(ctx, "nope", "dev")


def test_an_empty_training_set_asks_for_rows_rather_than_adding_zero():
    target = [_row(f"q {i}", "abc"[i % 3]) for i in range(9)]
    out = coverage([], target)
    assert out["suggestions"] == ["training has no visible rows; add rows like the target's (9 visible) before "
                                  "comparing coverage"]


def test_coverage_is_a_discoverable_free_data_action():
    from opentrain.kernel.tools.data import tools
    from opentrain.ot import COSTLY, READS, VERBS

    assert "dataset_coverage" in {t.name for t in tools()}
    assert VERBS["data"][1]["coverage"] == "dataset_coverage"
    assert "dataset_coverage" in READS and "dataset_coverage" not in COSTLY
