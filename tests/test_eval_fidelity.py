"""Evals describe the model faithfully: a row is its whole model input, scores break down by the groups a dataset
names, grader controls try answers from other groups and degenerate ones, rows record where they came from, and
the held-out seal follows the rows, not the dataset's name."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from opentrain.data import datasets as dsm
from opentrain.evals import datasets as evals
from opentrain.evals import graders
from opentrain.evals.overlap import provenance_for_eval, provenance_said
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.tool import ToolError


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def _ctx(tmp_path, state):
    jobs = SimpleNamespace(list=lambda active=True: [])
    return SimpleNamespace(project=SimpleNamespace(state=state, directory=tmp_path, services={"jobs": jobs}),
                           agent=SimpleNamespace(name="data"))


def _tool_row(i, tools, label, answer):
    return {"messages": [{"role": "system", "content": f"You can call: {tools}"},
                         {"role": "user", "content": f"what is the weather in city {i}?"},
                         {"role": "assistant", "content": answer}], "label": label}


# ---------------------------------------------------------------------- R6-4: a row is its whole model input


def test_same_user_words_with_other_tools_are_separate_held_out_rows(tmp_path):
    ds = dsm.Datasets(tmp_path / "state")
    rows = [_tool_row(i, "get_weather", "should_call", "CALL get_weather") for i in range(5)]
    rows += [_tool_row(i, "nothing", "no_call", "I cannot look that up.") for i in range(5)]
    r = ds.add("tools", rows, heldout=1.0)
    assert r["added_heldout"] == 10 and not r["dropped"]
    # the same whole input again is one row per input: dropped, counted and listed with its label
    again = ds.add("tools", [_tool_row(0, "get_weather", "should_call", "CALL other")], heldout=1.0)
    assert again["dropped"] == {"same_input_held_out": 1}
    assert again["dropped_rows"][0]["reason"] == "same_input_held_out"
    assert again["dropped_rows"][0]["meta"] == {"label": "should_call"}
    assert "same_as" not in again["dropped_rows"][0]  # which held-out row it matched stays sealed


def test_model_input_key_covers_system_text_tools_and_turns_while_prompt_key_reads_the_words():
    a = dsm.normalize(_tool_row(1, "get_weather", "x", "a"))
    b = dsm.normalize(_tool_row(1, "nothing", "x", "a"))
    assert dsm.prompt_key(a) == dsm.prompt_key(b)  # contamination: the same words
    assert dsm.model_input_key(a) != dsm.model_input_key(b)  # identity: another input
    c = {**a, "tools": [{"type": "function", "function": {"name": "f"}}]}
    assert dsm.model_input_key(c) != dsm.model_input_key(a)
    assert dsm.model_input_key({**a, "meta": {"label": "y"}, "provenance": {"file": "z"}}) == dsm.model_input_key(a)


def test_a_training_only_import_still_drops_rows_whose_words_are_held_out(tmp_path):
    ds = dsm.Datasets(tmp_path / "state")
    ds.add("d", [_tool_row(1, "get_weather", "should_call", "CALL")], heldout=1.0)
    r = ds.add("d", [_tool_row(1, "nothing", "no_call", "no")], heldout=0.0)
    assert r["dropped"] == {"question_already_held_out": 1} and r["added_train"] == 0


def test_label_fields_beside_messages_and_named_group_fields_are_kept(tmp_path):
    assert dsm.normalize(_tool_row(1, "t", "should_call", "a"))["meta"] == {"label": "should_call"}
    col = {"prompt": "2+2", "completion": "4", "category": "math"}
    assert "category" not in (dsm.normalize(col).get("meta") or {})
    assert dsm.normalize(col, keep=["category"])["meta"] == {"category": "math"}
    ds = dsm.Datasets(tmp_path / "state")
    ds.add("m", [col], heldout=0.0, group_by=["category"])
    assert ds.meta("m")["group_by"] == ["category"] and ds.rows("m")[0]["meta"] == {"category": "math"}


# ---------------------------------------------------------------------- R6-7a: scores per group


def _grouped(state, name="g"):
    ds = dsm.Datasets(state)
    rows = [{"prompt": f"q{i}", "completion": "done", "kind": "easy"} for i in range(4)]
    rows += [{"prompt": f"h{i}", "completion": "other", "kind": "hard"} for i in range(4)]
    ds.add(name, rows, heldout=1.0, group_by=["kind"])
    ds.update_meta(name, grader={"type": "exact"})
    return ds


def test_every_eval_reports_pass_rate_and_mean_per_group(tmp_path):
    state = tmp_path / "state"
    _grouped(state)
    ScriptedProvider.register("ans", [])  # answers "done"
    rec = evals.run(state, tmp_path, "g", "scripted/ans")
    groups = rec["summary"]["groups"]["kind"]
    assert groups["easy"] == {"rows": 4, "graded": 4, "passed": 4, "pass_rate": 1.0, "mean_score": 1.0}
    assert groups["hard"]["passed"] == 0 and groups["hard"]["pass_rate"] == 0.0
    assert rec["summary"]["pass_rate"] == 0.5  # the whole-set number is still there
    assert all(r["groups"]["kind"] in ("easy", "hard") for r in rec["rows"])
    assert "by kind: easy 4/4 passed" in evals.groups_line(rec["summary"]["groups"])


def test_a_comparison_shows_the_change_per_group():
    def rec(target, easy, hard):
        rows = [{"id": f"e{i}", "score": easy, "passed": easy == 1.0, "groups": {"kind": "easy"}} for i in range(5)]
        rows += [{"id": f"h{i}", "score": hard, "passed": hard == 1.0, "groups": {"kind": "hard"}} for i in range(5)]
        return {"id": f"eval_{target}", "target": target, "split": "heldout", "grader": {"type": "exact"},
                "heldout_sha": "x", "rows": rows, "summary": {"rows": 10, "cost_usd": 0.0}}

    # the mean holds still while one group falls and the other rises
    line = evals.compare_paired(rec("v2", 0.0, 1.0), rec("base", 1.0, 0.0))
    assert "+0.000 mean" in line
    assert "easy 1.000 -> 0.000 (-1.000, 5 rows)" in line and "hard 0.000 -> 1.000 (+1.000, 5 rows)" in line


# ---------------------------------------------------------------------- R6-7b: grader controls


def test_controls_report_an_answer_from_another_group_and_an_echoed_prompt_passing(tmp_path):
    (tmp_path / "reward.py").write_text(
        "def reward(prompt, answer, reference):\n"
        "    return 1.0 if answer.strip() == (reference or '').strip() or answer.strip().endswith('?') else 0.0\n")
    rows = [{"messages": [{"role": "user", "content": f"weather in town {i}?"},
                          {"role": "assistant", "content": "CALL get_weather"}], "label": "should_call"}
            for i in range(3)]
    rows += [{"messages": [{"role": "user", "content": "weather?"},
                           {"role": "assistant", "content": "Which city?"}], "label": "should_ask"}]
    state = tmp_path / "state"
    ds = dsm.Datasets(state)
    ds.add("t", rows, heldout=0.0, group_by=["label"])
    from opentrain.kernel.tools.data import dataset_edit

    out = dataset_edit(_ctx(tmp_path, state), "t", grader={"type": "python", "path": "reward.py"})
    seen = out["grader_controls"]
    assert graders.CROSS_GROUP in seen and "label=should_call, given a label=should_ask row's reference" in seen
    assert "passes the prompt echoed back" in seen  # the prompts end in "?"
    assert ds.meta("t")["grader"]["type"] == "python"  # facts, never a refusal


def test_control_findings_without_groups_are_as_before():
    found = graders.control_findings({"type": "exact"}, [("r1", "p1", "a"), ("r2", "p2", "b")])
    assert found == {}


# ---------------------------------------------------------------------- item 10: the seal follows the rows


def test_the_same_held_out_rows_under_a_new_name_carry_their_seal_and_history(tmp_path, monkeypatch):
    from opentrain.kernel.tools.data import _heldout_slot_free, dataset_edit

    state = tmp_path / "state"
    ctx = _ctx(tmp_path, state)
    rows = [{"prompt": f"say {i}", "completion": "done"} for i in range(6)]
    ds = dsm.Datasets(state)
    ds.add("first", rows, heldout=1.0)
    ds.update_meta("first", grader={"type": "exact"})
    ScriptedProvider.register("ans", [])
    evals.run(state, tmp_path, "first", "scripted/ans")
    ds.add("second", list(reversed(rows)), heldout=1.0)  # the same rows, another name and order
    assert ds.heldout_content("second") == ds.heldout_content("first")
    assert evals.twins(state, "second") == ["first"] and evals.heldout_evaluated(state, "second")
    with pytest.raises(ToolError) as exc:
        dataset_edit(ctx, "second", grader={"type": "contains"})
    msg = str(exc.value)
    assert "scored in 1 held-out evals (first 1 times)" in msg and "exact" in msg
    assert "new dataset" not in msg  # the bypass is not suggested
    monkeypatch.setenv("OPENTRAIN_HELDOUT_EVALS", "1")
    with pytest.raises(ToolError, match="already has 1 held-out evals"):
        _heldout_slot_free(ctx, "second", "scripted/ans")  # the looks on "first" count
    ds.add("third", rows[:5], heldout=1.0)  # other rows: their own seal
    assert not evals.heldout_evaluated(state, "third")


def test_an_eval_states_how_often_its_rows_were_scored_before(tmp_path):
    state = tmp_path / "state"
    _grouped(state)
    ScriptedProvider.register("ans", [])
    first = evals.run(state, tmp_path, "g", "scripted/ans")
    assert "scored_before" not in first["summary"]
    second = evals.run(state, tmp_path, "g", "scripted/ans")
    assert second["summary"]["scored_before"]["evals"] == 1


# ---------------------------------------------------------------------- R6-10b: provenance as facts


def test_rows_record_their_source_and_an_eval_states_what_it_shares_with_training(tmp_path):
    state = tmp_path / "state"
    ds = dsm.Datasets(state)
    ds.add("d", [{"prompt": f"t{i}", "completion": "a"} for i in range(3)], heldout=0.0,
           source={"file": "data.jsonl", "rows": 3})
    ds.add("d", [{"prompt": f"e{i}", "completion": "a"} for i in range(2)], heldout=1.0,
           source={"file": "data.jsonl"})
    ds.add("d", [{"prompt": "g0", "completion": "a"}], heldout=0.0,
           source={"agent": "train", "generated": "rows", "teacher": "judge/model"})
    assert ds.rows("d")[0]["provenance"] == {"file": "data.jsonl"}
    held = ds.heldout_rows("d")
    tf = tmp_path / "snap" / "train.jsonl"
    tf.parent.mkdir()
    tf.write_text("")
    (tf.parent / "manifest.json").write_text(json.dumps({"dataset": "d", "rows": [r["id"] for r in ds.rows("d")]}))
    rec = {"dataset": "d", "split": "heldout", "rows": [{"id": r["id"]} for r in held]}
    pv = provenance_for_eval(state, rec, {"files": [tf], "text": ""})
    assert pv["shared_sources"] == {"file data.jsonl": 2} and pv["training_labellers"] == ["judge/model"]
    assert pv["shared_labellers"] == []
    assert "2 of the 2 eval rows come from a source the training rows also come from" in provenance_said(pv)


def test_a_train_and_a_test_split_of_one_dataset_are_one_source(tmp_path):
    """RC4 (When2Call train_pref vs test, GSM8K train vs test, HotpotQA...): the provenance compared the whole
    record, split included, and said "no source in common"; and it ran for trained versions only, after training."""
    from opentrain.evals.overlap import at_freeze

    state = tmp_path / "state"
    ds = dsm.Datasets(state)
    ds.add("tr", [{"prompt": f"t{i}", "completion": "a"} for i in range(3)], heldout=0.0,
           source={"hf": "org/set", "config": "default", "split": "train"})
    ds.add("te", [{"prompt": f"e{i}", "completion": "a"} for i in range(2)], heldout=1.0,
           source={"hf": "org/set", "config": "default", "split": "test"})
    line = provenance_said(at_freeze(state, "te"), "this project's training rows")
    assert "same dataset, eval split test, training split train" in line and "no source in common" not in line
