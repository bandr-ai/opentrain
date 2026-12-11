"""The data summary counts what is in the file, and export ships the chat's own training set."""

from __future__ import annotations

import json

from opentrain.data.export import export
from opentrain.kernel import trainfile
from opentrain.kernel.runspace import training_set
from opentrain.recipes.service import RunService


def _ex(user: str) -> dict:
    return {"messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": [{"type": "text", "text": user}]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c0", "type": "function", "function": {"name": "edit", "arguments": json.dumps({"path": "a.py"})}}]},
        {"role": "tool", "tool_call_id": "c0", "content": "ok"},
        {"role": "assistant", "content": "done"}],
        "meta": {"trace": "t", "request": "0", "outcome": {"changed_code": True, "checks": "passed", "ended_well": True}}}


def test_dedup_never_makes_the_teacher_count_negative(tmp_path):
    state = tmp_path / ".opentrain"
    (state / "traces").mkdir(parents=True)
    rows = [_ex("fix the parser"), _ex("fix the parser")]  # two trace rows, one after dedup
    (state / "traces" / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    srv = RunService(state, "trainer", None, trainfile.parse("trainer  fake"))

    out = srv.t_data_build()

    assert out["examples"] == 1
    assert (out["from_teacher"], out["from_traces"], out["from_public"]) == (0, 1, 0)


def test_data_build_reports_shares_and_public_sources_and_the_mix_decides(tmp_path):
    state = tmp_path / ".opentrain"
    (state / "traces").mkdir(parents=True)
    (state / "traces" / "examples.jsonl").write_text(json.dumps(_ex("fix the parser")) + "\n")
    (state / "traces" / "public-o__trajs.jsonl").write_text(
        "".join(json.dumps(_ex(f"public task {i}")) + "\n" for i in range(3)))
    (state / "traces" / "public-o__trajs.json").write_text(json.dumps(
        {"dataset": "o/trajs", "license": "CC-BY-4.0", "models": {"claude-opus-4-7": 3},
         "model_output_terms": "outputs may be subject to the model provider's terms"}))
    srv = RunService(state, "trainer", None, trainfile.parse("trainer  fake"))

    without = srv.t_data_build()  # no weight for public in the recipe: imported, shown, not trained on
    assert without["from_public"] == 0 and without["shares"] == {"traces": 1.0}
    assert without["public_sources"][0]["license"] == "CC-BY-4.0" and "public_note" in without

    mixed = srv.t_data_build(recipe={"mix": {"traces": 1, "public": 1}})  # the agent chose a share
    assert mixed["from_public"] == 1 and mixed["shares"] == {"traces": 0.5, "public": 0.5}
    assert mixed["public_sources"][0]["model_output_terms"] and "public_note" not in mixed


def test_export_ships_the_chats_own_training_set(tmp_path):
    state = tmp_path / ".opentrain"
    data, manifest = training_set(state, "run-1")
    data.parent.mkdir(parents=True)
    data.write_text('{"messages": []}\n{"messages": []}\n')
    manifest.write_text(json.dumps({"tasks": []}))

    assert export(state, tmp_path / "no-run")["counts"]["train_records"] == 0  # the project has no set of its own
    m = export(state, tmp_path / "chat", run_id="run-1")
    assert m["counts"]["train_records"] == 2 and m["files"]["train.jsonl"]
    assert (tmp_path / "chat" / "train.jsonl").read_text() == data.read_text()
