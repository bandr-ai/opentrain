"""The data summary counts what is in the file, and export ships the chat's own training set."""

from __future__ import annotations

import json

from opentrain import trainfile
from opentrain.export import export
from opentrain.runspace import training_set
from opentrain.service import RunService


def _ex(user: str) -> dict:
    return {"messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": [{"type": "text", "text": user}]},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c0", "type": "function", "function": {"name": "edit", "arguments": json.dumps({"path": "a.py"})}}]},
        {"role": "tool", "tool_call_id": "c0", "content": "ok"},
        {"role": "assistant", "content": "done"}]}


def test_dedup_never_makes_the_teacher_count_negative(tmp_path):
    state = tmp_path / ".opentrain"
    (state / "traces").mkdir(parents=True)
    rows = [_ex("fix the parser"), _ex("fix the parser")]  # two trace rows, one after dedup
    (state / "traces" / "examples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    srv = RunService(state, "trainer", None, trainfile.parse("trainer  fake"))

    out = srv.t_data_build()

    assert out["examples"] == 1
    assert (out["from_teacher"], out["from_traces"], out["from_public"]) == (0, 1, 0)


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
