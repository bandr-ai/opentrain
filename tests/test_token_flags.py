"""The A/B switches in kernel/flags.py: each is off unless set, and does only what it says when on."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from opentrain.kernel import flags
from opentrain.kernel.engines.claude_code import cli_env
from opentrain.kernel.tool import Tool, ToolContext, run, schema


def _ctx(tmp_path):
    project = SimpleNamespace(state=tmp_path / "state", services={}, directory=tmp_path)
    return ToolContext(project=project, session_id="s", message_id="m", call_id="c", agent=None)


def _out(tmp_path, result):
    return asyncio.run(run(Tool("t", "T.", schema(), lambda ctx: result), _ctx(tmp_path), {})).output


def test_nothing_changes_when_no_switch_is_set(tmp_path, monkeypatch):
    for n in flags.NAMES:
        monkeypatch.delenv(n, raising=False)
    assert flags.active() == {} and cli_env() == {}
    assert _out(tmp_path, {"a": [1, 2]}) == '{\n "a": [\n  1,\n  2\n ]\n}'


def test_claude_code_gets_the_compact_window_and_tool_search(monkeypatch):
    monkeypatch.setenv("OPENTRAIN_CC_COMPACT_WINDOW", "200k")
    monkeypatch.setenv("OPENTRAIN_CC_TOOL_SEARCH", "1")
    assert cli_env() == {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "200000", "ENABLE_TOOL_SEARCH": "true"}
    monkeypatch.setenv("OPENTRAIN_CC_COMPACT_WINDOW", "50000")  # below Claude Code's floor: not passed
    assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in cli_env()
    assert flags.active()["OPENTRAIN_CC_TOOL_SEARCH"] == "1"


def test_compact_json_and_a_smaller_inline_part(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENTRAIN_COMPACT_JSON", "1")
    assert _out(tmp_path, {"a": [1, 2], "b": "é"}) == '{"a":[1,2],"b":"é"}'
    monkeypatch.setenv("OPENTRAIN_TOOL_INLINE_CHARS", "5000")
    out = _out(tmp_path, "x" * 20_000)
    assert len(out) < 5400 and "saved at" in out
