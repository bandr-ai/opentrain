"""Long tool results: the agent sees the head and the tail, and the whole output is saved where it can read it
back, so a long result costs context once and nothing in its middle is lost."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from opentrain.kernel.tool import MAX_OUTPUT, Tool, ToolContext, clip, run, schema


def _ctx(tmp_path: Path) -> ToolContext:
    project = SimpleNamespace(state=tmp_path / "state", services={}, directory=tmp_path)
    return ToolContext(project=project, session_id="ses_1", message_id="msg_1", call_id="call/1", agent=None)


def test_a_long_result_is_saved_whole_and_the_inline_part_says_where(tmp_path):
    text = "".join(f"line {i}\n" for i in range(20_000))
    tool = Tool("big", "Print a lot.", schema(), lambda ctx: text)
    out = asyncio.run(run(tool, _ctx(tmp_path), {})).output
    saved = tmp_path / "state" / "tool-output" / "ses_1" / "call_1.txt"
    assert saved.read_text() == text  # nothing lost
    assert str(saved) in out and "`read` it" in out
    assert out.startswith("line 0\n") and out.rstrip().endswith("line 19999")
    assert len(out) < MAX_OUTPUT + 400  # the inline part is as long as before


def test_a_short_result_is_not_saved(tmp_path):
    tool = Tool("small", "Print a little.", schema(), lambda ctx: {"ok": True})
    out = asyncio.run(run(tool, _ctx(tmp_path), {})).output
    assert '"ok": true' in out and not (tmp_path / "state" / "tool-output").exists()


def test_without_a_state_folder_the_result_is_clipped_as_before():
    text = "x" * (MAX_OUTPUT * 2)
    assert "characters cut" in clip(text) and len(clip(text)) < MAX_OUTPUT + 100
