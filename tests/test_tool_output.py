"""Long tool results: the agent sees the head and the tail, and the whole output is saved where it can read it
back, so a long result costs context once and nothing in its middle is lost."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from opentrain.kernel.tool import MAX_OUTPUT, READ_LINE, Tool, ToolContext, clip, run, schema


def _ctx(tmp_path: Path) -> ToolContext:
    project = SimpleNamespace(state=tmp_path / "state", services={}, directory=tmp_path)
    return ToolContext(project=project, session_id="ses_1", message_id="msg_1", call_id="call/1", agent=None)


def test_a_long_result_is_saved_whole_and_the_inline_part_says_where(tmp_path):
    text = "".join(f"line {i}\n" for i in range(20_000))
    tool = Tool("big", "Print a lot.", schema(), lambda ctx: text)
    res = asyncio.run(run(tool, _ctx(tmp_path), {}))
    out = res.output
    saved = tmp_path / "state" / "tool-output" / "ses_1" / "call_1.txt"
    assert saved.read_text() == text  # nothing lost
    assert str(saved) in out and "`read` it" in out and "20001 lines" in out
    assert res.metadata["full_output"] == str(saved)  # the chat's dropdown shows the whole of it
    assert out.startswith("line 0\n") and out.rstrip().endswith("line 19999")
    assert len(out) < MAX_OUTPUT + 400  # the inline part is as long as before


def test_a_short_result_is_not_saved(tmp_path):
    tool = Tool("small", "Print a little.", schema(), lambda ctx: {"ok": True})
    out = asyncio.run(run(tool, _ctx(tmp_path), {})).output
    assert '"ok": true' in out and not (tmp_path / "state" / "tool-output").exists()


def test_without_a_state_folder_the_result_is_clipped_as_before():
    text = "x" * (MAX_OUTPUT * 2)
    assert "characters cut" in clip(text) and len(clip(text)) < MAX_OUTPUT + 100


def test_a_result_is_saved_exactly_and_a_line_too_long_for_read_is_said(tmp_path):
    """Review of #166: lines broken at 1000 characters made a saved JSON with a long string unparseable."""
    rows = [{"id": i, "text": "y" * 50} for i in range(2000)] + [{"id": "long", "text": "q" * 40_000}]
    out = asyncio.run(run(Tool("j", "J.", schema(), lambda ctx: rows), _ctx(tmp_path), {})).output
    whole = (tmp_path / "state" / "tool-output" / "ses_1" / "call_1.txt").read_text()
    assert json.loads(whole) == rows
    assert f"`read` shows {READ_LINE} of a line, so parse that one in the shell" in out
    flat = "z" * (MAX_OUTPUT + 7)
    out = asyncio.run(run(Tool("s", "S.", schema(), lambda ctx: flat), _ctx(tmp_path), {})).output
    assert (tmp_path / "state" / "tool-output" / "ses_1" / "call_1.txt").read_text() == flat
    short = "\n".join(["w" * 100] * 400)
    out = asyncio.run(run(Tool("t", "T.", schema(), lambda ctx: short), _ctx(tmp_path), {})).output
    assert "saved, exactly" in out and "shell" not in out


def test_the_web_ui_gets_the_whole_output_of_its_own_chat_only(live):
    from opentrain.app.client import ClientError

    c = live.client(live.proj)
    sid = c.post("/api/session", {})["id"]
    p = live.hub.project(live.proj)
    f = Path(p.state) / "tool-output" / sid / "call_1.txt"
    f.parent.mkdir(parents=True)
    f.write_text("all of it")
    part = p.store.create("part", {"session_id": sid, "message_id": "m", "type": "tool",
                                   "tool": {"name": "shell", "state": "completed", "metadata": {"full_output": str(f)}}})
    assert c.get(f"/api/session/{sid}/part/{part['id']}/output") == {"output": "all of it"}
    with pytest.raises(ClientError):
        c.get(f"/api/session/other/part/{part['id']}/output")
    outside = p.store.create("part", {"session_id": sid, "message_id": "m", "type": "tool",
                                      "tool": {"name": "shell", "metadata": {"full_output": str(live.proj)}}})
    with pytest.raises(ClientError):
        c.get(f"/api/session/{sid}/part/{outside['id']}/output")


def test_an_agent_without_read_is_told_to_narrow_the_call(tmp_path):
    """The recipe agent has no `read` or `grep`: pointing it at the saved file was advice it could not follow."""
    ctx = _ctx(tmp_path)
    async def allowed(*a, **kw):
        pass

    ctx.project.services["permissions"] = SimpleNamespace(hidden=lambda agent, tool: tool in ("read", "grep"),
                                                          assert_allowed=allowed)
    out = asyncio.run(run(Tool("big", "B.", schema(), lambda ctx: "v" * (MAX_OUTPUT * 2)), ctx, {})).output
    assert "make the call again narrower" in out and "`read`" not in out and "tool-output" not in out


def test_a_huge_result_is_saved_cut_and_says_so(tmp_path, monkeypatch):
    from opentrain.kernel import tool

    monkeypatch.setattr(tool, "SPILL_MAX", 60_000)
    res = asyncio.run(run(Tool("big", "B.", schema(), lambda ctx: "h" * 50_000 + "t" * 50_000), _ctx(tmp_path), {}))
    whole = Path(res.metadata["full_output"]).read_text()
    assert whole.startswith("h" * 40_000) and whole.endswith("t" * 20_000)
    assert "[cut at 60000 characters: the result was 100000]" in whole and len(whole) < 60_100


def test_the_web_ui_gets_a_huge_saved_output_cut(live, monkeypatch):
    from opentrain.server import app

    monkeypatch.setattr(app, "PART_OUTPUT_MAX", 10)
    c = live.client(live.proj)
    sid = c.post("/api/session", {})["id"]
    p = live.hub.project(live.proj)
    f = Path(p.state) / "tool-output" / sid / "call_1.txt"
    f.parent.mkdir(parents=True)
    f.write_text("0123456789abcdef")
    part = p.store.create("part", {"session_id": sid, "message_id": "m", "type": "tool",
                                   "tool": {"name": "shell", "state": "completed", "metadata": {"full_output": str(f)}}})
    out = c.get(f"/api/session/{sid}/part/{part['id']}/output")["output"]
    assert out.startswith("0123456789\n") and "abcdef" not in out and "(16 bytes)" in out
