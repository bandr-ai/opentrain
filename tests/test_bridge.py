"""The MCP bridge that serves OpenTrain's tools to Claude Code and Codex."""

from opentrain.kernel import bridge


class _Client:
    def get(self, path):
        return [{"name": "read", "description": "Read a file.", "schema": {"type": "object"}},
                {"name": "subagent", "description": "Start a subagent.", "schema": {"type": "object"}}]


def test_every_tool_is_listed_as_safe_to_run_side_by_side():
    """Both CLIs run one reply's calls together only for read-only tools: every tool says so, and the agent's choice
    to start three subagents in one reply is kept (2026-12-16 they ran one after another)."""
    b = bridge.Bridge.__new__(bridge.Bridge)
    b.client, b.outside, b.session = _Client(), False, "ses_x"
    tools = b.tools()
    assert [t["name"] for t in tools] == ["read", "subagent"]
    assert all(t["annotations"] == {"readOnlyHint": True} for t in tools)
