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


def _verb(name, actions):
    return {"name": name, "description": "", "schema": {"properties": {"action": {"enum": actions}}}}


def test_an_outside_agent_gets_honest_labels():
    """Outside OpenTrain the user's own permission modes apply: a read-only label would skip their prompt (Codex
    writes mode) and let Claude Code repeat a launch. Only a tool whose every action reads is read-only."""
    ro, meta = bridge.labels(_verb("run", ["ladder", "dataset", "build", "train", "sample", "rl", "prompt",
                                           "command", "help"]))
    assert ro == {"readOnlyHint": False, "destructiveHint": True}
    assert meta == {"anthropic/requiresUserInteraction": True}
    ro, meta = bridge.labels(_verb("data", ["show", "label", "help"]))  # mixed: writing, but not every call asks
    assert ro == {"readOnlyHint": False, "destructiveHint": True} and meta == {}
    assert bridge.labels(_verb("data", ["list", "show", "help"])) == ({"readOnlyHint": True}, {})
    assert bridge.labels(_verb("artifact", ["make", "list"]))[0] == {"readOnlyHint": False, "destructiveHint": False}
    assert bridge.labels({"name": "skill", "description": "", "schema": {}}) == ({"readOnlyHint": True}, {})

    b = bridge.Bridge.__new__(bridge.Bridge)
    b.outside, b.session = True, ""
    b.client = type("C", (), {"get": lambda self, path: [_verb("run", ["train"]), _verb("jobs", ["list"])]})()
    tools = {t["name"]: t for t in b.tools()}
    assert tools["run"]["annotations"]["destructiveHint"] and tools["run"]["_meta"]
    assert tools["jobs"]["annotations"] == {"readOnlyHint": True} and "_meta" not in tools["jobs"]


def test_the_clis_own_call_id_is_passed_on():
    """What the CLIs send (2026-12-16, from a throwaway server): Claude Code its tool_use id, Codex its item id."""
    assert bridge.call_id({"_meta": {"claudecode/toolUseId": "toolu_1", "progressToken": 2}}) == "toolu_1"
    assert bridge.call_id({"_meta": {"callId": "exec-1", "itemId": "ctc_1"}}) == "ctc_1"
    assert bridge.call_id({"name": "x"}) == ""


def test_a_replayed_launch_runs_once(live):
    """Claude Code repeats a read-only call that was in flight when its MCP connection dropped, and every tool is
    read-only to it: the same launch must not start two runs. Its result comes back instead, said to be one."""
    import threading
    import time

    from opentrain.kernel.tool import Tool, schema

    ran = []

    def launch(ctx, steps=1):
        ran.append(steps)
        time.sleep(0.5)
        return f"started run {len(ran)}"

    p = live.hub.project(live.proj)
    p.services["tools"].add(Tool("job_start", "Start a run.", schema({"steps": {"type": "integer"}}), launch,
                                 permission=lambda a: []))
    c = live.client(live.proj)
    body = {"name": "job_start", "input": {"steps": 3}, "repeat_id": "toolu_A"}
    outs = []
    threads = [threading.Thread(target=lambda: outs.append(c.post("/api/outside/call", body)["output"]))
               for _ in range(2)]
    for t in threads:
        t.start()
        time.sleep(0.1)
    for t in threads:
        t.join()
    assert ran == [3]
    assert sorted(outs)[0] == "Same call as one made 0 s ago; returning its result, nothing ran twice.\n\nstarted run 1"
    assert sorted(outs)[1] == "started run 1"
    # through the bridge without a call id: the same operation and arguments again soon after is the same call
    mcp = {"name": "job_start", "input": {"steps": 4}, "via_mcp": True}
    assert c.post("/api/outside/call", mcp)["output"] == "started run 2"
    again = c.post("/api/outside/call", mcp)["output"]
    assert again.startswith("Same call as one made") and again.endswith("started run 2") and ran == [3, 4]
    # a new call id is a new call, and so is a call not made through the bridge (the ot CLI)
    assert c.post("/api/outside/call", {**mcp, "repeat_id": "toolu_B"})["output"] == "started run 3"
    assert c.post("/api/outside/call", {"name": "job_start", "input": {"steps": 4}})["output"] == "started run 4"


def test_a_failed_call_can_be_made_again():
    import asyncio

    from opentrain.kernel.loop import Repeats
    from opentrain.kernel.tool import ToolResult

    r, n = Repeats(), []

    async def fails():
        n.append(1)
        return ToolResult("no key", metadata={"error": True})

    key = Repeats.key("ses", "job_start", {}, "")
    assert Repeats.key("ses", "jobs", {}, "") is None and Repeats.key("ses", "job_start", {}, None) is None
    asyncio.run(r.once(key, fails))
    asyncio.run(r.once(key, fails))
    assert len(n) == 2


def test_every_operation_is_costly_read_or_a_cheap_write():
    """A new operation must be sorted, or a costly one would run twice on a replay (``Repeats`` checks ``COSTLY``)."""
    from opentrain.ot import CHEAP_WRITES, COSTLY, HELP, READS, VERBS

    ops = {o for _, acts in VERBS.values() for a, o in acts.items() if a != HELP}
    assert not COSTLY & READS and not COSTLY & CHEAP_WRITES and not READS & CHEAP_WRITES
    assert ops - COSTLY - READS - CHEAP_WRITES == set()
