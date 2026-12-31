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


def test_claude_code_is_told_not_to_hide_a_long_result():
    """It puts a result over 50,000 characters in a file the agent cannot open; a search returns up to 80,000, and
    the person's own words come back with a result after a summary."""
    from opentrain.kernel.loop import RETOLD_CHARS
    from opentrain.kernel.tools.research import SEARCH_CHARS

    b = bridge.Bridge.__new__(bridge.Bridge)
    b.client, b.outside, b.session = _Client(), False, "ses_x"
    assert all(t["_meta"]["anthropic/maxResultSizeChars"] > SEARCH_CHARS + RETOLD_CHARS for t in b.tools())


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


def test_a_failed_call_can_be_made_again(tmp_path):
    import asyncio

    from opentrain.kernel.loop import Repeats
    from opentrain.kernel.store import Store
    from opentrain.kernel.tool import ToolResult

    store, n = Store(tmp_path), []

    async def fails():
        n.append(1)
        return ToolResult("no key", metadata={"error": True})

    key = Repeats.key("ses", "job_start", {}, "")
    assert Repeats.key("ses", "jobs", {}, "") is None and Repeats.key("ses", "job_start", {}, None) is None
    asyncio.run(Repeats(store).once(key, fails))
    asyncio.run(Repeats(store).once(key, fails))  # after a restart too
    assert len(n) == 2 and store.find("repeat") == []


def test_a_call_is_remembered_across_a_server_restart(tmp_path):
    """Claude Code may replay a call that was in flight when the server went down: it must not run again."""
    import asyncio

    from opentrain.kernel.loop import RESTARTED_CALL, Repeats
    from opentrain.kernel.store import Store
    from opentrain.kernel.tool import ToolResult

    ran = []

    async def launch():
        ran.append(1)
        return ToolResult(f"started run {len(ran)}", title="run", metadata={"job_id": "job_1"})

    done, cut = Repeats.key("ses", "job_start", {}, "toolu_A"), Repeats.key("ses", "job_start", {}, "toolu_B")
    asyncio.run(Repeats(Store(tmp_path)).once(done, launch))
    Store(tmp_path).create("repeat", {"id": cut, "made": 0.0})  # in flight when the server stopped
    after = Repeats(Store(tmp_path))  # the restarted server's
    again = asyncio.run(after.once(done, launch))
    assert again.output.endswith("started run 1") and again.output.startswith("Same call as one made")
    assert again.metadata == {"job_id": "job_1"} and again.title == "run"
    replay = asyncio.run(after.once(cut, launch))
    assert replay.output == RESTARTED_CALL and replay.metadata["error"]
    assert ran == [1]
    after.window = -1.0  # both past the window: pruned, and the call runs as a new one
    assert asyncio.run(after.once(cut, launch)).output == "started run 2"
    assert [r["id"] for r in Store(tmp_path).find("repeat")] == [cut]


def test_a_call_the_shutdown_cut_off_after_it_began_is_not_run_again(tmp_path):
    """The server stopping cancels a call in flight: once its tool began, a replay after the restart must not run
    it again; one that never began (the agent wrote first, cancelled before it ran) is forgotten as before."""
    import asyncio

    from opentrain.kernel.loop import RESTARTED_CALL, Repeats
    from opentrain.kernel.store import Store
    from opentrain.kernel.tool import ToolResult

    began, waiting = Repeats.key("ses", "job_start", {}, "toolu_A"), Repeats.key("ses", "job_start", {}, "toolu_B")
    stopping = asyncio.Event()
    repeats = Repeats(Store(tmp_path), stopping=stopping.is_set)

    async def cut_off(key, begin):
        async def launch():
            if begin:
                repeats.begin(key)
            await asyncio.sleep(3600)
        t = asyncio.create_task(repeats.once(key, launch))
        await asyncio.sleep(0.01)
        stopping.set()
        t.cancel()
        await asyncio.gather(t, return_exceptions=True)

    asyncio.run(cut_off(began, True))
    asyncio.run(cut_off(waiting, False))
    assert [r["id"] for r in Store(tmp_path).find("repeat")] == [began]
    after, ran = Repeats(Store(tmp_path)), []

    async def again():
        ran.append(1)
        return ToolResult("started")

    assert asyncio.run(after.once(began, again)).output == RESTARTED_CALL and ran == []
    assert asyncio.run(after.once(waiting, again)).output == "started"


def test_a_call_resumed_under_a_new_id_is_told_it_was_interrupted_once(tmp_path):
    """A resumed Claude Code session re-issues the call cut by a restart under a new tool-use id: it is told the
    original was interrupted instead of run; sent again after that, it runs."""
    import asyncio

    from opentrain.kernel.loop import Repeats
    from opentrain.kernel.store import Store
    from opentrain.kernel.tool import ToolResult

    args, ran = {"steps": 4}, []
    same = Repeats.key("ses", "job_start", args, "")
    Store(tmp_path).create("repeat", {"id": Repeats.key("ses", "job_start", args, "toolu_A"), "made": 0.0,
                                      "same": same})  # in flight when the server stopped
    after = Repeats(Store(tmp_path))

    async def launch():
        ran.append(1)
        return ToolResult("started")

    told = asyncio.run(after.once(Repeats.key("ses", "job_start", args, "toolu_B"), launch, same))
    assert "in progress when the server restarted" in told.output and told.metadata["error"] and ran == []
    assert asyncio.run(after.once(Repeats.key("ses", "job_start", args, "toolu_C"), launch, same)).output == "started"


def test_a_cut_call_made_again_an_hour_after_the_restart_is_told_once_then_runs(tmp_path, monkeypatch):
    """A resumed chat may re-issue a cut call long after the restart: it is still told, once, under its own id or a
    new one; the call after that runs."""
    import asyncio

    from opentrain.kernel import loop
    from opentrain.kernel.loop import Repeats
    from opentrain.kernel.store import Store
    from opentrain.kernel.tool import ToolResult

    args, ran = {"steps": 4}, []
    same, first = Repeats.key("ses", "job_start", args, ""), Repeats.key("ses", "job_start", args, "toolu_A")
    for key in (first, Repeats.key("ses", "eval_request", args, "toolu_E")):
        Store(tmp_path).create("repeat", {"id": key, "made": 0.0, "same": same if key == first else None})
    monkeypatch.setattr(loop, "_now", lambda: 1000.0)
    after = Repeats(Store(tmp_path))  # startup: both marked interrupted at 1000

    async def launch():
        ran.append(1)
        return ToolResult("started")

    monkeypatch.setattr(loop, "_now", lambda: 1000.0 + 3600)
    eval_key = Repeats.key("ses", "eval_request", args, "toolu_E")
    assert "in progress when the server restarted" in asyncio.run(after.once(eval_key, launch)).output
    assert asyncio.run(after.once(eval_key, launch)).output == "started"
    told = asyncio.run(after.once(Repeats.key("ses", "job_start", args, "toolu_B"), launch, same))
    assert "in progress when the server restarted" in told.output and ran == [1]


def test_every_operation_is_costly_read_or_a_cheap_write():
    """A new operation must be sorted, or a costly one would run twice on a replay (``Repeats`` checks ``COSTLY``)."""
    from opentrain.ot import CHEAP_WRITES, COSTLY, HELP, READS, VERBS

    ops = {o for _, acts in VERBS.values() for a, o in acts.items() if a != HELP}
    assert not COSTLY & READS and not COSTLY & CHEAP_WRITES and not READS & CHEAP_WRITES
    assert ops - COSTLY - READS - CHEAP_WRITES == set()
