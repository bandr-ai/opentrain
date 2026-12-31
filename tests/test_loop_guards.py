"""A turn that goes round in circles is caught; long chats keep what matters; arguments are checked before a
tool runs; failed calls group into evidence for fixing descriptions."""

from __future__ import annotations

import json

import pytest
from test_engine_loop import _run, _tools

from opentrain.evals.harness import tool_errors
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.loop import _pinned
from opentrain.kernel.loop_guard import LoopGuard
from opentrain.kernel.tool import Tool, ToolError, schema, validate

# ------------------------------------------------------------------ the guard on its own


def test_an_identical_call_that_failed_twice_is_refused_then_the_turn_stops():
    g = LoopGuard()
    for _ in range(2):
        assert g.refusal("boom", {"a": 1}) is None
        g.record("boom", {"a": 1}, "Error: nope", failed=True)
    assert "already failed 2 times" in g.refusal("boom", {"a": 1})
    assert g.refusal("boom", {"a": 2}) is None  # other arguments may still run
    g.refusal("boom", {"a": 1})
    g.refusal("boom", {"a": 1})
    assert g.stop and "already failed" in g.reason


def test_a_cycle_gets_one_reminder_and_stops_if_it_goes_round_again():
    g = LoopGuard()
    seq = [("a", {}), ("b", {}), ("a", {}), ("b", {})]
    notes = [g.record(n, x, f"out {i}", failed=False) for i, (n, x) in enumerate(seq)]
    assert notes[:3] == [None, None, None] and "same 2 calls" in notes[3] and not g.stop
    g.record("a", {}, "out 4", failed=False)
    assert not g.stop
    g.record("b", {}, "out 5", failed=False)
    assert g.stop and "same few calls" in g.reason


def test_the_same_result_again_and_again_is_the_last_resort():
    g = LoopGuard()
    for _ in range(3):
        g.record("echo", {"t": "x"}, "same", failed=False)
    assert g.stop and "same result" in g.reason


# ------------------------------------------------------------------ the guard in a running turn


def test_a_third_identical_failing_call_never_runs(live):
    c = live.client(live.proj)
    _tools(live, live.proj)
    ScriptedProvider.register("g1", [[{"tool": "boom", "input": {}}]] * 3 + [["ok, I stop"]])
    s = c.post("/api/session", {"model": "scripted/g1"})
    _run(c, s["id"], "go")
    tools = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"]
    assert [t["error"] for t in tools[:2]] == ["nope", "nope"]
    assert tools[2]["error"].startswith("Not run: this exact `boom` call already failed 2 times")


def test_an_unknown_verb_action_repeated_stops_the_turn(live):
    """A model sent `eval show` (no such action) 707 times on 2026-12-08: the guard never saw those calls."""
    c = live.client(live.proj)
    ScriptedProvider.register("g3", [[{"tool": "eval", "input": {"action": "show"}}]] * 12 + [["stopped"]])
    s = c.post("/api/session", {"model": "scripted/g3"})
    _run(c, s["id"], "go")
    tools = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"]
    assert "not one of its actions" in tools[0]["error"]
    assert any("Not run" in (t.get("error") or "") for t in tools) and len(tools) < 8


def test_a_cycle_reminder_rides_on_the_result(live):
    c = live.client(live.proj)
    _tools(live, live.proj)
    a, b = {"tool": "echo", "input": {"text": "a"}}, {"tool": "echo", "input": {"text": "b"}}
    ScriptedProvider.register("g2", [[a], [b], [a], [b], ["changing course"]])
    s = c.post("/api/session", {"model": "scripted/g2"})
    _run(c, s["id"], "go")
    tools = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"]
    assert "same 2 calls in the same order" in tools[3]["output"] and "same 2 calls" not in tools[2]["output"]


# ------------------------------------------------------------------ carrying on with an approved plan


def test_a_text_reply_with_an_approved_plan_left_gets_one_reminder(live):
    """Answered in words, a reminder is not repeated: on 2026-12-08 the repeats bought only "the work is
    finished" again, at about $0.03 each."""
    from opentrain.kernel.plan import approve, set_plan

    c = live.client(live.proj)
    p, _ = _tools(live, live.proj)
    ScriptedProvider.register("n1", [["I'll do it later."], ["Still later."], ["Later again."], ["unused"]])
    s = c.post("/api/session", {"model": "scripted/n1"})
    set_plan(p, s["id"], "sft", [{"kind": "train", "label": "SFT", "estimate_usd": 1}])
    approve(p, s["id"])
    _run(c, s["id"], "go")
    msgs = c.get(f"/api/session/{s['id']}/message")
    reminders = [m for m in msgs if m["role"] == "synthetic"]
    assert len(reminders) == 1 and "approved and has steps left" in reminders[0]["parts"][0]["text"]
    assert len(ScriptedProvider.named("n1").requests) == 2


def test_no_reminder_when_the_reply_asks_the_person(live):
    """Dec 8: the agent asked "OK to use 8-minute timeouts?", a reminder came 7 s later, and it started a paid
    36-task run without the answer."""
    from opentrain.kernel.plan import approve, set_plan

    c = live.client(live.proj)
    p, _ = _tools(live, live.proj)
    ScriptedProvider.register("n3", [["Shorter timeouts would fit the budget.\n\nShould I switch to 8 minutes?"],
                                     ["unused"]])
    s = c.post("/api/session", {"model": "scripted/n3"})
    set_plan(p, s["id"], "sft", [{"kind": "train", "label": "SFT", "estimate_usd": 1}])
    approve(p, s["id"])
    _run(c, s["id"], "go")
    assert not [m for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "synthetic"]
    assert len(ScriptedProvider.named("n3").requests) == 1


def test_data_explained_with_no_page_is_asked_for_once(live):
    from opentrain.app import artifacts

    c = live.client(live.proj)
    p, _ = _tools(live, live.proj)
    ScriptedProvider.register("d1", [["It is shop visits."], ["Done."], ["Another answer."], ["unused"]])
    s = c.post("/api/session", {"model": "scripted/d1"})
    msg = p.store.create("message", {"role": "assistant", "session_id": s["id"], "finish": "stop"})
    p.store.create("part", {"type": "tool", "message_id": msg["id"], "session_id": s["id"],
                            "tool": {"name": "skill", "call_id": "k1", "state": "completed", "output": "",
                                     "input": {"name": "data/explain"}}})

    def asked():
        return [m for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "synthetic"]

    _run(c, s["id"], "what is this?")
    assert len(asked()) == 1 and "no page that shows the data" in asked()[0]["parts"][0]["text"]
    _run(c, s["id"], "and this?")
    assert len(asked()) == 1  # once a chat, whatever it answered

    ScriptedProvider.register("d2", [["It is shop visits."], ["unused"]])
    s = c.post("/api/session", {"model": "scripted/d2"})
    msg = p.store.create("message", {"role": "assistant", "session_id": s["id"], "finish": "stop"})
    p.store.create("part", {"type": "tool", "message_id": msg["id"], "session_id": s["id"],
                            "tool": {"name": "skill", "call_id": "k1", "state": "completed", "output": "",
                                     "input": {"name": "data/explain"}}})
    artifacts.save(p.state, session_id=s["id"], kind="data_explained", title="Shop visits", blocks=[{"type": "text", "text": "x"}])
    _run(c, s["id"], "what is this?")
    assert not asked()


def test_no_reminder_without_an_approved_plan(live):
    c = live.client(live.proj)
    _tools(live, live.proj)
    ScriptedProvider.register("n2", [["Here is my answer."], ["unused"]])
    s = c.post("/api/session", {"model": "scripted/n2"})
    _run(c, s["id"], "go")
    assert not [m for m in c.get(f"/api/session/{s['id']}/message") if m["role"] == "synthetic"]
    assert len(ScriptedProvider.named("n2").requests) == 1


# ------------------------------------------------------------------ compaction keeps what matters


def test_answers_are_pinned():
    answered = {"role": "assistant", "parts": [{"type": "tool", "tool": {"name": "question", "state": "completed"}}]}
    assert _pinned(answered) and _pinned({"role": "user", "answered_in_turn": True, "parts": []})
    assert not _pinned({"role": "assistant", "parts": [{"type": "tool", "tool": {"name": "shell", "state": "completed"}}]})


def test_compaction_that_cannot_fit_says_so_once(live):
    from opentrain.kernel import loop as runner_mod

    c = live.client(live.proj)
    _tools(live, live.proj)
    echo = {"tool": "echo", "input": {"text": "x"}}
    ScriptedProvider.register("k1", [["a"], ["b"], ["c"], ["d"], ["SUMMARY"], [echo], ["SUMMARY 2"], ["done"]])
    s = c.post("/api/session", {"model": "scripted/k1"})
    for i in range(4):
        _run(c, s["id"], f"msg {i}")
    old = runner_mod.COMPACT_AT
    runner_mod.COMPACT_AT = 0.0000001
    try:
        _run(c, s["id"], "after")
    finally:
        runner_mod.COMPACT_AT = old
    notes = [m for m in c.get(f"/api/session/{s['id']}/message")
             if m["role"] == "assistant" and m.get("agent") == "system"
             and "with its older messages summarised" in m["parts"][0]["text"]]
    assert len(notes) == 1  # said once; the next step did not compact again


# ------------------------------------------------------------------ arguments checked before a tool runs


def _tool(props, required=()):
    return Tool("t", "test", schema(props, list(required)), lambda ctx, **kw: "ran")


def test_arguments_are_checked_against_the_whole_schema():
    t = _tool({"n": {"type": "integer"}, "mode": {"type": "string", "enum": ["a", "b"]},
               "steps": {"type": "array", "items": {"type": "object", "properties": {"kind": {"type": "string"}},
                                                    "required": ["kind"]}}})
    assert validate(t, {"n": 3, "mode": "a", "steps": [{"kind": "x"}]})
    assert validate(t, {"n": 3.0})  # a whole number sent as a float is fine
    assert validate(t, {"n": None}) == {}  # an optional argument sent as null counts as left out
    for bad, says in [({"n": "3"}, "`n` must be a whole number"), ({"mode": "c"}, '`mode` must be one of "a", "b"'),
                      ({"steps": [{}]}, "`steps[0]` is missing kind"), ({"steps": [{"kind": 5}]}, "`steps[0].kind`"),
                      ({"n": True}, "`n` must be a whole number")]:
        with pytest.raises(ToolError, match=says.replace("[", r"\[").replace("]", r"\]").replace(".", r"\.")):
            validate(t, bad)


# ------------------------------------------------------------------ tool errors as evidence


def test_failed_calls_group_by_tool_and_kind():
    parts = [
        {"type": "tool", "tool": {"name": "dataset_train", "state": "error", "input": {"epochs": "2"},
                                  "error": "argument `epochs` must be a whole number; got str \"2\""}},
        {"type": "tool", "tool": {"name": "dataset_train", "state": "error", "input": {"epochs": "3"},
                                  "error": "argument `epochs` must be a whole number; got str \"3\""}},
        {"type": "tool", "tool": {"name": "dataset_train", "state": "completed", "input": {"epochs": 2}}},
        {"type": "tool", "tool": {"name": "job_start", "state": "error", "input": {},
                                  "error": "over budget: $3.10 left of $30"}},
    ]
    groups = tool_errors.group(parts)
    first = groups[0]
    assert (first.tool, first.kind, first.count, first.calls) == ("dataset_train", "arguments", 2, 3)
    assert len(first.prefixes) == 1  # numbers and quoted values blanked: one failure, one group
    assert groups[1].kind == "refused by policy"
    assert "2 of 3 calls (67%)" in tool_errors.report(groups)


def test_tool_errors_command_reads_a_project(tmp_path, capsys):
    import argparse

    from opentrain.app.commands.evals import cmd_tool_errors
    from opentrain.kernel.project import Project

    p = Project(tmp_path)
    s = p.store.create("session", {"title": "t"})
    m = p.store.create("message", {"session_id": s["id"], "role": "assistant"})
    p.store.create("part", {"session_id": s["id"], "message_id": m["id"], "type": "tool",
                            "tool": {"name": "echo", "state": "error", "input": {}, "error": "missing required argument(s): text"}})
    assert cmd_tool_errors(argparse.Namespace(project=str(tmp_path), top=5, json=True)) == 0
    out = json.loads(capsys.readouterr().out)
    assert out[0]["tool"] == "echo" and out[0]["kind"] == "arguments"


def test_an_engine_with_its_own_loop_is_resumed_when_it_stops_mid_plan(live, monkeypatch):
    """Claude Code and Codex run a whole turn themselves: when that turn ends with an approved plan left and
    nothing running, the reminder is added and the engine's session resumes; a resume that only answers in
    words ends it."""
    from opentrain.kernel import engines as providers
    from opentrain.kernel.plan import approve, set_plan

    runs = []

    class Engine:
        kind = "agent"

        async def run_turn(self, runner, turn, agent, ref):
            unseen = [m for m in runner.project.messages(turn.session_id) if m["role"] == "synthetic"]
            runs.append(len(unseen))

    real = providers.get
    monkeypatch.setattr(providers, "get", lambda ref: Engine() if ref.startswith("scripted/engine") else real(ref))
    c = live.client(live.proj)
    p, _ = _tools(live, live.proj)
    ScriptedProvider.register("engine", [["unused"]])
    s = c.post("/api/session", {"model": "scripted/engine"})
    set_plan(p, s["id"], "sft", [{"kind": "train", "label": "SFT", "estimate_usd": 1}])
    approve(p, s["id"])
    _run(c, s["id"], "go")
    assert runs == [0, 1]  # the first run, then one resume that sees the reminder
    msgs = c.get(f"/api/session/{s['id']}/message")
    assert len([m for m in msgs if m["role"] == "synthetic"]) == 1


def test_looking_at_a_running_job_is_the_agents_call():
    """Checking a running job whose numbers move is never cut off: what they say is the agent's to act on. A call
    that returns the same thing again and again still ends the turn (the last resort)."""
    from opentrain.kernel.loop_guard import LoopGuard

    g = LoopGuard()
    for i in range(12):
        assert g.record("job_status", {"job_id": "j"}, f'{{"status": "running", "finished": {i}}}', False) is None
    g.record("shell", {"command": "sleep 60 && tail log"}, "step 40", False)
    assert not g.stop
    stuck = LoopGuard()
    for _ in range(3):
        stuck.record("job_status", {"job_id": "j"}, '{"status": "running", "finished": 3}', False)
    assert stuck.stop


def test_the_guards_name_calls_as_the_model_makes_them():
    """The refusal and the cycle note are added after the result is spoken in verbs: they named `job_status`,
    an operation the model cannot call, instead of `jobs status`."""
    from opentrain.kernel.loop_guard import LoopGuard

    guard = LoopGuard()
    for _ in range(2):
        guard.record("job_status", {"job_id": "j"}, "boom", failed=True)
    said = guard.refusal("job_status", {"job_id": "j"})
    assert "`jobs status`" in said and "job_status" not in said
    guard = LoopGuard()
    note = None
    for i in range(4):
        note = guard.record(["dataset_show", "evals"][i % 2], {}, f"out {i // 2}", failed=False) or note
    assert note and "data show, eval results" in note and "dataset_show" not in note


def test_a_file_the_command_writes_by_shell_syntax_is_not_part_of_its_input(tmp_path):
    """A failing `python train.py > out.log` rewrites its log every run: the log must not make it look new."""
    from opentrain.kernel.loop_guard import inputs

    (tmp_path / "train.py").write_text("x")
    for cmd in ("python train.py > out.log", "python train.py >out.log 2>&1", "python train.py 2>> err.log",
                "python train.py | tee -a train.log", "python train.py | tee train.log | tail -5"):
        before = inputs({"command": cmd}, tmp_path)
        for log in ("out.log", "err.log", "train.log"):
            (tmp_path / log).write_text(cmd * 3)
        assert inputs({"command": cmd}, tmp_path) == before, cmd
        for log in ("out.log", "err.log", "train.log"):
            (tmp_path / log).unlink()
    before = inputs({"command": "python train.py > out.log"}, tmp_path)
    (tmp_path / "train.py").write_text("edited")
    assert inputs({"command": "python train.py > out.log"}, tmp_path) != before  # an edit to what it reads counts
