"""What comes out of the person's sessions before training: Claude Code leftovers, failed actions, work
outside a repo, and work that did not end well."""
from __future__ import annotations

from opentrain.data.traces import Step, ToolUse, Trace
from opentrain.recipes.data.recipe import ended_well, in_repo
from opentrain.recipes.data.traces_sft import clean_output, failed_action, session_examples


def test_clean_output_strips_claude_code_leftovers():
    out = ("<persisted-output>\nOutput too large (254.8KB). Full output saved to: ~/.claude/projects/x/tool-results/a.txt\n\n"
           "Preview (first 2KB):\nline one\nline two\n</persisted-output>")
    assert clean_output(out) == "line one\nline two\n... [output cut]"
    out = "3 passed\nShell cwd was reset to /Users/me/repo\n<system-reminder>GitHub API rate limit exceeded.</system-reminder>"
    assert clean_output(out) == "3 passed"
    assert clean_output("plain") == "plain"


def test_failed_actions():
    def shell(cmd, out, code):
        return ToolUse("a", "Bash", "shell", {"command": cmd}, out, exit_code=code)

    assert failed_action(ToolUse("e", "Edit", "edit", {"path": "x", "old": "a", "new": "b"},
                                 "<tool_use_error>String to replace not found</tool_use_error>", is_error=True))
    assert failed_action(shell("pyhton x.py", "zsh: command not found: pyhton", 127))
    assert failed_action(shell("python x.py", "Traceback (most recent call last):\n  ...", 1))
    assert failed_action(shell("sleep 5", "Command running in background with ID: b1", 0))
    assert not failed_action(shell("pytest -q", "Traceback (most recent call last):\n1 failed", 1))  # tests failing is work
    assert not failed_action(shell("grep -r foo .", "", 1))  # no match is an answer, not a failure
    assert not failed_action(shell("ls", "a\nb", 0))


def test_session_masks_failed_actions_and_records_outcome(monkeypatch):
    monkeypatch.setattr("opentrain.recipes.data.traces_sft.work_root", lambda _: "/repo")
    trace = Trace("s", "claude-code", "/log", "/repo", None, None, steps=[
        Step("user", "fix the parser"),
        Step("agent", "", [ToolUse("a", "Edit", "edit", {"path": "/repo/p.py", "old": "x", "new": "y"},
                                   "<tool_use_error>String to replace not found</tool_use_error>", is_error=True)]),
        Step("agent", "", [ToolUse("b", "Edit", "edit", {"path": "/repo/p.py", "old": "a", "new": "b"}, "ok")]),
        Step("agent", "Fixed."),
        Step("user", "no, that's wrong, it broke the build"),
    ])
    rows = session_examples(trace)
    msgs = rows[0]["messages"]
    acts = [m for m in msgs if m["role"] == "assistant" and m.get("tool_calls")]
    assert acts[0].get("train") is False and acts[1].get("train", True) is True
    assert rows[0]["meta"]["in_repo"] is True
    assert rows[0]["meta"]["requests"][0]["outcome"]["pushback"] is True


def _session(*outcomes):
    msgs = [{"role": "system", "content": "s"}]
    spans = []
    for i, o in enumerate(outcomes):
        start = len(msgs)
        msgs += [{"role": "user", "content": f"r{i}"}, {"role": "assistant", "content": f"a{i}"}]
        spans.append({"request": i, "start": start, "end": len(msgs), "edits": True, "outcome": o})
    return {"messages": msgs, "meta": {"kind": "session", "in_repo": True, "requests": spans}}


def test_ended_well_masks_requests_and_drops_empty_sessions():
    good, bad = {"ended_well": True}, {"ended_well": False, "pushback": True}
    mixed, all_bad = _session(good, bad), _session(bad)
    request_bad = {"messages": [], "meta": {"outcome": bad}}
    request_unknown = {"messages": [], "meta": {}}
    rows, _ = ended_well([("traces", mixed), ("traces", all_bad), ("traces", request_bad),
                          ("traces", request_unknown), ("attempts", request_bad)], None, {})
    assert [ex for _, ex in rows] == [mixed, request_unknown, request_bad]
    assert [m.get("train", True) for m in mixed["messages"] if m["role"] == "assistant"] == [True, False]


def test_in_repo_drops_work_outside_any_repository():
    inside, outside, old = ({"meta": {"in_repo": True}}, {"meta": {"in_repo": False}}, {"meta": {}})
    rows, _ = in_repo([("traces", inside), ("traces", outside), ("traces", old)], None, {})
    assert [ex for _, ex in rows] == [inside, old]


def test_a_claude_code_interrupt_means_the_request_did_not_end_well(tmp_path, writer):
    """The reader keeps "[Request interrupted by user]" as a system step; the outcome still sees it."""
    from opentrain.data.traces.readers import claude_code
    from opentrain.data.traces.signals import moments, outcomes

    def log(interrupt: bool):
        w = writer(str(tmp_path)).prompt(0, "fix the pager edge case")
        w.call(1, "c1", "Edit", file_path="pager.py", old_string="a", new_string="b").result(2, "c1")
        if interrupt:
            w.prompt(3, "[Request interrupted by user]")
        w.prompt(4, "now the readme")
        return claude_code.read(str(w.write(tmp_path / f"{interrupt}.jsonl")))

    stopped = outcomes(log(True))
    assert len(stopped) == 2 and stopped[0]["interrupted"] and not stopped[0]["ended_well"]
    assert [m.kind for m in moments(log(True))] == ["interrupted"]
    assert outcomes(log(False))[0]["ended_well"]


def test_a_subagents_edits_and_checks_count_for_the_request_that_started_it():
    """The subagent's steps are trained inline in the request, so its edits make the request one that changed code."""
    from opentrain.data.traces.signals import outcomes

    trace = Trace("s", "claude-code", "/log", "/repo", None, None, steps=[
        Step("user", "fix the parser"),
        Step("agent", "", [ToolUse("t", "Task", "task", {"agent_id": "sub1", "prompt": "fix it"}, "done")]),
        Step("agent", "", [ToolUse("e", "Edit", "edit", {"path": "/repo/p.py", "old": "a", "new": "b"}, "ok")],
             sidechain=True, agent_id="sub1"),
        Step("agent", "", [ToolUse("c", "Bash", "shell", {"command": "pytest -q"}, "1 passed", exit_code=0)],
             sidechain=True, agent_id="sub1"),
        Step("agent", "Fixed."),
    ])
    out = outcomes(trace)[0]
    assert out["changed_code"] and out["checks"] == "passed" and out["ended_well"]
