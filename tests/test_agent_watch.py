"""Live per-attempt activity: read from the agent's own stream while it runs, attached to its row."""
import json

from opentrain.evals.harbor import AgentWatch
from opentrain.kernel import experiments


def _line(f, **e):
    f.write(json.dumps(e) + "\n")


def test_watch_reports_tool_target_and_steps(tmp_path):
    agent = tmp_path / "t1__abc" / "agent"
    agent.mkdir(parents=True)
    w = AgentWatch(tmp_path, sealed=False)
    w.track({"name": "t1__abc", "id": "u1", "task": "t1", "event": "agent-start"})
    with (agent / "pi.txt").open("w") as f:
        _line(f, type="message_start", message={"role": "assistant"})
        _line(f, type="tool_execution_start", toolName="bash", args={"command": "cd /app && pytest -q tests/\nmore"})
    [a] = w.poll(["sekrit"])
    assert a["tool"] == "bash" and a["steps"] == 1 and a["detail"] == "cd . && pytest -q tests/"
    assert w.poll() == []  # nothing new, nothing sent
    with (agent / "pi.txt").open("a") as f:
        _line(f, type="tool_execution_start", toolName="edit", args={"path": "/app/src/x.py"})
        f.write('{"type": "tool_execution_st')  # a half-written line waits for the next poll
    [b] = w.poll()
    assert b["tool"] == "edit" and b["detail"] == "src/x.py" and b["steps"] == 2


def test_sealed_watch_drops_targets(tmp_path):
    agent = tmp_path / "t__x" / "agent"
    agent.mkdir(parents=True)
    w = AgentWatch(tmp_path, sealed=True)
    w.track({"name": "t__x", "id": "u", "task": "t", "event": "agent-start"})
    (agent / "pi.txt").write_text(json.dumps({"type": "tool_execution_start", "toolName": "read", "args": {"path": "/app/secret.py"}}) + "\n")
    [a] = w.poll()
    assert a["detail"] is None and a["tool"] == "read"


def test_setup_phase_and_secret_redaction(tmp_path):
    agent = tmp_path / "t__y" / "agent"
    (agent / "setup").mkdir(parents=True)
    (agent / "setup" / "out.txt").write_text("x")
    w = AgentWatch(tmp_path, sealed=False)
    w.track({"name": "t__y", "id": "u", "task": "t", "event": "environment-start"})
    assert w.poll()[0]["tool"] == "setup"
    w.track({"name": "t__y", "id": "u", "task": "t", "event": "agent-start"})
    (agent / "pi.txt").write_text(json.dumps({"type": "tool_execution_start", "toolName": "bash", "args": {"command": "curl -H 'Authorization: Bearer abc' x?k=sekrit"}}) + "\n")
    detail = w.poll(["sekrit"])[0]["detail"]
    assert "abc" not in detail and "sekrit" not in detail
    w.track({"name": "../evil", "id": "z", "task": "t", "event": "agent-start"})
    assert "../evil" not in w.live


def test_activity_lands_on_row_and_clears_when_finished():
    exp = experiments.snapshot(["a"], 1)
    assert experiments.apply(exp, {"event": "agent-start", "id": "u", "task": "a", "at": exp["started"] + 1}, ["a"])
    assert exp["attempts"][0]["phase"] == "model working"
    assert experiments.apply(exp, {"event": "activity", "id": "u", "tool": "bash", "detail": "pytest", "steps": 3}, ["a"])
    assert exp["attempts"][0]["doing"]["detail"] == "pytest"
    experiments.apply(exp, {"event": "end", "id": "u", "task": "a", "at": exp["started"] + 2, "reward": 1}, ["a"])
    assert "doing" not in exp["attempts"][0]
    assert not experiments.apply(exp, {"event": "activity", "id": "u", "tool": "bash"}, ["a"])


def test_sealed_activity_never_carries_detail():
    exp = experiments.snapshot(["a"], 1, sealed=True)
    experiments.apply(exp, {"event": "agent-start", "id": "u", "task": "a", "at": exp["started"] + 1}, ["a"])
    experiments.apply(exp, {"event": "activity", "id": "u", "tool": "read", "detail": "/app/x", "steps": 1}, ["a"])
    assert exp["attempts"][0]["doing"]["detail"] is None
