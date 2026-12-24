"""Codex as the engine under the user's own login: how it is started, and that it never sees sealed data."""

from __future__ import annotations

from types import SimpleNamespace

from opentrain.kernel.engines import codex


def _runner(tmp_path):
    hub = SimpleNamespace(url="http://127.0.0.1:1", password="p")
    project = SimpleNamespace(services={"hub": hub}, state=tmp_path / ".opentrain", directory=tmp_path)
    return SimpleNamespace(project=project)


def test_codex_runs_inside_the_sandbox_with_openTrain_tools_and_never_asks(tmp_path, monkeypatch):
    monkeypatch.setattr(codex, "codex_path", lambda: "/bin/codex")
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "seatbelt")
    argv = codex.CodexProvider("default").argv(_runner(tmp_path), "ses_1", SimpleNamespace(name="train"), "hi", None)
    assert argv[:2] == ["sandbox-exec", "-p"]  # the whole Codex process, shell included
    i = argv.index("/bin/codex")
    rest = argv[i:]
    assert rest[1] == "exec" and "--json" in rest and "--ignore-user-config" in rest
    assert "--dangerously-bypass-approvals-and-sandbox" in rest and 'approval_policy="never"' in rest
    assert any(a.startswith("mcp_servers.opentrain.command=") for a in rest)
    assert "-m" not in rest and rest[-1] == "hi"
    profile = argv[2]
    assert "heldout" in profile and "opentrain" in profile


def test_codex_resumes_the_same_thread_and_passes_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(codex, "codex_path", lambda: "/bin/codex")
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    argv = codex.CodexProvider("gpt-x").argv(_runner(tmp_path), "ses_1", SimpleNamespace(name="train"), "-go", "th_9")
    assert argv[:4] == ["/bin/codex", "exec", "resume", "th_9"] and argv[argv.index("-m") + 1] == "gpt-x"
    assert argv[-1] == " -go"  # a prompt starting with "-" is not read as a flag


def test_signed_in_reads_only_the_login_mode(tmp_path, monkeypatch):
    (tmp_path / "auth.json").write_text('{"auth_mode": "chatgpt", "tokens": {"access_token": "secret"}}')
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    assert codex.signed_in() == "chatgpt"


def _fake_codex(tmp_path, monkeypatch):
    """A stand-in for the Codex CLI: it records the prompt of each turn and answers in words."""
    import json
    import sys

    log = tmp_path / "prompts.jsonl"
    exe = tmp_path / "codex"
    exe.write_text(f"""#!{sys.executable}
import json, sys
resumed = sys.argv[2] == "resume"
with open({str(log)!r}, "a") as f:
    f.write(json.dumps({{"resumed": resumed, "prompt": sys.argv[-1]}}) + "\\n")
if not resumed:
    print(json.dumps({{"type": "thread.started", "thread_id": "th_1"}}))
print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message", "text": "Noted."}}}}))
print(json.dumps({{"type": "turn.completed", "usage": {{"input_tokens": 1, "output_tokens": 1}}}}))
""")
    exe.chmod(0o755)
    (tmp_path / "codex-home").mkdir()
    (tmp_path / "codex-home" / "auth.json").write_text('{"auth_mode": "chatgpt"}')
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setattr(codex, "codex_path", lambda: str(exe))
    monkeypatch.setattr("opentrain.kernel.sandbox.kind", lambda: "none")
    return lambda: [json.loads(line) for line in log.read_text().splitlines()]


def test_a_resumed_codex_thread_is_told_when_autonomy_is_switched(live, tmp_path, monkeypatch):
    """Codex is given OpenTrain's instructions only in its thread's first turn. On 2026-12-24 autonomous mode with
    a 5-hour limit was turned on in a chat whose Codex thread had started without it: Codex never saw the
    autonomous-mode section or the limit, and ended the run six minutes in. What the person switches reaches the
    thread's next turn, once."""
    from opentrain.kernel import autonomy

    prompts = _fake_codex(tmp_path, monkeypatch)
    c = live.client(live.proj)
    sid = c.post("/api/session", {"model": "codex/gpt-x", "agent": "train"})["id"]
    c.post(f"/api/session/{sid}/prompt", {"text": "hi"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    assert len(prompts()) == 1 and "# Autonomous mode" not in prompts()[0]["prompt"]

    c.post(f"/api/session/{sid}/autonomous", {"on": True, "minutes": 300})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    after_on = prompts()[1:]
    assert after_on and all(p["resumed"] for p in after_on)
    told = [p for p in after_on if "# Autonomous mode" in p["prompt"]]
    assert told and told[0] is after_on[0]  # the first turn after the switch opens with it
    assert "5 hours" in told[0]["prompt"] and "carry the work through" in told[0]["prompt"]
    assert len(told) == 1  # unchanged, it is not sent again

    c.post(f"/api/session/{sid}/autonomous", {"on": False})
    c.post(f"/api/session/{sid}/prompt", {"text": "status?"})
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    assert prompts()[-1]["prompt"].startswith(autonomy.OFF)
