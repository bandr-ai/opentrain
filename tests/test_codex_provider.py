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
    assert "tool_output_token_limit=40000" in rest  # its own 10,000 would cut the middle out of a search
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
