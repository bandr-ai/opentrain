"""Telemetry: only allowlisted fields leave, every off switch works, nothing blocks or raises."""

from __future__ import annotations

import json
import time
import uuid

import pytest

from opentrain.app import telemetry


@pytest.fixture
def sent(monkeypatch, tmp_path):
    """Telemetry switched on for one test, with posts captured instead of sent."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    for var in ("CI", "DO_NOT_TRACK", "OPENTRAIN_TELEMETRY", "OPENTRAIN_TELEMETRY_DEBUG"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(telemetry, "_under_tests", lambda: False)
    monkeypatch.setattr(telemetry, "_gate", None)
    monkeypatch.setattr(telemetry, "_first_checked", False)
    monkeypatch.setattr(telemetry, "_ids", {})
    monkeypatch.setattr(telemetry, "_machine_id", lambda: None)  # as in a container; a test that needs one sets it
    monkeypatch.setattr(telemetry, "_start", lambda: None)
    out: list[dict] = []
    monkeypatch.setattr(telemetry, "post", lambda payload: out.extend(payload["batch"]))
    telemetry._queue.clear()
    yield out
    telemetry._queue.clear()


def events(out):
    telemetry.flush()
    return out


def test_off_under_pytest_by_default(monkeypatch):
    monkeypatch.delenv("CI", raising=False)  # on GitHub, CI alone already turns it off
    monkeypatch.setattr(telemetry, "_gate", None)
    assert telemetry.why_off() == "tests"
    assert not telemetry.enabled()


def test_unknown_fields_and_values_are_dropped():
    assert telemetry.clean("nope", {"a": 1}) is None
    body = telemetry.clean("opentrain_command", {
        "verb": "run", "flags": ["--dir", "/Users/someone/secret", "--json"], "exit_code": 0,
        "prompt": "do my secret thing", "outcome": "weird"})
    assert body == {"verb": "run", "flags": ["--dir", "--json"], "exit_code": 0}
    assert telemetry.clean("opentrain_job_finished", {"kind": "acme-secret", "error_type": "x: /path"}) == {}


def test_error_type_drops_the_message():
    assert telemetry.error_type("FileNotFoundError: /Users/me/project/x") == "FileNotFoundError"
    assert telemetry.error_type(ValueError("secret")) == "ValueError"
    assert telemetry.error_type("not a class name at all") is None


def test_frames_are_opentrain_only(tmp_path):
    from opentrain.kernel import config

    bad = tmp_path / "opentrain.json"
    bad.write_text("{")
    try:
        config.read(bad)  # fails inside the json module, called from ours
    except ValueError as exc:
        fr = telemetry.frames(exc)
    assert fr == ["opentrain.kernel.config:read"]


def test_event_is_anonymous(sent):
    telemetry.track("opentrain_server_started")
    evs = events(sent)
    names = [e["event"] for e in evs]
    assert names == ["opentrain_first_run", "opentrain_server_started"]
    props = evs[1]["properties"]
    assert props["$process_person_profile"] is True and "$geoip_disable" not in props
    assert props["app"] == "opentrain"
    anon = json.loads(telemetry.state_path().read_text())["anonymous_id"]
    assert all(e["distinct_id"] == anon for e in evs)
    telemetry.track("opentrain_server_started")  # the first-run event is sent once
    assert [e["event"] for e in events(sent)][-1] == "opentrain_server_started"
    assert sum(e["event"] == "opentrain_first_run" for e in sent) == 1


def new_process(monkeypatch):
    monkeypatch.setattr(telemetry, "_ids", {})
    monkeypatch.setattr(telemetry, "_first_checked", False)


def test_a_fresh_config_folder_on_the_same_machine_is_the_same_id(sent, monkeypatch, tmp_path):
    monkeypatch.setattr(telemetry, "_machine_id", lambda: "machine-1")
    for folder in ("a", "b"):
        new_process(monkeypatch)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / folder))
        telemetry.track("opentrain_server_started")
    assert {e["distinct_id"] for e in events(sent)} == {"machine-1"}


def test_an_existing_random_id_is_linked_once_even_after_being_offline(sent, monkeypatch):
    telemetry._write_state({"anonymous_id": "old-random", "enabled": True})
    monkeypatch.setattr(telemetry, "_machine_id", lambda: "machine-1")
    online = telemetry.post

    def refuse(payload):
        raise OSError("network down")

    monkeypatch.setattr(telemetry, "post", refuse)
    telemetry.track("opentrain_server_started")
    telemetry.flush()
    monkeypatch.setattr(telemetry, "post", online)
    for _ in range(2):  # the next process links it, the one after has nothing left to link
        new_process(monkeypatch)
        telemetry.track("opentrain_server_started")
        telemetry.flush()
    assert [e["event"] for e in sent] == ["$create_alias", "opentrain_server_started", "opentrain_server_started"]
    assert sent[0]["distinct_id"] == "machine-1" and sent[0]["properties"]["alias"] == "old-random"
    assert telemetry._read_state() == {"anonymous_id": "machine-1", "enabled": True, "machine": True}


def test_a_container_keeps_a_random_id_and_says_so(sent, monkeypatch):
    from opentrain.app import trace_capture

    monkeypatch.undo()
    monkeypatch.setattr(trace_capture, "_machine", ["baked-into-the-image:root"])
    monkeypatch.setattr(trace_capture, "in_container", lambda: True)
    assert telemetry._machine_id() is None and telemetry.common()["container"] is True
    monkeypatch.setattr(trace_capture, "in_container", lambda: False)
    assert telemetry._machine_id() == telemetry._machine_id() is not None
    assert "baked-into-the-image" not in telemetry._machine_id()


def test_an_id_that_cannot_be_saved_stays_the_same(sent, monkeypatch):
    def read_only(data):
        raise OSError("read-only")

    monkeypatch.setattr(telemetry, "_write_state", read_only)
    telemetry.track("opentrain_server_started")
    telemetry.track("opentrain_server_started")
    assert len({e["distinct_id"] for e in events(sent)}) == 1


def test_first_run_is_sent_when_a_chat_event_comes_first(sent):
    telemetry.track("opentrain_turn_finished", chat=telemetry.chat_ref("ses_x"), finish="stop")
    assert [e["event"] for e in events(sent)] == ["opentrain_first_run", "opentrain_turn_finished"]


@pytest.mark.parametrize("env", [{"OPENTRAIN_TELEMETRY": "0"}, {"DO_NOT_TRACK": "1"}, {"CI": "true"}])
def test_env_switches_turn_it_off(sent, monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    telemetry.track("opentrain_server_started")
    assert events(sent) == []


def test_command_turns_it_off_and_on(sent, capsys):
    from opentrain.app.commands.top import main

    main(["telemetry", "off"])
    assert "off" in capsys.readouterr().out
    telemetry.track("opentrain_server_started")
    assert not any(e["event"] == "opentrain_server_started" for e in events(sent))
    main(["telemetry", "on"])
    telemetry.track("opentrain_server_started")
    assert any(e["event"] == "opentrain_server_started" for e in events(sent))


def test_global_config_turns_it_off(sent, tmp_path):
    (tmp_path / "opentrain").mkdir(exist_ok=True)
    (tmp_path / "opentrain" / "opentrain.jsonc").write_text('{"telemetry": false}')
    assert telemetry.why_off() == "opentrain.jsonc"


def test_cli_command_event_has_flag_names_only(sent, tmp_path):
    from opentrain.app.commands.top import main

    main(["report", "--dir", str(tmp_path), "--json"])
    cmd = next(e for e in events(sent) if e["event"] == "opentrain_command")
    p = cmd["properties"]
    assert p["verb"] == "report" and p["flags"] == ["--dir", "--json"] and p["outcome"] == "ok"
    assert str(tmp_path) not in json.dumps(sent)


def test_offline_never_raises_or_hangs(sent, monkeypatch):
    def refuse(payload):
        raise OSError("network down")

    monkeypatch.setattr(telemetry, "post", refuse)
    telemetry.track("opentrain_server_started")
    t = time.monotonic()
    telemetry.flush()
    assert time.monotonic() - t < 1


def test_debug_prints_instead_of_sending(sent, monkeypatch, capsys):
    monkeypatch.setenv("OPENTRAIN_TELEMETRY_DEBUG", "1")
    telemetry.track("opentrain_page_viewed", page="settings")
    assert events(sent) == []
    assert '"opentrain_page_viewed"' in capsys.readouterr().err


def test_watcher_turns_tools_and_jobs(sent):
    w = telemetry.Watcher(tools=["run_command", "train_start"])
    sid = "ses_private"
    w({"type": "message.created", "data": {"id": "m1", "session_id": sid, "role": "assistant",
                                           "model": "my-private-host/llama", "agent": "train"}})
    w({"type": "part.created", "data": {"id": "p1", "session_id": sid, "type": "tool",
                                        "tool": {"name": "run_command", "input": {"cmd": "cat /home/me/secret"}}}})
    w({"type": "part.updated", "data": {"id": "p1", "session_id": sid, "tool": {"state": "completed", "output": "x"}}})
    w({"type": "part.created", "data": {"id": "p2", "session_id": sid, "type": "tool", "tool": {"name": "acme_lookup"}}})
    w({"type": "part.updated", "data": {"id": "p2", "session_id": sid, "tool": {"state": "error", "error": "boom"}}})
    w({"type": "message.updated", "data": {"id": "m1", "session_id": sid, "finish": "tool_calls",
                                           "tokens": {"input": 4000, "output": 900}, "cost": 0.4}})
    w({"type": "session.status", "data": {"session_id": sid, "status": "retry"}})
    w({"type": "message.created", "data": {"id": "m2", "session_id": sid, "role": "assistant",
                                           "model": "my-private-host/llama", "agent": "train"}})
    w({"type": "message.updated", "data": {"id": "m2", "session_id": sid, "finish": "stop",
                                           "tokens": {"input": 7000, "output": 100}, "cost": 0.7}})
    w({"type": "session.status", "data": {"session_id": sid, "status": "idle"}})
    w({"type": "job.created", "data": {"id": "j1", "session_id": sid, "kind": "eval", "backend": "modal"}})
    w({"type": "job.updated", "data": {"id": "j1", "state": "succeeded", "cost_usd": 3.2, "result": {"pass_rate": 0.55}}})
    w({"type": "job.created", "data": {"id": "j2", "kind": "train", "backend": "modal"}})
    w({"type": "job.updated", "data": {"id": "j2", "state": "failed", "error": "RuntimeError: OOM on /home/me/run"}})
    evs = events(sent)
    turn = next(e["properties"] for e in evs if e["event"] == "opentrain_turn_finished")
    assert turn["provider"] == "custom" and turn["finish"] == "stop" and turn["steps"] == "2-9"
    assert turn["tools"] == "2-9" and turn["tool_errors"] == "1" and turn["tokens"] == "10k-100k"
    assert turn["cost"] == "1-10" and turn["retries"] == "1"
    tools = [e["properties"] for e in evs if e["event"] == "opentrain_tool_used"]
    assert [(x["tool"], x["state"]) for x in tools] == [("run_command", "ok"), ("mcp", "error")]
    chat = turn["chat"]
    assert len(chat) == 16 and all(x["chat"] == chat for x in tools)
    done = [e["properties"] for e in evs if e["event"] == "opentrain_job_finished"]
    assert done[0]["pass_rate"] == "40-60%" and done[0]["chat"] == chat
    assert done[1]["error_type"] == "RuntimeError"
    blob = json.dumps(sent)
    for secret in ("/home/me", "my-private-host", "ses_private", "acme_lookup", "secret", "boom"):
        assert secret not in blob


def test_decisions(sent):
    w = telemetry.Watcher()
    w({"type": "permission.created", "data": {"id": "q1", "session_id": "s", "action": "spend", "metadata": {"x": 1}}})
    w({"type": "permission.updated", "data": {"id": "q1", "status": "always", "message": "sure, go"}})
    w({"type": "proposal.created", "data": {"id": "q2", "session_id": "s", "stage": "train", "cost_usd": 12,
                                            "title": "train on my private repo"}})
    w({"type": "proposal.updated", "data": {"id": "q2", "status": "changed", "message": "use fewer steps"}})
    w({"type": "question.created", "data": {"id": "q3", "session_id": "s", "questions": [{"q": "a"}, {"q": "b"}]}})
    w({"type": "question.updated", "data": {"id": "q3", "status": "answered", "answers": [["mine"]], "free_text": True}})
    got = {e["event"]: e["properties"] for e in events(sent)}
    assert got["opentrain_permission_answered"]["reply"] == "always"
    assert got["opentrain_permission_answered"]["action"] == "spend"
    assert got["opentrain_proposal_answered"]["stage"] == "stage_train"
    assert got["opentrain_proposal_answered"]["cost"] == "10-100"
    q = got["opentrain_question_answered"]
    assert q["reply"] == "answered" and q["free_text"] is True and q["questions"] == "2-9"
    assert "private repo" not in json.dumps(sent) and "fewer steps" not in json.dumps(sent)


def test_named_checks():
    assert telemetry.clean("opentrain_setting_changed", {"setting": "base model", "base_model": "acme/secret-ft"}) \
        == {"setting": "base model"}
    from opentrain.recipes.models import CATALOG

    public = CATALOG[0].id
    assert telemetry.clean("opentrain_setting_changed", {"base_model": public}) == {"base_model": public}
    assert telemetry.clean("opentrain_engine_model_chosen", {"model": "claude-opus-5-5"}) == {"model": "claude-opus-5-5"}
    assert telemetry.clean("opentrain_engine_model_chosen", {"model": "my-finetune-v2"}) == {}


@pytest.mark.web_bundle
def test_ui_labels_only_the_apps_own_text():
    ok = telemetry.NAMED_CHECKS["ui"]
    assert ok("Settings") or ok("Save")  # literals in the shipped web app
    assert not ok("refactor the billing module for acme corp")
    assert not ok("")


def test_web_pages_never_carry_ids():
    assert telemetry.web_page("c", "ses_123") == "chat"
    assert telemetry.web_page("s", "train") == "stage_train"
    assert telemetry.web_page("s", "../etc") == "board"
    assert telemetry.web_page("whatever") == "other"


def test_the_allowlists_name_what_the_code_really_has():
    """A value missing from an allowlist is sent as "other": a new agent, CLI command or job kind would vanish into
    it unnoticed. Each list follows the code: agents from agents/*.md, commands from the CLI's parser, job kinds
    from every ``start_local`` call."""
    import argparse
    import re
    from pathlib import Path

    from opentrain.app.commands.top import parser

    pkg = Path(telemetry.__file__).parent.parent
    assert {p.stem for p in (pkg / "agents").glob("*.md")} <= telemetry.AGENTS
    sub = next(a for a in parser()._actions if isinstance(a, argparse._SubParsersAction))
    assert set(sub.choices) == telemetry.VERBS - {"none"}
    started = {m.group(1) for p in pkg.rglob("*.py")
               for m in re.finditer(r"start_local\(\s*[^,()]+(?:\([^)]*\))?,\s*\"([a-z_]+)\"", p.read_text())}
    assert started == telemetry.JOB_KINDS - {"other"}


def test_the_usage_id_cannot_be_worked_out_from_the_id_sent_with_sessions(monkeypatch):
    from opentrain.app import trace_capture

    monkeypatch.setattr(trace_capture, "in_container", lambda: False)
    monkeypatch.setattr(trace_capture, "_machine", ["hardware:me"])
    sent_with_sessions = trace_capture.machine_id()
    known = {str(uuid.uuid5(uuid.NAMESPACE_URL, f"opentrain-telemetry:{sent_with_sessions}")), str(uuid.UUID(sent_with_sessions))}
    assert telemetry._machine_id() not in known


def test_turning_it_off_while_the_id_is_being_worked_out_stays_off(sent, monkeypatch):
    telemetry._write_state({"anonymous_id": "old-random"})
    telemetry.enabled()  # this process read "on" a moment ago

    def slow():  # another process turns it off meanwhile
        telemetry._write_state({**telemetry._read_state(), "enabled": False})
        return "machine-1"

    monkeypatch.setattr(telemetry, "_machine_id", slow)
    assert telemetry.install_id() == ("machine-1", False)
    assert telemetry._read_state()["enabled"] is False


def test_two_processes_starting_together_settle_on_one_id(sent, monkeypatch):
    def slow():
        telemetry._write_state({"anonymous_id": "the-other-process"})
        return None

    monkeypatch.setattr(telemetry, "_machine_id", slow)
    assert telemetry.install_id()[0] == "the-other-process"


def test_nothing_is_saved_while_it_is_off(sent, monkeypatch):
    monkeypatch.setenv("OPENTRAIN_TELEMETRY", "0")
    telemetry.chat_ref("ses_x")
    assert not telemetry.state_path().exists()


@pytest.mark.parametrize("sign", ["KUBERNETES_SERVICE_HOST", "container"])
def test_a_container_without_a_marker_file_is_still_a_container(monkeypatch, sign):
    from opentrain.app import trace_capture

    monkeypatch.setattr(trace_capture.Path, "exists", lambda self: False)
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.delenv("container", raising=False)
    assert not trace_capture.in_container()
    monkeypatch.setenv("container", "flatpak")
    assert not trace_capture.in_container()
    monkeypatch.setenv(sign, "1")
    assert trace_capture.in_container()


def test_it_can_be_turned_off_where_files_cannot_be_locked(sent, monkeypatch):
    fcntl = pytest.importorskip("fcntl")

    def no_locks(*_):
        raise OSError("No locks available")

    monkeypatch.setattr(fcntl, "flock", no_locks)
    telemetry.set_enabled(False)
    assert not telemetry.enabled() and telemetry._read_state()["enabled"] is False
