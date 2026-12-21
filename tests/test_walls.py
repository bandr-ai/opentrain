"""When the agent hits a wall, OpenTrain offers routes: what this machine can use reaches every agent that plans
(names only, never a secret), a failure on a missing key, tool or dependency comes back with the other routes
here, failures of the same kind in a row get a note to change approach and are recorded, and a fixed-price job
that ran a fraction of its expected time is counted for that fraction, not the whole estimate."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import cost, walls
from opentrain.kernel.loop_guard import FAILS_ALLOWED, LoopGuard


@pytest.fixture
def machine(monkeypatch):
    """A machine with one model key, a coding-agent login and a GPU account (no real check runs)."""
    from opentrain.kernel import integrations
    from opentrain.kernel.engines import agents

    walls._cache.clear()
    on = {"anthropic", "modal"}
    monkeypatch.setattr(integrations, "status", lambda iid: {"connected": iid in on})
    monkeypatch.setitem(agents.AGENTS, "claude-code", SimpleNamespace(connected=lambda: (True, "/bin/claude")))
    monkeypatch.setitem(agents.AGENTS, "codex", SimpleNamespace(connected=lambda: (False, "not signed in")))
    for var in [v for v in __import__("os").environ if v.endswith("_API_KEY")]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SOMEVENDOR_API_KEY", "sk-secret-value-123")
    yield
    walls._cache.clear()


def test_the_capability_list_names_keys_logins_and_gpus_never_a_secret(machine):
    caps = walls.capabilities()
    text = "\n".join(walls.lines(caps))
    assert "ANTHROPIC_API_KEY" in text and "SOMEVENDOR_API_KEY" in text
    assert "sk-secret-value-123" not in text  # names only
    assert "claude-code" in text and "codex" not in text  # signed in or not, checked without starting a CLI
    assert "`modal/<hf id>`" in text and "vLLM" in text  # open models can be served on the GPU account
    assert len(text) < 900  # a few short lines


def test_the_capability_list_includes_the_projects_data_and_the_chats_money_and_time(machine, tmp_path):
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    caps = walls.capabilities(project, sid)
    text = "\n".join(walls.lines(caps))
    assert "no spend cap" in text and "no time limit" in text
    assert "budget and time" not in "\n".join(walls.lines(caps, budget=False))


def test_research_and_the_recipe_agent_get_the_capability_list(machine, tmp_path, monkeypatch):
    from opentrain.kernel.tools import recipe_design as RD

    ctx = SimpleNamespace(project=SimpleNamespace(state=tmp_path, session=lambda sid: {}), session_id="s")
    monkeypatch.setattr(RD, "_chat", lambda ctx: "s")
    got = "\n".join(RD.machine_lines(ctx, data=False))
    assert got.startswith("What this machine can use now") and "ANTHROPIC_API_KEY" in got


@pytest.mark.parametrize(("error", "kind"), [
    ("SOMEVENDOR_API_KEY is not set", "key"),
    ("Error: no API key found for the teacher", "key"),
    ("HTTP 401 Unauthorized from the provider", "key"),
    ("bash: ffmpeg: command not found", "tool"),
    ("ModuleNotFoundError: No module named 'optimum'", "dependency"),
    ("ERROR: ResolutionImpossible: optimum-onnx requires transformers<4.50", "dependency"),
    ("ValueError: the grader returned nothing", None),
    ("step 401/500 done", None),
])
def test_a_missing_key_tool_or_dependency_is_a_wall(error, kind):
    assert walls.wall(error) == kind


def test_a_wall_comes_back_with_the_other_routes_this_machine_has(machine):
    h = walls.hint("SOMEVENDOR_API_KEY is not set")
    assert "not the end of the step" in h and "ANTHROPIC_API_KEY" in h and "claude-code" in h and "modal/" in h
    assert "SOMEVENDOR_API_KEY" not in h.split("other routes here:", 1)[1]  # the key that failed is not a route
    assert "dropping the step is your call" in h and "evidence" not in h
    dep = walls.hint("ResolutionImpossible: x requires transformers<4.50")
    assert "own image" in dep and "run command" in dep  # the existing way to give a step its own environment
    assert walls.hint("ValueError: bad shape") is None


def test_a_wall_with_no_other_route_says_what_is_missing(monkeypatch):
    h = walls.hint("SOMEVENDOR_API_KEY is not set", {"keys": [], "logins": [], "gpus": []})
    assert "no other model key" in h and "ask key" in h


def test_failures_of_the_same_kind_in_a_row_get_one_note_and_are_recorded():
    g = LoopGuard()
    notes = [g.record("data_generate", {"n": i}, f"ModuleNotFoundError: No module named 'pkg{i}'", failed=True)
             for i in range(3)]
    assert notes[:2] == [None, None] and "3 failures of the same kind in a row" in notes[2]
    assert "change approach" in notes[2]
    assert [{k: h[k] for k in ("source", "kind", "n")} for h in g.streak_hits] == [{"source": "tool", "kind": "import",
                                                                                   "n": 3}]
    assert not g.stop  # a note, never a stop or a refusal


def test_a_success_or_a_different_failure_breaks_the_streak():
    g = LoopGuard()
    g.record("t", {"a": 1}, "ToolError: rows 12 are missing field 'x'", failed=True)
    g.record("t", {"a": 2}, "ToolError: rows 40 are missing field 'y'", failed=True)
    g.record("t", {"a": 3}, "ok", failed=False)
    assert g.record("t", {"a": 4}, "ToolError: rows 7 are missing field 'z'", failed=True) is None
    g.record("t", {"a": 5}, "ToolError: rows 3 are missing field 'z'", failed=True)
    assert g.record("t", {"a": 6}, "something else broke", failed=True) is None
    assert g.streak_hits == []


def test_two_errors_that_differ_only_in_numbers_paths_or_names_are_the_same_kind():
    assert walls.signature("ToolError: /a/b.py line 12 has 'foo'") == walls.signature("ToolError: /c.py line 9 has 'bar'")
    assert walls.signature("CUDA out of memory on step 3") == "oom"
    assert walls.signature("ToolError: rows missing") != walls.signature("ToolError: grader failed")


def _job(i, state, kind="import", ended=None, sid="s"):
    return {"id": f"j{i}", "session_id": sid, "state": state, "failure": {"kind": kind, "evidence": "x"},
            "time": {"ended": ended if ended is not None else float(i)}}


def test_a_chats_jobs_that_fail_the_same_way_in_a_row_are_a_streak():
    jobs = [_job(1, "failed"), _job(2, "failed"), _job(3, "cancelled"), _job(4, "failed")]
    assert walls.job_streak(jobs, jobs[-1]) == 3  # a cancel neither breaks nor adds
    jobs = [_job(1, "failed"), _job(2, "succeeded"), _job(3, "failed"), _job(4, "failed")]
    assert walls.job_streak(jobs, jobs[-1]) == 2
    jobs = [_job(1, "failed", "oom"), _job(2, "failed"), _job(3, "failed", sid="other"), _job(4, "failed")]
    assert walls.job_streak(jobs, jobs[-1]) == 2  # another kind, or another chat's job, is not this streak


def test_a_failed_jobs_news_carries_the_routes_and_the_streak(tmp_path, machine):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project

    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    told: list[str] = []
    project.services["runner"] = SimpleNamespace(prompt=lambda s, text, **k: told.append(text))
    jobs = Jobs(project)
    try:
        for i in range(3):
            j = project.store.create("job", {"kind": "command", "title": f"export {i}", "state": "failed",
                                             "session_id": sid, "error": "RuntimeError: exit code 1",
                                             "failure": {"kind": "import", "fix": "pin it", "evidence": f"ModuleNotFoundError: No "
                                                         f"module named 'm{i}'"},
                                             "time": {"started": time.time(), "ended": time.time() + i}})
            jobs._notify(j["id"], None)
        assert "own image" in told[0] and "failures of the same kind" not in told[1]
        assert "3 failures of the same kind in a row (import)" in told[2]
        assert project.store.get("job", j["id"])["streak"] == {"kind": "import", "n": 3}
    finally:
        jobs.close()


# ------------------------------------------------------------------ keys that work

@pytest.fixture
def keys(machine, monkeypatch):
    """Three keys: one the provider accepts, one it refuses, one with no known check. The check is faked."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-good")
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-dead")
    from opentrain.kernel import integrations

    on = {"anthropic", "fireworks", "modal"}
    monkeypatch.setattr(integrations, "status", lambda iid: {"connected": iid in on})
    asked: list[str] = []

    def check(var, key):
        asked.append(var)
        return {"sk-good": "ok", "fw-dead": "invalid"}.get(key, "unchecked")

    monkeypatch.setattr(walls, "check_key", check)
    walls._checked.clear()
    return asked


def test_a_key_the_provider_refused_is_left_off_the_routes_and_named_invalid(keys):
    caps = walls.capabilities()
    text = "\n".join(walls.lines(caps))
    routes = next(ln for ln in text.splitlines() if ln.startswith("- API keys"))
    assert "ANTHROPIC_API_KEY" in routes and "FIREWORKS_API_KEY" not in routes
    assert "SOMEVENDOR_API_KEY (present, unchecked)" in routes  # no known check: listed, marked unchecked
    assert "FIREWORKS_API_KEY: invalid (the provider said so)" in text
    assert sorted(keys) == ["ANTHROPIC_API_KEY", "FIREWORKS_API_KEY"]  # a key with no known check is not sent


def test_each_key_is_checked_once_per_process_and_kept_on_disk_by_a_hash(keys):
    walls.capabilities()
    walls._cache.clear()  # the list is built again: the keys are not asked about again
    walls.capabilities()
    assert len(keys) == 2
    from opentrain.kernel.home import home

    kept = (home() / "key-checks.json").read_text()
    assert "sk-good" not in kept and "fw-dead" not in kept and '"invalid"' in kept and '"ok"' in kept
    walls._checked.clear()
    walls._cache.clear()  # a new process: the answers come from disk
    walls.capabilities()
    assert len(keys) == 2  # a new process reads both answers from disk


def test_a_slow_check_never_holds_the_list_up(machine, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    from opentrain.kernel import integrations

    monkeypatch.setattr(integrations, "status", lambda iid: {"connected": iid == "openai"})
    monkeypatch.setattr(walls, "KEY_WAIT_S", 0.2)
    monkeypatch.setattr(walls, "check_key", lambda var, key: time.sleep(2) or "invalid")
    walls._checked.clear()
    t0 = time.monotonic()
    caps = walls.capabilities()
    assert time.monotonic() - t0 < 1.5 and "OPENAI_API_KEY" in caps["keys"] and "OPENAI_API_KEY" in caps["unchecked"]


def test_the_real_check_reads_a_refusal_as_invalid_and_anything_else_as_unchecked(monkeypatch):
    import io
    import urllib.error

    def refuse(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b""))

    def down(req, timeout):
        raise OSError("offline")

    monkeypatch.setattr(walls.urllib.request, "urlopen", refuse)
    assert walls.ask_provider("FIREWORKS_API_KEY", "fw") == "invalid"
    monkeypatch.setattr(walls.urllib.request, "urlopen", down)
    assert walls.ask_provider("FIREWORKS_API_KEY", "fw") == "unchecked"
    assert walls.ask_provider("SOMEVENDOR_API_KEY", "x") == "unchecked"  # no known check: no call


def test_the_claude_subscription_token_is_a_login_not_a_key(machine, monkeypatch):
    from opentrain.kernel import integrations
    from opentrain.kernel.engines import agents

    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
    monkeypatch.setitem(agents.AGENTS, "claude-code", SimpleNamespace(connected=lambda: (False, "")))
    monkeypatch.setattr(integrations, "status", lambda iid: {"connected": iid == "claude_subscription"})
    caps = walls.capabilities()
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in caps["keys"] and "claude-code (subscription token)" in caps["logins"]


# ------------------------------------------------------------------ reroute, don't drop

def test_a_refused_key_gets_the_steps_other_routes_without_it(keys):
    h = walls.hint("HTTP 401 from api.fireworks.ai: The API key you provided is invalid")
    assert "FIREWORKS_API_KEY, which the provider refused" in h
    routes = h.split("other routes here:", 1)[1]
    assert "FIREWORKS_API_KEY" not in routes and "ANTHROPIC_API_KEY" in routes
    assert "claude-code" in routes and "modal/<hf id>" in routes  # a login and an open model on the GPU account
    assert "one plain sentence" in h


def test_a_missing_tool_gets_places_to_run_it_not_model_routes(machine, monkeypatch):
    monkeypatch.setattr(walls.shutil, "which", lambda name: "/usr/bin/docker")
    walls._cache.clear()
    h = walls.hint("bash: sox: command not found")
    assert "a missing tool (sox)" in h and "`run command` with `image`/`pip` on modal" in h and "Docker" in h
    assert "API keys" not in h and "coding-agent logins" not in h


# ------------------------------------------------------------------ shell output counts as a wall

@pytest.mark.parametrize(("command", "output", "kind"), [
    ("python gen.py", "openai.AuthenticationError: The API key you provided is invalid.", "key"),
    ("curl -s https://api.example.com/v1/x", '{"error": {"code": 401, "message": "Unauthorized: bad token"}}', "key"),
    ("python gen.py", "Traceback ...\nRuntimeError: FIREWORKS_API_KEY is not set", "key"),
    ("python gen.py", "HTTP 403 Forbidden: this key cannot access the model", "key"),
    ("sox a.wav b.wav", "bash: sox: command not found", "tool"),
    ("python train.py", "step 401/500 loss 0.31", None),
    ("python train.py", "reading OPENAI_API_KEY from the environment", None),
    ("grep -rn 'invalid' src | head", "src/x.py:3: raise ValueError('The API key you provided is invalid')", None),
    ("cat notes.md", "If you see 401 Unauthorized, the token expired.", None),
])
def test_auth_and_missing_key_errors_in_shell_output_are_walls(command, output, kind):
    assert walls.shell_wall(command, output) == kind


def test_streaks_group_by_the_key_not_the_wording():
    g = LoopGuard()
    outs = ["Error code: 401 - FIREWORKS_API_KEY invalid", "fireworks.ai answered 403: token unauthorized",
            "The API key you provided is invalid (api.fireworks.ai, request 8f3a)"]
    notes = [g.record("shell", {"command": f"python gen.py --n {i}"}, o, failed=True) for i, o in enumerate(outs)]
    assert notes[:2] == [None, None] and "(key: FIREWORKS_API_KEY)" in notes[2]
    assert walls.signature("bash: sox: command not found") == walls.signature("/bin/sh: 1: sox: not found")
    assert walls.signature("bash: sox: command not found") != walls.signature("bash: ffmpeg: command not found")


def test_the_shell_marks_a_wall_in_its_output(tmp_path):
    import asyncio

    from opentrain.kernel.project import Project
    from opentrain.kernel.tools.general import _shell

    project = Project(tmp_path, state=tmp_path / "state")
    ctx = SimpleNamespace(project=project, agent=SimpleNamespace(name="train"), progress=lambda **k: None,
                          session_id="s", call_id="c")
    said = asyncio.run(_shell(ctx, "echo 'Error: The API key you provided is invalid.' >&2; exit 1"))
    assert said.metadata["wall"] == "key"
    assert "wall" not in asyncio.run(_shell(ctx, "python3 -c 'print(1)'")).metadata
    # a warning in the output of a command that exited 0 is not a failure
    ok = asyncio.run(_shell(ctx, "echo 'Warning: HF_TOKEN is not set; downloading anonymously'; echo 'accuracy 0.71'"))
    assert "wall" not in ok.metadata and ok.metadata["exit"] == 0


def test_a_shell_call_repeating_a_failure_is_refused_until_a_file_it_reads_changes(tmp_path):
    """A key wall in a shell command whose error carries a timestamp ran 30 times with no refusal: shell was exempt
    from the repeat guard because its script can be edited. Now the same command with the same files is refused
    after the usual count, and an edit to a file it reads makes it a new input."""
    import os

    script = tmp_path / "train.py"
    script.write_text("print(1)\n")
    g = LoopGuard(root=tmp_path)
    call = {"command": "python train.py 2>&1 | tail -50"}
    ran = 0
    for i in range(30):
        if g.refusal("shell", call) is None:
            ran += 1
            g.record("shell", call, f"[12:00:{i:02d}] OPENAI_API_KEY is not set", failed=True)
    assert ran == FAILS_ALLOWED and g.stop  # refused after the usual count; asking again ends the turn
    g = LoopGuard(root=tmp_path)
    for i in range(4):  # train.py edited between runs: each fails on another line, never refused
        assert g.refusal("shell", call) is None
        g.record("shell", call, f"Traceback: line {i}: NameError", failed=True)
        script.write_text(f"print({i + 2})\n")
        os.utime(script, ns=(10**18 + i, 10**18 + i))
    (tmp_path / "data").mkdir()
    (tmp_path / "run.sh").write_text("python train.py | tee run.log\n")
    g.record("job_command", {"title": "t", "command": "bash run.sh"}, "Error: bad", failed=True)
    g.record("job_command", {"title": "t", "command": "bash run.sh"}, "Error: bad", failed=True)
    assert "already failed 2 times" in g.refusal("job_command", {"title": "t", "command": "bash run.sh"})
    # what a failing run writes in its tree (a log, an output) does not make the same call new
    (tmp_path / "run.log").write_text("Error: bad")
    (tmp_path / "data" / "rows.jsonl").write_text("{}")
    os.utime(tmp_path / "data" / "rows.jsonl", ns=(2 * 10**18, 2 * 10**18))
    assert "already failed 2 times" in g.refusal("job_command", {"title": "t", "command": "bash run.sh"})
    (tmp_path / "run.sh").write_text("python train.py --fixed | tee run.log\n")  # the script it names changed
    os.utime(tmp_path / "run.sh", ns=(3 * 10**18, 3 * 10**18))
    assert g.refusal("job_command", {"title": "t", "command": "bash run.sh"}) is None
    for _ in range(2):
        g.record("data_build", {"name": "x"}, "Error: bad", failed=True)
    assert "already failed 2 times" in g.refusal("data_build", {"name": "x"})  # a tool call is refused as before


def test_a_refused_key_is_a_wall_whatever_the_exit_code_a_missing_one_only_on_failure():
    from opentrain.kernel.walls import shell_wall

    assert shell_wall("python train.py 2>&1 | tail -5", "openai.AuthenticationError: 401 invalid api key",
                      failed=False) == "key"
    assert shell_wall("python eval.py", "Warning: HF_TOKEN is not set; downloading anonymously",
                      failed=False) is None
    assert shell_wall("python eval.py", "Error: HF_TOKEN is not set", failed=True) == "key"


# ------------------------------------------------------------------ spend matches the bill

def test_a_fixed_estimate_is_counted_for_the_time_it_ran_at_the_rate_it_implies():
    def accrued(quote, minutes, secs):
        got = cost.accrued({"estimate_usd": quote, "expected_minutes": minutes, "began": 100.0}, 100.0 + secs, "t")
        return got and got["usd"]
    assert accrued(0.4, 40, 131) == pytest.approx(0.4 * 131 / 2400, abs=1e-4)  # failed after two minutes
    assert accrued(1.0, 20, 3600) == 3.0  # ran three times as long as priced: three times the quote
    assert accrued(0.3, None, 5) is None  # no expected time: no rate, so it stays a quote
    assert accrued(None, 10, 60) is None
