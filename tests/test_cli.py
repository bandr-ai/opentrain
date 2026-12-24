import json
import subprocess
import sys
import urllib.request
from http.cookiejar import CookieJar

import pytest

from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.state import state_dir


def _run(live, *args, input_text=None):
    return subprocess.run([sys.executable, "-m", "opentrain", *args, "--server", live.url, "--password", live.password,
                           "--dir", str(live.proj)], capture_output=True, text=True, timeout=60,
                          input=input_text if input_text is not None else "")


def test_run_prints_the_answer_and_tool_lines(live):
    ScriptedProvider.register("cli1", [["Checking.", {"tool": "status", "input": {}}], ["Nothing is live yet."]])
    r = _run(live, "run", "--model", "scripted/cli1", "how", "are", "things")
    assert r.returncode == 0, r.stderr
    assert "Nothing is live yet." in r.stdout
    assert "✓ status" in r.stderr


def test_run_unattended_denies_asks(live, asking):
    ScriptedProvider.register("cli2", [[{"tool": "shell", "input": {"command": "echo hi"}}], ["could not run it"]])
    r = _run(live, "run", "--model", "scripted/cli2", "run echo")
    assert r.returncode == 0
    assert "✗ shell" in r.stderr and "nobody can give it" in r.stderr


def test_run_yes_approves(live):
    ScriptedProvider.register("cli3", [[{"tool": "shell", "input": {"command": "echo approved-run"}}], ["ran"]])
    r = _run(live, "run", "--yes", "--model", "scripted/cli3", "run echo")
    assert r.returncode == 0 and "✓ shell" in r.stderr


def test_run_json_and_slash_commands(live):
    ScriptedProvider.register("cli4", [["status here"]])
    r = _run(live, "run", "--json", "--model", "scripted/cli4", "/status")
    types = [json.loads(line)["type"] for line in r.stdout.splitlines() if line.startswith("{")]
    assert "message.created" in types and "part.delta" in types


def test_plain_web_writes_no_trainfile_and_says_what_this_machine_has(live):
    (live.proj / "Trainfile").unlink(missing_ok=True)
    r = _run(live, "web", "--no-open")
    assert not (live.proj / "Trainfile").exists()  # nothing is written into the folder
    assert "the agent's model" in r.stdout and "Only when a plan needs them" in r.stdout
    assert "Docker, for coding tasks" in r.stdout and "GPU account" in r.stdout and "Hack Hour" not in r.stdout
    (live.proj / "Trainfile").write_text("sealed  20%\n")
    _run(live, "web", "--no-open")  # the person's own Trainfile is never replaced
    assert (live.proj / "Trainfile").read_text() == "sealed  20%\n"


@pytest.mark.web_bundle
def test_web_link_signs_in_and_serves_the_dashboard(live):
    r = _run(live, "web", "--no-open")
    link = next(w for w in r.stdout.split() if w.startswith("http"))
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
    page = opener.open(link).read().decode()
    assert "<html" in page
    home = json.loads(opener.open(live.url + "/api/home").read())
    assert home["state"] == str(state_dir(live.proj))


def test_help_lists_the_verbs(live):
    r = subprocess.run([sys.executable, "-m", "opentrain", "--help"], capture_output=True, text=True)
    assert "run" in r.stdout and "model" in r.stdout and "web" in r.stdout


def test_run_follows_a_job_to_the_end(live):
    """The agent starts an eval and ends its turn; `run` waits for the job and the turn it wakes."""
    c = live.client(live.proj)
    content = "".join(json.dumps({"question": f"q{i}", "answer": "done"}) + "\n" for i in range(30))
    c.post("/api/dataset/fj/upload", {"filename": "fj.jsonl", "content": content})
    c.patch("/api/dataset/fj", {"grader": {"type": "exact"}})
    ScriptedProvider.register("fj-model", [])
    ScriptedProvider.register("cli5", [
        [{"tool": "dataset_eval", "input": {"name": "fj", "model": "scripted/fj-model"}}],
        ["Started the eval; waiting for it."],
        ["The eval finished: all rows passed."]])
    r = _run(live, "run", "--yes", "--model", "scripted/cli5", "evaluate fj")
    assert r.returncode == 0, r.stderr
    assert "eval scripted/fj-model on fj succeeded" in r.stderr, r.stderr
    assert "The eval finished" in r.stdout, r.stdout
    ScriptedProvider.register("cli6", [[{"tool": "dataset_eval", "input": {"name": "fj", "model": "scripted/fj-model"}}],
                                       ["started"]])
    r = _run(live, "run", "--yes", "--detach", "--model", "scripted/cli6", "x")
    assert r.returncode == 0 and "waiting for the job" not in r.stderr


def test_run_follows_a_timed_run_through_its_rests_to_the_final_report(live, monkeypatch):
    """The agent's replies carry no work, so the run rests: `run` used to return there, with the server waking the
    agent (and spending) after it."""
    from opentrain.kernel import autonomy
    from opentrain.kernel.loop import Runner

    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.5,))
    monkeypatch.setattr(Runner, "DEADLINE_EVERY", 0.5)
    ScriptedProvider.register("cli7", [["Nothing left."]] * 400)
    r = _run(live, "run", "--autonomous", "--minutes", "0.1", "--model", "scripted/cli7", "go")
    assert r.returncode == 0, r.stderr
    assert "woken again after a pause" in r.stderr
    c = live.client(live.proj)
    s = next(x for x in c.get("/api/session") if x.get("model") == "scripted/cli7")
    assert s["metadata"].get("auto_cut") and not s["metadata"].get("autonomous")  # it ended by its limit


def test_a_timed_run_whose_model_is_not_there_says_so_and_returns(live, monkeypatch):
    from opentrain.kernel.loop import Runner

    monkeypatch.setattr(Runner, "DEADLINE_EVERY", 0.5)
    r = _run(live, "run", "--autonomous", "--minutes", "60", "--model", "nosuch/model", "go")
    assert r.returncode == 1 and "nosuch" in r.stderr, r.stderr
    c = live.client(live.proj)
    s = next(x for x in c.get("/api/session") if x.get("model") == "nosuch/model")
    assert s["metadata"].get("auto_held")  # writing to it, once the model is there, starts the run


def test_a_timed_run_shows_what_its_engine_failed_on_while_it_waits(live, monkeypatch):
    """A wrong key was shown only when the time was up: hours of silence."""
    from opentrain.kernel import autonomy
    from opentrain.kernel.loop import Runner

    monkeypatch.setattr(Runner, "DEADLINE_EVERY", 0.5)
    monkeypatch.setattr(autonomy, "TIMED_PAUSES", (0.5,))

    async def refused(self, req):
        raise RuntimeError("401 invalid api key")
        yield

    ScriptedProvider.register("cli9", [["ok"]])
    monkeypatch.setattr(ScriptedProvider, "stream", refused)
    r = _run(live, "run", "--autonomous", "--minutes", "0.05", "--model", "scripted/cli9", "go")
    assert r.returncode == 1
    assert r.stderr.index("401 invalid api key") < r.stderr.index("woken again after a pause")


def test_run_waits_for_the_final_report_of_an_agent_busy_at_the_limit(live, monkeypatch):
    from opentrain.kernel.loop import Runner

    monkeypatch.setattr(Runner, "DEADLINE_EVERY", 0.5)
    ScriptedProvider.register("cli8", [[{"tool": "shell", "input": {"command": "sleep 30"}}], ["The final report."]])
    r = _run(live, "run", "--autonomous", "--minutes", "0.05", "--model", "scripted/cli8", "go")
    assert r.returncode == 0 and "The final report." in r.stdout, r.stderr
    assert "interrupted by the user" not in r.stderr


def test_first_run_checks_require_only_the_agents_model(tmp_path, monkeypatch):
    from opentrain.app.commands import top
    from opentrain.kernel import engines

    monkeypatch.setattr(engines, "engine_check", lambda: ("claude-code/default", engines.NO_ENGINE))
    required, optional = top.first_run_checks(tmp_path)
    assert len(required) == 1 and required[0].ready is False and "Install Claude Code" in required[0].fix
    names = [c.what for c in optional]
    assert any("Docker" in n for n in names) and any("GPU account" in n for n in names)


def test_web_checks_say_how_to_install_modal_when_the_trainfile_trains_there(tmp_path, monkeypatch):
    from opentrain.app.commands import top

    (tmp_path / "Trainfile").write_text("trainer  modal\n")
    monkeypatch.setattr(top, "modal_installed", lambda: False)
    def modal_row():
        return next((c for c in top.first_run_checks(tmp_path)[1] if "modal package" in c.what), None)

    row = modal_row()
    assert row.ready is False and "uv pip install modal" in row.fix and "opentrain-cli[modal]" in row.fix
    monkeypatch.setattr(top, "modal_installed", lambda: True)
    assert modal_row().ready is True
    (tmp_path / "Trainfile").write_text("trainer  runpod\n")
    assert modal_row() is None


def test_jobs_stop_keeps_what_a_training_job_trained_unless_told_not_to():
    """Ctrl-C's hint is the plain command: by default it keeps what the job trained, like the web's Stop."""
    import types

    from opentrain.app.commands import top
    from opentrain.kernel.tools.train import job_stop

    assert top._stopped_line({"running": [{"kind": "train", "id": "j1", "title": "sft"}]}).endswith(
        "stop it: ot jobs stop job_id=j1")
    asked = []
    jobs = types.SimpleNamespace(cancel=lambda jid, by, keep: asked.append(keep) or {"id": jid, "state": "running"})
    ctx = types.SimpleNamespace(project=types.SimpleNamespace(services={"jobs": jobs}))
    job_stop(ctx, "j1")
    job_stop(ctx, "j1", keep=False)
    assert asked == [True, False]
