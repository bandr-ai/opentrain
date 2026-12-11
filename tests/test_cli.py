import json
import subprocess
import sys
import urllib.request
from http.cookiejar import CookieJar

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


def test_plain_web_sets_a_new_project_up_for_a_coding_model(live):
    (live.proj / "Trainfile").unlink(missing_ok=True)
    r = _run(live, "web", "--no-open")  # no flag: every project starts ready for a coding model
    text = (live.proj / "Trainfile").read_text()
    assert "Qwen/Qwen3.5-4B" in text and "$30 per chat" in text and "Hack Hour" not in text
    assert "GPU account" in r.stdout and "Docker" in r.stdout and "Hack Hour" in r.stdout
    (live.proj / "Trainfile").write_text("budget  $5 per chat\n")
    _run(live, "web", "--no-open")  # the person's own Trainfile is never replaced
    assert (live.proj / "Trainfile").read_text() == "budget  $5 per chat\n"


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


def test_hack_hour_writes_a_ready_trainfile_once(tmp_path):
    from opentrain.app.commands.top import hack_checks, hack_trainfile
    from opentrain.kernel import trainfile

    for provider in ("modal", "runpod"):  # the GPU account set up here is proposed, never Tinker
        t = trainfile.parse(hack_trainfile(provider))
        assert t.trainer == provider and t.base_model == "Qwen/Qwen3.5-4B" and t.budget.describe() == "$30 per chat"
        assert t.serve_gpus == ["L40S"]
    assert trainfile.parse(hack_trainfile()).trainer in ("modal", "runpod")
    names = [w for w, _, _ in hack_checks(tmp_path)]
    assert any("Docker" in n for n in names) and any("GPU account" in n for n in names)


def test_web_checks_say_how_to_install_modal_when_the_trainfile_trains_there(tmp_path, monkeypatch):
    from opentrain.app.commands import top

    (tmp_path / "Trainfile").write_text(top.hack_trainfile("modal"))
    monkeypatch.setattr(top, "modal_installed", lambda: False)
    row = next(c for c in top.hack_checks(tmp_path) if "modal package" in c[0])
    assert row[1] is False and "uv pip install modal" in row[2] and "opentrain-cli[modal]" in row[2]
    monkeypatch.setattr(top, "modal_installed", lambda: True)
    assert next(c for c in top.hack_checks(tmp_path) if "modal package" in c[0])[1] is True
    (tmp_path / "Trainfile").write_text(top.hack_trainfile("runpod"))
    assert not [c for c in top.hack_checks(tmp_path) if "modal package" in c[0]]
