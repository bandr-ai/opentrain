"""A job stays with the Modal account it was launched on, whichever profile is active later."""

import ast
import datetime as dt
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness import NO_GRAPH
from test_managed_job import PREDICT, _call, _job_id, _status, _wait, fake_modal  # noqa: F401

import opentrain
from opentrain.kernel import managed_job as mj
from opentrain.serve import gpus as _gpus
from opentrain.serve import modal_account as acc

REAL_APPS = _gpus._modal_apps  # conftest turns it off in each test


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    """~/.modal.toml with two profiles; call it with the one to activate."""
    path = tmp_path / "modal.toml"
    for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(path))

    def activate(name):
        path.write_text("".join(f'[{p}]\ntoken_id = "id-{p}"\ntoken_secret = "s"\n'
                                + ("active = true\n" if p == name else "") for p in ("old", "new")))

    activate("old")
    return activate


@pytest.fixture
def sdk_on_old(monkeypatch):
    """Modal's SDK as a server holds it: its own client is signed in to "old" for good, whatever is active later."""
    fake = SimpleNamespace(
        Client=SimpleNamespace(from_credentials=lambda tid, secret: tid))
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setattr(acc, "_clients", {})


def test_a_call_goes_to_the_job_s_account_else_the_active_one(profiles, sdk_on_old, monkeypatch):
    assert acc.sdk() == {"client": "id-old"} and acc.cli_env() is None
    profiles("new")
    assert acc.sdk() == {"client": "id-new"}, "the switch is seen without a restart"
    with acc.using("old"):
        assert acc.sdk() == {"client": "id-old"} and acc.cli_env()["MODAL_PROFILE"] == "old"
        assert acc.cli_env({"A": "1"}) == {"A": "1", "MODAL_PROFILE": "old"}
    with acc.using("removed since"):  # no other account is asked in its place
        for ask in (acc.sdk, acc.cli_env):
            with pytest.raises(acc.AccountGone):
                ask()
        assert acc.shell_env() is None
    monkeypatch.setenv("MODAL_TOKEN_ID", "id-env")  # Modal connected in Settings
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "s")
    assert acc.active() is None and acc.cli_env() is None
    assert acc.sdk() == {"client": "id-env"}, "the SDK follows it too, not the client it made before"
    with acc.using("old"):
        assert acc.sdk() == {"client": "id-old"}
        assert acc.cli_env({"MODAL_TOKEN_ID": "id-env", "MODAL_TOKEN_SECRET": "s"}) == {"MODAL_PROFILE": "old"}


def test_a_config_that_marks_no_profile_uses_the_default_one(profiles):
    Path(acc.os.environ["MODAL_CONFIG_PATH"]).write_text('[default]\ntoken_id = "id-d"\ntoken_secret = "s"\n')
    assert acc.active() == "default"


@pytest.fixture
def modal_cli(monkeypatch):
    """``modal`` on the command line: "ap-1" runs in the account "old" until it is stopped there."""
    from opentrain.recipes.backends import modal_backend as mb
    from opentrain.serve import gpus

    monkeypatch.setattr(mb, "configured", lambda: (True, "ready"))
    monkeypatch.setattr(gpus.time, "sleep", lambda s: None)
    live = {"ap-1"}

    def run(argv, env=None, **k):
        env = acc.os.environ if env is None else env
        old = not env.get("MODAL_TOKEN_ID") and (env.get("MODAL_PROFILE") or acc.active()) == "old"
        out, words = "[]", argv[3:]
        if words[:2] == ["app", "list"] and old and live:
            out = '[{"app_id": "ap-1", "description": "opentrain-job-k1", "state": "ephemeral", "tasks": "1"}]'
        if words[:2] == ["app", "stop"]:
            if not old:
                return SimpleNamespace(returncode=1, stdout="", stderr="No App with ID 'ap-1' found.")
            live.discard("ap-1")
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(gpus, "subprocess", SimpleNamespace(run=run, DEVNULL=None, TimeoutExpired=TimeoutError))
    monkeypatch.setattr(gpus, "_modal_apps", REAL_APPS)
    monkeypatch.setattr(mb, "_deployments", dict)
    monkeypatch.setenv("OPENTRAIN_GPUS_FILE", str(Path(acc.os.environ["MODAL_CONFIG_PATH"]).with_name("gpus.json")))
    return live


def _switch(how, profiles, monkeypatch):
    if how == "connected in Settings":
        monkeypatch.setenv("MODAL_TOKEN_ID", "id-env")
        monkeypatch.setenv("MODAL_TOKEN_SECRET", "s")
        return
    profiles("new")
    if how == "removed":
        path = Path(acc.os.environ["MODAL_CONFIG_PATH"])
        path.write_text("[new]" + path.read_text().split("[new]")[1])


@pytest.mark.parametrize("how", ["switched", "connected in Settings", "removed"])
def test_a_gpu_is_never_called_released_while_its_app_runs(profiles, modal_cli, monkeypatch, how):
    """Another account answers "no such app", which reads as stopped: the app of a gone account is not known."""
    from opentrain.kernel import remote
    from opentrain.serve import gpus

    _switch(how, profiles, monkeypatch)
    with acc.using("old"):
        seen = remote.ModalJob("k1").state({"app_id": "ap-1"})
    rec = gpus.release_job({"modal_app": "ap-1", "modal_profile": "old"})
    stopped = mj.main(["stop", "opentrain-job-k1", "old"])
    if how == "removed":
        assert (seen.state, rec["state"], stopped, modal_cli) == ("unknown", "failed", 1, {"ap-1"})
    else:
        assert (seen.state, rec["state"], stopped, modal_cli) == ("running", "released", 0, set())


@pytest.mark.parametrize("how", ["switched", "removed"])
def test_the_gpu_check_looks_in_the_account_an_app_was_started_in(profiles, modal_cli, monkeypatch, how):
    from opentrain.serve import gpus

    gpus.remember("modal", "training", "ap-1", name="opentrain-train", job_id="j1")
    assert gpus.registry()["ap-1"]["modal_profile"] == "old"
    monkeypatch.setattr(gpus, "_job_over", lambda entry: True)  # its worker died: nothing else will stop it
    monkeypatch.setattr(gpus, "_still_orphan", lambda it: True)
    _switch(how, profiles, monkeypatch)
    lines = gpus.reconcile()
    if how == "removed":
        assert modal_cli == {"ap-1"} and "ap-1" in gpus.registry(), "kept until it can be asked"
    else:
        assert modal_cli == set() and "ap-1" not in gpus.registry() and "stopped a leftover" in lines[0]


def test_two_profiles_of_one_workspace_list_an_app_once(profiles, modal_cli, monkeypatch):
    from opentrain.serve import gpus

    gpus.remember("modal", "training", "ap-1", name="opentrain-train", job_id="j1", usd_per_hour=2.0)
    profiles("new")
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: [
        {"app_id": "ap-1", "description": "opentrain-train", "state": "ephemeral", "tasks": "1"}])
    assert [i.id for i in gpus.inventory(providers=("modal",))[0]] == ["ap-1"]


def test_another_account_s_server_is_not_taken_for_this_one_s(profiles, modal_cli, monkeypatch):
    """Both accounts serve one model under one name: a stop of the other's would mark this one's as stopped."""
    from opentrain.recipes.backends import modal_backend as mb
    from opentrain.serve import gpus

    base = "Qwen/Qwen3-4B"
    gpus.remember("modal", "training", "ap-1", name="opentrain-train", job_id="j1")
    profiles("new")
    monkeypatch.setattr(mb, "_deployments", lambda: {base: {}})
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: [
        {"app_id": f"ap-serve-{acc.current()}", "description": mb.app_name(base), "state": "deployed", "tasks": "0"}])
    assert [i.id for i in gpus.inventory(providers=("modal",))[0]] == ["ap-serve-new"]


def test_a_place_that_cannot_be_asked_holds_back_only_its_own_entries(profiles, modal_cli, monkeypatch):
    from opentrain.serve import gpus

    gpus.remember("modal", "training", "ap-1", name="opentrain-train", job_id="j1")
    _switch("removed", profiles, monkeypatch)
    gpus.remember("modal", "training", "ap-2", name="opentrain-train", job_id="j2")  # in "new", which lists nothing
    with gpus.locked(gpus._path()):
        gpus._write({k: {**e, "since": 0} for k, e in gpus.registry().items()})
    gpus.reconcile()
    assert set(gpus.registry()) == {"ap-1"}


def test_a_command_that_picks_its_account_keeps_its_choice(live, profiles):  # noqa: F811
    c = live.client(live.proj)
    for own in ("true modal profile activate new", "export MODAL_CONFIG_PATH=/x.toml"):
        jid = _job_id(_call(c, "job_command", view=NO_GRAPH, title=own, command=f"{own}; echo profile=$MODAL_PROFILE."))
        _wait(c, jid)
        assert "profile=." in _call(c, "job_logs", job_id=jid)["output"]


def test_an_agent_s_own_command_stays_with_its_account(live, profiles, monkeypatch):  # noqa: F811
    """The profile is switched while it runs: its `modal` calls, and what is asked of Modal for it, are not."""
    from opentrain.kernel.tools import command

    asked = []
    monkeypatch.setattr(command.ModalWatch, "check", lambda self, force=False: asked.append(acc.pinned()) or [])
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", view=NO_GRAPH, title="own", command="echo profile=$MODAL_PROFILE; sleep 2"))
    profiles("new")
    assert _wait(c, jid)["state"] == "succeeded"
    assert "profile=old" in _call(c, "job_logs", job_id=jid)["output"]
    assert asked and set(asked) == {"old"}


def test_a_job_is_stopped_in_its_account(profiles, monkeypatch):
    asked = []
    monkeypatch.setattr(mj, "stop_apps", lambda key: (asked.append((key, acc._pin())), (True, ["ok"]))[1])
    assert mj.stop_command("k1", "old").endswith("stop opentrain-job-k1 old")
    profiles("new")
    assert mj.main(["stop", "opentrain-job-k1", "old"]) == 0
    assert mj.main(["stop", "opentrain-job-k1"]) == 0  # a job launched before profiles were kept
    assert asked == [("k1", "old"), ("k1", None)]


def test_a_finished_job_is_read_from_its_own_account_after_a_switch(live, fake_modal, profiles, monkeypatch):  # noqa: F811
    from opentrain.kernel import remote

    profiles("new")
    listed, volume = [], mj._vol_list

    def vol_list(path):  # the job's folder is on the volume of the account it ran in, and nowhere else
        listed.append(acc._pin() or acc.active())
        if listed[-1] != "new":
            raise RuntimeError("NotFoundError: No such file or directory")
        return volume(path)

    def switched(fc):
        profiles("old")
        return remote.Seen("stopped", said=f"call {fc} returned")

    monkeypatch.setattr(mj, "_vol_list", vol_list)
    monkeypatch.setattr(remote, "call_state", switched)
    c = live.client(live.proj)
    (live.proj / "ce").mkdir()
    (live.proj / "ce" / "predict.py").write_text(PREDICT)
    (live.proj.parent / "pairs.jsonl").write_text('{"q": "a"}\n')
    jid = _job_id(_call(c, "job_command", view=NO_GRAPH, title="pilot", command="python3 predict.py", workdir="ce", gpu="L40S",
                        expected_minutes=10, inputs=[str(live.proj.parent / "pairs.jsonl")]))
    assert _wait(c, jid)["state"] == "succeeded", _call(c, "job_logs", job_id=jid)["output"]
    assert acc.active() == "old" and set(listed) == {"new"}
    assert _status(c, jid)["predictions"]["ok"]


def test_a_job_s_files_are_fetched_from_its_account(tmp_path, profiles, monkeypatch):
    from opentrain.kernel import job_files, rows
    from opentrain.kernel.project import Project

    p = Project(tmp_path / "w", state=tmp_path / "state")
    job = p.store.create("job", {"kind": "command", "state": "running", "entry": "x", "run_key": "k", "modal_profile": "old"})
    rows.append(Path(p.state) / "jobs", job["id"], {"file": "a.wav"})
    monkeypatch.setattr(mj, "vol_file", lambda path: (4, 5) if acc._pin() == "old" else None)
    monkeypatch.setattr(mj, "_vol_read", lambda path: acc._pin().encode())
    profiles("new")
    assert not job_files.trouble(p, job, "a.wav", ask=True)
    assert job_files.find(p, job, "a.wav").read_bytes() == b"old"


def test_what_a_job_left_is_asked_in_its_account_though_in_a_thread_of_its_own(profiles, monkeypatch):
    asked = []

    def left(key):  # the folder is in the old account only: "not found" anywhere else, which books $0
        asked.append(acc._pin())
        return {"files": 1, "starts": 1, "started_at": 5.0} if asked[-1] == "old" else {"error": "NotFoundError: no"}

    monkeypatch.setattr(mj, "left_on_volume", left)
    profiles("new")
    with acc.using("old"):
        assert mj.ran("k") == (True, 5.0, None)
    assert asked == ["old"]


def test_a_job_s_logs_are_read_in_its_account(profiles, monkeypatch):
    from opentrain.kernel.tools import command
    from opentrain.recipes.backends import modal_backend as mb

    ran = []
    monkeypatch.setattr(command.subprocess, "Popen", lambda argv, **k: ran.append((argv, k["env"])))
    monkeypatch.setattr(mb.subprocess, "run", lambda argv, **k: (ran.append((argv, k["env"])),
                                                                SimpleNamespace(stdout=""))[1])
    profiles("new")
    with acc.using("old"):
        command.app_logs("ap-1")
        mb._app_log("ap-1")
    assert [env["MODAL_PROFILE"] for _, env in ran] == ["old", "old"]
    assert "-f" in ran[0][0] and "-u" in ran[0][0], "followed, and not held in a buffer"


def test_a_running_job_s_saves_are_looked_at_in_its_account(profiles, monkeypatch):
    from opentrain.kernel import job_facts

    asked, noted = [], []
    job = SimpleNamespace(note=lambda **k: noted.append(k), touch=lambda: None)
    look = job_facts.Outputs(job, lambda: asked.append(acc._pin()) or {"files": 0}, 60, apart=True)
    profiles("new")
    with acc.using("old"):
        look.check()
        look.thread.join(5)
    assert asked == ["old"] and noted


def test_every_call_to_modal_says_which_account():
    """A Modal call that names no account goes to the one the SDK read at import, or to the one active now, and is wrong
    after a switch. New calls get ``**sdk()`` (the SDK) or ``env=cli_env(...)`` (the CLI)."""
    def uses(node, name):
        return any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == name for n in ast.walk(node))

    root, bare, seen = Path(opentrain.__file__).parent, [], 0
    for path in sorted(root.rglob("*.py")):
        if path.name == "opentrain_modal.py":  # the app itself: it runs in the container, or in a worker of one account
            continue
        told = set()
        tree = ast.parse(path.read_text())
        for n in ast.walk(tree):
            if not isinstance(n, ast.Call):
                continue
            called = ast.unparse(n.func)
            if (called.startswith("modal.") and called.endswith((".from_name", ".from_id", ".lookup"))) \
                    or called.endswith(".app.run") \
                    or called.endswith("workspace_billing_report"):
                seen += 1
                if not any(k.arg is None and uses(k.value, "sdk") for k in n.keywords):
                    bare.append(f"{path.relative_to(root)}:{n.lineno} {called}")
            if any(k.arg == "env" and uses(k.value, "cli_env") for k in n.keywords):
                told |= {id(x) for a in n.args for x in ast.walk(a)}
        for n in ast.walk(tree):
            if isinstance(n, ast.List):
                words = [getattr(e, "value", None) for e in n.elts]
                if ("-m", "modal") in zip(words, words[1:], strict=False):
                    seen += 1
                    if id(n) not in told:
                        bare.append(f"{path.relative_to(root)}:{n.lineno} python -m modal")
    assert not bare, "these Modal calls name no account:\n" + "\n".join(bare)
    assert seen >= 17, "the calls are still found"


H13 = dt.datetime(2026, 12, 1, 13, tzinfo=dt.UTC).timestamp()


@pytest.mark.parametrize("gone", [False, True])
def test_a_job_is_billed_from_its_account(profiles, tmp_path, monkeypatch, gone):
    """The other account's bill has hours but no such app: read there, the job's cost became $0."""
    from opentrain.kernel import billing
    from opentrain.kernel.store import Store
    from opentrain.serve import gpus

    def report(**kw):
        old = acc._pin() == "old"
        return [{"object_id": "ap-1" if old else "ap-other", "description": "x", "cost": "2.5",
                 "interval_start": "2026-12-01T13:00:00"}]

    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(
        billing=SimpleNamespace(workspace_billing_report=report),
        Client=SimpleNamespace(from_credentials=lambda tid, secret: tid)))
    monkeypatch.setitem(sys.modules, "modal.billing", sys.modules["modal"].billing)
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: None if gone else [
        {"app_id": "ap-1", "state": "stopped", "stopped_at": "2026-12-01T14:00:00+00:00"}])
    project = SimpleNamespace(store=Store(tmp_path / "s"), state=tmp_path / "s", directory=tmp_path)
    j = project.store.create("job", {"kind": "command", "state": "succeeded", "cost_usd": 3.0,
                                     "cost_source": "estimate", "modal_apps": ["ap-1"], "modal_profile": "old",
                                     "time": {"started": H13, "ended": H13 + 3600}})
    _switch("removed" if gone else "switched", profiles, monkeypatch)
    billing.reconcile(project, now=H13 + 3 * 3600)
    got = project.store.get("job", j["id"])
    assert (got["cost_usd"], got["cost_source"]) == ((3.0, "estimate") if gone else (2.5, "modal"))


def test_a_training_run_keeps_its_account(profiles, tmp_path, monkeypatch):
    """Its worker starts on the account it was launched in; a stop and the GPU's release go there from anywhere."""
    from opentrain.recipes.backends import JobStore
    from opentrain.recipes.backends import modal_backend as mb
    from opentrain.serve import gpus

    started, asked = [], []
    monkeypatch.setattr(mb, "check", lambda *a: None)
    monkeypatch.setattr(mb, "job_gpus", lambda *a: ["L4"])
    monkeypatch.setattr(mb.ModalBackend, "available", lambda self: (True, "ready"))
    monkeypatch.setattr(JobStore, "spawn", lambda self, module, jid, **k: started.append(k["env"]))
    (tmp_path / "d.jsonl").write_text("{}\n")
    monkeypatch.setattr(mb, "named", lambda spec: True)
    monkeypatch.setattr(mb, "ranked", lambda spec: False)
    from opentrain.recipes.backends import TrainSpec

    backend = mb.ModalBackend(tmp_path / "s")
    jid = backend.launch(TrainSpec(method="sft", base_model="Qwen/Qwen3-0.6B", data=tmp_path / "d.jsonl"))
    assert started == [{"MODAL_PROFILE": "old"}] and backend.store.load(jid)["modal_profile"] == "old"
    profiles("new")
    monkeypatch.setattr(mb, "request_stop", lambda job_id: asked.append(("stop", acc._pin())) or True)
    monkeypatch.setattr(gpus, "modal_stop", lambda app: (asked.append(("release", acc._pin())), (True, "ok"))[1])
    monkeypatch.setattr(gpus, "confirm_modal_stopped", lambda app, msg: (True, msg, True))
    assert backend.stop_early(jid)
    gpus.release_job(backend.store.update(jid, modal_app="ap-1"))
    assert asked == [("stop", "old"), ("release", "old")]


def test_an_adapter_is_exported_from_the_account_it_was_trained_in(profiles, tmp_path, monkeypatch):
    from opentrain.data import export
    from opentrain.evals.registry import Registry
    from opentrain.recipes.backends import JobStore

    asked, state = [], tmp_path / "s"
    store = JobStore(state)
    store.save({"job_id": "j9", "modal_profile": "old", "created_at": "", "updated_at": ""})
    v = Registry(state).add(run_id=None, base_model="Qwen/Qwen3-4B", backend="modal", checkpoint="modal://j9",
                            serving={"lora_rank": 16})
    monkeypatch.setattr(export, "_from_modal", lambda jid, dest: asked.append((jid, acc._pin()))
                        or ["adapter_config.json"])
    profiles("new")
    export.export_weights(state, v.version, tmp_path / "out")
    assert asked == [("adapters/j9", "old")]
