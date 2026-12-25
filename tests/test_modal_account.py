"""A job stays with the Modal account it was launched on, whichever profile is active later."""

import sys
from types import SimpleNamespace

import pytest
from test_managed_job import PREDICT, _call, _job_id, _status, _wait, fake_modal  # noqa: F401

from opentrain.kernel import managed_job as mj
from opentrain.serve import modal_account as acc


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
    """Modal's SDK as a server holds it: imported while "old" was active, and never reading the file again."""
    fake = SimpleNamespace(
        config=SimpleNamespace(config={"token_id": "id-old"}),
        Client=SimpleNamespace(from_credentials=lambda tid, secret: tid))
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setattr(acc, "_clients", {})


def test_a_call_goes_to_the_job_s_account_else_the_active_one(profiles, sdk_on_old, monkeypatch):
    assert acc.sdk() == {} and acc.cli_env() is None
    profiles("new")
    assert acc.sdk() == {"client": "id-new"}, "the switch is seen without a restart"
    with acc.using("old"):
        assert acc.sdk() == {} and acc.cli_env()["MODAL_PROFILE"] == "old"
        assert acc.cli_env({"A": "1"}) == {"A": "1", "MODAL_PROFILE": "old"}
    with acc.using("removed since"):
        assert acc.sdk() == {"client": "id-new"} and acc.cli_env() is None
    monkeypatch.setenv("MODAL_TOKEN_ID", "id-env")
    with acc.using("old"):
        assert acc.active() is None and acc.sdk() == {} and acc.cli_env() is None, "a token in the environment decides"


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
    jid = _job_id(_call(c, "job_command", title="pilot", command="python3 predict.py", workdir="ce", gpu="L40S",
                        expected_minutes=10, inputs=[str(live.proj.parent / "pairs.jsonl")]))
    assert _wait(c, jid)["state"] == "succeeded", _call(c, "job_logs", job_id=jid)["output"]
    assert acc.active() == "old" and set(listed) == {"new"}
    assert _status(c, jid)["predictions"]["ok"]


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
