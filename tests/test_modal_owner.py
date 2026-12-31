"""A Modal app is a job's when OpenTrain launched it for the job or the job printed its page, never because it appeared
while the job ran. One with no link is shown as "owner not known" and left alone."""

from __future__ import annotations

import subprocess
import time
import types

import pytest
from test_job_command import _call, _job_id, _wait
from test_job_truth import FAKE_MODAL, _run, env  # noqa: F401
from test_job_truth import _wait as _ended
from test_managed_job import NO_GRAPH, fake_modal  # noqa: F401

from opentrain.kernel import billing, metering
from opentrain.kernel import managed_job as mj
from opentrain.kernel.tool import ToolError
from opentrain.kernel.tools import command as command_tool
from opentrain.kernel.tools.ops import _gpu_stop, _gpus
from opentrain.serve import gpus


def _app(aid, name, **more):
    return {"app_id": aid, "description": name, "state": "ephemeral", "tasks": "1", **more}


@pytest.fixture
def account(monkeypatch, tmp_path):
    """One Modal account: what it lists, and what was stopped in it."""
    acc = types.SimpleNamespace(apps=[], stopped=[], asked=0)

    def listing(*a):
        acc.asked += 1
        return [a for a in acc.apps if a["app_id"] not in acc.stopped]

    monkeypatch.setenv("OPENTRAIN_GPUS_FILE", str(tmp_path / "gpus.json"))
    monkeypatch.setattr(gpus, "_modal_apps", listing)
    monkeypatch.setattr(gpus, "_runpod_pods", lambda: None)
    monkeypatch.setattr(metering, "container_rows", lambda *a: None)
    monkeypatch.setattr(metering, "app_info", lambda *a: None)
    monkeypatch.setattr(gpus, "_processes", lambda: [])
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (acc.stopped.append(a), (True, "stopped"))[1])
    return acc


def test_apps_that_appear_while_a_local_page_runs_are_not_its(env, account, monkeypatch):  # noqa: F811
    """rageprompt's gallery page (CFtOJbSA): a page served on this machine was billed $0.777 for four opentrain-eval apps
    of another home, which appeared while it was the only job here."""
    monkeypatch.setattr(gpus.ModalWatch, "EVERY", 0.0)
    marker = env.dir / "up"
    real = gpus._modal_apps
    evals = [_app(f"ap-eval{n}00", "opentrain-eval") for n in range(4)]
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: real() + (evals if marker.exists() else []))
    jid = _run(env, title="gallery", command=f"sleep 0.5; touch {marker}; sleep 2; echo served")
    _ended(env, jid)
    assert not env.project.store.get("job", jid).get("modal_apps")


def test_a_launch_that_left_no_ref_keeps_its_apps(live, fake_modal, account, monkeypatch):  # noqa: F811
    """C8n76LRJ ($0.89) and lgeQgMcX ($0.013) were cancelled before the launch exited, so no ref was kept; CQvMYRpn lost
    its app altogether, as another job ran."""
    from opentrain.kernel import remote

    monkeypatch.setattr(remote.ModalJob, "launched", lambda self, out: None)
    store = live.hub.project(live.proj).store

    def listing(*a):
        keys = [j["run_key"] for j in store.find("job") if j.get("run_key")]
        return [_app(f"ap-{k}{n}", mj.app_name(k) + n, state="stopped") for k in keys for n in ("", "-kernels")]

    monkeypatch.setattr(gpus, "_modal_apps", listing)
    gpus.ModalWatch("job_other", "/tmp/x").start()
    (live.proj / "a.py").write_text("print('hi')\n")
    c = live.client(live.proj)
    jid = _job_id(_call(c, "job_command", view=NO_GRAPH, title="screen", command="python3 a.py", gpu="L4",
                        expected_minutes=5))
    _wait(c, jid)
    j = store.get("job", jid)
    assert sorted(j["modal_apps"]) == [f"ap-{j['run_key']}", f"ap-{j['run_key']}-kernels"]


def test_a_launch_cut_by_a_restart_is_linked_by_name_when_the_bill_is_read(account, tmp_path):
    from test_metered_cost import H13, _pending, _project

    project = _project(tmp_path)
    j = _pending(project, H13, H13 + 1800, entry="train.py", run_key="abc123")
    made = {"state": "stopped", "stopped_at": "2025-12-01 13:29:00+00:00"}
    listing = [_app("ap-1", "opentrain-job-abc123", **made), _app("ap-2", "opentrain-job-abc123-kernels", **made),
               _app("ap-3", "opentrain-job-abc1234", **made)]
    rows = [{"object_id": a, "description": "", "interval_start": "2025-12-01T13:00:00", "cost": "1"}
            for a in ("ap-1", "ap-2", "ap-3")]
    assert billing.reconcile(project, now=H13 + 7200, report=lambda **k: rows, apps=listing) == 1
    got = project.store.get("job", j["id"])
    assert got["modal_apps"] == ["ap-1", "ap-2"] and got["cost_usd"] == 2.0


def test_an_app_the_job_only_looked_at_is_not_its(account):
    """The page of an app that was there before, and the id of a new one in a listing it printed."""
    account.apps = [_app("ap-before1", "theirs")]
    watch = gpus.ModalWatch("job_a", "/tmp/x").start()
    account.apps += [_app("ap-listed1", "a-teammates"), _app("ap-mine1234567", "mine")]
    for line in ("https://modal.com/apps/me/main/ap-before1", "ap-listed1  a-teammates  ephemeral",
                 "https://modal.com/apps/me/main/ap-mine12345"):  # Modal's client cut its line at 80 columns
        watch.line(line)
    assert watch.check(force=True) == ["ap-mine1234567"]


def test_an_app_two_jobs_print_the_page_of_is_billed_once(account, tmp_path):
    """A job that shows another job's log prints its app's page too: each was booked the whole bill."""
    from test_metered_cost import H13, _pending, _project

    project = _project(tmp_path)
    (project.state / "jobs").mkdir(parents=True, exist_ok=True)
    pair = [_pending(project, H13, H13 + 1800), _pending(project, H13 + 60, H13 + 1700)]
    for j in pair:
        (project.state / "jobs" / f"{j['id']}.log").write_text("https://modal.com/apps/me/main/ap-shared123\n")
    account.apps = [_app("ap-shared123", "run", state="stopped", created_at="2025-12-01 13:02:00+00:00",
                         stopped_at="2025-12-01 13:29:00+00:00")]
    rows = [{"object_id": "ap-shared123", "description": "", "interval_start": "2025-12-01T13:00:00", "cost": "1"}]
    billing.reconcile(project, now=H13 + 7200, report=lambda **k: rows, apps=account.apps)
    has = [bool(project.store.get("job", j["id"]).get("modal_apps")) for j in pair]
    assert sorted(has) == [False, True]
    # and while they run: an app that has stopped is no longer in the registry, but is on the first job's record
    owner = pair[has.index(True)]["id"]
    other = gpus.ModalWatch("job_c", str(project.state), taken=lambda: billing.claimed_apps(project.store, "job_c"))
    other.before, other.printed = set(), {"ap-shared123"}
    assert other.check(force=True) == [] and billing.claimed_apps(project.store, owner) == set()


def test_a_page_that_reaches_the_log_after_the_job_ended_links_no_later_app(account, tmp_path):
    from test_metered_cost import H13, _pending, _project

    project = _project(tmp_path)
    (project.state / "jobs").mkdir(parents=True, exist_ok=True)
    j = _pending(project, H13, H13 + 1800)
    (project.state / "jobs" / f"{j['id']}.log").write_text("https://modal.com/apps/me/main/ap-later123\n")
    late = _app("ap-later123", "x", state="stopped", created_at="2025-12-01 20:00:00+00:00",
                stopped_at="2025-12-01 21:00:00+00:00")
    rows = [{"object_id": "ap-later123", "description": "", "interval_start": "2025-12-01T20:00:00", "cost": "7"}]
    billing.reconcile(project, now=H13 + 12 * 3600, report=lambda **k: rows, apps=[late])
    assert not project.store.get("job", j["id"]).get("modal_apps")


def test_an_app_with_no_known_owner_is_listed_and_stopped_only_by_its_id(account, tmp_path, capsys):
    account.apps = [_app("ap-stray", "ot-deslop-merge"), _app("ap-home2", "opentrain-eval"),
                    _app("ap-idle", "a-site", state="deployed", tasks="0")]
    ctx = types.SimpleNamespace(project=types.SimpleNamespace(state=tmp_path / ".opentrain"))
    assert {i["id"]: i["owner_known"] for i in _gpus(ctx)["items"]} == {"ap-stray": False, "ap-home2": False}
    assert account.asked == 1  # one listing call, and nothing else is asked
    for how in ({"all": True}, {"id": "ot-deslop-merge"}):
        with pytest.raises(ToolError, match="nothing"):
            _gpu_stop(ctx, **how)
    # as before, the person's own stop of all takes an opentrain-* app another home on the account started
    assert gpus.cmd(types.SimpleNamespace(stop=True, json=False)) == 0 and account.stopped == ["ap-home2"]
    assert "ot-deslop-merge [ap-stray] (owner not known)" in capsys.readouterr().out
    assert _gpu_stop(ctx, id="ap-stray")["still_billing"] == [] and account.stopped == ["ap-home2", "ap-stray"]


def test_an_app_with_no_known_owner_is_stopped_in_the_account_it_was_listed_in(account, monkeypatch):
    from opentrain.serve import modal_account

    monkeypatch.setattr(modal_account, "active", lambda: "new")
    gpus.remember("modal", "command", "ap-ours", name="run", modal_profile="old")
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: [
        _app("ap-ours", "run"), _app("ap-stray", "x"), _app("ap-home2", "opentrain-eval")]
        if modal_account.pinned() == "old" else [])
    items = {i.id: i for i in gpus.inventory()[0]}
    assert set(items) == {"ap-ours", "ap-stray"}
    asked = []
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (asked.append(modal_account.pinned()), (False, "no"))[1])
    gpus.stop(items["ap-stray"])
    assert asked == ["old"]


# ---------------------------------------------------------------- a cancel stops what the job started


PAGE = "echo 'View run at https://modal.com/apps/me/main/ap-mine123456'"
NOT_FOUND = "modal() { echo \"No App with name '$3' found in the 'main' environment.\"; return 1; }; modal app stop sft-v2"
"""What `modal app stop sft-v2` answers for the app `modal run` started: Modal looks a name up among deployed apps only."""


def _cancel_once_shown(env, jid):  # noqa: F811
    for _ in range(200):
        if any("ap-mine123456" in line for line in env.jobs.logs(jid)):
            break
        time.sleep(0.05)
    env.jobs.cancel(jid)
    return _ended(env, jid)


def _launch(env, monkeypatch, account, command=FAKE_MODAL + "modal run a.py;", listed=True, **kw):  # noqa: F811
    """A job whose Modal app comes up after it starts."""
    up = env.dir / "up"
    real = gpus._modal_apps

    def listing(*a):
        mine = [_app("ap-mine123456", "sft-v2")] if up.exists() and "ap-mine123456" not in account.stopped else []
        return real() + mine if listed else None

    monkeypatch.setattr(gpus, "_modal_apps", listing)
    return _run(env, title="sft", command=f"{command} touch {up}; {PAGE}; sleep 60",
                **{"cost_usd": 0.5, "expected_minutes": 30, **kw})


def test_a_cancel_stops_the_app_by_its_id_whatever_the_cancel_command_did(env, account, monkeypatch):  # noqa: F811
    """NEON's three cancelled runs (Dec 31): `modal app stop <name>` found nothing, the chat was told "cancelled", and an
    A100 billed on."""
    j = _cancel_once_shown(env, _launch(env, monkeypatch, account, cancel_command=NOT_FOUND))
    assert account.stopped == ["ap-mine123456"] and j["state"] == "cancelled"
    # both facts: the command may have been for another app than the one stopped by its id
    assert "No App with name 'sft-v2' found" in j["error"] and "Confirmed stopped: ap-mine123456" in j["error"]


def test_an_attached_apps_end_with_its_client_is_no_alarm(env, account, monkeypatch):  # noqa: F811
    """Modal stops the app of an attached run once its client is gone, so by the time it is asked there is none left."""
    jid = _launch(env, monkeypatch, account)
    real = command_tool.stop_work

    def killed(command, cancel_command, cwd, log, kill, apps):
        return real(command, cancel_command, cwd, log, lambda: (kill(), _ends()), apps)

    def _ends():
        monkeypatch.setattr(gpus, "_modal_apps", lambda *a: [_app("ap-mine123456", "sft-v2", state="stopped")])

    monkeypatch.setattr(command_tool, "stop_work", killed)
    assert _cancel_once_shown(env, jid)["error"] == "cancelled by the person"
    assert account.stopped == []


def test_what_was_stopped_is_told_beside_what_could_not_be_checked(account, tmp_path):
    said = command_tool.stop_work("modal run a.py", "echo no; exit 1", tmp_path, lambda s: None, lambda: None,
                                  lambda: (["ap-mine123456"], {"my-server"}, ["ap-over123456"]))
    assert "Confirmed stopped: ap-mine123456, ap-over123456" in said and "my-server" in said


def test_an_app_the_job_only_shows_is_named_and_left_alone(env, account, monkeypatch):  # noqa: F811
    """A colleague's app that came up while this job ran, on no record of this machine: only its page was printed, in a
    log the job shows. The job's own command launches nothing on Modal, so its cancel must not stop it."""
    j = _cancel_once_shown(env, _launch(env, monkeypatch, account, "", cost_usd=None))
    assert account.stopped == [] and "page of Modal app ap-mine123456" in j["error"]


def test_a_cancel_that_left_an_app_up_says_so_to_the_chat(env, account, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (False, f"could not stop Modal app {a}: network down"))
    jid = _launch(env, monkeypatch, account)
    j = _cancel_once_shown(env, jid)
    assert j["state"] == "cancelled" and "could not stop Modal app ap-mine123456" in j["error"]
    assert any("could not stop Modal app ap-mine123456" in t for t in env.told)


def test_a_cancel_when_modal_cannot_be_asked_names_the_app_it_could_not_check(env, account, monkeypatch):  # noqa: F811
    jid = _launch(env, monkeypatch, account, listed=False, cancel_command=NOT_FOUND)
    j = _cancel_once_shown(env, jid)
    assert "ap-mine123456" in j["error"] and "No App with name" in j["error"]
    assert account.stopped == []  # not known to be this job's: named, never stopped


def test_a_detached_run_needs_no_stop_command_written_before_its_app_exists(env, account, monkeypatch):  # noqa: F811
    jid = _launch(env, monkeypatch, account, FAKE_MODAL + "modal run --detach a.py;")
    j = _cancel_once_shown(env, jid)
    assert account.stopped == ["ap-mine123456"] and j["error"] == "cancelled by the person"


def test_a_cancel_names_what_modals_list_does_not_show(env, account):  # noqa: F811
    """Its app is in another account or environment (`modal run -e dev`), or it printed no page at all."""
    jid = _run(env, title="dev", cost_usd=0.5, expected_minutes=30,
               command=FAKE_MODAL + f"modal run --detach -e dev a.py; {PAGE}; sleep 60")
    assert "page of Modal app ap-mine123456" in _cancel_once_shown(env, jid)["error"]
    quiet = _run(env, title="quiet", cost_usd=0.5, expected_minutes=30, command=FAKE_MODAL + "modal run a.py | tail -20; sleep 60")
    env.jobs.cancel(quiet)
    assert "no page of a Modal app it started was seen" in _ended(env, quiet)["error"]
    assert account.stopped == []


def test_another_providers_failed_stop_is_told_though_the_modal_app_stopped(env, account, monkeypatch):  # noqa: F811
    j = _cancel_once_shown(env, _launch(env, monkeypatch, account, cancel_command="echo no such pod; exit 1"))
    assert account.stopped == ["ap-mine123456"] and "no such pod" in j["error"]


def test_a_new_page_is_claimed_at_once_so_a_job_showing_that_log_never_has_it(account):
    """A claimed once a minute: a job that printed A's log, cancelled before then, would have stopped A's app."""
    taken: set[str] = set()
    a = gpus.ModalWatch("job_a", "/tmp/x", on_claim=taken.update).start()
    b = gpus.ModalWatch("job_b", "/tmp/x", taken=lambda: taken).start()
    account.apps = [_app("ap-mine123456", "sft")]
    for watch in (a, b):
        watch.line("https://modal.com/apps/me/main/ap-mine123456")
        watch.check()  # the job's own next tick
    assert a.started() == (["ap-mine123456"], set(), []) and b.started() == ([], set(), [])


def test_a_restarted_server_stops_the_app_that_started_after_it_came_back(env, account, monkeypatch):  # noqa: F811
    from opentrain.kernel.tools import command

    out = env.dir / "run.out"
    out.write_text("")
    p = subprocess.Popen(["bash", "-c", f"sleep 1; echo 'View run at https://modal.com/apps/me/main/ap-mine123456' >> {out}; sleep 60"],
                         start_new_session=True)
    j = env.project.store.create("job", {
        "session_id": env.ctx.session_id, "kind": "command", "title": "sft", "state": "running", "pid": p.pid, "run_key": "k",
        "command": "modal run train.py", "workdir": str(env.dir), "out_path": str(out), "modal_before": [], "began": time.time(),
        "time": {"created": time.time(), "started": time.time()}})
    account.apps = [_app("ap-mine123456", "sft")]
    assert command.resume(env.jobs, j)
    j = _cancel_once_shown(env, j["id"])
    p.wait(10)
    assert account.stopped == ["ap-mine123456"] and j["error"] == "cancelled by the person"


def test_a_timeout_that_left_an_app_up_is_still_a_timeout(env, account, monkeypatch):  # noqa: F811
    monkeypatch.setattr(gpus, "modal_stop", lambda a, **k: (False, f"could not stop Modal app {a}: ConnectionError"))
    j = _ended(env, _launch(env, monkeypatch, account, timeout_minutes=0.03))
    assert "stopped at its timeout" in j["error"] and "could not stop Modal app" in j["error"]
    assert "stopped at its timeout" in j["failure"]["evidence"] and j["failure"]["kind"] != "connection"


def test_the_app_of_an_attached_process_is_never_stopped_by_a_job_that_shows_its_log(env, account):  # noqa: F811
    """What an attached process starts cannot be told from what was there, so its own cancel names it. One Modal lists as
    stopped is no news."""
    log = env.dir / "theirs.log"
    log.write_text("".join(f"https://modal.com/apps/me/main/{a}\n" for a in ("ap-ended12345", "ap-mine123456")))
    account.apps = [_app("ap-ended12345", "old", state="stopped")]
    p = subprocess.Popen(["sleep", "60"], start_new_session=True)
    a = _run(env, title="theirs", attach_pid=p.pid, log_path="theirs.log")
    b = _run(env, title="shows it", command=f"sleep 2; {PAGE}; sleep 60")
    time.sleep(1)
    account.apps.append(_app("ap-mine123456", "sft"))
    _cancel_once_shown(env, b)
    assert account.stopped == []
    env.jobs.cancel(a)
    said = _ended(env, a)["error"]
    p.wait(10)
    assert "ap-mine123456" in said and "ap-ended12345" not in said
