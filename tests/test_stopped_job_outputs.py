"""What a remote job saved is read however it ends, and "not looked" is never "0 files".

The records are bandr-grep's, Dec 26: job JXkUYI4QLb trained Qwen3.5-4B on Modal for $14.12, printed step 1534 of 1534 and
wrote its model; the timed run's end cancelled it 72 s later, and it was recorded as "wrote 0 files" with nothing read.
All 12 cancelled Modal jobs of that project were. Its folder on the volume held the names used here. Modal listed each
app as stopped 0.7 to 14.1 s after OpenTrain had recorded the job's end, so a container can still save after a read.
``FakeModal`` answers at the calls OpenTrain makes: the app list, the volume, the call and the stop."""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from opentrain.evals import candidates
from opentrain.kernel import managed_job as mj
from opentrain.kernel import remote
from opentrain.kernel.jobs import Jobs
from opentrain.kernel.project import Project
from opentrain.kernel.tools import command, train
from opentrain.kernel.tools.command import job_command
from opentrain.serve import gpus, modal_account

DONE = ("succeeded", "failed", "cancelled")
APP, CALL = "ap-WCILVLPzoIsx5dnfbThIhu", "fc-01MAQS66ZFB1NG4GDJKDNX22Q3"
SAVED = {"opentrain_starts.json": b"[1798241987.0]", "before.vllm.log": b"INFO ready\n",
         "Qwen3.5-4B-bandr/config.json": b"{}", "Qwen3.5-4B-bandr/model.safetensors": b"x" * 9000}


class FakeModal:
    """One app: running until it is stopped, then "stopping..." for ``stopping`` seconds, then "stopped". ``late`` is what
    its container saves only as it stops. ``hangs``: the volume never answers. ``down``: Modal cannot be asked.
    ``unlisted``: the app list answers without this app (it is in another Modal environment). ``slow``: seconds the app
    list takes."""

    def __init__(self, files, late=None, stopping=0.0, hangs=False, down=False, unlisted=False, slow=0.0):
        self.unlisted, self.slow, self.reads = unlisted, slow, 0
        self.files, self.late, self.stopping, self.hangs, self.down = dict(files), dict(late or {}), stopping, hangs, down
        self.stopped_at: float | None = None
        self.asked: set[str | None] = set()  # the Modal accounts the volume was asked in

    def app_state(self):
        if self.stopped_at is None:
            return "ephemeral (detached)"
        return "stopped" if time.time() - self.stopped_at >= self.stopping else "stopping..."

    def apps(self):
        time.sleep(self.slow)
        other = {"app_id": "ap-another", "description": "opentrain-job-another", "state": "stopped"}
        mine = {"app_id": APP, "description": "opentrain-job", "state": self.app_state()}
        return None if self.down else [other] if self.unlisted else [other, mine]

    def stop(self, *a):
        self.stopped_at = self.stopped_at or time.time()
        return ""

    def now(self):
        return {**self.files, **(self.late if self.app_state() == "stopped" else {})}

    def vol_list(self, root):
        self.asked.add(modal_account._pin())
        self.reads += 1
        if self.hangs:
            threading.Event().wait()  # for good: a thread that woke later would read the next test's volume
        if self.down:
            raise ConnectionError("offline")
        return [(f"{root}/{p}", len(b), False) for p, b in self.now().items()]

    def vol_read(self, path):
        return self.now()[path.split("/", 2)[2]]


@pytest.fixture
def env(tmp_path, monkeypatch):
    (tmp_path / "modal.toml").write_text("[lab]\ntoken_id = \"ak-x\"\ntoken_secret = \"as-x\"\n")
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "modal.toml"))
    project = Project(tmp_path, state=tmp_path / "state")
    sid = project.create_session()["id"]
    told: list[str] = []
    project.services["runner"] = SimpleNamespace(prompt=lambda s, text, **k: told.append(text))
    jobs = Jobs(project)
    project.services["jobs"] = jobs
    ctx = SimpleNamespace(project=project, session_id=sid, agent=SimpleNamespace(name="train"))
    yield SimpleNamespace(project=project, jobs=jobs, ctx=ctx, told=told, dir=tmp_path, sid=sid)
    jobs.close()


def _use(monkeypatch, modal):
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: modal.apps())
    monkeypatch.setattr(mj, "_vol_list", modal.vol_list)
    monkeypatch.setattr(mj, "_vol_read", modal.vol_read)
    monkeypatch.setattr(remote, "call_state", lambda fc: remote.Seen("running", said=f"call {fc} has not returned"))
    monkeypatch.setattr(command, "cancel_remote", modal.stop)
    monkeypatch.setattr(command, "app_logs", lambda app: subprocess.Popen(["sleep", "60"], stdout=subprocess.PIPE,
                                                                          start_new_session=True))


def _launch(env, monkeypatch, restarted: bool, **kw) -> str:
    """The job, followed on Modal: from its launch, or by a server that came back while it ran."""
    if restarted:
        out = env.dir / "state" / "outputs" / "5ee2f263de"
        out.mkdir(parents=True)
        minutes = kw.get("timeout_minutes")
        j = env.project.store.create("job", {
            "session_id": env.sid, "kind": "command", "title": "Train Qwen3.5-4B", "state": "running", "pid": 2**22 + 7,
            "workdir": str(env.dir), "entry": "python -m train.sft", "run_key": "5ee2f263de", "outputs": str(out),
            "command": "python -m modal run --detach modal_job.py", "cancel_command": "stop it",
            "provider_ref": {"provider": "modal", "app_id": APP, "function_call_id": CALL}, "modal_apps": [APP],
            "modal_profile": "lab",
            "deadline": time.time() + minutes * 60 if minutes else None,
            "began": time.time(), "time": {"created": time.time(), "started": time.time()}})
        assert command.resume(env.jobs, j)
        jid = j["id"]
    else:
        def managed(ctx, key, *a, **k):
            ref = {"provider": "modal", "app_id": APP, "function_call_id": CALL}
            (mj.out_dir(env.project, key) / mj.LAUNCH_FILE).write_text(json.dumps(ref))
            return f"echo '{mj.LAUNCHED}app {APP}, call {CALL})'", None, None

        monkeypatch.setattr(command, "_managed", managed)
        jid = job_command(env.ctx, title="Train Qwen3.5-4B", command="python -m train.sft", pip=["x"], kernels="off",
                          env={"MODAL_PROFILE": "lab"}, **kw).metadata["job_id"]
    _until(lambda: (env.jobs.get(jid).get("seen") or {}).get("state") == "running")
    return jid


def _until(ok, timeout=20.0):
    end = time.time() + timeout
    while not ok():
        assert time.time() < end, "it did not happen in time"
        time.sleep(0.05)


def _ended(env, jid):
    _until(lambda: env.jobs.get(jid)["state"] in DONE and any(f"Run {jid}" in t for t in env.told))
    return env.jobs.get(jid), next(t for t in env.told if f"Run {jid}" in t)


def _files(job):
    return {f["path"] for p in job["wrote"]["places"] for f in p["files"]}


@pytest.mark.parametrize("restarted", [False, True], ids=["launched here", "followed after a restart"])
@pytest.mark.parametrize("how", ["cancelled", "timeout"])
def test_a_stopped_job_s_saved_model_is_on_its_record_and_its_chat_is_told(env, monkeypatch, restarted, how):
    modal = FakeModal(SAVED)
    _use(monkeypatch, modal)
    jid = _launch(env, monkeypatch, restarted, **({"timeout_minutes": 0.05} if how == "timeout" else {}))
    if how == "cancelled":
        env.jobs.cancel(jid, by="the time limit")
    job, news = _ended(env, jid)
    assert modal.stopped_at and job["state"] == ("cancelled" if how == "cancelled" else "failed")
    assert _files(job) == {"before.vllm.log", "Qwen3.5-4B-bandr/config.json", "Qwen3.5-4B-bandr/model.safetensors"}
    assert job["wrote"]["files"] == 3 and "Qwen3.5-4B-bandr/model.safetensors" in news
    assert job["left_on_volume"]["app"] == "stopped" and job["left_on_volume"]["at"] >= modal.stopped_at
    assert modal.asked == {"lab"}, "read in another account than the run's"
    kept = candidates.listed(env.project.state)
    assert [c["where"] for c in kept] == [f"Qwen3.5-4B-bandr under {mj.REMOTE_ROOT}/{job['run_key']} on the opentrain Modal volume"]


def test_what_the_container_saves_as_it_stops_is_read_too(env, monkeypatch):
    model = {k: v for k, v in SAVED.items() if k.startswith("Qwen")}
    modal = FakeModal({"opentrain_starts.json": SAVED["opentrain_starts.json"]}, late=model, stopping=1.0)
    _use(monkeypatch, modal)
    jid = _launch(env, monkeypatch, False)
    env.jobs.cancel(jid)
    job, _ = _ended(env, jid)
    assert _files(job) == set(model)


@pytest.mark.parametrize("modal,files,says", [
    (FakeModal({"opentrain_starts.json": b"[1.0]"}), 0, "0 files (0 B) under /vol/jobs/"),
    (FakeModal(SAVED, hangs=True), None, "no answer from Modal"),
    (FakeModal(SAVED, down=True), None, "ConnectionError: offline"),
    (FakeModal(SAVED, stopping=60), 3, "before Modal said its app had stopped"),
    (FakeModal({"opentrain_starts.json": b"[1.0]"}, unlisted=True), 0, "Modal lists no app of this run"),
    (FakeModal(SAVED, slow=5), 3, "Modal's app list did not answer"),
], ids=["looked and found none", "Modal hangs", "Modal cannot be asked", "the app is still stopping",
        "the app is not in the list", "the app list is slow"])
def test_none_not_looked_and_looked_too_early_are_three_answers_and_none_holds_the_end(env, monkeypatch, modal, files, says):
    monkeypatch.setattr(mj, "LOOK_SECONDS", 1.0)
    modal.stopped_at = None
    _use(monkeypatch, modal)
    jid = _launch(env, monkeypatch, False)
    asked = time.time()
    env.jobs.cancel(jid)
    job, news = _ended(env, jid)
    assert modal.stopped_at - asked < 2 and time.time() - asked < 8  # stopped first, then read, then ended
    assert job["wrote"]["files"] == files and says in news, news


def test_the_report_of_a_timed_run_names_what_the_job_it_cut_off_had_saved(env, monkeypatch):
    """The time limit cancels quietly, so the report turn is the only place its agent can learn of the model."""
    from opentrain.kernel.loop import Runner

    modal = FakeModal({"opentrain_starts.json": b"[1.0]"}, late=SAVED, stopping=1.0)
    _use(monkeypatch, modal)
    jid = _launch(env, monkeypatch, False)
    env.project.store.update("session", env.sid, {"metadata": {
        "autonomous": True, "auto_minutes": 60, "auto_until": time.time() - 1}})
    runner, asked = Runner(env.project), []
    monkeypatch.setattr(runner, "prompt", lambda sid, text, **kw: asked.append(text))
    asyncio.run(runner.cutoff(env.sid))
    (report,) = asked
    assert jid in report and "Qwen3.5-4B-bandr/model.safetensors" in report, report
    assert env.jobs.get(jid)["state"] == "cancelled" and not env.told  # still not told by itself: no turn is started


@pytest.mark.parametrize("late", [{"stopping": 2.5}, {"unlisted": True, "stopping": 0.5}, {"down": True}],
                         ids=["still stopping", "not in the app list", "Modal was down"])
def test_what_was_saved_after_the_last_read_is_on_the_record_once_someone_asks(env, monkeypatch, late):
    monkeypatch.setattr(mj, "LOOK_SECONDS", 1.0)
    modal = FakeModal({"opentrain_starts.json": b"[1.0]"}, late=SAVED, **late)
    _use(monkeypatch, modal)
    jid = _launch(env, monkeypatch, False)
    env.jobs.cancel(jid)
    job, _ = _ended(env, jid)
    assert not job["wrote"].get("files") and not candidates.listed(env.project.state)
    _until(lambda: modal.app_state() == "stopped")
    modal.down = False
    time.sleep(1)  # the end's own reads are over
    before = modal.reads
    time.sleep(1.5)
    assert modal.reads == before  # nobody asked: nothing is read
    seen = train.job_status(env.ctx, jid)
    assert seen["state"] == "cancelled" and seen["wrote"]["files"] == 3
    assert {f["path"] for p in seen["wrote"]["places"] for f in p["files"]} >= {"Qwen3.5-4B-bandr/model.safetensors"}
    (kept,) = candidates.listed(env.project.state)
    after = modal.reads
    assert train.job_status(env.ctx, jid)["wrote"]["files"] == 3 and modal.reads == after  # known now: not read again
    assert [u["job"] for u in kept["used_by"]] == [jid]


def test_a_job_whose_folder_was_read_after_its_app_stopped_is_not_read_again(env, monkeypatch):
    modal = FakeModal(SAVED)
    _use(monkeypatch, modal)
    jid = _launch(env, monkeypatch, False)
    env.jobs.cancel(jid)
    _ended(env, jid)
    before = modal.reads
    assert train.job_status(env.ctx, jid)["wrote"]["files"] == 3 and modal.reads == before


def test_a_job_gone_from_the_record_does_not_lose_the_report(env, monkeypatch):
    from opentrain.kernel.loop import Runner

    modal = FakeModal(SAVED)
    _use(monkeypatch, modal)
    jid = _launch(env, monkeypatch, False)
    env.project.store.update("session", env.sid, {"metadata": {
        "autonomous": True, "auto_minutes": 60, "auto_until": time.time() - 1}})
    runner, asked = Runner(env.project), []
    monkeypatch.setattr(runner, "prompt", lambda sid, text, **kw: asked.append(text))

    async def then_deleted(sid):  # the cutoff stops the turn after it has cancelled the jobs
        _until(lambda: env.jobs.get(jid)["state"] in DONE)
        env.project.store.delete("job", jid)

    monkeypatch.setattr(runner, "interrupt", then_deleted)
    asyncio.run(runner.cutoff(env.sid))
    (report,) = asked
    assert "The run is over" in report and "could not be read from the record" in report


def test_the_end_is_read_from_the_job_s_own_app_not_from_another_app_linked_to_it(monkeypatch):
    """The job's records also hold apps its output linked to it (its kernel check's, one its script deployed), and
    those may stay up. Its files are saved by its own app alone."""
    own = {"app_id": APP, "description": "opentrain-job-5ee2f263de", "state": "stopped"}
    served = {"app_id": "ap-served1", "description": "a-server-it-deployed", "state": "deployed"}
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: [served, own])
    assert mj.app_end("5ee2f263de", APP) == "stopped"
    own["state"] = "stopping..."
    assert mj.app_end("5ee2f263de", APP) == "running"
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: [served])  # Modal lists a stopped app only for a while
    assert mj.app_end("5ee2f263de", APP) == "not listed"


def test_a_volume_that_never_answers_is_waited_for_once(env, monkeypatch):
    monkeypatch.setattr(mj, "LOOK_SECONDS", 1.0)
    modal = FakeModal(SAVED, hangs=True)
    _use(monkeypatch, modal)
    jid = _launch(env, monkeypatch, False)
    env.jobs.cancel(jid)
    job, _ = _ended(env, jid)
    assert job["state"] == "cancelled" and job.get("detail") != "cancelling"
    asked, before = time.time(), modal.reads
    for _ in range(3):
        assert train.job_status(env.ctx, jid)["state"] == "cancelled"
    assert time.time() - asked < 1 and modal.reads == before  # the look that has no answer yet is still open
