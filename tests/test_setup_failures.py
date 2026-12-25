"""A setup that failed says nothing about the model or the work, and must say why. Made-up cases on purpose: nothing
in the code may depend on an image, a repo or an error's name."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from opentrain.data import unsaid
from opentrain.kernel import cost, experiments, failures, metering, remote
from opentrain.kernel import managed_job as mj
from opentrain.kernel.tools import command
from opentrain.recipes.backends import modal_backend

# ------------------------------------------------------------------ an image that cannot start


def _log(n, start="", line="nginx: [emerg] unknown directive \"modal\" in command line"):
    return start + "".join(f"ta-{i} {line}\nFunction fu-1 failed during startup.\nta-{i} Runner failed with exit code: 1\n"
                           for i in range(n))


def test_a_container_that_cannot_start_is_named_with_its_own_words(monkeypatch):
    job, ref = remote.ModalJob("k"), {"app_id": "ap-1"}
    monkeypatch.setattr(modal_backend, "_app_log", lambda app: _log(3))
    assert "3 containers" in job.cannot_start(ref) and "unknown directive" in job.cannot_start(ref)
    monkeypatch.setattr(modal_backend, "_app_log", lambda app: _log(2))
    assert job.cannot_start(ref) is None  # not known yet
    monkeypatch.setattr(modal_backend, "_app_log", lambda app: _log(5, start=f"ta-9 {mj.STARTED}\n"))
    assert job.cannot_start(ref) is None  # its command ran: how that ends is its own story
    assert job.cannot_start({}) is None


class _Remote:
    provider = "modal"

    def __init__(self, why, looks=9):
        self.why, self.looks, self.stopped = why, looks, False

    def state(self, ref):
        self.looks -= 1
        return remote.Seen("running" if self.looks > 0 else "stopped", said="x")

    def logs(self, ref):
        return None

    def cannot_start(self, ref):
        return self.why

    def stop(self, ref):
        self.stopped = True
        return True, "stopped"


def _job(rec):
    store = SimpleNamespace(get=lambda kind, i: rec)
    return SimpleNamespace(job_id="j", jobs=SimpleNamespace(store=store), cancel_event=SimpleNamespace(is_set=lambda: False),
                           detach_event=SimpleNamespace(is_set=lambda: False),
                           follow_point=lambda: None, note=lambda **k: rec.update(k), log=lambda *a, **k: None)


def test_a_job_that_cannot_start_ends_and_one_that_waits_or_runs_does_not(monkeypatch):
    monkeypatch.setattr(modal_backend, "STARTUP_LOOK", 0)
    kw = {"on_line": lambda t: None, "tick": lambda: None, "poll": 0, "sleep": 0}
    r = _Remote("it printed usage")
    with pytest.raises(RuntimeError, match="cannot start: it printed usage"):
        remote.follow(_job({}), r, {"app_id": "a"}, **kw)
    assert r.stopped
    for rec, why in (({}, None), ({"work_began": 1.0}, "a later container died")):  # a queue; a run that is up
        r = _Remote(why)
        assert remote.follow(_job(rec), r, {"app_id": "a"}, **kw).state == "stopped" and not r.stopped


def test_an_image_not_made_for_modal_is_made_to_run_the_job():
    app = mj.MODAL_APP
    compile(app.replace("__SPEC__", repr("{}")), "app", "exec")
    calls = []

    class Image:
        def __init__(self, *a, **k):
            calls.append(("from_registry", a, k))

        def entrypoint(self, x):
            calls.append(("entrypoint", x))
            return self

    ns = {"modal": SimpleNamespace(Image=SimpleNamespace(from_registry=Image)), "S": {"python": None}}
    exec(app[app.index("PYTHON = ("):app.index("def _common(image)")], ns)  # noqa: S102 - our own template
    ns["_own"]("some/server:1")
    assert calls[1] == ("entrypoint", []) and calls[0][2] == {"setup_dockerfile_commands": [ns["PYTHON"]]}
    ns["S"]["python"] = "3.12"
    ns["_own"]("some/server:1")
    assert calls[2][2] == {"add_python": "3.12"} and calls[3] == ("entrypoint", [])


@pytest.mark.parametrize("has", ["python3", "both", "none"])
def test_python_gets_its_name_only_where_it_is_missing(tmp_path, has):
    app = mj.MODAL_APP
    ns = {}
    exec(app[app.index("PYTHON = ("):app.index("def _own(")], ns)  # noqa: S102
    bin_, local = tmp_path / "bin", tmp_path / "local"
    bin_.mkdir()
    local.mkdir()
    for name in {"python3": ["python3"], "both": ["python3", "python"], "none": []}[has]:
        (bin_ / name).write_text("#!/bin/sh\n")
        (bin_ / name).chmod(0o755)
    for tool in ("ln", "sh"):
        (bin_ / tool).symlink_to(subprocess.run(["which", tool], capture_output=True, text=True).stdout.strip())
    script = ns["PYTHON"].removeprefix("RUN ").replace("/usr/local/bin/python", str(local / "python"))
    assert subprocess.run(["/bin/sh", "-c", script], env={"PATH": str(bin_)}).returncode == 0
    assert (local / "python").exists() == (has == "python3")


# ------------------------------------------------------------------ what a job that never ran cost


def test_gpu_time_counts_from_when_the_container_is_up():
    j = {"usd_per_hour": 6.0, "began": 1000.0}
    assert cost.accrued(j, 1600.0, "so far")["usd"] == 1.0  # nobody can say it is not running
    idle = cost.accrued(j, 1600.0, "so far", up=False)
    assert idle["usd"] == 0.0 and "no container of it came up" in idle["basis"]
    assert cost.accrued({**j, "work_began": 1300.0}, 1600.0, "so far", up=False)["usd"] == 0.5


def test_the_time_up_is_the_containers_own_however_late_its_line_is_read():
    rec = {}
    job = _job(rec)
    command._note_up(job, f"{mj.STARTED} (1300)")
    command._note_up(job, f"{mj.STARTED} (1900)")  # a second container: the first start counts
    assert rec["work_began"] == 1300.0
    app = mj.MODAL_APP
    assert "up = time.time()" in app and "starts.append(up)" in app


@pytest.mark.parametrize("left,ran", [({"starts": 1, "started_at": 1300.0}, True), ({"files": 0}, False),
                                      ({"files": 3}, True),  # its start is listed and could not be read
                                      ({"error": "NotFoundError: no such directory"}, False),
                                      ({"error": "ConnectionError: offline"}, True), (None, True)])
def test_a_job_is_only_free_when_its_folder_shows_it_never_ran(monkeypatch, left, ran):
    monkeypatch.setattr(mj, "LOOK_SECONDS", 0.05 if left is None else 5)
    monkeypatch.setattr(mj, "left_on_volume", lambda key: left if left is not None else time.sleep(1))  # no answer
    rec = {"usd_per_hour": 6.0, "began": 1000.0}
    up, _ = command._note_ran(_job(rec), "k")
    assert up is ran and (cost.accrued(rec, 1600.0, "to its end", up=up)["usd"] > 0) is ran
    assert rec.get("work_began") == (left or {}).get("started_at")


def test_when_an_entry_ended_is_read_with_when_it_began(monkeypatch):
    monkeypatch.setattr(mj, "left_on_volume", lambda key: {"files": 2, "starts": 1, "started_at": 5.0,
                                                           "exit": {"code": 0, "ended": 9.0}})
    assert mj.ran("k") == (True, 5.0, 9.0)


def test_no_container_is_only_said_when_modal_was_asked():
    rows = [None, [], [{"id": "t", "app_id": "a", "app": "x", "started": 1.0}]]
    m = metering.Meter(["a"], rows=lambda: rows.pop(0), info=lambda a: None)
    seen = []
    for _ in range(3):
        m.sample()
        seen.append(m.none_up())
    assert seen == [False, True, False]


# ------------------------------------------------------------------ an error the work went on from

TB = ["Traceback (most recent call last):", '  File "/a.py", line 3, in f', "    g()", "OSError: page 7 is unreadable"]


def _step(i):
    return f"OPENTRAIN_METRIC phase=pages step={i} total=9"


def test_a_script_that_went_on_after_an_error_did_not_crash():
    log = [_step(6), *TB, _step(8), "note", _step(9), "wrote 8 pages"]
    assert failures.crash_in_log(log) is None and failures.passed_errors(log) == ["OSError: page 7 is unreadable"]


def test_an_error_whose_header_was_cut_off_is_named_too():
    log = [_step(6), "site shop FAILED: ee", *TB[1:], _step(7), _step(9)]
    assert failures.crash_in_log(log) is None and failures.passed_errors(log) == ["OSError: page 7 is unreadable"]


def test_saying_the_same_step_again_or_a_new_error_at_the_end_is_not_going_on():
    assert failures.crash_in_log([_step(8), _step(9), *TB, _step(9)]) == "OSError: page 7 is unreadable"
    assert failures.crash_in_log([_step(8), *TB, _step(9), "ValueError: could not save"]) == "ValueError: could not save"
    assert failures.crash_in_log([_step(9), *TB, "OPENTRAIN_METRIC phase=upload step=1"]) is None  # the next phase


def test_a_script_that_ends_in_its_error_still_failed():
    for log in ([_step(6), *TB], [_step(6), *TB, "cleaning up", "bye"], [*TB]):
        assert failures.crash_in_log(log) == "OSError: page 7 is unreadable" and failures.passed_errors(log) == []
    both = [_step(1), *TB, _step(2), *TB[:3], "ValueError: the last one"]
    assert failures.crash_in_log(both) == "ValueError: the last one"
    assert failures.passed_errors(both) == ["OSError: page 7 is unreadable"]


# ------------------------------------------------------------------ an attempt whose box never came up

FAKE = '''
import asyncio, enum, pathlib, types
class TrialEvent(enum.Enum):
    START = "start"; END = "end"
class TrialQueue:
    def __init__(self): self.hooks = []
    async def _execute_trial_with_retries(self, config):
        left = config.outcomes.pop(0)
        d = pathlib.Path(config.trials_dir) / config.name
        assert not d.exists(); d.mkdir(parents=True)
        r = types.SimpleNamespace(trial_name=config.name, step_results=None, verifier_result=None, agent_result=None,
            exception_info=types.SimpleNamespace(exception_type="Odd") if left != "ok" else None,
            agent_execution=None if left == "setup" else object())
        for ev in TrialEvent:
            for h in self.hooks:
                await h(types.SimpleNamespace(result=r, event=ev, trial_id=f"{config.name}-{len(config.outcomes)}",
                    trial_name=config.name, task_name="t", timestamp=types.SimpleNamespace(timestamp=lambda: 1.0)))
        return r
class Job:
    def __init__(self): self.q = TrialQueue()
    def add_hook(self, event, hook):
        if hook not in self.q.hooks: self.q.hooks.append(hook)
def app():
    import json, sys
    real = asyncio.sleep
    asyncio.sleep = lambda s: real(0)
    async def go():
        for name, outcomes in json.loads(sys.argv[1]).items():
            c = types.SimpleNamespace(name=name, outcomes=outcomes, trials_dir=sys.argv[2])
            await Job().q._execute_trial_with_retries(c)
            print(name, len(c.outcomes))
    asyncio.run(go())
'''


def test_only_an_attempt_whose_agent_never_ran_is_set_up_again(tmp_path):
    for mod, names in (("job", "Job"), ("trial/hooks", "TrialEvent"), ("trial/queue", "TrialQueue"), ("cli/main", "app")):
        f = tmp_path / "lib" / "harbor" / f"{mod}.py"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"from harbor.fake import {names}\n")
    (tmp_path / "lib/harbor/fake.py").write_text(FAKE)
    from opentrain.evals import harbor

    cases = {"slow": ["setup", "ok"], "broken": ["setup"] * 5 + ["ok"], "patchy": ["setup"] * 4 + ["ok"], "model": ["agent", "ok"], "fine": ["ok", "ok"]}
    p = subprocess.run([sys.executable, str(Path(harbor.__file__).with_name("harbor_bridge.py")), json.dumps(cases),
                        str(tmp_path / "trials")], capture_output=True, text=True,
                       env={"PYTHONPATH": str(tmp_path / "lib"), harbor.SETUP_RETRIES: "1", "OPENTRAIN_EVENT_SECRET": "s"})
    assert p.returncode == 0, p.stderr
    assert p.stdout.split("\n")[:5] == ["slow 0", "broken 1", "patchy 0", "model 1", "fine 1"]  # only for setup
    ev = [json.loads(json.loads(x.split(" ", 1)[1])["payload"]) for x in p.stderr.splitlines() if "OPENTRAIN_EVENT" in x]
    ends = [(e["name"], e["event"]) for e in ev if e["event"] != "start"]
    assert ends == [("slow", "setup-again"), ("slow", "end"), *[("broken", "setup-again")] * 4, ("broken", "end"),
                    *[("patchy", "setup-again")] * 4, ("patchy", "end"), ("model", "end"), ("fine", "end")]


def test_a_setup_that_fails_quickly_gets_more_tries_than_a_slow_one():
    from opentrain.evals.harbor_bridge import QUICK_SECONDS, set_up_again

    def setups(seconds, tries=1):
        n = 0
        while set_up_again(n, (n + 1) * seconds, tries):
            n += 1
        return n

    assert setups(75) == 4 and setups(QUICK_SECONDS) == 1 and setups(250) == 2
    assert setups(1, tries=0) == 0 and setups(QUICK_SECONDS, tries=6) == 6


@pytest.mark.parametrize("sealed", [False, True])
def test_the_row_of_a_failed_setup_waits_for_its_next_start(sealed):
    out = []
    ob = experiments.Observer(out.append)
    ob({"event": "begin", "tasks": ["a", "b"], "n": 1, "sealed": sealed})
    at = time.time() + 1
    ob({"event": "start", "id": "x", "task": "a", "at": at})
    ob({"event": "setup-again", "id": "x", "task": "a", "at": at + 1})
    row = out[-1]["attempts"][0]
    assert row["stage"] == "queued" and row["setup_failures"] == 1 and row["outcome"] == "pending"
    ob({"event": "start", "id": "y", "task": "a", "at": at + 2})
    ob({"event": "end", "id": "y", "task": "a", "at": at + 3, "reward": 1.0})
    assert out[-1]["attempts"][0]["outcome"] == "passed" and len(out[-1]["attempts"]) == 2


# ------------------------------------------------------------------ a description that leaves out what is checked


def test_missing_facts_go_before_what_the_tests_need_and_change_nothing_else():
    text = "Sort the menu.\n\nThe tests check for this exact text, so use it word for word:\n- `Soup`"
    got = unsaid.add(text, ["Drinks come last."])
    assert got.startswith("Sort the menu.\n\nAlso required:\n- Drinks come last.\n\nThe tests check") and got.endswith("`Soup`")
    assert unsaid.add(text, []) == text


@pytest.fixture
def tasks(tmp_path, monkeypatch):
    from opentrain.data.tasks import HeldoutStore, Store

    stores = {Store: {}, HeldoutStore: {}}
    for cls, name, sealed in ((Store, "open", False), (Store, "clear", False), (HeldoutStore, "shut", True)):
        d = tmp_path / ("sealed" if sealed else "train") / name
        d.mkdir(parents=True)
        (d / "instruction.md").write_text(f"Do {name}.")
        stores[cls][name] = d

    def task(cls, i):
        return SimpleNamespace(task_id=i, source_session="commit-1", instruction=(stores[cls][i] / "instruction.md").read_text())

    for cls in stores:
        monkeypatch.setattr(cls, "__contains__", lambda self, i, c=cls: i in stores[c])
        monkeypatch.setattr(cls, "__iter__", lambda self, c=cls: iter([task(c, i) for i in stores[c]]))
        monkeypatch.setattr(cls, "folder", lambda self, i, c=cls: stores[c][i])
        monkeypatch.setattr(cls, "get", lambda self, i, c=cls: task(c, i))
    monkeypatch.setattr(unsaid, "missing", lambda t, model: [] if "clear" in t.instruction else ["Ends with a dot."])
    return SimpleNamespace(state=tmp_path, folder=lambda n: stores[HeldoutStore if n == "shut" else Store][n],
                           open=stores[Store], sealed=stores[HeldoutStore])


def test_a_check_changes_no_text_and_keeps_a_sealed_task_to_itself(tasks):
    said = []
    assert unsaid.unchecked(tasks.state) == 3
    r = unsaid.check_tasks(tasks.state, say=said.append)
    assert (r["checked"], r["lacking"], r["sealed_lacking"], r["fixed"]) == (3, 2, 1, 0)
    assert r["missing"] == {"open": ["Ends with a dot."]} and "shut" not in json.dumps(r) + " ".join(said)
    assert tasks.folder("open").joinpath("instruction.md").read_text() == "Do open."
    assert "facts" not in json.loads((tasks.folder("shut") / "meta.json").read_text())["description_check"]
    assert unsaid.unchecked(tasks.state) == 0


def test_completing_adds_the_facts_and_a_later_edit_is_unread_again(tasks):
    assert unsaid.check_tasks(tasks.state, fix=True)["fixed"] == 2
    for name in ("open", "shut"):
        assert tasks.folder(name).joinpath("instruction.md").read_text().endswith("Also required:\n- Ends with a dot.")
        assert tasks.folder(name).joinpath("instruction.original.md").read_text() == f"Do {name}."
    assert unsaid.unchecked(tasks.state) == 0
    tasks.folder("open").joinpath("instruction.md").write_text("Something else.")
    assert unsaid.unchecked(tasks.state) == 1


def test_a_task_that_could_not_be_read_is_reported_not_passed(tasks, monkeypatch):
    monkeypatch.setattr(unsaid, "missing", lambda t, model: 1 / 0)
    r = unsaid.check_tasks(tasks.state)
    assert r["checked"] == 0 and len(r["failed"]) == 3 and unsaid.unchecked(tasks.state) == 3


@pytest.mark.parametrize("when", ["while it is read", "after it was read"])
def test_a_task_sealed_during_the_check_is_told_as_a_count_only(tasks, monkeypatch, when):
    def seal():
        if "open" in tasks.open:
            tasks.sealed["open"] = tasks.open.pop("open")

    def missing(t, model):
        if when == "while it is read" and t.task_id == "open":
            seal()
        return ["Ends with a dot."]

    monkeypatch.setattr(unsaid, "missing", missing)
    order = iter(range(9))
    r = unsaid.check_tasks(tasks.state, workers=1, say=lambda text: next(order) == 2 and seal())
    assert r["checked"] == 3 and r["sealed_lacking"] == 2 and "open" not in r["missing"]


def test_why_a_task_could_not_be_read_is_not_told_once_it_is_sealed(tasks, monkeypatch):
    def missing(t, model):
        tasks.sealed.update(tasks.open)
        tasks.open.clear()
        raise ValueError("the tests want SECRET")

    monkeypatch.setattr(unsaid, "missing", missing)
    r = unsaid.check_tasks(tasks.state, workers=1)
    assert len(r["failed"]) == 3 and "SECRET" not in json.dumps(r) and "open" not in json.dumps(r)


def test_a_task_dropped_or_edited_while_it_is_read_does_not_end_the_check(tasks, monkeypatch):
    def missing(t, model):
        if t.task_id == "open":
            tasks.folder("open").joinpath("instruction.md").write_text("Edited meanwhile.")
        if t.task_id == "clear":
            tasks.open.pop("clear")
        return ["Ends with a dot."]

    monkeypatch.setattr(unsaid, "missing", missing)
    folder = tasks.folder("open")
    r = unsaid.check_tasks(tasks.state, fix=True, workers=1)
    assert r["checked"] == 1 and len(r["failed"]) == 2 and folder.joinpath("instruction.md").read_text() == "Edited meanwhile."


def test_the_reader_sees_the_tests_the_change_and_the_code_before(tmp_path, monkeypatch):
    def git(*a):
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=a@b", "-c", "user.name=a", *a], check=True,
                              capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    revs = []
    for n in ("soup", "stew"):
        (tmp_path / "menu.py").write_text(f"DISH = '{n}'\n")
        (tmp_path / "test_menu.py").write_text(f"assert '{n}'\n")
        git("add", "-A")
        git("commit", "-qm", n)
        revs.append(git("rev-parse", "HEAD"))
    task = SimpleNamespace(repo=str(tmp_path), base_commit=revs[0], reference_commit=revs[1], test_files=("test_menu.py",),
                           instruction="Change the dish.")
    sent = []

    def answer(text):
        monkeypatch.setattr("opentrain.kernel.complete.complete",
                            lambda model, msgs, **k: sent.append(msgs[1]["content"]) or SimpleNamespace(text=text))

    answer('Here: {"missing": ["The dish is  stew.", ""]}')
    assert unsaid.missing(task, "m") == ["The dish is stew."]
    assert "Change the dish." in sent[0] and "+DISH = 'stew'" in sent[0] and "+assert 'stew'" in sent[0]
    assert "### menu.py\nDISH = 'soup'" in sent[0]
    answer('{"missing": []}')
    gone = SimpleNamespace(**{**vars(task), "repo": str(tmp_path / "gone")})
    for unread in (gone, SimpleNamespace(**{**vars(task), "test_files": ("other.py",)})):  # nothing read is not "enough"
        with pytest.raises(ValueError):
            unsaid.missing(unread, "m")
    for bad in ("I cannot say", '{"other": 1}'):  # no answer is never "says enough"
        answer(bad)
        with pytest.raises(ValueError):
            unsaid.missing(task, "m")
