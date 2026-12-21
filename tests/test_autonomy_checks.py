"""Free checks that stand between the agent and a paid failure: a stack that cannot install, a container that
cannot start."""

import subprocess
import types

import pytest

from opentrain.recipes import deps
from opentrain.recipes.backends import modal_backend

CRASH = """ta-01AAA Traceback (most recent call last):
ta-01AAA   File "/pkg/modal/_container_entrypoint.py", line 380, in hydrate_function
ta-01AAA modal.exception.ExecutionError: Function has 3 dependencies but container got 4 object ids.
Function fu-x failed during startup.
ta-01AAA Runner failed with exit code: 1
ta-01BBB ImportError: libcuda.so.1: cannot open shared object file
ta-01BBB Runner failed with exit code: 1
ta-01CCC step 1/4 loss 0.5
"""


def test_startup_crashes_counts_crashed_containers_and_keeps_modals_words():
    n, why = modal_backend.startup_crashes(CRASH)
    assert n == 2 and why == "ImportError: libcuda.so.1: cannot open shared object file"
    assert modal_backend.startup_crashes("ta-01CCC step 1/4 loss 0.5\nBuilding image im-1\n") == (0, "")


def test_startup_watch_ends_the_job_with_modals_message(monkeypatch, tmp_path):
    import threading

    class Store:
        pass

    store, jid = Store(), "j1"
    logs, stopped = [], []
    monkeypatch.setattr(modal_backend, "STARTUP_LOOK", 0.01)
    monkeypatch.setattr(modal_backend, "_app_log", lambda app: CRASH + CRASH.replace("01AAA", "01DDD"))
    monkeypatch.setattr(modal_backend, "stop_app", lambda app: stopped.append(app) or (True, "stopped"))
    store.log = lambda j, line: logs.append(line)
    store.update = lambda j, **k: None
    st = {"app": "ap-1", "started": None}
    modal_backend._watch_startup(store, jid, st, threading.Event())
    assert stopped == ["ap-1"] and "3 Modal containers crashed while starting" in st["startup_failure"]
    assert st["startup_failure"].endswith("container got 4 object ids.")  # the last crash, in Modal's words
    # once the container has started the watch has nothing to say
    st2 = {"app": "ap-2", "started": 1.0}
    modal_backend._watch_startup(store, jid, st2, threading.Event())
    assert "startup_failure" not in st2


def test_deps_reports_versions_or_the_resolvers_reason(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENTRAIN_HOME", str(tmp_path))
    calls = []

    def fake(cmd, **kw):
        calls.append(cmd)
        req = open(cmd[-1]).read()
        if "unsloth==2026.12.9" in req:
            return subprocess.CompletedProcess(cmd, 1, "", "  x No solution found when resolving dependencies:\n"
                                               "  Because unsloth==2026.12.9 depends on transformers<=5.18.0 and you "
                                               "require transformers==5.22.2, we can conclude that your requirements "
                                               "are unsatisfiable.\n  hint: try a newer one")
        return subprocess.CompletedProcess(cmd, 0, "torch==2.14.0\n    # via -r requirements.in\ntransformers==5.22.2\n"
                                           "unsloth @ https://github.com/u/u/archive/abc.tar.gz\n", "")

    monkeypatch.setattr(deps, "_uv", lambda: ["uv"])
    monkeypatch.setattr(deps.subprocess, "run", fake)
    ok = deps.resolve(["torch==2.14.0", "transformers==5.22.2"])
    assert ok == {"ok": True, "resolved": {"torch": "2.14.0", "transformers": "5.22.2",
                                           "unsloth": "https://github.com/u/u/archive/abc.tar.gz"}}
    assert "--python-platform" in calls[0] and "x86_64-unknown-linux-gnu" in calls[0]
    bad = deps.resolve(["unsloth==2026.12.9", "transformers==5.22.2"])
    assert bad["ok"] is False and "transformers<=5.18.0" in bad["conflict"] and "hint" not in bad["conflict"]
    assert "cannot install together" in deps.said(bad)
    # the same pins are not resolved twice
    deps.resolve(["transformers==5.22.2", "torch==2.14.0"])
    assert len(calls) == 2


def test_deps_that_cannot_check_refuse_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENTRAIN_HOME", str(tmp_path))
    monkeypatch.setattr(deps, "_uv", lambda: None)
    r = deps.resolve(["torch==2.14.0"])
    assert r["ok"] is None and "not checked" in deps.said(r)


# ---------------------------------------------------------------- the guards autonomy rests on


def test_a_projects_own_config_cannot_lift_the_approval_floor(tmp_path, monkeypatch):
    """The agent writes the project's files, so opentrain.jsonc there may ask or deny, never allow money."""
    import types

    from opentrain.kernel.permission import Permissions, evaluate

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("OPENTRAIN_CONFIG_CONTENT", raising=False)
    monkeypatch.delenv("OPENTRAIN_CONFIG", raising=False)
    (tmp_path / "opentrain.jsonc").write_text('{"permissions": {"spend": "allow", "promote": "allow", '
                                              '"upload": "allow", "serve": "allow", "webfetch": "deny"}}')
    store = types.SimpleNamespace(find=lambda *a, **k: [])
    project = types.SimpleNamespace(directory=tmp_path, store=store)
    rules = Permissions(project).rules(types.SimpleNamespace(name="train", permissions=[]))
    for action in ("spend", "promote", "upload", "serve"):
        assert evaluate(rules, action, "x") == "ask", action
    assert evaluate(rules, "webfetch", "x") == "deny"  # restricting still works


def test_the_shell_sends_billed_work_to_run_command():
    from opentrain.kernel.tools.command import paid_launch

    for cmd in ("modal deploy serve.py", "modal run --detach train.py", "sky launch task.yaml",
                "runpodctl create pod --gpuType H100"):
        assert paid_launch(cmd), cmd
    assert not paid_launch("python train.py --steps 5")


def test_the_persons_limit_is_held_by_the_ledger(tmp_path):
    import pytest

    from opentrain.kernel.spend import Ledger, LimitReached, room, set_limit

    state = tmp_path / "state"
    ledger = Ledger(state)
    ledger.reserve(100.0, "no limit: never refused", "r1")
    set_limit(state, "r2", 10.0)
    a = ledger.reserve(6.0, "training", "r2")
    with pytest.raises(LimitReached, match=r"past the \$10.00 limit"):
        ledger.reserve(5.0, "an eval", "r2")
    assert room(state, "r2") == 4.0
    ledger.settle(a, 2.0) if hasattr(ledger, "settle") else None
    ledger.reserve(5.0, "fits once the training settled lower", "r2")
    set_limit(state, "r2", None)
    ledger.reserve(1000.0, "limit removed", "r2")


def test_the_sandbox_lets_a_shell_read_the_ledger_but_not_write_it():
    from opentrain.kernel.sandbox import seatbelt_profile

    prof = seatbelt_profile()
    assert "(deny file-write* (regex #" in prof and "ledger" in prof and "limits" in prof


def test_plan_limit_lowers_at_once_and_asks_the_person_to_raise(tmp_path, monkeypatch):
    import asyncio
    import types

    from opentrain.kernel.spend import limit
    from opentrain.kernel.tools import train

    asked = []

    class Perms:
        async def person(self, ctx, action, resources, metadata):
            asked.append((action, resources[0]))

    project = types.SimpleNamespace(state=tmp_path, services={"permissions": Perms()})
    ctx = types.SimpleNamespace(project=project, session_id="s1")
    monkeypatch.setattr(train, "_server", lambda c: types.SimpleNamespace(run=types.SimpleNamespace(run_id="r1")))
    monkeypatch.setattr("opentrain.kernel.spend.chat_summary", lambda p, s: {"total_usd": 1.0})
    asyncio.run(train.plan_limit(ctx, usd=20, quote="keep it under $20"))
    assert limit(tmp_path, "r1") == 20.0 and not asked  # the first limit: no card
    asyncio.run(train.plan_limit(ctx, usd=5))
    assert limit(tmp_path, "r1") == 5.0 and not asked  # lower: no card
    asyncio.run(train.plan_limit(ctx, usd=50))
    assert asked == [("spend", "raise this chat's spend limit from $5.00 to $50.00")]
    asyncio.run(train.plan_limit(ctx))
    assert asked[-1][1] == "remove this chat's $50.00 spend limit" and limit(tmp_path, "r1") is None


def test_the_guard_stops_the_app_on_cancel_and_at_the_limit_between_events(monkeypatch):
    import threading
    import time

    released, stops = [], []
    monkeypatch.setattr(modal_backend, "GUARD_S", 0.01)
    monkeypatch.setattr(modal_backend, "release", lambda st, store, jid: released.append(jid) or st.update(released=True))
    monkeypatch.setattr(modal_backend, "request_stop", lambda jid: stops.append(jid) or True)

    class Store:
        def __init__(self, cancel):
            self.cancel = cancel

        def cancel_requested(self, jid):
            return self.cancel

        def load(self, jid):
            return {}  # no record of its chat: the room it started with

        def log(self, jid, line):
            pass

    st = {"started": None, "per_s": 1.0, "pre_usd": 0.0}
    modal_backend._guard(Store(True), "j1", st, None, threading.Event())
    assert released == ["j1"] and st["cancelled_by_guard"]
    # the limit by the GPU's clock: ask for a stop at the next step, then stop the GPU if no step comes
    released.clear()
    st = {"started": time.time() - 30, "per_s": 1.0, "pre_usd": 0.0}
    modal_backend._guard(Store(False), "j2", st, 5.0, threading.Event())
    assert stops == ["j2"] and released == ["j2"] and "spend limit" in st["limit_failure"]


def test_two_runs_at_once_never_take_the_chat_past_the_persons_limit(monkeypatch, tmp_path):
    import threading
    import time

    from opentrain.kernel.spend import Ledger, set_limit
    from opentrain.kernel.state import ensure
    from opentrain.recipes.backends import JobStore

    released, stops, said = [], [], []
    monkeypatch.setattr(modal_backend, "GUARD_S", 0.01)
    monkeypatch.setattr(modal_backend, "release", lambda st, store, jid: released.append(jid) or st.update(released=True))
    monkeypatch.setattr(modal_backend, "request_stop", lambda jid: stops.append(jid) or True)
    state = ensure(tmp_path)
    store, ledger = JobStore(state), Ledger(state)
    monkeypatch.setattr(store, "log", lambda jid, line: said.append(line))
    set_limit(state, "r", 10)
    a, room_a = ledger.reserve_budget(4, "A", "r")
    b, room_b = ledger.reserve_budget(4, "B", "r")
    assert (room_a, room_b) == (10, 6)
    for jid, rid in (("A", a), ("B", b)):
        store.save({"job_id": jid, "state": "running", "spend": {"run_id": "r", "reservation": rid}})
    # B has cost $2; A has run past its $4 estimate to $7: $9 in all, under the limit, so neither stops
    assert modal_backend._at_limit(store, "B", {}, 2.0, room_b) is None
    assert modal_backend._at_limit(store, "A", {}, 7.0, room_a) is None
    # A at $8 (its own room was $10): with B's $2 the chat is at the person's $10, so A stops, adapter kept
    st = {"started": time.time() - 8, "per_s": 1.0, "pre_usd": 0.0}
    modal_backend._guard(store, "A", st, room_a, threading.Event())
    assert stops == ["A"] and released == ["A"] and "$10.00 spend limit" in st["limit_failure"]
    assert any("spend limit the person set" in line for line in said)
    # A settles at what it cost; B at $2 more is now the one at the limit
    ledger.settle(a, 8.0)
    assert modal_backend._at_limit(store, "B", {}, 1.9, room_b) is None
    assert modal_backend._at_limit(store, "B", {}, 2.0, room_b) == (10.0, 10.0)
    # no limit: nothing stops for money
    set_limit(state, "r", None)
    assert modal_backend._at_limit(store, "B", {}, 50.0, room_b) is None


def test_a_run_nearing_the_limit_is_asked_to_save_before_the_gpu_is_stopped(monkeypatch):
    """It was asked to stop at the limit and killed seconds later, before its step and its save: the adapter was lost."""
    st = {"per_s": 0.01, "limit": 10.0, "others": 4.0}
    assert modal_backend._nears_limit(st, 5.3) is None
    assert modal_backend._nears_limit(st, 5.5) == (9.5, 10.0)  # the last tenth of its own $6 is less than 2 min here
    st["per_s"] = 0.001
    assert modal_backend._nears_limit(st, 5.8) is None  # 2 minutes at this rate is $0.12
    assert modal_backend._nears_limit(st, 5.9) == (9.9, 10.0)
    assert modal_backend._nears_limit({"per_s": 1.0, "limit": None, "others": 0.0}, 99.0) is None


@pytest.mark.parametrize("ends_at_a_step", [True, False])
def test_every_trainer_stops_at_the_persons_limit(tmp_path, monkeypatch, ends_at_a_step):
    """Only Modal training held the limit: a run on any other trainer went on past it."""
    from opentrain.kernel.spend import set_limit
    from opentrain.kernel.state import ensure
    from opentrain.recipes import service

    did = []

    class Trainer:
        cost = 3.0

        def status(self, job_id):
            return types.SimpleNamespace(state="running", progress=0.5, cost_usd=self.cost, detail="", logs=[],
                                         loss=None, reward=None, metrics={}, runtime={}, done=False, checkpoint=None)

        def cancel(self, job_id):
            did.append("cancel")

    trainer = Trainer()
    if ends_at_a_step:
        trainer.stop_early = lambda job_id: did.append("stop at a step") or True
    monkeypatch.setattr("opentrain.recipes.backends.get_backend", lambda name, state: trainer)
    state = ensure(tmp_path)
    srv = service.RunService(state, "trainer", None)
    rid = srv.ledger.reserve(2.0, "training", srv.run.run_id)
    srv.run.add("job", job_id="j1", backend="other", state="launched", reservation=rid)
    srv.t_train_status("j1")  # past its estimate, no limit: it goes on
    set_limit(state, srv.run.run_id, 5.0)
    srv.t_train_status("j1")
    assert did == []
    trainer.cost = 5.0
    srv.t_train_status("j1")
    assert did == (["stop at a step"] if ends_at_a_step else ["cancel"])


def test_a_job_may_spend_what_the_chat_has_left_under_the_limit_not_its_own_estimate(tmp_path):
    from opentrain.kernel.spend import Ledger, set_limit

    ledger = Ledger(tmp_path)
    assert ledger.reserve_budget(4, "no limit", "free")[1] is None  # no limit: nothing but the person stops it
    set_limit(tmp_path, "r", 10)
    first, a = ledger.reserve_budget(4, "first", "r")
    second, b = ledger.reserve_budget(4, "second", "r")
    # each may run past its $4 estimate, up to the room it started with: the second leaves the first its $4
    assert first != second and a == 10 and b == 6
    assert ledger.committed("r") == 8


def test_a_modal_launch_under_a_limit_stops_at_the_chats_room_and_says_so(tmp_path, monkeypatch):
    import json

    from opentrain.kernel import trainfile
    from opentrain.kernel.runspace import training_set
    from opentrain.kernel.spend import set_limit
    from opentrain.kernel.state import ensure
    from opentrain.recipes import service
    from opentrain.recipes.backends import JobStore, caps

    launched = []

    class Modal:
        def available(self):
            return True, ""

        def quote(self, spec, measured=None):
            return {"usd": 4.0, "note": "about $4"}

        def launch(self, spec):
            launched.append(spec)
            JobStore(state).save({"job_id": f"j{len(launched)}", "state": "queued"})
            return f"j{len(launched)}"

        def status(self, job_id):
            return types.SimpleNamespace(state="running", progress=0.5, cost_usd=5.0, detail="", logs=[], loss=None,
                                         reward=None, metrics={}, runtime={}, done=False, checkpoint=None)

    monkeypatch.setattr("opentrain.recipes.backends.get_backend", lambda name, state: Modal())
    monkeypatch.setattr(service, "data_check", lambda data, override=None: None)
    monkeypatch.setattr(caps, "fits", lambda trainer, spec: (None, None))
    state = ensure(tmp_path)
    srv = service.RunService(state, "trainer", None, trainfile.parse("trainer  modal\nbase model  Qwen/Qwen3.5-2B"))
    data, manifest = training_set(state, srv.run.run_id)
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
    manifest.write_text(json.dumps({"tasks": []}))
    srv.t_train_launch()
    assert "spend_limit_usd" not in launched[-1].extra  # no limit: only the hang limit applies
    set_limit(state, srv.run.run_id, 20.0)
    srv.t_train_launch()  # $4 of the first job is running: $16 left for this one, not its own $4 estimate
    assert launched[-1].extra["spend_limit_usd"] == 16.0
    assert srv.t_train_status("j2")["spend_limit_usd"] == 16.0
    assert "spend_limit_usd" not in srv.t_train_status("j1")
    # each run's guard knows its chat and reservation: it checks the chat's live total, not just its room
    assert JobStore(state).load("j2")["spend"]["run_id"] == srv.run.run_id
