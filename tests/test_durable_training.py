"""A trained adapter is never lost: saves along the way, a stop before the time limit, going on from a save,
and no launch planned to take most of a trainer's limit. No ML stack, no network: fakes throughout."""

from __future__ import annotations

import re
import types
from pathlib import Path

import pytest

from opentrain.recipes.backends import caps, checkpoints


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def test_a_save_is_due_every_n_steps_or_every_m_minutes():
    clock = Clock()
    c = checkpoints.Cadence(every_steps=5, every_minutes=10, now=clock)
    assert not c.due(4) and c.due(5)
    c.mark(5)
    assert not c.due(6)
    clock.t += 601  # ten minutes on, one step later: due on time
    assert c.due(6)
    c.mark(6)
    assert not c.due(6)  # never twice for the same step


def test_the_plan_reads_the_specs_knobs():
    assert checkpoints.plan({}) == checkpoints.DEFAULTS
    p = checkpoints.plan({"checkpoint_every_steps": 20, "checkpoint_every_minutes": 5, "checkpoint_keep": 3})
    assert p == {"every_steps": 20, "every_minutes": 5.0, "keep": 3}


def test_only_the_newest_saves_are_kept_and_latest_picks_by_step_number(tmp_path):
    for n in (9, 10, 2, 100):
        (tmp_path / f"step-{n}").mkdir()
        checkpoints.write_meta(str(tmp_path / f"step-{n}"), n)
    (tmp_path / "notes").mkdir()  # not a save
    assert checkpoints.latest(str(tmp_path)) == (100, str(tmp_path / "step-100"))
    gone = checkpoints.prune(str(tmp_path), keep=2)
    assert sorted(Path(g).name for g in gone) == ["step-2", "step-9"]
    assert [n for n, _ in checkpoints.saves(str(tmp_path))] == [10, 100]
    assert checkpoints.latest(str(tmp_path / "step-10")) == (10, str(tmp_path / "step-10"))  # one save itself
    assert checkpoints.latest(str(tmp_path / "missing")) is None
    (tmp_path / "hf").mkdir()
    (tmp_path / "hf" / "checkpoint-7").mkdir()  # the HF trainer's names count too
    (tmp_path / "hf" / "checkpoint-7" / checkpoints.HF_DONE).write_text("{}")
    assert checkpoints.latest(str(tmp_path / "hf"))[0] == 7


def test_a_save_cut_off_before_it_finished_writing_is_never_resumed_from(tmp_path):
    # step-20 has its weights but no meta: the run died while saving. Resuming from it would load half a state
    for n in (10, 20):
        (tmp_path / f"step-{n}").mkdir()
        (tmp_path / f"step-{n}" / "adapter_model.safetensors").write_text("w")
    checkpoints.write_meta(str(tmp_path / "step-10"), 10)
    assert checkpoints.latest(str(tmp_path)) == (10, str(tmp_path / "step-10"))
    assert checkpoints.latest(str(tmp_path / "step-20")) is None  # named itself, still not whole
    (tmp_path / "checkpoint-30").mkdir()  # the HF trainer's save without its trainer_state.json yet
    assert checkpoints.latest(str(tmp_path))[0] == 10


def test_the_deadline_keeps_a_margin_before_the_hard_limit():
    clock = Clock(0.0)
    d = checkpoints.Deadline(6 * 3600, started=0.0, now=clock)
    assert checkpoints.margin(6 * 3600) == pytest.approx(0.05 * 6 * 3600)  # 18 min on a 6 h limit
    assert checkpoints.margin(3600) == 600  # at least ten minutes
    clock.t = 6 * 3600 - 0.05 * 6 * 3600 - 1
    assert not d.reached()
    clock.t += 2
    assert d.reached()
    assert not checkpoints.Deadline(None, now=clock).reached()  # no limit, never reached


def test_the_trainer_callback_saves_when_due_and_saves_then_stops_at_the_deadline():
    clock = Clock(0.0)
    saved, capped = [], []
    cb = checkpoints.trainer_callback(checkpoints.Cadence(3, 60, now=clock), checkpoints.Deadline(7200, started=0.0, now=clock),
                                      on_saved=saved.append, on_cap=capped.append, base=object)
    state, control = types.SimpleNamespace(global_step=0), types.SimpleNamespace(should_save=False,
                                                                                 should_training_stop=False)
    for step in (1, 2, 3):
        state.global_step = step
        control.should_save = False
        cb.on_step_end(None, state, control)
    assert control.should_save and not control.should_training_stop  # step 3: a save is due
    cb.on_save(None, state, control)
    assert saved == [3]
    clock.t = 7200  # past the deadline
    state.global_step, control.should_save = 4, False
    cb.on_step_end(None, state, control)
    assert control.should_save and control.should_training_stop and capped == [4]
    control.should_save = control.should_training_stop = False
    cb.on_step_end(None, state, control)
    assert capped == [4]  # once


def test_a_launch_planned_past_80_percent_of_the_limit_is_warned_not_refused(monkeypatch):
    # the estimate is rough and a run at the limit saves and can resume: only a run that cannot finish is refused
    spec = types.SimpleNamespace(method="sft", data="x")
    at = lambda h: lambda trainer, s: (h * 3600, "H100")  # noqa: E731 - the estimate on the GPU it starts on
    monkeypatch.setattr(caps, "wall_seconds", at(5.5))
    refused, msg = caps.fits("modal", spec)
    assert refused is None and msg and "5.5 h" in msg and "(H100;" in msg and "6 h" in msg and "OT_TRAIN_TIMEOUT_S" in msg
    assert "resume_from" in msg and "fewer" not in msg  # the cap's facts, never "train on less"
    monkeypatch.setattr(caps, "wall_seconds", at(4))
    assert caps.fits("modal", spec) == (None, None)
    assert caps.fits("tinker", spec) == (None, None) and caps.fits("local", spec) == (None, None)  # no limit
    monkeypatch.setenv("OT_TRAIN_TIMEOUT_S", str(10 * 3600))
    monkeypatch.setattr(caps, "wall_seconds", at(5.5))
    assert caps.fits("modal", spec) == (None, None)  # a raised limit fits it
    monkeypatch.setattr(caps, "wall_seconds", at(48))
    assert caps.fits("modal", spec)[0] is None  # twice Modal's ceiling: within the estimate's error, so a warning
    monkeypatch.setattr(caps, "wall_seconds", at(300))
    refused, _ = caps.fits("modal", spec)
    assert refused and "24 h" in refused and "fewer" not in refused
    assert caps.fits("runpod", spec)[0] is None  # a pod has no ceiling but its own knob


def test_the_limits_match_the_modal_app_and_the_pod_agent():
    here = Path(caps.__file__).parent
    app = (here / "opentrain_modal.py").read_text()
    assert '_cap("OT_TRAIN_TIMEOUT_S", 6)' in app and '_cap("OT_LOOP_TIMEOUT_S", 12)' in app
    assert "timeout=TRAIN_TIMEOUT_S" in app and "timeout=LOOP_TIMEOUT_S" in app
    assert caps.cap_seconds("modal", "sft") == 6 * 3600 and caps.cap_seconds("modal", "rl") == 12 * 3600
    agent = (here / "runpod_agent.py").read_text()
    assert 'os.environ.get("OT_MAX_HOURS", "12")' in agent and caps.cap_seconds("runpod", "sft") == 12 * 3600


def test_the_limits_this_machine_set_reach_the_training_containers():
    # the container imports the app file again, so a limit read only here would leave its deadline at the default
    app = (Path(caps.__file__).parent / "opentrain_modal.py").read_text()
    assert 'CAP_ENV = {"OT_TRAIN_TIMEOUT_S": str(TRAIN_TIMEOUT_S), "OT_LOOP_TIMEOUT_S": str(LOOP_TIMEOUT_S)}' in app
    for image in ("train_image", "loop_image", "fw_image"):
        built = re.search(rf"{image} = (.*?)\n\n", app, re.S).group(1)
        assert "**CAP_ENV" in built, image


def _modal_packages() -> dict[str, list[str]]:
    """The Modal app's package tuples as the container sees them: the f-strings filled in from its constants and
    OT_VLLM, which modal_backend sets from ``models.SERVE_VLLM``."""
    from opentrain.recipes.models import SERVE_VLLM

    app = (Path(caps.__file__).parent / "opentrain_modal.py").read_text()
    torch_v, tf_v = re.search(r'TORCH, TRANSFORMERS = "([^"]+)", "([^"]+)"', app).groups()
    fill = {"{TORCH}": torch_v, "{TRANSFORMERS}": tf_v, "{SERVE_TRANSFORMERS}": tf_v, "{VLLM}": SERVE_VLLM}
    out = {}
    for name in ("TRAIN_PACKAGES", "LOOP_PACKAGES", "SERVE_PACKAGES"):
        body = re.search(rf"{name} = \((.*?)\)\n", app, re.S).group(1)
        pkgs = re.findall(r'f?"([^"]+)"', body)
        for k, v in fill.items():
            pkgs = [p.replace(k, v) for p in pkgs]
        out[name] = pkgs
    return out


def test_every_training_image_package_is_pinned_exactly():
    app = (Path(caps.__file__).parent / "opentrain_modal.py").read_text()
    pkgs = _modal_packages()
    for got in pkgs.values():
        assert got and all(re.fullmatch(r"[a-z0-9_-]+==[0-9][0-9a-z.]*", p) for p in got), got
    for lib in ("torch", "transformers", "peft", "trl", "datasets", "accelerate"):
        assert any(p.startswith(f"{lib}==") for p in pkgs["TRAIN_PACKAGES"])
    assert ".uv_pip_install(*TRAIN_PACKAGES)" in app and ".uv_pip_install(*LOOP_PACKAGES)" in app
    assert ".uv_pip_install(*SERVE_PACKAGES)" in app
    assert '"checkpoints.py"' in app  # shipped next to gpu_train


def test_one_vllm_version_everywhere_and_the_rest_agree_with_it():
    """``models.SERVE_VLLM`` is the vLLM of Modal's serve and loop images, the RunPod image, the TRL framework
    image and the students tool; transformers is in that vLLM's range (0.34.0: >=5.16.1,<5.23) and the same in
    every image; RunPod's pod pins what the Modal images pin."""
    from opentrain.recipes.backends import runpod_backend
    from opentrain.recipes.frameworks.trl import FRAMEWORK
    from opentrain.recipes.models import SERVE_VLLM, version_tuple

    here = Path(caps.__file__).parent
    pkgs = _modal_packages()
    assert f"vllm=={SERVE_VLLM}" in pkgs["LOOP_PACKAGES"] and f"vllm=={SERVE_VLLM}" in pkgs["SERVE_PACKAGES"]
    assert runpod_backend.IMAGE == f"vllm/vllm-openai:v{SERVE_VLLM}"
    assert f"vllm=={SERVE_VLLM}" in FRAMEWORK.pins and all("==" in p for p in FRAMEWORK.pins)
    tf = {p for name in pkgs for p in pkgs[name] if p.startswith("transformers==")}
    assert len(tf) == 1
    assert (5, 16, 1) <= version_tuple(tf.pop()) < (5, 23)
    peft = {p for name in pkgs for p in pkgs[name] if p.startswith("peft==")}
    agent = (here / "runpod_agent.py").read_text()
    assert len(peft) == 1 and f"{peft.pop()} {next(iter({p for p in pkgs['TRAIN_PACKAGES'] if 'transformers' in p}))}" in agent
    for f in (here.parents[1] / "kernel" / "tools" / "coding.py", here / "opentrain_modal.py",
              here / "runpod_backend.py", here.parent / "frameworks" / "trl.py"):
        assert not re.search(r'vllm[=:-]+v?0\.\d+\.\d+|PINNED_VLLM', f.read_text()), f  # no second copy


# ---------------------------------------------------------------- Tinker: saves on Tinker, kept to the newest few


class FakeTraining:
    def __init__(self):
        self.saved = []

    def save_state(self, name):
        self.saved.append(name)
        return types.SimpleNamespace(result=lambda: types.SimpleNamespace(path=f"tinker://run/{name}"))


class FakeService:
    def __init__(self):
        self.deleted = []

    def create_rest_client(self):
        svc = self

        class Rest:
            def delete_checkpoint_from_tinker_path(self, path):
                svc.deleted.append(path)
                return types.SimpleNamespace(result=lambda: None)

        return Rest()


def test_tinker_saves_on_cadence_keeps_two_and_records_where_to_resume(tmp_path):
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import JobStore
    from opentrain.recipes.backends.tinker_worker import StateSaves, resume_point

    store = JobStore(tmp_path)
    job = store.new("tinker", TrainSpec(base_model="m", data=tmp_path / "d.jsonl"))
    training, service = FakeTraining(), FakeService()
    saves = StateSaves(store, job["job_id"], training, {"checkpoint_every_steps": 2}, service)
    for step in range(1, 8):
        saves.maybe(step)
    assert [n.rsplit("step", 1)[1] for n in training.saved] == ["2", "4", "6"]
    assert service.deleted == [f"tinker://run/{job['job_id']}-step2"]  # storage is billed: older ones go
    rec = store.load(job["job_id"])
    assert rec["resume"] == {"step": 6, "path": f"tinker://run/{job['job_id']}-step6"}
    assert resume_point(store, {"resume_from": job["job_id"]}) == (6, f"tinker://run/{job['job_id']}-step6")
    assert resume_point(store, {}) is None and resume_point(store, {"resume_from": "nope"}) is None
    assert any("saved step 6 · resumable" in line for line in store.logs(job["job_id"]))


def test_a_tinker_rejection_save_records_the_rounds_finished_for_a_resume(tmp_path):
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import JobStore
    from opentrain.recipes.backends.tinker_worker import StateSaves, resume_rounds

    store = JobStore(tmp_path)
    job = store.new("tinker", TrainSpec(base_model="m", data=tmp_path / "d.jsonl"))
    saves = StateSaves(store, job["job_id"], FakeTraining(), {"checkpoint_every_steps": 1}, FakeService())
    saves.maybe(3, rounds=2)
    assert store.load(job["job_id"])["resume"]["rounds"] == 2
    assert resume_rounds(store, {"resume_from": job["job_id"]}) == 2
    assert resume_rounds(store, {"resume_from": "nope"}) == 0


# ---------------------------------------------------------------- relaunching in the same run goes on from the save


def test_a_relaunch_resumes_the_last_unfinished_job_with_the_same_recipe(tmp_path):
    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import JobStore
    from opentrain.recipes.service import RunService, _recipe

    store = JobStore(tmp_path)
    spec = TrainSpec(base_model="m", data=tmp_path / "d.jsonl", method="sft", lora_rank=16)
    job = store.new("modal", spec)
    snap = {"data_sha256": "abc"}
    events = [{"kind": "job", "data": {"job_id": job["job_id"], "backend": "modal", "state": "launched",
                                       "spec": {"base_model": "m", "method": "sft", "lora_rank": "16"},
                                       "data_snapshot": snap, "recipe": _recipe(spec)}}]
    t = RunService.__new__(RunService)
    t.state, t.tf = tmp_path, types.SimpleNamespace(trainer="modal")
    t.run = types.SimpleNamespace(events=lambda: events)
    store.update(job["job_id"], state="failed", resume={"step": 40, "path": "/vol/x"})
    assert t._resume_from(spec, snap) == job["job_id"]
    assert t._resume_from(spec, {"data_sha256": "other"}) is None  # other data: a new run
    store.update(job["job_id"], state="succeeded")
    assert t._resume_from(spec, snap) is None  # a finished run is never resumed
    from dataclasses import replace

    assert t._resume_from(replace(spec, extra={"resume_from": "j9"}), snap) == "j9"  # named explicitly


def test_a_relaunch_with_other_settings_starts_fresh_and_says_the_save_is_there(tmp_path):
    from dataclasses import replace

    from opentrain.kernel.plugs import TrainSpec
    from opentrain.recipes.backends import JobStore
    from opentrain.recipes.service import RunService, _recipe

    store = JobStore(tmp_path)
    spec = TrainSpec(base_model="m", data=tmp_path / "d.jsonl", method="rl", extra={"steps": 100, "seed": 1})
    job = store.new("modal", spec)
    snap = {"data_sha256": "abc"}
    events = [{"kind": "job", "data": {"job_id": job["job_id"], "backend": "modal", "state": "launched",
                                       "data_snapshot": snap, "recipe": _recipe(spec)}}]
    t = RunService.__new__(RunService)
    t.state, t.tf = tmp_path, types.SimpleNamespace(trainer="modal")
    t.run = types.SimpleNamespace(events=lambda: events)
    store.update(job["job_id"], state="cancelled", resume={"step": 40, "path": "/vol/x"})
    jid = job["job_id"]
    for changed, field in ((replace(spec, learning_rate=5e-5), "learning_rate"),
                           (replace(spec, batch_size=4), "batch_size"), (replace(spec, max_tokens=4096), "max_tokens"),
                           (replace(spec, framework="trl"), "framework"),
                           (replace(spec, extra={**spec.extra, "steps": 200}), "steps"),
                           (replace(spec, extra={**spec.extra, "teacher": "big"}), "teacher")):
        resumed, note = t._resume_candidate(changed, snap)
        assert resumed is None and f"changes {field}" in note and f"resume_from={jid}" in note and "step 40" in note
    # how often it saves, or a measured micro-batch hint, are not the recipe: it goes on from the save
    same = replace(spec, extra={**spec.extra, "checkpoint_every_steps": 5, "runtime_hint": {"L40S": 4}})
    assert t._resume_candidate(same, snap) == (jid, None)
    events[0]["data"].pop("recipe")  # a job from before recipes were recorded: not known to match
    resumed, note = t._resume_candidate(spec, snap)
    assert resumed is None and f"resume_from={jid}" in note


def test_a_save_records_when_it_landed_so_quiet_saves_are_noticed():
    """The job record after a save carries its time and the expected interval, which the running-job check
    reads to warn when saves stop landing."""
    import time

    from opentrain.kernel.failures import warnings
    from opentrain.recipes.backends.checkpoints import save_record

    rec = save_record(120, "/vol/adapters/j/checkpoints/checkpoint-120", {"checkpoint_every_minutes": 10})
    assert rec["resume"] == {"step": 120, "path": "/vol/adapters/j/checkpoints/checkpoint-120"}
    assert rec["save_every_s"] == 600 and abs(rec["last_save_at"] - time.time()) < 5
    late = {**rec, "last_save_at": time.time() - 1300}
    assert any(w["kind"] == "saves_stopped" for w in warnings({"state": "running"}, late, time.time()))


def test_a_launch_estimated_past_its_limit_starts_and_says_so(tmp_path, monkeypatch):
    import json

    from opentrain.kernel import trainfile
    from opentrain.kernel.runspace import training_set
    from opentrain.kernel.state import ensure
    from opentrain.recipes.service import RunService, ToolError

    monkeypatch.setenv("OPENTRAIN_FAKE_BACKEND", "1")
    state = ensure(tmp_path)
    srv = RunService(state, "trainer", None, trainfile.parse("trainer  fake\nbase model  Qwen/Qwen3-8B"))
    data, manifest = training_set(state, srv.run.run_id)
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
    manifest.write_text(json.dumps({"tasks": []}))
    monkeypatch.setattr(caps, "fits", lambda trainer, spec: (None, "estimated about 7 h, over 80% of its 6 h limit"))
    out = srv.t_train_launch()
    assert out["job_id"] and "6 h limit" in out["time_limit"]
    monkeypatch.setattr(caps, "fits", lambda trainer, spec: ("cannot finish there", None))
    with pytest.raises(ToolError, match="cannot finish"):
        srv.t_train_launch()
