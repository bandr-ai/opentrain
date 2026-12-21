"""Local training on Apple silicon through Unsloth's MLX trainers: what this machine offers, where a job goes, and
rejection sampling's keep-grade-train loop (MLX itself faked)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import JobStore
from opentrain.recipes.backends import unsloth_mlx as um
from opentrain.recipes.frameworks import own


def test_this_machine_offers_every_method_wherever_it_is():
    assert set(own.capabilities("local").methods) == {"sft", "rejection", "opd", "rl"}


def test_rl_on_a_gpu_that_is_not_a_mac_runs_the_shared_loop_in_the_local_worker(tmp_path, monkeypatch):
    from opentrain.recipes.backends import local

    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    monkeypatch.setattr(local, "check", lambda *a: None)
    monkeypatch.setattr(local.LocalBackend, "available", lambda self: (True, "ok"))
    monkeypatch.setattr(local, "gpu_kind", lambda dev=None: "nvidia")
    monkeypatch.setattr(local, "unsloth_here", lambda spec=None, dev=None: (True, "Unsloth on this nvidia GPU"))
    seen = {}
    monkeypatch.setattr(JobStore, "spawn", lambda self, module, jid, python=None, env=None:
                        seen.update(module=module, python=python) or 1)
    local.LocalBackend(tmp_path).launch(TrainSpec(base_model="m", data=data, method="rl"))
    assert seen == {"module": "opentrain.recipes.backends.local", "python": None}


def test_the_local_worker_hands_sampling_methods_to_gpu_train_with_a_sandboxed_grader(tmp_path, monkeypatch):
    from opentrain.recipes.backends import gpu_train, local

    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"messages": [{"role": "user", "content": "1+1"},
                                             {"role": "assistant", "content": "2"}]}) + "\n")
    store = JobStore(tmp_path)
    spec = TrainSpec(base_model="m", data=data, method="rejection", extra={"grader": {"type": "exact"}})
    job = store.new("local", spec, output_dir=str(tmp_path / "out"))
    seen = {}
    monkeypatch.setattr(gpu_train, "grader_fn", lambda g, inprocess=True: seen.update(inprocess=inprocess) or "G")

    def fake_run(sd, rows, out, emit, grade, should_stop=None, **kw):
        seen.update(method=sd["method"], rows=rows, grade=grade)
        emit({"event": "step", "step": 1, "total": 2, "loss": 0.5, "reward": 0.25})
        return {"method": "rejection", "steps": 1}

    monkeypatch.setattr(gpu_train, "run", fake_run)
    local.run(store, store.load(job["job_id"]))
    end = store.load(job["job_id"])
    assert seen["inprocess"] is False and seen["grade"] == "G" and seen["method"] == "rejection"
    assert seen["rows"] and end["state"] == "succeeded" and end["reward"] == 0.25
    assert end["checkpoint"] == str(tmp_path / "out" / "adapter")


def test_a_mac_job_starts_the_mlx_worker_in_its_own_environment(tmp_path, monkeypatch):
    from opentrain.recipes.backends import local

    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    monkeypatch.setattr(local, "check", lambda *a: None)
    monkeypatch.setattr(local.LocalBackend, "available", lambda self: (True, "ok"))
    monkeypatch.setattr(local, "gpu_kind", lambda dev=None: "apple")
    monkeypatch.setattr(local, "unsloth_here", lambda spec=None, dev=None: (True, "Unsloth on Apple silicon"))
    monkeypatch.setattr(um, "launcher", lambda: (["uv", "run", "python"], {"PYTHONPATH": "/x"}))
    seen = {}
    monkeypatch.setattr(JobStore, "spawn", lambda self, module, jid, python=None, env=None:
                        seen.update(module=module, python=python, env=env) or 1)
    local.LocalBackend(tmp_path).launch(TrainSpec(base_model="m", data=data, method="rejection"))
    assert seen == {"module": "opentrain.recipes.backends.unsloth_mlx", "python": ["uv", "run", "python"],
                    "env": {"PYTHONPATH": "/x"}}


class _Tok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return "|".join(m["content"] for m in msgs) + "|>"


class _Trainer:
    runs: list = []

    def __init__(self, rows):
        self.rows = rows
        _Trainer.runs.append(rows)

    def add_step_callback(self, cb):
        self.cb = cb

    def train(self):
        self.cb(1, 1, 0.5, 1e-4, 100.0, 1.0, 1.0, 10)


def test_rejection_keeps_distinct_passing_finished_answers_and_trains_on_them(tmp_path, monkeypatch):
    rows = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
            for q, a in (("2+2", "4"), ("3+3", "6"))]
    data = tmp_path / "d.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    store = JobStore(tmp_path)
    spec = TrainSpec(base_model="m", data=data, method="rejection", batch_size=2,
                     extra={"rounds": 1, "samples": 4, "keep": 2, "grader": {"type": "exact"}})
    job = store.new("local", spec)
    um._loose_modules()
    # per prompt: a right answer twice (kept once), a wrong one, a right one cut off at the budget (scored 0)
    answers = {"2+2|>": [("4", False), ("4", False), ("5", False), ("4", True)],
               "3+3|>": [("7", False), ("7", False), ("7", False), ("7", False)]}
    monkeypatch.setattr(um, "_sample", lambda model, tok, prompts, k, t, m, seed: [answers[p] for p in prompts])
    _Trainer.runs = []
    monkeypatch.setattr(um, "_sft_trainer", lambda model, tok, rows, *a, **kw: _Trainer(rows))
    out = um._rejection(store, job["job_id"], spec, None, _Tok(), tmp_path / "out")
    assert out["rounds"][0]["prompts_solved"] == 1 and out["rounds"][0]["kept"] == 1
    assert out["rounds"][0]["cut_off"] == 0.125  # 1 of 8 samples
    assert _Trainer.runs == [[{"messages": [{"role": "user", "content": "2+2"},
                                            {"role": "assistant", "content": "4"}]}]]
    assert store.load(job["job_id"])["metrics"]["prompts_solved"] == 1


def test_rejection_with_nothing_correct_says_train_sft_first(tmp_path, monkeypatch):
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps({"messages": [{"role": "user", "content": "q"},
                                             {"role": "assistant", "content": "a"}]}) + "\n")
    store = JobStore(tmp_path)
    spec = TrainSpec(base_model="m", data=data, method="rejection",
                     extra={"rounds": 2, "samples": 2, "grader": {"type": "exact"}})
    job = store.new("local", spec)
    um._loose_modules()
    monkeypatch.setattr(um, "_sample", lambda *a: [[("no", False), ("no", False)]])
    with pytest.raises(RuntimeError, match="train with sft first"):
        um._rejection(store, job["job_id"], spec, None, _Tok(), tmp_path / "out")


def test_a_judge_grader_cannot_score_samples_on_this_machine():
    um._loose_modules()
    with pytest.raises(ValueError, match="cannot score samples on this machine"):
        um._score({"method": "rl", "extra": {"grader": {"type": "judge"}}})


def test_the_worker_holds_its_model_folder_to_the_opentrain_package(monkeypatch, tmp_path):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: "/bin/uv")
    monkeypatch.setattr(um.tempfile, "gettempdir", lambda: str(tmp_path))
    prefix, env = um.launcher()
    assert prefix[:2] == ["/bin/uv", "run"] and prefix[-1] == "python"
    assert any(um.ZOO in a for a in prefix)
    root = Path(env["PYTHONPATH"])
    assert [p.name for p in root.iterdir()] == ["opentrain"]
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="needs uv"):
        um.launcher()


def test_the_job_names_the_loop_that_trains_it(tmp_path, monkeypatch):
    from opentrain.recipes.backends import local

    data = tmp_path / "d.jsonl"
    data.write_text("{}\n")
    monkeypatch.setattr(local, "check", lambda *a: None)
    monkeypatch.setattr(local.LocalBackend, "available", lambda self: (True, "ok"))
    monkeypatch.setattr(JobStore, "spawn", lambda self, *a, **kw: 1)
    monkeypatch.setattr(um, "launcher", lambda: (["uv"], {}))
    b = local.LocalBackend(tmp_path)
    for kind, method, want in (("nvidia", "sft", "unsloth"), ("nvidia", "rl", "own"), ("apple", "rl", "unsloth"),
                               ("apple", "opd", "own"), ("apple", "sft", "unsloth")):
        monkeypatch.setattr(local, "gpu_kind", lambda dev=None, kind=kind: kind)
        monkeypatch.setattr(local, "unsloth_here", lambda spec=None, dev=None: (True, "Unsloth here"))
        jid = b.launch(TrainSpec(base_model="m", data=data, method=method))
        assert b.store.load(jid)["framework"] == want, (kind, method)
