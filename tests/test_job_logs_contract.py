"""Every provider's training job log opens and closes the same way (#32)."""

from __future__ import annotations

import pathlib
import re

import pytest

from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends import JobStore, worker_main

WORKERS = ("modal_backend", "runpod_backend", "colab_backend", "tinker_worker", "fireworks_worker", "local")


@pytest.mark.parametrize("module", WORKERS)
def test_every_provider_runs_through_the_shared_worker(module):
    src = (pathlib.Path(__file__).parents[1] / "src/opentrain/recipes/backends" / f"{module}.py").read_text()
    if module == "local":  # trains in-process: logs through the same JobStore
        assert "store.log(" in src
        return
    assert re.search(r"worker_main\(sys\.argv\[1:\], run\)", src), f"{module} does not use worker_main"


def _job(tmp_path):
    store = JobStore(tmp_path / ".opentrain")
    job = store.new("modal", TrainSpec(base_model="Qwen/x", data=tmp_path / "d.jsonl"))
    return store, job, str(store.path(job["job_id"]))


def test_a_job_that_finishes_logs_started_progress_and_finished(tmp_path):
    store, job, path = _job(tmp_path)

    def run(st, j):
        st.log(j["job_id"], "step 1/2 loss 0.9")
        st.update(j["job_id"], state="succeeded", cost_usd=0.42)

    assert worker_main([path], run) == 0
    lines = store.logs(job["job_id"])
    assert lines[0].endswith("started on modal: sft on Qwen/x") or "started on modal" in lines[0]
    assert any("step 1/2" in ln for ln in lines)
    assert "finished: succeeded" in lines[-1] and "$0.42" in lines[-1]


def test_a_job_that_crashes_logs_why(tmp_path):
    store, job, path = _job(tmp_path)

    def run(st, j):
        raise RuntimeError("out of GPUs")

    with pytest.raises(RuntimeError):
        worker_main([path], run)
    assert "failed: RuntimeError: out of GPUs" in store.logs(job["job_id"])[-1]
    assert store.load(job["job_id"])["state"] == "failed"
