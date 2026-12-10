"""The person picks the training GPU: ``train gpu`` in the Trainfile or ``gpu`` on job_start, honoured exactly."""

import pytest

from opentrain.kernel import trainfile
from opentrain.kernel.plugs import TrainSpec
from opentrain.recipes.backends.modal_backend import job_gpus


def test_train_gpu_is_read_from_the_trainfile():
    assert trainfile.parse("train gpu  H100").train_gpus == ["H100"]
    assert trainfile.parse("train gpu  h100 or H200").train_gpus == ["H100", "H200"]
    assert trainfile.parse("goal  fix").train_gpus is None


def test_an_unknown_train_gpu_is_refused():
    with pytest.raises(trainfile.TrainfileError):
        trainfile.parse("train gpu  H900")


@pytest.mark.parametrize("gpu, want", [("H100", ["H100"]), ("l40s or H100", ["L40S", "H100"]),
                                       (["H100"], ["H100"])])
def test_a_named_gpu_is_the_job_gpu(tmp_path, gpu, want):
    spec = TrainSpec(base_model="Qwen/Qwen3.5-4B", data=tmp_path / "d.jsonl", extra={"gpu": gpu})
    assert job_gpus(spec) == want


def test_a_named_h100_is_pinned_on_modal():
    from pathlib import Path

    src = (Path(__file__).parents[1] / "src/opentrain/recipes/backends/modal_backend.py").read_text()
    assert 'g + "!" if g == "H100" and spec.extra.get("gpu")' in src
