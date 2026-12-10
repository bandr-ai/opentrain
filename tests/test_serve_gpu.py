"""`serve gpu`: the Trainfile names the GPU that serves the model; a deployed server moves onto it."""

import json

import pytest

from opentrain.kernel import trainfile
from opentrain.recipes.backends import modal_backend as mb

SMALL = "Qwen/Qwen3.5-4B"


def test_parse_one_name_or_a_fallback_list():
    assert trainfile.parse("serve gpu  L40S").serve_gpus == ["L40S"]
    assert trainfile.parse("serve gpu   l40s or H100").serve_gpus == ["L40S", "H100"]
    assert trainfile.parse("serve gpu  H100, A100-80GB").serve_gpus == ["H100", "A100-80GB"]
    assert trainfile.parse("serve gpu  B200").serve_gpu == "B200"
    assert trainfile.parse("serve  modal").serve_gpus is None  # `serve` alone is another setting


@pytest.mark.parametrize("bad", ["X99", "L40S or RTX9000", "or"])
def test_parse_refuses_a_gpu_it_cannot_price(bad):
    with pytest.raises(trainfile.TrainfileError, match="serve gpu"):
        trainfile.parse(f"serve gpu  {bad}")


def test_set_writes_it_explained_and_removes_it(tmp_path):
    trainfile.set_values(tmp_path, {"serve gpu": "L40S or H100"})
    text = (tmp_path / "Trainfile").read_text()
    assert "serve gpu       L40S or H100" in text and f"# {trainfile.EXPLAIN['serve gpu']}" in text
    assert trainfile.for_project(tmp_path).serve_gpus == ["L40S", "H100"]
    with pytest.raises(trainfile.TrainfileError):
        trainfile.set_value(tmp_path, "serve gpu", "TPU")
    assert trainfile.for_project(tmp_path).serve_gpus == ["L40S", "H100"]  # a refused value writes nothing
    trainfile.set_value(tmp_path, "serve gpu", "")
    assert trainfile.for_project(tmp_path).serve_gpu is None


def test_serve_gpu_default_and_override():
    assert mb.serve_gpu(SMALL) == ["L40S", "A100-80GB", "H100"]
    assert mb.serve_gpu("Qwen/Qwen3-8B") == ["L40S", "A100-80GB", "H100"]
    assert mb.serve_gpu("Qwen/Qwen3-32B") == ["H200", "H100"]
    assert mb.serve_gpu(SMALL, ["L4"]) == ["L4"]
    assert mb.serve_gpu(SMALL, "B200 or H100") == ["B200", "H100"]


@pytest.fixture
def modal_state(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENTRAIN_MODAL_STATE", str(tmp_path / "modal.json"))
    monkeypatch.setenv("OPENTRAIN_AUTH_FILE", str(tmp_path / "auth.json"))
    monkeypatch.delenv(mb.KEY_ENV, raising=False)
    monkeypatch.setattr(mb, "_live", {})
    monkeypatch.setattr(mb, "_gpu_of", {})
    monkeypatch.setattr(mb, "_live_url", lambda base: "unknown")
    deployed: list[tuple[dict, list[str]]] = []
    said: list[str] = []
    monkeypatch.setattr(mb, "deploy", lambda base, adapters=None, gpu=None:
                        deployed.append((dict(adapters or {}), mb.serve_gpu(base, gpu))) or "https://x--y.modal.run")
    from opentrain.kernel import progress

    monkeypatch.setattr(progress, "say", lambda text, *a, **k: said.append(text))
    return tmp_path / "modal.json", deployed, said


def test_endpoint_redeploys_when_the_gpu_changes(modal_state):
    path, deployed, said = modal_state
    mb.endpoint(SMALL, gpu=["L4"])
    mb.endpoint(SMALL, gpu=["L4"])
    mb.endpoint(SMALL)  # no preference: the deployed server keeps its GPU
    assert deployed == [({}, ["L4"])]
    mb.endpoint(SMALL, "job-1", 16)  # a new adapter redeploys on the GPU it is on
    assert deployed[-1] == ({"job-1": 16}, ["L4"])
    mb.endpoint(SMALL, gpu=["L40S"])
    assert deployed[-1] == ({"job-1": 16}, ["L40S"])  # moved, adapters kept
    assert any("from L4 to L40S: it restarts" in s for s in said)
    assert json.loads(path.read_text())[SMALL]["gpu"] == ["L40S"]
    assert mb.serving_gpu(SMALL) == ["L40S"]


def test_a_stopped_server_does_not_move(modal_state):
    path, deployed, _ = modal_state
    mb.endpoint(SMALL, gpu=["L4"])
    mb.serving_stopped(f"opentrain-serve-{mb._slug(SMALL)}", "test")
    with pytest.raises(mb.ServerStopped):
        mb.endpoint(SMALL, gpu=["L40S"])
    assert len(deployed) == 1


def test_project_gpu_reads_the_trainfile(tmp_path):
    from opentrain.serve.serving import project_gpu

    state = tmp_path / ".opentrain"
    state.mkdir()
    assert project_gpu(state, SMALL) == ["L40S", "A100-80GB", "H100"]  # left out: by model size
    trainfile.set_value(tmp_path, "serve gpu", "H100")
    assert project_gpu(state, SMALL) == ["H100"]
    assert project_gpu(None, SMALL) is None


def test_the_agent_sets_it_and_the_server_moves(tmp_path, modal_state):
    import types

    from opentrain.kernel.tools.train import trainer_set

    _, deployed, _ = modal_state
    trainfile.set_values(tmp_path, {"trainer": "modal", "base model": SMALL})
    mb.endpoint(SMALL, gpu=["L4"])
    ctx = types.SimpleNamespace(project=types.SimpleNamespace(directory=tmp_path, state=tmp_path / ".opentrain"))
    out = trainer_set(ctx, serve_gpu="L40S")
    assert "serve gpu L40S" in out.output and "moved from L4" in out.output
    assert deployed[-1] == ({}, ["L40S"])
    out = trainer_set(ctx, serve_gpu="auto")
    assert trainfile.for_project(tmp_path).serve_gpu is None and "by model size" in out.output
