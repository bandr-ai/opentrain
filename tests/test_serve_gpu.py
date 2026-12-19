"""`serve gpu`: the Trainfile names the GPU that serves the model; a deployed server moves onto it."""

import json

import pytest

from opentrain.kernel import trainfile
from opentrain.kernel.tool import ToolError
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
    small = mb.serve_gpu(SMALL)  # every GPU that holds it, fastest first: the cheap ones included
    assert small[0] == "B200" and small[-1] == "L4"
    assert not {"L4", "A10"} & set(mb.serve_gpu("Qwen/Qwen3-8B"))  # 24 GB GPUs do not hold its weights and cache
    assert mb.serve_gpu("Qwen/Qwen3-32B") == ["B200", "H200"]  # 64 GB of weights and its KV cache pass 80 GB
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
    mb.endpoint(SMALL, "job-1", 16)  # a new adapter loads at runtime: no redeploy
    assert deployed == [({}, ["L4"])]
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
    assert project_gpu(state, SMALL) is None  # left out: no preference, a deployed server keeps the GPU a chat chose
    trainfile.set_value(tmp_path, "serve gpu", "H100")
    assert project_gpu(state, SMALL) == ["H100"]
    assert project_gpu(None, SMALL) is None


def test_a_chat_picks_its_gpus_and_the_server_moves(tmp_path, modal_state):
    """C: the serving and training GPUs are the chat's pick, like its model; the Trainfile's lines are defaults."""
    import types

    from opentrain.kernel.project import Project
    from opentrain.kernel.tools.train import _with_train_gpu, trainer_set

    _, deployed, _ = modal_state
    (tmp_path / "Trainfile").write_text(f"trainer  modal\nbase model  {SMALL}\nserve gpu  L4\n")
    project = Project(tmp_path, state=tmp_path / ".opentrain")
    project.state.mkdir(parents=True, exist_ok=True)
    sid = project.create_session(metadata={"model": {"trainer": "modal", "base_model": SMALL}})["id"]
    other = project.create_session(metadata={"model": {"trainer": "modal", "base_model": SMALL}})["id"]
    ctx = types.SimpleNamespace(project=project, session_id=sid)
    mb.endpoint(SMALL, gpu=["L4"])
    out = trainer_set(ctx, serve_gpu="L40S", train_gpu="H100")
    assert "moved from L4" in out.output and deployed[-1] == ({}, ["L40S"])
    assert trainfile.for_chat(project, sid).serve_gpus == ["L40S"]
    assert _with_train_gpu(ctx, None, None) == {"gpu": ["H100"]}
    assert trainfile.for_chat(project, other).serve_gpus == ["L4"]  # another chat keeps the default
    assert "serve gpu  L4" in (tmp_path / "Trainfile").read_text()  # the person's file is never rewritten
    trainer_set(ctx, serve_gpu="auto")
    assert trainfile.for_chat(project, sid).serve_gpu is None  # by model size, over the default
    with pytest.raises(ToolError, match="serve gpu"):
        trainer_set(ctx, serve_gpu="A100")

def test_an_evals_readiness_wait_starts_the_server_on_the_gpu_its_rows_ask_for(tmp_path, modal_state):
    """``prepare`` waits once before an eval's rows; it must deploy on the Trainfile's ``serve gpu``, as the rows
    do, or the first row moves the server it just started (a redeploy and a second cold start)."""
    from opentrain.kernel import complete

    _, deployed, _ = modal_state
    (tmp_path / "Trainfile").write_text(f"trainer  modal\nbase model  {SMALL}\nserve gpu  L4\n")
    state = tmp_path / ".opentrain"
    state.mkdir()
    complete._hosted_endpoint(f"modal/{SMALL}", state)
    assert deployed == [({}, ["L4"])]


def test_a_whole_model_from_the_hub_serves_on_the_projects_gpu(modal_state):
    """A version registered as ``hf://<id>`` on Modal is served as a base model, on the GPU its eval asks for."""
    from opentrain.evals.registry import Version
    from opentrain.serve.serving import endpoint_for

    _, deployed, _ = modal_state
    v = Version("v1", None, "acme/coder-4b", "modal", "hf://acme/coder-4b", {}, {}, "", "")
    endpoint_for(v, ["L4"])
    assert deployed == [({}, ["L4"])]


def test_an_approved_eval_deploys_a_new_server_after_a_stop(modal_state):
    """A stopped server is never brought back by a background request, but an approved eval step may deploy a
    new one: `allow_redeploy` forgets the stop, says so, and the next endpoint deploys afresh."""
    _, deployed, _ = modal_state
    mb.endpoint(SMALL, gpu=["L4"])
    mb.serving_stopped(f"opentrain-serve-{mb._slug(SMALL)}", "stopped with `opentrain gpus --stop`")
    with pytest.raises(mb.ServerStopped):
        mb.endpoint(SMALL, gpu=["L4"])
    why = mb.allow_redeploy(SMALL)
    assert why and why.startswith(f"deploying a fresh {SMALL} server for this eval") and "min ago" in why
    mb.endpoint(SMALL, gpu=["L4"])
    assert len(deployed) == 2
    assert mb.allow_redeploy(SMALL) is None  # a live server is left alone

