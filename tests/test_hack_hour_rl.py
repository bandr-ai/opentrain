"""Exercise the chat's actual sampling, draft and budgeted launch path without a GPU."""
import json
from types import SimpleNamespace

import pytest

from opentrain.app.commands.top import hack_trainfile
from opentrain.data.tasks import Controls, HeldoutStore, Store, Task, task_toml, write_controls
from opentrain.evals import sample
from opentrain.kernel.plugs import Attempt
from opentrain.kernel.trainfile import parse
from opentrain.recipes.backends.modal_backend import ModalBackend
from opentrain.recipes.service import RunService, ToolError


def make_task(store, name):
    folder = store.folder(name)
    folder.mkdir()
    t = Task(name, name, "/example", "a", "b", "pytest")
    (folder / "task.toml").write_text(task_toml(t))
    (folder / "instruction.md").write_text(name)
    write_controls(folder, Controls(reference=True, noop=False))


@pytest.fixture
def practice(tmp_path, monkeypatch):
    service = RunService(tmp_path, "trainer", None, parse(hack_trainfile("modal")))
    make_task(Store(tmp_path), "train")
    make_task(HeldoutStore(tmp_path), "sealed")
    monkeypatch.setattr(service, "_base_runner", lambda: SimpleNamespace(endpoint=SimpleNamespace(base_url="local")))
    monkeypatch.setattr(ModalBackend, "available", lambda self: (True, "ready"))
    return service


def attempt(tokens):
    return Attempt(task_id="train", model="base", passed=True, seconds=1, tokens_in=10, tokens_out=tokens,
                   messages=[{"role": "user", "content": "fix"}, {"role": "assistant", "content": "done"}])


def test_hack_hour_prepares_one_native_update_and_rejects_reuse(practice, monkeypatch):
    def sample_pair(tasks, endpoint, n, state, **kwargs):
        assert [t.task_id for t in tasks] == ["train"]
        assert n == 2 and kwargs["where"] == "docker"
        return [attempt(1024), attempt(4096)]

    monkeypatch.setattr(sample, "sample_harbor", sample_pair)
    result = practice.t_sample_run(n=2, where="docker", hack_hour=True)
    assert result["practice"]["examples"] == 2
    with pytest.raises(ToolError, match="already has training data"):
        practice.t_sample_run(n=2, where="docker", hack_hour=True)

    with pytest.raises(ToolError, match="weighted RL draft"):
        practice.t_data_build()

    def launch(self, spec):
        assert spec.extra == {"own_loop": True, "gpu": "H100"}
        assert (spec.epochs, spec.lora_rank, spec.learning_rate, spec.max_tokens) == (1, 32, 3e-5, 16384)
        assert [json.loads(s)["advantage"] for s in spec.data.read_text().splitlines()] == [0.0375, -0.0375]
        return "offline"

    monkeypatch.setattr(ModalBackend, "launch", launch)
    job = practice.t_train_launch()
    assert "one reward-weighted update" in job["estimate"] and job["job_id"] == "offline"


def test_hack_hour_refuses_leakage_and_flat_groups(practice, monkeypatch):
    with pytest.raises(ToolError, match="Only training"):
        practice.t_sample_run(["sealed"], n=2, where="docker", hack_hour=True)
    monkeypatch.setattr(sample, "sample_harbor", lambda *a, **kw: [attempt(512), attempt(512)])
    with pytest.raises(ToolError, match="No reward variation"):
        practice.t_sample_run(n=2, where="docker", hack_hour=True)
    assert not list(practice.state.rglob("train.jsonl"))
