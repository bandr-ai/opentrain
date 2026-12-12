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
        failure = attempt(4096)
        failure.passed = False
        return [attempt(1024), failure]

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
        assert [json.loads(s)["advantage"] for s in spec.data.read_text().splitlines()] == [0.5, -0.5]
        return "offline"

    monkeypatch.setattr(ModalBackend, "launch", launch)
    job = practice.t_train_launch()
    assert "one reward-weighted update" in job["estimate"] and job["job_id"] == "offline"


def test_hack_hour_refuses_leakage_and_flat_groups(practice, monkeypatch):
    with pytest.raises(ToolError, match="Only training"):
        practice.t_sample_run(["sealed"], n=2, where="docker", hack_hour=True)
    monkeypatch.setattr(sample, "sample_harbor", lambda *a, **kw: [attempt(512), attempt(1024)])
    with pytest.raises(ToolError, match="No reward variation"):
        practice.t_sample_run(n=2, where="docker", hack_hour=True)
    assert not list(practice.state.rglob("train.jsonl"))


@pytest.mark.parametrize("passed,expected", [(True, [2, 3]), (False, [0, 1])])
def test_adapt_second_round(passed, expected):
    from opentrain.recipes.hack_hour import calibrate, difficulty

    tasks = [Task(str(i), "fix", "/repo", "a", "b", "pytest", meta=meta)
             for i, meta in enumerate([{"knobs": {"error_shown": True}}, {}, {},
                                       {"knobs": {"bugs": 2}}, {"source": "replay", "tier": "easy"},
                                       {"source": "replay", "tier": "hard"}])]
    batches = []

    def collect(batch):
        batches.append([difficulty(t) for t in batch])
        return [Attempt(t.task_id, "base", passed, 1) for t in batch for _ in range(2)]

    rows = calibrate(tasks, collect, None, lambda line: None)
    assert batches == [[1, 2], expected]
    assert len(rows) == 8 and len({r.task_id for r in rows}) == 4


def test_infra_failure_stops_second_round():
    from opentrain.recipes.hack_hour import calibrate, outcomes

    tasks = [Task(str(i), "fix", "/repo", "a", "b", "pytest") for i in range(5)]
    rows = calibrate(tasks, lambda batch: [Attempt(t.task_id, "base", None, 1) for t in batch],
                     None, lambda line: None)
    assert outcomes(rows) == {"0": "incomplete", "1": "incomplete"}


def test_mixed_only(practice, monkeypatch):
    make_task(Store(practice.state), "easy")

    def collect(*args, **kwargs):
        rows = [attempt(512), attempt(512), attempt(256), attempt(4000)]
        rows[0].passed = False
        rows[2].task_id = rows[3].task_id = "easy"
        return rows

    monkeypatch.setattr(sample, "sample_harbor", collect)
    result = practice.t_sample_run(n=2, where="docker", hack_hour=True)["practice"]
    assert result["examples"] == 2
    assert result["outcomes"] == {"train": "mixed", "easy": "all passed"}


def test_same_difficulty_opposite_results_keep_all_four_attempts(practice, monkeypatch):
    make_task(Store(practice.state), "easy")
    batches = []

    def collect(tasks, *args, **kwargs):
        batches.append([t.task_id for t in tasks])
        rows = [attempt(100) for _ in range(4)]
        rows[0].task_id = rows[1].task_id = "easy"
        rows[2].passed = len(batches) == 2
        rows[3].passed = False
        return rows

    monkeypatch.setattr(sample, "sample_harbor", collect)
    result = practice.t_sample_run(n=2, where="docker", hack_hour=True)
    assert batches == [["easy", "train"]] * 2
    assert result["attempts"] == 8 and result["practice"]["examples"] == 4
    assert result["practice"]["outcomes"] == {"easy": "all passed", "train": "mixed"}


def test_session_request_wins_a_tie_and_cancel_skips_next_round():
    from opentrain.recipes.hack_hour import calibrate

    tasks = [Task(name, "fix", "/repo", "a", "b", "pytest", instruction_source=source,
                  meta={"source": "replay", "tier": "easy"})
             for name, source in [("a", "commit"), ("b", "commit"), ("c", "session")]]
    seen = []

    def collect(batch):
        seen.extend(t.task_id for t in batch)
        return [Attempt(t.task_id, "base", True, 1) for t in batch for _ in range(2)]

    with pytest.raises(ToolError, match="cancelled"):
        calibrate(tasks, collect, lambda: bool(seen), lambda line: None)
    assert seen == ["c", "a"]
