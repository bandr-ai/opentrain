"""A version records the model its job actually trained, a smoke run is no version, and no model nobody chose
(once a built-in Qwen/Qwen3-8B) stands in for a missing base model."""

from __future__ import annotations

import pytest

from opentrain.evals.registry import Registry
from opentrain.kernel import trainfile
from opentrain.recipes.backends import JobStatus
from opentrain.recipes.service import RunService, ToolError


def _project(tmp_path, text: str = "goal  x\n"):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "Trainfile").write_text(text)
    state = proj / ".opentrain"
    state.mkdir()
    return state


def _finished(monkeypatch, state, launch: dict) -> dict:
    """A job launched in a chat, then read by the job poller, which builds its RunService without the chat."""
    chat = RunService(state, "trainer", None, trainfile.parse("trainer  modal\nbase model  Qwen/Qwen3.5-2B"))
    chat.run.add("job", job_id="j1", backend="modal", state="launched", reservation="r", **launch)

    class B:
        def status(self, jid):
            return JobStatus(job_id=jid, state="succeeded", progress=1.0, cost_usd=0.4, checkpoint="modal://ck")

    monkeypatch.setattr("opentrain.recipes.backends.get_backend", lambda name, st: B())
    poller = RunService(state, "trainer", chat.run.run_id)
    monkeypatch.setattr(poller.ledger, "settle", lambda rid, usd: None)
    return poller.t_train_status("j1")


def test_a_finished_job_is_registered_as_the_model_its_launch_trained(tmp_path, monkeypatch):
    state = _project(tmp_path, "goal  x\nbase model  Qwen/Qwen3-1.7B\n")  # the project's line is not what trained
    out = _finished(monkeypatch, state, {"spec": {"base_model": "Qwen/Qwen3.5-2B", "lora_rank": "16",
                                                  "name": "opentrain-r1"}})
    v = Registry(state).get(out["version"])
    assert (v.base_model, v.serving["lora_rank"]) == ("Qwen/Qwen3.5-2B", 16)


@pytest.mark.parametrize("launch", [
    {"smoke": True, "spec": {"base_model": "Qwen/Qwen3.5-2B", "name": "opentrain-r1-smoke"}},
    {"spec": {"base_model": "Qwen/Qwen3.5-2B", "name": "opentrain-r1-smoke"}},  # launched before the flag was kept
])
def test_a_smoke_run_is_not_a_version(tmp_path, monkeypatch, launch):
    state = _project(tmp_path)
    out = _finished(monkeypatch, state, launch)
    assert "version" not in out and Registry(state).versions() == []


def test_no_base_model_is_assumed(tmp_path):
    state = _project(tmp_path, "goal  x\nmodels  Qwen/Qwen3-1.7B, Qwen/Qwen3.5-4B\n")
    tf = trainfile.for_project(state.parent)
    assert tf.base_model is None  # not Qwen3-8B, and not the first allowed model either
    with pytest.raises(ToolError, match="No base model is chosen"):
        RunService(state, "trainer", None, tf)._base_runner()


def test_the_base_score_is_the_base_the_versions_were_trained_from(tmp_path):
    from opentrain.evals.scores import full_name

    state = _project(tmp_path)
    assert full_name(state, "base") == "base"  # nothing names a model: no made-up one
    Registry(state).add(run_id=None, base_model="Qwen/Qwen3-1.7B", backend="modal", checkpoint="modal://a")
    assert full_name(state, "base") == "base:Qwen/Qwen3-1.7B"


def test_the_evaluator_scores_a_version_beside_its_own_base_when_the_chat_named_none(tmp_path, monkeypatch):
    import subprocess

    from opentrain.evals import process
    from opentrain.kernel.tools.train import evaluate_in_process

    state = _project(tmp_path)
    v = Registry(state).add(run_id=None, base_model="Qwen/Qwen3-1.7B", backend="modal", checkpoint="modal://a")
    seen: list[list[str]] = []

    def popen(argv, **kw):
        seen.append(argv)
        raise RuntimeError("stop before running")

    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(RuntimeError):
        evaluate_in_process(state, v.version, None, tf=trainfile.for_project(state.parent))
    assert "--base-model" not in seen[0] and None not in seen[0]
    assert process._trainfile(state, None, None, None, v.version).base_model == "Qwen/Qwen3-1.7B"
    assert process._trainfile(state, None, None, None, "base").base_model is None


def test_outside_a_chat_a_paid_step_asks_for_a_base_model(tmp_path):
    from opentrain.kernel.tools.train import need_model

    state = _project(tmp_path)

    class Ctx:  # the command line: no chat, and no `base model` line
        project = type("P", (), {"directory": state.parent, "state": state})()
        session_id = None

    with pytest.raises(Exception, match="no base model is chosen"):
        need_model(Ctx())
