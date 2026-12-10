"""The evaluator scores the model the chat trains, not the Trainfile's command-line default."""

from __future__ import annotations

import subprocess
from dataclasses import replace

import pytest

from opentrain.kernel.tool import ToolError

TRAINFILE = "trainer  modal\nbase model  Qwen/Qwen3-8B\nmodels  Qwen/Qwen3-8B, Qwen/Qwen3.5-4B\n"


def _chat(tmp_path):
    from opentrain.kernel.project import Project
    from opentrain.kernel.trainfile import for_chat

    (tmp_path / "Trainfile").write_text(TRAINFILE)
    project = Project(tmp_path, state=tmp_path / ".opentrain")
    project.state.mkdir(parents=True, exist_ok=True)
    sid = project.create_session(metadata={"model": {"trainer": "runpod", "base_model": "Qwen/Qwen3.5-4B"}})["id"]
    return project, for_chat(project, sid)


def test_the_evaluator_process_gets_the_chats_model_and_trainer(tmp_path, monkeypatch):
    from opentrain.evals import process
    from opentrain.kernel.tools.train import evaluate_in_process
    from opentrain.kernel.trainfile import for_project

    project, tf = _chat(tmp_path)
    seen: list[list[str]] = []

    def popen(argv, **kw):
        seen.append(argv)
        raise RuntimeError("stop before running")

    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(RuntimeError):
        evaluate_in_process(project.state, "base", None, tf=tf)
    argv = seen[0][seen[0].index("--trainer"):]
    got = process._trainfile(project.state, argv[1], argv[3], argv[5])
    assert (got.trainer, got.base_model) == ("runpod", "Qwen/Qwen3.5-4B")
    assert argv[4] == "--serve-gpu" and got.serve_gpu is None  # by model size: the chat picked no serving GPU
    assert (for_project(tmp_path).trainer, for_project(tmp_path).base_model) == ("modal", "Qwen/Qwen3-8B")
    assert got.budget == tf.budget and got.allowed_models == tf.allowed_models  # the project's rules still hold


def test_the_evaluator_process_refuses_a_model_the_trainfile_does_not_allow(tmp_path):
    from opentrain.kernel.tools.train import evaluate_in_process

    project, tf = _chat(tmp_path)
    with pytest.raises(ToolError, match="not one of the allowed models"):  # a real evaluator process
        evaluate_in_process(project.state, "base", None, tf=replace(tf, base_model="meta-llama/Llama-3.1-8B"))
