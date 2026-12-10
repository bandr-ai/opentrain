"""Limits that used to be constants are settings now: read at each use from the environment, the project's
opentrain.json, then the global one, so the agent or the person changes them between jobs without a restart."""

from __future__ import annotations

import json

import pytest

from opentrain.kernel import settings
from opentrain.recipes.backends import modal_backend as mb


@pytest.fixture
def homes(tmp_path, monkeypatch):
    glob, proj = tmp_path / "global", tmp_path / "project"
    glob.mkdir()
    proj.mkdir()
    monkeypatch.setattr("opentrain.kernel.config.global_dir", lambda: glob)
    monkeypatch.setenv("OPENTRAIN_PROJECT_ROOT", str(proj))
    for k in settings.KNOWN:
        monkeypatch.delenv(f"OPENTRAIN_{k.upper()}", raising=False)
    return glob, proj


def test_environment_then_project_then_global_then_default(homes, monkeypatch):
    glob, proj = homes
    assert settings.where("eval_workers") == (6, "default")
    (glob / "opentrain.json").write_text(json.dumps({"eval_workers": 8}))
    assert settings.get("eval_workers") == 8
    (proj / "opentrain.json").write_text(json.dumps({"eval_workers": 10}))
    assert settings.where("eval_workers") == (10, str(proj / "opentrain.json"))
    monkeypatch.setenv("OPENTRAIN_EVAL_WORKERS", "3")
    assert settings.where("eval_workers") == (3, "OPENTRAIN_EVAL_WORKERS")


def test_a_bad_value_falls_through_instead_of_breaking_the_job(homes):
    glob, proj = homes
    (proj / "opentrain.json").write_text(json.dumps({"eval_workers": "lots"}))
    (glob / "opentrain.json").write_text(json.dumps({"eval_workers": 4}))
    assert settings.get("eval_workers") == 4


def test_the_time_each_attempt_gets_is_set_in_the_runs_copy_only(homes, tmp_path):
    from opentrain.evals import harbor

    glob, _ = homes
    task = tmp_path / "copy"
    task.mkdir()
    original = "[verifier]\ntimeout_sec = 900.0\n\n[agent]\ntimeout_sec = 900.0\n"
    (task / "task.toml").write_text(original)
    harbor._set_agent_seconds(task)
    assert (task / "task.toml").read_text() == original  # not set: the task's own
    (glob / "opentrain.json").write_text(json.dumps({"eval_agent_seconds": 1800}))
    harbor._set_agent_seconds(task)
    assert harbor.phase_seconds(task, "agent") == 1800.0 and harbor.phase_seconds(task, "verifier") == 900.0


def test_server_flags_come_from_settings_and_a_change_replaces_the_server(homes, tmp_path, monkeypatch):
    glob, _ = homes
    monkeypatch.setenv("OPENTRAIN_MODAL_STATE", str(tmp_path / "modal.json"))
    monkeypatch.setenv("OPENTRAIN_AUTH_FILE", str(tmp_path / "auth.json"))
    monkeypatch.setattr(mb, "_live", {})
    monkeypatch.setattr(mb, "_gpu_of", {})
    monkeypatch.setattr(mb, "_live_url", lambda base: "unknown")
    deployed: list[list[str]] = []
    monkeypatch.setattr(mb, "deploy", lambda base, adapters=None, gpu=None:
                        deployed.append(mb.modal_serve_command(base)) or "https://x--y.modal.run")
    retired: list[str] = []
    monkeypatch.setattr(mb, "_retire_containers", lambda base, say, graceful=True: retired.append(base) or 1)
    base = "Qwen/Qwen3.5-9B"
    mb.endpoint(base)
    mb.endpoint(base, "job-v1", 32)
    assert len(deployed) == 1 and retired == []  # same settings, new adapter: nothing redeploys
    (glob / "opentrain.json").write_text(json.dumps({"serve_extra_args": ["--gpu-memory-utilization", "0.85"],
                                                     "serve_max_model_len": 65536}))
    mb.endpoint(base, "job-v1", 32)
    cmd = deployed[-1]
    assert len(deployed) == 2 and retired == [base]  # rebuilt from the new settings, old containers stopped
    assert cmd[-2:] == ["--gpu-memory-utilization", "0.85"] and cmd[cmd.index("--max-model-len") + 1] == "65536"


def test_the_server_versions_follow_the_settings(homes):
    from opentrain.recipes.models import SERVE_VLLM

    glob, _ = homes
    assert mb.serve_versions() == (SERVE_VLLM, None)
    (glob / "opentrain.json").write_text(json.dumps({"serve_vllm": "0.35.0", "serve_transformers": "5.24.0"}))
    assert mb.serve_versions() == ("0.35.0", "5.24.0")
