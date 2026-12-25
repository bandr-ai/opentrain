"""Failures seen in bench task 07: GPU work run from the shell, warnings nobody heard, leaked keys, attempts
counted as no edits when nothing about them was kept."""

from __future__ import annotations

import types

import pytest

from opentrain.kernel.tools.ops import refused


@pytest.mark.parametrize("cmd", ["modal run train.py", "cd x && modal run -m app::main --gpu L4",
                                 "VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve Qwen/Qwen3.5-4B", "python -m vllm.entrypoints.openai.api_server",
                                 "torchrun --nproc_per_node 2 train.py", "accelerate launch train.py"])
def test_the_shell_sends_long_gpu_work_to_a_tracked_job(cmd):
    assert "job_command" in (refused(cmd) or "")


@pytest.mark.parametrize("cmd", ["modal run --detach train.py", "modal app list", "pip show vllm",
                                 "grep torchrun README.md | head", "modal deploy serve.py"])
def test_the_shell_still_runs_commands_that_return(cmd):
    assert refused(cmd) is None


def test_secrets_never_reach_the_model(monkeypatch):
    from opentrain.kernel.tools.general import hide_secrets

    monkeypatch.setenv("OT_SERVE_KEY", "sk-serve-1234567890abcdef")
    out = hide_secrets('key=sk-serve-1234567890abcdef\n[default]\ntoken_id = "ak-AbCdEf1234567890"\n'
                       'token_secret = "as-ZyXwVu0987654321"\n')
    assert "sk-serve-1234567890abcdef" not in out and "as-ZyXwVu0987654321" not in out
    assert "[OT_SERVE_KEY]" in out


def test_a_warning_wakes_the_chat_once(monkeypatch):
    from opentrain.kernel import jobs as jobs_mod

    told, updates = [], []
    sessions = {"s1": {"id": "s1", "metadata": {}}, "out": {"id": "out", "metadata": {"outside": True}}}
    store = types.SimpleNamespace(get=lambda kind, oid: sessions.get(oid), publish=lambda *a, **k: None,
                                  update=lambda kind, oid, patch: updates.append(patch))
    runner = types.SimpleNamespace(prompt=lambda sid, text, **k: told.append((sid, text)))
    m = jobs_mod.Jobs.__new__(jobs_mod.Jobs)
    m.store, m.project = store, types.SimpleNamespace(services={"runner": runner}, state=None)
    m.append_log = lambda *a, **k: None
    monkeypatch.setattr(jobs_mod, "warnings", lambda j, st, now: [{"kind": "quiet", "text": "no new step for 20 min"}])
    m._warn("j1", {"session_id": "s1", "kind": "train", "title": "sft"}, {}, 0.0)
    m._warn("j1", {"session_id": "s1", "kind": "train", "title": "sft", "warned": ["quiet"]}, {}, 0.0)
    m._warn("j2", {"session_id": "out", "kind": "train", "title": "sft"}, {}, 0.0)
    assert len(told) == 1 and told[0][0] == "s1" and "no new step for 20 min" in told[0][1]


def test_an_attempt_with_no_record_is_not_a_no_edit():
    from opentrain.recipes.data.behavior import changed_files

    box = {"trial": "t", "where": "docker"}
    lost = types.SimpleNamespace(patch="", messages=[], settings=box)
    idle = types.SimpleNamespace(patch="", messages=[{"role": "assistant", "content": "done"}], settings=box)
    assert changed_files(lost) is None and changed_files(idle) is False


def test_a_model_name_no_request_can_reach_is_refused_before_a_job_starts(tmp_path):
    """Agents passed Qwen/Qwen3.5-4B and a modal-volume:// adapter path to eval dataset: the job started and
    failed every row with "unknown provider 'Qwen'"."""
    from opentrain.kernel.complete import CompletionError, check_target

    with pytest.raises(CompletionError, match="modal/Qwen/Qwen3.5-4B"):
        check_target("Qwen/Qwen3.5-4B")
    with pytest.raises(CompletionError, match="its version"):
        check_target("modal-volume://opentrain/adapters/modal-2026")
    with pytest.raises(CompletionError, match="not a model"):
        check_target("base")
    for ok in ("modal/Qwen/Qwen3.5-4B", "fireworks/accounts/fireworks/models/glm-5p3", "anthropic/claude-haiku-4-5",
               "claude-code/haiku", "tinker/Qwen/Qwen3-8B", "scripted/s"):
        check_target(ok)


def test_a_short_look_that_times_out_does_not_mark_a_starting_server_down(monkeypatch):
    """`eval try` waits 2 minutes; a cold start takes longer. Marking the server down then failed the next
    eval at once with "server down" for ten minutes, while the server was coming up fine."""
    from opentrain.kernel import complete as cm

    ep = types.SimpleNamespace(base_url="https://x.modal.run/v1", api_key_env=None, model="base")

    def wait_ready(ep, timeout=None):
        raise RuntimeError("https://x.modal.run/v1 did not come up: The read operation timed out")

    monkeypatch.setattr(cm, "_host", lambda name: types.SimpleNamespace(endpoint=lambda base, gpu=None: ep,
                                                                         wait_ready=wait_ready))
    cm._down.clear()
    msgs = [{"role": "user", "content": "hi"}]
    with pytest.raises(cm.CompletionError, match="still starting") as e:
        cm._hosted("modal", "Qwen/Qwen3.5-4B", msgs, 16, 30, 0.0, None, 120)
    assert not isinstance(e.value, cm.ServerDown) and ep.base_url not in cm._down
    with pytest.raises(cm.ServerDown):  # a job that waited as long as it takes: that server is down
        cm._hosted("modal", "Qwen/Qwen3.5-4B", msgs, 16, 30, 0.0, None, None)
    assert ep.base_url in cm._down
    cm._down.clear()
