"""A plan's needs: inferred from each step or named by the agent, checked by what owns them, never installed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from opentrain.kernel import plan, readiness
from opentrain.kernel.store import Store


@pytest.fixture
def checks(monkeypatch):
    """Stand-ins for the machine: Docker installed but closed, uv there, the trainer missing its key."""
    monkeypatch.setattr("opentrain.evals.harbor.docker_problem", lambda: "Docker is installed but not running")
    monkeypatch.setattr(readiness.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(readiness, "_trainer", lambda name, state: readiness._need(
        name, "you" if readiness.YOU.search("set TINKER_API_KEY (create a key)") else "later", "set TINKER_API_KEY (create a key)"))
    monkeypatch.setattr(readiness, "_room", lambda: readiness._need("room", "ready", "4 containers at a time", containers=4))


def _project(tmp_path, trainer="tinker"):
    (tmp_path / "Trainfile").write_text(f"trainer     {trainer}\nbase model  Qwen/Qwen3-8B\n")
    store = Store(tmp_path / ".opentrain")
    store.create("session", {"id": "ses_a", "title": "a"})
    return SimpleNamespace(directory=tmp_path, state=tmp_path / ".opentrain", store=store,
                           session=lambda sid: store.get("session", sid))


def test_needs_come_from_the_step_not_a_fixed_list(tmp_path, checks):
    r = readiness.assess(_project(tmp_path), [{"id": "s1", "kind": "train"}, {"id": "s2", "kind": "command"}])
    names = {s["step"]: [n["name"] for n in s["needs"]] for s in r["steps"]}
    assert names == {"s1": ["tinker"], "s2": []}  # nothing about Docker or uv for a train step


def test_a_named_need_is_checked_by_what_owns_it(tmp_path, checks):
    r = readiness.assess(_project(tmp_path), [{"id": "s1", "kind": "command", "needs": ["docker", "a GPU box over ssh"]}])
    docker, ssh = r["steps"][0]["needs"]
    assert (docker["state"], docker["fix"]) == ("later", "start Docker Desktop")  # the agent starts it, the person is not asked
    assert ssh["state"] == "unknown"
    assert [n["name"] for n in r["set_up_later"]] == ["docker"] and r["unknown"][0]["name"] == "a GPU box over ssh"


def test_a_missing_key_is_the_persons(tmp_path, checks):
    r = readiness.assess(_project(tmp_path), [{"id": "s1", "kind": "train"}])
    assert [n["name"] for n in r["needs_you"]] == ["tinker"]


def test_each_need_is_checked_once(tmp_path, monkeypatch, checks):
    calls = []
    monkeypatch.setattr("opentrain.evals.harbor.docker_problem", lambda: calls.append(1))
    readiness.assess(_project(tmp_path), [{"id": f"s{i}", "kind": "command", "needs": ["docker"]} for i in range(3)])
    assert len(calls) == 1


def test_the_plan_carries_its_needs_and_says_what_to_do_after_approval(tmp_path, checks):
    p = _project(tmp_path)
    shown = plan.set_plan(p, "ses_a", "own-model", [{"kind": "eval", "label": "Score", "needs": ["docker"]},
                                                     {"kind": "train", "label": "SFT"}])
    r = shown["readiness"]
    assert {n["name"] for n in r["set_up_later"]} == {"docker"} and {n["name"] for n in r["needs_you"]} == {"tinker"}
    assert r["todo"] == ["nothing to do until the person approves; the plan card shows these needs"]
    after = plan.approve(p, "ses_a")["readiness"]
    assert after["todo"][0].startswith("set these up yourself") and "start Docker Desktop" in after["todo"][0]
    assert after["todo"][1].startswith("ask the person for these")


def test_needs_must_be_a_short_list(tmp_path, checks):
    with pytest.raises(plan.PlanError, match="needs is a list"):
        plan.set_plan(_project(tmp_path), "ses_a", "r", [{"kind": "train", "needs": "docker"}])


def test_who_fixes_a_trainer_comes_from_its_own_reason():
    assert readiness.YOU.search("set TINKER_API_KEY (create a key at https://tinker.thinkingmachines.ai/)")
    assert not readiness.YOU.search("the tinker SDK is not installed: pip install 'opentrain-cli[tinker]'")


def test_the_trainer_checked_is_the_one_the_chat_picked(tmp_path, checks):
    p = _project(tmp_path)
    (tmp_path / "Trainfile").unlink()  # a new folder: nothing but the chat says where it trains
    p.store.update("session", "ses_a", {"metadata": {"model": {"trainer": "local"}}})
    for shown in (plan.set_plan(p, "ses_a", "own-model", [{"kind": "train", "label": "SFT"}]), plan.approve(p, "ses_a")):
        assert [n["name"] for n in shown["readiness"]["steps"][0]["needs"]] == ["local"]
