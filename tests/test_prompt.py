"""The train agent's prompt, built from sections in kernel/prompt.py: what every chat gets, what only some do."""

from __future__ import annotations

import types

from opentrain.kernel import prompt


def _project(tmp_path, **files):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return types.SimpleNamespace(directory=tmp_path, state=tmp_path)


def test_every_chat_carries_the_guarantees(tmp_path, monkeypatch):
    """The rules OpenTrain's numbers rest on are in every assembly, and stated more than once where they can
    be broken."""
    monkeypatch.setattr(prompt, "_connected", lambda iid: False)
    for text in (prompt.DEFAULT, prompt.build(_project(tmp_path))):
        for rule in ("TRAINING ON SEALED DATA", "SPENDING BEFORE THE GO-AHEAD", "SHIPPING PAST THE GATE",
                     "REPORTING A NUMBER THAT WAS NOT MEASURED", "never read `.opentrain/heldout/`",
                     "the gate decides", "Do not poll", "not through shell scripts or by reading OpenTrain's source"):
            assert rule in text, rule
        assert text.count("spend nothing") + text.count("Spend nothing") >= 2  # restated where it is broken
        assert text.count("held-out") >= 4


def test_sections_that_do_not_apply_are_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(prompt, "_connected", lambda iid: False)
    monkeypatch.setattr(prompt, "_trainer", lambda project: "tinker")  # the default depends on what is installed
    monkeypatch.setattr("shutil.which", lambda name: None)
    plain = prompt.build(_project(tmp_path))
    assert "# Coding work" not in plain and "load `goal/coding` first" in plain
    assert "COLD START: a first GPU start" not in plain and "modal container stop" not in plain
    assert "claude-code/*" not in plain
    coding = prompt.build(_project(tmp_path / "c", **{"traces/index.jsonl": "{}\n"}))
    assert "# Coding work" in coding  # the project has the person's traces
    assert "# Coding work" in prompt.build(_project(tmp_path / "k"), kind="coding")
    monkeypatch.setattr(prompt, "_connected", lambda iid: iid == "modal")
    gpu = prompt.build(_project(tmp_path / "g"))
    assert "COLD START: a first GPU start" in gpu and "modal container stop" in gpu
    assert len(plain) < len(prompt.DEFAULT)


def test_the_prompt_is_the_same_turn_after_turn(tmp_path):
    p = _project(tmp_path)
    assert prompt.build(p) == prompt.build(p)  # nothing per turn in it: the engine's prompt cache holds


def test_the_train_agent_gets_the_built_prompt_and_a_person_can_replace_it(tmp_path, monkeypatch):
    monkeypatch.setattr("opentrain.kernel.context.environment", lambda _: "test environment")
    from opentrain.kernel.agent import load
    from opentrain.kernel.context import system_prompt

    agents, _ = load(tmp_path)
    assert agents["train"].prompt == prompt.DEFAULT
    project = types.SimpleNamespace(directory=tmp_path, state=tmp_path / ".opentrain")
    assert "# Never" in system_prompt(project, agents["train"])
    own = tmp_path / ".opentrain" / "agents"
    own.mkdir(parents=True)
    (own / "train.md").write_text("---\nsteps: 9\n---\nYou are my own trainer.")
    agents, _ = load(tmp_path)
    text = system_prompt(project, agents["train"])
    assert text.startswith("You are my own trainer.") and "# Never" not in text


def test_the_facts_are_worked_out_once_per_chat(tmp_path, monkeypatch):
    from opentrain.kernel import context

    calls = []
    monkeypatch.setattr(prompt, "facts", lambda project=None, kind=None: calls.append(1) or
                        {"coding": False, "gpu_accounts": False, "modal": False, "claude_code": False})
    sessions = {"s1": {"id": "s1", "metadata": {}}}

    class Store:
        def get(self, kind, oid):
            return sessions.get(oid)

        def update(self, kind, oid, patch):
            sessions[oid]["metadata"].update(patch["metadata"])

    project = types.SimpleNamespace(store=Store(), directory=str(tmp_path))
    monkeypatch.setattr(context, "chat_kind", lambda *_: None)
    first = context.chat_facts(project, "s1")
    (tmp_path / "tasks").mkdir()  # a folder that appears mid-chat changes nothing
    assert context.chat_facts(project, "s1") == first and len(calls) == 1


def test_rules_for_the_agents_own_code_and_the_turn_state():
    text = prompt.DEFAULT
    for rule in ("STALE LIBRARY KNOWLEDGE", "LOST WEIGHTS", "FLASH-ATTENTION FROM SOURCE", "NO PLACEHOLDERS",
                 "`[Now: ...]`", "holds $2.00, expected about $0.80", "check it against the real inputs"):
        assert rule in text, rule
