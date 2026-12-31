import pytest

from opentrain.kernel.agent import AgentError, Agents, parse_markdown, rules_from


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


class P:
    def __init__(self, d):
        self.directory = d


def test_builtins_load_with_their_rules(tmp_path):
    a = Agents(P(tmp_path))
    assert [x.name for x in a.list() if x.primary and not x.hidden] == ["train"]
    assert [x.name for x in a.subagents()] == ["data", "recipe", "framework", "check", "explore", "general", "lead", "researcher"]
    assert a.find("evaluator") is None  # the evaluator is a process (core/evaluate.py), not an agent
    train = a.get(None)
    assert train.name == "train" and "status" in train.prompt
    # no rules that name nothing: held-out data lives in the state folder, sealed by the tools and the sandbox
    for agent in (train, a.find("data")):
        assert not [r for r in agent.permissions if "heldout" in r["action"] + r["resource"]
                    or r["action"] == "traces.read"]
    assert a.find("plan") is None  # one agent; no modes
    assert a.find("recipe").permissions[0] == {"action": "*", "resource": "*", "effect": "deny"}
    assert a.problems == []


def test_front_matter_parsing():
    meta, body = parse_markdown('---\ndescription: "a: b"\nsteps: 7\nhidden: true\npermissions:\n  "edit src/**": deny\n  shell: ask\n---\nHello\n')
    assert meta["description"] == "a: b" and meta["steps"] == 7 and meta["hidden"] is True
    assert rules_from(meta["permissions"]) == [{"action": "edit", "resource": "src/**", "effect": "deny"},
                                               {"action": "shell", "resource": "*", "effect": "ask"}]
    assert body == "Hello"
    with pytest.raises(AgentError):
        rules_from([("shell", "maybe")])


def test_project_agents_override_and_add(tmp_path):
    d = tmp_path / ".opentrain" / "agents"
    d.mkdir(parents=True)
    (d / "train.md").write_text("---\nsteps: 9\npermissions:\n  shell: allow\n---\n")
    (d / "reviewer.md").write_text("---\ndescription: Reviews data\nmode: subagent\n---\nYou review.\n")
    (d / "recipe.md").write_text("---\ndisabled: true\n---\n")
    (d / "lab.md").write_text("---\ndescription: A team's own agent\nmode: primary\n---\nYou run experiments.\n")
    (tmp_path / "opentrain.jsonc").write_text('{ // comment\n "default_agent": "lab", "agents": {"lab": {"steps": 3}},}')
    a = Agents(P(tmp_path))
    t = a.get("train")
    assert t.steps == 9 and "status" in t.prompt  # body kept from the built-in
    assert t.permissions[-1] == {"action": "shell", "resource": "*", "effect": "allow"}
    assert a.find("reviewer").subagent and a.find("recipe") is None
    assert a.default() == "lab" and a.get("lab").steps == 3


def test_agents_reload_when_files_change(tmp_path):
    a = Agents(P(tmp_path))
    assert a.find("custom") is None
    d = tmp_path / ".opentrain" / "agents"
    d.mkdir(parents=True)
    (d / "custom.md").write_text("---\ndescription: c\n---\nYou are custom.\n")
    assert a.find("custom").prompt == "You are custom."


def test_api_lists_agents(live):
    c = live.client(live.proj)
    names = [a["name"] for a in c.get("/api/agent")]
    assert names[0] == "train" and "plan" not in names
    assert c.post("/api/session", {})["agent"] == "train"


def test_the_general_subagent_works_on_files_and_cannot_spend_approve_or_ask(tmp_path):
    from opentrain.ot import COSTLY

    a = Agents(P(tmp_path)).find("general")
    allowed = {r["action"] for r in a.permissions if r["effect"] == "allow"}
    assert a.subagent and not a.primary and a.permissions[0] == {"action": "*", "resource": "*", "effect": "deny"}
    assert {"read", "shell", "edit", "write", "webfetch"} <= allowed
    assert not allowed & (COSTLY | {"question", "propose", "plan_set", "subagent", "subagent_model"})


def test_a_persons_own_general_agent_stays_the_one_they_wrote(tmp_path):
    """OpenTrain had no `general` before: a file of that name was an agent to chat with, with every tool."""
    own = tmp_path / ".opentrain" / "agents"
    own.mkdir(parents=True)
    (own / "general.md").write_text("---\ndescription: My everyday agent\n---\nDo what I ask.\n")
    a = Agents(P(tmp_path)).find("general")
    assert (a.mode, a.steps, a.permissions, a.prompt) == ("primary", 200, [], "Do what I ask.")
    (own / "general.md").write_text("---\nmodel: claude-code/opus\n---\n")  # no instructions of its own: a change to ours
    a = Agents(P(tmp_path)).find("general")
    assert (a.mode, a.model, a.steps) == ("subagent", "claude-code/opus", 80) and a.permissions and a.prompt


def test_a_subagent_gets_no_verb_in_its_shell_that_it_is_refused_as_a_tool(live, monkeypatch, capsys):
    from opentrain.ot import cli

    c = live.client(live.proj)
    monkeypatch.setattr(cli, "_client", lambda: c)
    command = ["run", "command", "title=t", "command=echo hi", "cost_usd=0", "expected_minutes=1"]
    for name in ("general", "data"):
        monkeypatch.setenv("OPENTRAIN_AGENT", name)
        assert cli.main(command) == 1
        assert f"the {name} agent cannot use `run command`" in capsys.readouterr().out
    assert not live.hub.project(live.proj).store.find("job")
    monkeypatch.setenv("OPENTRAIN_AGENT", "general")
    assert cli.main(["status"]) == 0  # what it has as a tool, it has here
