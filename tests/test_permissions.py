import time

import pytest

from opentrain.app.client import ClientError
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.permission import evaluate, matches


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def test_rule_semantics():
    rules = [{"action": "*", "resource": "*", "effect": "allow"},
             {"action": "edit", "resource": "src/**", "effect": "ask"},
             {"action": "edit", "resource": "src/gen/**", "effect": "deny"},
             {"action": "job.*", "resource": "*", "effect": "ask"}]
    assert evaluate(rules, "read", "x") == "allow"
    assert evaluate(rules, "edit", "src/a.py") == "ask"
    assert evaluate(rules, "edit", "src/gen/b.py") == "deny"
    assert evaluate(rules, "job.start", "tinker") == "ask"
    assert matches({"action": "read", "resource": "*.env"}, "read", "config/.env")
    assert matches({"action": "write", "resource": ".opentrain/plans/**"}, "write", ".opentrain/plans/a.md")


def _start(live, name, turns, agent="train", **body):
    c = live.client(live.proj)
    ScriptedProvider.register(name, turns)
    s = c.post("/api/session", {"model": f"scripted/{name}", "agent": agent, **body})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    return c, s


def _pending(c, n=1):
    for _ in range(100):
        p = c.get("/api/permission")
        if len(p) >= n:
            return p
        time.sleep(0.05)
    raise AssertionError("no permission request appeared")


def _tools(c, sid):
    c.post(f"/api/session/{sid}/wait", {"timeout": 20})
    return [p["tool"] for m in c.get(f"/api/session/{sid}/message") for p in m["parts"] if p["type"] == "tool"]


def test_ask_once_reject_and_always(live, asking):
    c, s = _start(live, "p1", [[{"tool": "shell", "input": {"command": "echo hi"}}],
                               [{"tool": "shell", "input": {"command": "echo again"}}],
                               [{"tool": "shell", "input": {"command": "rm -rf build"}}], ["done"]])
    req = _pending(c)[0]
    assert req["action"] == "shell" and req["resources"] == ["echo hi"] and req["agent"] == "train"
    c.post(f"/api/session/{s['id']}/permission/{req['id']}/reply", {"reply": "always"})
    req2 = _pending(c)[0]  # "always" saved "echo hi" only; "echo again" still asks
    assert req2["resources"] == ["echo again"]
    c.post(f"/api/session/{s['id']}/permission/{req2['id']}/reply", {"reply": "once"})
    req3 = _pending(c)[0]
    c.post(f"/api/session/{s['id']}/permission/{req3['id']}/reply", {"reply": "reject", "message": "not that"})
    tools = _tools(c, s["id"])
    assert [t["state"] for t in tools] == ["completed", "completed", "error"]
    assert "not that" in tools[2]["error"]
    assert [a["resource"] for a in c.get("/api/approval")] == ["echo hi"]
    # The saved approval now settles the same ask without a prompt.
    c2, s2 = _start(live, "p1b", [[{"tool": "shell", "input": {"command": "echo hi"}}], ["done"]])
    assert _tools(c2, s2["id"])[0]["state"] == "completed"


def _proposal(c, n=1):
    for _ in range(100):
        p = c.get("/api/proposal")
        if len(p) >= n:
            return p
        time.sleep(0.05)
    raise AssertionError("no proposal appeared")


def _dataset(c, name="pp"):
    import json

    content = "".join(json.dumps({"question": f"q{i}", "answer": "done"}) + "\n" for i in range(20))
    c.post(f"/api/dataset/{name}/upload", {"filename": "x.jsonl", "content": content})
    c.patch(f"/api/dataset/{name}", {"grader": {"type": "exact"}})


def test_an_approved_step_covers_its_gated_actions(live):
    c = live.client(live.proj)
    _dataset(c)
    ScriptedProvider.register("pp-eval", [])
    step = {"title": "Evaluate pp-eval on pp", "why": "baseline", "cost_usd": 0.01, "minutes": 1,
            "needs": ["spend"], "stage": "baseline", "dataset": "pp"}
    c, s = _start(live, "pp1", [[{"tool": "propose", "input": step}],
                                [{"tool": "dataset_eval", "input": {"name": "pp", "model": "scripted/pp-eval"}}],
                                ["done"]])
    prop = _proposal(c)[0]
    assert prop["title"] == step["title"] and prop["needs"] == ["spend"] and prop["cost_usd"] == 0.01
    assert c.get(f"/api/session/{s['id']}")["status"] in ("waiting", "busy")
    board = c.get("/api/board")
    assert board["proposals"][0]["id"] == prop["id"] and board["dataset"] == "pp"
    with pytest.raises(ClientError):
        c.post(f"/api/session/{s['id']}/proposal/{prop['id']}/reply", {"reply": "change"})  # needs a message
    c.post(f"/api/session/{s['id']}/proposal/{prop['id']}/reply", {"reply": "approve"})
    tools = _tools(c, s["id"])
    assert [t["state"] for t in tools] == ["completed", "completed"]
    assert "Approved" in tools[0]["output"]
    assert c.get("/api/permission") == []  # the spend did not ask again


def test_a_skipped_step_is_not_done_and_ungranted_actions_still_ask(live, asking, monkeypatch):
    monkeypatch.setattr("opentrain.kernel.tools.data.usd_estimate", lambda *a, **k: 0.5)  # a paid model
    c = live.client(live.proj)
    _dataset(c, "pq")
    ScriptedProvider.register("pq-eval", [])
    c, s = _start(live, "pq1", [[{"tool": "propose", "input": {"title": "Train on pq", "needs": ["job.start"]}}],
                                ["ok, skipped"]])
    prop = _proposal(c)[0]
    c.post(f"/api/session/{s['id']}/proposal/{prop['id']}/reply", {"reply": "skip"})
    tools = _tools(c, s["id"])
    assert tools[0]["state"] == "error" and "skipped" in tools[0]["error"]
    # approving a step that needs only job.start does not cover spend
    c, s = _start(live, "pq2", [[{"tool": "propose", "input": {"title": "x", "needs": ["job.start"]}}],
                                [{"tool": "dataset_eval", "input": {"name": "pq", "model": "scripted/pq-eval"}}],
                                ["done"]])
    prop = _proposal(c)[0]
    c.post(f"/api/session/{s['id']}/proposal/{prop['id']}/reply", {"reply": "approve"})
    req = _pending(c)[0]
    assert req["action"] == "spend"
    c.post(f"/api/session/{s['id']}/permission/{req['id']}/reply", {"reply": "reject"})
    _tools(c, s["id"])


def test_propose_refuses_ungrantable_needs(live):
    c, s = _start(live, "pr1", [[{"tool": "propose", "input": {"title": "x", "needs": ["shell"]}}], ["done"]])
    t = _tools(c, s["id"])[0]
    # refused before it runs, naming the argument and what it may hold
    assert t["state"] == "error" and "needs[0]" in t["error"] and '"spend"' in t["error"] and '"shell"' in t["error"]


def test_unattended_sessions_never_wait(live, asking):
    c, s = _start(live, "p3", [[{"tool": "shell", "input": {"command": "echo hi"}}], ["done"]],
                  metadata={"unattended": True})
    t = _tools(c, s["id"])[0]
    assert t["state"] == "error" and "nobody can give it" in t["error"]
    assert c.get("/api/permission") == []


def test_interrupt_cancels_a_pending_ask(live, asking):
    c, s = _start(live, "p4", [[{"tool": "shell", "input": {"command": "echo hi"}}]])
    _pending(c)
    c.post(f"/api/session/{s['id']}/interrupt")
    assert c.get("/api/permission") == []
    assert _tools(c, s["id"])[0]["state"] == "error"


def test_the_agents_own_tokens_are_not_in_the_chats_spend(live):
    """A chat's spend is training, compute and the jobs' API calls. The agent's model is the person's own:
    shown on the chat's session, never in its spend, and it never stops a turn."""
    (live.proj / "Trainfile").write_text("goal speed\n")
    c = live.client(live.proj)
    ScriptedProvider.register("p5", [["a"], ["b"], ["c"]], cost=0.6)
    s = c.post("/api/session", {"model": "scripted/p5"})
    for text in ("one", "two"):
        c.post(f"/api/session/{s['id']}/prompt", {"text": text})
        c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    msgs = c.get(f"/api/session/{s['id']}/message")
    assert not any(m.get("error") for m in msgs if m["role"] == "assistant")
    assert c.get(f"/api/session/{s['id']}")["cost"] == pytest.approx(1.2)
    assert c.get(f"/api/board?session_id={s['id']}")["spend"]["total_usd"] == 0


def test_unattended_proposals_never_wait(live):
    """`opentrain run --yes` approves proposed steps; an unattended run without it skips them, with a reason."""
    c, s = _start(live, "p6", [[{"tool": "propose", "input": {"title": "Import x", "needs": ["download"]}}], ["done"]],
                  metadata={"unattended": True, "auto_approve": ["*"]})
    t = _tools(c, s["id"])[0]
    assert t["state"] == "completed" and "Approved" in t["output"]
    c, s = _start(live, "p7", [[{"tool": "propose", "input": {"title": "Train", "needs": ["job.start"]}}], ["done"]],
                  metadata={"unattended": True})
    t = _tools(c, s["id"])[0]
    assert t["state"] == "error" and "nobody can approve" in t["error"]
    assert c.get("/api/proposal") == []


def test_unattended_questions_never_wait(live):
    c, s = _start(live, "p8", [[{"tool": "question", "input": {"questions": [
        {"question": "Which?", "options": ["a", "b"]}]}}], ["done"]], metadata={"unattended": True})
    t = _tools(c, s["id"])[0]
    assert t["state"] == "error" and "nobody can answer" in t["error"]


def test_an_unattended_free_step_goes_ahead(live):
    c, s = _start(live, "p9", [[{"tool": "propose", "input": {"title": "Look at the data", "needs": []}}], ["done"]],
                  metadata={"unattended": True})
    t = _tools(c, s["id"])[0]
    assert t["state"] == "completed" and "Approved" in t["output"]


def _proposals(c, n=1):
    for _ in range(100):
        p = c.get("/api/proposal")
        if len(p) >= n:
            return p
        time.sleep(0.05)
    raise AssertionError("no proposal appeared")


def test_a_message_while_a_step_waits_is_answered_not_queued(live):
    """Typing instead of clicking Approve: the wait ends with the message, and the agent answers it in
    the same turn; the message shows in the conversation once, and the step is not approved."""
    c, s = _start(live, "w1", [[{"tool": "propose", "input": {"title": "Evaluate the base", "needs": ["spend"],
                                                               "cost_usd": 0.15}}], ["Because 5 tasks is too few."]])
    _proposals(c)
    c.post(f"/api/session/{s['id']}/prompt", {"text": "why only 5 held-out tasks?"})
    t = _tools(c, s["id"])[0]
    assert t["state"] == "completed" and "Not approved yet" in t["output"] and "why only 5" in t["output"]
    msgs = c.get(f"/api/session/{s['id']}/message")
    users = [p["text"] for m in msgs if m["role"] == "user" for p in m["parts"]]
    assert users.count("why only 5 held-out tasks?") == 1
    assert any("too few" in p.get("text", "") for p in msgs[-1]["parts"])
    assert c.get("/api/proposal") == []


def test_a_message_while_a_question_waits_is_the_answer(live):
    c, s = _start(live, "w2", [[{"tool": "question", "input": {"questions": [
        {"question": "Which student?", "options": ["4B", "9B"]}]}}], ["ok"]])
    for _ in range(100):
        if c.get("/api/question"):
            break
        time.sleep(0.05)
    c.post(f"/api/session/{s['id']}/prompt", {"text": "what does each cost?"})
    t = _tools(c, s["id"])[0]
    # an answer in their words, not a failure: the step reads as answered and the agent gets the text
    assert t["state"] == "completed" and "what does each cost?" in t["output"] and "own words" in t["output"]
    assert c.get("/api/question") == []


def test_by_default_nothing_asks_but_sealed_data_stays_closed(live):
    import pathlib

    from opentrain.kernel.agent import rules_from

    c, s = _start(live, "p-noask", [[{"tool": "shell", "input": {"command": "echo hi"}}], ["done"]])
    t = _tools(c, s["id"])[0]
    assert t["state"] == "completed" and "hi" in t["output"]
    assert c.get("/api/permission") == []
    front = (pathlib.Path(__file__).parents[1] / "src/opentrain/agents/train.md").read_text().split("---")[1]
    assert ": ask" not in front  # the train agent never stops to ask
    rules = rules_from({"*": "allow", "read secrets/**": "deny"}, "t")
    assert evaluate(rules, "read", "secrets/key.txt") == "deny"
    assert evaluate(rules, "spend", "$5") == "allow"


def test_an_agent_cannot_allow_a_gated_action_but_can_deny_it():
    from opentrain.kernel.permission import BASE, evaluate, floored

    def agent(*rules):
        return floored(list(BASE) + [dict(zip(("action", "resource", "effect"), r)) for r in rules])

    assert evaluate(agent(), "spend", "modal") == "ask"  # the base allows everything: spend still asks
    assert evaluate(agent(("spend", "*", "allow")), "spend", "modal") == "ask"
    assert evaluate(agent(("*", "*", "deny"), ("dataset_eval", "*", "allow")), "spend", "modal") == "deny"
    assert evaluate(agent(("*", "*", "deny"), ("dataset_eval", "*", "allow")), "dataset_eval", "x") == "allow"
    assert evaluate(agent(("*", "*", "allow"), ("upload", "*", "deny")), "upload", "tinker") == "deny"


def test_a_vllm_server_on_this_machine_costs_nothing(tmp_path, monkeypatch):
    from opentrain.kernel import engines
    from opentrain.kernel.tools.data import usd_estimate

    monkeypatch.setattr(engines, "custom_providers", dict)
    assert usd_estimate(tmp_path, "vllm/Qwen/Qwen3.5-0.8B", 60) == 0.0
    # the same provider pointed at another machine may bill for its GPU: it is still asked about
    monkeypatch.setattr(engines, "custom_providers", lambda: {"vllm": {"base_url": "http://10.0.0.7:8000/v1"}})
    assert usd_estimate(tmp_path, "vllm/Qwen/Qwen3.5-0.8B", 60) is None
