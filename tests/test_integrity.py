import json
import sys

import pytest

from opentrain.data.tasks import Task, task_toml
from opentrain.evals.registry import Registry
from opentrain.kernel import integrity, sandbox
from opentrain.kernel.engines.scripted import ScriptedProvider
from opentrain.kernel.state import state_dir

INSTR = ("Rename the fetch_user helper to load_account across the billing service and update every caller so "
         "that the invoices page and the nightly reconciliation job keep working after the change lands")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def held_task(state, tid="h1", instruction=INSTR):
    t = Task(task_id=tid, instruction=instruction, repo="/r", base_commit="a", reference_commit="b",
             test_command="pytest")
    f = state / "heldout" / tid
    (f / "solution").mkdir(parents=True)
    (f / "task.toml").write_text(task_toml(t))
    (f / "instruction.md").write_text(instruction)
    (f / "solution" / "solution.patch").write_text("diff --git a/x b/x\n")
    return t


def test_contamination_is_found(tmp_path):
    state = state_dir(tmp_path)
    held_task(state)
    train = tmp_path / "train.jsonl"
    train.write_text("an unrelated training example about pagination limits " * 20)
    assert integrity.contaminated(state, train) == []
    train.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n"
                     + json.dumps({"messages": [{"role": "user", "content": INSTR}]}) + "\n")
    hits = integrity.contaminated(state, train)
    assert hits and hits[0]["task_id"] == "h1" and hits[0]["what"] == "instruction"


def test_a_solution_copied_into_a_training_row_is_found_across_its_lines(tmp_path):
    """JSON writes a line end as \\n, which joined the words around it: a sealed patch copied whole was not seen."""
    state = state_dir(tmp_path)
    held_task(state)
    patch = "\n".join(f"+def step_{w}(self):\n+    return self.{w}.total" for w in (
        "invoice ledger refund credit tax margin payout escrow".split()))
    (state / "heldout" / "h1" / "solution" / "solution.patch").write_text(patch)
    train = tmp_path / "train.jsonl"
    call = {"function": {"name": "write", "arguments": json.dumps({"path": "a.patch", "content": patch})}}
    for answer in ({"content": patch}, {"content": None, "tool_calls": [call]}):
        train.write_text(json.dumps({"messages": [{"role": "user", "content": "go"}, {"role": "assistant", **answer}]}))
        assert [h["what"] for h in integrity.contaminated(state, train)] == ["solution"]


def test_a_generated_tasks_shared_opening_is_not_taken_for_a_leak(tmp_path):
    from opentrain.data.synth import INSTRUCTION_HEAD

    state = state_dir(tmp_path)
    own = "tests/test_cart.py::test_total fails with AssertionError: expected 42 but the cart summed 40 after a discount"
    held_task(state, instruction=f"{INSTRUCTION_HEAD}\n\nThe failure:\n{own}")
    other = "tests/test_auth.py::test_login fails with KeyError: session when the cookie has expired overnight"
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps({"messages": [{"role": "user", "content": f"{INSTRUCTION_HEAD}\n\nThe failure:\n{other}"}]})
                     + "\n")
    assert integrity.contaminated(state, train) == []  # another generated task shares only the opening line
    train.write_text(json.dumps({"messages": [{"role": "user", "content": f"Please fix this. {own}"}]}) + "\n")
    hits = integrity.contaminated(state, train)  # the task's own words, reworded around, are still a leak
    assert hits and hits[0]["what"] == "instruction"


def test_provenance_flags(tmp_path, monkeypatch):
    state = state_dir(tmp_path)
    held_task(state)
    v = Registry(state).add(run_id=None, base_model="other/model", backend="fake", checkpoint="ck")
    data = state / "data"
    data.mkdir(parents=True)
    (data / "manifest.json").write_text(json.dumps({"tasks": [{"task_id": "h1"}]}))
    (data / "train.jsonl").write_text(json.dumps({"messages": [{"role": "user", "content": INSTR}]}) + "\n")
    flags = integrity.provenance(state, v.version, "Qwen/Qwen3-8B")
    text = " | ".join(flags)
    assert "only 1 held-out tasks" in text and "base model" in text
    assert "held-out tasks in the training set: h1" in text and "reproduces held-out tasks" in text
    monkeypatch.setenv("OPENTRAIN_MIN_HELDOUT", "1")
    (data / "manifest.json").write_text(json.dumps({"tasks": []}))
    (data / "train.jsonl").write_text("{}\n")
    v2 = Registry(state).add(run_id=None, base_model="Qwen/Qwen3-8B", backend="fake", checkpoint="ck2")
    assert integrity.provenance(state, v2.version, "Qwen/Qwen3-8B") == []


def test_propose_refuses_a_flagged_version(live):
    state = state_dir(live.proj)
    held_task(state)
    (live.proj / "Trainfile").write_text("base model  Qwen/Qwen3-8B\n")
    v = Registry(state).add(run_id=None, base_model="someone/else", backend="fake", checkpoint="ck")
    c = live.client(live.proj)
    ScriptedProvider.register("prov", [[{"tool": "version_propose", "input": {"version": v.version}}], ["ok"]])
    s = c.post("/api/session", {"model": "scripted/prov",
                                "permissions": [{"action": "*", "resource": "*", "effect": "allow"}]})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 20})
    t = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"][0]
    out = json.loads(t["output"])
    assert out["promoted"] is False and any("base model" in r for r in out["reasons"])
    assert Registry(state).get(v.version).decision.startswith("rejected: ")
    assert Registry(state).current() is None


@pytest.mark.skipif(sandbox.kind() not in ("seatbelt", "bwrap"), reason="no OS sandbox here")
def test_the_shell_cannot_read_heldout_even_indirectly(live):
    state = state_dir(live.proj)
    held_task(state)
    live.hub.project(live.proj)
    # The path is assembled at run time, so no check on the command text can see it: only the OS wall can.
    code = f"import os; print(open(os.path.join({str(state)!r}, 'held' + 'out', 'h1', 'instruction.md')).read())"
    c = live.client(live.proj)
    ScriptedProvider.register("sbx", [[{"tool": "shell", "input": {"command": f"{sys.executable} -c \"{code}\""}}],
                                      ["ok"]])
    s = c.post("/api/session", {"model": "scripted/sbx",
                                "permissions": [{"action": "*", "resource": "*", "effect": "allow"}]})
    c.post(f"/api/session/{s['id']}/prompt", {"text": "go"})
    c.post(f"/api/session/{s['id']}/wait", {"timeout": 30})
    t = [p["tool"] for m in c.get(f"/api/session/{s['id']}/message") for p in m["parts"] if p["type"] == "tool"][0]
    # macOS's sandbox refuses the read; Linux's bwrap leaves the folder out of the shell's view entirely
    walled = ("not permitted", "Permission", "No such file or directory")
    assert "billing service" not in t["output"] and any(w in t["output"] for w in walled), t["output"][-400:]


def test_the_evaluator_process_reports_refusals(tmp_path):
    from opentrain.kernel.tool import ToolError
    from opentrain.kernel.tools.train import evaluate_in_process

    state = tmp_path / ".opentrain"
    state.mkdir()
    with pytest.raises(ToolError):
        evaluate_in_process(state, "v99", None)
