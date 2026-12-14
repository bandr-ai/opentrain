"""Step 0 of the recipe: a prompt version (GEPA or hand-written) on the base model, scored on held-out rows,
gated like any version, and recorded in the recipe ledger with its regret. Fake models only: nothing is paid."""

from __future__ import annotations

import json
import re
import time

import pytest

from opentrain.kernel import complete as complete_mod
from opentrain.kernel.complete import Completion
from opentrain.kernel.state import state_dir


@pytest.fixture(autouse=True)
def _designed(monkeypatch):
    """These tests are about training itself; refusing to train without a designed recipe is tested in
    test_recipe_design."""
    monkeypatch.setattr("opentrain.kernel.tools.recipe_design.refuse_undesigned", lambda ctx, skip_reason: None)


pytest.importorskip("gepa")

KEY = "Reply with yes- and the number."


def _fake_provider(ref, messages, max_tokens, t0):
    """``fake/task`` answers right only when its system prompt says how; ``fake/reflect`` proposes that prompt."""
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    user = next(m["content"] for m in messages if m["role"] != "system")
    if ref == "fake/reflect":
        return Completion(text=f"```\n{KEY}\n```", seconds=0.0, cost=0.001)
    n = re.search(r"\d+", user)
    return Completion(text=f"yes-{n.group(0)}" if KEY in system and n else "no", seconds=0.0, cost=0.0001)


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(complete_mod, "_provider", _fake_provider)


def _call(c, tool, **inp):
    r = c.post("/api/outside/call", {"name": tool, "input": inp})
    assert not r["is_error"], r["output"]
    out = r["output"]
    return json.loads(out) if out.lstrip().startswith(("{", "[")) else out


def _wait(c, out):
    jid = out.split("job ")[1].split(" ")[0]
    job = c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid, "timeout": 120}})
    res = json.loads(job["output"])
    assert res.get("state") == "succeeded", res
    return res["result"]


def test_gepa_makes_a_prompt_version_that_is_scored_gated_and_ledgered(live, fake, monkeypatch):
    monkeypatch.setenv("OPENTRAIN_MIN_HELDOUT", "5")  # the plumbing, on a few held-out rows
    c = live.client(live.proj)
    c.post("/api/outside/call", {"name": "trainer_set", "input": {"base_model": "Qwen/Qwen3-8B"}})  # each chat picks its model
    rows = "".join(json.dumps({"question": f"item {i}", "answer": f"yes-{i}"}) + "\n" for i in range(60))
    c.post("/api/dataset/yn/upload", {"filename": "yn.jsonl", "content": rows})
    c.patch("/api/dataset/yn", {"grader": {"type": "exact"}})
    state = state_dir(live.proj)

    plan = _call(c, "dataset_recipe", name="yn", settings={"model": "fake/task", "reflection_model": "fake/reflect"})
    assert plan["method"] == "prompt" and plan["plan"][0] == "prompt" and plan["plan"][1] == "sft"
    assert plan["cost"]["task_calls"] == plan["extra"]["budget"] and plan["cost"]["reflection_calls"] >= 1

    res = _wait(c, _call(c, "dataset_train", name="yn", method="prompt",
                         settings={"model": "fake/task", "reflection_model": "fake/reflect", "budget": 80}))
    v = res["version"]
    assert KEY in res["prompt"] and res["val_score"] == 1.0 and res["seed_val_score"] == 0.0
    from opentrain.evals.registry import Registry

    ver = Registry(state).get(v)
    assert ver.is_prompt and ver.checkpoint == "fake/task" and ver.dataset == "yn" and KEY in ver.system_prompt

    base = _wait(c, _call(c, "dataset_eval", name="yn", model="fake/task"))
    mine = _wait(c, _call(c, "dataset_eval", name="yn", model=v))  # held-out rows, the version's prompt in front
    assert base["mean_score"] == 0.0 and mine["mean_score"] == 1.0

    gate = _call(c, "dataset_promote", version=v, baseline="fake/task")
    assert gate["promote"] and gate["ledger"]["delta"] == 1.0 and gate["ledger"]["method"] == "prompt:gepa"
    assert gate["ledger"]["ci"] == [1.0, 1.0] and gate["ledger"]["cost_usd"] > 0

    # with a prompt version in place, the recipe's default moves on to training, gated against it
    nxt = _call(c, "dataset_recipe", name="yn", settings={"model": "fake/task"})
    assert nxt["method"] == "sft" and "prompt_step" in nxt


def test_a_hand_written_prompt_is_the_cheap_baseline_and_regret_is_measured(live, fake):
    from opentrain.evals.datasets import run
    from opentrain.recipes import ledger as recipe_ledger

    c = live.client(live.proj)
    c.post("/api/outside/call", {"name": "trainer_set", "input": {"base_model": "Qwen/Qwen3-8B"}})  # each chat picks its model
    rows = "".join(json.dumps({"question": f"item {i}", "answer": f"yes-{i}"}) + "\n" for i in range(40))
    c.post("/api/dataset/hw/upload", {"filename": "hw.jsonl", "content": rows})
    c.patch("/api/dataset/hw", {"grader": {"type": "exact"}})
    state = state_dir(live.proj)
    good = _call(c, "prompt_version", model="fake/task", system=KEY, dataset="hw")["version"]
    weak = _call(c, "dataset_train", name="hw", method="prompt",  # budget 0: measured as written, no GEPA
                 settings={"model": "fake/task", "budget": 0, "system": "Be brief."})["version"]
    for t in ("fake/task", good, weak):
        run(state, live.proj, "hw", t)
    _call(c, "dataset_promote", version=good, baseline="fake/task")
    time.sleep(0.01)
    _call(c, "dataset_promote", version=weak, baseline="fake/task")
    board = recipe_ledger.scoreboard(state)["hw"]
    by = {r["version"]: r for r in board["runs"]}
    assert board["best_gain"] == 1.0 and by[good]["regret"] == 0.0 and by[weak]["regret"] == 1.0
    assert not by[weak]["regret_within_noise"] and board["best_by_gain_per_dollar"]["version"] == good
    status = _call(c, "status")
    assert status["recipe_scoreboard"]["hw"]["best_by_gain_per_dollar"]["version"] == good


def test_a_prompt_version_goes_with_every_request():
    from opentrain.evals.registry import Version
    from opentrain.kernel.complete import with_prompt
    from opentrain.serve.serving import with_system

    msgs = [{"role": "system", "content": "dataset rules"}, {"role": "user", "content": "hi"}]
    assert with_prompt("P", msgs)[0] == {"role": "system", "content": "P\n\ndataset rules"}
    v = Version("v2", None, "b", "prompt", "modal/b", {}, {}, "proposed", "now", system_prompt="P")
    assert with_system(v, {"messages": [{"role": "user", "content": "hi"}]})["messages"][0]["content"] == "P"
    assert with_system(v, {"system": "own"}, anthropic=True)["system"] == "P\n\nown"


def test_a_coding_prompt_version_reaches_pi_and_the_direct_runner(tmp_path):
    from opentrain.evals.harbor import prompt_template
    from opentrain.evals.runtime import SYSTEM_PROMPT, DirectRunner
    from opentrain.kernel.plugs import Endpoint

    p = prompt_template("Run the tests with {{ make test }}.", tmp_path)
    assert p.read_text().startswith("{% raw %}Run the tests") and "{{ instruction }}" in p.read_text()
    seen = []
    r = DirectRunner(Endpoint("http://x", "m"), instructions="Read CLAUDE.md first.")

    def stop(messages, left):
        seen.append(messages[0]["content"])
        raise RuntimeError("stop")

    r.complete = stop
    try:
        r.attempt("fix it", tmp_path, task_id="t", timeout=5)
    except RuntimeError:
        pass
    assert seen == [SYSTEM_PROMPT + "\n\nRead CLAUDE.md first."]
