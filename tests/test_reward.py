"""A user's environment as a reward function: graded here in a child process, and in process on the GPU."""

from __future__ import annotations

import json

import pytest

from opentrain.evals import graders
from opentrain.kernel.state import state_dir
from opentrain.recipes.backends.gpu_train import grader_fn

REWARD = '''
def reward(prompt, answer, reference):
    if "boom" in answer:
        raise RuntimeError("env crashed")
    return (1.0, "solved") if answer.strip() == reference else (0.25, "partly")
'''


def test_the_reward_grades_here(tmp_path):
    (tmp_path / "reward.py").write_text(REWARD)
    spec = graders.check({"type": "python", "path": "reward.py"})
    g = graders.grade(spec, "q", "42", "42", directory=tmp_path)
    assert g.score == 1.0 and g.passed
    g = graders.grade(spec, "q", "41", "42", directory=tmp_path)
    assert g.score == 0.25 and not g.passed and g.reason == "partly"
    with pytest.raises(graders.GraderError, match="env crashed"):  # a crash is no verdict, never a 0
        graders.grade(spec, "q", "boom", "42", directory=tmp_path)
    assert "reward.py" in graders.describe(spec)


def test_a_reward_that_runs_past_its_timeout_gives_no_verdict(tmp_path):
    """R7 trl eval_20261220194336_2fe32e: "reward timed out" on every row was scored 0/164 graded, 0 errors."""
    (tmp_path / "reward.py").write_text("import time\ndef reward(p, a, r):\n    time.sleep(5)\n    return 1.0\n")
    spec = graders.check({"type": "python", "path": "reward.py", "timeout": 0.5})
    with pytest.raises(graders.GraderError, match="timed out after 0.5s"):
        graders.grade(spec, "q", "a", "a", directory=tmp_path)


def test_the_reward_runs_in_the_training_loop():
    fn = grader_fn({"type": "python", "path": "reward.py", "source": REWARD})
    assert fn("q", "7", "7") == 1.0 and fn("q", "8", "7") == 0.25
    assert fn("q", "7", "7") == 1.0  # bools and tuples both become scores
    assert grader_fn({"type": "python", "source": "def reward(p, a, r):\n    return a == r\n"})("q", "x", "x") == 1.0


def test_rl_on_a_dataset_ships_the_reward(live):
    c = live.client(live.proj)
    c.post("/api/outside/call", {"name": "trainer_set", "input": {"base_model": "Qwen/Qwen3-8B"}})  # each chat picks its model
    (live.proj / "reward.py").write_text(REWARD)
    content = "".join(json.dumps({"question": f"what is {i}*2?", "answer": str(2 * i)}) + "\n" for i in range(40))
    c.post("/api/dataset/env/upload", {"filename": "env.jsonl", "content": content})
    c.patch("/api/dataset/env", {"grader": {"type": "python", "path": "reward.py"}})
    r = c.post("/api/outside/call", {"name": "dataset_recipe", "input": {"name": "env", "method": "rl"}})
    assert not r["is_error"], r["output"]
    out = json.loads(r["output"])
    assert out["method"] == "rl" and "source" not in out["extra"]["grader"]  # never shown
    from opentrain.kernel.tools.data import recipe_for

    (live.proj / "Trainfile").write_text("base model  Qwen/Qwen3-8B\n")  # outside the chat: the project's model

    class Ctx:  # what dataset_train sees: the code travels with the job
        project = type("P", (), {"directory": live.proj, "state": state_dir(live.proj)})()
    assert recipe_for(Ctx(), "env", "rl")["extra"]["grader"]["source"] == REWARD


def test_a_reward_path_cannot_reach_sealed_rows(live):
    c = live.client(live.proj)
    content = "".join(json.dumps({"question": f"q{i}", "answer": "a"}) + "\n" for i in range(20))
    c.post("/api/dataset/leak/upload", {"filename": "leak.jsonl", "content": content})
    for path in (".opentrain/heldout/datasets/leak.jsonl", "../outside.py", ".opentrain/x.py", "notes.txt"):
        r = c.post("/api/outside/call", {"name": "dataset_edit", "input": {
            "name": "leak", "grader": {"type": "python", "path": path}}})
        assert r["is_error"], path
    r = c.post("/api/outside/call", {"name": "dataset_edit", "input": {
        "name": "leak", "grader": {"type": "python", "path": "r.py", "source": "def reward(p,a,r): return 1"}}})
    assert r["is_error"]  # no file: a source given inline is ignored, not trusted


def test_a_bad_reward_scores_zero_not_crash():
    fn = grader_fn({"type": "python", "source": "def reward(p, a, r):\n    return r.strip() == a\n"})
    assert fn("q", "x", None) == 0.0  # raised on None: 0, the job goes on
    nan = grader_fn({"type": "python", "source": "def reward(p, a, r):\n    return float('nan')\n"})
    assert nan("q", "x", "x") == 0.0


def test_dataset_search_and_peek_shapes():
    from opentrain.data.datasets import peek_hf, search_hf, search_kaggle

    hf = [{"id": "a/b", "downloads": 9, "likes": 2, "tags": ["license:mit", "size_categories:1K<n<10K",
                                                            "task_categories:question-answering"],
           "description": "  many   words "}, {"id": "p/q", "private": True}]
    r = search_hf("qa", 5, fetch=lambda url: {"hits": []} if "full-text" in url else hf)
    assert len(r) == 1 and {k: r[0][k] for k in ("id", "downloads", "likes", "gated", "size", "license", "tasks",
                                                 "about")} == {
        "id": "a/b", "downloads": 9, "likes": 2, "gated": False, "size": "1K<n<10K", "license": "mit",
        "tasks": ["question-answering"], "about": "many words"}
    kg = [{"ref": "o/n", "titleNullable": "T", "downloadCount": 5, "voteCount": 1, "totalBytesNullable": 10,
           "licenseNameNullable": "CC0", "usabilityRatingNullable": 0.88235, "subtitleNullable": "s"}]
    k = search_kaggle("x", 5, fetch=lambda url: kg)[0]
    assert k["id"] == "o/n" and k["title"] == "T" and k["usability"] == 0.88 and k["license"] == "CC0"

    def fetch(url):
        if "/info?" in url:
            return {"dataset_info": {"main": {"splits": {"train": {"num_examples": 3}},
                                              "features": {"q": {"dtype": "string"}}}}}
        return {"rows": [{"row": {"q": "hi" * 300}}]}
    p = peek_hf("a/b", fetch=fetch)
    assert p["configs"]["main"] == {"splits": {"train": 3}, "columns": {"q": "string"}}
    assert len(p["sample"]["rows"][0]["q"]) == 400


def test_the_entry_skills_ship_and_name_real_tools(live):
    import re

    from opentrain.kernel.skills import Skills

    c = live.client(live.proj)
    from opentrain.ot import SAY

    tools = {t["name"] for t in c.get("/api/outside/tools")}
    sk = Skills().all()
    for name in ("data/find", "data/triage", "data/tasks", "train/env"):
        body = sk[name].body
        assert not set(re.findall(r"`([a-z]+_[a-z_]+)`", body)) & set(SAY), name  # no operation names left
        for verb in re.findall(r"`(data|eval|run|recipe|status) [a-z_]+`", body):
            assert verb in tools, (name, verb)
    r = c.post("/api/outside/call", {"name": "skill", "input": {"name": "data/find"}})
    assert not r["is_error"] and "data search" in r["output"]


def test_vision_language_bases_load_with_their_own_class(monkeypatch):
    """Qwen3.5 / Gemma 3 checkpoints carry a vision config; the causal-LM class cannot read it."""
    import sys
    import types

    from opentrain.recipes.backends.gpu_train import load_lm

    class VLConfig:
        vision_config = {"x": 1}
        text_config = {"y": 2}

    class TextConfig:
        vocab_size = 10
        vision_config = None

    cfgs = {"Qwen/Qwen3.5-0.8B": VLConfig(), "Qwen/Qwen3-1.7B": TextConfig()}
    used = []
    fake = types.SimpleNamespace(
        AutoConfig=types.SimpleNamespace(from_pretrained=lambda m: cfgs[m]),
        AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda m, dtype=None: used.append(("lm", m))),
        AutoModelForImageTextToText=types.SimpleNamespace(
            from_pretrained=lambda m, dtype=None: used.append(("vl", m))))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    load_lm("Qwen/Qwen3.5-0.8B", None)
    load_lm("Qwen/Qwen3-1.7B", None)
    assert used == [("vl", "Qwen/Qwen3.5-0.8B"), ("lm", "Qwen/Qwen3-1.7B")]


def test_a_sealed_reward_moved_to_a_path_of_its_own_is_the_same_grader(tmp_path):
    """R7 trl: two datasets sealed different bytes of work/grader/reward.py; a copy at its own path changed the
    grader's identity, so the agent swapped reward.py before every eval."""
    (tmp_path / "reward.py").write_text(REWARD)
    sealed = graders.fingerprint({"type": "python", "path": "reward.py"}, tmp_path)
    (tmp_path / "reward_guardpin.py").write_text(REWARD)
    (tmp_path / "reward.py").write_text(REWARD + "\n# edited for the other dataset\n")
    assert graders.fingerprint({"type": "python", "path": "reward_guardpin.py"}, tmp_path) == sealed


def test_a_module_the_reward_imports_is_part_of_the_grader(tmp_path):
    """R7 trl (N7): runner.py, imported by the sealed reward, was rewritten after the freeze and scores moved from
    0/164 to 51/164 under "the same grader"."""
    (tmp_path / "reward.py").write_text("import runner\ndef reward(p, a, r):\n    return runner.run(a)\n")
    (tmp_path / "runner.py").write_text("def run(a):\n    return 0.0\n")
    spec = {"type": "python", "path": "reward.py"}
    before = graders.fingerprint(spec, tmp_path)
    (tmp_path / "runner.py").write_text("def run(a):\n    return 1.0\n")
    assert graders.fingerprint(spec, tmp_path) != before


def test_a_reward_sealed_before_its_hash_covered_imports_is_still_the_same_grader(tmp_path):
    """A seal written before the grader hash covered imported modules (its spec with its path, and the reward
    file's code) names the same grader while that file is unchanged, and an edit to it still changes it."""
    import hashlib

    from opentrain.evals import datasets as dsets

    (tmp_path / "reward.py").write_text(REWARD)
    spec = {"type": "python", "path": "reward.py"}
    old = hashlib.sha256(json.dumps({"spec": spec, "source": REWARD}, sort_keys=True).encode()).hexdigest()[:16]
    state = tmp_path / "state"
    seal = dsets._seal_file(state, "d")
    seal.parent.mkdir(parents=True, exist_ok=True)
    seal.write_text(json.dumps({"since": 0, "grader": old}))
    dsets._seal(state, tmp_path, "d", spec)
    (tmp_path / "reward.py").write_text(REWARD + "\n# edited\n")
    with pytest.raises(graders.GraderError, match="changed after its first held-out eval"):
        dsets._seal(state, tmp_path, "d", spec)
