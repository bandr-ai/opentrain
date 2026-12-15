from __future__ import annotations

import json
from pathlib import Path

import pytest

from opentrain.data.tasks import Controls, HeldoutStore, Store, Task, task_toml
from opentrain.evals.registry import Registry
from opentrain.kernel import trainfile
from opentrain.kernel.record import RunRecord
from opentrain.kernel.state import ensure, write_json
from opentrain.web import api

SECRET = "SENTINEL-heldout-instruction-7f3a91"


def _task_folder(tmp: Path, task_id: str, instruction: str) -> Path:
    t = Task(task_id=task_id, instruction=instruction, repo="/src/widget", base_commit="a" * 40,
             reference_commit="b" * 40, test_command="pytest -q", test_files=("tests/test_app.py",),
             family="app", created_at="2026-11-01T10:00:00+00:00")
    f = tmp / "build" / task_id
    f.mkdir(parents=True)
    (f / "task.toml").write_text(task_toml(t))
    (f / "instruction.md").write_text(instruction)
    return f


@pytest.fixture
def state(tmp_path: Path) -> Path:
    s = ensure(tmp_path)
    (tmp_path / "Trainfile").write_text(trainfile.DEFAULT)
    ok = Controls(reference=True, noop=False, wrong=False, seconds=3.2)

    store = Store(s)
    store.add(_task_folder(tmp_path, "t-train-1", "Make f return 2 and update the docs."), ok)
    store.add(_task_folder(tmp_path, "t-train-2", "Add a --verbose flag."), ok)
    held = HeldoutStore(s)
    held.add(_task_folder(tmp_path, "h1", f"{SECRET} fix the parser"), ok)
    held.add(_task_folder(tmp_path, "h2", f"{SECRET} speed up the loader"), ok)

    rec = RunRecord(s)
    r1 = rec.open("manual", {"goal": "speed"})
    r1.add("data", task_ids=["t-train-1", "t-train-2"], hash="abc123")
    r1.add("recipe", method="sft", epochs=2, lora_rank=32)
    r1.add("spend", usd=1.25, what="training job", tokens=12000)
    r1.add("job", job_id="job-1", backend="tinker", state="succeeded")
    r1.add("checkpoint", checkpoint="tinker://ckpt/1")
    r1.add("eval", version="v1", task_id="h1", passed=True, seconds=40.0)
    r1.add("eval", version="v1", task_id="h2", passed=False, seconds=90.0)
    r1.add("gate", promote=True, reasons=["first version: 50% pass on 2 held-out tasks"], version="v1")
    r1.add("note", text="h2 times out on the loader; try more loader sessions")
    r1.add("closed", status="done")
    reg = Registry(s)
    reg.add(run_id=r1.run_id, base_model="Qwen/Qwen3-8B", backend="tinker", checkpoint="tinker://ckpt/1")
    reg.promote("v1", "first version")

    r2 = rec.get(rec.open("watch", {"goal": "speed"}).run_id)
    r2.add("spend", usd=0.5, what="sampling")
    reg.add(run_id=r2.run_id, base_model="Qwen/Qwen3-8B", backend="tinker", checkpoint="tinker://ckpt/2",
            scores={"pass_rate": 0.5, "median_seconds": 20.0})
    reg.promote("v2", "beats v1")
    write_json(s / "heldout" / "scores" / "v2.json",
               [{"task_id": "h1", "passed": False, "seconds": 50.0, "instruction": SECRET},
                {"task_id": "h2", "passed": True, "seconds": 20.0}])
    write_json(s / "jobs" / "job-1.json", {"state": "succeeded", "cost_usd": 1.2, "progress": 1.0,
                                           "logs": ["step 1 loss 1.2", "step 2 loss 0.9"]})
    (s / "serving").mkdir()
    rows = [{"at": "2026-11-24T10:00:00+00:00", "model": "opentrain/v2"}] * 3 + [
        {"at": "2026-11-24T10:00:00+00:00", "model": "claude-opus", "fallback": True}]
    (s / "serving" / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + "{torn")
    write_json(s / "bench" / "bench-20261120T000000Z.json", {
        "at": "20261120T000000Z", "yield": {
            "sessions": 10, "verified_candidates": 4, "repairable": 2, "yield_per_100": 40.0,
            "funnel": [{"step": "instruction", "label": "no instruction", "dropped": 2, "remaining": 8},
                       {"step": "edits", "label": "no code changed", "dropped": 4, "remaining": 4}],
            "skip_details": {"no code changed: x": 4}},
        "time": {"sessions": 10, "hours": {"model": 1.0, "tool": 2.0, "human": 3.0, "idle": 0.5},
                 "model_share_of_working_time_pct": 33.3}})
    write_json(s / "races" / "race-1.json", {"winner": "v2", "contenders": [
        {"name": "v1", "pass_rate": 0.5, "tasks": [{"task_id": "h1", "passed": True, "instruction": SECRET}]},
        {"name": "v2", "pass_rate": 0.5, "tasks": [{"task_id": "h1", "passed": False}]}]})
    sk = tmp_path / "skills" / "triage"
    sk.mkdir(parents=True)
    (sk / "SKILL.md").write_text("---\nname: triage\ndescription: Sort failing tasks\n---\n# Triage\nBody.\n")
    return s


# ---------------------------------------------------------------- views


def test_home(state):
    h = api.home(state)
    assert h["share"]["requests"] == 4 and h["share"]["ours"] == 3 and h["share"]["share"] == 0.75
    assert h["current"]["version"] == "v2"
    assert h["budget"]["dollars"] is None and h["budget"]["committed_usd"] == 0.0
    assert h["budget"]["remaining_usd"] is None  # no GPU budget by default: nothing to count down
    assert h["last_note"]["text"].startswith("h2 times out")
    assert h["tasks"] == {"training": 2, "heldout": 2}


def test_runs_and_run(state):
    rs = api.runs(state)["runs"]
    assert len(rs) == 2
    done = next(r for r in rs if r["status"] == "done")
    assert done["spend_usd"] == 1.25 and done["gate"]["decision"] == "promoted"
    assert done["job"]["state"] == "succeeded" and done["job"]["logs"][-1] == "step 2 loss 0.9"
    assert done["versions"] == ["v1"]
    live = next(r for r in rs if r["status"] == "live")
    one = api.run(state, live["run_id"])
    assert one["verified"] and [e["kind"] for e in one["timeline"]] == ["opened", "spend"]
    new, closed = api.events_since(state, live["run_id"], 0)
    assert [e["seq"] for e in new] == [1] and not closed
    with pytest.raises(api.NotFound):
        api.run(state, "../models")


def test_evals_flips(state):
    e = api.evals(state)
    assert (e["a"], e["b"]) == ("v1", "v2")
    by = {r["task_id"]: r for r in e["rows"]}
    assert by["h1"]["change"] == "regressed" and by["h2"]["change"] == "fixed"
    assert by["h1"]["delta_seconds"] == 10.0
    assert e["counts"]["regressed"] == 1 and e["counts"]["fixed"] == 1
    assert set(by["h1"]) >= {"a_passed", "b_passed"} and "instruction" not in by["h1"]


def test_versions(state):
    v = api.versions(state)
    assert [x["version"] for x in v["versions"]] == ["v1", "v2"]
    assert v["current"] == "v2" and v["revert_to"] == "v1"
    v1 = v["versions"][0]
    assert v1["pass_rate"] == 0.5 and v1["trained_on"]["tasks"] == 2
    assert v1["trained_on"]["recipe"]["method"] == "sft"
    assert v["versions"][1]["median_seconds"] == 20.0


def test_data_skills_policy_race(state):
    d = api.data(state)
    assert d["bench"]["yield"]["sessions"] == 10 and len(d["bench"]["funnel"]) == 2
    assert {t["task_id"] for t in d["tasks"]} == {"t-train-1", "t-train-2"}
    assert d["built"]["heldout"] == 2
    assert api.task(state, "t-train-1")["instruction"].startswith("Make f return 2")
    with pytest.raises(api.NotFound):
        api.task(state, "h1")
    sk = api.skills(state)["skills"]
    assert sk[0]["name"] == "triage" and sk[0]["description"] == "Sort failing tasks"
    p = api.policy(state)
    assert p["exists"] and p["parsed"]["goal"] == "custom" and p["error"] is None
    race = api.race(state)
    assert race["file"] == "race-1.json" and race["race"]["winner"] == "v2"


def test_empty_state_views(tmp_path):
    s = tmp_path / ".opentrain"
    assert api.home(s)["current"] is None
    assert api.runs(s) == {"runs": []}
    assert api.evals(s)["choices"] == []
    assert api.versions(s)["versions"] == []
    assert api.data(s)["bench"] is None
    assert api.race(s)["race"] is None
    assert not s.exists(), "reading views must not create the state folder"


def test_verdict_is_a_sign_test():
    assert api.verdict(0, 0) == "same"
    assert api.verdict(12, 9) == "close"  # a gap chance could explain is not a win
    assert api.verdict(56, 6) == "better" and api.verdict(3, 20) == "worse"


def test_models_climb(state):
    m = api.models(state)["models"]
    coding = m[0]
    assert coding["id"] == "coding" and coding["tasks"] == 2 and coding["base"] is None
    v1, v2 = coding["attempts"]
    # the first scored version starts the climb; v2 learned h2 and lost h1 against it: too close to call
    assert (v1["name"], v1["vs"]) == ("v1", None)
    assert (v2["vs"], v2["learned"], v2["lost"], v2["verdict"]) == ("v1", 1, 1, "close")
    assert coding["best"] == "v1" and coding["in_use"] == "v2" and v2["live"]
    assert coding["scored"]  # trained versions were scored, so this is a model even without a base score
    assert "instruction" not in str(m) and SECRET not in str(m)


def test_sealed_tasks_alone_are_not_a_model(tmp_path):
    # tasks sealed from coding history, but nothing scored on them: listed (Tasks needs them), not scored
    s = ensure(tmp_path)
    HeldoutStore(s).add(_task_folder(tmp_path, "h1", "fix the parser"), Controls(reference=True, noop=False, wrong=False, seconds=1.0))
    (coding,) = api.models(s)["models"]
    assert coding["tasks"] == 1 and not coding["scored"]
    assert coding["base"] is None and coding["attempts"] == [] and coding["best"] is None
    # scoring the base model makes it one
    from opentrain.evals.scores import path as score_path

    write_json(score_path(s, "base"), [{"task_id": "h1", "passed": False, "seconds": 9.0}])
    (coding,) = api.models(s)["models"]
    assert coding["scored"] and coding["base"] == {"name": "base", "passed": 0, "tasks": 1}


def test_sealed_tasks_names_and_results_only(state):
    got = api.sealed_tasks(state, "coding")
    assert got["columns"] == ["v1", "v2"]
    assert {t["id"] for t in got["tasks"]} == {"h1", "h2"}
    h2 = next(t for t in got["tasks"] if t["id"] == "h2")
    assert h2["results"] == {"v1": False, "v2": True}
    assert "instruction" not in str(got) and SECRET not in str(got)
    with pytest.raises(api.NotFound):
        api.sealed_tasks(state, "some-dataset")


def test_training_task_files_in_full_sealed_never(state):
    got = api.task_files(state, "t-train-1")
    paths = {f["path"] for f in got["files"]}
    assert "instruction.md" in paths and "task.toml" in paths
    assert next(f for f in got["files"] if f["path"] == "instruction.md")["text"].startswith("Make f return 2")
    for tid in ("h1", "../heldout/h1", "heldout"):
        with pytest.raises(api.NotFound):
            api.task_files(state, tid)


def test_method_comes_from_the_training_job_when_no_recipe_says(tmp_path):
    from opentrain.kernel.record import RunRecord

    state = tmp_path / ".opentrain"
    r = RunRecord(state).open("test", {})
    r.add("job", spec={"method": "rejection", "name": "x-smoke"})
    r.add("job", spec={"method": "sft", "name": "x"})
    assert api._method(state, r.run_id) == "sft"  # the full run, not its smoke run


def test_sealed_task_repo_comes_from_the_id():
    assert api._MINED_ID.match("bandr-platform-commit02-7156bb").group("repo") == "bandr-platform"
    assert api._MINED_ID.match("h1") is None


def test_models_empty(tmp_path):
    assert api.models(tmp_path / ".opentrain") == {"models": []}


def test_data_presets_are_real_recipes():
    from opentrain.recipes.data.recipe import FILTERS, PRESETS, DataRecipe, preset_of

    hashes = set()
    for k, p in PRESETS.items():
        r = DataRecipe.parse(p["recipe"])  # only real filters, sources and mix
        assert all(f.split(":")[0] in FILTERS for f in r.filters) and p["proven"]
        assert preset_of(r.hash()) == k
        hashes.add(r.hash())
    assert len(hashes) == len(PRESETS) and preset_of("not-a-hash") is None and preset_of(None) is None
    # the agent asks for one by name; changing any part makes it its own mix
    assert preset_of(DataRecipe.parse({"preset": "passes_only"}).hash()) == "passes_only"
    assert preset_of(DataRecipe.parse({"preset": "passes_only", "seed": 7}).hash()) is None
    with pytest.raises(ValueError):
        DataRecipe.parse({"preset": "magic"})


def test_a_version_says_what_its_data_was(state):
    from opentrain.recipes.data.recipe import PRESETS, DataRecipe

    run_id = Registry(state).get("v2").run_id
    RunRecord(state).get(run_id).add("data", examples=40, sources={"attempts": 30, "traces": 10},
                                     recipe_hash=DataRecipe.parse(PRESETS["cleaned"]["recipe"]).hash(),
                                     recipe_steps=[{"step": "in", "kept": {}}, {"step": "dedup", "dropped": 5, "why": "same request twice"},
                                                   {"step": "edits_only", "dropped": 0, "why": "x"}],
                                     tasks=[{"task_id": "t-train-1", "example_sha256": "x"}])
    v2 = next(a for a in api.models(state)["models"][0]["attempts"] if a["name"] == "v2")
    assert v2["data"] == {"examples": 40, "sources": {"attempts": 30, "traces": 10}, "recipe": "cleaned",
                          "steps": [{"step": "dedup", "dropped": 5, "why": "same request twice"}]}
    assert "t-train-1" not in str(v2)  # counts only, never what was trained on


def test_recipes_lists_methods(tmp_path):
    ids = [m["id"] for m in api.recipes(tmp_path)["methods"]]
    assert ids[:3] == ["prompt", "sft", "rejection"] and "rl" in ids  # the cheap prompt step comes first
    got = api.recipes(tmp_path)
    assert all(m["proven"] for m in got["methods"])
    assert [d["id"] for d in got["data"]] == ["cleaned", "passes_only", "best_sessions", "with_public"]


def test_baseline_comparison_counts_only_shared_graded_tasks():
    attempts = [{"name": "tuned"}]
    api._climb("base", attempts, {
        "base": {"a": False, "b": True, "c": None, "d": False, "e": True},
        "tuned": {"a": True, "b": False, "c": True, "d": False, "f": True},
    })
    assert attempts[0]["baseline_comparison"] == {
        "tasks": 3, "before": 1, "after": 1, "fixed": 1, "regressed": 1,
    }
