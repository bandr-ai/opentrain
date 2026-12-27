"""The recipe ladder: cheapest rung first, decided on a dev slice of training rows, stopped by the goal, the cap
or noise; dearer methods refused until the cheaper ones were tried. The fake trainer and scripted models only:
nothing is paid, nothing trains."""

from __future__ import annotations

import json
import re
import time
from types import SimpleNamespace

import pytest

from opentrain.kernel import complete as complete_mod
from opentrain.kernel.complete import Completion
from opentrain.recipes import ladder as L

KEY = "Reply with yes- and the number."


# ---------------------------------------------------------------------- the rules


def test_the_agent_picks_the_rungs_and_their_order_from_what_the_recipe_has():
    assert L.available(["prompt", "sft", "opd", "rejection"]) == ["prompt", "gepa", "sft", "opd", "rejection"]
    assert L.available(["sft"]) == ["sft"]  # the base cannot be called: no prompt rungs
    assert L.rungs(["prompt", "sft", "rl"], ["rl", "prompt"]) == ["rl", "prompt"]  # its order, not cost order
    assert L.rungs(["prompt", "sft", "opd"], ["opd", "sft"]) == ["opd", "sft"]
    with pytest.raises(L.LadderError, match="rl is not a rung"):
        L.rungs(["prompt", "sft"], ["rl"])
    with pytest.raises(L.LadderError, match="name the rungs to climb, in order, and why: this dataset has prompt"):
        L.rungs(["prompt", "sft"], None)
    with pytest.raises(L.LadderError, match="twice"):
        L.rungs(["prompt", "sft"], ["sft", "sft"])
    # the filed design's own method is a rung only when the design is custom
    assert L.available(["prompt", "sft"], custom=True) == ["prompt", "gepa", "sft", "custom"]
    assert L.rungs(["sft"], ["custom", "sft"], custom=True) == ["custom", "sft"]
    with pytest.raises(L.LadderError, match="custom is not a rung"):
        L.rungs(["prompt", "sft"], ["custom"])
    nothing = {"better": False, "decided": True, "rows": 40, "ci": (-0.1, 0.02)}
    said, new, stop = L.judge("sft", 0.5, nothing, "v1", None)  # no gain is reported; the climb goes on by default
    assert not new and not stop and "climbing on as planned" in said and "+0.020 on 40 dev rows" in said
    said, _, stop = L.judge("sft", 0.5, nothing, "v1", None, on_no_gain="stop")  # only when the agent asked
    assert stop and "as on_no_gain asked" in said


def test_the_dev_slice_is_stable_and_leaves_rows_to_train_on():
    ids = [f"r{i}" for i in range(100)]
    dev = L.dev_slice(ids)
    assert len(dev) == 30 and dev == L.dev_slice(list(reversed(ids)))  # defaulted: 25 pass/fail rows rarely decide
    assert len(L.dev_slice([f"r{i}" for i in range(400)])) == 100
    assert len(L.dev_slice([f"r{i}" for i in range(4000)])) == 100  # the default's cap: not 1,000 rows held out
    assert len(L.dev_slice(ids[:36])) == 24  # what is left after 12 to train on
    with pytest.raises(L.LadderError, match="too few to train on"):
        L.dev_slice(ids[:20])
    assert len(L.dev_slice(ids[:20], 15)) == 15  # the agent's size, as given
    assert len(L.dev_slice([f"r{i}" for i in range(4000)], 1000)) == 1000
    with pytest.raises(L.LadderError, match="no row to train on"):
        L.dev_slice(ids[:20], 20)


def test_the_goal_and_the_decisions():
    # the brief's structured target, never a number read from the words of done: "cut handling time 30%" or
    # "beat base by 5%" once became an absolute score the first rung met
    assert L.goal_from({"done": "80% exact match", "target": {"score": 0.8, "metric": "exact match"}}) == 0.8
    for done in ("cut handling time 30%", "beat base by 5%", "80% exact match on held-out", "mean score 0.85"):
        assert L.goal_from({"done": done}) is None, done
    assert L.goal_from(None) is None and L.goal_from({"target": {"score": True}}) is None
    noise = {"rows": 20, "delta": 0.02, "ci": [-0.05, 0.1], "better": False, "decided": False}
    flat = {"rows": 100, "delta": 0.0, "ci": [-0.03, 0.03], "better": False, "decided": True}
    gain = {"rows": 20, "delta": 0.3, "ci": [0.15, 0.45], "better": True, "decided": True}
    assert L.judge("prompt", 0.5, noise, "base", 0.9)[1:] == (False, False)  # a prompt rung never stops the climb
    assert L.judge("prompt", 0.5, flat, "base", 0.9)[1:] == (False, False)
    # too few dev rows to tell: undecided, and said so; the climb goes on instead of stopping on "no gain"
    said, new, stop = L.judge("sft", 0.5, noise, "v2", 0.9)
    assert (new, stop) == (False, False) and said.startswith("undecided against v2: 20 dev rows cannot tell")
    said, new, stop = L.judge("sft", 0.5, flat, "v2", 0.9)  # a gain of 5 points ruled out: decided, reported
    assert (new, stop) == (False, False) and said.startswith("no gain over v2")
    assert L.judge("sft", 0.5, flat, "v2", 0.9, on_no_gain="stop")[1:] == (False, True)
    assert L.judge("sft", 0.8, gain, "v2", 0.9)[1:] == (True, False)
    assert L.judge("sft", 0.95, gain, "v2", 0.9)[1:] == (True, True)
    assert not hasattr(L, "fits")  # money never decides whether a rung runs


def test_the_ladder_decides_by_the_gates_bar_which_has_no_hidden_size():
    """The ladder rules a rung out by the gate's bar: by default any gain beyond chance (no size floor), or the
    size a promote line named."""
    from opentrain.evals.rule import Rule
    from opentrain.recipes.ledger import paired

    ids = [f"r{i}" for i in range(100)]
    base = {i: float(n < 92) for n, i in enumerate(ids)}
    cand = {i: float(n < 94) for n, i in enumerate(ids)}  # two more rows right: +2 points
    vs = paired(cand, base)
    assert Rule().floor(0.92) == 0.0 and not vs["better"] and vs["ci"][1] > 0
    said, new, stop = L.judge("sft", 0.94, vs, "v1", None)
    assert not vs["decided"] and not stop and said.startswith("undecided")
    assert not paired(base, cand)["decided"]  # two rows lost on 100 rules nothing out
    worse = paired({i: float(n < 70) for n, i in enumerate(ids)}, base)  # 22 rows lost: a gain is ruled out
    assert worse["decided"] and L.judge("sft", 0.70, worse, "v1", None, on_no_gain="stop")[2]
    # a promote line that named its own size is the bar the ladder decides by too
    assert paired(cand, base, rule=Rule(min_gain=0.1, gain_set=True))["decided"]


# ---------------------------------------------------------------------- the ladder on a live server


def _provider(reflect: str):
    def fake(ref, messages, max_tokens, t0):
        """``fake/task`` answers right only when its system prompt says how; ``fake/reflect`` proposes ``reflect``."""
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = next(m["content"] for m in messages if m["role"] != "system")
        if ref == "fake/reflect":
            return Completion(text=f"```\n{reflect}\n```", seconds=0.0, cost=0.001)
        n = re.search(r"\d+", user)
        return Completion(text=f"yes-{n.group(0)}" if KEY in system and n else "no", seconds=0.0, cost=0.0001)
    return fake


def _trained(state, version, messages, max_tokens, timeout, t0, thinking, probe=True, sampling=None):
    """A version the fake trainer made: it learned the task."""
    n = re.search(r"\d+", messages[-1]["content"])
    return Completion(text=f"yes-{n.group(0)}", seconds=0.0, cost=0.0)


@pytest.fixture
def ladder(live, monkeypatch):
    pytest.importorskip("gepa")
    from opentrain.kernel.tools import ladder as ladder_tool

    monkeypatch.setenv("OPENTRAIN_FAKE_BACKEND", "1")
    monkeypatch.setenv("OPENTRAIN_MIN_HELDOUT", "5")
    monkeypatch.setattr(ladder_tool, "POLL", 0.05)
    monkeypatch.setattr(complete_mod, "_version", _trained)
    (live.proj / "Trainfile").write_text("trainer      fake\nbase model   Qwen/Qwen2.5-0.5B-Instruct\n")
    c = live.client(live.proj)
    rows = "".join(json.dumps({"question": f"item {i}", "answer": f"yes-{i}"}) + "\n" for i in range(80))
    c.post("/api/dataset/yn/upload", {"filename": "yn.jsonl", "content": rows})
    c.patch("/api/dataset/yn", {"grader": {"type": "exact"}})
    c.post("/api/outside/call", {"name": "trainer_set", "input": {"base_model": "Qwen/Qwen2.5-0.5B-Instruct"}})  # each chat picks its model
    project = live.hub.project(live.proj)
    sid = project.services["runner"].outside_session()

    def plan(kind: str, usd: float) -> None:
        _call(c, "plan_set", recipe="ladder", steps=[{"kind": kind, "label": f"{kind} on yn", "estimate_usd": usd}])
        c.post(f"/api/session/{sid}/plan/approve", {})

    return SimpleNamespace(c=c, project=project, sid=sid, plan=plan)


@pytest.fixture(autouse=True)
def no_reviews(monkeypatch):
    """The climb is under test here, not the data review that would hold its first call back (test_data_review)."""
    monkeypatch.setattr("opentrain.kernel.review.minutes", lambda project: 0.0)


def _call(c, tool, **inp):
    r = c.post("/api/outside/call", {"name": tool, "input": inp})
    assert not r["is_error"], r["output"]
    out = r["output"]
    return json.loads(out) if out.lstrip().startswith(("{", "[")) else out


def _climb(t, **inp):
    inp.setdefault("rungs", ["prompt", "gepa", "sft"])
    inp.setdefault("why", "few rows and a callable base: the prompt rungs first, then SFT")
    out = _call(t.c, "run", action="ladder", name="yn", model="fake/task", settings={"gepa": {"budget": 30,
                "reflection_model": "fake/reflect"}, **inp.pop("settings", {})}, **inp)
    jid = out.split("job ")[1].split(":")[0]
    job = json.loads(t.c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid,
                                                                                    "timeout": 120}})["output"])
    assert job["state"] == "succeeded", job
    return job["result"], jid


def _methods(t) -> list[str]:
    return [j.get("method") for j in t.project.store.find("job") if j.get("kind") == "train"]


def _said(t) -> list[str]:
    return [p.get("text") or "" for p in t.project.store.find("part", session_id=t.sid) if p.get("type") == "text"]


def test_the_ladder_stops_at_the_prompt_when_it_meets_the_goal(ladder, monkeypatch):
    monkeypatch.setattr(complete_mod, "_provider", _provider(KEY))
    ladder.plan("ladder", 2.0)
    res, jid = _climb(ladder, system=KEY, goal=0.9)
    assert res["winner"]["rung"] == "prompt" and res["stopped"] == "prompt meets the goal 0.9"
    assert "sft" not in _methods(ladder)  # nothing was trained
    by = {r["rung"]: r for r in res["rungs"]}
    assert by["base"]["score"] == 0.0 and by["prompt"]["score"] == 1.0 and by["prompt"]["vs"]["ci"][0] > 0
    h = res["heldout"]
    assert h["gate_would_pass"] and h["candidate_score"] == 1.0 and h["baseline_score"] == 0.0
    # decisions were made on training rows only, and only the winner and the base were scored on held-out rows
    from opentrain.evals.datasets import list_evals

    held = {e["target"] for e in list_evals(ladder.project.state, "yn") if e["split"] == "heldout"}
    assert held == {"fake/task", res["winner"]["version"]}
    # one plan step, its result read from the ladder's job; each rung in the ledger, out of the scoreboard
    step = next(s for s in _call(ladder.c, "plan_show")["steps"] if s["kind"] == "ladder")
    assert step["job_id"] == jid and {r["rung"] for r in step["rungs"]} >= {"base", "prompt", "gepa"}
    from opentrain.recipes import ledger

    dev = [r for r in ledger.rows_of(ladder.project.state) if r.get("ladder") == jid]
    assert {r["method"] for r in dev} == {"prompt", "gepa"} and all(r["split"] == "dev" for r in dev)
    assert "yn" not in ledger.scoreboard(ladder.project.state)
    # the rungs' own jobs did not each wake the chat: the ladder spoke for them
    assert not [s for s in _said(ladder) if s.startswith("Job ") and "(eval:" in s]
    assert any(s.startswith(f"Job {jid} (ladder") and "prompt meets the goal" in s for s in _said(ladder))


def test_the_ladder_climbs_to_sft_when_the_prompt_falls_short(ladder, monkeypatch):
    monkeypatch.setattr(complete_mod, "_provider", _provider("Be brief."))
    ladder.plan("ladder", 2.0)
    res, jid = _climb(ladder, system="Be brief.", goal=0.9, rungs=["prompt", "gepa", "sft"])
    by = {r["rung"]: r for r in res["rungs"]}
    assert by["prompt"]["decision"].startswith("within noise") and by["gepa"]["decision"].startswith("within noise")
    assert res["winner"]["rung"] == "sft" and by["sft"]["score"] == 1.0 and res["heldout"]["gate_would_pass"]
    assert _methods(ladder).count("sft") == 1
    # the SFT rung trained without the dev slice it was judged on
    dev = set(ladder.project.store.get("job", jid)["dev_ids"])
    sft = next(j for j in ladder.project.store.find("job") if j.get("method") == "sft")
    from opentrain.data.datasets import Datasets
    from opentrain.kernel.runspace import training_set

    rows = Datasets(ladder.project.state).rows("yn")
    trained = set(json.loads(training_set(ladder.project.state, sft["run_id"])[1].read_text())["rows"])
    assert sft["under"] == jid and len(dev) == len(L.dev_slice([r["id"] for r in rows])) and by["sft"]["rows"] == len(dev)
    assert not trained & dev and len(trained) == len(rows) - len(dev)
    # the agent was woken when the prompt rungs ended, with the table, before SFT started
    woke = [s for s in _said(ladder) if "starting sft" in s]
    assert len(woke) == 1 and "rung | version | dev score" in woke[0] and "within noise" in woke[0]


def test_the_ladder_climbs_to_a_rung_dearer_than_its_estimate(ladder, monkeypatch):
    from opentrain.recipes.backends.fake import FakeBackend

    monkeypatch.setattr(complete_mod, "_provider", _provider("Be brief."))
    monkeypatch.setattr(FakeBackend, "estimate", lambda self, spec: 5.0)
    ladder.plan("ladder", 1.0)
    res, _ = _climb(ladder, system="Be brief.", goal=0.9, rungs=["prompt", "gepa", "sft"])
    assert not res.get("stopped", "").startswith("sft is estimated") and "sft" in _methods(ladder)


def test_any_method_starts_when_planned_with_no_cheaper_one_first(ladder, monkeypatch):
    monkeypatch.setattr(complete_mod, "_provider", _provider(KEY))
    ladder.plan("train", 1.0)
    out = _call(ladder.c, "dataset_train", name="yn", method="rejection")  # the recipe is the reason: no skip_reason
    jid = re.search(r"job (\w+)", out).group(1)
    assert ladder.project.store.get("job", jid)["method"] == "rejection"


def test_a_climb_is_planned_by_the_agent_with_its_reasons(ladder, monkeypatch):
    monkeypatch.setattr(complete_mod, "_provider", _provider(KEY))
    ladder.plan("ladder", 2.0)

    def refused(**inp):
        r = ladder.c.post("/api/outside/call", {"name": "dataset_ladder", "input": {"name": "yn", "model": "fake/task",
                                                                                   **inp}})
        assert r["is_error"]
        return r["output"]

    assert "rungs" in refused(why="x")  # no default climb
    assert "say why these rungs (prompt, sft)" in refused(rungs=["prompt", "sft"], why=" ")
    assert '"stop", "continue"' in refused(rungs=["sft"], why="x", on_no_gain="maybe")
    assert "sft" not in _methods(ladder)
    res, jid = _climb(ladder, system=KEY, goal=0.9, rungs=["prompt"], why="the prompt may be enough")
    job = ladder.project.store.get("job", jid)
    assert job["planned"] == ["prompt"] and job["why"] == "the prompt may be enough" and job["on_no_gain"] == "continue"
    assert [r["rung"] for r in res["rungs"]] == ["base", "prompt"]


def test_a_ladder_on_tinker_or_runpod_prices_its_dev_evals(tmp_path):
    from opentrain.kernel.tools.data import usd_estimate

    for host in ("tinker", "runpod", "modal"):  # the prompt model there; an unpriced one stopped every rung
        assert (usd_estimate(tmp_path, f"{host}/Qwen/Qwen3-8B", 50) or 0) > 0
    assert usd_estimate(tmp_path, "tinker/someone/unlisted", 50) >= usd_estimate(tmp_path, "tinker/Qwen/Qwen3-8B", 50)


def test_a_prompt_only_ladder_is_not_stopped_by_checks_only_training_needs(ladder, monkeypatch):
    """A data recipe mixing in a dataset not imported yet, or a custom recipe, refused every ladder, though only
    the training rungs read the data recipe and the ladder names its own methods."""
    from opentrain.kernel.tools import data as D

    monkeypatch.setattr(complete_mod, "_provider", _provider(KEY))
    monkeypatch.setattr(D, "chat_training", lambda ctx: {"method": "custom", "design": "d1"})
    checked = []

    def unimported(ctx, name):
        checked.append(name)
        raise D.ToolError("Not started: other_set is not imported yet")

    monkeypatch.setattr(D, "refuse_unimported", unimported)
    ladder.plan("ladder", 2.0)
    res, _ = _climb(ladder, rungs=["prompt", "gepa"], system=KEY, goal=0.9)
    assert res["winner"]["rung"] == "prompt" and not checked
    r = ladder.c.post("/api/outside/call", {"name": "run", "input": {
        "action": "ladder", "name": "yn", "model": "fake/task", "rungs": ["prompt", "sft"], "why": "w"}})
    assert r["is_error"] and "not imported yet" in r["output"] and checked == ["yn"]


def _file_design(t, method: str = "custom", how: str = "its own NeMo script on one A100") -> None:
    """The chat's recipe as `recipe design` files it: the design itself, and the training recipe set from it."""
    from opentrain.recipes.recipe import intend

    pub = {"id": "d1", "kind": "dataset", "base_model": "Qwen/Qwen2.5-0.5B-Instruct", "how": how, "datasets": [],
           "data_recipe": {}, "training": {"method": method, "settings": {}, "why": "the paper's own method"}}
    t.project.store.update("session", t.sid, {"metadata": {"recipe_design": {"recipe": pub}}})
    intend(t.project, t.sid, "training", {"name": "d1", "method": method, "design": "d1"}, replace=True)


def test_a_custom_design_is_a_rung_run_as_its_own_command_and_scored_on_the_dev_slice(ladder, monkeypatch, tmp_path):
    """A custom design runs as the ladder's custom rung: its command gets the training rows without the dev slice,
    the weights it writes become a version scored on the same dev slice, and it runs even after a rung before it
    stopped the climb."""
    from opentrain.evals.registry import Registry
    from opentrain.kernel.tools import data as D
    from opentrain.kernel.tools import train as T

    monkeypatch.setattr(complete_mod, "_provider", _provider("Be brief."))
    _file_design(ladder)

    async def broken(ctx, name, **kw):
        raise RuntimeError("the trainer is down")

    registered = []

    def register(ctx, source, base_model=None, kind="auto", dataset=None, data=None):
        registered.append((source, dataset))
        return {"version": Registry(ctx.project.state).add(run_id=None, base_model="Qwen/Qwen2.5-0.5B-Instruct",
                                                           backend="fake", checkpoint=source, dataset=dataset).version}

    monkeypatch.setattr(D, "dataset_train", broken)
    monkeypatch.setattr(T, "version_register", register)
    ladder.plan("ladder", 2.0)
    r = ladder.c.post("/api/outside/call", {"name": "dataset_ladder", "input": {
        "name": "yn", "model": "fake/task", "rungs": ["sft", "custom"], "why": "w"}})
    assert r["is_error"] and "settings.custom {command" in r["output"] and "NeMo script" in r["output"]
    seen = tmp_path / "rows.jsonl"
    res, jid = _climb(ladder, rungs=["sft", "custom"], why="SFT as the bar, then the designed method",
                      settings={"custom": {"command": f'cp "$OPENTRAIN_LADDER_TRAIN" {seen}', "weights": "me/lora"}})
    by = {r["rung"]: r for r in res["rungs"]}
    assert by["sft"]["decision"].startswith("failed") and "custom, the filed design's rung, still runs" in \
        by["sft"]["decision"]
    assert by["custom"]["score"] == 1.0 and res["winner"]["rung"] == "custom" and registered == [("me/lora", "yn")]
    dev = set(ladder.project.store.get("job", jid)["dev_ids"])
    trained = {json.loads(line)["id"] for line in seen.read_text().splitlines()}
    from opentrain.data.datasets import Datasets

    rows = Datasets(ladder.project.state).rows("yn")
    assert by["custom"]["rows"] == len(dev) and not trained & dev and len(trained) == len(rows) - len(dev)
    cmd = next(j for j in ladder.project.store.find("job") if j.get("kind") == "command")
    assert cmd["under"] == jid and cmd["id"] in by["custom"]["jobs"]
    assert ladder.project.store.get("job", jid)["designed"] == "custom"


def test_the_custom_rung_trains_on_decontaminated_rows_and_declares_them_to_the_gate(ladder, monkeypatch, tmp_path):
    """The custom rung's rows go through the held-out overlap check a built-in rung's data recipe runs: a near copy
    of a held-out row is dropped before the script runs, the table says how many went, and the file it read is
    declared with the version, so the gate checks the held-out rows against it (not "trained outside OpenTrain,
    unknown")."""
    from opentrain.data.datasets import Datasets, prompt_text
    from opentrain.evals import graders
    from opentrain.evals.registry import Registry
    from opentrain.kernel.tools import data as D
    from opentrain.kernel.tools import train as T
    from opentrain.recipes.service import _freeze_declared

    monkeypatch.setattr(complete_mod, "_provider", _provider("Be brief."))
    # rows this long are scored by a judge: a fake one (exact match), so no judge model needs to be installed
    monkeypatch.setattr(graders, "_judge", lambda spec, prompt, answer, reference, thr, default_model: graders.Grade(
        float((answer or "").strip() == (reference or "").strip()),
        (answer or "").strip() == (reference or "").strip(), ""))
    _file_design(ladder)
    ds = Datasets(ladder.project.state)
    rows = [{"question": f"item {i}: " + " ".join(f"word{i}x{j}" for j in range(16)), "answer": f"yes-{i}"}
            for i in range(80)]
    ds.add("long", rows, heldout=0.3)
    ladder.c.patch("/api/dataset/long", {"grader": {"type": "exact"}})  # graded here, not by a judge model CI lacks
    held = ds.heldout_rows("long")[:12]  # enough that some fall outside the dev slice, whatever its hash
    near = ds.add("long", [{"question": prompt_text(r) + " Please be quick about it.", "answer": "yes-0"}
                           for r in held], heldout=0.0)
    copies = {r["id"] for r in ds.rows("long") if r["messages"][0]["content"].endswith("quick about it.")}
    assert len(copies) == 12, near
    versions = []

    def register(ctx, source, base_model=None, kind="auto", dataset=None, data=None):
        found = {"kind": "adapter", "source": source, "data": _freeze_declared(ctx.project.state, data)}
        v = Registry(ctx.project.state).add(run_id=None, base_model="Qwen/Qwen2.5-0.5B-Instruct", backend="fake",
                                            checkpoint=source, dataset=dataset, origin=found)
        versions.append(v.version)
        return {"version": v.version}

    monkeypatch.setattr(T, "version_register", register)
    ladder.plan("ladder", 2.0)
    seen = tmp_path / "rows.jsonl"
    out = _call(ladder.c, "run", action="ladder", name="long", model="fake/task", rungs=["custom"], why="the design",
                settings={"custom": {"command": f'cp "$OPENTRAIN_LADDER_TRAIN" {seen}', "weights": "me/lora"}})
    jid = out.split("job ")[1].split(":")[0]
    job = json.loads(ladder.c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid,
                                                                                         "timeout": 120}})["output"])
    assert job["state"] == "succeeded", job
    dev = set(ladder.project.store.get("job", jid)["dev_ids"])
    dropped = copies - dev
    assert dropped  # a near copy outside the dev slice, which only decontamination keeps out
    trained = {json.loads(line)["id"] for line in seen.read_text().splitlines()}
    assert not trained & copies and len(trained) == len(ds.rows("long")) - len(dev) - len(dropped)
    custom = next(r for r in job["result"]["rungs"] if r["rung"] == "custom")
    assert f"{len(dropped)} overlapping held-out rows" in custom["note"]
    v = Registry(ladder.project.state).get(versions[0])
    why, note, _ = D.judged_elsewhere(ladder.project.state, v, "long")
    assert why is None and "checked against the training files declared" in note
    # the gate reads the declared file: the near copies in it are left out of both sides
    leaky = tmp_path / "leaky.jsonl"
    leaky.write_text(seen.read_text() + "".join(json.dumps(r) + "\n" for r in ds.rows("long") if r["id"] in copies))
    v2 = Registry(ladder.project.state).add(run_id=None, base_model="Qwen/Qwen2.5-0.5B-Instruct", backend="fake",
                                            checkpoint="me/lora2", dataset="long", origin={
                                                "kind": "adapter", "data": _freeze_declared(ladder.project.state,
                                                                                            [str(leaky)])})
    assert D.judged_elsewhere(ladder.project.state, v2, "long")[2] >= copies & set(ds.heldout_ids("long"))


def test_the_custom_rungs_settings_are_checked_whole_before_any_rung_spends(ladder, monkeypatch):
    """A custom rung's settings that its command job or its registration would refuse are refused when the ladder
    starts, not after the rungs before it spent."""
    _file_design(ladder)
    ladder.plan("ladder", 2.0)
    for custom, said in (({"command": "true", "weights": "not a repo"}, "neither a Hugging Face repo"),
                         ({"command": "true", "weights": "me/lora", "kind": "merged"}, "kind is auto"),
                         ({"command": "true", "weights": "me/lora", "workdir": "nowhere"}, "no such directory"),
                         ({"command": "true", "weights": "me/lora", "progress_regex": "("}, "settings.custom"),
                         ({"command": "true", "weights": "me/lora", "epochs": 2}, "not epochs")):
        r = ladder.c.post("/api/outside/call", {"name": "dataset_ladder", "input": {
            "name": "yn", "model": "fake/task", "rungs": ["sft", "custom"], "why": "w", "settings": {"custom": custom}}})
        assert r["is_error"] and said in r["output"], (custom, r["output"])
    assert not [j for j in ladder.project.store.find("job") if j.get("kind") in ("ladder", "train", "command")]


def test_a_custom_rungs_graph_that_cannot_be_drawn_never_stops_the_climb(ladder):
    _file_design(ladder)
    ladder.plan("ladder", 2.0)
    r = ladder.c.post("/api/outside/call", {"name": "dataset_ladder", "input": {
        "name": "yn", "model": "fake/task", "rungs": ["custom"], "why": "w",
        "settings": {"custom": {"command": "true", "weights": "me/lora", "view": [{"kind": "line"}]}}}})
    assert not r["is_error"], r["output"]
    assert "The custom rung's graphs: not drawn: view[0]: line needs x and y" in r["output"]


def test_the_plan_records_how_it_differs_from_the_filed_design(ladder, monkeypatch):
    """Set against a custom design, a plan that trains plain SFT shows the difference and the reason on the plan
    the person approves; a ladder with the custom rung, or a command step that runs the method, does not."""
    _file_design(ladder)
    out = _call(ladder.c, "plan_set", recipe="d1", steps=[{"kind": "train", "label": "SFT", "method": "sft",
                                                           "estimate_usd": 1.0}], differs_why="the script needs a GPU")
    assert out["differs"] == {"items": [{"part": "method", "design": "custom", "plan": "sft"}],
                              "why": "the script needs a GPU"}
    assert not out["approved"]  # recorded, not refused
    again = _call(ladder.c, "plan_set", recipe="d1", steps=[{"kind": "train", "label": "SFT", "method": "sft",
                                                             "estimate_usd": 1.0}])
    assert again["differs"]["why"] == "the script needs a GPU"  # the same difference keeps its reason
    for steps in ([{"kind": "ladder", "label": "climb", "rungs": ["sft", "custom"], "estimate_usd": 1.0}],
                  [{"kind": "command", "label": "its script", "implements": ["method"], "estimate_usd": 1.0}]):
        assert "differs" not in _call(ladder.c, "plan_set", recipe="d1", steps=steps)
    _call(ladder.c, "plan_set", recipe="d1", steps=[{"kind": "command", "label": "data prep", "implements": "data",
                                                     "estimate_usd": 1.0}])
    shown = _call(ladder.c, "plan_show")
    assert shown["differs"]["items"][0]["part"] == "method" and shown["steps"][0]["implements"] == ["data"]
    from opentrain.kernel.autonomy import differs_line

    assert "method: custom in the design" in differs_line(ladder.project, ladder.sid)


def test_on_a_frozen_test_the_ladder_scores_its_winner_on_practice_and_leaves_the_final_alone(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from opentrain.data import datasets as dsm
    from opentrain.evals import frozen
    from opentrain.kernel.tool import ToolResult
    from opentrain.kernel.tools import data as D
    from opentrain.kernel.tools import ladder as LT

    state = tmp_path / "state"
    ds = dsm.Datasets(state)
    ds.add("t", [{"prompt": f"q {i}", "completion": f"a {i}"} for i in range(6)], heldout=1.0)
    ds.update_meta("t", grader={"type": "exact"})
    frozen.freeze(state, tmp_path, "t")
    calls = []

    def dataset_eval(ctx, name, model, split=None, **kw):
        calls.append((model, split, kw))
        frozen.score_predictions(state, tmp_path, name, {}, which="practice", label=model)
        return ToolResult("started", metadata={"job_id": f"job_{model}"})

    monkeypatch.setattr(D, "dataset_eval", dataset_eval)
    climb = SimpleNamespace(ctx=SimpleNamespace(project=SimpleNamespace(state=state)), name="t", pm="modal/base",
                            wait=lambda jid: None, clear=lambda: None)
    climb.eval = lambda name, model, **kw: LT._Climb.eval(climb, name, model, **kw)
    climb.practice = lambda v: LT._Climb.practice(climb, v)
    out = LT._Climb.heldout(climb, "v3")
    assert [(m, s) for m, s, _ in calls] == [("v3", "practice"), ("modal/base", "practice")]
    assert out["practice"] and out["candidate_score"] == 0.0 and frozen.final_of(state, "t") is None


@pytest.mark.parametrize("then", ["write", "cancel", "mode off"])
def test_a_ladder_starts_no_rung_after_the_persons_stop_until_they_write(ladder, monkeypatch, then):
    """The base was scored when they pressed Stop, and SFT started all the same."""
    from opentrain.kernel import autonomy

    autonomy.set_mode(ladder.project, ladder.sid, True)
    monkeypatch.setattr(complete_mod, "_provider", _provider("Be brief."))
    ladder.plan("ladder", 2.0)
    jobs, store = ladder.project.services["jobs"], ladder.project.store
    report = jobs.report

    def stop(job_id, text):
        report(job_id, text)
        if not store.get("session", ladder.sid)["metadata"].get("auto_held"):
            ladder.project.services["runner"].hold(ladder.sid)

    monkeypatch.setattr(jobs, "report", stop)
    out = _call(ladder.c, "run", action="ladder", name="yn", model="fake/task", rungs=["sft"], why="w")
    jid = out.split("job ")[1].split(":")[0]

    def until(fn):
        end = time.time() + 60
        while not fn():
            assert time.time() < end
            time.sleep(0.05)

    until(lambda: store.get("session", ladder.sid)["metadata"].get("auto_held"))
    if then == "mode off":  # no go-ahead for what the mode had approved
        autonomy.set_mode(ladder.project, ladder.sid, False)
    time.sleep(1.5)
    j = jobs.get(jid)
    assert _methods(ladder) == [] and j["state"] == "running" and "waiting" in j["detail"]
    if then == "cancel":
        jobs.cancel(jid)
        until(lambda: jobs.get(jid)["state"] == "cancelled")
        assert _methods(ladder) == []
        return
    monkeypatch.setattr(jobs, "report", report)
    ladder.project.services["runner"].person_wrote(ladder.sid)
    until(lambda: jobs.get(jid)["state"] not in ("running", "queued"))
    done = jobs.get(jid)
    assert done["state"] == "succeeded" and _methods(ladder) == ["sft"]
    assert [r["rung"] for r in done["result"]["rungs"]] == ["base", "sft"]  # the base was not scored again


def test_a_ladder_the_person_approves_after_their_stop_with_the_mode_off_runs(ladder, monkeypatch):
    from opentrain.kernel import autonomy

    monkeypatch.setattr(complete_mod, "_provider", _provider("Be brief."))
    autonomy.set_mode(ladder.project, ladder.sid, True)
    ladder.project.services["runner"].hold(ladder.sid)
    autonomy.set_mode(ladder.project, ladder.sid, False)
    ladder.plan("ladder", 2.0)
    out = _call(ladder.c, "run", action="ladder", name="yn", model="fake/task", rungs=["sft"], why="w")
    jid, jobs = out.split("job ")[1].split(":")[0], ladder.project.services["jobs"]
    end = time.time() + 30
    while jobs.get(jid)["state"] in ("running", "queued") and time.time() < end:
        time.sleep(0.05)
    state = jobs.get(jid)["state"]
    jobs.cancel(jid)
    assert state == "succeeded" and _methods(ladder) == ["sft"]
