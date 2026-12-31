"""Training runs (``kernel.training_runs``): which jobs belong together, what a script says it made, and whether a
run's model beat the base. The shapes are those of real jobs; nothing here is told from a title."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from opentrain.kernel import training_runs as tr
from opentrain.kernel.store import Store


@pytest.fixture
def project(tmp_path):
    p = SimpleNamespace(state=tmp_path / "state", directory=tmp_path)
    p.state.mkdir()
    p.store = Store(p.state)
    p.sid = p.store.create("session", {"title": "Goal"})["id"]
    p.clock = 1000.0
    yield p
    p.store.close()


def job(p, kind="train", state="succeeded", **extra):
    p.clock += 100
    extra = {"backend_job": f"run-{int(p.clock)}", "base_model": "org/base", "dataset": "rows", "method": "sft",
             **extra} if kind == "train" else extra
    return p.store.create("job", {"session_id": p.sid, "kind": kind, "title": kind, "state": state, "cost_usd": 1.0,
                                  "time": {"created": p.clock, "started": p.clock, "ended": p.clock + 50}, **extra})


def shape(p):
    """Each run as its jobs' ids, oldest run first."""
    return [[j["id"] for j in r["jobs"]] for r in reversed(tr.runs(p)["runs"])]


def test_a_smoke_run_and_its_full_run_are_one_training_run(project):
    a, b = job(project, smoke=True), job(project)
    assert shape(project) == [[a["id"], b["id"]]]
    run = tr.runs(project)["runs"][0]
    assert run["main_job"] == b["id"] and run["cost_usd"] == 2.0 and run["state"] == "trained"


def test_a_crashed_run_carried_on_from_what_it_saved_is_the_same_run(project):
    wrote = {"places": [{"folder": "/private/tmp/w/out", "files": [{"path": "step_40.pt"}]}]}
    a = job(project, "command", "failed", method="grpo", wrote=wrote)
    b = job(project, "command", method="grpo", lineage={"inputs": [{"path": "/tmp/w/out/step_40.pt"}]})
    assert shape(project) == [[a["id"], b["id"]]]
    assert "step_40.pt" in tr.runs(project)["runs"][0]["jobs"][1]["why"]


def test_training_on_from_a_finished_model_is_a_new_run_that_names_the_first(project):
    a = job(project)
    b = job(project, settings={"from": a["backend_job"]})
    runs = {r["main_job"]: r for r in tr.runs(project)["runs"]}
    assert len(runs) == 2 and runs[b["id"]]["parent"] == runs[a["id"]]["id"]


def test_a_script_that_carries_on_from_a_run_has_that_runs_base_not_the_old_recipes(project):
    """Preference training on a Gemma model said "Qwen", the model of the recipe the chat had moved on from."""
    a = job(project, base_model="google/gemma-4-12B-it")
    b = job(project, "command", method="dpo", design_base_model="Qwen/Qwen3.5-4B", lineage={"from": a["backend_job"]}, settings={"from": a["backend_job"]})
    runs = {r["main_job"]: r for r in tr.runs(project)["runs"]}
    assert runs[b["id"]]["parent"] == runs[a["id"]]["id"]
    assert runs[b["id"]]["base_model"] == "google/gemma-4-12B-it"


def test_the_same_call_after_a_failure_is_a_retry_and_after_a_success_a_new_run(project):
    a, b = job(project, state="failed", fingerprint="f"), job(project, fingerprint="f")
    c = job(project, fingerprint="f")
    assert shape(project) == [[a["id"], b["id"]], [c["id"]]]


def test_a_job_that_scores_two_runs_is_in_both_and_its_cost_is_counted_once(project):
    a, b = job(project), job(project)
    job(project, "command", command=f"python score.py {a['backend_job']} {b['backend_job']}")
    runs = tr.runs(project)["runs"]
    assert [len(r["jobs"]) for r in runs] == [2, 2] and sum(r["cost_usd"] for r in runs) == 3.0
    assert all(r["jobs"][1]["shared"] for r in runs)


def test_work_that_names_no_run_is_other_work_whatever_its_title_says(project):
    a = job(project)
    b = job(project, "command", title=f"Score the model from {a['title']} rows")
    out = tr.runs(project)
    assert [o["id"] for o in out["other"]] == [b["id"]] and len(out["runs"][0]["jobs"]) == 1


def test_the_run_written_at_the_end_is_the_one_worked_out_before_and_outlives_a_new_plan(project):
    a, b = job(project, state="failed", plan_step_id="s1"), job(project, plan_step_id="s1")
    before = shape(project)
    assert before == [[a["id"], b["id"]]]
    for j in (a, b):
        tr.stamp(project, j["id"])
    assert shape(project) == before
    project.store.update("job", b["id"], {"plan_step_id": "another"})  # the plan moved on
    assert shape(project) == before
    assert project.store.get("job", b["id"])["run_links"][0]["run"] == tr.runs(project)["runs"][0]["id"]


def script(p, tmp_path, body, **extra):
    out = tmp_path / f"out{p.clock}"
    out.mkdir()
    if body is not None:
        (out / "outputs.json").write_text(body if isinstance(body, str) else json.dumps(body))
    return job(p, "command", method="dpo", outputs=str(out), workdir=str(tmp_path), **extra), out


def test_what_a_script_says_it_made_shows_with_its_score_marked_as_its_own(project, tmp_path):
    (tmp_path / "adapter").mkdir()
    j, _ = script(project, tmp_path, {"model": "adapter", "base_model": "org/base", "dataset": "gone.jsonl",
                                      "scores": [{"metric": "accuracy", "value": 0.7, "base": 0.5}, {"metric": "x", "value": "high"}]})
    run = tr.runs(project)["runs"][0]
    assert [m["name"] for m in run["models"]] == [str((tmp_path / "adapter").resolve())]
    assert run["data"] == []  # the file is not there, so it is not claimed
    assert run["score"] is None and [s["value"] for s in run["own_scores"]] == [0.7]
    assert "not checked by OpenTrain" in tr.said(run)
    assert tr.unrecorded(j) == ""


def test_outputs_written_after_the_job_ended_still_count_and_a_broken_file_hides_nothing(project, tmp_path):
    j, out = script(project, tmp_path, None)
    assert "outputs.json" in tr.unrecorded(j)
    tr.stamp(project, j["id"])
    (out / "outputs.json").write_text("{not json")
    assert len(tr.runs(project)["runs"]) == 1 and "outputs.json" in tr.unrecorded(j)
    (out / "outputs.json").write_text(json.dumps({"model": "tinker://run/1"}))
    assert [m["name"] for m in tr.runs(project)["runs"][0]["models"]] == ["tinker://run/1"]


def score(p, name, target, good, n=40, higher=True, **extra):
    d = p.state / "evals"
    d.mkdir(exist_ok=True)
    rows = [{"id": str(i), "score": float(i < good)} for i in range(n)]
    (d / f"{name}.json").write_text(json.dumps({
        "id": name, "dataset": "test", "split": "heldout", "slice": "final", "target": target, "time": p.clock,
        "grader": {"type": "exact"}, "rows": rows,
        "summary": {"mean_score": good / n, "graded": n, "metric": "accuracy", "higher_is_better": higher}, **extra}))


@pytest.mark.parametrize(("good", "higher", "verdict"), [
    (36, True, "better"), (36, False, "worse"), (11, True, "unclear"), (0, True, "worse")])
def test_better_means_clearly_better_than_the_base_on_the_same_test(project, good, higher, verdict):
    job(project, declared={"model": "mine"})
    score(project, "eval_1", "org/base", 10, higher=higher)
    score(project, "eval_2", "mine", good, higher=higher)
    run = tr.runs(project)["runs"][0]
    assert run["state"] == "scored" and run["score"]["verdict"] == verdict and run["score"]["base"] == 0.25


def test_a_base_scored_on_another_test_is_not_compared_with(project):
    job(project, declared={"model": "mine"})
    score(project, "eval_1", "org/base", 10, heldout_sha="other rows")
    score(project, "eval_2", "mine", 36)
    assert tr.runs(project)["runs"][0]["score"]["verdict"] == "no_base"


def test_evaluations_put_models_side_by_side_only_on_the_same_test(project):
    from opentrain.server.training_routes import _evaluations

    job(project, declared={"model": "mine"})
    score(project, "eval_1", "org/base", 10, untrained=True)
    score(project, "eval_2", "mine", 36)
    score(project, "eval_3", "mine", 5, heldout_sha="other rows")
    tests = _evaluations(project)
    assert [[m["name"] for m in t["models"]] for t in tests] == [["mine"], ["mine", "org/base"]]
    mine = tests[1]["models"][0]
    assert mine["verdict"] == "better" and mine["run"] == tr.runs(project)["runs"][0]["id"]


def test_only_the_model_the_run_started_from_is_its_base(project):
    job(project, declared={"model": "mine"})
    score(project, "eval_1", "org/base", 30, untrained=True)
    score(project, "eval_2", "mine", 10, untrained=True)  # a script's model is marked untrained too
    score(project, "eval_3", "mine", 18, untrained=True)
    score(project, "eval_4", "other/tiny", 4, untrained=True)
    s = tr.runs(project)["runs"][0]["score"]
    assert s["base"] == 0.75 and s["verdict"] != "better" and s["model"] == "mine"


def test_an_eval_of_another_model_is_never_this_runs_score(project):
    a, b = job(project, declared={"model": "mA"}), job(project, declared={"model": "mB"})
    score(project, "eval_1", "org/base", 4)
    score(project, "eval_2", "mB", 36)
    job(project, "command", command=f"score {a['backend_job']} {b['backend_job']}", result={"eval": "eval_2"})
    job(project, "command", command=f"score {a['backend_job']}", result={"eval": "eval_1"})
    runs = {r["main_job"]: r for r in tr.runs(project)["runs"]}
    assert runs[a["id"]]["score"] is None and runs[b["id"]]["score"]["verdict"] == "better"


def test_scores_on_different_rows_are_different_tests(project):
    job(project, declared={"model": "m1"})
    job(project, declared={"model": "m2"})
    score(project, "eval_1", "m1", 30)
    score(project, "eval_2", "m2", 36, heldout_sha="other rows")
    a, b = (r["score"]["test"] for r in tr.runs(project)["runs"])
    assert a != b


def test_a_ladders_cost_is_not_counted_on_top_of_its_jobs(project):
    top = job(project, "ladder", method="sft")
    project.store.update("job", top["id"], {"cost_usd": 3.0})
    for _ in range(3):
        job(project, under=top["id"])
    assert tr.runs(project)["runs"][0]["cost_usd"] == 3.0


def test_a_path_that_cannot_be_read_is_missing_and_breaks_no_page(project, tmp_path, monkeypatch):
    from pathlib import Path

    script(project, tmp_path, {"model": "/root/out/model"})
    real = Path.exists
    def exists(self, **kw):
        if str(self).startswith("/root"):
            raise PermissionError(13, "denied")
        return real(self, **kw)
    monkeypatch.setattr(Path, "exists", exists)
    assert tr.runs(project)["runs"][0]["models"] == []


def test_a_full_run_joins_the_smoke_run_with_its_own_settings_and_scripts_that_say_nothing_stay_apart(project):
    s1, s2 = job(project, smoke=True, settings={"lr": 1}), job(project, smoke=True, settings={"lr": 2})
    f1, f2 = job(project, settings={"lr": 1}), job(project, settings={"lr": 2})
    a = job(project, "command", method="grpo", smoke=True, plan_step_id="s1")
    b = job(project, "command", method="grpo", plan_step_id="s9")
    assert shape(project) == [[s1["id"], f1["id"]], [s2["id"], f2["id"]], [a["id"]], [b["id"]]]


LOSS = {"loss": 0.12, "curve": [[0.1, 0.3, {"step": 1}], [0.5, 0.12, {"step": 5}]], "loss_readings": 2}


@pytest.mark.parametrize("phase", [None, "sft", "grpo", "epoch", "train"])
def test_a_script_that_reports_a_loss_over_and_over_is_a_run_whatever_it_calls_its_phase(project, phase):
    """A chat trained a router four times and its page showed only the one started with a method."""
    old = job(project, "command", **LOSS, **({"steps_seen": {"declared": True, "phase": phase}} if phase else {}))
    job(project, "command", loss=0.4, curve=[[0.0, 0.4]], loss_readings=1, steps_seen={"declared": True, "phase": "pretrained-eval"})
    assert shape(project) == [[old["id"]]]


def test_work_that_read_what_a_run_wrote_is_tied_to_that_run(project):
    """What a run wrote and what a job was given are the record: a file, or the folder it is in. A command that only mentions the folder (to list or copy it) is not one."""
    cwd = str(project.directory / "router")

    def read(*paths):
        return {"lineage": {"inputs": [{"path": f"{cwd}/{p}"} for p in paths]}}

    def wrote(folder, path):
        return {"wrote": {"places": [{"folder": f"{cwd}/{folder}", "files": [{"path": path}]}]}}

    v3 = job(project, "command", workdir=cwd, output_dir=f"{cwd}/runs/v3", command="python modal_train.py v3",
             **wrote("runs/v3", "adapter/a.bin"), **LOSS)
    v4 = job(project, "command", workdir=cwd, output_dir="runs/v4", method="sft", **read("runs/v3/adapter"),
             **wrote("runs/v4", "a.bin"), **LOSS)
    score = job(project, "command", workdir=cwd, command="python score.py", **read("runs/v4/a.bin", "runs/v3"))
    job(project, "command", workdir=cwd, command="ls runs/v3; cp -r runs/v4 /tmp/x", **read("runs/v33/a.bin", "rows.jsonl", "runs"))
    assert shape(project) == [[v3["id"], score["id"]], [v4["id"], score["id"]]]
    runs = {r["main_job"]: r for r in tr.runs(project)["runs"]}
    assert runs[v4["id"]]["parent"] == runs[v3["id"]]["id"]


def _place(folder, *paths, **more):
    return {"folder": str(folder), "files": [{"path": p} for p in paths], **more}


def _reads(*paths):
    return {"lineage": {"inputs": [{"path": str(p)} for p in paths]}}


@pytest.mark.parametrize("record", ["none", "cut short", "still running"])
def test_a_run_whose_files_are_not_all_on_record_keeps_the_work_done_on_its_saves(project, record):
    """Its record cannot say it did not write the file, so a file where it saves is its own; never what it was started on."""
    exp = project.directory / "exp"
    wrote = {"none": {}, "still running": {}, "cut short": {"wrote": {"places": [_place(exp, "a.txt", cut_short_at=20000)]}}}
    a = job(project, "command", "running" if record == "still running" else "failed", workdir=str(project.directory),
            output_dir="exp", method="sft", **wrote[record], **_reads(exp / "data" / "train.jsonl"))
    score = job(project, "command", command="python score.py", **_reads(exp / "step_40.pt"))
    count = job(project, "command", command="wc -l", **_reads(exp / "data" / "train.jsonl", exp / "data"))
    on = job(project, "command", workdir=str(project.directory), output_dir="exp2", method="sft", **_reads(exp / "step_40.pt"))
    got = tr.runs(project)
    assert count["id"] in json.dumps(got["other"]) and score["id"] not in json.dumps(got["other"])
    if record == "still running":  # it is not over, so this is a run of its own that came from it
        assert shape(project) == [[a["id"], score["id"]], [on["id"]]]
        assert got["runs"][0]["parent"] == got["runs"][1]["id"]
    else:
        assert shape(project) == [[a["id"], score["id"], on["id"]]]


def test_a_file_is_the_runs_that_wrote_it_when_jobs_ran_side_by_side(project):
    """Each job's record holds what changed in the shared working folder while it ran, the other's files too."""
    cwd = project.directory
    both = [_place(cwd, "exp1/final.pt", "exp2/final.pt", "pairs.jsonl")]
    a, b = (job(project, "command", workdir=str(cwd), output_dir=f"exp{i}", method="sft", wrote={"places": both},
                time={"created": 10.0 + i, "started": 10.0 + i, "ended": 50.0}) for i in (1, 2))
    job(project, "command", command="python prep.py", workdir=str(cwd), wrote={"places": [_place(cwd, "pairs.jsonl")]},
        time={"created": 13.0, "started": 13.0, "ended": 20.0})
    at = {"time": {"created": 60.0, "started": 60.0, "ended": 61.0}}
    one = job(project, "command", command="python score.py", **_reads(cwd / "exp1" / "final.pt"), **at)
    two = job(project, "command", command="python score.py", **_reads(cwd / "exp2" / "final.pt"), **at)
    rows = job(project, "command", command="wc -l pairs.jsonl", **_reads(cwd / "pairs.jsonl"), **at)
    assert shape(project) == [[a["id"], one["id"]], [b["id"], two["id"]]]
    assert rows["id"] in json.dumps(tr.runs(project)["other"])


def _ran(start, end):
    return {"time": {"created": start, "started": start, "ended": end}}


def test_a_training_given_no_folder_keeps_its_saves_whatever_ran_beside_it(project):
    """A sleep or a row count beside it has its files on record too; only a second such training leaves it open whose they are."""
    cwd = project.directory
    here = {"workdir": str(cwd), "wrote": {"places": [_place(cwd, "ckpt/final.pt")]}}
    a = job(project, "command", method="sft", **here, **_ran(10.0, 50.0))
    slept = job(project, "command", command="sleep 40", **here, **_ran(20.0, 60.0))
    foldered = job(project, "command", method="sft", output_dir="exp2", **here, **_ran(30.0, 60.0))
    score = job(project, "command", command="python score.py", **_reads(cwd / "ckpt" / "final.pt"), **_ran(70.0, 71.0))
    on = job(project, "command", method="sft", workdir=str(cwd), **_reads(cwd / "ckpt" / "final.pt"), **_ran(80.0, 90.0))
    assert shape(project) == [[a["id"], score["id"]], [foldered["id"]], [on["id"]]]
    got = tr.runs(project)
    assert {r["main_job"]: r["parent"] for r in got["runs"]}[on["id"]] == next(
        r["id"] for r in got["runs"] if r["main_job"] == a["id"])
    assert [o["id"] for o in got["other"]] == [slept["id"]]

    job(project, "command", method="sft", **here, **_ran(12.0, 50.0))
    assert score["id"] in json.dumps(tr.runs(project)["other"])


def test_a_file_written_again_by_a_later_training_is_the_later_ones(project):
    cwd = project.directory
    here = {"workdir": str(cwd), "wrote": {"places": [_place(cwd, "out/final.pt")]}}
    a = job(project, "command", method="sft", output_dir="out", **here, **_ran(10.0, 20.0))
    b = job(project, "command", method="sft", **here, **_ran(30.0, 40.0))
    score = job(project, "command", command="python score.py", **_reads(cwd / "out" / "final.pt"), **_ran(50.0, 51.0))
    assert shape(project) == [[a["id"]], [b["id"], score["id"]]]


def test_a_second_training_into_the_same_folder_did_not_come_from_the_first(project):
    cwd = str(project.directory)
    for _ in range(2):
        job(project, "command", workdir=cwd, output_dir="out", method="sft", command="python train.py --out out")
    job(project, "command", workdir=cwd, output_dir=".", method="dpo", command="python other.py")
    job(project, "command", workdir=cwd, lineage={"inputs": [{"path": f"{cwd}/data/a.jsonl"}]})  # not in "." the run's folder
    assert [(len(r["jobs"]), r["parent"]) for r in tr.runs(project)["runs"]] == [(1, None)] * 3


def test_data_kept_in_a_runs_folder_is_not_what_the_run_made(live):
    """Through the launcher: only what a run wrote ties other work to it, whoever put the other files in its folder."""
    from harness import NO_GRAPH

    c = live.client(live.proj)
    (live.proj / "exp" / "data").mkdir(parents=True)
    (live.proj / "exp" / "data" / "train.jsonl").write_text("{}\n")
    os.utime(live.proj / "exp" / "data" / "train.jsonl", (1, 1))  # there long before: a file seconds old may be a job's own
    (live.proj / "fit.py").write_text(
        "import sys\nopen(sys.argv[1] + '/step_40.pt', 'w').write('x')\n"
        "for i in (1, 2, 3):\n    print(f'OPENTRAIN_METRIC step={i} total=3 loss={1 / i:.3f}', flush=True)\n"
        "sys.exit(int(sys.argv[2]))\n")

    def run(command, reads, state="succeeded", **more):
        r = c.post("/api/outside/call", {"name": "job_command", "input": {
            "view": NO_GRAPH, "title": command, "command": command, "inputs": reads, **more}})
        assert not r["is_error"], r["output"]
        job_id = r["output"].split("run ")[1].split(" ")[0]
        done = c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": job_id, "timeout": 30}})
        assert json.loads(done["output"])["state"] == state
        return job_id

    a = run("python3 fit.py exp 1", ["exp/data/train.jsonl"], "failed", output_dir="exp", method="sft")
    (live.proj / "exp" / "pairs.jsonl").write_text("{}\n")  # put there after it
    (live.proj / "exp2").mkdir()
    b = run("python3 fit.py exp2 0", ["exp/data", "exp/pairs.jsonl"], output_dir="exp2", method="dpo")
    count = run("wc -l exp/data/train.jsonl exp/pairs.jsonl", ["exp/data/train.jsonl", "exp/pairs.jsonl"])
    on = run("python3 fit.py exp 0", ["exp/step_40.pt"], output_dir="exp", method="sft")
    got = c.get("/api/training")
    assert [[j["id"] for j in r["jobs"]] for r in reversed(got["runs"])] == [[a, on], [b]]
    assert all(r["parent"] is None for r in got["runs"]) and count in json.dumps(got["other"])


def test_links_kept_before_a_repeated_loss_counted_are_worked_out_again(project):
    """A script with no method was filed as work of the run its command names. It trained: it is a run of its own."""
    a = job(project, "command", method="sft")
    first = "run_" + a["id"].removeprefix("job_")
    b = job(project, "command", command=f"python more.py --from {a['id']}", links_rule=2,
            run_links=[{"run": first, "why": f"its command uses {a['id']}"}], **LOSS)
    assert shape(project) == [[a["id"]], [b["id"]]]
    assert tr.runs(project)["runs"][0]["parent"] == first


def test_a_chats_evaluations_are_its_own(project):
    from opentrain.server.training_routes import _evaluations

    job(project, declared={"model": "mine"})
    score(project, "eval_1", "org/base", 20, session_id="ses_elsewhere")
    score(project, "eval_2", "mine", 30, session_id="ses_here")
    score(project, "eval_3", "theirs", 36, session_id="ses_elsewhere")
    score(project, "eval_4", "theirs", 36, session_id="ses_elsewhere", heldout_sha="other rows")
    assert [[m["name"] for m in t["models"]] for t in _evaluations(project, "ses_here")] == [["mine"]]
    assert len(_evaluations(project)) == 2


def trainers_file(p, j, **fields):
    from opentrain.recipes.backends import JobStore

    JobStore(p.state).save({"job_id": j["backend_job"], "created_at": "now", **fields})


def test_the_framework_shown_is_the_one_that_trained_not_the_one_asked_for(project):
    pins = {"framework": "unsloth", "pip": ["unsloth @ https://x/archive/" + "a1b2c3d4" * 5 + ".tar.gz", "trl[vllm,peft]==1.19.0"]}
    ok = job(project, framework="unsloth", runtime={"versions": pins})
    trainers_file(project, ok, framework="unsloth", runtime={"versions": pins})
    fell = job(project, framework="unsloth", dataset="other", runtime={"versions": pins})
    trainers_file(project, fell, framework="own", runtime={"versions": {"torch": "2.14.0", "trl": "1.19.0"}},
                  framework_fallback={"from": "unsloth", "to": "own", "error": "ValueError: no turn 2"})
    by = {r["main_job"]: r["framework"] for r in tr.runs(project)["runs"]}
    assert (by[ok["id"]]["name"], by[ok["id"]]["version"], by[ok["id"]]["libs"]) == ("Unsloth", "a1b2c3d4", {"trl": "1.19.0"})
    assert (by[fell["id"]]["name"], by[fell["id"]]["version"]) == ("TRL", "1.19.0")
    assert by[fell["id"]]["instead_of"] == {"name": "Unsloth", "why": "ValueError: no turn 2"}


def test_a_scripts_framework_is_what_it_imports_unless_the_file_changed_since(project, tmp_path):
    import os

    (tmp_path / "go.sh").write_text("# python old_verl.py\npython train.py --lr 1\n")
    (tmp_path / "train.py").write_text("import helper\nimport torch\n")
    (tmp_path / "helper.py").write_text("def f():\n    import tinker\n")
    (tmp_path / "old_verl.py").write_text("import verl\n")
    (tmp_path / "art.py").write_text("x = 1\n")
    (tmp_path / "mine.py").write_text("import art\n")
    for f in tmp_path.glob("*.*"):
        if f.is_file():
            os.utime(f, (500, 500))
    a = job(project, "command", method="rl", command="bash go.sh", workdir=str(tmp_path))
    own = job(project, "command", method="rl", command="python mine.py", workdir=str(tmp_path))
    names = lambda: {r["main_job"]: (r["framework"] or {}).get("name") for r in tr.runs(project)["runs"]}  # noqa: E731
    assert names() == {a["id"]: "Tinker", own["id"]: None}  # its own art.py is not the ART framework
    tr.stamp(project, a["id"])
    os.utime(tmp_path / "helper.py", (9e9, 9e9))
    assert names()[a["id"]] == "Tinker"  # kept from when it ended
    b = job(project, "command", method="rl", command="python helper.py", workdir=str(tmp_path))
    assert names()[b["id"]] is None  # changed since it ran: not known


def test_a_run_that_stopped_early_says_so_and_a_finished_one_did_all_its_steps(project):
    seen = {"last": [1, 236], "total": 237}
    done = job(project, steps_seen=seen)
    cut = job(project, dataset="other", steps_seen={"last": [1, 1], "total": 339})
    trainers_file(project, cut, partial={"step": 1, "of": 339, "why": "stopped"})
    by = {r["main_job"]: r for r in tr.runs(project)["runs"]}
    assert by[done["id"]]["steps"] == {"done": 237, "of": 237} and not by[done["id"]]["stopped_early"]
    assert by[cut["id"]]["steps"] == {"done": 1, "of": 339} and by[cut["id"]]["stopped_early"]
    assert "stopped early at step 1 of 339" in tr.said(by[cut["id"]])


def test_the_small_curve_counts_a_repeated_step_once_and_never_mixes_two_scales(project):
    job(project, curve=[[0.1, 5.0, {"step": 1}], [0.2, 4.0, {"step": 2}], [0.1, 9.0, {"step": 1}], [0.3, 3.0, {"step": 2}]])
    job(project, dataset="other", curve=[[0.1, 5.0, {"step": 10}], [0.2, 4.0], [1.0, 3.0]])
    a, b = (r["trend"] for r in reversed(tr.runs(project)["runs"]))
    assert a["points"] == [9.0, 3.0] and b["points"] == [5.0, 4.0, 3.0]


@pytest.mark.parametrize("command, name", [
    ("pip install unsloth && python t.py", "TRL"), ("cd ../unsloth; python t.py --out runs/unsloth", "TRL"),
    ("CUDA_VISIBLE_DEVICES=0 axolotl train c.yml", "Axolotl"), ("python -m axolotl.cli.train c.yml", "Axolotl")])
def test_a_framework_only_named_in_a_command_did_not_train_it(tmp_path, command, name):
    from opentrain.kernel.trained_with import by_script

    (tmp_path / "t.py").write_text("from trl import SFTTrainer\n")
    assert by_script({"command": command, "workdir": str(tmp_path)})["name"] == name


def test_sft_on_this_computer_is_trl_and_its_rate_comes_from_the_spec(project):
    a = job(project)
    trainers_file(project, a, backend="local", framework="own", trained_with="own loop", spec={"learning_rate": 0.0002, "lora_rank": 8})
    run = tr.runs(project)["runs"][0]
    assert run["framework"]["name"] == "TRL" and (run["settings"]["learning_rate"], run["settings"]["lora_rank"]) == (0.0002, 8)


def test_a_scripts_count_is_its_training_only_when_it_said_so(project):
    for phase, declared, want in (("eval", True, None), ("train", True, {"done": 9, "of": 9}), (None, False, None)):
        j = job(project, "command", method="sft", steps_seen={"last": [1, 9], "total": 9, "phase": phase, "declared": declared})
        assert next(r for r in tr.runs(project)["runs"] if r["main_job"] == j["id"])["steps"] == want


def test_stopped_before_any_step_was_reported_names_no_step(project):
    j = job(project)
    trainers_file(project, j, partial={"step": None, "of": None, "why": None})
    assert "stopped early ·" in tr.said(tr.runs(project)["runs"][0])


def test_another_chats_score_of_the_same_model_is_never_this_chats(project):
    other, sub = project.store.create("session", {"title": "Other"})["id"], project.store.create("session", {"parent_id": project.sid})["id"]
    job(project, declared={"model": "mine"})
    score(project, "eval_1", "org/base", 10, session_id=other)
    score(project, "eval_2", "mine", 36, session_id=other)
    assert tr.runs(project)["runs"][0]["score"] is None
    score(project, "eval_3", "mine", 36, session_id=sub)  # its subagent's is its own
    assert tr.runs(project)["runs"][0]["score"]["verdict"] == "no_base"
    job(project, "eval", result={"eval": "eval_1"})  # nor when a job here names it: each chat scores its own base
    s = tr.runs(project)["runs"][0]["score"]
    assert s["verdict"] == "no_base"
    score(project, "eval_4", "org/base", 10, session_id=project.sid)
    assert tr.runs(project)["runs"][0]["score"]["verdict"] == "better"


def rows(p, name, target, passed, session=None):
    """An eval with these rows graded: ``{row: passed}``."""
    score(p, name, target, sum(passed.values()), len(passed), rows=[{"id": str(i), "score": float(x)} for i, x in passed.items()], session_id=session)


def test_better_is_read_on_the_rows_both_graded(project):
    job(project, declared={"model": "mine"})
    rows(project, "eval_1", "org/base", {i: i < 30 for i in range(50)})
    rows(project, "eval_2", "mine", {i: i < 20 or i >= 50 for i in range(100)})  # 70% against 60%, yet 20 against 30 on those 50
    s = tr.runs(project)["runs"][0]["score"]
    assert s["verdict"] == "unclear" and s["both"] == {"rows": 50, "of": 100}
    # nearly every row is graded in both: those rows decide
    rows(project, "eval_1", "org/base", {i: i >= 92 or i < 40 for i in range(100)})
    rows(project, "eval_2", "mine", {i: i < 31 for i in range(92)})
    s = tr.runs(project)["runs"][0]["score"]
    assert s["verdict"] == "worse" and "both" not in s


def test_scoring_a_merged_model_stays_on_its_run_after_the_merge_is_recorded(project):
    a = job(project)
    m = job(project, "command", command=f"merge {a['backend_job']}", declared={"model": "merged-v2"})
    tr.stamp(project, m["id"])
    s = job(project, "command", command="score.sh", model="merged-v2")
    assert shape(project) == [[a["id"], m["id"], s["id"]]]


def test_a_framework_nobody_recorded_is_said_as_asked_for(project):
    j = job(project, framework="unsloth")
    by = lambda: tr.runs(project)["runs"][0]["framework"]["by"]  # noqa: E731
    assert by() == "asked"
    assert "Unsloth asked for" in tr.said(tr.runs(project)["runs"][0])
    trainers_file(project, j, backend="tinker")  # these backends keep no framework: the backend is it
    assert by() == "opentrain"
    trainers_file(project, j, framework="unsloth")
    assert by() == "opentrain" and "with Unsloth" in tr.said(tr.runs(project)["runs"][0])


def test_doing_better_on_training_rows_is_never_better(project):
    job(project, declared={"model": "mine"})
    score(project, "eval_1", "org/base", 10, split="train", session_id=project.sid)
    score(project, "eval_2", "mine", 45, split="train", session_id=project.sid)
    r = tr.runs(project)["runs"][0]
    assert r["score"]["verdict"] == "practice" and "does not say it got better" in tr.said(r)


def test_a_comparison_is_not_paid_twice(project):
    from opentrain.kernel.spend import Ledger, chat_summary, open_chat_run

    project.session = lambda sid: project.store.get("session", sid)
    Ledger(project.state).charge(6.0, "evals", open_chat_run(project, project.sid))
    parent = job(project, "eval", cost_usd=6.5, own_usd=0.5)  # it also paid for averaging adapters
    for _ in range(2):
        job(project, "eval", under=parent["id"], cost_usd=3.0)
    assert chat_summary(project, project.sid)["total_usd"] == 6.5


def test_doing_better_on_practice_is_not_better_until_the_test_says_so(project):
    job(project, declared={"model": "mine"})
    for i, (who, good) in enumerate((("org/base", 10), ("mine", 38))):
        score(project, f"eval_{i}", who, good, slice="practice", session_id=project.sid)
    assert tr.runs(project)["runs"][0]["score"]["verdict"] == "practice"


def test_a_real_script_that_prints_a_loss_and_then_scores_is_a_run_and_the_next_one_continues_it(live):
    """Through the launcher and the page's own route: no method is named, and the second was given the first's file."""
    from harness import NO_GRAPH

    c = live.client(live.proj)
    (live.proj / "fit.py").write_text(
        "import os, sys\nos.makedirs(sys.argv[1], exist_ok=True)\nopen(sys.argv[1] + '/adapter.bin', 'w').write('x')\n"
        "for i in (1, 2, 3):\n    print(f'OPENTRAIN_METRIC step={i} total=3 phase=train loss={1 / i:.3f}', flush=True)\n"
        "print('OPENTRAIN_METRIC step=1 total=1 phase=eval acc=0.5', flush=True)\n")
    ids = []
    for out, reads in (("runs/a", []), ("runs/b", ["runs/a/adapter.bin"])):
        r = c.post("/api/outside/call", {"name": "job_command", "input": {
            "view": NO_GRAPH, "title": out, "command": f"python3 fit.py {out}", "output_dir": out, "inputs": reads}})
        assert not r["is_error"], r["output"]
        ids.append(r["output"].split("run ")[1].split(" ")[0])
        done = c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": ids[-1], "timeout": 30}})
        assert json.loads(done["output"])["state"] == "succeeded"
    b, a = c.get("/api/training")["runs"]
    assert [a["main_job"], b["main_job"]] == ids and b["parent"] == a["id"] and a["trend"]["of"] == "loss"


@pytest.mark.parametrize("command", [
    "python t.py --url https://api.example.com/v1", "git checkout v1", "python t.py --prompt v1", "python t.py --api-version v1",
    "python t.py --rows data/v1/rows.jsonl", "python score.py --model v1"])
def test_a_name_in_a_command_is_no_record_of_a_run_and_an_id_is(project, command):
    run = job(project, version="v1")
    other = job(project, "command", command=command, cost_usd=9.0)
    assert shape(project) == [[run["id"]]]
    project.store.update("job", other["id"], {"command": f"{command} --from {run['backend_job']}"})
    assert shape(project) == [[run["id"], other["id"]]]


def test_links_kept_by_the_old_rule_are_worked_out_again_a_parent_too(project):
    a = job(project, version="v1", base_model="org/a")
    first = tr.runs(project)["runs"][0]["id"]
    b = job(project, "command", method="grpo", command="python g.py --teacher https://api.example.com/v1")
    c = job(project, "command", command="curl https://api.example.com/v1/models")
    project.store.update("job", b["id"], {"run_links": [{"run": "run_old", "why": "started this run", "parent": first}]})
    project.store.update("job", c["id"], {"run_links": [{"run": first, "why": "its command uses v1"}]})
    assert sorted(shape(project)) == sorted([[a["id"]], [b["id"]]])
    mine = next(r for r in tr.runs(project)["runs"] if r["main_job"] == b["id"])
    assert mine["parent"] is None and mine["base_model"] != "org/a"
    tr.stamp(project, b["id"])  # and are kept from then on by the new one
    assert "parent" not in project.store.get("job", b["id"])["run_links"][0]


def test_a_score_is_shown_beside_the_base_its_verdict_is_about(project):
    from opentrain.server.training_routes import _evaluations

    job(project, declared={"model": "mine"})
    job(project, base_model="org/big", declared={"model": "other"})
    score(project, "eval_1", "org/base", 10, untrained=True)
    score(project, "eval_2", "org/big", 36, untrained=True)
    score(project, "eval_3", "mine", 30)
    mine = next(m for m in _evaluations(project)[0]["models"] if m["name"] == "mine")
    assert (mine["verdict"], mine["base"], mine["base_eval"]) == ("better", 0.25, "eval_1")
