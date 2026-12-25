"""What a check, a review or a training row says must come from what really ran: the files an attempt left, the
conversation the model was sent, the place a task runs in and the data a step learns from. The cases here are made
up on purpose: nothing in the code may depend on a model, a task or a repo."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from opentrain.data import envs
from opentrain.evals import harbor
from opentrain.evals import sample as S
from opentrain.kernel import experiments, plan, review
from opentrain.kernel.plugs import Attempt
from opentrain.recipes.backends import harbor_rl
from opentrain.recipes.data.behavior import changed_files, metrics


def _call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


# ------------------------------------------------------------------ what the attempt changed


def _box(tmp_path):
    repo, logs = tmp_path / "app", tmp_path / "logs"
    repo.mkdir()
    (repo / "menu.txt").write_text("soup\n")
    (repo / ".gitignore").write_text("cache/\n")
    for c in ("git init -q", "git add -A", "git -c user.email=a@b -c user.name=a commit -qm base"):
        subprocess.run(c.split(), cwd=repo, check=True)
    return repo, logs, harbor.KEEP_DIFF.replace(envs.APP, str(repo)).replace("/logs/verifier", str(logs))


@pytest.mark.parametrize("commit", [False, True])
def test_the_diff_is_kept_however_the_files_changed_and_the_repo_is_left_as_it_was(tmp_path, commit):
    repo, logs, script = _box(tmp_path)
    (repo / "menu.txt").write_text("stew\n")  # what a shell command would do: no edit tool saw it
    (repo / "new.txt").write_text("bread\n")
    (repo / "cache").mkdir()
    (repo / "cache" / "x").write_text("junk")
    if commit:
        subprocess.run("git add -A", shell=True, cwd=repo, check=True)
        subprocess.run("git -c user.email=a@b -c user.name=a commit -qm mine", shell=True, cwd=repo, check=True)
    before = subprocess.run("git status --porcelain", shell=True, cwd=repo, capture_output=True, text=True).stdout
    assert subprocess.run(["bash", "-c", "set -eu\n" + script + "echo tests"], capture_output=True, text=True).stdout == "tests\n"
    got = (logs / harbor.PATCH_FILE).read_text()
    assert "+stew" in got and "+bread" in got and "junk" not in got
    assert subprocess.run("git status --porcelain", shell=True, cwd=repo, capture_output=True, text=True).stdout == before


def test_nothing_changed_is_recorded_and_no_git_is_not_that(tmp_path):
    repo, logs, script = _box(tmp_path)
    subprocess.run(["bash", "-c", script], check=True)
    assert (logs / harbor.PATCH_FILE).read_text() == ""
    (logs / harbor.PATCH_FILE).unlink()
    subprocess.run(["rm", "-rf", str(repo / ".git")], check=True)
    env = {"PATH": "/usr/bin:/bin", "GIT_CEILING_DIRECTORIES": str(tmp_path)}
    subprocess.run(["bash", "-c", "set -eu\n" + script], check=True, env=env)  # the grade is not touched
    assert not (logs / harbor.PATCH_FILE).exists()


def test_the_recorder_goes_in_after_the_shebang():
    assert harbor.keep_diff("#!/bin/bash\nset -u\nmake test\n").startswith("#!/bin/bash\n( cd ")
    assert harbor.keep_diff("make test\n").endswith("make test\n")


def test_a_shell_edit_is_never_called_no_edits():
    def att(msgs, patch="", **settings):
        return Attempt("t", "m", True, 1.0, messages=msgs, patch=patch, settings=settings)

    shell, looked = [_call("bash", command="make fix")], [_call("read", path="a")]
    box = {"trial": "x", "where": "docker"}
    assert changed_files(att(shell, "+x", patch_recorded=True, **box)) is True
    assert changed_files(att(shell, "", patch_recorded=True, **box)) is False  # the box says so
    assert changed_files(att(shell, **box)) is None  # an older attempt: unknown, never "no"
    assert changed_files(att(looked, **box)) is False
    assert changed_files(att(shell)) is False  # the local box always keeps the diff
    assert "changes not recorded" in S.describe(att(shell, **box))
    assert metrics(shell)["edited"] is None and metrics(shell, "", recorded=True)["edited"] is False


# ------------------------------------------------------------------ what the model was sent


def _trial(tmp_path, cuts=((4, 3),), broken=False, stopped=False):
    """Six model turns; ``cuts``: (step the summary was written at, first step kept)."""
    d = tmp_path / "trial" / "agent"
    (d / "pi" / "sessions").mkdir(parents=True)
    steps, entries = [{"source": "user", "message": "tidy the shed", "timestamp": "t0"}], [
        {"type": "message", "id": "e0", "timestamp": "t0"}]
    summaries = dict(cuts)
    for i in range(1, 8):
        if i in summaries:
            steps.append({"source": "agent", "message": f"summary {i}", "timestamp": f"t{i}"})
            entries.append({"type": "compaction", "id": f"e{i}", "timestamp": f"t{i}",
                            "summary": "another text" if broken else f"summary {i}",
                            "firstKeptEntryId": f"e{summaries[i]}"})
            continue
        last = i == 7 and not stopped
        steps.append({"source": "agent", "message": f"turn {i}", "timestamp": f"t{i}", **({} if last else {
            "tool_calls": [{"tool_call_id": f"c{i}", "function_name": "bash", "arguments": {"command": f"do {i}"}}],
            "observation": {"results": [{"source_call_id": f"c{i}", "content": f"out {i}"}]}})})
        entries.append({"type": "message", "id": f"e{i}", "timestamp": f"t{i}"})
    (d / "trajectory.json").write_text(json.dumps({"steps": steps}))
    (d / "pi" / "sessions" / "s.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    return tmp_path / "trial"


def _learned(windows):
    return [m["content"] for w in windows for m in w if m["role"] == "assistant" and m.get("train", True)]


@pytest.mark.parametrize("cuts", [((4, 3),), ((3, 2), (6, 5))])
@pytest.mark.parametrize("stopped", [False, True])
def test_each_turn_is_learned_once_in_the_context_it_was_written_in(tmp_path, cuts, stopped):
    windows = harbor.context_windows(_trial(tmp_path, cuts, stopped=stopped))
    assert len(windows) == len(cuts) + 1
    assert _learned(windows) == [f"turn {i}" for i in range(1, 8) if i not in dict(cuts)]
    for w, (at, kept) in zip(windows[1:], cuts):
        assert w[1]["role"] == "user" and f"summary {at}" in w[1]["content"] and "tidy the shed" not in str(w)
        assert w[2]["content"] == f"turn {kept}" and w[2]["train"] is False
        assert w[-1]["role"] == "assistant"
    assert not any(m["role"] == "assistant" and m["content"].startswith("summary") for w in windows for m in w)


def test_a_record_that_does_not_say_where_is_never_guessed(tmp_path):
    trial = _trial(tmp_path, broken=True)
    assert harbor.context_windows(trial) == []
    att = Attempt("t", "m", False, 1.0, settings={"trial": str(trial)}, messages=[{"role": "assistant", "content": "x"}])
    assert harbor_rl.transcripts(att) == []


def _attempt(passed=True, **settings):
    said = [{"role": "user", "content": "q"}, _call("bash", command="x"), {"role": "assistant", "content": "a"}]
    return Attempt("t", "m", passed, 1.0, messages=said, tokens_out=5, settings={"scaffold": "pi", **settings})


@pytest.mark.parametrize("kept", [False, True])
def test_an_attempt_cut_nobody_knows_where_trains_nothing_and_stops_nobody(tmp_path, kept):
    """Kept with the attempt too: its trial folder may be gone when the training set is built."""
    from opentrain.recipes.data.sft import examples

    lost = _attempt(context="unplaced", trial="gone") if kept else _attempt(trial=str(_trial(tmp_path, broken=True)))
    made, why = examples(lost, "tidy")
    assert made == [] and "does not say where" in why
    scored, counts = harbor_rl.advantages([lost, _attempt(), _attempt(False)])
    assert counts["unplaced"] == 1 and "no record of where" in harbor_rl.masked_note(counts)
    assert sorted(a for _, a in scored) == [-0.5, 0.5]  # the rest of the task, on its own mean
    assert len(harbor_rl.rows_for(scored)) == 2


def test_no_log_of_the_context_is_unknown_and_not_never(tmp_path):
    trial = _trial(tmp_path)
    assert harbor.context_record(trial)[0] == "split"
    (trial / "agent" / "pi" / "sessions" / "s.jsonl").write_text('{"type": "message", "id": "e0"}\n')
    assert harbor.context_record(trial) == ("whole", [])
    (trial / "agent" / "pi" / "sessions" / "s.jsonl").unlink()
    assert harbor.context_record(trial) == ("unrecorded", [])
    assert len(harbor_rl.transcripts(_attempt(trial=str(trial)))) == 1  # still trained on, and counted as unknown


def test_another_agent_is_read_by_its_own_definition(tmp_path, monkeypatch):
    """Where the log is, how it reads and what the tools are called come from the scaffold, not from the code."""
    import dataclasses

    from opentrain.recipes import scaffolds
    from opentrain.recipes.data.behavior import edited

    pi, get = scaffolds.get("pi"), scaffolds.get
    how = {"log": "notes/*.log", "type": "squeeze", "summary": "gist", "kept": "from", "sent": "So far: {summary}"}

    class Other(scaffolds.Scaffold):
        def call(self, kind, args):
            return f"my_{kind}", args

    other = Other("other", pi.system_template, pi.tools, {**pi.profile, "context": how})
    silent = dataclasses.replace(pi, profile={k: v for k, v in pi.profile.items() if k != "context"})
    monkeypatch.setattr(scaffolds, "get", lambda name="pi": {"other": other, "silent": silent}.get(name) or get(name))
    trial = _trial(tmp_path)
    log = (trial / "agent" / "pi" / "sessions" / "s.jsonl").read_text()
    for a, b in (("compaction", "squeeze"), ('"summary":', '"gist":'), ("firstKeptEntryId", "from")):
        log = log.replace(a, b)
    (trial / "agent" / "notes").mkdir()
    (trial / "agent" / "notes" / "a.log").write_text(log)
    state, windows = harbor.context_record(trial, "other")
    assert state == "split" and "So far: summary 4" in str(windows[1][1])
    assert harbor.context_record(trial, "silent")[0] == "unrecorded"
    assert edited([_call("my_edit")], recorded=False, scaffold="other") is True
    assert edited([_call("my_read")], recorded=False, scaffold="other") is False
    assert edited([_call("edit")], recorded=False, scaffold="other") is None  # a tool it does not have: unknown


def test_an_update_and_an_sft_set_use_the_windows(tmp_path):
    from opentrain.recipes.data.sft import examples

    windows = harbor.context_windows(_trial(tmp_path))
    whole = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    long = Attempt("t", "m", True, 1.0, messages=whole, windows=windows, tokens_out=5)
    short = Attempt("t", "m", False, 1.0, messages=whole, tokens_out=5)
    also = Attempt("t", "m", True, 1.0, messages=whole, tokens_out=5)
    scored, counts = harbor_rl.advantages([long, short, also])
    rows = harbor_rl.rows_for(scored)
    assert len(scored) == 3 and len(rows) == 4 and [r["messages"] for r in rows[:2]] == windows
    assert rows[0]["advantage"] == rows[1]["advantage"]
    scored, counts = harbor_rl.advantages([long, short, also], summarised="skip")
    assert len(scored) == 2 and counts["summarised"] == 1 and "context summarised" in harbor_rl.masked_note(counts)
    with pytest.raises(ValueError, match="train or skip"):
        harbor_rl.advantages([long], summarised="maybe")
    made, _ = examples(long, "tidy the shed, please")
    assert len(made) == 2 and "please" in str(made[0]["messages"][1]) and "summary 4" in str(made[1]["messages"][1])


# ------------------------------------------------------------------ what a number is about


def test_a_check_of_the_tasks_is_never_a_models_score():
    seen = []
    ob = experiments.Observer(seen.append)
    for measures, want in (("tasks", None), (None, 0)):
        ob({"event": "begin", "tasks": ["a"], "n": 1, "measures": measures})
        ob({"event": "start", "id": "1", "task": "a", "at": 1e12})
        ob({"event": "end", "id": "1", "task": "a", "at": 1e12, "reward": 0.0})
        got = experiments.outcome({"kind": "any", "experiment": seen[-1]})
        assert (got if want is None else got["passed"]) == want


# ------------------------------------------------------------------ where a task runs


def test_tasks_that_do_not_work_where_they_run_are_set_aside_once_with_why(tmp_path, monkeypatch):
    from opentrain.data.tasks import Store

    root = tmp_path / "tasks"
    names = ("fine", "ref-fails", "free-pass", "no-verdict", "no-answer")
    for n in names:
        (root / n / "solution").mkdir(parents=True)
    (root / "no-answer" / "solution").rmdir()
    monkeypatch.setattr(Store, "folder", lambda self, i: root / i)
    tasks = [SimpleNamespace(task_id=n, digest=lambda: "v1") for n in names]
    P = harbor.Proof
    proofs = {"fine": P(True, False), "ref-fails": P(False, False), "free-pass": P(True, True),
              "no-verdict": P(None, None, "box died")}
    ran = []
    monkeypatch.setattr(harbor, "prove", lambda folders, **kw: ran.append([f.name for f in folders]) or
                        {f.name: proofs[f.name] for f in folders})
    good, aside = S.tasks_that_work(tasks, tmp_path, "docker")
    assert [t.task_id for t in good] == ["fine", "no-verdict", "no-answer"]  # not run is not evidence against it
    assert aside == {"ref-fails": "the reference answer fails", "free-pass": "doing nothing passes"}
    assert S.tasks_that_work(tasks, tmp_path, "docker")[1] == aside and len(ran) == 1  # remembered
    S.tasks_that_work(tasks, tmp_path, "modal")
    assert len(ran) == 2  # another place is another question
    changed = [SimpleNamespace(task_id="fine", digest=lambda: "v2")]
    S.tasks_that_work(changed, tmp_path, "modal")
    assert ran[-1] == ["fine"]


# ------------------------------------------------------------------ what a review looks at


@pytest.fixture
def chat(tmp_path, monkeypatch):
    from opentrain.data.datasets import Datasets
    from opentrain.kernel.project import Project

    monkeypatch.setattr("opentrain.recipes.models.published", lambda ids, timeout=5: {})
    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    Datasets(p.state).add("old-recipes", [{"prompt": f"q{i}", "completion": "a"} for i in range(8)], heldout=0.25)
    started, cancelled = [], []

    def start(project, root, rec, fp, limit, at=None):
        started.append(at)
        job = project.store.create("job", {"session_id": root, "state": "running", "data_review": f"rv{len(started)}"})
        review._put(project, root, {"state": "running", "fingerprint": fp, "token": f"rv{len(started)}", "minutes": limit,
                                    "job_id": job["id"], "steps": []})
        return "started"

    monkeypatch.setattr(review, "start", start)
    p.services["jobs"] = SimpleNamespace(cancel=lambda i, **k: cancelled.append(i), list=lambda *a, **k: [])
    return SimpleNamespace(p=p, sid=sid, started=started, cancelled=cancelled)


def _review(chat):
    return plan._record(chat.p, chat.sid).get("review") or {}


def test_a_step_that_names_its_data_is_not_reviewed_on_someone_elses(chat):
    plan.set_plan(chat.p, chat.sid, "r", [{"id": "s", "kind": "train", "label": "SFT", "data": ["bird-songs"]}])
    review.on_plan(chat.p, chat.sid)
    assert _review(chat)["state"] == "waiting" and not chat.started  # its data does not exist yet
    plan.set_plan(chat.p, chat.sid, "r", [{"id": "s", "kind": "train", "label": "SFT", "data": ["old-recipes"]}])
    review.on_plan(chat.p, chat.sid)
    assert len(chat.started) == 1
    text = review.brief(chat.p, chat.sid, plan._record(chat.p, chat.sid))
    assert "Dataset old-recipes" in text and "OpenTrain" in review.running_code()


def _inputs(batch):
    return {"what": f"batch {batch}", "key": {"batch": batch}, "facts": ["9 attempts"], "look": ["task a"]}


def test_every_new_batch_is_reviewed_and_holds_its_step_once(chat):
    plan.set_plan(chat.p, chat.sid, "r", [{"id": "s", "kind": "train", "label": "Round"}])

    def go(batch, **kw):
        return review.on_step(chat.p, chat.sid, "s", inputs=_inputs(batch), may_hold=True, **kw)

    with pytest.raises(review.Held, match="nothing was spent.*same call again"):
        go(1)
    assert chat.started[0]["inputs"]["what"] == "batch 1" and _review(chat)["held"] == "Round"
    assert go(1) is None and len(chat.started) == 1  # the same call again is the agent's decision
    with pytest.raises(review.Held):
        go(2)  # the next round learns from new attempts; the review of the old ones is replaced
    assert len(chat.started) == 2 and len(chat.cancelled) == 1
    review.settle(chat.p, chat.sid, _review(chat)["token"], state="done", verdict="not_ready", change="more tries")
    assert "has not started" in review.for_builder(_review(chat))
    assert go(2) is None and len(chat.started) == 2  # a verdict is advice: against it is allowed too
    text = review.brief(chat.p, chat.sid, plan._record(chat.p, chat.sid), {"label": "Round", "inputs": _inputs(2)})
    assert "batch 2" in text and "9 attempts" in text and "old-recipes" not in text


def test_facts_that_cannot_be_read_never_stop_a_step(chat):
    plan.set_plan(chat.p, chat.sid, "r", [{"id": "s", "kind": "train", "label": "Round"}])
    assert "could not run" in review.on_step(chat.p, chat.sid, "s", inputs=lambda: 1 / 0, may_hold=True)


def test_a_long_list_of_bad_tasks_is_counted_not_cut():
    got = S.with_reasons({f"t{i}": "doing nothing passes" for i in range(25)}, most=2)
    assert got == "t0: doing nothing passes; t1: doing nothing passes; 23 more: doing nothing passes"


def test_what_trains_nothing_and_a_smoke_run_are_never_held(chat):
    plan.set_plan(chat.p, chat.sid, "r", [{"id": "c", "kind": "command", "label": "make rows"},
                                          {"id": "s", "kind": "train", "label": "SFT"}])
    review.on_step(chat.p, chat.sid, "c", command="python make.py", may_hold=True)
    review.on_step(chat.p, chat.sid, "s", may_hold=False)
    assert "held" not in _review(chat)


def test_a_held_step_is_told_when_a_restart_cuts_its_review(chat):
    plan.set_plan(chat.p, chat.sid, "r", [{"id": "s", "kind": "train", "label": "Round"}])
    with pytest.raises(review.Held):
        review.on_step(chat.p, chat.sid, "s", inputs=_inputs(1), may_hold=True)
    job = chat.p.store.get("job", _review(chat)["job_id"])
    assert job["holding"] == "Round"
    review.cut_by_restart(chat.p, job)
    assert "run it when you are ready" in chat.p.store.find("inbox", session_id=chat.sid)[0]["text"]


def test_an_updates_review_gets_its_own_numbers(tmp_path):
    from opentrain.kernel.tools.train import rl_inputs

    def att(task, ok, out, **kw):
        return Attempt(task, "m", ok, 1.0, tokens_out=out, end_reason="finished", messages=[_call("bash")],
                       settings={"where": "docker", "trial": "", "patch_recorded": True}, **kw)

    atts = [att("a", True, 100), att("a", False, 900), att("b", True, 300, windows=[[], []])]
    scored, counts = harbor_rl.advantages(atts)
    got = rl_inputs(tmp_path, "job_1", atts, scored, counts, {"learning_rate": 1e-5})
    text = " ".join(got["facts"])
    assert "3 attempts at 2 tasks" in text and "both passed and failed: 1" in text and "on the way: 1" in text
    assert "passes that changed no file: 2" in text and "smallest 100" in text and "1e-05" in text
    assert got["key"]["sample"] == "job_1"


# ------------------------------------------------------------------ which models, and how old


def test_a_plan_shows_how_old_each_picked_model_is(tmp_path, monkeypatch):
    from opentrain.kernel.project import Project

    monkeypatch.setattr("opentrain.recipes.models.published",
                        lambda ids, timeout=5: {i: "2024-01-31" for i in ids if i == "lab/old-model"})
    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    plan.set_plan(p, sid, "r", [{"kind": "command", "label": "write rows", "note": "300 calls", "models": [
        {"id": "lab/old-model", "why": "scored best here"}, {"id": "closed-one", "released": "2026-10"}, "mystery"]}])
    note = plan.show(p, sid)["steps"][0]["note"]
    assert note.startswith("300 calls Models: lab/old-model (on Hugging Face since 2024-01-31; scored best here)")
    assert "closed-one (released 2026-10)" in note and "mystery (release date not known)" in note
    assert plan._record(p, sid)["steps"][0]["note"] == "300 calls"  # the agent's own words stay its own


def test_a_model_id_is_dated_whatever_stands_around_it(monkeypatch):
    from opentrain.recipes import models

    monkeypatch.setattr(models, "_repo", lambda i, timeout: {"created": "2025-05-05T00:00:00Z"} if i == "lab/m" else 1 / 0)
    got = models.published(["lab/m", "modal/lab/m", "lab/m:peft:1:free", "plain", "lab/none"])
    assert got == dict.fromkeys(["lab/m", "modal/lab/m", "lab/m:peft:1:free"], "2025-05-05")


# ------------------------------------------------------------------ when the agent hears


def test_an_update_about_a_job_that_is_over_is_not_read(tmp_path):
    from opentrain.kernel.loop import Runner
    from opentrain.kernel.project import Project

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    r = Runner(p)
    r.wake = lambda sid: None
    over = p.store.create("job", {"state": "failed"})["id"]
    live = p.store.create("job", {"state": "running"})["id"]
    r.prompt(sid, "one minute left", delivery="queue", synthetic=True, about_job=over)
    r.prompt(sid, "ten minutes left", delivery="queue", synthetic=True, about_job=live)
    r.prompt(sid, "Job x failed", delivery="queue", synthetic=True, job_news=True)
    assert [i["text"] for i in r._pending(sid)] == ["ten minutes left", "Job x failed"]


def test_an_update_about_a_job_that_is_over_is_not_handed_over_with_a_call(tmp_path):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.loop import Runner
    from opentrain.kernel.project import Project

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "run"})["id"]
    r = p.services["runner"] = Runner(p)
    r.wake = lambda sid: None
    jobs = Jobs(p)
    job = p.store.create("job", {"state": "running", "session_id": sid})
    jobs._tell(job, "one minute left")  # a busy agent gets it with its next call's result
    assert r.has_news(sid)
    p.store.update("job", job["id"], {"state": "succeeded"})
    assert not r.has_news(sid)
