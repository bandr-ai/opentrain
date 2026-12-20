"""The agent's own training scripts get the built-in trainer's safety net: progress read from their output, loss
notes, an early check, a crash-loop note and an end-of-job report; the state line says the time and money left
under a limit; and OpenTrain says when it takes less than was asked."""

from __future__ import annotations

import json
import time

from opentrain.kernel.failures import loss_notes, smoke_note, smoke_result, teaches_little, warnings
from opentrain.kernel.jobs import JobContext
from opentrain.kernel.project import Project
from opentrain.kernel.script_run import (
    CRASH_LOOP,
    ScriptRun,
    check_weights,
    early_note,
    output_from_command,
    parse,
    report,
)

# ------------------------------------------------------------------ reading a script's output


def _p(line):
    r = parse(line)
    return {k: v for k, v in r.items() if k != "source"} if r else r


def test_parser_reads_common_formats():
    assert _p("{'loss': 0.4123, 'grad_norm': 1.2, 'learning_rate': 2e-05, 'epoch': 0.5}") == {"loss": 0.4123}
    assert _p(" 12%|█▏        | 25/200 [00:30<03:30,  1.20s/it]") == {"step": 25, "total": 200}
    assert _p("step 10/200 loss=0.31") == {"step": 10, "total": 200, "loss": 0.31}
    assert _p("Step: 10 of 200 | loss: 1.5e-1") == {"step": 10, "total": 200, "loss": 0.15}
    assert _p('{"step": 3, "loss": 1.2, "total": 50}') == {"step": 3, "total": 50, "loss": 1.2}
    assert _p("Epoch 0:  45%|████| 45/100 [00:10<00:12, loss=0.4]") == {"step": 45, "total": 100, "loss": 0.4}
    assert _p("peak_memory_gb=21.3") == {"memory_gb": 21.3}
    assert parse("mem: 900MB")["memory_gb"] < 1
    nan = parse("{'loss': nan, 'epoch': 0.1}")["loss"]
    assert nan != nan


def test_parser_leaves_garbage_and_other_numbers_alone():
    for line in ["", "garbage line 12 34", "Map:  45%|████  | 450/1000 [00:01<00:01]", "max_steps=200",
                 "loss scale 1024", "{'eval_loss': 0.9, 'epoch': 1.0}", "eval loss: 0.9", "val_loss=0.3",
                 "{'train_runtime': 30.1, 'train_loss': 0.5}", "{not a dict", "x" * 5000]:
        assert parse(line) is None, line


def test_output_folder_from_a_command_flag():
    assert output_from_command("python train.py --output_dir out/run1 --lr 1e-4") == "out/run1"
    assert output_from_command("accelerate launch sft.py --output-dir=/tmp/x") == "/tmp/x"
    assert output_from_command("python eval.py") is None


# ------------------------------------------------------------------ a stand-in job


class _Jobs:
    def __init__(self, project):
        self.store, self.moved, self.said = project.store, {}, []

    def get(self, job_id):
        return self.store.get("job", job_id)

    def say_warnings(self, job_id, j, found):
        warned = set(j.get("warned") or [])
        new = [w for w in found if w["kind"] not in warned]
        self.said += new
        self.store.update("job", job_id, {"warned": sorted(warned | {w["kind"] for w in new})})

    def append_log(self, job_id, line, own=False):
        pass


def _ctx(tmp_path, **fields):
    p = Project(tmp_path)
    j = p.store.create("job", {"kind": "command", "title": "train", "state": "running",
                               "time": {"started": time.time()}, **fields})
    jobs = _Jobs(p)
    return JobContext(jobs, j["id"]), jobs


def test_a_script_run_fills_the_fields_the_built_in_path_uses(tmp_path):
    ctx, jobs = _ctx(tmp_path)
    run = ScriptRun(ctx)
    t0 = time.time()
    for i in range(1, 4):
        run.line(f" {i}%|█| {i}/100 [00:0{i}<01:00]")
        run.line(f"{{'loss': {2.0 - i * 0.1}, 'epoch': 0.0{i}}}")
    # fake an older clock so the speed is measurable
    run.first = [t0 - 30, 1, None]
    run.dirty = True
    run.flush()
    j = jobs.get(ctx.job_id)
    assert [p[1] for p in j["curve"]] == [1.9, 1.8, 1.7] and j["curve"][-1][2] == {"step": 3}
    assert j["steps_seen"]["total"] == 100 and j["runtime"]["clock"]["last"][1] == 3
    # a bar in its text may count anything: shown as text, not taken as the job's progress
    assert j.get("progress") is None and j["detail"] == "step 3/100 (read from its output, not declared progress)"
    assert j["loss_first"] == 1.9


def test_declared_progress_is_the_jobs_progress_under_its_phase(tmp_path):
    ctx, jobs = _ctx(tmp_path)
    run = ScriptRun(ctx)
    run.line("step 40/40 filtering rows loss=0.1")  # a prep loop's own counter in text
    run.declared(10, 40, "prep")
    run.declared(40, 40, "prep")
    run.declared(2, 200, "train")  # a new phase starts a new count
    run.line("step 900/900 loss=0.2")  # text never outranks what the job declared
    run.dirty = True
    run.flush()
    j = jobs.get(ctx.job_id)
    assert j["progress"] == 0.01 and j["detail"] == "train step 2/200"
    assert j["steps_seen"]["declared"] is True and j["steps_seen"]["phase"] == "train"
    r = report(j, tmp_path)
    assert "train steps it declared: stopped at step 2/200" in r and "all done" not in r


def test_a_step_line_in_text_is_not_reported_as_training_done(tmp_path):
    job = {"steps_seen": {"first": [0, 1], "last": [9, 40], "total": 40}, "curve": [], "output_dir": "out"}
    r = report(job, tmp_path)
    assert "step lines in its text reached 40 of 40" in r and "not read as training steps done" in r
    assert "all done" not in r


def test_own_progress_regex_is_left_alone(tmp_path):
    ctx, jobs = _ctx(tmp_path)
    run = ScriptRun(ctx, own_progress=True)
    run.line("step 5/10 loss=1.0")
    run.flush()
    assert jobs.get(ctx.job_id).get("progress") is None


# ------------------------------------------------------------------ loss that teaches little


def test_near_zero_loss_is_noted():
    found = teaches_little([0.02, 0.015, 0.01])
    assert [w["kind"] for w in found] == ["loss_near_zero"] and "teach little" in found[0]["text"]


def test_flat_loss_is_noted_against_its_own_noise():
    flat = [1.20, 1.22, 1.19, 1.21, 1.20, 1.22, 1.19, 1.21, 1.20, 1.21, 1.20, 1.19] * 2
    found = teaches_little(flat)
    assert [w["kind"] for w in found] == ["loss_flat"] and "If it is a next-token loss" in found[0]["text"]


def test_flat_is_not_judged_during_the_warm_up():
    flat = [1.20, 1.22, 1.19, 1.21, 1.20, 1.22, 1.19, 1.21, 1.20, 1.21, 1.20, 1.19]
    assert teaches_little(flat) == []  # 12 readings, unknown plan: too early to call
    early = [i / 100 for i in range(12)]  # the first 12% of a planned run: all warm-up
    assert teaches_little(flat, progress=early) == []
    later = [0.3 + i / 100 for i in range(12)]
    assert [w["kind"] for w in teaches_little(flat, progress=later)] == ["loss_flat"]


def test_an_rl_script_logging_zero_loss_is_not_told_it_teaches_little(tmp_path):
    ctx, jobs = _ctx(tmp_path)
    run = ScriptRun(ctx)
    for i in range(1, 8):
        run.line(f"{{'loss': 0.0, 'reward': 0.{i}, 'kl': 0.01, 'step': {i}, 'max_steps': 50}}")
    run.first = [time.time() - 60, 1, None]
    run.dirty = True
    run.flush()
    j = jobs.get(ctx.job_id)
    assert j["rl_like"] and not loss_notes(j)
    assert "teach little" not in jobs.said[0]["text"]
    assert not loss_notes({"curve": [[0, 0.01], [0, 0.0]], "design_method": "grpo"})
    assert loss_notes({"curve": [[0, 0.01], [0, 0.01]]})


def test_a_learning_curve_or_an_rl_loss_says_nothing():
    learning = [2.0 - 0.1 * i for i in range(12)]
    assert teaches_little(learning) == []
    assert teaches_little([2.0, 1.99]) == []  # too few readings to judge flat
    assert teaches_little([0.01, 0.0, 0.01], method="grpo") == []
    assert teaches_little([0.01, -0.02, 0.01]) == []  # a negative value: not a next-token loss


def test_running_job_and_smoke_run_both_report_it():
    job = {"curve": [[0, x] for x in (0.03, 0.02, 0.02)], "time": {"started": time.time()}, "moved_at": time.time()}
    assert "loss_near_zero" in {w["kind"] for w in warnings(job, {"loss": 0.02})}
    res = smoke_result({**job, "smoke": True}, {"state": "succeeded"})
    assert res["passed"] and "teach little" in res["loss_note"]
    assert "Note: training loss starts" in smoke_note(res)
    assert "loss_near_zero" not in {w["kind"] for w in warnings({**job, "reward_curve": [[0, 1]]}, {"loss": 0.02})}


# ------------------------------------------------------------------ the early check


def _clock(n, sps=2.0, total=100):
    t = time.time() - n * sps
    return {"first": [t, 1, None], "last": [t + n * sps, 1 + n, None], "recent": [], "total": total}


def test_early_check_says_speed_memory_loss_and_forecast():
    job = {"runtime": {"clock": _clock(5), "peak_memory_gb": 21.5, "usd_per_hour": 3.6},
           "curve": [[0, 2.1], [0, 1.9]], "loss_first": 2.1, "time": {"started": time.time() - 30}}
    note = early_note(job)
    assert "2.0 s/step" in note and "peak memory 21.5 GB" in note and "loss 2.1 → 1.9" in note
    assert "94 of 100 steps left" in note and "$" in note


def test_early_check_waits_for_its_first_steps_and_says_what_is_missing():
    assert early_note({"runtime": {"clock": _clock(2, sps=1.0)}}) is None
    note = early_note({"runtime": {"clock": _clock(6, total=0)}})
    assert "memory not logged" in note and "no loss lines seen" in note and "no finish time" in note


def test_early_check_reaches_the_agent_once_from_a_script_run(tmp_path):
    ctx, jobs = _ctx(tmp_path)
    run = ScriptRun(ctx)
    for i in range(1, 8):
        run.line(f"step {i}/50 loss={2 - i / 10}")
    run.first = [time.time() - 60, 1, None]
    run.dirty = True
    run.flush()
    run.dirty = True
    run.flush()
    assert [w["kind"] for w in jobs.said] == ["early_check"]
    assert "s/step" in jobs.said[0]["text"]


# ------------------------------------------------------------------ a crash loop


def test_a_container_crashing_at_start_again_and_again_is_said_once(tmp_path):
    ctx, jobs = _ctx(tmp_path)
    run = ScriptRun(ctx)
    t = 1000.0
    for line in ["=> Step 0: FROM base", "=> Step 3: RUN pip install torch", "Step 1: load model"]:
        run.line(line, now=t)  # an image build and a script's stages are not training steps
    for _ in range(CRASH_LOOP + 2):
        t += 20
        for line in ["Traceback (most recent call last):", '  File "/root/app.py", line 3, in <module>',
                     "FileNotFoundError: [Errno 2] No such file or directory: 'data/train.jsonl'",
                     "Runner failed with exit code 1"]:
            run.line(line, now=t)
    assert [w["kind"] for w in jobs.said] == ["crash_loop"]
    text = jobs.said[0]["text"]
    assert f"crashed {CRASH_LOOP} times" in text and "nothing is training" in text
    assert "FileNotFoundError" in text


def test_one_crash_or_provider_lines_alone_count_right(tmp_path):
    ctx, jobs = _ctx(tmp_path)
    run = ScriptRun(ctx)
    run.line("Traceback (most recent call last):", now=0)
    run.line("ValueError: bad", now=0)
    assert not jobs.said
    for t in (1, 30):
        run.line("Runner failed with exit code 137", now=t)
    assert not jobs.said  # the first runner line belongs to the traceback: two crashes so far
    run.line("Runner failed with exit code 137", now=60)
    assert [w["kind"] for w in jobs.said] == ["crash_loop"]


# ------------------------------------------------------------------ the end-of-job report


def _adapter(path, base):
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
    (path / "adapter_model.safetensors").write_bytes(b"x")


def test_report_of_a_finished_run_with_its_adapter(tmp_path):
    _adapter(tmp_path / "out" / "checkpoint-100", "Qwen/Qwen3-8B")
    job = {"steps_seen": {"first": [0, 1], "last": [9, 100], "total": 100, "declared": True},
           "curve": [[0, 2.0], [1, 0.8]],
           "command": "python train.py --output_dir out", "design_base_model": "Qwen/Qwen3-8B",
           "warned": ["forecast_1", "early_check", "loss_rising"], "began": time.time() - 60}
    r = report(job, tmp_path)
    assert "100 of 100 planned, all done" in r and "loss 2 → 0.8" in r
    assert "Warnings while it ran: loss rising." in r
    assert "LoRA adapter" in r and "the recipe's base model" in r and "NOT" not in r


def test_report_of_a_partial_run_and_a_base_mismatch(tmp_path):
    _adapter(tmp_path / "out", "/models/Llama-3.1-8B")
    job = {"steps_seen": {"last": [9, 40], "total": 100, "declared": True}, "curve": [[0, 2.0]], "output_dir": "out",
           "design_base_model": "Qwen/Qwen3-8B"}
    r = report(job, tmp_path)
    assert "stopped at step 40/100" in r
    assert "NOT the recipe's base model Qwen/Qwen3-8B" in r


def test_report_says_what_it_could_not_check(tmp_path):
    job = {"steps_seen": {"last": [9, 5], "declared": True}, "curve": []}
    assert "no planned total declared" in report(job, tmp_path)
    assert "not checked, no output folder" in report(job, tmp_path)
    assert "not on this machine" in check_weights("/vol/outputs/run", tmp_path, "m")
    assert "remote" in check_weights("s3://bucket/run", tmp_path, "m")
    (tmp_path / "empty").mkdir()
    assert "no adapter_config.json" in check_weights("empty", tmp_path, "m")
    old = tmp_path / "old"
    _adapter(old, "m")
    assert "written before this run started" in check_weights("old", tmp_path, "m", began=time.time() + 100)


def test_report_of_a_command_that_trains_nothing_is_empty(tmp_path):
    assert report({"command": "python eval.py"}, tmp_path) == ""
    assert "no step/loss lines seen" in report({"command": "python train.py --output_dir out"}, tmp_path)


def test_a_failed_script_job_carries_its_report(live):
    c = live.client(live.proj)
    script = "for i in 1 2 3; do echo \"OPENTRAIN_METRIC phase=train step=$i total=10 loss=1.$i\"; done; exit 2"
    r = c.post("/api/outside/call", {"name": "job_command", "input": {"title": "my sft", "command": script}})
    assert not r["is_error"], r["output"]
    jid = r["output"].split("job ")[1].split(" ")[0]
    job = json.loads(c.post("/api/outside/call", {"name": "job_wait", "input": {"job_id": jid, "timeout": 30}})["output"])
    assert job["state"] == "failed"
    assert "reached step 3" not in job["error"] and "3 of 10 planned" in job["error"]
    assert "loss 1.1 → 1.3" in job["error"]


# ------------------------------------------------------------------ time and money left in every turn


def test_state_line_says_time_and_money_left_only_under_a_limit(tmp_path):
    from opentrain.kernel.spend import set_limit
    from opentrain.kernel.turn_state import turn_state

    p = Project(tmp_path)
    sid = p.store.create("session", {"title": "t"})["id"]
    line = turn_state(p, sid)
    assert "left of the" not in line and "limit" not in line
    p.store.update("session", sid, {"metadata": {"autonomous": True, "auto_minutes": 120,
                                                 "auto_until": time.time() + 90 * 60, "run_id": "r1"}})
    set_limit(p.state, "r1", 25.0)
    line = turn_state(p, sid)
    assert "1 hour 29 minutes left of the time limit" in line or "1 hour 30 minutes left" in line
    assert "$25.00 left of the $25.00 spend limit the person set" in line
    p.store.update("session", sid, {"metadata": {"auto_until": time.time() - 5}})
    assert "time up" in turn_state(p, sid)


# ------------------------------------------------------------------ OpenTrain says what it left out


def test_scope_note_says_what_was_left_out_with_numbers():
    from opentrain.kernel.tools.train import scope_note

    assert scope_note(60, [(0, "x"), (20, "past limit=40")], "task") == "Taking 40 of 60 tasks: 20 past limit=40."
    assert scope_note(10, [(0, "past limit")], "task") == ""


def test_proving_says_which_asked_tasks_were_not_taken(live, monkeypatch):
    from opentrain.data.tasks import Store

    monkeypatch.setattr(Store, "ids", lambda self: ["a", "b", "c"])
    monkeypatch.setattr(Store, "__contains__", lambda self, i: i in ("a", "b", "c"))
    c = live.client(live.proj)
    r = c.post("/api/outside/call", {"name": "tasks_prove", "input": {
        "task_ids": ["a", "b", "c", "zz"], "limit": 2, "where": "local"}})
    assert not r["is_error"], r["output"]
    assert "Taking 2 of 4 tasks: 1 not training tasks here: zz; 1 past limit=2." in r["output"]
    jid = r["output"].split("job ")[1].split(" ")[0]
    c.post("/api/outside/call", {"name": "job_stop", "input": {"job_id": jid, "keep": False}})


def test_fireworks_says_how_many_examples_max_tokens_cut(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    import test_fireworks as tfw

    from opentrain.recipes.backends import JobStore, fireworks_worker
    TrainSpec = tfw.TrainSpec

    calls: list = []
    mod = tfw.fake_sdk(calls)
    import types

    training = types.ModuleType("fireworks.training")
    training.sdk = mod
    fw = types.ModuleType("fireworks")
    fw.training = training
    monkeypatch.setitem(sys.modules, "fireworks", fw)
    monkeypatch.setitem(sys.modules, "fireworks.training", training)
    monkeypatch.setitem(sys.modules, "fireworks.training.sdk", mod)
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name: tfw.CharTokenizer())
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-test")
    data = tmp_path / "train.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in tfw.ROWS) + "\n")
    store = JobStore(tmp_path)
    from opentrain.recipes.backends.tinker import hf_messages, hf_supervised_tokens

    lengths = [len(hf_supervised_tokens(tfw.CharTokenizer(), hf_messages(r["messages"]), r.get("tools"))[0])
               for r in tfw.ROWS]
    spec = TrainSpec(base_model="qwen3p6-35b-a3b", data=data, epochs=1, batch_size=2, max_tokens=max(lengths) - 2)
    job = store.new("fireworks", spec, usd_per_mtok=2.14, fireworks_model="qwen3p6-35b-a3b", tokenizer="t")
    fireworks_worker.run(store, store.load(job["job_id"]))
    logs = "\n".join(store.logs(job["job_id"], 200))
    assert "longer than max_tokens=" in logs and "were cut there" in logs


def test_a_url_import_cut_at_the_row_cap_says_so(live, monkeypatch):
    from opentrain.data import sources

    rows = [{"prompt": f"q{i}", "completion": f"a{i}"} for i in range(5)]
    monkeypatch.setattr(sources, "is_remote", lambda p: str(p).startswith("https://"))
    monkeypatch.setattr(sources, "read", lambda path, cache, file=None, limit=None, **kw: (rows[:limit], {"url": path}))
    c = live.client(live.proj)
    r = c.post("/api/outside/call", {"name": "dataset_import", "input": {
        "name": "web", "path": "https://example.com/rows.jsonl", "limit": 5}})
    assert not r["is_error"], r["output"]
    assert "took the first 5 rows of the source; it may have more" in r["output"]


# ------------------------------------------------------------------ review fixes: what counts as a step


def test_build_lines_and_script_stages_are_not_steps():
    for line in ["=> Step 0: FROM base", "=> Step 3: RUN pip install", "#5 [2/4] RUN pip install x",
                 "Step 1: load model", "Step 2/5 : RUN apt-get update"]:
        r = parse(line)
        assert not r or "step" not in r, line
    assert parse("Step 3 | lr 1e-4")["step"] == 3


def test_a_bare_total_key_is_not_a_planned_total():
    assert _p("{'total': 1200, 'kept': 1000}") is None
    assert _p("{'step': 4, 'total': 100, 'loss': 1.0}") == {"step": 4, "total": 100, "loss": 1.0}
    assert parse("{'step': NaN, 'loss': 1.0}") is None or "step" not in parse('{"step": NaN, "loss": 1.0}')


def _bar(n, total):
    return f" {n * 100 // total}%|█| {n}/{total} [00:01<00:10]"


def test_an_eval_bar_does_not_move_the_training_clock(tmp_path):
    ctx, _ = _ctx(tmp_path)
    run = ScriptRun(ctx)
    run.line(_bar(10, 200))
    run.line("{'loss': 1.0, 'epoch': 0.1}")
    run.line(_bar(16, 16))  # an eval inside the run
    run.line(_bar(11, 200))
    assert (run.step, run.total) == (11, 200)


def test_a_data_pass_before_training_gives_way_to_the_training_bar(tmp_path):
    ctx, _ = _ctx(tmp_path)
    run = ScriptRun(ctx)
    run.line(_bar(5000, 5000))  # tokenising 5000 rows
    run.line(_bar(1, 200))
    run.line(_bar(2, 200))
    assert (run.step, run.total) == (2, 200)


def test_a_bar_that_restarts_each_epoch_carries_on(tmp_path):
    ctx, _ = _ctx(tmp_path)
    run = ScriptRun(ctx)
    run.line(_bar(100, 100) + " loss=1.0")
    run.line(_bar(1, 100) + " loss=0.9")
    run.line(_bar(5, 100) + " loss=0.8")
    assert run.step == 105 and run.total is None


def test_a_trusted_step_source_outranks_a_bare_bar(tmp_path):
    ctx, _ = _ctx(tmp_path)
    run = ScriptRun(ctx)
    run.line(_bar(400, 1000))
    run.line("step 3/50 loss=1.2")
    run.line(_bar(401, 1000))
    assert (run.step, run.total) == (3, 50)


def test_reading_and_recording_never_fail_the_job(tmp_path):
    ctx, jobs = _ctx(tmp_path)
    run = ScriptRun(ctx)

    def broken(*a, **k):
        raise RuntimeError("store is down")

    jobs.store.update = broken
    run.line("step 1/10 loss=1.0")
    run.flush()  # no exception
    run.line("\x00{{{" * 100)
    assert run.step == 1


def test_chained_and_every_rank_tracebacks_are_one_crash(tmp_path):
    ctx, jobs = _ctx(tmp_path)
    run = ScriptRun(ctx)
    t = 0.0
    for _ in range(2):
        t += 30
        for line in ["Traceback (most recent call last):", "KeyError: 'x'",
                     "During handling of the above exception, another exception occurred:",
                     "Traceback (most recent call last):", "ValueError: bad row",
                     "[rank0]: Traceback (most recent call last):", "[rank0]: ValueError: bad row",
                     "[rank1]: Traceback (most recent call last):", "[rank1]: ValueError: bad row",
                     "torch.distributed.elastic.multiprocessing.errors.ChildFailedError:"]:
            run.line(line, now=t)
    assert run.crashes == 2 and not jobs.said


# ------------------------------------------------------------------ review fixes: the weights check


def test_a_cache_snapshot_path_is_read_as_its_repo_or_said_unknown(tmp_path):
    snap = "/root/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/abc123"
    _adapter(tmp_path / "a", snap)
    assert "the recipe's base model" in check_weights("a", tmp_path, "Qwen/Qwen3-8B", fetch=_no_hub)
    _adapter(tmp_path / "b", "/data/snapshots/abc123")
    assert "could not tell" in check_weights("b", tmp_path, "Qwen/Qwen3-8B", fetch=_no_hub)


def _no_hub(*a, **k):
    raise OSError("offline")


def _safetensors(path, names):
    import struct

    header = json.dumps({n: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]} for n in names}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0\0\0")


def _lora(path, base, modules):
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
    _safetensors(path / "adapter_model.safetensors",
                 [f"base_model.model.{m}.lora_{ab}.weight" for m in modules for ab in "AB"])


def test_adapter_layer_names_that_the_served_checkpoint_lacks_are_reported(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        f"model.language_model.layers.{i}.self_attn.q_proj.weight": "m.safetensors" for i in range(2)}}))
    _lora(tmp_path / "bad", str(base), [f"model.layers.{i}.self_attn.q_proj" for i in range(2)])
    r = check_weights("bad", tmp_path, str(base))
    assert "only 0 of 2 adapter layers match" in r and "ignored when it is served" in r
    _lora(tmp_path / "good", str(base), [f"model.language_model.layers.{i}.self_attn.q_proj" for i in range(2)])
    assert "all 2 adapter layers match" in check_weights("good", tmp_path, str(base))


def test_adapter_names_are_checked_against_the_hub_headers_only(tmp_path):
    import struct

    names = ["model.layers.0.mlp.down_proj.weight"]
    header = json.dumps({n: {} for n in names}).encode()
    blob = struct.pack("<Q", len(header)) + header

    def fetch(url, start=None, length=None):
        if url.endswith("index.json"):
            raise OSError("404")
        assert url.endswith("/model.safetensors") and length is not None  # a ranged read, never the weights
        return blob[start:start + length]

    _lora(tmp_path / "a", "org/tiny", ["model.layers.0.mlp.down_proj"])
    assert "all 1 adapter layers match org/tiny" in check_weights("a", tmp_path, None, fetch=fetch)
    assert "could not be read here" in check_weights("a", tmp_path, None, fetch=_no_hub)
