"""A failed job's kind comes from its own error and traceback, never from OpenTrain's own lines; a curve's direction is
a fact, not a warning; a python grader imports its own modules and says the real exception; a seed that cannot fill
the template is said before anything runs."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from opentrain.evals import graders
from opentrain.kernel import failures
from opentrain.kernel.tool import ToolError

# ------------------------------------------------------------------ classify


def test_a_lost_modal_worker_is_the_providers_not_hub_kernels_from_opentrains_own_warning():
    log = ["step 90/90 reward 0.887", "186 of 186 adapter layers match",
           failures.OWN + "warning: measured 31 s/step; the libraries said at start: Using hub kernels for "
                          "kernels-community/activation",
           "Runner failed with exception: Worker disappeared, in-progress inputs will be re-scheduled.",
           "step 16/90 reward 0.41"]
    f = failures.classify(log, "ModalError: the run failed on Modal (RemoteError: )")
    assert f["kind"] == "infrastructure", f
    assert "Worker disappeared" in f["evidence"] and "hub kernels" not in f["evidence"]
    assert failures.classify(["Runner failed with exception: Traceback ... ValueError"])["kind"] == "server_crash"


def test_opentrains_own_lines_are_never_evidence(tmp_path):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project

    jobs = Jobs(Project(tmp_path))
    job = jobs.store.create("job", {"kind": "train", "title": "t", "state": "running"})
    jobs.say_warnings(job["id"], job, [{"kind": "x", "text": "the server restarted; use_kernels=True"}])
    lines = jobs.logs(job["id"])
    assert lines and all(ln.startswith(failures.OWN) for ln in lines)
    assert failures.classify(lines)["kind"] == failures.UNKNOWN


def test_a_collective_timeout_is_a_timeout_and_a_timeout_setting_is_not():
    nccl = ("[rank0]:[E1220 13:41:34] [Rank 0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=812, "
            "OpType=ALLREDUCE, NumelIn=1, Timeout(ms)=600000) ran for 600012 milliseconds before timing out.")
    assert failures.classify(["step 3/90", nccl])["kind"] == "timeout"
    assert failures.classify(["config: timeout=600 --timeout 3600", "done"])["kind"] == failures.UNKNOWN
    assert failures.classify([], "modal.exception.FunctionTimeoutError: Function timed out")["kind"] == "timeout"


def test_a_library_traceback_beats_memory_words_elsewhere_in_the_log():
    log = ["memory limit: 80 GB", "OOM guard on, kernels-community/activation loaded", "step 2/40",
           "Traceback (most recent call last):", '  File "/app/train.py", line 12, in <module>',
           "    main()", '  File "/usr/lib/python3/site-packages/trl/trainer.py", line 99, in main',
           "    self.collate(batch)", "TypeError: collate() got an unexpected keyword argument 'pad'"]
    f = failures.classify(log, "RuntimeError: exit code 1")
    assert f["kind"] == "import" and "unexpected keyword argument" in f["evidence"], f
    assert "trl/trainer.py" in f["traceback"]


def test_out_of_memory_is_read_in_its_real_forms_only():
    assert failures.classify(["torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB"])["kind"] == "oom"
    assert failures.classify(["RuntimeError: CUDA error: out of memory"])["kind"] == "oom"
    assert failures.classify(["Out of memory: Killed process 4242 (python)"])["kind"] == "oom"
    assert failures.classify(["Container exited with code 137 (OOM killed)"])["kind"] == "oom"
    assert failures.classify(["the OOM guard is on", "memory limit 80 GB"])["kind"] == failures.UNKNOWN
    assert failures.classify(["run.sh: line 2: 4242 Killed   python train.py"])["kind"] == "killed"


def test_a_chained_traceback_is_read_from_its_first_exception():
    log = ["Traceback (most recent call last):", '  File "/app/a.py", line 3, in f',
           "torch.OutOfMemoryError: CUDA out of memory.", "",
           "During handling of the above exception, another exception occurred:", "",
           "Traceback (most recent call last):", '  File "/app/a.py", line 9, in g', "RuntimeError: worker failed"]
    assert failures.classify(log)["kind"] == "oom"


def test_an_unknown_failure_quotes_its_own_last_traceback():
    log = ["step 4/40", "Traceback (most recent call last):", '  File "/app/x.py", line 7, in run',
           "    go()", "modal.exception.RemoteError: lost"]
    f = failures.classify(log, "ModalError: the run failed on Modal (RemoteError: )")
    assert f["kind"] == failures.UNKNOWN and f["evidence"] == "modal.exception.RemoteError: lost"
    n = failures.note(f)
    assert "Last traceback lines:" in n and 'File "/app/x.py", line 7' in n and "About:" in n
    assert failures.is_unknown("other") and failures.about({"kind": "oom", "fix": "old"}) == "old"


@pytest.mark.parametrize("kind", sorted(failures.ABOUT))
def test_what_a_kind_means_is_facts_not_one_prescribed_step(kind):
    text = failures.ABOUT[kind]
    for order in ("Fix that", "run again.", "Rerun it", "Retry once", "Do not ", "Never ", "stop at the first"):
        assert order not in text, (kind, order)


# ------------------------------------------------------------------ curves


def test_a_rising_grpo_loss_is_a_trend_with_numbers_not_a_warning():
    now = 10_000.0
    job = {"method": "rl", "time": {"started": now - 600}, "moved_at": now,
           "curve": [[i / 20, 0.01 * i] for i in range(20)], "reward_curve": [[i / 20, 0.2 + 0.02 * i] for i in range(20)],
           "series": {"kl": [[i / 20, 0.001 * i] for i in range(20)]},
           "runtime": {"clock": {"first": [0.0, 1, None], "last": [600.0, 21, None], "total": 90}}}
    kinds = [w["kind"] for w in failures.warnings(job, {"loss": 0.19}, now)]
    assert "loss_rising" not in kinds and not any("rising" in k for k in kinds)
    t = failures.trend([0.0, 0.1, 0.2, 0.3])
    assert t["first_mean"] == 0.05 and t["recent_mean"] == 0.25 and t["change"] == 0.2 and t["window"] == 2
    said = " ".join(w["text"] for w in failures.warnings(job, {"loss": 0.19}, now))
    assert "loss up" in said and "reward up" in said and "kl up" in said
    for verdict in ("bad", "wrong", "worse", "rising"):
        assert verdict not in said.split("the libraries")[0], verdict


# ------------------------------------------------------------------ python graders


def test_a_python_grader_imports_a_file_next_to_it_here_and_on_a_gpu(tmp_path):
    mod = f"helpers_{uuid.uuid4().hex[:8]}"
    (tmp_path / "graders").mkdir()
    (tmp_path / "graders" / f"{mod}.py").write_text("def same(a, b):\n    return a.strip() == b.strip()\n")
    (tmp_path / "graders" / "reward.py").write_text(
        f"from {mod} import same\n\ndef reward(prompt, answer, reference):\n    return 1.0 if same(answer, reference) else 0.0\n")
    spec = graders.check({"type": "python", "path": "graders/reward.py"}, tmp_path)
    assert graders.grade(spec, "q", " 4", "4", directory=tmp_path).score == 1.0
    mods = graders.reward_modules(spec, tmp_path)
    assert list(mods) == [f"{mod}.py"]
    fn = graders.load_reward(graders.reward_source(spec, tmp_path), modules=mods)  # as the GPU loads it
    assert fn("q", "4", "4")[0] == 1.0


def test_a_failing_grader_says_its_real_exception_and_where(tmp_path):
    (tmp_path / "reward.py").write_text("import json\n\ndef reward(prompt, answer, reference):\n"
                                        "    return json.loads(answer)['score']\n")
    with pytest.raises(graders.GraderError) as e:  # a crash is no verdict on the answer
        graders.grade({"type": "python", "path": "reward.py"}, "q", "not json", "1", directory=tmp_path)
    said = str(e.value)
    assert "JSONDecodeError" in said and "reward.py" in said and "line 4" in said and "package" not in said


# ------------------------------------------------------------------ data generate


def test_seeds_that_lack_the_templates_keys_are_named_before_anything_runs(tmp_path):
    from opentrain.data import generate as G
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project
    from opentrain.kernel.tools import data

    tpl = "Write {n} lines about {domain} in a {style} voice using {terms}. {{\"prompt\": \"...\"}}"
    assert G.template_fields(tpl) == ["n", "domain", "style", "terms"]
    gap = G.missing_fields(tpl, [{"file": "data/gen_seeds.json"}])
    assert gap["example"]["missing"] == ["domain", "style", "terms"] and gap["seeds_lacking"] == 1
    assert G.missing_fields(tpl, [{"domain": "a", "style": "b", "terms": "c"}]) is None
    assert G.missing_fields("Write {n} rows about {seed}.", ["x"]) is None

    project = Project(tmp_path, state=tmp_path / "state")
    project.services["jobs"] = Jobs(project, loop=None)
    ctx = SimpleNamespace(project=project, session_id=project.create_session()["id"])
    with pytest.raises(ToolError, match=r"seed 1 has keys file and lacks domain, style, terms\. Nothing was run"):
        data.dataset_generate(ctx, "gen", "Write dictation text.", seeds=[{"file": "data/gen_seeds.json"}],
                              template=tpl, heldout=1.0)
    assert project.services["jobs"].list() == []
