"""A failure OpenTrain raises itself is stored with the kind it was raised with; the classifier reads only
exception lines and plain output, never a traceback's frames; the twelve failed jobs of one real round are
never called hub kernels."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from opentrain.kernel import failures

FIXTURES = sorted((Path(__file__).parent / "fixtures" / "r7_failures").glob("*.json"))


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def test_there_are_twelve_recorded_failures():
    assert len(FIXTURES) == 12


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_no_recorded_failure_of_opentrains_own_is_called_hub_kernels(path):
    rec = _load(path)
    f = failures.classify(rec["log"], rec["error"], job_kind=rec["job_kind"])
    assert f["kind"] != "hub_kernels", f
    assert not f["evidence"].lstrip().startswith("File "), f


def test_the_recorded_mps_out_of_memory_stays_oom_with_the_local_note():
    for stem in ("92sR6mdh", "9Dm301mQ"):
        rec = _load(next(p for p in FIXTURES if p.stem == stem))
        f = failures.classify(rec["log"], rec["error"], job_kind=rec["job_kind"])
        assert f["kind"] == "oom" and "MPS backend out of memory" in f["evidence"]
        assert f["about"] == failures.OOM_LOCAL and "a smaller `device_batch`" not in f["about"]
    assert "device_batch" in failures.classify(["torch.OutOfMemoryError: CUDA out of memory"], job_kind="train")["about"]


def test_a_traceback_frame_with_a_kernel_path_and_line_429_is_no_sign():
    frame = '  File "/x/kernel/foo.py", line 429, in bar'
    log = ["Traceback (most recent call last):", frame, "    rate_limit_kernel(429)", "ValueError: nothing here"]
    f = failures.classify(log)
    assert f["kind"] == failures.UNKNOWN and f["evidence"] == "ValueError: nothing here"
    assert failures.classify([frame])["kind"] == failures.UNKNOWN
    assert failures.classify([], frame)["kind"] == failures.UNKNOWN


@pytest.mark.parametrize("line", [
    "OSError: kernels-community/activation: 429 Client Error: Too Many Requests for url",
    "RuntimeError: failed to fetch hub kernel kernels-community/flash-attn (HTTP 429)",
    "ValueError: kernels-community/activation is not trusted",
    "Error loading hub kernels: rate limit reached",
])
def test_a_real_hub_kernel_error_still_matches(line):
    assert failures.classify([line])["kind"] == "hub_kernels"


def test_a_failure_raised_by_opentrain_keeps_its_kind_and_facts():
    exc = failures.JobFailure("the predict command ran past 1800s", kind="predict_timeout", facts={"timeout_s": 1800})
    r = exc.record("eval")
    assert r["kind"] == "predict_timeout" and r["facts"] == {"timeout_s": 1800}
    assert r["about"] == failures.ABOUT["predict_timeout"]


def test_an_opentrain_failure_carrying_a_commands_output_takes_the_kind_of_that_output():
    out = ["Traceback (most recent call last):", '  File "/app/predict.py", line 3, in <module>',
           "RuntimeError: MPS backend out of memory (MPS allocated: 4.68 GiB)"]
    r = failures.JobFailure("the predict command exited 1", kind="predict_exit", facts={"exit": 1},
                            output=out).record("eval")
    assert r["kind"] == "oom" and r["raised"] == "predict_exit" and r["facts"] == {"exit": 1}
    assert r["about"] == failures.OOM_LOCAL
    plain = failures.JobFailure("the predict command exited 2", kind="predict_exit",
                                output=["usage: predict.py [-h]", "predict.py: error: unrecognized arguments"])
    assert plain.record("eval")["kind"] == "predict_exit"


def test_the_runner_stores_a_raised_failure_and_marks_its_own_traceback(tmp_path):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project

    jobs = Jobs(Project(tmp_path), loop=None)

    def work(ctx):
        ctx.log("loading model")
        raise failures.JobFailure("followed after a server restart: no record of its entry ending was found",
                                  kind="restart_lost", facts={"provider_state": "stopped"})

    job = jobs.start_local(None, "command", "t", work)
    for _ in range(200):
        if jobs.get(job["id"])["state"] != "running":
            break
        time.sleep(0.02)
    j = jobs.get(job["id"])
    assert j["state"] == "failed" and j["failure"]["kind"] == "restart_lost"
    assert j["failure"]["facts"] == {"provider_state": "stopped"}
    lines = jobs.logs(job["id"])
    frames = [ln for ln in lines if 'File "' in ln]
    assert frames and all(ln.startswith(failures.OWN) for ln in frames)
    assert "loading model" in lines


def test_the_runner_reads_a_third_party_error_from_its_message_not_opentrains_frames(tmp_path):
    from opentrain.kernel.jobs import Jobs
    from opentrain.kernel.project import Project

    jobs = Jobs(Project(tmp_path), loop=None)

    def work(ctx):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")

    job = jobs.start_local(None, "eval", "t", work)
    for _ in range(200):
        if jobs.get(job["id"])["state"] != "running":
            break
        time.sleep(0.02)
    f = jobs.get(job["id"])["failure"]
    assert f["kind"] == "oom" and f["about"] == failures.OOM_LOCAL


def test_a_predict_command_that_runs_past_its_limit_raises_its_kind(tmp_path, monkeypatch):
    from opentrain.evals import frozen

    monkeypatch.setattr(frozen, "slice_ids", lambda *a, **k: [])
    monkeypatch.setattr(frozen.Datasets, "meta", lambda self, name: {})
    monkeypatch.setattr(frozen.Datasets, "heldout_rows", lambda self, name: [])
    with pytest.raises(failures.JobFailure) as got:
        frozen.predict(tmp_path, tmp_path, "d", "practice", "sleep 5", timeout=0.3)
    assert got.value.kind == "predict_timeout" and isinstance(got.value, frozen.FrozenError)
    with pytest.raises(failures.JobFailure) as got:
        frozen.predict(tmp_path, tmp_path, "d", "practice", "echo boom >&2; exit 3")
    assert got.value.kind == "predict_exit" and got.value.facts["exit"] == 3 and "boom" in got.value.output
    with pytest.raises(failures.JobFailure) as got:
        frozen.predict(tmp_path, tmp_path, "d", "practice", "true")
    assert got.value.kind == "predict_exit" and got.value.facts == {"exit": 0, "wrote_predictions": False,
                                                                    "slice": "practice"}

