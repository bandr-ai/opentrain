"""Model folders a finished job wrote, that never became a version, are listed in the deliverable as candidates
(where, kind, base, the job that wrote them), never picked, gated or shipped; a score is tied to one only from an
eval that names the folder as its model; registering one as a version takes it off that list."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from opentrain.app import delivery
from opentrain.evals import candidates
from opentrain.evals.registry import Registry
from opentrain.kernel.job_facts import wrote

R6 = Path(__file__).parent / "fixtures" / "r6_dictation"
"""R6 dictation: the agent pulled a fine-tuned Cohere Nano into models/nano-dev-r1 from its shell at 08:13:48,
after the Modal training job ended (08:06) and before job job_000Xiwut2r1ETAHWFyf0ILxe7e started scoring it
(08:13:53). No OpenTrain job wrote that folder, so OpenTrain's record cannot say where those weights came from;
the score job only read them. A job that does write such a folder is what gets it listed."""


def _project(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    return proj, proj / ".opentrain"


def _export(folder: Path) -> None:
    folder.mkdir(parents=True)
    shutil.copy(R6 / "nano-dev-r1-config.json", folder / "config.json")
    (folder / "model.safetensors").write_bytes(b"")


def _job(proj: Path, began: float, **kw) -> dict:
    job = json.loads((R6 / "score-r1-job.json").read_text())
    job.update(workdir=str(proj), outputs=None, **kw)
    job["wrote"] = wrote(proj / "no-outputs", None, proj, began, in_workdir=True)
    return job


def test_the_r6_score_job_read_the_export_but_did_not_write_it_so_nothing_is_listed(tmp_path):
    proj, state = _project(tmp_path)
    _export(proj / "models" / "nano-dev-r1")  # written from the shell, before the job began
    job = _job(proj, time.time() + 5)  # the score job began after: it wrote nothing under models/
    assert candidates.from_job(state, job, proj) == []
    assert not (proj / "opentrain-delivery").exists()


def test_a_job_that_wrote_a_model_folder_lists_it_as_written_by_that_job(tmp_path):
    proj, state = _project(tmp_path)
    began = time.time() - 5
    _export(proj / "models" / "nano-dev-r1")  # the export job wrote it while it ran
    job = _job(proj, began, id="job_export", title="Export r1")
    (rec,) = candidates.from_job(state, job, proj)
    assert rec["where"] == "models/nano-dev-r1" and rec["kind"] == "full model" and rec["base"] == "cohere_asr_v2"
    out = proj / "opentrain-delivery"
    facts = json.loads((out / "delivery.json").read_text())
    (c,) = facts["candidates"]
    assert c["where"] == "models/nano-dev-r1" and c["used_by"][0]["job"] == "job_export"
    assert facts["live"] is None and facts["versions"] == []  # listed, not picked or put live
    readme = (out / "README.md").read_text()
    assert "### `models/nano-dev-r1`" in readme and "Written by job job_export (Export r1)" in readme
    assert str(tmp_path) not in readme and str(tmp_path) not in json.dumps(facts)  # no machine paths
    assert "bench.py" not in readme  # no commands
    assert "1 model folder(s)" in delivery.line(state)


def test_config_without_weights_is_not_a_model(tmp_path):
    proj, state = _project(tmp_path)
    began = time.time() - 5
    (proj / "out").mkdir()
    (proj / "out" / "config.json").write_text("{}")
    (proj / "out" / "training_args.bin").write_bytes(b"")
    assert candidates.from_job(state, _job(proj, began), proj) == []


def test_a_folder_registered_as_a_version_leaves_the_candidates(tmp_path):
    proj, state = _project(tmp_path)
    began = time.time() - 5
    weights = proj / "models" / "nano-dev-r1"
    _export(weights)
    candidates.from_job(state, _job(proj, began), proj)
    Registry(state).add(run_id=None, base_model="CohereLabs/cohere-transcribe-2.0-nano", backend="local",
                        checkpoint=str(weights.resolve()))
    assert candidates.listed(state) == []
    assert json.loads((proj / "opentrain-delivery" / "delivery.json").read_text())["candidates"] == []


def test_an_eval_ties_its_score_only_when_it_names_the_folder_as_its_model(tmp_path):
    proj, state = _project(tmp_path)
    began = time.time() - 5
    _export(proj / "models" / "nano-dev-r1")
    candidates.from_job(state, _job(proj, began), proj)
    other = {"id": "eval_0", "target": "base", "dataset": "d", "split": "practice",
             "source": {"run": "scripts/predict.sh models/nano-dev-r1"}, "summary": {"mean_score": 0.5, "graded": 30}}
    assert candidates.from_eval(state, other, proj) == []  # its command names the folder; its model is not it
    named = {"id": "eval_1", "target": "models/nano-dev-r1", "dataset": "d", "split": "practice",
             "slice": "practice", "summary": {"mean_score": 0.7, "graded": 30}}
    (r,) = candidates.from_eval(state, named, proj)
    assert r["eval"] == "eval_1" and r["mean_score"] == 0.7
    readme = (proj / "opentrain-delivery" / "README.md").read_text()
    assert "Eval eval_1 (recorded as models/nano-dev-r1) on d practice: mean score 0.7 over 30 rows" in readme
    assert "eval_0" not in readme


def test_an_eval_that_named_the_folder_by_its_absolute_path_shows_no_path_in_the_deliverable(tmp_path):
    proj, state = _project(tmp_path)
    began = time.time() - 5
    _export(proj / "models" / "nano-dev-r1")
    candidates.from_job(state, _job(proj, began), proj)
    absolute = str((proj / "models" / "nano-dev-r1").resolve())
    named = {"id": "eval_1", "target": absolute, "dataset": "d", "split": "practice", "slice": "practice",
             "summary": {"mean_score": 0.7, "graded": 30}}
    (r,) = candidates.from_eval(state, named, proj)
    assert r["recorded_as"] is None
    readme = (proj / "opentrain-delivery" / "README.md").read_text()
    assert "Eval eval_1 on d practice: mean score 0.7 over 30 rows" in readme
    assert str(tmp_path) not in readme and str(tmp_path.resolve()) not in readme


def test_a_name_shown_to_others_is_never_a_path_on_this_machine():
    assert candidates.shown_name("/Users/x/ckpt") is None
    assert candidates.shown_name("~/ckpt") is None
    assert candidates.shown_name("C:\\run\\ckpt") is None
    assert candidates.shown_name("models/nano") == "models/nano"
    assert candidates.shown_name("modal/qwen") == "modal/qwen"
