"""Weights a finished job or an eval used, that never became a version, are listed in the deliverable as available
candidates (path, what used them, the command), never picked, gated or shipped; registering one as a version
takes it off that list."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from opentrain.app import delivery
from opentrain.evals import candidates
from opentrain.evals.registry import Registry

R6 = Path(__file__).parent / "fixtures" / "r6_dictation"
"""R6 dictation: the agent exported a fine-tuned Cohere Nano to models/nano-dev-r1 with a shell command, scored it
with its own script in job job_000Xiwut2r1ETAHWFyf0ILxe7e (exit 0, 08:15), and the run was killed at 08:41 with no
handoff and no version: nothing in OpenTrain's record pointed at those weights (77.9% on the sealed test)."""


def _r6(tmp_path):
    proj, work = tmp_path / "proj", tmp_path / "code"
    proj.mkdir()
    weights = work / "models" / "nano-dev-r1"
    weights.mkdir(parents=True)
    shutil.copy(R6 / "nano-dev-r1-config.json", weights / "config.json")
    (weights / "model.safetensors").write_bytes(b"")
    job = json.loads((R6 / "score-r1-job.json").read_text())
    job["workdir"] = str(work)
    return proj / ".opentrain", work, weights, job


def test_the_r6_scored_export_is_a_listed_candidate_when_the_run_ends(tmp_path):
    state, work, weights, job = _r6(tmp_path)
    (rec,) = candidates.from_job(state, job, work)
    assert rec["path"] == str(weights.resolve()) and rec["kind"] == "full model" and rec["base"] == "cohere_asr_v2"
    out = state.parent / "opentrain-delivery"
    facts = json.loads((out / "delivery.json").read_text())
    (c,) = facts["candidates"]
    assert c["path"] == str(weights.resolve()) and c["used_by"][0]["job"] == "job_000Xiwut2r1ETAHWFyf0ILxe7e"
    assert facts["live"] is None and facts["versions"] == []  # listed, not picked or put live
    readme = (out / "README.md").read_text()
    assert str(weights.resolve()) in readme and "scripts/bench.py cohere models/nano-dev-r1" in readme
    assert "They are not registry versions: not gated, not served" in readme
    assert "1 folder(s) of weights" in delivery.line(state)


def test_a_folder_registered_as_a_version_leaves_the_candidates(tmp_path):
    state, work, weights, job = _r6(tmp_path)
    candidates.from_job(state, job, work)
    Registry(state).add(run_id=None, base_model="CohereLabs/cohere-transcribe-2.0-nano", backend="local",
                        checkpoint=str(weights.resolve()))
    assert candidates.listed(state) == []
    assert json.loads((state.parent / "opentrain-delivery" / "delivery.json").read_text())["candidates"] == []


def test_an_eval_scored_from_a_predictions_command_records_its_weights(tmp_path):
    state, work, weights, _ = _r6(tmp_path)
    rec = {"id": "eval_1", "target": "nano-r1", "dataset": "d", "split": "practice", "slice": "practice",
           "source": {"run": f"scripts/predict.sh {weights}"}, "summary": {"mean_score": 0.7, "graded": 30}}
    (r,) = candidates.from_eval(state, rec, work)
    assert r["eval"] == "eval_1" and r["mean_score"] == 0.7
    readme = (state.parent / "opentrain-delivery" / "README.md").read_text()
    assert "Eval eval_1 (recorded as nano-r1) on d practice: mean score 0.7 over 30 rows" in readme


def test_a_command_that_names_no_weights_records_nothing(tmp_path):
    state, work, _, job = _r6(tmp_path)
    assert candidates.from_job(state, {**job, "command": "python scripts/bench.py data/x.json"}, work) == []
    assert not (state.parent / "opentrain-delivery").exists()
