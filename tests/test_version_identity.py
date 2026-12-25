"""One identity per model version: every eval (OpenTrain's own, a command's predictions, a scoring command's metric)
attaches to the version its target names, so the gate, the comparison page, the report and the deliverable agree."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from opentrain.data import datasets as dsm
from opentrain.evals import frozen
from opentrain.evals import registry as regm
from opentrain.evals.registry import Registry, RegistryError
from opentrain.kernel import plan
from opentrain.kernel.store import Store


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def _frozen_test(tmp_path, n=120):
    """A project (its state in ``proj/.opentrain``) with a frozen per-row test ``t`` of ``n`` held-out rows."""
    proj = tmp_path / "proj"
    proj.mkdir()
    state = proj / ".opentrain"
    ds = dsm.Datasets(state)
    ds.add("t", [{"prompt": f"item {i}", "completion": f"answer {i}"} for i in range(n)], heldout=1.0)
    ds.add("t", [{"prompt": f"train {i}", "completion": "x"} for i in range(4)], heldout=0.0)
    ds.update_meta("t", grader={"type": "exact"})
    frozen.freeze(state, proj, "t")
    rows = {r["id"]: r for r in ds.heldout_rows("t")}
    return proj, state, rows


def _answers(state, rows, which, right):
    ids = frozen.test_of(state, "t")[which]
    return {i: (dsm.reference_of(rows[i]) if k < right * len(ids) else "wrong") for k, i in enumerate(ids)}


def _adapter(tmp_path, name="adapter", base="org/base"):
    d = tmp_path / name
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base, "r": 8}))
    (d / "adapter_model.safetensors").write_bytes(b"weights")
    return d


def test_names_belong_to_one_version_and_resolve_exactly(tmp_path):
    reg = Registry(tmp_path)
    v1 = reg.add(run_id=None, base_model="m", backend="fake", checkpoint="fake://1", names=["picker-2b"])
    v2 = reg.add(run_id=None, base_model="m", backend="fake", checkpoint="fake://2")
    assert reg.resolve("picker-2b") == v1.version and reg.resolve(f"opentrain/{v2.version}") == v2.version
    assert reg.resolve("picker") is None and reg.resolve("picker-2b ") == v1.version
    with pytest.raises(RegistryError, match="already names v1"):
        reg.bind(v2.version, ["picker-2b"])
    with pytest.raises(RegistryError, match="form of a version id"):
        reg.bind(v2.version, ["v1"])
    assert reg.bind(v2.version, ["picker-0.8b"]).names == ["picker-0.8b"]


def test_a_final_scored_under_a_name_before_registration_is_the_versions_at_the_gate(tmp_path):
    """R6-8: the final was scored by a command under the label `picker`; the weights were registered after. The
    gate, reading the version, finds the final's evals; a later eval under the name is recorded for the version."""
    from opentrain.kernel.tools.data import gate_and_promote

    proj, state, rows = _frozen_test(tmp_path)
    base = frozen.score_predictions(state, proj, "t", _answers(state, rows, "final", 0.2), which="final",
                                    label="base-model")
    pick = frozen.score_predictions(state, proj, "t", _answers(state, rows, "final", 0.9), which="final",
                                    label="picker")
    assert "version" not in pick  # nothing was registered yet
    found = regm.resolve_outside(str(_adapter(tmp_path)))
    v = Registry(state).add_outside(found, names=["picker"])
    assert v.backend == "local" and v.base_model == "org/base"
    d = gate_and_promote(state, v, "base-model", on="t")
    assert d["promote"], d["reasons"]
    assert d["candidate_eval"] == pick["id"] and d["baseline_eval"] == base["id"]
    assert Registry(state).current().version == v.version
    later = frozen.score_predictions(state, proj, "t", _answers(state, rows, "practice", 0.9), which="practice",
                                     label="picker")
    assert later["version"] == v.version
    # the deliverable was written from the record: the live version, where it is, its recorded scores
    readme = (proj / "opentrain-delivery" / "README.md").read_text()
    assert f"Live (promoted by the gate): {v.version}" in readme and pick["id"] in readme
    assert "opentrain model serve" in readme and str(found["checkpoint"]) in readme
    facts = json.loads((proj / "opentrain-delivery" / "delivery.json").read_text())
    assert facts["live"] == v.version and facts["by"] == "opentrain"


def test_the_deliverable_exists_from_the_first_version_and_never_overwrites_a_folder_it_did_not_write(tmp_path):
    from opentrain.app import delivery

    proj = tmp_path / "proj"
    proj.mkdir()
    state = proj / ".opentrain"
    Registry(state).add(run_id=None, base_model="m", backend="modal", checkpoint="modal://job1")
    readme = (proj / "opentrain-delivery" / "README.md").read_text()
    assert "No version has been promoted" in readme and "modal volume get opentrain adapters/job1" in readme
    other = tmp_path / "p2"
    (other / "opentrain-delivery").mkdir(parents=True)
    (other / "opentrain-delivery" / "notes.txt").write_text("mine")
    Registry(other / ".opentrain").add(run_id=None, base_model="m", backend="fake", checkpoint="fake://x")
    assert delivery.refresh(other / ".opentrain") is None
    assert sorted(p.name for p in (other / "opentrain-delivery").iterdir()) == ["notes.txt"]


def test_the_deliverable_names_the_best_recorded_score_in_the_metrics_direction(tmp_path):
    from opentrain.app import delivery
    from opentrain.evals.datasets import save

    proj = tmp_path / "proj"
    proj.mkdir()
    state = proj / ".opentrain"
    reg = Registry(state)
    a = reg.add(run_id=None, base_model="m", backend="fake", checkpoint="fake://a").version
    b = reg.add(run_id=None, base_model="m", backend="fake", checkpoint="fake://b").version
    for i, (who, wer) in enumerate(((a, 0.2), (b, 0.1))):
        save(state, {"id": f"eval_2026010100000{i}_x", "dataset": "wer-test", "target": who, "split": "heldout",
                     "slice": "final", "test": "test_1", "time": float(i),
                     "summary": {"metric": "wer", "value": wer, "higher_is_better": False, "mean_score": wer},
                     "rows": []}, [], sealed=True)
    f = delivery.facts(state)
    assert [(x["version"], x["higher_is_better"]) for x in f["best_recorded"]] == [(b, False)]


def test_a_local_adapter_registers_and_a_folder_that_is_not_one_says_which_field(tmp_path):
    found = regm.resolve_outside(str(_adapter(tmp_path)), base_model="org/base")
    assert found["backend"] == "local" and found["origin"]["where"] == "local" and found["origin"]["folder_sha256"]
    with pytest.raises(RegistryError, match="trained on org/base, not other/x"):
        regm.resolve_outside(str(_adapter(tmp_path, "b2")), base_model="other/x")
    model = tmp_path / "whole"
    model.mkdir()
    (model / "config.json").write_text("{}")
    with pytest.raises(RegistryError, match=r"source .* holds a whole model"):
        regm.resolve_outside(str(model))
    with pytest.raises(RegistryError, match="source .*no folder there"):
        regm.resolve_outside(str(tmp_path / "missing"))


def test_a_hugging_face_refusal_on_register_speaks_of_the_model(monkeypatch):
    def refuse(url, timeout=30):
        raise dsm.DatasetError("Hugging Face cannot show this dataset (HTTP 401): check the name, or if it is "
                               "private or gated, accept the dataset's terms on its Hugging Face page")

    monkeypatch.setattr(dsm, "_get_json", refuse)
    with pytest.raises(RegistryError) as exc:
        regm.resolve_outside("me/private-lora")
    assert "this model" in str(exc.value) and "dataset" not in str(exc.value)


def test_the_comparison_page_reads_dataset_evals_right_after_they_finish(tmp_path):
    """Item 39: eval_comparison found no scores for a version scored on a dataset."""
    from opentrain.app import artifacts as art
    from opentrain.web.api import version_scores

    proj, state, rows = _frozen_test(tmp_path)
    v = Registry(state).add(run_id=None, base_model="base-model", backend="fake", checkpoint="fake://p",
                            names=["picker"])
    frozen.score_predictions(state, proj, "t", _answers(state, rows, "final", 0.2), which="final", label="base-model")
    frozen.score_predictions(state, proj, "t", _answers(state, rows, "final", 0.9), which="final", label="picker")
    page = art.eval_comparison(state, after=v.version)
    assert page["title"].endswith("better") and "t" in page["summary"]
    assert not any(r for b in page["blocks"] if b["type"] == "table" for r in b.get("rows") or [])
    assert version_scores(state, v.version)  # the web page reads them too


def _plan(tmp_path):
    store = Store(tmp_path / ".opentrain")
    p = SimpleNamespace(state=tmp_path / ".opentrain", store=store, session=lambda sid: store.get("session", sid))
    store.create("session", {"id": "ses_a", "title": "a"})
    plan.set_plan(p, "ses_a", "r", [{"kind": "train", "label": "SFT 0.8B", "estimate_usd": 2.0},
                                    {"kind": "train", "label": "SFT 2B", "estimate_usd": 3.0},
                                    {"kind": "eval", "label": "Score", "estimate_usd": 1.0}])
    plan.approve(p, "ses_a")
    return p


def test_a_job_launched_for_a_named_step_is_bound_to_it_or_refused(tmp_path):
    """R6-9: after a cancel, a relaunch for s1 was linked to s2; and `item: s2` was ignored when s2 had a job."""
    p = _plan(tmp_path)
    assert plan.require(p, "ses_a", "train", prefer="s2", named=True) == "s2"
    p.store.create("job", {"id": "job_2", "state": "running", "kind": "train"})
    plan.link(p, "ses_a", "s2", "job_2")
    beside = plan.require(p, "ses_a", "train", prefer="s2", named=True)  # a second arm of s2 while the first runs
    step = next(s for s in plan._record(p, "ses_a")["steps"] if s["id"] == beside)
    assert step["of"] == "s2" and step["note"] == "beside s2's job job_2, running"
    p.store.update("job", "job_2", {"state": "cancelled"})
    again = plan.require(p, "ses_a", "train", prefer="s2", named=True)  # a rerun of s2, never s1
    step = next(s for s in plan._record(p, "ses_a")["steps"] if s["id"] == again)
    assert step["of"] == "s2" and step["label"] == "SFT 2B"
    with pytest.raises(plan.PlanError, match=r"'s9' is no plan step.*Open train steps: s1 \(SFT 0.8B\)"):
        plan.require(p, "ses_a", "train", prefer="s9", named=True)
    # a job of another kind or smoke flag than the step it names is added under that step, never refused
    child = plan.require(p, "ses_a", "train", prefer="s3", named=True)
    step = next(s for s in plan._record(p, "ses_a")["steps"] if s["id"] == child)
    assert step["of"] == "s3" and step["kind"] == "train" and "added under s3" in step["note"]


def test_a_smoke_run_or_an_eval_named_under_a_step_is_a_child_step_of_it(tmp_path):
    """Issue 14: `item=s4 smoke=true` on a full-run s4 and an eval named under train step s1 were refused."""
    p = _plan(tmp_path)
    smoke = plan.require(p, "ses_a", "train", smoke=True, prefer="s1", named=True)
    steps = {s["id"]: s for s in plan._record(p, "ses_a")["steps"]}
    assert smoke not in ("s1", "s2", "s3") and steps[smoke]["of"] == "s1" and steps[smoke]["smoke"] is True
    ev = plan.require(p, "ses_a", "eval", prefer="s1", named=True)
    steps = {s["id"]: s for s in plan._record(p, "ses_a")["steps"]}
    assert steps[ev]["of"] == "s1" and steps[ev]["kind"] == "eval"
    assert plan.require(p, "ses_a", "train", prefer="s1", named=True) == "s1"  # s1 itself is still open
    p.store.update("plan", plan.show(p, "ses_a")["id"],
                   {"steps": [{**s, "skipped": True} if s["id"] == "s2" else s
                              for s in plan.show(p, "ses_a")["steps"]]})
    with pytest.raises(plan.PlanError, match="the person removed s2"):
        plan.require(p, "ses_a", "eval", prefer="s2", named=True)


def test_register_binds_the_names_it_was_scored_under_and_the_gate_finds_its_test(tmp_path):
    """R6-11: a local adapter registers; the final's label becomes the version's; with no training dataset named,
    the gate judges on the one dataset the version has held-out evals on."""
    from opentrain.kernel.tools.data import judging_set
    from opentrain.kernel.trainfile import Trainfile
    from opentrain.recipes.service import RunService, ToolError

    proj, state, rows = _frozen_test(tmp_path)
    pick = frozen.score_predictions(state, proj, "t", _answers(state, rows, "final", 0.9), which="final",
                                    label="picker-2b")
    srv = RunService(state, "trainer", None, Trainfile())
    folder = _adapter(tmp_path)
    out = srv.t_version_register(str(folder), scored_as=["picker-2b"], session_id="ses_a")
    v = Registry(state).get(out["version"])
    assert out["evals_bound"] == [pick["id"]] and v.session_id == "ses_a" and v.backend == "local"
    again = srv.t_version_register(str(folder), scored_as=["picker-2b-final"])
    assert again["version"] == v.version and "picker-2b-final" in again["names"]
    assert len(Registry(state).versions()) == 1
    with pytest.raises(ToolError, match="scored_as: 'picker-2b' already names v1"):
        srv.t_version_register(str(_adapter(tmp_path, "other")), scored_as=["picker-2b"])
    on, note = judging_set(state, v, None)
    assert on == "t" and "v1 names no training dataset" in note
