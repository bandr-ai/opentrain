"""Round 7, search-picks: the chat was told "$15.04 of Modal GPU booked" when Modal billed $10.06. Its managed jobs'
apps (``opentrain-job-<key>``) were never tied to the jobs, so no meter or bill ever reached them, and the two jobs a
restart cut after their apps had stopped were booked at their whole quotes. Replayed from the run's own job records,
ledger entries and job logs (``fixtures/r7_search_picks_spend.json``)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
from test_job_provider_truth import _wait, env  # noqa: F401 - the fixture

from opentrain.kernel import billing
from opentrain.kernel import managed_job as mj
from opentrain.kernel.spend import Ledger, summary
from opentrain.kernel.tools import command
from opentrain.serve import gpus

FIX = json.loads((Path(__file__).parent / "fixtures" / "r7_search_picks_spend.json").read_text())
JOBS = {j["id"][-8:]: j for j in FIX["jobs"]}
RUN = FIX["jobs"][0]["ledger"][0]["run_id"]


def _ts(s: str) -> float:
    return dt.datetime.fromisoformat(s).timestamp()


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENTRAIN_GPUS_FILE", str(tmp_path / "gpus.json"))
    monkeypatch.setattr(gpus, "_mark", lambda *a, **k: None)


def _claimed(monkeypatch, j: dict, listing: list[dict]) -> list[str]:
    """What the job's watch puts down to it: Modal's app list before its launch (the apps made before it), its
    client's first lines, then the list with its own app in it too."""
    seen = [[a for a in listing if _ts(a["created_at"]) < _ts(j["app"]["created_at"])]]
    monkeypatch.setattr(gpus, "_modal_apps", lambda *a: seen[-1])
    watch = gpus.ModalWatch(j["id"], "/tmp/state").start()
    seen.append([*seen[0], j["app"]])
    for line in j["log_head"]:
        watch.line(line)
    watch.check(force=True)
    watch.finish()
    return watch.claimed


def test_a_managed_jobs_app_is_tied_to_it_by_the_id_its_client_printed(registry, monkeypatch):
    """DcwKBZF7 ended "booked $3.88 for now ... No Modal app of this job was seen, so nothing measured it"."""
    j = JOBS["DcwKBZF7"]
    assert _claimed(monkeypatch, j, [j["app"]]) == ["ap-mgMiQf315c53x7YdlKVv2d"]


def test_a_job_a_restart_cut_after_its_app_stopped_is_booked_for_the_time_its_app_ran(env, monkeypatch):  # noqa: F811
    """qbUqZpTv: its app stopped at 19:47:49 IST, 16.5 minutes in; the restart booked it at its $3.60 quote."""
    real = JOBS["qbUqZpTv"]
    led = Ledger(env.project.state)
    led._append(real["ledger"][0])  # its reservation as round 7 made it
    out = env.dir / "state" / "outputs" / real["run_key"]
    out.mkdir(parents=True, exist_ok=True)
    j = env.project.store.create("job", {
        **{k: real[k] for k in ("title", "began", "estimate_usd", "usd_per_hour", "expected_minutes", "run_key",
                                "reservation")},
        "session_id": env.sid, "kind": "command", "state": "running", "pid": 999_999, "workdir": str(env.dir),
        "entry": "python train.py", "outputs": str(out), "command": "python -m modal run --detach modal_job.py",
        "cancel_command": mj.stop_command(real["run_key"]), "time": {"started": real["began"]}})
    for line in real["log_head"]:
        env.jobs.append_log(j["id"], line)
    monkeypatch.setattr(mj, "apps_of", lambda key, ids=(): [real["app"]])
    monkeypatch.setattr(mj, "left_on_volume", lambda key: {"path": f"/vol/jobs/{key}", "files": 6})
    monkeypatch.setattr(mj, "fetch_small", lambda key, out, facts=None: 0)
    assert command.resume(env.jobs, j)
    got = _wait(env, j["id"])
    ran = _ts(real["app"]["stopped_at"]) - real["began"]
    assert got["state"] == "failed"
    assert got["cost_usd"] == pytest.approx(ran / 3600 * real["usd_per_hour"], abs=0.01)  # about $0.60, not $3.60
    assert got["cost_source"] == "accrued"
    s = summary(env.project.state, RUN)
    assert s["accrued_usd"] == pytest.approx(got["cost_usd"]) and s["measured_usd"] == 0


def _bill_rows(apps: list[dict]) -> list[dict]:
    """Modal's hourly bill for the environment, each hour split among the apps up in it by how long each was up
    (the guard report gives the environment's hours; every billed hour had one of these apps up)."""
    rows = []
    for hour, usd in FIX["bill_by_hour_utc"].items():
        h0 = dt.datetime.fromisoformat(hour).replace(tzinfo=dt.UTC).timestamp()
        up = {a["app_id"]: max(0.0, min(h0 + 3600, _ts(a["stopped_at"])) - max(h0, _ts(a["created_at"])))
              for a in apps}
        total = sum(up.values())
        rows += [{"object_id": aid, "description": "", "interval_start": hour, "cost": usd * secs / total}
                 for aid, secs in up.items() if secs > 0]
    return rows


def test_the_runs_spend_comes_to_what_modal_billed_once_the_bill_is_read(registry, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from opentrain.kernel.store import Store

    project = SimpleNamespace(store=Store(tmp_path / "state"), state=tmp_path / "state", directory=tmp_path)
    led = Ledger(project.state)
    listing = [j["app"] for j in FIX["jobs"]]
    for real in FIX["jobs"]:
        for e in real["ledger"]:
            led._append(e)
        apps = _claimed(monkeypatch, real, listing)  # the watch of each job, as its launch ran
        project.store.create("job", {**{k: v for k, v in real.items() if k not in ("log_head", "app", "ledger")},
                                     **({"modal_apps": apps} if apps else {})})
    assert summary(project.state, RUN)["total_usd"] == pytest.approx(FIX["booked_r7"], abs=0.01)  # what was told
    last = max(_ts(a["stopped_at"]) for a in listing)
    billing.reconcile(project, now=last + 7 * 3600, report=lambda **k: _bill_rows(listing), apps=listing)
    s = summary(project.state, RUN)
    assert s["total_usd"] == pytest.approx(FIX["billed_r7"], abs=0.05) and s["billed_usd"] == s["total_usd"]
    from opentrain.app.commands import top

    # The chat's footer in run.log said "[ses_… · train · $0.0000]": the agent ran on a plan, so its own calls cost
    # nothing, and its jobs' work was not in it.
    footer = top.spent_line({"agent": "train", "cost": 0.0, "spend": s})
    assert "$0.0000" not in footer and f"billed ${s['billed_usd']:.2f}" in footer, footer
