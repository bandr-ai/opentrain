"""Round 7, trl job cu3v3SMG: Modal ran the training function again in a new container (start 2) after step 384,
and the new container resumed from the save at step 350 with the worker's clock starting again at 0. The job's one
clock kept container 1's first reading and container 2's last, so the run-wide rate it measured, and wrote to the
project's measured rates for later quotes, was 2.46 s/step and 2,839 tokens/s: about twice the speed it ran at.
Replayed from the job's own log lines (``fixtures/r7_trl_restart_clock.json``)."""

import datetime as dt
import json
from pathlib import Path

import pytest

from opentrain.kernel import failures
from opentrain.recipes import measured
from opentrain.recipes.backends.runtime import fold

FIX = json.loads((Path(__file__).parent / "fixtures" / "r7_trl_restart_clock.json").read_text())


def _ts(iso: str) -> float:
    return dt.datetime.fromisoformat(iso).timestamp()


def _replay():
    """The worker's step events as the server read them: each container's seconds count from its own start
    (container 1's from the stored clock's first reading, container 2's from its last)."""
    restart = _ts(FIX["restart"])
    before = [(_ts(t), s, k) for t, s, k in FIX["steps"] if _ts(t) < restart]
    after = [(_ts(t), s, k) for t, s, k in FIX["steps"] if _ts(t) > restart]
    t0_1, t0_2 = before[0][0] - FIX["clock_first"][0], after[-1][0] - FIX["clock_last"][0]
    rt: dict = {"device": "NVIDIA H100 80GB HBM3", "usd_per_hour": 3.95,
                "settings": {"device_batch": 1, "accumulation": 16, "effective": 16}}
    for t0, part in ((t0_1, before), (t0_2, after)):
        for t, s, k in part:
            rt = fold(rt, {"event": "step", "step": s, "total": 468, "seconds": round(t - t0, 1), "tokens": k})
    return rt, before, after


def test_the_rate_a_restarted_run_records_for_later_quotes_is_what_its_containers_ran_at():
    rt, before, after = _replay()
    assert rt["clock"]["last"] == FIX["clock_last"]  # the replay ends where the real job's clock did
    seen = failures.observe({"runtime": rt})
    row = measured.record({"id": "job_cu3v3SMG", "base_model": "ibm-granite/granite-4.2-3b", "method": "sft",
                           "state": "succeeded", "runtime": rt, "observed": seen})
    # each container's own time over its own steps: the minutes between containers are neither
    secs = (before[-1][0] - before[0][0]) + (after[-1][0] - after[0][0])
    steps = (before[-1][1] - before[0][1]) + (after[-1][1] - after[0][1])
    toks = (before[-1][2] - before[0][2]) + (after[-1][2] - after[0][2])
    assert row["seconds_per_step"] == pytest.approx(secs / steps, rel=0.02)
    assert row["tokens_per_s"] == pytest.approx(toks / secs, rel=0.02)
    assert row["seconds_per_step"] > 2 * FIX["measured_row"]["seconds_per_step"]  # what round 7 recorded


def test_the_pace_after_the_restart_is_the_new_containers_own():
    rt, _, after = _replay()
    seen = failures.observe({"runtime": rt})
    tail = after[-12:]
    assert seen["seconds_per_step"] == pytest.approx((tail[-1][0] - tail[0][0]) / (tail[-1][1] - tail[0][1]),
                                                     rel=0.05)
    assert seen["steps_measured"] == (384 - 1) + (468 - 351)
