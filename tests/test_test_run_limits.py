"""A test run that hangs or piles up memory is killed, and the reason says which."""

from __future__ import annotations

import subprocess
import sys

from opentrain.data import workspace


def _start(code: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", code], text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True)


def test_a_run_past_the_memory_cap_is_killed(monkeypatch):
    monkeypatch.setattr(workspace, "MEMORY_MB", 100)
    out, timed_out, over = workspace._watch(_start("import time; x = bytearray(400 * 2**20); x[::4096] = b'1' * len(x[::4096]); time.sleep(60)"), 30)
    assert over and not timed_out


def test_a_run_that_hangs_is_killed_at_the_timeout(monkeypatch):
    out, timed_out, over = workspace._watch(_start("import time; print('hi', flush=True); time.sleep(60)"), 1)
    assert timed_out and not over and "hi" in out


def test_a_normal_run_keeps_its_output():
    proc = _start("print('ok')")
    out, timed_out, over = workspace._watch(proc, 30)
    assert out.strip() == "ok" and not timed_out and not over and proc.returncode == 0
