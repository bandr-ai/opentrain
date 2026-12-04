"""A cancel reaches code waiting deep inside a job: the wait for a Modal GPU stops asking (each request keeps
the GPU starting) and the job ends cancelled, instead of "cancelling" for up to 25 minutes."""

import threading
import time

import pytest

from opentrain import progress
from opentrain.backends import modal_backend
from opentrain.serving import Endpoint


class _Never:
    """urllib stand-in: the server never answers, and we count how often it was asked."""

    def __init__(self):
        self.calls = 0

    def Request(self, url, headers=None):  # noqa: N802 - mirrors urllib.request
        return url

    def urlopen(self, req, timeout=None):
        self.calls += 1
        raise OSError("cold start")


def test_waiting_for_the_model_stops_on_cancel(monkeypatch):
    monkeypatch.setattr(modal_backend, "serving_key", lambda: "k")
    stop = threading.Event()
    lines: list[str] = []
    fake = _Never()
    ep = Endpoint(base_url="https://x.modal.run/v1", model="m")
    threading.Timer(0.3, stop.set).start()
    t0 = time.time()
    with progress.reporting(lines.append, stop.is_set), pytest.raises(progress.Cancelled):
        modal_backend._wait(ep, time.time() + 600, time.time(), progress.say, fake)
    assert time.time() - t0 < 3
    assert fake.calls <= 2
    assert any("cancelled while waiting" in ln for ln in lines)


def test_carry_keeps_the_cancel_check_in_worker_threads():
    stop = threading.Event()
    stop.set()
    seen = []
    with progress.reporting(None, stop.is_set):
        run = progress.carry(lambda: seen.append(progress.cancelled()))
    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert seen == [True]


def test_a_nested_reporting_keeps_the_outer_cancel_check():
    with progress.reporting(None, lambda: True), progress.reporting(print):
        assert progress.cancelled()
    assert not progress.cancelled()
