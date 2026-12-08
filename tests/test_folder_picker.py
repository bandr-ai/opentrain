"""Add project opens the system's folder dialog; a cancelled or missing dialog is told apart from a chosen folder."""

from __future__ import annotations

import subprocess
import sys

from opentrain.kernel import home


def _run(monkeypatch, stdout="", code=0, platform="darwin", have=True):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr("shutil.which", lambda n: f"/bin/{n}" if have else None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, code, stdout, ""))
    return home.pick_folder()


def test_a_chosen_folder_is_returned_without_the_trailing_slash(monkeypatch):
    assert _run(monkeypatch, "/Users/me/code/app/\n") == "/Users/me/code/app"


def test_cancelling_is_none_not_an_error(monkeypatch):
    assert _run(monkeypatch, "", code=1) is None


def test_no_dialog_on_this_machine_is_false(monkeypatch):
    assert _run(monkeypatch, platform="linux", have=False) is False
