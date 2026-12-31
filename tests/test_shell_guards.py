"""The shell's guards look at what runs, not at the command's text: OpenTrain's code is read-only by the OS
sandbox (a read of it always runs), and a paid launch or a long GPU command is the program actually executed
(a search for its name is not one). Commands from the round-7 runs and issue 34."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

import opentrain
from opentrain.kernel import sandbox
from opentrain.kernel.tools.command import paid_launch
from opentrain.kernel.tools.general import _shell
from opentrain.kernel.tools.ops import refused


def _ctx(tmp_path: Path) -> SimpleNamespace:
    project = SimpleNamespace(directory=tmp_path, state=tmp_path / ".opentrain", services={})
    return SimpleNamespace(project=project, session_id="s", agent=SimpleNamespace(name="train"),
                           progress=lambda **k: None)


def test_asking_python_where_opentrain_is_runs(tmp_path):
    """trl, round 7 (22:57:27): this read was refused as a write to OpenTrain's code (the `2>&1` and `__file__`)."""
    cmd = 'python3 -c "import opentrain,os;print(os.path.dirname(opentrain.__file__))" 2>&1; echo done'
    r = asyncio.run(_shell(_ctx(tmp_path), cmd.replace("python3", __import__("sys").executable)))
    assert str(Path(opentrain.__file__).resolve().parent) in r.output and "done" in r.output


@pytest.mark.skipif(sandbox.kind() not in ("seatbelt", "bwrap"), reason="no OS sandbox here")
def test_a_write_into_opentrains_code_fails_in_the_os_and_leaves_nothing(tmp_path):
    target = Path(opentrain.__file__).resolve().parent / "zz_shell_probe.py"
    try:
        r = asyncio.run(_shell(_ctx(tmp_path), f"echo x > {target}"))
        assert r.metadata["exit"] != 0 and ("Operation not permitted" in r.output  # seatbelt
                                           or "Read-only file system" in r.output)  # bwrap
        assert not target.exists()
        ok = asyncio.run(_shell(_ctx(tmp_path), f"echo x > {tmp_path}/mine.py && cat {target.parent}/__init__.py"))
        assert ok.metadata["exit"] in (0, None) and (tmp_path / "mine.py").exists()
    finally:
        target.unlink(missing_ok=True)


@pytest.mark.parametrize("cmd", ['grep "fsdp\\|deepspeed" -r .', 'grep -rn "modal run" docs',
                                 "rg 'torchrun|accelerate launch' src"])
def test_a_search_for_a_launch_is_not_a_launch(cmd):
    """Issue 34 (#156): a `|` inside quotes and a launch's name in a grep pattern were refused."""
    assert refused(cmd) is None and paid_launch(cmd) is None


@pytest.mark.parametrize("cmd", ["bash -lc 'nohup modal run x.py > log 2>&1'", "env A=1 modal run x.py",
                                 "cd a && uv run modal run x.py", "python -m modal run x.py",
                                 "for s in 1 2; do modal run x.py --seed $s; done", "if true; then modal run x.py; fi",
                                 "{ modal run x.py; }", "timeout -k 5 3600 modal run x.py", "poetry run modal run x.py",
                                 "uv run --with modal modal run x.py", "stdbuf -o L modal run x.py | tee log"])
def test_a_launch_through_a_wrapper_or_a_shell_is_still_one(cmd):
    assert refused(cmd) and paid_launch(cmd) == "modal run"
