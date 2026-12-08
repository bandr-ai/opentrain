"""Path rules shared by the file tools: what a path means, and what no tool may touch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from opentrain.kernel.tool import ToolError

# Held-out tasks and the event log are never reachable through the general tools, whatever an
# agent's rules say. The evaluator reads held-out tasks through its own process (integrity).
SEALED = ("heldout", "opentrain.db", "opentrain.db-wal", "opentrain.db-shm", "evaluator")


def resolve(project: Any, path: str) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = project.directory / p
    return p.resolve()


def rel(project: Any, p: Path) -> str:
    try:
        return str(p.relative_to(project.directory))
    except ValueError:
        return str(p)


def sealed(project: Any, p: Path) -> bool:
    """Whether ``p`` is a held-out task or the run record: under the project's state folder, or under the
    repository's old ``.opentrain/`` (data not moved to the home yet is just as sealed)."""
    p = p.resolve()
    for state in (project.state, project.directory / ".opentrain"):
        try:
            inside = p.relative_to(Path(state).resolve())
        except ValueError:
            continue
        if inside.parts and inside.parts[0] in SEALED:
            return True
    return False


OWN_SOURCE = ("OpenTrain's own code is not your input: on 2026-12-08 agents spent half their calls reading it. "
              "Each verb's description lists its actions and their arguments, `ot help <verb>` prints them, and a "
              "refused call says what it needs. If a verb truly cannot do the job, say what is missing in one line "
              "and use `run command` with your own script.")


def own_source() -> list[str]:
    """Where OpenTrain's code is: the installed package, and its checkout when installed from one."""
    import opentrain

    pkg = Path(opentrain.__file__).resolve().parent
    roots = [str(pkg)]
    repo = pkg.parent.parent
    if pkg.parent.name == "src" and (repo / "pyproject.toml").is_file():  # a checkout: its docs and tests too,
        roots += [str(repo / "docs"), str(repo / "tests")]  # not its .venv (the shell runs that Python)
    return roots


def reads_own_source(project: Any, text: str) -> bool:
    """Whether a path or command reaches into OpenTrain's code. Never when the project is OpenTrain itself."""
    directory = str(Path(project.directory).resolve())
    roots = own_source()
    home = str(Path(roots[0]).parent.parent) if Path(roots[0]).parent.name == "src" else roots[0]
    if directory == home or directory.startswith(home + "/"):  # the project is OpenTrain itself
        return False
    from opentrain.kernel.skills import bundled_dir

    skills = str(bundled_dir().resolve())
    text = text.replace(skills, "")  # the playbooks and their references are meant to be read
    return any(r in text for r in roots) or "site-packages/opentrain" in text


def guard(project: Any, p: Path) -> None:
    if sealed(project, p):
        raise ToolError(f"{rel(project, p)} is sealed: held-out tasks and the run record are only reachable "
                        "through the server's tools")
    if reads_own_source(project, str(Path(p).resolve())):
        raise ToolError(OWN_SOURCE)
