"""Path rules shared by the file tools: what a path means, and what no tool may touch."""

from __future__ import annotations

import re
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


def secret(p: Path) -> bool:
    """Whether ``p`` is where OpenTrain keeps saved keys, or the key it signs the person's sign-in with (whoever reads
    that can approve as the person): the files the shell's sandbox hides (``sandbox.secrets``)."""
    from opentrain.kernel.sandbox import secrets

    return str(p.resolve()) in secrets()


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


def spend_record(project: Any, p: Path) -> bool:
    """Whether ``p`` is a spend file of this project or of another one in OpenTrain's home (what the shell's sandbox
    keeps read-only too)."""
    from opentrain.kernel.spend import RECORDS

    p = p.resolve()
    if p.name not in RECORDS or p.parent.name != "runs":
        return False
    state = p.parent.parent
    return (state in (Path(project.state).resolve(), (Path(project.directory) / ".opentrain").resolve())
            or state.name == ".opentrain" or (state.parent.name == "projects" and state.parent.parent.name == ".opentrain"))


OWN_SOURCE = ("OpenTrain's own code is read-only from here: an edit would change the installed tool for every "
              "project.")


def own_source() -> list[str]:
    """Where OpenTrain's code is: the installed package, and its checkout when installed from one."""
    import opentrain

    pkg = Path(opentrain.__file__).resolve().parent
    roots = [str(pkg)]
    repo = pkg.parent.parent
    if pkg.parent.name == "src" and (repo / "pyproject.toml").is_file():  # a checkout: its docs and tests too,
        roots += [str(repo / "docs"), str(repo / "tests")]  # not its .venv (the shell runs that Python)
    return roots


def is_opentrain(project: Any) -> bool:
    """Whether the project being worked on is OpenTrain's own checkout (then its code is the project's to edit)."""
    directory = str(Path(project.directory).resolve())
    roots = own_source()
    home = str(Path(roots[0]).parent.parent) if Path(roots[0]).parent.name == "src" else roots[0]
    return directory == home or directory.startswith(home + "/")


def reads_own_source(project: Any, path: str) -> bool:
    """Whether a path is in OpenTrain's code (its package, its checkout's docs and tests, or any
    ``site-packages/opentrain``). Never when the project is OpenTrain."""
    if is_opentrain(project):
        return False
    from opentrain.kernel.skills import bundled_dir

    path = path.replace(str(bundled_dir().resolve()), "")  # the playbooks and their references are meant to be read
    return any(r in path for r in own_source()) or re.search(r"(site|dist)-packages/opentrain\b", path) is not None


def hidden(project: Any, p: Path) -> bool:
    """A search result no tool shows: a sealed file, or OpenTrain's own code (a project's .venv often holds it,
    and a search of the project should find the project; read OpenTrain's code by its path)."""
    return secret(p) or sealed(project, p) or reads_own_source(project, str(Path(p).resolve()))


def guard(project: Any, p: Path, write: bool = False) -> None:
    """Sealed files are reachable only through the server's tools; OpenTrain's own code is read, never written,
    from a project that is not OpenTrain."""
    if secret(p):
        raise ToolError(f"{rel(project, p)} holds OpenTrain's own secrets (saved keys, the person's sign-in): no tool "
                        "opens it")
    if sealed(project, p):
        raise ToolError(f"{rel(project, p)} is sealed: held-out tasks and the run record are only reachable "
                        "through the server's tools")
    if write and spend_record(project, p):
        raise ToolError(f"{rel(project, p)} is the record of what was spent and of the person's limit: only the server "
                        "writes it. `plan_limit` sets a limit")
    if write and reads_own_source(project, str(Path(p).resolve())):
        raise ToolError(OWN_SOURCE)
