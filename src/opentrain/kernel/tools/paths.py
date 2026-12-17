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


OWN_SOURCE = ("OpenTrain's own code is read-only from here: an edit would change the installed tool for every "
              "project. Read it as you need; to change what a run does, write your own script and run it with `run "
              "command`, or a recipe setting. If OpenTrain itself is wrong, `status report` what you saw.")
# a shell command that changes files: what OWN_SOURCE refuses inside OpenTrain's code
_WRITES = re.compile(r"(?:^|[\s;&|])(?:sed\s+-i|perl\s+-[a-z]*i|tee|rm|mv|cp|rsync|truncate|install|ln|patch|git\s+"
                     r"(?:apply|checkout|restore|reset))\b|>")

# Python that finds or prints a module's code (``inspect.getsource(opentrain...)``,
# ``cat $(python -c "import opentrain; print(opentrain.__file__)")/...``): refused when it names opentrain
_INTROSPECT = re.compile(r"getsource|getsourcefile|getfile|__file__|__path__|find_spec|importlib\.resources|"
                         r"pkgutil|pip3? show|site\.getsitepackages|python3? -m site")


def own_source() -> list[str]:
    """Where OpenTrain's code is: the installed package, and its checkout when installed from one."""
    import opentrain

    pkg = Path(opentrain.__file__).resolve().parent
    roots = [str(pkg)]
    repo = pkg.parent.parent
    if pkg.parent.name == "src" and (repo / "pyproject.toml").is_file():  # a checkout: its docs and tests too,
        roots += [str(repo / "docs"), str(repo / "tests")]  # not its .venv (the shell runs that Python)
    return roots


def reads_own_source(project: Any, text: str, cwd: Path | None = None) -> bool:
    """Whether a path or command reaches into OpenTrain's code: names it (absolute, relative to ``cwd``, or
    through any ``site-packages/opentrain``), or asks Python where it is. Never when the project is OpenTrain."""
    directory = str(Path(project.directory).resolve())
    roots = own_source()
    home = str(Path(roots[0]).parent.parent) if Path(roots[0]).parent.name == "src" else roots[0]
    if directory == home or directory.startswith(home + "/"):  # the project is OpenTrain itself
        return False
    from opentrain.kernel.skills import bundled_dir

    skills = str(bundled_dir().resolve())
    text = text.replace(skills, "")  # the playbooks and their references are meant to be read
    if any(r in text for r in roots) or re.search(r"(site|dist)-packages/opentrain\b", text):
        return True
    if "opentrain" in text and _INTROSPECT.search(text):
        return True
    return cwd is not None and any(_inside(_word_path(w, cwd), roots) for w in re.split(r"[\s=:;&|<>()'\"`]+", text)
                                   if w and ("/" in w or w.startswith(".")))


def _word_path(word: str, cwd: Path) -> Path | None:
    import os

    try:
        p = Path(os.path.expandvars(os.path.expanduser(word)))
        return (p if p.is_absolute() else cwd / p).resolve()
    except (OSError, ValueError, RuntimeError):
        return None


def _inside(p: Path | None, roots: list[str]) -> bool:
    return p is not None and any(str(p) == r or str(p).startswith(r + "/") for r in roots)


def hidden(project: Any, p: Path) -> bool:
    """A search result no tool shows: a sealed file, or OpenTrain's own code (a project's .venv often holds it,
    and a search of the project should find the project; read OpenTrain's code by its path)."""
    return sealed(project, p) or reads_own_source(project, str(Path(p).resolve()))


def writes_own_source(project: Any, command: str, cwd: Path | None = None) -> bool:
    """A shell command that names OpenTrain's code and changes files."""
    return bool(_WRITES.search(command)) and reads_own_source(project, command, cwd)


def guard(project: Any, p: Path, write: bool = False) -> None:
    """Sealed files are reachable only through the server's tools; OpenTrain's own code is read, never written,
    from a project that is not OpenTrain."""
    if sealed(project, p):
        raise ToolError(f"{rel(project, p)} is sealed: held-out tasks and the run record are only reachable "
                        "through the server's tools")
    if write and reads_own_source(project, str(Path(p).resolve())):
        raise ToolError(OWN_SOURCE)
