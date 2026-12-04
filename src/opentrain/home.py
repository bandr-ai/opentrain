"""The OpenTrain home: one place per person for every project's data (docs/STORAGE.md).

    ~/.opentrain/projects/<name>-<8 hex>/     one per repository, whichever worktree it is opened from

``OPENTRAIN_HOME`` moves it. A project is keyed by its repository's main checkout, so every worktree
of a repository shares one project; outside git the folder itself is the key.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

# What stays in the repository's own .opentrain/: config people commit, never data OpenTrain records.
CONFIG_ITEMS = frozenset({"agents", "skills", "commands", "opentrain.json", "opentrain.jsonc", ".gitignore"})


def home() -> Path:
    return Path(os.environ.get("OPENTRAIN_HOME") or Path.home() / ".opentrain").expanduser()


def projects_dir() -> Path:
    return home() / "projects"


@lru_cache(maxsize=256)
def _repo_root(directory: str) -> str | None:
    """The main checkout of the git repository ``directory`` is in, or None outside git."""
    try:
        p = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=directory,
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if p.returncode != 0 or not p.stdout.strip():
        return None
    common = Path(p.stdout.strip()).resolve()
    if common.name == ".git":
        return str(common.parent)
    # a bare repository, or a .git folder somewhere unusual: the folder itself is the project
    return None


def project_root(directory: str | Path) -> Path:
    """The folder that names the project ``directory`` belongs to: its repository's main checkout,
    or ``directory`` itself outside git."""
    d = Path(directory).expanduser().resolve()
    root = _repo_root(str(d)) if d.is_dir() else None
    return Path(root) if root and Path(root).is_dir() else d


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "project"


def project_state(directory: str | Path, *, create: bool = True) -> Path:
    """The state folder of the project ``directory`` belongs to (created on first use, unless not ``create``)."""
    root = project_root(directory)
    digest = hashlib.sha256(str(root).encode()).hexdigest()[:8]
    state = projects_dir() / f"{_slug(root.name)}-{digest}"
    if create and not state.exists():
        state.mkdir(parents=True, exist_ok=True)
        _write_info(state, {"root": str(root), "name": root.name, "created": time.time(), "folders": []})
    return state


def repo_of(state: str | Path) -> Path:
    """The repository a state folder belongs to: where its Trainfile and committed skills are."""
    state = Path(state)
    if state.name == ".opentrain":  # an old in-repo folder, or one a test pins
        return state.parent
    root = info(state).get("root")
    return Path(root) if root else state.parent


def info(state: Path) -> dict[str, Any]:
    try:
        return json.loads((Path(state) / "project.json").read_text())
    except (OSError, ValueError):
        return {}


def _write_info(state: Path, data: dict[str, Any]) -> None:
    tmp = Path(state) / f"project.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(Path(state) / "project.json")


def touch(state: Path, folder: str | Path) -> None:
    """Note that the project was opened now, from ``folder``."""
    data = info(state)
    folders = [f for f in data.get("folders", []) if f != str(folder)]
    data.update(opened=time.time(), folders=[str(folder), *folders][:20])
    try:
        _write_info(state, data)
    except OSError:
        pass


def projects() -> list[dict[str, Any]]:
    """Every project in the home, last opened first."""
    out = []
    base = projects_dir()
    for d in sorted(base.iterdir()) if base.is_dir() else []:
        if d.is_dir() and (d / "project.json").exists():
            out.append({"state": str(d), **info(d)})
    return sorted(out, key=lambda p: -(p.get("opened") or p.get("created") or 0))


def recent_chats(state: Path, limit: int = 5) -> tuple[int, list[dict[str, Any]]]:
    """How many chats a project has and its newest ones, read without opening the project (no jobs
    resumed, no schema written): (count, [{id, title, directory, updated}])."""
    import sqlite3

    db = Path(state) / "opentrain.db"
    if not db.is_file():
        return 0, []
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
    except sqlite3.Error:
        return 0, []
    try:
        top = "kind='session' AND json_extract(data, '$.parent_id') IS NULL"
        n = con.execute(f"SELECT count(*) FROM object WHERE {top}").fetchone()[0]
        rows = con.execute(f"SELECT id, json_extract(data, '$.title'), json_extract(data, '$.directory'), updated "
                           f"FROM object WHERE {top} ORDER BY updated DESC LIMIT ?", (limit,)).fetchall()
    except sqlite3.Error:
        return 0, []
    finally:
        con.close()
    return n, [{"id": r[0], "title": r[1], "directory": r[2], "updated": r[3]} for r in rows]


def folders(prefix: str, limit: int = 20) -> list[str]:
    """Folders whose path starts with ``prefix`` (``~`` allowed), for typing a path with suggestions.
    Hidden folders only when the typed name starts with a dot. Typed with ``~``, they come back with ``~``."""
    tilde = (prefix or "~/").startswith("~")
    typed = os.path.expanduser(prefix or "~/")
    base, part = (typed, "") if typed.endswith(os.sep) else os.path.split(typed)
    try:
        names = sorted(e.name for e in os.scandir(base or os.sep) if e.is_dir(follow_symlinks=True))
    except OSError:
        return []
    names = [n for n in names if n.lower().startswith(part.lower()) and (part.startswith(".") or not n.startswith("."))]
    out = [os.path.join(base, n) for n in names[:limit]]
    if tilde:
        mine = os.path.expanduser("~")
        out = ["~" + p[len(mine):] if p == mine or p.startswith(mine + os.sep) else p for p in out]
    return out


# ---------------------------------------------------------------------- one server per home


class ServerBusy(Exception):
    def __init__(self, where: Path, owner: dict[str, Any]):
        self.where, self.owner = where, owner
        url = f" at {owner['url']}" if owner.get("url") else ""
        super().__init__(f"another OpenTrain server already uses {where} (pid {owner.get('pid', '?')}{url}). "
                         "Use that one, stop it, or give this one its own home: OPENTRAIN_HOME=/some/other/folder")


class OwnerLock:
    """An exclusive lock on ``<home>/server.lock`` for as long as this process keeps the file open.
    The operating system lets go of it when the process ends, so a crash never leaves it held."""

    def __init__(self, where: Path):
        self.where = Path(where)
        self.path = self.where / "server.lock"
        self._f: Any = None

    def acquire(self, url: str = "") -> None:
        self.where.mkdir(parents=True, exist_ok=True)
        f = open(self.path, "a+")  # noqa: SIM115 - held open for the life of the server
        try:
            _lock(f)
        except OSError:
            f.seek(0)
            try:
                owner = json.loads(f.read() or "{}")
            except ValueError:
                owner = {}
            f.close()
            raise ServerBusy(self.where, owner) from None
        f.seek(0)
        f.truncate()
        f.write(json.dumps({"pid": os.getpid(), "url": url, "since": time.time()}))
        f.flush()
        self._f = f

    def note_url(self, url: str) -> None:
        if self._f and url:
            self._f.seek(0)
            self._f.truncate()
            self._f.write(json.dumps({"pid": os.getpid(), "url": url, "since": time.time()}))
            self._f.flush()

    def release(self) -> None:
        if self._f:
            try:
                _unlock(self._f)
            finally:
                self._f.close()
                self._f = None


if os.name == "nt":
    import msvcrt

    def _lock(f: Any) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(f: Any) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(f: Any) -> None:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(f: Any) -> None:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def pick_folder() -> str | None | bool:
    """Ask the system's own folder dialog (Finder, Explorer, GTK/KDE) for a folder: the path, None if the person
    cancelled, False if this machine has no dialog to show (a server with no screen)."""
    import shutil
    import subprocess
    import sys

    if sys.platform == "darwin":
        argv = ["osascript", "-e", 'POSIX path of (choose folder with prompt "Open a folder as a project")']
    elif sys.platform == "win32":
        ps = ("Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog; "
              "$d.Description = 'Open a folder as a project'; if ($d.ShowDialog() -eq 'OK') { $d.SelectedPath }")
        argv = ["powershell", "-NoProfile", "-STA", "-Command", ps]
    elif shutil.which("zenity"):
        argv = ["zenity", "--file-selection", "--directory", "--title=Open a folder as a project"]
    elif shutil.which("kdialog"):
        argv = ["kdialog", "--getexistingdirectory", os.path.expanduser("~")]
    else:
        return False
    if shutil.which(argv[0]) is None:
        return False
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return False
    path = out.stdout.strip()
    if out.returncode != 0 or not path:
        return None  # cancelled (osascript exits 1 with "User canceled")
    return path.rstrip("/\\") if len(path) > 1 else path
