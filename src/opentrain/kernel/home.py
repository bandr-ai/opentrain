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
from collections.abc import Iterable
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


RECENT = 5
"""How many of a project's newest chats are listed before "more"."""


def _look(state: Path) -> Any:
    """The project's database, to read only: nothing is resumed and no schema written. None when there is none."""
    import sqlite3

    db = Path(state) / "opentrain.db"
    try:
        return sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2) if db.is_file() else None
    except sqlite3.Error:
        return None


def recent_chats(state: Path, limit: int | None = RECENT, *, find: str = "",
                 also: Iterable[str] = ()) -> tuple[int, list[dict[str, Any]]]:
    """How many chats a project has and its newest ones, read without opening the project: (count, [{id, title,
    directory, updated, replied, failed}]). ``also``: chats listed however old. ``find``: only chats with this in the
    title or in what either side said, those with the words around it as ``said``. ``replied`` is when the agent last
    finished a message, ``failed`` whether that message ended in an error."""
    import sqlite3

    con = _look(state)
    if con is None:
        return 0, []
    try:
        rows = con.execute("SELECT id, json_extract(data, '$.title'), json_extract(data, '$.directory'), updated "
                           "FROM object WHERE kind='session' AND json_extract(data, '$.parent_id') IS NULL "
                           "ORDER BY updated DESC").fetchall()
        n, also, said = len(rows), set(also), _said(con, find) if find else {}
        if find:
            rows, also = [r for r in rows if r[0] in said or find.casefold() in str(r[1] or "").casefold()], set()
        rows = [r for i, r in enumerate(rows) if limit is None or i < limit or r[0] in also]
        out = []
        for sid, title, directory, updated in rows:
            last = con.execute("SELECT json_extract(data, '$.finish'), json_extract(data, '$.time.completed') "
                               "FROM object WHERE kind='message' AND session_id=? "
                               "AND json_extract(data, '$.role')='assistant' ORDER BY created DESC, id DESC LIMIT 1",
                               (sid,)).fetchone() or (None, None)
            out.append({"id": sid, "title": title, "directory": directory, "updated": updated,
                        "failed": last[0] == "error", "replied": last[1],
                        **({"said": said[sid]} if sid in said else {})})
    except sqlite3.Error:
        return 0, []
    finally:
        con.close()
    return n, out


def _said(con: Any, find: str) -> dict[str, str]:
    """The chats where the person or the agent said ``find``: {chat: the newest time, with the words around it}."""
    # SQLite's own LIKE ignores case for plain ASCII letters only
    con.create_function("has", 1, lambda text: find.casefold() in str(text or "").casefold(), deterministic=True)
    out = {}
    for sid, text in con.execute(
            "SELECT p.session_id, json_extract(p.data, '$.text') FROM object p JOIN object m ON m.kind='message' "
            "AND m.id=p.parent_id WHERE p.kind='part' AND json_extract(p.data, '$.type')='text' "
            "AND has(json_extract(p.data, '$.text')) AND json_extract(m.data, '$.role') IN "
            "('user', 'assistant') AND NOT coalesce(json_extract(m.data, '$.hidden'), 0) ORDER BY p.created"):
        at = max(0, text.casefold().find(find.casefold()))
        start = text.rfind(" ", 0, max(0, at - 30)) + 1 if at > 30 else 0
        out[sid] = ("…" if start else "") + " ".join(text[start:start + 160].split())
    return out


def open_work(state: Path, *, followed: bool) -> dict[str, Any]:
    """What is unfinished in a project, by chat: ``plans`` (chats whose plan the person has not approved) and
    ``jobs`` ({chat: {kind, title, progress}}, the newest that runs). A subagent's job counts for the chat that
    started it. ``followed``: a server has the project open. When none does, only a job that outlives a server
    (a provider's, or a command's own process) is taken at its word: the others ended with the last one."""
    import sqlite3

    con = _look(state)
    if con is None:
        return {"plans": set(), "jobs": {}}
    outlives = "" if followed else ("AND (json_extract(j.data, '$.backend_job') IS NOT NULL OR "
                                    "(json_extract(j.data, '$.kind')='command' AND json_extract(j.data, '$.pid') IS NOT NULL)) ")
    try:
        plans = {r[0] for r in con.execute("SELECT session_id FROM object WHERE kind='plan' "
                                           "AND NOT coalesce(json_extract(data, '$.approved'), 0) "
                                           "AND json_array_length(data, '$.steps') > 0")}
        jobs = {chat: {"kind": kind, "title": title, "progress": progress} for chat, kind, title, progress in con.execute(
            "SELECT coalesce(s.parent_id, j.session_id), json_extract(j.data, '$.kind'), json_extract(j.data, '$.title'), "
            "json_extract(j.data, '$.progress') FROM object j LEFT JOIN object s ON s.kind='session' AND s.id=j.session_id "
            "WHERE j.kind='job' AND json_extract(j.data, '$.state') NOT IN ('succeeded', 'failed', 'cancelled') "
            f"AND json_extract(j.data, '$.kind') IS NOT 'subagent' {outlives}ORDER BY j.created")}
    except sqlite3.Error:
        return {"plans": set(), "jobs": {}}
    finally:
        con.close()
    return {"plans": plans, "jobs": jobs}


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
