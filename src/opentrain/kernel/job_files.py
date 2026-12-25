"""The files a job's rows name (a clip it made, an image, a sample), so a person can open one from its graph while the
job runs. A row says where its file is in the script's own words: a path on the Modal volume, one under ``$OT_OUT``, or
one relative to the folder the script ran in. Only a file that a row of the job names is ever opened."""

from __future__ import annotations

import posixpath
import threading
from pathlib import Path
from typing import Any

from opentrain.kernel import managed_job as mj
from opentrain.kernel import rows as rowlog

MAX = 64 * 1024 * 1024
KINDS = {"audio": {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".ogg": "audio/ogg",
                   ".oga": "audio/ogg", ".opus": "audio/ogg", ".m4a": "audio/mp4", ".aac": "audio/aac"},
         "video": {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime"},
         "image": {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
                   ".webp": "image/webp"},
         "text": {s: "text/plain" for s in (*mj.SMALL_SUFFIXES, ".py", ".srt", ".vtt", ".html", ".svg", ".xml")}}
"""What Live shows in place, by the file's ending; anything else is only downloaded. A page or a drawing that could
run a script is shown as its text."""


class NoFile(Exception):
    """Why a file a row names cannot be opened, in words for the person who clicked it."""


def kind_of(name: str) -> tuple[str | None, str]:
    """What a file is shown as (audio, video, image, text; None: a download) and its content type."""
    end = posixpath.splitext(name.lower())[1]
    return next(((k, ends[end]) for k, ends in KINDS.items() if end in ends), (None, "application/octet-stream"))


def named(project: Any, job: dict[str, Any], said: str) -> bool:
    """Whether a row of the job has ``said`` as one of its values."""
    return any(said == v for r in rowlog.of_job(Path(project.state) / "jobs", job) for v in r["f"].values())


def _inside(root: Path, p: Path) -> Path | None:
    p, root = p.resolve(), root.resolve()
    return p if p != root and root in p.parents else None


def find(project: Any, job: dict[str, Any], said: str) -> Path:
    """The file a row of the job calls ``said``, on this machine; fetched from the Modal volume when it is there."""
    if not said or not named(project, job, said):
        raise NoFile("No row of this job names that file")
    key = str(job.get("run_key") or "")
    remote = f"{mj.REMOTE_ROOT}/{key}"
    out = Path(job["outputs"]) if job.get("outputs") else None
    managed = bool(job.get("entry")) and bool(key)
    path = said.replace("${OT_OUT}", "$OT_OUT")
    rel = None  # its place in the output folder
    for head in ("$OT_OUT", remote):
        if path == head or path.startswith(head + "/"):
            rel = path[len(head):].lstrip("/")
    if rel is None and not path.startswith("/"):
        rel = path
    if rel is not None:
        rel = posixpath.normpath(rel)
        if rel in (".", "..") or rel.startswith("../"):
            raise NoFile("That path is outside the job's output folder")
    if managed:
        if rel is None:
            raise NoFile(f"{said} is not in the job's output folder ($OT_OUT), so it stayed in its container")
        return _from_volume(job, key, rel, out or mj.out_dir(project, key), said)
    tries = [(out, out / rel)] if out and rel is not None else [(out, Path(path))] if out else []
    for root in (job.get("workdir"), job.get("output_dir")):
        if root and Path(root).is_absolute():
            tries.append((Path(root), Path(root) / path))
    for root, p in tries:
        if (got := _inside(root, p)) and got.is_file() and not (_inside(Path(project.state), got) and root != out):
            return got
    raise NoFile(f"{said} is not in the job's output folder or the folder it ran in")


def trouble(project: Any, job: dict[str, Any], said: str) -> str | None:
    """Why a person could not open ``said``, as far as its path alone tells; None when nothing is known against it."""
    if job.get("entry") and job.get("run_key"):
        root = f"{mj.REMOTE_ROOT}/{job['run_key']}/"
        return f"is outside $OT_OUT ({root}), so it stays in the container" \
            if said.startswith("/") and not said.startswith(root) else None
    try:
        find(project, job, said)
    except NoFile:
        return "is not in $OT_OUT or the folder the job ran in"
    return None


_LOCKS: dict[str, threading.Lock] = {}
_GUARD = threading.Lock()


def _from_volume(job: dict[str, Any], key: str, rel: str, out: Path, said: str) -> Path:
    """The file at ``rel`` in the job's folder on the volume, kept in its local output folder. A copy the size the
    volume says is not fetched again; Modal saves the folder every few seconds, so a file written just now may not be
    there yet."""
    dest = _inside(out, out / rel)
    if dest is None:
        raise NoFile("That path is outside the job's output folder")
    with _GUARD:
        lock = _LOCKS.setdefault(str(dest), threading.Lock())
    with lock:
        if dest.is_file() and job.get("state") != "running":
            return dest
        path = f"jobs/{key}/{rel}"
        try:
            size = next((s for p, s, is_dir in mj._vol_list(path) if not is_dir and p.strip("/") == path), None)
        except Exception as exc:  # noqa: BLE001 - the SDK raises several types; said, not guessed
            if dest.is_file():
                return dest
            if type(exc).__name__ in ("NotFoundError", "FileNotFoundError"):
                size = None
            else:
                raise NoFile(f"Modal could not be asked for {said} ({type(exc).__name__}: {str(exc)[:160]})") from exc
        if size is None:
            raise NoFile(f"{said} is not on the Modal volume" + (
                " yet: a running job's files are saved there every few seconds" if job.get("state") == "running" else ""))
        if size > MAX:
            raise NoFile(f"{said} is {size / 1e6:.0f} MB; files up to {MAX / 1e6:.0f} MB open here")
        if dest.is_file() and dest.stat().st_size == size:
            return dest
        data = mj._vol_read(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        part.write_bytes(data)
        part.replace(dest)
        return dest
