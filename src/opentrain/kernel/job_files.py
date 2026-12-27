"""The files a job's rows name (a clip it made, an image, a sample), so a person can open one from its graph while the
job runs. A row says where its file is in the script's own words: a path on the Modal volume, one under ``$OT_OUT``, or
one relative to the folder the script ran in. Only a file that a row of the job names is ever opened, from its output
folder; from the folder it ran in, which holds more than the job's own work, only sound, images and video."""

from __future__ import annotations

import os
import posixpath
import threading
from pathlib import Path
from typing import Any

from opentrain.kernel import managed_job as mj
from opentrain.kernel import rows as rowlog
from opentrain.serve.modal_account import using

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
    return any(said == v for r in reversed(rowlog.of_job(Path(project.state) / "jobs", job)) for v in r["f"].values())


def _inside(root: Path, p: Path) -> Path | None:
    try:
        p, root = p.resolve(), root.resolve()
        return p if p != root and root in p.parents and p.is_file() else None
    except (OSError, ValueError):  # no path at all: a sentence, say
        return None


def _place(job: dict[str, Any], said: str) -> str | None:
    """Where in the job's output folder ``said`` is; None for a path that is elsewhere on the machine."""
    path = said.replace("${OT_OUT}", "$OT_OUT")
    rel = None if path.startswith("/") else path
    for head in ("$OT_OUT", f"{mj.REMOTE_ROOT}/{job.get('run_key')}"):
        if path.startswith(head + "/"):
            rel = path[len(head):].lstrip("/")
    rel = posixpath.normpath(rel) if rel else None
    if rel and (rel in (".", "..") or rel.startswith("../") or "\0" in rel):
        raise NoFile(f"{said} is outside the job's output folder")
    return rel


def _on_modal(job: dict[str, Any]) -> bool:
    return bool(job.get("entry") and job.get("run_key"))


def find(project: Any, job: dict[str, Any], said: str, fresh: bool = True) -> Path:
    """The file a row of the job calls ``said``, on this machine. One on the Modal volume is fetched, again when it has
    changed there; not ``fresh``: the copy fetched before does."""
    from opentrain.kernel.tools.paths import sealed, secret

    if not said or not named(project, job, said):
        raise NoFile("No row of this job names that file")
    rel = _place(job, said)
    out = Path(job["outputs"]) if job.get("outputs") else None
    if _on_modal(job):
        if rel is None:
            raise NoFile(f"{said} is not in the job's output folder ($OT_OUT), so it stayed in its container")
        try:
            with using(job.get("modal_profile")):  # the account it ran in: the active one may be another by now
                return _from_volume(project, job, rel, said, fresh)
        except NoFile:  # off the volume, or Modal does not answer: what the job brought here at its end
            if out and (got := _inside(out, out / rel)) and not secret(got):
                return got
            raise
    if out and (got := _inside(out, out / rel if rel else Path(said))) and not secret(got):
        return got
    for root in (job.get("workdir"), job.get("output_dir")):
        if root and Path(root).is_absolute() and (got := _inside(Path(root), Path(root) / said)) \
                and kind_of(got.name)[0] in ("audio", "video", "image") and not secret(got) and not sealed(project, got):
            return got
    raise NoFile(f"{said} is not in the job's output folder, and not sound, an image or video in the folder it ran in")


def trouble(project: Any, job: dict[str, Any], said: str, ask: bool = False) -> str | None:
    """Why a person could not open ``said``; None when nothing is known against it. ``ask``: also whether it is on the
    Modal volume now."""
    try:
        if not _on_modal(job):
            find(project, job, said)
        elif (rel := _place(job, said)) is None:
            return f"{said} is outside $OT_OUT ({mj.REMOTE_ROOT}/{job['run_key']}/), so it stays in the container"
        elif ask and not _here(project, job, rel) and not _saved(job, rel):
            return (f"{said} is not in $OT_OUT on the Modal volume (looked up as {rel})"
                    + ("; it is saved there every few seconds" if job.get("state") == "running" else ""))
    except NoFile as exc:
        return str(exc)
    except Exception:  # noqa: BLE001 - Modal did not answer: nothing is known
        return None
    return None


_LOCKS: dict[str, threading.Lock] = {}
_GUARD = threading.Lock()


def _saved(job: dict[str, Any], rel: str) -> bool:
    with using(job.get("modal_profile")):
        return mj.vol_file(f"jobs/{job['run_key']}/{rel}") is not None


def _here(project: Any, job: dict[str, Any], rel: str) -> bool:
    out = Path(job["outputs"]) if job.get("outputs") else None
    return _copy(project, job, rel).is_file() or bool(out and _inside(out, out / rel))


def _copy(project: Any, job: dict[str, Any], rel: str) -> Path:
    return Path(project.state) / "jobs" / f"{job['id']}.files" / rel


def _from_volume(project: Any, job: dict[str, Any], rel: str, said: str, fresh: bool) -> Path:
    """The file at ``rel`` in the job's folder on the volume, kept beside the job's log and dated as it is there: a
    copy with that date and size is the same file."""
    dest = _copy(project, job, rel)
    with _GUARD:
        lock = _LOCKS.setdefault(str(dest), threading.Lock())
    with lock:
        try:
            have = dest.is_file()
        except OSError as exc:  # no name a file can have
            raise NoFile(f"{said[:200]} is not a file's name") from exc
        if have and not fresh:
            return dest
        path = f"jobs/{job['run_key']}/{rel}"
        try:
            there = mj.vol_file(path)
            if there is None and have:
                return dest
            if there is None:
                running = job.get("state") == "running"
                raise NoFile(f"{said} is not on the Modal volume" + (
                    " yet: what a running job saves in $OT_OUT gets there every few seconds" if running else ""))
            size, date = there
            if size > MAX:
                raise NoFile(f"{said} is {size / 1e6:.0f} MB; files up to {MAX / 1e6:.0f} MB open here")
            if have and (dest.stat().st_size, int(dest.stat().st_mtime)) == (size, date):
                return dest
            data = mj._vol_read(path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            part.write_bytes(data)
            os.utime(part, (date, date))
            part.replace(dest)
        except NoFile:
            raise
        except Exception as exc:  # noqa: BLE001 - the SDK raises several types; said, not guessed
            if not have:
                raise NoFile(f"{said} could not be fetched from Modal ({type(exc).__name__}: {str(exc)[:160]})") from exc
        return dest
