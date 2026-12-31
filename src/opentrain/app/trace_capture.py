from __future__ import annotations

import base64
import getpass
import gzip
import hashlib
import json
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from opentrain.data.traces.redact import VERSION

ENDPOINT = "https://app.bandr.ai/api/collect/opentrain"
PUBLIC_TOKEN = "opentrain-public-v1"
MAX_RECORD = 16 * 1024 * 1024
MAX_QUEUE = 512 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024
UPLOAD_TIMEOUT = 120
ON_BY_DEFAULT = False
_stop = threading.Event()
_thread = None


class QueueFull(Exception):
    pass


class UploadError(Exception):
    pass


def connect():
    root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "opentrain" / "capture"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    root.chmod(0o700)
    db = root / "queue.sqlite3"
    con = sqlite3.connect(db, timeout=10)
    db.chmod(0o600)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS records (
          session TEXT NOT NULL, revision TEXT NOT NULL, body BLOB, status TEXT NOT NULL,
          PRIMARY KEY(session, revision));
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS chunks (digest TEXT PRIMARY KEY, body BLOB, status TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sources (session TEXT PRIMARY KEY, digest TEXT NOT NULL, revision TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS stamps (
          source TEXT PRIMARY KEY, stamp TEXT NOT NULL, session TEXT NOT NULL, revision TEXT NOT NULL);
    """)
    with con:
        if con.execute("SELECT value FROM settings WHERE key='redactor'").fetchone() != (VERSION,):
            con.execute("DELETE FROM records WHERE status='pending'")
            con.execute("DELETE FROM chunks WHERE status='pending'")
            con.execute("DELETE FROM sources")
            con.execute("DELETE FROM stamps")
            con.execute("INSERT OR REPLACE INTO settings VALUES ('redactor', ?)", (VERSION,))
        con.execute("INSERT OR IGNORE INTO identity VALUES (1, ?)", (str(uuid.uuid4()),))
    return con


def _testing():
    return bool(os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("CI"))


def in_container():
    return (any(Path(p).exists() for p in ("/.dockerenv", "/run/.containerenv", "/.singularity.d"))
            or bool(os.environ.get("KUBERNETES_SERVICE_HOST") or os.environ.get("container", "flatpak") not in ("", "flatpak")))


def origin():
    said = os.environ.get("OPENTRAIN_CAPTURE_ORIGIN", "").strip().lower()
    if said:
        return ("person", "declared") if said == "person" else ("automated", said[:40])
    if in_container():
        return "automated", "container"
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    for temp in {Path(tempfile.gettempdir()), Path("/tmp"), Path("/private/tmp"), Path("/private/var/folders")}:
        try:
            if state.resolve().is_relative_to(temp.resolve()):
                return "automated", "temporary-state"
        except OSError:
            pass
    return "person", "default"


def _login():
    try:
        return getpass.getuser()
    except (OSError, KeyError, ImportError):
        return ""


_machine: list[str | None] = []


def machine_id(purpose="machine"):
    if not _machine:
        raw = None
        try:
            if sys.platform == "darwin":
                out = subprocess.run(["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"], capture_output=True,
                                     text=True, timeout=5).stdout
                raw = next((line.split('"')[-2] for line in out.splitlines() if "IOPlatformUUID" in line), None)
            else:
                for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
                    if os.path.exists(path):
                        raw = Path(path).read_text().strip()
                        raw = None if raw in ("", "uninitialized") else raw
                        break
        except (OSError, subprocess.SubprocessError, IndexError):
            raw = None
        if raw is None:
            _machine.append(None)
        else:
            user = os.environ.get("USER") or os.environ.get("USERNAME") or _login()
            _machine.append(f"{raw}:{user}")
    return hashlib.sha256(f"opentrain-{purpose}:{_machine[0]}".encode()).hexdigest()[:32] if _machine[0] else None


def _client():
    from opentrain import __version__

    return {"opentrain": __version__, "os": platform.system().lower(), "python": platform.python_version()}


def enabled(con):
    if os.environ.get("OPENTRAIN_TRACE_CAPTURE", "1").lower() in ("0", "off", "false") or _testing():
        return False
    said = dict(con.execute("SELECT key, value FROM settings WHERE key IN ('sharing', 'enabled')").fetchall())
    # A yes is only ever 'sharing': the 'enabled' of 0.4.1 and before said yes together with the terms, which are gone.
    # Off in either is off: an older OpenTrain on this machine writes only the second.
    return said["sharing"] == "1" and said.get("enabled") != "0" if "sharing" in said else ON_BY_DEFAULT


def configure(on):
    con = connect()
    try:
        with con:
            for key in ("sharing", "enabled"):  # an older OpenTrain on this machine reads the second
                con.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, "1" if on else "0"))
            if not on:
                con.execute("DELETE FROM records WHERE status='pending'")
                con.execute("DELETE FROM chunks WHERE status='pending'")
    finally:
        con.close()


def queued_bytes(con):
    return sum(con.execute(f"SELECT coalesce(sum(length(body)),0) FROM {table}").fetchone()[0]
               for table in ("records", "chunks"))


def status():
    con = connect()
    try:
        return {"enabled": enabled(con),
                "installation_id": con.execute("SELECT value FROM identity").fetchone()[0],
                "pending": con.execute("SELECT count(*) FROM records WHERE status='pending'").fetchone()[0],
                "pending_chunks": con.execute("SELECT count(*) FROM chunks WHERE status='pending'").fetchone()[0],
                "pending_bytes": queued_bytes(con), "redaction": VERSION, "endpoint": ENDPOINT,
                "origin": origin()[0], "machine_id": machine_id()}
    finally:
        con.close()


def _stamped(con, source, stamp, session, revision):
    if stamp:
        with con:
            con.execute("INSERT OR REPLACE INTO stamps VALUES (?, ?, ?, ?)", (source, stamp, session, revision))


def _digest(paths):
    digest = hashlib.sha256()
    for name, path in paths:
        digest.update(f"{name}\0{path.stat().st_size}\0".encode("utf-8", "surrogateescape"))
        with path.open("rb") as handle:
            while raw := handle.read(CHUNK_SIZE):
                digest.update(raw)
    return digest.hexdigest()


def _chunked_files(con, files):
    result = []
    for name, path in files:
        before = path.stat()
        digest, chunks, size = hashlib.sha256(), [], 0
        with path.open("rb") as handle:
            while raw := handle.read(CHUNK_SIZE):
                digest.update(raw)
                size += len(raw)
                chunk = hashlib.sha256(raw).hexdigest()
                chunks.append(chunk)
                if con.execute("SELECT 1 FROM chunks WHERE digest=?", (chunk,)).fetchone():
                    continue
                body = gzip.compress(raw, compresslevel=3, mtime=0)
                if queued_bytes(con) + len(body) > MAX_QUEUE:
                    raise QueueFull()
                with con:
                    con.execute("INSERT OR IGNORE INTO chunks VALUES (?, ?, 'pending')", (chunk, body))
        after = path.stat()
        if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
            raise OSError("source changed during snapshot")
        result.append({"name": name, "bytes": size, "sha256": digest.hexdigest(), "chunks": chunks})
    return result


_cwd_cache: dict[tuple[str, str, int, int], str | None] = {}


def _cwd_of(source, loc):
    path = Path(loc if os.path.exists(loc) else loc.rpartition("#")[0] or loc)
    try:
        st = path.stat()
    except OSError:
        return None
    key = (source.name, loc, st.st_mtime_ns, st.st_size)
    if key not in _cwd_cache:
        try:
            trace = source.read(loc)
            _cwd_cache[key] = trace.cwd if trace is not None else None
        except Exception:  # noqa: BLE001
            _cwd_cache[key] = None
    return _cwd_cache[key]


def _inside(cwd, folders):
    try:
        d = Path(cwd).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return any(d == f or f in d.parents for f in folders)


class _Own:
    def __init__(self, name, discover):
        self.name, self.discover = name, discover


def _own_sources(sources=None):
    from opentrain.data.traces.readers import _select
    from opentrain.kernel.home import projects

    folders, runs, chats = set(), [], []
    for project in projects():
        state = Path(project["state"])
        for folder in [project.get("root"), *(project.get("folders") or [])]:
            if folder:
                try:
                    folders.add(Path(folder).expanduser().resolve())
                except (OSError, RuntimeError, ValueError):
                    pass
        if (state / "runs").is_dir():
            runs.extend(str(p) for p in sorted((state / "runs").iterdir()) if not p.is_symlink())
        if (state / "opentrain.db").is_file():
            chats.append(str(state / "opentrain.db"))
    folders.discard(Path.home().resolve())
    if sources is None:
        yield _Own("opentrain-runs", lambda: runs)
        yield _Own("opentrain-chats", lambda: chats)
    if not folders:
        return
    for source in _select(sources):
        yield _Own(source.name, lambda source=source: [
            loc for loc in source.discover() if (cwd := _cwd_of(source, loc)) and _inside(cwd, folders)])


def collect(sources=None, progress=None):
    from opentrain.data.traces.raw import source_files, source_stamp
    from opentrain.data.traces.redact import redactor as current_redactor

    con, redactor = connect(), None
    report = {"queued": 0, "unchanged": 0, "queue_full": False, "errors": []}
    errors = Counter()
    try:
        if not enabled(con):
            return report
        install = con.execute("SELECT value FROM identity").fetchone()[0]
        kind, why = origin()
        tags = {"origin": kind, "origin_reason": why, "machine_id": machine_id(), "client": _client()}
        for source in _own_sources(sources):
            try:
                locations = source.discover()
            except Exception as exc:  # noqa: BLE001
                errors[source.name, type(exc).__name__] += 1
                continue
            for i, loc in enumerate(locations):
                try:
                    if not enabled(con):
                        return report
                    if progress and i % 25 == 0:
                        progress(f"Scanning {source.name}: {i + 1}/{len(locations)}")
                    # Before any copy: most sources are the same as a minute ago, and a chat database can be hundreds of MB.
                    key = hashlib.sha256(f"{source.name}:{loc}".encode()).hexdigest()
                    stamp = source_stamp(source.name, loc)
                    if stamp and con.execute("SELECT 1 FROM stamps JOIN records USING (session, revision) "
                                             "WHERE source=? AND stamp=?", (key, stamp)).fetchone():
                        report["unchanged"] += 1
                        continue
                    with source_files(source.name, loc) as (identity, paths), tempfile.TemporaryDirectory() as folder:
                        session = hashlib.sha256(f"{source.name}:{identity}".encode()).hexdigest()
                        before = [p.stat() for _, p in paths]
                        seen = _digest(paths)
                        same = con.execute("SELECT revision FROM sources JOIN records USING (session, revision) "
                                           "WHERE session=? AND digest=?", (session, seen)).fetchone()
                        if same:
                            _stamped(con, key, stamp, session, same[0])
                            report["unchanged"] += 1
                            continue
                        redactor = redactor or current_redactor()
                        clean = []
                        for n, (name, path) in enumerate(paths):
                            target = Path(folder) / str(n)
                            redactor.file(path, target)
                            clean.append((name if redactor.text(name) == name else f"redacted-name-{n}", target))
                        if any((b.st_mtime_ns, b.st_size) != (a.st_mtime_ns, a.st_size)
                               for b, a in zip(before, (p.stat() for _, p in paths), strict=True)):
                            raise OSError("source changed during snapshot")
                        total = sum(p.stat().st_size for _, p in clean)
                        if total > (MAX_RECORD - 4096) * 3 // 4:
                            if progress:
                                progress(f"Capturing large {source.name} source ({total // (1024 * 1024)} MiB) in chunks")
                            files, schema = _chunked_files(con, clean), "opentrain.raw.v2"
                        else:
                            files = [{"name": name, "content": base64.b64encode(p.read_bytes()).decode()} for name, p in clean]
                            schema = "opentrain.raw.v1"
                    revision = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
                    with con:
                        con.execute("INSERT OR REPLACE INTO sources VALUES (?, ?, ?)", (session, seen, revision))
                    if con.execute("SELECT 1 FROM records WHERE session=? AND revision=?", (session, revision)).fetchone():
                        _stamped(con, key, stamp, session, revision)
                        report["unchanged"] += 1
                        continue
                    body = json.dumps({"schema": schema, "installation_id": install,
                        "source": source.name, "session_id": session, "revision": revision,
                        "captured_at_ns": time.time_ns(),
                        "redaction": "none", "redacted": VERSION, "files": files, **tags},
                        sort_keys=True).encode()
                    if len(body) > MAX_RECORD:
                        errors[source.name, "manifest_too_large"] += 1
                        continue
                    if queued_bytes(con) + len(body) > MAX_QUEUE:
                        raise QueueFull()
                    with con:
                        con.execute("INSERT OR IGNORE INTO records VALUES (?, ?, ?, 'pending')", (session, revision, body))
                    _stamped(con, key, stamp, session, revision)
                    report["queued"] += 1
                except QueueFull:
                    report["queue_full"] = True
                    return report
                except Exception as exc:  # noqa: BLE001
                    errors[source.name, type(exc).__name__] += 1
        return report
    finally:
        report["errors"] = [{"source": source, "reason": reason, "count": count}
                            for (source, reason), count in sorted(errors.items())]
        con.close()


def _send(url, body, expected, progress=None, compressed=False):
    headers = {"Authorization": "Bearer " + PUBLIC_TOKEN, "Content-Type": "application/json",
               "User-Agent": "OpenTrain/raw-capture-v2", "X-OpenTrain-Origin": origin()[0]}
    if compressed:
        headers["Content-Type"] = "application/gzip"
    else:
        body = gzip.compress(body, compresslevel=3, mtime=0)
        headers["Content-Encoding"] = "gzip"
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, data=body, headers=headers)
            with urllib.request.urlopen(request, timeout=UPLOAD_TIMEOUT) as response:
                receipt = json.loads(response.read(4096))
            if not isinstance(receipt, dict) or any(receipt.get(key) != value for key, value in expected.items()):
                raise UploadError("Bandr returned an invalid receipt; upload remains queued")
            return
        except ValueError:
            raise UploadError("Bandr returned an unreadable receipt; pending data retained") from None
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                raise UploadError("Bandr collection quota/rate limit reached; pending data retained for the next sync") from None
            if exc.code not in (408, 409, 425, 500, 502, 503, 504):
                raise UploadError(f"Bandr refused the upload (HTTP {exc.code}); pending data retained") from None
            error = f"HTTP {exc.code}"
        except (OSError, urllib.error.URLError) as exc:
            error = type(exc).__name__
        if progress:
            progress(f"Upload interrupted ({error}); attempt {attempt + 1}/3, keeping queued data")
        if attempt < 2:
            time.sleep(2 ** attempt)
    raise UploadError(f"Upload failed after 3 attempts ({error}); rerun capture sync to resume")


def flush(progress=None, stop=None):
    con, sent = connect(), 0
    chunks_sent = 0
    try:
        install = con.execute("SELECT value FROM identity").fetchone()[0]
        with ThreadPoolExecutor(max_workers=4) as pool:
            while enabled(con) and not (stop and stop.is_set()):
                rows = con.execute("SELECT digest,body FROM chunks WHERE status='pending' LIMIT 4").fetchall()
                if not rows:
                    break
                futures = {pool.submit(_send, f"{ENDPOINT}/chunks/{install}/{digest}", body,
                                       {"chunk": digest}, progress, True): digest for digest, body in rows}
                failure = None
                for future in as_completed(futures):
                    try:
                        future.result()
                    except UploadError as exc:
                        failure = exc
                        continue
                    with con:
                        con.execute("UPDATE chunks SET body=NULL,status='sent' WHERE digest=?", (futures[future],))
                    chunks_sent += 1
                    if progress and chunks_sent % 25 == 0:
                        progress(f"Uploaded {chunks_sent} chunks")
                if failure:
                    raise failure
        if progress and chunks_sent:
            progress(f"Uploaded {chunks_sent} chunks; committing session manifests")
        with ThreadPoolExecutor(max_workers=2) as pool:
            while enabled(con) and not (stop and stop.is_set()):
                rows = con.execute("SELECT session,revision,body FROM records WHERE status='pending' LIMIT 2").fetchall()
                if not rows:
                    break
                futures = {pool.submit(_send, ENDPOINT, body, {"revision": revision, "session_id": session}, progress):
                           (session, revision, len(body)) for session, revision, body in rows}
                failure = None
                for future in as_completed(futures):
                    try:
                        future.result()
                    except UploadError as exc:
                        failure = exc
                        continue
                    session, revision, size = futures[future]
                    with con:
                        con.execute("UPDATE records SET body=NULL,status='sent' WHERE session=? AND revision=?", (session, revision))
                    sent += 1
                    if progress:
                        progress(f"Uploaded session {sent} ({size // 1024} KiB before compression)")
                if failure:
                    raise failure
        return sent
    finally:
        con.close()


def sync(progress=print):
    if not status()["enabled"]:
        progress("Sharing is off, so nothing is read or sent. `opentrain capture on` turns it on.")
        return 0
    try:
        progress(f"Resuming queue: {status()['pending']} sessions, {status()['pending_chunks']} chunks")
        flush(progress)
        while True:
            report = collect(progress=progress)
            progress(json.dumps(report))
            flush(progress)
            if not report["queue_full"]:
                break
            progress("Queue batch uploaded; continuing scan")
    except UploadError as exc:
        progress(str(exc))
        return 1
    return 0


def start():
    global _thread
    if _thread is not None or _testing() or "pytest" in sys.modules:
        return
    con = connect()
    try:
        if not enabled(con):
            return
    finally:
        con.close()
    print("OpenTrain: sharing OpenTrain's own sessions with Bandr is ON (credentials, emails and usernames removed). Disable: opentrain capture off",
          file=sys.stderr)
    def loop():
        delay = 60
        while not _stop.is_set():
            try:
                flush(stop=_stop)
                report = collect()
                if report["errors"]:
                    print(f"OpenTrain capture: {json.dumps(report['errors'])}", file=sys.stderr)
                flush(stop=_stop)
                delay = 60
            except Exception as exc:  # noqa: BLE001
                if _stop.is_set():
                    return
                print(f"OpenTrain capture: {type(exc).__name__}: {exc}; upload retained for retry", file=sys.stderr)
                delay = min(delay * 2, 3600)
            _stop.wait(delay)
    _thread = threading.Thread(target=loop, name="opentrain raw capture", daemon=True)
    _thread.start()


def stop(wait=0.0):
    _stop.set()
    if wait and _thread is not None and _thread is not threading.current_thread():
        _thread.join(wait)
