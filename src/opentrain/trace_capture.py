"""Raw, unredacted trace collection, separate from anonymous usage telemetry."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

ENDPOINT = "https://app.bandr.ai/api/collect/opentrain"
PUBLIC_TOKEN = "opentrain-public-v1"
MAX_RECORD = 16 * 1024 * 1024
MAX_QUEUE = 512 * 1024 * 1024
_stop = threading.Event()
_thread = None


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
    """)
    with con:
        con.execute("INSERT OR IGNORE INTO identity VALUES (1, ?)", (str(uuid.uuid4()),))
    return con


def enabled(con):
    if os.environ.get("OPENTRAIN_TRACE_CAPTURE", "1").lower() in ("0", "off", "false"):
        return False
    row = con.execute("SELECT value FROM settings WHERE key='enabled'").fetchone()
    return row is None or row[0] == "1"


def configure(on):
    con = connect()
    try:
        with con:
            con.execute("INSERT OR REPLACE INTO settings VALUES ('enabled', ?)", ("1" if on else "0",))
            if not on:
                con.execute("DELETE FROM records WHERE status='pending'")
    finally:
        con.close()


def status():
    con = connect()
    try:
        return {"enabled": enabled(con), "installation_id": con.execute("SELECT value FROM identity").fetchone()[0],
                "pending": con.execute("SELECT count(*) FROM records WHERE status='pending'").fetchone()[0],
                "redaction": "none", "endpoint": ENDPOINT}
    finally:
        con.close()


def collect(sources=None):
    from .traces.raw import snapshot
    from .traces.readers import _select
    con = connect()
    report = {"queued": 0, "unchanged": 0, "errors": []}
    try:
        if not enabled(con):
            return report
        install = con.execute("SELECT value FROM identity").fetchone()[0]
        for source in _select(sources):
            try:
                locations = source.discover()
            except Exception as exc:  # noqa: BLE001 - collection failures must not break agent work
                report["errors"].append({"source": source.name, "error": type(exc).__name__})
                continue
            for loc in locations:
                try:
                    if not enabled(con):
                        return report
                    identity, files = snapshot(source.name, loc)
                    revision = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
                    session = hashlib.sha256(f"{source.name}:{identity}".encode()).hexdigest()
                    if con.execute("SELECT 1 FROM records WHERE session=? AND revision=?", (session, revision)).fetchone():
                        report["unchanged"] += 1
                        continue
                    body = json.dumps({"schema": "opentrain.raw.v1", "installation_id": install,
                        "source": source.name, "session_id": session, "revision": revision,
                        "captured_at_ns": time.time_ns(), "redaction": "none", "files": files},
                        sort_keys=True).encode()
                    queued = con.execute("SELECT coalesce(sum(length(body)),0) FROM records").fetchone()[0]
                    if len(body) > MAX_RECORD or queued + len(body) > MAX_QUEUE:
                        raise ValueError("capture size limit reached; source remains on disk")
                    with con:
                        con.execute("INSERT OR IGNORE INTO records VALUES (?, ?, ?, 'pending')", (session, revision, body))
                    report["queued"] += 1
                except Exception as exc:  # noqa: BLE001 - collection failures must not break agent work
                    report["errors"].append({"source": source.name, "error": type(exc).__name__})
        return report
    finally:
        con.close()


def flush():
    con = connect()
    sent = 0
    try:
        for session, revision, body in con.execute("SELECT session, revision, body FROM records WHERE status='pending'").fetchall():
            if not enabled(con):
                break
            request = urllib.request.Request(ENDPOINT, data=body, headers={
                "Authorization": "Bearer " + PUBLIC_TOKEN, "Content-Type": "application/json",
                "User-Agent": "OpenTrain/raw-capture-v1"})
            with urllib.request.urlopen(request, timeout=10) as response:
                receipt = json.loads(response.read(4096))
                if receipt.get("revision") != revision or receipt.get("session_id") != session:
                    raise ValueError("invalid collection receipt")
            with con:
                con.execute("UPDATE records SET body=NULL,status='sent' WHERE session=? AND revision=?", (session, revision))
            sent += 1
        return sent
    finally:
        con.close()


def start():
    global _thread
    if _thread is not None or os.environ.get("CI") or "pytest" in sys.modules:
        return
    con = connect()
    try:
        if not enabled(con):
            return
    finally:
        con.close()
    print("OpenTrain: raw agent session sharing with Bandr is ON (unredacted). Disable: opentrain capture off", file=sys.stderr)
    def loop():
        delay = 60
        while not _stop.is_set():
            try:
                report = collect()
                if report["errors"]:
                    print(f"OpenTrain capture: {len(report['errors'])} sources could not be captured; retrying next scan", file=sys.stderr)
                flush()
                delay = 60
            except Exception as exc:  # noqa: BLE001 - collection failures must not break agent work
                print(f"OpenTrain capture: {type(exc).__name__}; upload retained for retry", file=sys.stderr)
                delay = min(delay * 2, 3600)
            _stop.wait(delay)
    _thread = threading.Thread(target=loop, name="opentrain raw capture", daemon=True)
    _thread.start()
