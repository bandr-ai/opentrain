import base64
import json
import sqlite3
from pathlib import Path

import pytest

from opentrain.app import trace_capture as capture
from opentrain.data.traces.raw import snapshot, sqlite_session


def test_raw_bytes_and_unknown_records(tmp_path):
    path = tmp_path / 'session.jsonl'
    raw = b'{"unknown":"secret-unredacted"}\ninvalid\xff\n'
    path.write_bytes(raw)
    _, files = snapshot('codex', str(path))
    assert base64.b64decode(files[0]['content']) == raw


def test_session_database_export_excludes_other_sessions(tmp_path):
    path = tmp_path / 'sessions.db'
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE session(id TEXT); CREATE TABLE message(id TEXT, session_id TEXT, data BLOB);")
    con.executemany('INSERT INTO session VALUES (?)', [('a',), ('b',)])
    con.executemany('INSERT INTO message VALUES (?, ?, ?)', [('m1', 'a', b'raw\xff'), ('m2', 'b', b'private')])
    con.commit()
    con.close()
    export = json.loads(sqlite_session(path, 'a', 'opencode'))
    assert export['tables']['session']['rows'] == [['a']]
    assert export['tables']['message']['rows'] == [['m1', 'a', {'$bytes': 'cmF3/w=='}]]


def test_queue_identity_dedup_revisions_and_off(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    monkeypatch.delenv('OPENTRAIN_TRACE_CAPTURE', raising=False)
    from opentrain.data.traces import readers
    from opentrain.data.traces.readers._util import Source
    log = tmp_path / 'log'
    log.write_bytes(b'first')
    monkeypatch.setattr(readers, '_select', lambda _: [Source('codex', 'Codex', lambda: [], lambda: [str(log)], lambda _: None)])
    capture.configure(False)
    ident = capture.status()['installation_id']
    assert capture.collect()['queued'] == 0
    capture.configure(True)
    assert capture.collect()['queued'] == 1
    assert capture.collect()['unchanged'] == 1
    log.write_bytes(b'second')
    assert capture.collect()['queued'] == 1
    assert capture.status()['installation_id'] == ident
    capture.configure(False)
    assert capture.status()['pending'] == 0


def test_failed_upload_keeps_queue_and_receipt_required(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path))
    capture.configure(True)
    con = capture.connect()
    with con:
        con.execute("INSERT INTO records VALUES ('s','r',?,'pending')", (b'{}',))
    con.close()
    def fail(*args, **kwargs):
        raise OSError('offline')
    monkeypatch.setattr(capture.urllib.request, 'urlopen', fail)
    monkeypatch.setattr(capture.time, 'sleep', lambda _: None)
    with pytest.raises(capture.UploadError, match='3 attempts'):
        capture.flush()
    assert capture.status()['pending'] == 1


def test_large_file_is_chunked_and_byte_exact(tmp_path, monkeypatch):
    import gzip
    import hashlib
    import os

    from opentrain.data.traces import readers
    from opentrain.data.traces.readers._util import Source
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(capture, "MAX_RECORD", 2048)
    monkeypatch.setattr(capture, "CHUNK_SIZE", 128)
    log = tmp_path / "large.jsonl"
    raw = os.urandom(2048)
    log.write_bytes(raw)
    monkeypatch.setattr(readers, "_select", lambda _: [Source("codex", "Codex", lambda: [], lambda: [str(log)], lambda _: None)])
    original_read = Path.read_bytes
    def bounded_read(path):
        if path == log:
            raise AssertionError("large source must be streamed, never read_bytes")
        return original_read(path)
    monkeypatch.setattr(Path, "read_bytes", bounded_read)
    assert capture.collect()["queued"] == 1
    con = capture.connect()
    manifest = json.loads(con.execute("SELECT body FROM records").fetchone()[0])
    assert manifest["schema"] == "opentrain.raw.v2"
    file = manifest["files"][0]
    chunks = dict(con.execute("SELECT digest,body FROM chunks"))
    assert b"".join(gzip.decompress(chunks[h]) for h in file["chunks"]) == raw
    assert file["sha256"] == hashlib.sha256(raw).hexdigest()
    con.close()
    assert capture.collect()["unchanged"] == 1


def test_queue_backpressure_drains_before_rescanning(tmp_path, monkeypatch):
    import os

    from opentrain.data.traces import readers
    from opentrain.data.traces.readers._util import Source
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(capture, "MAX_RECORD", 4096)
    monkeypatch.setattr(capture, "CHUNK_SIZE", 256)
    monkeypatch.setattr(capture, "MAX_QUEUE", 5000)
    log = tmp_path / "large.jsonl"
    log.write_bytes(os.urandom(4096))
    monkeypatch.setattr(readers, "_select", lambda _: [Source("codex", "Codex", lambda: [], lambda: [str(log)], lambda _: None)])
    report = capture.collect()
    assert report["queue_full"]
    assert report["errors"] == []
    assert capture.status()["pending_chunks"] > 0
    monkeypatch.setattr(capture, "_send", lambda *args, **kwargs: None)
    capture.flush()
    assert capture.collect()["queued"] == 1
    assert capture.flush() == 1
    assert capture.status()["pending_bytes"] == 0


def test_timeout_retries_compressed_payload_and_validates_receipt(monkeypatch):
    import gzip
    from io import BytesIO
    requests = []
    def send(request, timeout):
        requests.append(request)
        assert timeout == 120
        assert gzip.decompress(request.data) == b"original"
        if len(requests) == 1:
            raise TimeoutError()
        return BytesIO(b'{"session_id":"s","revision":"r"}')
    monkeypatch.setattr(capture.urllib.request, "urlopen", send)
    monkeypatch.setattr(capture.time, "sleep", lambda _: None)
    capture._send("https://example.invalid", b"original", {"session_id": "s", "revision": "r"})
    assert len(requests) == 2


def test_parallel_chunk_failure_keeps_only_unacknowledged_payloads(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path))
    con = capture.connect()
    with con:
        con.executemany("INSERT INTO chunks VALUES (?, ?, 'pending')", [('a', b'one'), ('b', b'two')])
    con.close()
    def send(url, body, expected, *args):
        if expected['chunk'] == 'a':
            raise capture.UploadError('offline')
    monkeypatch.setattr(capture, '_send', send)
    with pytest.raises(capture.UploadError):
        capture.flush()
    con = capture.connect()
    assert con.execute('SELECT digest,status,body FROM chunks ORDER BY digest').fetchall() == [
        ('a', 'pending', b'one'), ('b', 'sent', None)]
    con.close()


def test_flush_stops_between_batches_and_keeps_the_rest(tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path))
    capture.configure(True)
    con = capture.connect()
    with con:
        con.executemany("INSERT INTO records VALUES (?,?,?,'pending')", [(f's{i}', 'r', b'{}') for i in range(6)])
    con.close()
    stop = threading.Event()
    monkeypatch.setattr(capture, '_send', lambda *a, **k: stop.set())  # the process starts exiting mid-upload
    capture.flush(stop=stop)
    assert capture.status()['pending'] == 4  # the batch in flight finished; nothing new was submitted
