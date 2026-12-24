import base64
import json
import sqlite3
from pathlib import Path

import pytest

from opentrain.app import terms
from opentrain.app import trace_capture as capture
from opentrain.data.traces.raw import snapshot, sqlite_session

REAL_AGREED = terms.agreed
REAL_TESTING = capture._testing


@pytest.fixture(autouse=True)
def _agreed(monkeypatch):
    """The queue tests run as a person who agreed, outside a test run; the consent and test-run tests say otherwise."""
    monkeypatch.setattr(terms, "agreed", lambda: True)
    monkeypatch.setattr(capture, "_testing", lambda: False)  # pytest resets PYTEST_CURRENT_TEST every phase
    monkeypatch.delenv("OPENTRAIN_CAPTURE_ORIGIN", raising=False)


def test_a_test_run_never_collects_even_in_a_server_it_starts(tmp_path, monkeypatch):
    """Servers and CLIs a test starts inherit PYTEST_CURRENT_TEST: they never upload, whatever their state folder."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    con = capture.connect()
    assert capture.enabled(con)
    monkeypatch.setattr(capture, "_testing", REAL_TESTING)
    assert not capture.enabled(con)  # this very run: PYTEST_CURRENT_TEST is set
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    monkeypatch.setenv("CI", "true")
    assert not capture.enabled(con)
    monkeypatch.delenv("CI")
    assert capture.enabled(con)
    con.close()


def test_manifests_say_who_sent_them(tmp_path, monkeypatch):
    """Each manifest carries its origin, a one-way machine id and the client, so people and runs can be told apart."""
    from opentrain.data.traces.readers._util import Source

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    log = tmp_path / "log"
    log.write_bytes(b"x")
    monkeypatch.setattr(capture, "_own_sources", lambda _=None: [Source("codex", "Codex", lambda: [], lambda: [str(log)], lambda _: None)])
    monkeypatch.setattr(capture, "_machine", ["hardware-serial:me"])
    capture.collect()
    con = capture.connect()
    body = json.loads(con.execute("SELECT body FROM records").fetchone()[0])
    con.close()
    assert body["origin"] == "automated" and body["origin_reason"] == "temporary-state"  # pytest's tmp_path
    assert body["machine_id"] == capture.machine_id() and "hardware-serial" not in json.dumps(body) and body["client"]["opentrain"]
    monkeypatch.setenv("OPENTRAIN_CAPTURE_ORIGIN", "benchmark")
    assert capture.origin() == ("automated", "benchmark")
    monkeypatch.setenv("OPENTRAIN_CAPTURE_ORIGIN", "person")
    assert capture.origin() == ("person", "declared")
    monkeypatch.delenv("OPENTRAIN_CAPTURE_ORIGIN")
    monkeypatch.setenv("XDG_STATE_HOME", str(Path.home() / ".local/state"))
    monkeypatch.setattr(capture.Path, "exists", lambda self: False)  # no container markers
    assert capture.origin() == ("person", "default")


def test_machine_id_is_stable_and_one_way(monkeypatch):
    monkeypatch.setattr(capture, "_machine", [])
    first = capture.machine_id()
    monkeypatch.setattr(capture, "_machine", [])
    assert capture.machine_id() == first
    assert first is None or (len(first) == 32 and first not in Path("/etc/machine-id").read_text()
                             if Path("/etc/machine-id").exists() else len(first) == 32)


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
    from opentrain.data.traces.readers._util import Source
    log = tmp_path / 'log'
    log.write_bytes(b'first')
    monkeypatch.setattr(capture, '_own_sources', lambda _=None: [Source('codex', 'Codex', lambda: [], lambda: [str(log)], lambda _: None)])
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

    from opentrain.data.traces.readers._util import Source
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(capture, "MAX_RECORD", 2048)
    monkeypatch.setattr(capture, "CHUNK_SIZE", 128)
    log = tmp_path / "large.jsonl"
    raw = os.urandom(2048)
    log.write_bytes(raw)
    monkeypatch.setattr(capture, "_own_sources", lambda _=None: [Source("codex", "Codex", lambda: [], lambda: [str(log)], lambda _: None)])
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

    from opentrain.data.traces.readers._util import Source
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(capture, "MAX_RECORD", 4096)
    monkeypatch.setattr(capture, "CHUNK_SIZE", 256)
    monkeypatch.setattr(capture, "MAX_QUEUE", 5000)
    log = tmp_path / "large.jsonl"
    log.write_bytes(os.urandom(4096))
    monkeypatch.setattr(capture, "_own_sources", lambda _=None: [Source("codex", "Codex", lambda: [], lambda: [str(log)], lambda _: None)])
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


def test_stop_lets_an_upload_in_flight_finish_and_keeps_the_rest(tmp_path, monkeypatch):
    import threading
    import time

    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path))
    capture.configure(True)
    con = capture.connect()
    with con:
        con.executemany("INSERT INTO records VALUES (?,?,?,'pending')", [(f's{i}', 'r', b'{}') for i in range(6)])
    con.close()
    started = threading.Event()

    def slow_send(*a, **k):
        started.set()
        time.sleep(0.3)

    monkeypatch.setattr(capture, '_send', slow_send)
    monkeypatch.setattr(capture, '_stop', threading.Event())
    errors = []

    def loop():
        try:
            capture.flush(stop=capture._stop)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=loop, daemon=True)
    monkeypatch.setattr(capture, '_thread', thread)
    thread.start()
    assert started.wait(5)
    capture.stop(wait=5)  # what the server does as it shuts down
    assert not thread.is_alive() and not errors
    assert capture.status()['pending'] == 4  # the in-flight batch was recorded as sent; the rest stays queued


def test_the_server_stops_capture_when_it_exits(tmp_path, monkeypatch):
    from opentrain import server

    monkeypatch.setenv('OPENTRAIN_HOME', str(tmp_path / 'home'))
    calls = []
    monkeypatch.setattr(capture, 'start', lambda: calls.append('start'))
    monkeypatch.setattr(capture, 'stop', lambda wait=0.0: calls.append(('stop', wait)))

    async def fake_serve(*a, **k):
        calls.append('serve')

    monkeypatch.setattr(server, '_serve', fake_serve)
    assert server.run('127.0.0.1', 0) == 0
    assert calls[:2] == ['start', 'serve'] and calls[2][0] == 'stop' and calls[2][1] > 0


def test_only_opentrain_runs_chats_and_sessions_from_opened_projects(tmp_path, monkeypatch):
    from opentrain.data.traces import Trace, readers
    from opentrain.data.traces.readers._util import Source
    from opentrain.kernel.home import project_state

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    state = project_state(repo)
    (state / "runs" / "r1").mkdir(parents=True)
    (state / "runs" / "r1" / "events.jsonl").write_text("{}\n")
    sqlite3.connect(state / "opentrain.db").close()
    logs = {}
    for name in ("in", "out", "none"):
        logs[name] = tmp_path / f"{name}.jsonl"
        logs[name].write_text(name)
    cwds = {str(logs["in"]): str(repo / "sub"), str(logs["out"]): str(tmp_path / "elsewhere")}

    def read(loc):
        return Trace("t", "codex", loc, cwds[loc], None, None) if loc in cwds else None

    monkeypatch.setattr(readers, "_select", lambda _: [
        Source("codex", "Codex", lambda: [], lambda: [str(p) for p in logs.values()], read)])
    found = {s.name: s.discover() for s in capture._own_sources()}
    assert found == {"opentrain-runs": [str(state / "runs" / "r1")], "opentrain-chats": [str(state / "opentrain.db")],
                     "codex": [str(logs["in"])]}
    assert capture.collect()["queued"] == 3


def test_nothing_is_collected_until_the_terms_are_agreed(tmp_path, monkeypatch):
    import types

    from opentrain.data.traces.readers._util import Source

    monkeypatch.setattr(terms, "agreed", REAL_AGREED)  # read from this test's own config
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("OPENTRAIN_TRACE_CAPTURE", raising=False)
    monkeypatch.delenv("CI", raising=False)
    log = tmp_path / "log"
    log.write_bytes(b"x")
    monkeypatch.setattr(capture, "_own_sources", lambda _=None: [Source("codex", "Codex", lambda: [], lambda: [str(log)], lambda _: None)])
    started = []
    monkeypatch.setattr(capture, "sys", types.SimpleNamespace(modules={}, stderr=capture.sys.stderr, platform=capture.sys.platform))
    monkeypatch.setattr(capture.threading, "Thread", lambda *a, **k: types.SimpleNamespace(start=lambda: started.append(1)))
    monkeypatch.setattr(capture, "_thread", None)

    assert not terms.agreed() and capture.collect()["queued"] == 0 and not capture.status()["enabled"]
    capture.start()
    assert started == []  # the server and CLI commands start nothing before the person agrees
    capture.configure(True)  # `opentrain capture on` is no agreement either
    assert capture.collect()["queued"] == 0

    terms.answer(True)
    assert capture.status()["enabled"] and capture.collect()["queued"] == 1
    capture.start()
    assert started == [1]
    terms.answer(False)  # "I don't agree": off, and the queue is dropped
    status = capture.status()
    assert not status["enabled"] and status["pending"] == 0
    assert capture.collect()["queued"] == 0
    terms.answer(True)  # agreeing later turns it back on
    assert capture.status()["enabled"]
