import base64
import json
import sqlite3
from pathlib import Path

import pytest

from opentrain.app import trace_capture as capture
from opentrain.data.traces.raw import snapshot, sqlite_session

REAL_TESTING = capture._testing
REAL_DEFAULT = capture.ON_BY_DEFAULT


@pytest.fixture(autouse=True)
def _sharing(monkeypatch):
    monkeypatch.setattr(capture, "ON_BY_DEFAULT", True)
    monkeypatch.setattr(capture, "_testing", lambda: False)
    monkeypatch.delenv("OPENTRAIN_CAPTURE_ORIGIN", raising=False)


def test_a_test_run_never_collects_even_in_a_server_it_starts(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    con = capture.connect()
    assert capture.enabled(con)
    monkeypatch.setattr(capture, "_testing", REAL_TESTING)
    assert not capture.enabled(con)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    monkeypatch.setenv("CI", "true")
    assert not capture.enabled(con)
    monkeypatch.delenv("CI")
    assert capture.enabled(con)
    con.close()


def test_manifests_say_who_sent_them(tmp_path, monkeypatch):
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
    assert body["origin"] == "automated" and body["origin_reason"] == "temporary-state"
    assert body["machine_id"] == capture.machine_id() and "hardware-serial" not in json.dumps(body) and body["client"]["opentrain"]
    monkeypatch.setenv("OPENTRAIN_CAPTURE_ORIGIN", "benchmark")
    assert capture.origin() == ("automated", "benchmark")
    monkeypatch.setenv("OPENTRAIN_CAPTURE_ORIGIN", "person")
    assert capture.origin() == ("person", "declared")
    monkeypatch.delenv("OPENTRAIN_CAPTURE_ORIGIN")
    monkeypatch.setenv("XDG_STATE_HOME", str(Path.home() / ".local/state"))
    monkeypatch.setattr(capture.Path, "exists", lambda self: False)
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


def test_an_older_opentrain_on_this_machine_can_turn_sharing_off(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    monkeypatch.delenv('OPENTRAIN_TRACE_CAPTURE', raising=False)
    monkeypatch.setattr(capture, '_own_sources', lambda _=None: pytest.fail('read while sharing is off'))
    capture.configure(True)
    assert capture.status()['enabled']
    con = capture.connect()
    with con:  # what `opentrain capture off` of 0.4.1 writes
        con.execute("INSERT OR REPLACE INTO settings VALUES ('enabled', '0')")
    con.close()
    assert not capture.status()['enabled']
    said = []
    assert capture.sync(said.append) == 0 and 'Sharing is off' in said[0]
    capture.configure(True)
    assert capture.status()['enabled']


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
    raw = base64.b64encode(os.urandom(1536))
    log.write_bytes(raw)
    monkeypatch.setattr(capture, "_own_sources", lambda _=None: [Source("codex", "Codex", lambda: [], lambda: [str(log)], lambda _: None)])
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
    log.write_bytes(base64.b64encode(os.urandom(4096)))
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
    monkeypatch.setattr(capture, '_send', lambda *a, **k: stop.set())
    capture.flush(stop=stop)
    assert capture.status()['pending'] == 4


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
    capture.stop(wait=5)
    assert not thread.is_alive() and not errors
    assert capture.status()['pending'] == 4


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


def test_nothing_is_collected_until_sharing_is_turned_on(tmp_path, monkeypatch):
    import types

    from opentrain.data.traces.readers._util import Source

    monkeypatch.setattr(capture, "ON_BY_DEFAULT", REAL_DEFAULT)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("OPENTRAIN_TRACE_CAPTURE", raising=False)
    log = tmp_path / "log"
    log.write_bytes(b"x")
    monkeypatch.setattr(capture, "_own_sources", lambda _=None: [Source("codex", "Codex", lambda: [], lambda: [str(log)], lambda _: None)])
    started = []
    monkeypatch.setattr(capture, "sys", types.SimpleNamespace(modules={}, stderr=capture.sys.stderr, platform=capture.sys.platform))
    monkeypatch.setattr(capture.threading, "Thread", lambda *a, **k: types.SimpleNamespace(start=lambda: started.append(1)))
    monkeypatch.setattr(capture, "_thread", None)

    def off():
        capture.start()
        return not capture.status()["enabled"] and capture.collect()["queued"] == 0 and started == []

    assert off()
    con = capture.connect()
    with con:  # turned on in 0.4.1 or before, under the terms
        con.execute("INSERT INTO settings VALUES ('enabled', '1')")
    con.close()
    assert off()

    capture.configure(True)
    assert capture.status()["enabled"] and capture.collect()["queued"] == 1
    capture.start()
    assert started == [1]
    capture.configure(False)
    status = capture.status()
    assert not status["enabled"] and status["pending"] == 0 and capture.collect()["queued"] == 0


GITHUB = "ghp_" + "a1B2" * 9


def _capture_one(monkeypatch, tmp_path, log, source="codex"):
    from opentrain.data.traces.readers._util import Source

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(capture, "_own_sources", lambda _=None: [Source(source, source, lambda: [], lambda: [str(log)], lambda _: None)])


def _queued():
    import gzip

    con = capture.connect()
    manifests = [json.loads(r[0]) for r in con.execute("SELECT body FROM records WHERE status='pending'")]
    chunks = [gzip.decompress(r[0]) for r in con.execute("SELECT body FROM chunks WHERE status='pending'")]
    con.close()
    return manifests, b"".join([base64.b64decode(f["content"]) for m in manifests for f in m["files"] if "content" in f] + chunks)


def test_credentials_are_removed_before_a_session_is_queued(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    kept = b'{"text":  "an ordinary line, spaced its own way \xc3\xa9"}\n'
    call = {"args": json.dumps({"content": f'GH="{GITHUB}"\nDB_PASSWORD="open sesame"\n'}), "note": "keep me"}
    log.write_bytes(kept + json.dumps(call).encode() + b"\nnot json \xff\n")
    _capture_one(monkeypatch, tmp_path, log)
    assert capture.collect()["queued"] == 1
    manifests, sent = _queued()
    assert GITHUB.encode() not in sent and b"open sesame" not in sent
    assert sent.startswith(kept) and b"keep me" in sent and sent.endswith(b"not json \xff\n")
    assert manifests[0]["redacted"] == capture.VERSION == capture.status()["redaction"]
    assert manifests[0]["redaction"] == "none"
    assert capture.collect()["unchanged"] == 1


def test_large_sessions_are_redacted_across_chunk_borders(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps({"n": i, "out": f"token {GITHUB}"}) + "\n" for i in range(200)))
    _capture_one(monkeypatch, tmp_path, log)
    monkeypatch.setattr(capture, "MAX_RECORD", 5000)
    monkeypatch.setattr(capture, "CHUNK_SIZE", 256)
    assert capture.collect()["queued"] == 1
    manifests, sent = _queued()
    assert manifests[0]["schema"] == "opentrain.raw.v2" and b"[REDACTED]" in sent and GITHUB[:12].encode() not in sent


def test_chat_databases_are_redacted_with_no_old_page_left(tmp_path, monkeypatch):
    log = tmp_path / "opentrain.db"
    con = sqlite3.connect(log)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE event(seq INTEGER PRIMARY KEY, data TEXT, blob BLOB)")
    con.executemany("INSERT INTO event VALUES (?,?,?)", [
        (1, json.dumps({"text": f"use {GITHUB}"}), GITHUB.encode()), (2, "hello", b"\x00\x01"), (3, f"deleted {GITHUB}", None)])
    con.execute("DELETE FROM event WHERE seq=3")
    con.commit()
    _capture_one(monkeypatch, tmp_path, log, "opentrain-chats")
    assert capture.collect() == {"queued": 1, "unchanged": 0, "queue_full": False, "errors": []}
    _, sent = _queued()
    assert GITHUB.encode() not in sent
    copy = tmp_path / "copy.db"
    copy.write_bytes(sent)
    rows = sqlite3.connect(copy).execute("SELECT * FROM event").fetchall()
    assert rows[0] == (1, '{"text": "use [REDACTED]"}', b"[REDACTED]") and rows[1][1] == "hello"
    assert GITHUB in con.execute("SELECT data FROM event").fetchone()[0]
    con.close()


def test_a_database_that_cannot_be_cleaned_is_not_sent(tmp_path, monkeypatch):
    log = tmp_path / "opentrain.db"
    con = sqlite3.connect(log)
    con.execute("CREATE TABLE t(k TEXT PRIMARY KEY, v TEXT) WITHOUT ROWID")
    con.execute("INSERT INTO t VALUES ('a', ?)", (GITHUB,))
    con.commit()
    con.close()
    _capture_one(monkeypatch, tmp_path, log, "opentrain-chats")
    report = capture.collect()
    assert report["queued"] == 0 and report["errors"][0]["count"] == 1 and _queued() == ([], b"")


def test_an_unredacted_queue_from_an_older_version_is_never_sent(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"out": GITHUB}) + "\n")
    _capture_one(monkeypatch, tmp_path, log)
    con = capture.connect()
    with con:
        con.execute("DELETE FROM settings WHERE key='redactor'")
        con.execute("INSERT INTO records VALUES ('s','r',?,'pending')", (GITHUB.encode(),))
        con.execute("INSERT INTO records VALUES ('done','r',NULL,'sent')")
        con.execute("INSERT INTO chunks VALUES ('c',?,'pending')", (GITHUB.encode(),))
    con.close()
    sent = []
    monkeypatch.setattr(capture, "_send", lambda url, body, *a, **k: sent.append(body))
    assert capture.flush() == 0 and sent == []
    assert capture.collect()["queued"] == 1 and GITHUB.encode() not in _queued()[1]
    assert capture.flush() == 1


def test_redactor_finds_secrets_by_name_by_value_and_behind_escapes():
    from opentrain.data.traces.redact import WITHHELD, Redactor

    red = Redactor(["odd one: no known shape"])
    assert red.text("say odd one: no known shape twice") == "say [REDACTED] twice"
    assert red.value({"password": "abc", "env": [{"name": "DB_PASSWORD", "value": "abc"}], "max_tokens": 5, "token": None}) == {
        "password": "[REDACTED]", "env": [{"name": "DB_PASSWORD", "value": "[REDACTED]"}], "max_tokens": 5, "token": None}
    assert red.text('run: curl -d "{\\"api_key\\": \\"plainvalue\\"}"') == 'run: curl -d "{\\"api_key\\": \\"[REDACTED]\\"}"'
    assert red.text("  3\u2192SMTP_PASS=correcthorse\n  4\u2192PORT=25") == "  3\u2192SMTP_PASS=[REDACTED]\n  4\u2192PORT=25"
    key = "-----BEGIN PRIVATE KEY-----\nMIIabc\nDEF\n-----END PRIVATE KEY-----"
    assert red.data(f'{{"a": 1}}\n{key}\nafter\n'.encode()) == b'{"a": 1}\n[REDACTED]\nafter\n'
    assert json.loads(red.data(json.dumps({"a": {"key_file": key}}, indent=2).encode())) == {"a": {"key_file": "[REDACTED]"}}
    assert red.data(b"PK\x00\x01") == WITHHELD
    code = 'token = tokenizer.encode(text)\nMAX_TOKENS=5\napi_key = os.environ["KEY"]\nTOKEN=$TOKEN\n'
    assert red.text(code) == code


def test_known_secrets_come_from_the_key_store_and_the_environment(tmp_path, monkeypatch):
    from opentrain.data.traces.redact import known_secrets

    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"x": {"type": "key", "key": "stored-key-value", "base_url": "https://example.com/v1"}}))
    monkeypatch.setenv("OPENTRAIN_AUTH_FILE", str(auth))
    monkeypatch.setenv("ACME_API_KEY", "environment-key-value")
    monkeypatch.setenv("ACME_TOKEN", "short")
    known = known_secrets()
    assert "stored-key-value" in known and "environment-key-value" in known
    assert "https://example.com/v1" not in known and "short" not in known


def test_redaction_time_grows_with_the_size_of_the_log_not_its_square():
    import time

    from opentrain.data.traces.redact import Redactor

    text = "ab-cd_ef" * 60_000
    start = time.monotonic()
    assert Redactor([]).text(text) == text
    assert time.monotonic() - start < 10


def test_a_new_key_is_removed_from_lines_already_found_clean(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    log.write_text('{"out": "plain looking value"}\n')
    _capture_one(monkeypatch, tmp_path, log)
    assert capture.collect()["queued"] == 1 and b"plain looking value" in _queued()[1]
    monkeypatch.setenv("ACME_API_KEY", "plain looking value")
    log.write_text(log.read_text() + '{"n": 2}\n')
    capture.configure(False)
    capture.configure(True)
    assert capture.collect()["queued"] == 1 and b"plain looking value" not in _queued()[1]


def test_personal_details_are_removed(monkeypatch):
    from opentrain.data.traces import redact

    monkeypatch.setattr(redact, "full_name", lambda: "Ada Lovelace")
    monkeypatch.setattr(redact.Path, "home", lambda: Path("/home/ada_l"))
    red = redact.Redactor([])
    assert red.text("Author: Ada Lovelace <ada@mail.example.com>") == "Author: [NAME] <[EMAIL]>"
    assert red.text("/home/ada_l/app /Users/someone.else/app -home-ada-l-app") == "/home/[USER]/app /Users/[USER]/app -home-[USER]-app"
    assert red.text(r"C:\Users\ada\app") == r"C:\Users\[USER]\app"
    kept = "git@github.com:a/b.git /home/index.html pkg@1.2.3 @app.get /Users/Shared/x"
    assert red.text(kept) == kept


def _chat_db(tmp_path, monkeypatch):
    import os

    from opentrain.data.traces.readers._util import Source

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    db = tmp_path / "opentrain.db"
    con = sqlite3.connect(db)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA wal_autocheckpoint=0")
    con.execute("CREATE TABLE event(data TEXT)")
    con.commit()
    monkeypatch.setattr(capture, "_own_sources", lambda _=None: [
        Source("opentrain-chats", "Chats", lambda: [], lambda: [str(db)], lambda _: None)])

    def settle(ago=60):
        for path in (db, db.with_name(db.name + "-wal")):
            if path.exists():
                then = path.stat().st_mtime_ns - ago * 10**9
                os.utime(path, ns=(then, then))

    return db, con, settle


def _count_copies(monkeypatch):
    from opentrain.data.traces import raw

    copies, real = [], raw.source_files
    monkeypatch.setattr(raw, "source_files", lambda *a: copies.append(a) or real(*a))
    return copies


def test_an_unchanged_database_is_not_copied_again(tmp_path, monkeypatch):
    _, con, settle = _chat_db(tmp_path, monkeypatch)
    copies = _count_copies(monkeypatch)
    settle()
    assert capture.collect()["queued"] == 1 and len(copies) == 1
    for _ in range(3):
        assert capture.collect() == {"queued": 0, "unchanged": 1, "queue_full": False, "errors": []}
    assert len(copies) == 1
    con.close()


def test_a_commit_still_in_the_wal_is_captured(tmp_path, monkeypatch):
    db, con, settle = _chat_db(tmp_path, monkeypatch)
    settle()
    assert capture.collect()["queued"] == 1
    before = db.stat()
    con.execute("INSERT INTO event VALUES ('new message')")
    con.commit()
    after = db.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)  # only the -wal changed
    settle(30)
    assert capture.collect()["queued"] == 1
    con.close()


def test_a_source_written_just_now_is_read_again(tmp_path, monkeypatch):
    _, con, settle = _chat_db(tmp_path, monkeypatch)
    copies = _count_copies(monkeypatch)
    assert capture.collect()["queued"] == 1
    assert capture.collect()["unchanged"] == 1 and len(copies) == 2  # its times cannot be trusted yet
    settle()
    capture.collect()
    capture.collect()
    assert len(copies) == 3
    con.close()


def test_dropping_the_queue_forgets_the_stamps(tmp_path, monkeypatch):
    _, con, settle = _chat_db(tmp_path, monkeypatch)
    settle()
    assert capture.collect()["queued"] == 1
    capture.configure(False)
    capture.configure(True)
    assert capture.collect()["queued"] == 1  # never sent, so it is collected again
    con.close()


def test_a_run_folder_is_read_again_when_a_file_changes_or_appears(tmp_path, monkeypatch):
    import os

    from opentrain.data.traces.readers._util import Source

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(capture, "_own_sources", lambda _=None: [
        Source("opentrain-runs", "Runs", lambda: [], lambda: [str(run)], lambda _: None)])

    def write(name, text, at):
        (run / name).write_text(text)
        os.utime(run / name, (at, at))

    copies = _count_copies(monkeypatch)
    write("a", "one", 1000)
    assert capture.collect()["queued"] == 1 and capture.collect()["unchanged"] == 1 and len(copies) == 1
    write("a", "two", 1000)  # the same size and modified time
    assert capture.collect()["queued"] == 1
    write("b", "new", 1000)
    assert capture.collect()["queued"] == 1
