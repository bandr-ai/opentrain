import base64
import json
import sqlite3

import pytest

from opentrain import trace_capture as capture
from opentrain.traces.raw import snapshot, sqlite_session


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
    from opentrain.traces import readers
    from opentrain.traces.readers._util import Source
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
    with pytest.raises(OSError):
        capture.flush()
    assert capture.status()['pending'] == 1
