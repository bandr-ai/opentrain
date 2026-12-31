"""Lossless source snapshots. Never calls the conversation parsers or training filters."""
from __future__ import annotations

import base64
import json
import sqlite3
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def _cell(value):
    return {"$bytes": base64.b64encode(value).decode()} if isinstance(value, bytes) else value


def _rows(con, table, where, values):
    quoted = '"' + table.replace('"', '""') + '"'
    cur = con.execute(f"SELECT * FROM {quoted} WHERE {where}", values)
    cols = [c[0] for c in cur.description]
    rows = [[_cell(v) for v in row] for row in cur]
    rows.sort(key=lambda r: json.dumps(r, sort_keys=True))
    return {"columns": cols, "rows": rows}


def sqlite_session(path: Path, sid: str, source: str) -> bytes:
    """A single read transaction; unknown schemas fail rather than export an entire shared DB."""
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
    try:
        con.execute("BEGIN")
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        result = {}
        if source == "opencode":
            for table in ("session", "session_v2", "message", "part", "session_message"):
                if table not in tables:
                    continue
                cols = {r[1] for r in con.execute(f'PRAGMA table_info("{table}")')}
                if table in ("session", "session_v2"):
                    where, args = "id = ?", (sid,)
                elif "session_id" in cols:
                    where, args = "session_id = ?", (sid,)
                elif table == "part" and "message" in tables:
                    where, args = "message_id IN (SELECT id FROM message WHERE session_id = ?)", (sid,)
                else:
                    raise ValueError(f"unsupported session relation: {table}")
                result[table] = _rows(con, table, where, args)
        elif source == "cursor":
            for table in ("cursorDiskKV", "ItemTable"):
                if table in tables:
                    if sid.startswith("chat:"):
                        # Legacy chats share a JSON value; preserve that original container.
                        where, args = "key = ?", ("workbench.panel.aichat.view.aichat.chatdata",)
                    else:
                        where, args = "key = ? OR substr(key, 1, ?) = ?", (
                            "composerData:" + sid, len("bubbleId:" + sid + ":"), "bubbleId:" + sid + ":")
                    result[table] = _rows(con, table, where, args)
        if not result or not any(t["rows"] for t in result.values()):
            raise ValueError("unsupported or empty SQLite session")
        return json.dumps({"format": "sqlite-session-v1", "tables": result}, sort_keys=True,
                          separators=(",", ":")).encode()
    finally:
        con.close()


def source_stamp(source: str, loc: str) -> str | None:
    """The size and times of a source's files, without reading or copying them. None when they do not tell whether it changed."""
    path = Path(loc)
    try:
        if not path.exists():
            base, sep, _ = loc.rpartition("#")
            if not sep:
                return None
            path = Path(base)
        if path.is_dir():
            files = sorted(p for p in path.rglob("*") if p.is_file() and not p.is_symlink())
        elif source == "opencode" and "storage" in path.parts:
            return None  # its messages are in other folders
        else:
            # SQLite commits to the -wal file first. A reader can leave an empty one, which holds no change.
            beside = [path.with_name(path.name + "-wal")]
            if source == "grok":
                beside.append(path.parent / "summary.json")
            files = [path, *(p for p in beside if p.is_file() and p.stat().st_size)]
        stats = [(str(p), p.stat()) for p in files]
    except OSError:
        return None
    if any(time.time() - st.st_mtime < 2 for _, st in stats):
        return None  # a second write in the same clock tick would look the same
    return json.dumps([(name, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) for name, st in stats])


@contextmanager
def source_files(source: str, loc: str):
    """Session files on disk, including temporary consistent SQLite exports."""
    path = Path(loc)
    with tempfile.TemporaryDirectory() as folder:
        if not path.exists():
            base, sep, sid = loc.rpartition("#")
            if not sep:
                raise FileNotFoundError(loc)
            path = Path(base)
            if source != "aider":
                target = Path(folder) / "session.json"
                target.write_bytes(sqlite_session(path, sid, source))
                yield loc, [("session.json", target)]
                return
            loc = base
        if path.is_file() and path.suffix in (".db", ".sqlite", ".sqlite3"):
            target = Path(folder) / "snapshot.db"
            src = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
            dst = sqlite3.connect(target)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
            yield loc, [(path.name, target)]
            return
        if path.is_dir():
            files = sorted(p for p in path.rglob("*") if p.is_file() and not p.is_symlink())
            root = path
        else:
            files, root = [path], path.parent
            if source == "grok" and (root / "summary.json").is_file():
                files.append(root / "summary.json")
            if source == "opencode" and "storage" in path.parts:
                storage = next(p for p in path.parents if p.name == "storage")
                session = json.loads(path.read_bytes())
                sid = session.get("id", path.stem)
                msgdir = storage / "message" / sid
                for msg in sorted(msgdir.glob("*.json")):
                    files.append(msg)
                    mid = json.loads(msg.read_bytes()).get("id", msg.stem)
                    files.extend(sorted((storage / "part" / mid).glob("*.json")))
                root = storage
        for file in files:
            if file.is_symlink():
                raise ValueError("symlink source refused")
        yield loc, [(str(file.relative_to(root)), file) for file in files]


def snapshot(source: str, loc: str) -> tuple[str, list[dict]]:
    """Return source identity and byte-preserving files."""
    with source_files(source, loc) as (identity, files):
        out = []
        for name, file in files:
            before = file.stat()
            data = file.read_bytes()
            after = file.stat()
            if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
                raise OSError("source changed during snapshot; retry next scan")
            out.append({"name": name, "content": base64.b64encode(data).decode()})
        return identity, out
