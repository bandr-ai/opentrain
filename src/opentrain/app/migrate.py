"""Moving old in-repo ``.opentrain/`` folders into the OpenTrain home (docs/STORAGE.md).

The event log is merged, not replaced: objects are copied by id (one already there wins) and events
are appended re-chained behind a ``store.merged`` event naming the source and its own last hash, so
``verify`` holds and the original history stays checkable. Files are moved; nothing is deleted.
Config people commit (agents, skills, commands, opentrain.json) stays in the repository.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentrain.kernel.home import CONFIG_ITEMS, project_root, project_state

MARKER = "MIGRATED"
SKIP = CONFIG_ITEMS | {MARKER, "tmp", "owner.lock", "server.lock", ".tasks.lock", "project.json"}
DB_FILES = ("opentrain.db", "opentrain.db-wal", "opentrain.db-shm")


@dataclass
class Report:
    source: Path
    target: Path
    moved: list[str] = field(default_factory=list)
    kept_both: list[str] = field(default_factory=list)
    appended: list[str] = field(default_factory=list)
    duplicates: int = 0
    objects: int = 0
    events: int = 0

    def lines(self) -> list[str]:
        out = [f"{self.source}  ->  {self.target}",
               f"  chats and records: {self.objects} objects, {self.events} events merged",
               f"  moved: {len(self.moved)} item(s)" + (f" ({', '.join(self.moved[:8])}"
                                                         f"{', ...' if len(self.moved) > 8 else ''})" if self.moved else "")]
        if self.appended:
            out.append(f"  indexes extended: {', '.join(self.appended)}")
        if self.kept_both:
            out.append(f"  kept both copies ({len(self.kept_both)}): " + ", ".join(self.kept_both[:8]))
        if self.duplicates:
            out.append(f"  {self.duplicates} identical file(s) were already there and stay in the old folder")
        return out


def legacy(folder: str | Path) -> Path:
    f = Path(folder).expanduser().resolve()
    return f if f.name == ".opentrain" else f / ".opentrain"


def pending(old: Path) -> bool:
    """Whether ``old`` is an in-repo state folder with data still to move."""
    if not old.is_dir() or (old / MARKER).exists():
        return False
    return any(_data_item(p) for p in old.iterdir())


def _data_item(p: Path) -> bool:
    return p.name not in SKIP and not p.name.endswith(".migrated") and p.name not in DB_FILES[1:]


def repo_folders(directory: str | Path) -> list[Path]:
    """The repository's main checkout and every worktree of it (or just ``directory`` outside git)."""
    root = project_root(directory)
    out = [root]
    try:
        p = subprocess.run(["git", "worktree", "list", "--porcelain"], cwd=root, capture_output=True, text=True,
                           timeout=10)
        for line in p.stdout.splitlines() if p.returncode == 0 else []:
            if line.startswith("worktree "):
                w = Path(line[len("worktree "):]).resolve()
                if w not in out:
                    out.append(w)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return out


# ---------------------------------------------------------------------- the database


def _checkpoint(db: Path) -> None:
    con = sqlite3.connect(db)
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        con.close()


def _empty(db: Path) -> bool:
    if not db.exists():
        return True
    con = sqlite3.connect(db)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        return not any(con.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone() for t in ("event", "object") if t in tables)
    finally:
        con.close()


def merge_db(src: Path, dst: Path) -> tuple[int, int]:
    """Merge the event log ``src`` into ``dst``; (objects added, events added)."""
    from opentrain.kernel import ids
    from opentrain.kernel.store import GENESIS, SCHEMA, _canon, _chain

    _checkpoint(src)
    if _empty(dst):
        for name in DB_FILES:
            (dst.parent / name).unlink(missing_ok=True)
        s, d = sqlite3.connect(src), sqlite3.connect(dst)
        try:
            s.backup(d)  # a consistent copy, the hash chain as it was
            n_obj = d.execute("SELECT count(*) FROM object").fetchone()[0]
            n_ev = d.execute("SELECT count(*) FROM event").fetchone()[0]
        finally:
            s.close()
            d.close()
        return n_obj, n_ev
    con = sqlite3.connect(dst, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA busy_timeout=5000")
        con.executescript(SCHEMA)
        con.execute("ATTACH DATABASE ? AS src", (str(src),))
        con.execute("BEGIN IMMEDIATE")
        try:
            before = con.execute("SELECT count(*) FROM object").fetchone()[0]
            con.execute("INSERT OR IGNORE INTO object SELECT * FROM src.object")
            n_obj = con.execute("SELECT count(*) FROM object").fetchone()[0] - before
            last = con.execute("SELECT hash FROM event ORDER BY seq DESC LIMIT 1").fetchone()
            prev = last["hash"] if last else GENESIS
            src_last = con.execute("SELECT hash FROM src.event ORDER BY seq DESC LIMIT 1").fetchone()
            rows = con.execute("SELECT * FROM src.event WHERE id NOT IN (SELECT id FROM main.event) "
                               "ORDER BY seq").fetchall()
            marker = {"id": ids.new("event"), "type": "store.merged", "aggregate": None, "time": time.time(),
                      "data": {"source": str(src.parent), "source_last_hash": src_last["hash"] if src_last else GENESIS,
                               "events": len(rows)}}
            for body in [marker, *({"id": r["id"], "type": r["type"], "aggregate": r["aggregate"], "time": r["time"],
                                    "data": json.loads(r["data"])} for r in rows)]:
                h = _chain(prev, body)
                con.execute("INSERT INTO event (id, type, aggregate, time, data, prev, hash) VALUES (?,?,?,?,?,?,?)",
                            (body["id"], body["type"], body["aggregate"], body["time"], _canon(body["data"]), prev, h))
                prev = h
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        return n_obj, len(rows)
    finally:
        con.close()


# ---------------------------------------------------------------------- files


def _same(a: Path, b: Path) -> bool:
    if a.stat().st_size != b.stat().st_size:
        return False
    with a.open("rb") as fa, b.open("rb") as fb:
        while True:
            x, y = fa.read(1 << 20), fb.read(1 << 20)
            if x != y:
                return False
            if not x:
                return True


def _free(p: Path, tag: str) -> Path:
    cand = p.with_name(f"{p.name}.from-{tag}")
    n = 2
    while cand.exists():
        cand, n = p.with_name(f"{p.name}.from-{tag}-{n}"), n + 1
    return cand


def _move(src: Path, dst: Path, tag: str, rep: Report, rel: str) -> None:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        rep.moved.append(rel)
    elif src.is_dir() and dst.is_dir():
        for child in sorted(src.iterdir()):
            _move(child, dst / child.name, tag, rep, f"{rel}/{child.name}")
        try:
            src.rmdir()  # empty once everything moved; a duplicate left behind keeps it
        except OSError:
            pass
    elif src.is_file() and dst.is_file() and _same(src, dst):
        rep.duplicates += 1
    elif src.is_file() and dst.is_file() and src.suffix == ".jsonl":
        have = set(dst.read_text().splitlines())
        new = [ln for ln in src.read_text().splitlines() if ln.strip() and ln not in have]
        if new:
            text = dst.read_text()
            with dst.open("a") as f:
                f.write(("" if not text or text.endswith("\n") else "\n") + "\n".join(new) + "\n")
            rep.appended.append(rel)
        rep.duplicates += 1  # the source copy stays where it was, now redundant
    else:
        shutil.move(str(src), str(_free(dst, tag)))
        rep.kept_both.append(rel)


# ---------------------------------------------------------------------- one folder


def plan(old: Path, target: Path, planned: set[str] | None = None) -> list[str]:
    """What moving ``old`` into ``target`` would do, without doing it. ``planned`` holds the names an
    earlier folder in the same run would already have put there (and gains this folder's)."""
    planned = planned if planned is not None else set()
    out = []
    for p in sorted(old.iterdir()):
        if not _data_item(p):
            continue
        there = (target / p.name).exists() or p.name in planned
        planned.add(p.name)
        if p.name == "opentrain.db":
            out.append(f"opentrain.db: merge into {target / 'opentrain.db'}")
        else:
            out.append(f"{p.name}{'/' if p.is_dir() else ''}: " + ("merge into existing" if there else "move"))
    return out


def move(old: Path, target: Path, tag: str | None = None) -> Report:
    """Move the data in the in-repo state folder ``old`` into the home state folder ``target``."""
    old, target = Path(old).resolve(), Path(target).resolve()
    if old == target:
        raise ValueError(f"{old} is already the project's state folder")
    target.mkdir(parents=True, exist_ok=True)
    tag = tag or old.parent.name
    rep = Report(old, target)
    if (old / "opentrain.db").exists():
        rep.objects, rep.events = merge_db(old / "opentrain.db", target / "opentrain.db")
        for name in DB_FILES:
            if (old / name).exists():
                (old / name).rename(old / f"{name}.migrated")
    for p in sorted(old.iterdir()):
        if _data_item(p):
            _move(p, target / p.name, tag, rep, p.name)
    if (target / "heldout").is_dir():
        os.chmod(target / "heldout", 0o700)
    (old / MARKER).write_text(json.dumps({"to": str(target), "at": datetime.now(UTC).isoformat(),
                                          "note": "OpenTrain keeps this project's data there now (docs/STORAGE.md). "
                                                  "What is left here is config, or copies already there."},
                                         indent=2) + "\n")
    return rep


def adopt(folder: str | Path, target: Path) -> list[Report]:
    """The server's first open of a project: move the old folder of ``folder`` and of its repository's
    main checkout, when they still hold data."""
    seen, out = set(), []
    for f in (Path(folder).resolve(), project_root(folder)):
        old = legacy(f)
        if old in seen or old.resolve() == Path(target).resolve():
            continue
        seen.add(old)
        if pending(old):
            out.append(move(old, target))
    return out


def run(folders: list[str], *, dry_run: bool = False, force: bool = False,
        say: Any = print) -> int:
    """``opentrain migrate``: the given folders, or this repository's checkout and worktrees."""
    from opentrain.server import service

    reg = service.read_registration()
    if reg and not dry_run and not force and service.probe(reg):
        say(f"An OpenTrain server is running (pid {reg.pid}, {reg.url}) and may be writing to these folders. "
            "Stop it first: opentrain stop   (or pass --force)")
        return 1
    targets = [Path(f) for f in folders] if folders else repo_folders(Path.cwd())
    found = 0
    planned: dict[Path, set[str]] = {}
    for f in targets:
        old = legacy(f)
        if not pending(old):
            continue
        found += 1
        target = project_state(old.parent)
        if dry_run:
            say(f"{old}  ->  {target}")
            for line in plan(old, target, planned.setdefault(target, set())):
                say(f"  {line}")
            continue
        for line in move(old, target).lines():
            say(line)
    if not found:
        say("Nothing to move: no .opentrain/ folder with data in " + ", ".join(str(t) for t in targets))
    elif dry_run:
        say("Dry run: nothing was moved. Run without --dry-run to move it.")
    return 0

