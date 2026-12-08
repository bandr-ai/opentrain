"""A project's store opened read-only, for tools that study a project without ever changing it."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class ReadOnlyStore:
    """The project's object table, opened read-only (no schema writes, no WAL switch, no events)."""

    def __init__(self, db: Path):
        self._db = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        self._db.row_factory = sqlite3.Row

    @staticmethod
    def db_of(directory: Path) -> Path:
        """The event log of the project in ``directory``: in the OpenTrain home, or in an old in-repo
        ``.opentrain/`` not moved yet."""
        from opentrain.kernel.home import project_state

        home = project_state(directory, create=False) / "opentrain.db"
        return home if home.is_file() else Path(directory) / ".opentrain" / "opentrain.db"

    @classmethod
    def of(cls, directory: Path) -> ReadOnlyStore:
        """The store of the project in ``directory``."""
        return cls(cls.db_of(directory))

    def find(self, kind: str, session_id: str | None = None) -> list[dict[str, Any]]:
        sql, args = "SELECT data FROM object WHERE kind=?", [kind]
        if session_id is not None:
            sql += " AND session_id=?"
            args.append(session_id)
        rows = self._db.execute(sql + " ORDER BY created, id", args).fetchall()
        return [json.loads(r["data"]) for r in rows]

    def close(self) -> None:
        self._db.close()
