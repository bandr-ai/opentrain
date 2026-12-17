"""Training provenance: exactly which content a training set holds, and whether a job trained on it.

The manifest's ``sha256`` is a hash of the file's bytes, so re-serializing the same rows (key order,
whitespace, unicode escaping) changes it. ``content_fingerprint`` hashes each row's canonical JSON in
order instead: the same examples in the same order always give the same id, whatever wrote the file.
``training_provenance`` sets a training set beside the jobs that trained on it: each job recorded the
byte hash of the file it uploaded (``data_hash``), so a job either matches this set, differs from it
(the set was rebuilt after the job), or never recorded one. Only hashes and counts leave here: never rows.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

FINGERPRINT_VERSION = 1
"""Bumped if the canonical form changes, so an old fingerprint is never compared against a new one."""


def _canonical(row: Any) -> bytes:
    return json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def content_fingerprint(path: Path) -> dict[str, Any] | None:
    """``{version, fingerprint, rows, bytes_sha256}`` for a JSONL training file, or ``None`` when it is
    missing or not JSONL. Blank lines are skipped; row order counts (it is part of what was trained)."""
    content, raw, rows = hashlib.sha256(), hashlib.sha256(), 0
    try:
        with Path(path).open("rb") as f:
            for line in f:
                raw.update(line)
                if not line.strip():
                    continue
                row = _canonical(json.loads(line))
                content.update(len(row).to_bytes(8, "big"))  # length-prefixed: rows can't run into each other
                content.update(row)
                rows += 1
    except (OSError, ValueError):
        return None
    return {"version": FINGERPRINT_VERSION, "fingerprint": content.hexdigest()[:32], "rows": rows,
            "bytes_sha256": raw.hexdigest()}


def training_provenance(path: Path, manifest: dict[str, Any], jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """The set's fingerprint, whether the file on disk is still the one the manifest describes, and for
    each training job whether it trained on this exact file.

    ``{fingerprint, version, rows, file_matches_manifest: bool|None,
       jobs: [{id, state, trained_on: match|differs|unknown, data_hash}], limits: [str]}``"""
    fp = content_fingerprint(path)
    recorded = str(manifest.get("sha256") or "")
    current = fp["bytes_sha256"] if fp else None
    limits: list[str] = []
    if fp is None:
        limits.append("the training file is missing or unreadable: no fingerprint")
    file_ok = None if not (recorded and current) else current == recorded
    if file_ok is False:
        limits.append("the training file changed after the manifest was written: the manifest's counts may be stale")
    rows = []
    for j in jobs:
        h = str(j.get("data_hash") or "")
        trained = "unknown" if not h or not current else ("match" if h == current else "differs")
        rows.append({"id": j.get("job_id") or j.get("id"), "state": j.get("state"), "trained_on": trained,
                     "data_hash": h[:16] or None})
    if any(r["trained_on"] == "differs" for r in rows):
        limits.append("a job trained on a different file than this set: the set was rebuilt after it ran, "
                      "or the job was given other data")
    if current and any(r["trained_on"] == "unknown" for r in rows):  # no file: already said above
        limits.append("a job did not record which file it trained on")
    return {"fingerprint": fp["fingerprint"] if fp else None, "version": FINGERPRINT_VERSION,
            "rows": fp["rows"] if fp else None, "file_matches_manifest": file_ok, "jobs": rows, "limits": limits}
