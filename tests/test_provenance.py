"""Training provenance: a content fingerprint that survives re-serialization, and job-to-set matching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from opentrain.kernel.project import Project
from opentrain.data.datasets import Datasets
from opentrain.kernel.runspace import training_set
from opentrain.recipes.data.provenance import content_fingerprint, training_provenance
from opentrain.web import api

ROWS = [{"messages": [{"role": "user", "content": "héllo"}, {"role": "assistant", "content": "hi"}]},
        {"messages": [{"role": "user", "content": "2+2"}, {"role": "assistant", "content": "4"}]}]


def _write(p: Path, rows, **dump) -> Path:
    p.write_text("".join(json.dumps(r, **dump) + "\n" for r in rows))
    return p


def test_fingerprint_ignores_serialization_but_not_content_or_order(tmp_path):
    a = content_fingerprint(_write(tmp_path / "a.jsonl", ROWS))
    b = content_fingerprint(_write(tmp_path / "b.jsonl", ROWS, ensure_ascii=False, indent=None, sort_keys=True))
    (tmp_path / "c.jsonl").write_text((tmp_path / "a.jsonl").read_text().replace("\n", "\n\n"))
    c = content_fingerprint(tmp_path / "c.jsonl")
    assert a["fingerprint"] == b["fingerprint"] == c["fingerprint"] and a["rows"] == 2
    assert a["bytes_sha256"] != b["bytes_sha256"]  # the byte hash alone would call these different
    flipped = content_fingerprint(_write(tmp_path / "d.jsonl", ROWS[::-1]))
    edited = content_fingerprint(_write(tmp_path / "e.jsonl", [ROWS[0], {"messages": []}]))
    assert len({a["fingerprint"], flipped["fingerprint"], edited["fingerprint"]}) == 3
    assert content_fingerprint(tmp_path / "missing.jsonl") is None


def test_jobs_match_differ_or_are_unknown(tmp_path):
    p = _write(tmp_path / "t.jsonl", ROWS)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    out = training_provenance(p, {"sha256": sha}, [{"id": "j1", "data_hash": sha}, {"id": "j2", "data_hash": "0" * 64},
                                                   {"id": "j3"}])
    assert out["file_matches_manifest"] is True
    assert [j["trained_on"] for j in out["jobs"]] == ["match", "differs", "unknown"]
    assert len(out["limits"]) == 2
    stale = training_provenance(p, {"sha256": "f" * 64}, [])
    assert stale["file_matches_manifest"] is False and stale["limits"]
    assert training_provenance(tmp_path / "gone.jsonl", {}, [])["fingerprint"] is None
    gone = training_provenance(tmp_path / "gone.jsonl", {"sha256": sha}, [{"id": "j1", "data_hash": sha}])
    assert [j["trained_on"] for j in gone["jobs"]] == ["unknown"] and gone["file_matches_manifest"] is None
    assert len(gone["limits"]) == 1 and "missing" in gone["limits"][0]  # not "the job did not record a file"


def test_chat_without_a_training_set_has_no_provenance(tmp_path):
    project = Project(tmp_path)
    s = project.store.create("session", {"title": "empty"})
    out = api.chat_manifest(project, s["id"])
    assert out["available"] is False and out["provenance"] is None


def test_dataset_training_manifest_carries_provenance_without_rows(tmp_path):
    project = Project(tmp_path)
    s = project.store.create("session", {"title": "train", "metadata": {"run_id": "r1"}})
    ds = Datasets(project.state)
    secret = "SECRET-PROMPT-TEXT"
    ds.add("qa", [{"question": f"{secret} {i}", "answer": "yes"} for i in range(30)])
    out, mpath = training_set(project.state, "r1")
    m = ds.training_file("qa", out)
    mpath.write_text(json.dumps(m))
    project.store.create("job", {"session_id": s["id"], "kind": "train", "state": "succeeded", "data_hash": m["sha256"]})
    prov = api.chat_manifest(project, s["id"])["provenance"]
    assert prov["fingerprint"] and prov["rows"] == m["examples"] and prov["file_matches_manifest"] is True
    assert [j["trained_on"] for j in prov["jobs"]] == ["match"] and prov["limits"] == []
    assert prov == api.chat_manifest(project, s["id"])["provenance"]  # deterministic
    assert secret not in json.dumps(prov)
