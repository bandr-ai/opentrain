"""A job OpenTrain runs for the agent's own script: its outputs, its predictions file and its lineage.

``job_command`` runs any command as a job. Given a GPU, an image or packages, it runs the command (the entry
point) on Modal instead: OpenTrain writes the Modal app (``modal_app``), so the agent writes only the script that
trains or predicts, whatever kind of model it is. Either way the job has:

- an output folder (``OT_OUT`` in the script's environment). On Modal it is ``/vol/jobs/<key>`` on the
  ``opentrain`` volume, and its small files (``predictions.jsonl``, metrics, logs) are copied back to the local
  folder ``<state>/outputs/<key>`` when the job ends; weights stay on the volume;
- an optional ``predictions.jsonl`` there: one JSON object a line, ``{"id": ..., "answer": ...}``, one per
  input item. It is checked for that shape (never scored here) and its path is kept on the job
  (``job["predictions"]``) for OpenTrain's scoring to read;
- its lineage (``job["lineage"]``): the inputs it read (paths with their hashes, or dataset ids), its code (the
  command's fingerprint, the git commit), the parent checkpoint, the image, where its output checkpoint is,
  and the evals that scored it (``add_eval``).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from pathlib import Path
from typing import Any

PREDICTIONS = "predictions.jsonl"
"""The predictions file a job may write in its output folder: one ``{"id", "answer"}`` object a line."""
VOLUME = "opentrain"  # recipes/backends/opentrain_modal.py: the volume OpenTrain's Modal jobs write to
HF_CACHE = "opentrain-hf-cache"
REMOTE_ROOT = "/vol/jobs"
SMALL = 50 << 20
"""Largest output file copied back from Modal (weights are not: they stay on the volume)."""
SMALL_TOTAL = 200 << 20
SMALL_SUFFIXES = (".jsonl", ".json", ".txt", ".csv", ".tsv", ".log", ".md", ".yaml", ".yml")
HASH_MAX = 200 << 20
"""Files larger than this are identified by size and modification time, not by a hash."""
IGNORE = [".git", "**/__pycache__", ".venv", "**/.venv", "node_modules", ".opentrain", "**/.opentrain", "**/.DS_Store"]


def new_key() -> str:
    return uuid.uuid4().hex[:10]


def out_dir(project: Any, key: str) -> Path:
    """The job's local output folder (not sealed: the agent reads it)."""
    p = Path(project.state) / "outputs" / key
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------------------------------- lineage


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def identify(path: Path) -> dict[str, Any]:
    """What an input is, so a later run can tell whether it read the same data: a file's hash (size and time
    for a very large one), a folder's file count, size and a hash of its listing."""
    st = path.stat()
    if path.is_file():
        if st.st_size <= HASH_MAX:
            return {"path": str(path), "bytes": st.st_size, "sha256": _sha(path)}
        return {"path": str(path), "bytes": st.st_size, "mtime": round(st.st_mtime)}
    h, n, size = hashlib.sha256(), 0, 0
    for p in sorted(path.rglob("*")):
        if p.is_file():
            s = p.stat()
            n, size = n + 1, size + s.st_size
            h.update(f"{p.relative_to(path)}\0{s.st_size}\0{round(s.st_mtime)}\n".encode())
    return {"path": str(path), "files": n, "bytes": size, "listing_sha256": h.hexdigest()[:16]}


def _git(cwd: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def code_of(cwd: Path, fingerprint: str | None) -> dict[str, Any]:
    """The code a job ran: the command's fingerprint (its text and the files it names), and the git commit of
    its folder with whether tracked files had changes past it."""
    out: dict[str, Any] = {"fingerprint": fingerprint}
    if commit := _git(cwd, "rev-parse", "HEAD"):
        out["commit"] = commit
        out["dirty"] = bool(_git(cwd, "status", "--porcelain", "--untracked-files=no"))
    return out


def lineage(cwd: Path, fingerprint: str | None, inputs: list[dict[str, Any]], parent: str | None,
            env: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"inputs": inputs, "code": code_of(cwd, fingerprint), "parent_checkpoint": parent or None,
            **({"environment": env} if env else {}), "output_checkpoint": None, "eval_ids": []}


def add_eval(project: Any, job_id: str, eval_id: str) -> None:
    """Seam for scoring: an eval (its job or record id) that scored this job's output, kept in its lineage."""
    j = project.store.get("job", job_id) or {}
    lin = dict(j.get("lineage") or {})
    ids = list(lin.get("eval_ids") or [])
    if eval_id not in ids:
        ids.append(eval_id)
    lin["eval_ids"] = ids
    project.store.update("job", job_id, {"lineage": lin})


# ---------------------------------------------------------------------------------------------------- predictions


def check_predictions(path: Path) -> dict[str, Any] | None:
    """Whether ``path`` holds predictions in the fixed shape: rows, distinct ids, and the first problems found.
    None when the job wrote none. Never a score: OpenTrain's scoring reads the file."""
    if not path.is_file():
        return None
    rows, ids, problems = 0, set(), []
    with open(path, errors="replace") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            rows += 1
            try:
                row = json.loads(line)
            except ValueError:
                problems.append(f"line {n} is not JSON")
                continue
            if not isinstance(row, dict) or "id" not in row or ("answer" not in row and "prediction" not in row):
                problems.append(f"line {n} has no id or no prediction")
                continue
            key = json.dumps(row["id"], sort_keys=True)
            if key in ids:
                problems.append(f"line {n} repeats id {row['id']!r}")
            ids.add(key)
    return {"path": str(path), "rows": rows, "ids": len(ids), "ok": not problems and rows > 0,
            "problems": problems[:5]}


def predictions_line(p: dict[str, Any] | None) -> str:
    if not p:
        return ""
    if p["ok"]:
        return f"Predictions: {p['rows']} rows at {p['path']}, in the fixed format; OpenTrain's scoring reads them."
    why = "; ".join(p["problems"]) or "it is empty"
    return (f"Predictions at {p['path']} are not in the fixed format ({why}): one JSON object a line, "
            '{"id": ..., "answer": ...}, one per input item.')


# ---------------------------------------------------------------------------------------------------- Modal


def modal_app(spec: dict[str, Any]) -> str:
    """The Modal app that runs the agent's entry point: the image it named, on the GPU it picked, its output
    folder on the ``opentrain`` volume, the small output files copied back here at the end."""
    return MODAL_APP.replace("__SPEC__", json.dumps(json.dumps(spec)))


MODAL_APP = '''"""Written by OpenTrain for one job: run an entry point in its own image on a Modal GPU."""
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

S = json.loads(__SPEC__)

image = (modal.Image.from_registry(S["image"], add_python=S["python"]) if S["image"]
         else modal.Image.debian_slim(python_version=S["python"] or "3.12"))
if S["apt"]:
    image = image.apt_install(*S["apt"])
if S["pip"]:
    image = image.pip_install(*S["pip"])
image = image.env(S["env"]).add_local_dir(S["workdir"], S["remote_workdir"], ignore=S["ignore"])
for local, remote in S["mounts"]:
    image = image.add_local_dir(local, remote) if os.path.isdir(local) else image.add_local_file(local, remote)

app = modal.App(S["app"])
vol = modal.Volume.from_name(S["volume"], create_if_missing=True)
hf = modal.Volume.from_name(S["hf_cache"], create_if_missing=True)


def _secrets():
    env = {k: os.environ[k] for k in S["secrets"] if os.environ.get(k)}
    return [modal.Secret.from_dict(env)] if env else []


@app.function(image=image, gpu=S["gpu"], timeout=S["timeout"], secrets=_secrets(),
              volumes={S["volume_mount"]: vol, "/root/.cache/huggingface": hf})
def run():
    out = S["remote_out"]
    os.makedirs(out, exist_ok=True)
    env = {**os.environ, "OT_OUT": out, "OT_INPUTS": S["remote_inputs"], "OT_PARENT": S["parent"] or "",
           "OT_JOB_KEY": S["key"]}
    p = subprocess.Popen(["bash", "-lc", S["entry"]], cwd=S["remote_workdir"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in p.stdout:
        print(line, end="", flush=True)
    code = p.wait()
    try:
        vol.commit()
    except Exception as exc:  # noqa: BLE001 - said, the job's exit code stands
        print(f"OpenTrain: committing the volume failed: {exc}", flush=True)
    files, listing, total = {}, [], 0
    for root, _, names in os.walk(out):
        for n in sorted(names):
            f = os.path.join(root, n)
            rel, size = os.path.relpath(f, out), os.path.getsize(f)
            listing.append([rel, size])
            if size <= S["small"] and n.endswith(tuple(S["small_suffixes"])) and total + size <= S["small_total"]:
                with open(f, "rb") as fh:
                    files[rel] = fh.read()
                total += size
    return {"code": code, "files": files, "listing": listing}


@app.local_entrypoint()
def main():
    r = run.remote()
    local = Path(S["local_out"])
    for rel, data in r["files"].items():
        dest = (local / rel).resolve()
        if local.resolve() not in dest.parents:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    (local / "remote_files.json").write_text(json.dumps(
        {"volume": S["volume"], "path": S["remote_out"], "files": r["listing"]}, indent=1))
    print(f"OpenTrain: outputs on the {S['volume']} volume at {S['remote_out']}; "
          f"{len(r['files'])} small files copied to {local}", flush=True)
    if r["code"]:
        sys.exit(r["code"])
'''


def timeout_s(timeout_minutes: float | None, expected_minutes: float | None) -> int:
    """The container's own hard limit (Modal needs one): ``timeout_minutes``, else 6x the expected time, at
    least an hour; never past Modal's 24 h."""
    if timeout_minutes:
        s = timeout_minutes * 60
    else:
        s = max(3600.0, 6 * 60 * float(expected_minutes or 60))
    return int(min(24 * 3600, s))


def modal_spec(key: str, entry: str, cwd: Path, local_out: Path, *, gpu: str | None, image: str | None,
               pip: list[str] | None, apt: list[str] | None, python: str | None, mounts: list[tuple[str, str]],
               parent: str | None, secrets: list[str] | None, timeout: int, state: Path,
               env: dict[str, str]) -> dict[str, Any]:
    ignore = list(IGNORE)
    try:  # the run record and held-out tasks never ship, wherever the state folder is
        ignore.append(str(Path(state).resolve().relative_to(cwd.resolve())))
    except ValueError:
        pass
    return {"key": key, "app": f"opentrain-job-{key}", "entry": entry, "workdir": str(cwd),
            "remote_workdir": "/root/work", "remote_inputs": "/root/inputs", "local_out": str(local_out),
            "remote_out": f"{REMOTE_ROOT}/{key}", "volume": VOLUME, "volume_mount": "/vol", "hf_cache": HF_CACHE,
            "gpu": gpu or None, "image": image or None, "python": python or (None if image else "3.12"),
            "pip": list(pip or []), "apt": list(apt or []), "mounts": [list(m) for m in mounts], "ignore": ignore,
            "parent": parent, "secrets": sorted({"HF_TOKEN", *(secrets or [])}), "timeout": timeout, "env": env,
            "small": SMALL, "small_total": SMALL_TOTAL, "small_suffixes": list(SMALL_SUFFIXES)}
