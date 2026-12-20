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
import re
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
EXIT_FILE = "opentrain_exit.json"
"""Written to the job's output folder on the volume when its entry ends: ``{"code", "ended", "starts"}``. A start
of the same input after it (Modal running it again) returns without running the entry again, and a server that
lost the job's local client reads how it ended from it."""
STARTS_FILE = "opentrain_starts.json"
"""When each container of the job started its entry: more than one means Modal ran the input again."""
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
                problems.append(f"line {n} has no id or no answer")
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
    try:
        vol.reload()
    except Exception:  # noqa: BLE001 - a fresh volume, or busy: read what is mounted
        pass
    # Modal runs an input again in a new container when the one running it is lost: an entry that already ended is
    # not run again, and a new start is counted and said, with what the earlier one left in OT_OUT kept
    exit_file, starts_file = os.path.join(out, S["exit_file"]), os.path.join(out, S["starts_file"])
    try:
        with open(exit_file) as f:
            ended = json.load(f)
    except (OSError, ValueError):
        ended = None
    if ended is not None:
        code = int(ended.get("code") or 0)
        print(f"OpenTrain: this job's entry already ended (exit {code}) in an earlier container; not run again",
              flush=True)
        return _collect(out, code)
    try:
        with open(starts_file) as f:
            starts = json.load(f)
    except (OSError, ValueError):
        starts = []
    import time

    starts.append(time.time())
    with open(starts_file, "w") as f:
        json.dump(starts, f)
    try:
        vol.commit()
    except Exception:  # noqa: BLE001 - counted here either way
        pass
    if len(starts) > 1:
        print(f"OpenTrain: container start {len(starts)} for this job (an earlier container ended before the entry "
              "did); $OT_OUT keeps what it saved", flush=True)
    env = {**os.environ, "OT_OUT": out, "OT_INPUTS": S["remote_inputs"], "OT_PARENT": S["parent"] or "",
           "OT_JOB_KEY": S["key"], "OT_ATTEMPT": str(len(starts))}
    p = subprocess.Popen(["bash", "-lc", S["entry"]], cwd=S["remote_workdir"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in p.stdout:
        print(line, end="", flush=True)
    code = p.wait()
    with open(exit_file, "w") as f:
        json.dump({"code": code, "ended": time.time(), "starts": len(starts)}, f)
    try:
        vol.commit()
    except Exception as exc:  # noqa: BLE001 - said, the job's exit code stands
        print(f"OpenTrain: committing the volume failed: {exc}", flush=True)
    return _collect(out, code)


def _collect(out, code):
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
    return {"key": key, "app": app_name(key), "entry": entry, "workdir": str(cwd),
            "remote_workdir": "/root/work", "remote_inputs": "/root/inputs", "local_out": str(local_out),
            "remote_out": f"{REMOTE_ROOT}/{key}", "volume": VOLUME, "volume_mount": "/vol", "hf_cache": HF_CACHE,
            "gpu": gpu or None, "image": image or None, "python": python or (None if image else "3.12"),
            "pip": list(pip or []), "apt": list(apt or []), "mounts": [list(m) for m in mounts], "ignore": ignore,
            "parent": parent, "secrets": sorted({"HF_TOKEN", *(secrets or [])}), "timeout": timeout, "env": env,
            "small": SMALL, "small_total": SMALL_TOTAL, "small_suffixes": list(SMALL_SUFFIXES),
            "exit_file": EXIT_FILE, "starts_file": STARTS_FILE}


# ---------------------------------------------------------------------------------------------------- on the provider
# The app runs detached (``modal run --detach``): it goes on when the local client ends (a server restart, a
# laptop asleep). What the job is doing is then asked of Modal, and what it left is read from the volume.


def app_name(key: str) -> str:
    return f"opentrain-job-{key}"


def stop_command(key: str) -> str:
    """The job's ``cancel_command``: stop its app on Modal, found by its name (a detached run has no deployed name
    ``modal app stop`` could look up)."""
    import shlex
    import sys

    return f"{shlex.quote(sys.executable)} -m opentrain.kernel.managed_job stop {shlex.quote(app_name(key))}"


def apps_of(key: str, ids: list[str] | tuple[str, ...] = ()) -> list[dict[str, Any]] | None:
    """The job's apps in Modal's app list (by its name, or the app ids its output printed), live ones first; None
    when Modal could not be asked."""
    from opentrain.serve.gpus import _modal_apps, modal_stopped

    apps = _modal_apps()
    if apps is None:
        return None
    mine = [a for a in apps if isinstance(a, dict) and (a.get("description") == app_name(key)
                                                          or a.get("app_id") in set(ids))]
    return sorted(mine, key=lambda a: modal_stopped(a.get("state")))


def stop_apps(key: str) -> tuple[bool, list[str]]:
    """Stop every live app of the job on Modal. Returns whether all stopped, and what was said."""
    from opentrain.serve.gpus import modal_stop, modal_stopped

    apps = apps_of(key)
    if apps is None:
        return False, [f"Modal could not be asked for {app_name(key)}'s apps"]
    said, ok = [], True
    for a in apps:
        if modal_stopped(a.get("state")):
            continue
        done, msg = modal_stop(str(a.get("app_id")))
        ok &= done
        said.append(msg)
    return ok, said or [f"no live app named {app_name(key)} on Modal"]


def _vol_list(path: str) -> list[tuple[str, int, bool]]:
    """Every entry under ``path`` on the job volume: (path, bytes, is a folder). Modal's SDK; a free call."""
    import modal

    out = []
    for e in modal.Volume.from_name(VOLUME).listdir(path, recursive=True):
        kind = str(getattr(e, "type", "")).lower()
        out.append((str(e.path), int(getattr(e, "size", 0) or 0), "dir" in kind))
    return out


def _vol_read(path: str) -> bytes:
    import modal

    return b"".join(modal.Volume.from_name(VOLUME).read_file(path))


_CKPT = re.compile(r"(?:^|/)(?:checkpoint|step|ckpt|global_step)[-_]?(\d+)(?:/|$)", re.IGNORECASE)


def left_on_volume(key: str) -> dict[str, Any]:
    """What the job left in its output folder on the volume: how its entry ended (``EXIT_FILE``) and how many
    containers started it, the saves in it (folders named ``checkpoint-N``, ``step-N``...) with their steps, the
    folders holding an adapter or model config, and the files in all. ``error`` when it could not be read."""
    root = f"jobs/{key}"
    try:
        entries = _vol_list(root)
    except Exception as exc:  # noqa: BLE001 - the SDK raises several types; said, not guessed
        return {"path": f"{REMOTE_ROOT}/{key}", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    facts: dict[str, Any] = {"path": f"{REMOTE_ROOT}/{key}", "files": sum(1 for _, _, d in entries if not d),
                             "bytes": sum(b for _, b, d in entries if not d)}
    steps: dict[str, int] = {}
    weights = []
    for path, _size, is_dir in entries:
        rel = path[len(root):].lstrip("/") if path.startswith(root) else path.lstrip("/")
        if m := _CKPT.search(rel):
            folder = rel[:m.end()].rstrip("/")
            steps[folder] = int(m.group(1))
        if not is_dir and rel.rsplit("/", 1)[-1] in ("adapter_config.json", "config.json"):
            weights.append(rel.rsplit("/", 1)[0] if "/" in rel else ".")
    facts["checkpoints"] = [{"path": f"{REMOTE_ROOT}/{key}/{p}", "step": n}
                            for p, n in sorted(steps.items(), key=lambda kv: kv[1])][-10:]
    facts["weights"] = [f"{REMOTE_ROOT}/{key}" + ("" if w == "." else f"/{w}") for w in sorted(set(weights))][:10]
    for name, field in ((EXIT_FILE, "exit"), (STARTS_FILE, "starts")):
        if any(p.endswith(f"/{name}") or p == name for p, _, _ in entries):
            try:
                value = json.loads(_vol_read(f"{root}/{name}"))
                facts[field] = len(value) if field == "starts" and isinstance(value, list) else value
            except Exception:  # noqa: BLE001 - listed, not read: said by its absence
                pass
    return facts


def left_line(facts: dict[str, Any] | None) -> str:
    """``left_on_volume`` in words, for the job's end message."""
    if not facts:
        return ""
    if facts.get("error"):
        return f"What it left at {facts['path']} on the {VOLUME} volume could not be read ({facts['error']})."
    parts = [f"{facts.get('files', 0)} files at {facts['path']} on the {VOLUME} volume"]
    ex = facts.get("exit")
    parts.append(f"its entry ended with exit code {ex.get('code')}" if isinstance(ex, dict)
                 else "no record of its entry ending")
    if (n := facts.get("starts")) and n > 1:
        parts.append(f"{n} containers started it")
    if ck := facts.get("checkpoints"):
        parts.append(f"saves up to step {ck[-1]['step']} (newest {ck[-1]['path']})")
    if facts.get("weights"):
        parts.append("model or adapter configs in " + ", ".join(facts["weights"][:3]))
    return "On Modal: " + "; ".join(parts) + "."


def fetch_small(key: str, local_out: Path, facts: dict[str, Any] | None = None) -> int:
    """Copy the job's small output files from the volume to its local folder, as its client does when it ends
    (``SMALL_SUFFIXES``, at most ``SMALL`` each and ``SMALL_TOTAL`` in all). Returns how many were copied."""
    root = f"jobs/{key}"
    try:
        entries = _vol_list(root)
    except Exception:  # noqa: BLE001 - nothing copied; the listing in ``left_on_volume`` says why
        return 0
    n, total, listing = 0, 0, []
    for path, size, is_dir in entries:
        if is_dir:
            continue
        rel = path[len(root):].lstrip("/") if path.startswith(root) else path
        listing.append([rel, size])
        if size > SMALL or not rel.endswith(SMALL_SUFFIXES) or total + size > SMALL_TOTAL:
            continue
        dest = (local_out / rel).resolve()
        if local_out.resolve() not in dest.parents:
            continue
        try:
            data = _vol_read(f"{root}/{rel}")
        except Exception:  # noqa: BLE001 - one file that cannot be read loses only that file
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        n, total = n + 1, total + size
    (local_out / "remote_files.json").write_text(json.dumps(
        {"volume": VOLUME, "path": f"{REMOTE_ROOT}/{key}", "files": listing}, indent=1))
    return n


def main(argv: list[str]) -> int:
    """``python -m opentrain.kernel.managed_job stop opentrain-job-<key>``: the job's cancel_command."""
    if len(argv) == 2 and argv[0] == "stop" and argv[1].startswith("opentrain-job-"):
        ok, said = stop_apps(argv[1][len("opentrain-job-"):])
        print("; ".join(said))
        return 0 if ok else 1
    print("usage: python -m opentrain.kernel.managed_job stop opentrain-job-<key>")
    return 2


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
