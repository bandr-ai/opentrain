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
- the kernel packages its base model can run fast paths on (``kernel_spec``; ``recipes/backends/fastpath``):
  found, built once per image on a CPU container and installed before the entry runs, as the built-in trainer
  does; what was installed and what was not, and why, is on the job (``job["kernels"]``). ``kernels: "off"``
  skips it;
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
STARTED = "OpenTrain: the job's container is up"
"""The first line the job's container prints, with when by its own clock (``up_at``): before it nothing of the job ran,
and its GPU time counts from it, however late the line is read."""
LAUNCHED = "OpenTrain: launched on Modal ("
"""What the job's local client prints once Modal holds the work: what it prints after it is the app's own output, which
the app's log sends again from its first line (``command._Client``)."""
KERNELS_FILE = "opentrain_kernels.json"
"""Written to the job's output folder on the volume before its entry runs: what kernel packages were installed."""
LAUNCH_FILE = "launch.json"
"""Written by the job's local client to its local output folder once Modal holds the work: the provider ref
(``{"provider": "modal", "app_id", "function_call_id"}``) the job is followed by from then on."""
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


MODAL_APP = '''"""Written by OpenTrain for one job: run an entry point in its own image on a Modal GPU.

With a base model named (``S["kernels"]``), the kernel packages its modeling code can run its fast paths on are
found (``fastpath``) on a CPU container of the job's image, any missing one is built once for the image's torch,
CUDA and Python (in the image itself when it has the CUDA compiler, else on a CUDA compiler image with the job's
packages) and kept on the volume, and installed in the GPU container before the entry runs. What was installed,
and what was not and why, is printed and written to ``kernels.json`` in the job's local output folder.

The local entrypoint only launches: it spawns ``run`` and writes the call's ids to ``launch.json``, then exits.
Everything ``run`` leaves (how its entry exited, what kernels it installed, its files) is on the volume, so the
job's result never depends on a local process living to its end. Every function returns plain JSON data
(``_wire``): the client that reads a return value does not have the job image's packages."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

S = json.loads(__SPEC__)
K = S.get("kernels") or {}
FASTPATH = "/vol/fastpath"
BUILD_CUDA = os.environ.get("OT_KERNEL_BUILD_CUDA")  # set for the kernel build (``_build``), and in its image
BUILD_TOOLS = ["setuptools", "wheel", "ninja", "packaging", "pip"]  # fastpath.BUILD_TOOLS


PYTHON = ("RUN command -v python >/dev/null 2>&1 || ln -s \\"$(command -v python3)\\" /usr/local/bin/python "
          "2>/dev/null || true")


def _own(tag):
    """An image that was not made for Modal, made to run this job. Its ENTRYPOINT (a server, a wrapper) would be
    given Modal's own start command as arguments, so it is cleared: the job runs its command, not the image's. Modal
    looks for ``python``; an image that has only ``python3`` gets the name."""
    if S["python"]:
        return modal.Image.from_registry(tag, add_python=S["python"]).entrypoint([])
    return modal.Image.from_registry(tag, setup_dockerfile_commands=[PYTHON]).entrypoint([])


def _common(image):
    image = image.env(S["env"])
    if K.get("fastpath_py"):
        image = image.add_local_file(K["fastpath_py"], "/opt/opentrain/fastpath.py")
    return image


if BUILD_CUDA:  # the job's packages on the CUDA compiler image, on a CPU container: builds the kernel wheels
    image = modal.Image.from_registry(f"nvidia/cuda:{BUILD_CUDA}.0-devel-ubuntu22.04",
                                      add_python=S["python"] or "3.12").entrypoint([])
    if S["apt"]:
        image = image.apt_install(*S["apt"])
    # the container imports this file again without the client's environment: the image carries the variable, so
    # the container takes this branch too and finds ``build`` (before ``_common``: no build step after a local file)
    image = _common(image.pip_install(*S["pip"], *BUILD_TOOLS).env({"OT_KERNEL_BUILD_CUDA": BUILD_CUDA}))
    app = modal.App(S["app"] + "-kernels")
else:
    image = (_own(S["image"]) if S["image"]
             else modal.Image.debian_slim(python_version=S["python"] or "3.12"))
    if S["apt"]:
        image = image.apt_install(*S["apt"])
    if S["pip"]:
        image = image.pip_install(*S["pip"])
    image = _common(image).add_local_dir(S["workdir"], S["remote_workdir"], ignore=S["ignore"])
    for local, remote in S["mounts"]:
        image = image.add_local_dir(local, remote) if os.path.isdir(local) else image.add_local_file(local, remote)
    app = modal.App(S["app"])
vol = modal.Volume.from_name(S["volume"], create_if_missing=True)
hf = modal.Volume.from_name(S["hf_cache"], create_if_missing=True)
VOLUMES = {S["volume_mount"]: vol, "/root/.cache/huggingface": hf}


def _secrets():
    env = {k: os.environ[k] for k in S["secrets"] if os.environ.get(k)}
    return [modal.Secret.from_dict(env)] if env else []


def _fp():
    sys.path.insert(0, K.get("fastpath_dir") or "/opt/opentrain")
    import fastpath

    return fastpath


def _wire(x):
    """A return value as plain JSON data: no object of a package only the job image has (torch's version string
    is a ``TorchVersion``, which unpickles only where torch imports)."""
    return json.loads(json.dumps(x, default=str))


def _reload():
    try:
        vol.reload()
    except Exception:  # noqa: BLE001 - an open file blocks a reload; the folder is read anyway
        pass


if BUILD_CUDA:
    @app.function(image=image, cpu=K.get("build_cpu") or 16.0, memory=K.get("build_memory") or 32768,
                  timeout=4 * 3600, secrets=_secrets(), volumes=VOLUMES)
    def build(model: str, packages: list, refresh: bool) -> dict:
        fp, lines = _fp(), []
        _reload()
        built = fp.build(FASTPATH, packages, lines.append, refresh=refresh)
        vol.commit()
        return _wire({"image": fp.image_key(), "built": built, "lines": lines})

    @app.local_entrypoint()
    def main():
        ask = json.loads(os.environ["OT_KERNEL_BUILD_ASK"])
        r = build.remote(K["base_model"], ask["packages"], ask["refresh"])
        for line in r["lines"]:
            print(f"OpenTrain kernels: {line}", flush=True)
        Path(os.environ["OT_KERNEL_BUILD_OUT"]).write_text(json.dumps(r))
else:
    @app.function(image=image, cpu=2.0, memory=8192, timeout=3600, secrets=_secrets(), volumes=VOLUMES)
    def kernels_probe(model: str, refresh: bool) -> dict:
        """On the job's own image, no GPU: which kernel packages the model's modeling code can run on, which
        import already, which have a wheel kept for this image; builds the missing ones here when the image has
        the CUDA compiler."""
        import shutil
        from importlib.metadata import PackageNotFoundError, version

        fp = _fp()
        out = {"python": sys.executable}
        try:
            import torch

            out.update(torch=torch.__version__, cuda=torch.version.cuda)
        except ImportError:
            return _wire({**out, "error": "torch does not import in the job image"})
        try:
            out["transformers"] = version("transformers")
        except PackageNotFoundError:
            out["transformers"] = None
        kind, sources = fp.modeling_sources(model)
        packages = fp.wanted_in(sources)
        _reload()
        have = {p: fp.version_of(p) for p in packages}
        where = fp.cache_of(FASTPATH)
        kept = {p: [os.path.basename(w) for w in fp.wheels(where, fp.dist_of(p))] for p in packages}
        missing = [p for p in packages if not have[p] and (refresh or not kept[p])]
        out.update(model_type=kind, image=fp.image_key(), packages=packages, have=have, kept=kept,
                   missing=missing, nvcc=bool(shutil.which("nvcc")))
        if missing and out["nvcc"]:
            fp._pip("install", *BUILD_TOOLS)
            lines = []
            out["built"] = fp.build(FASTPATH, missing, lines.append, refresh=refresh)
            out["lines"] = lines
            vol.commit()
        return _wire(out)

    @app.function(image=image, gpu=S["gpu"], timeout=S["timeout"], secrets=_secrets(), volumes=VOLUMES)
    def run(install: list = ()):
        up = time.time()
        print(f"{S['started_line']} ({up:.0f})", flush=True)  # before this line nothing of the job ran
        kern = {}
        out = S["remote_out"]
        os.makedirs(out, exist_ok=True)
        _reload()
        # Modal runs an input again in a new container when the one running it is lost: an entry that already ended
        # is not run again, and a new start is counted and said, with what the earlier one left in OT_OUT kept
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
            return _wire({"code": code, "kernels": kern})
        try:
            with open(starts_file) as f:
                starts = json.load(f)
        except (OSError, ValueError):
            starts = []
        starts.append(up)
        with open(starts_file, "w") as f:
            json.dump(starts, f)
        try:
            vol.commit()
        except Exception:  # noqa: BLE001 - counted here either way
            pass
        if len(starts) > 1:
            print(f"OpenTrain: container start {len(starts)} for this job (an earlier container ended before the "
                  "entry did); $OT_OUT keeps what it saved", flush=True)
        if install:  # before the entry: transformers picks a fast path when it imports the modeling code
            said = []

            def say(text):
                said.append(text)
                print(f"OpenTrain kernels: {text}", flush=True)

            _reload()
            try:
                got = _fp().install(FASTPATH, list(install), say)
            except Exception as exc:  # noqa: BLE001 - the entry runs on transformers' own fallback
                got = {p: None for p in install}
                say(f"installing kernel packages failed ({type(exc).__name__}: {exc})")
            kern = {"installed": {p: v for p, v in got.items() if v}, "not_installed": [p for p, v in got.items()
                                                                                         if not v],
                    "said": said, "into": sys.executable}
            with open(os.path.join(out, S["kernels_file"]), "w") as f:
                json.dump(_wire(kern), f)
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
        return _wire({"code": code, "kernels": kern})

    def _build(info: dict, need: list) -> dict:
        """Build ``need`` on a CPU container of the CUDA compiler image with the job's packages: the same file as
        its own small app (``BUILD_CUDA``), run as a separate ``modal run``."""
        if S["image"]:
            why = ("the job image has no CUDA compiler (nvcc), and a kernel package for a custom image is built only "
                   "in that image (a CUDA -devel image has nvcc)")
            return {p: f"build failed: {why}" for p in need}
        cuda = ".".join(str(info.get("cuda") or "").split(".")[:2])
        if not cuda:
            return {p: "build failed: the job image's torch has no CUDA build" for p in need}
        print(f"OpenTrain kernels: building {', '.join(need)} for {info.get('image')} on a CPU container with "
              f"CUDA {cuda}'s compiler (once for this image; compiled packages take minutes)", flush=True)
        dest = os.path.join(S["local_out"], "kernel_build.json")
        env = {**os.environ, "OT_KERNEL_BUILD_CUDA": cuda, "OT_KERNEL_BUILD_OUT": dest,
               "OT_KERNEL_BUILD_ASK": json.dumps({"packages": need, "refresh": K.get("mode") == "refresh"})}
        proc = subprocess.run([sys.executable, "-m", "modal", "run", os.path.abspath(__file__)], env=env)
        try:
            r = json.loads(Path(dest).read_text())
        except (OSError, ValueError):
            return {p: f"build failed: the build app exited {proc.returncode} without a result" for p in need}
        if r.get("image") and r["image"] != info.get("image"):
            print(f"OpenTrain kernels: the build container's image is {r['image']}, the job's {info.get('image')}; "
                  "its wheels are kept under the build's key", flush=True)
        return r.get("built") or {}

    def _kernels() -> tuple:
        """What the job's kernel check found and the packages to install before the entry runs."""
        rec = {k: K.get(k) for k in ("mode", "base_model", "from", "why") if K.get(k)}
        if K.get("mode") not in ("auto", "refresh"):
            return rec, []
        t0 = time.time()
        if K.get("known") and K.get("mode") != "refresh":  # checked on this image before: no CPU container
            rec.update(K["known"], checked="earlier, on this image")
            return rec, [p for p in K["known"].get("packages") or [] if not (K["known"].get("have") or {}).get(p)]
        try:
            info = kernels_probe.remote(K["base_model"], K.get("mode") == "refresh")
        except Exception as exc:  # noqa: BLE001 - the entry runs on transformers' own fallback
            rec["error"] = f"the kernel check failed: {type(exc).__name__}: {exc}"
            print(f"OpenTrain kernels: {rec['error']}", flush=True)
            return rec, []
        for line in info.pop("lines", None) or []:
            print(f"OpenTrain kernels: {line}", flush=True)
        rec.update(info)
        if info.get("error"):
            print(f"OpenTrain kernels: {info['error']}", flush=True)
            return rec, []
        built = dict(info.get("built") or {})
        need = [p for p in info.get("missing") or [] if p not in built]
        if need:
            built.update(_build(info, need))
        for p in info.get("packages") or []:
            if p not in built:
                built[p] = (info.get("have") or {}).get(p) or "kept wheel"
        rec["built"] = built
        rec["seconds"] = round(time.time() - t0)
        return rec, [p for p in info.get("packages") or [] if not (info.get("have") or {}).get(p)]

    @app.local_entrypoint()
    def main():
        """Launch only: the kernel check, then ``run`` spawned on Modal, its ids written for OpenTrain to follow it
        by. With ``modal run --detach`` the spawned call goes on after this client exits."""
        local = Path(S["local_out"])
        kern, install = _kernels()
        (local / "kernels.json").write_text(json.dumps(kern, indent=1))
        if K.get("mode") in ("auto", "refresh"):
            told = {k: kern[k] for k in ("packages", "missing", "error") if k in kern}
            print("OpenTrain kernels: " + json.dumps(told), flush=True)
        call = run.spawn(install)
        ref = {"provider": "modal", "app_id": getattr(app, "app_id", None),
               "function_call_id": getattr(call, "object_id", None), "app": S["app"], "launched_at": time.time()}
        (local / S["launch_file"]).write_text(json.dumps(ref))
        print(f"OpenTrain: launched on Modal (app {ref['app_id']}, call {ref['function_call_id']}); it runs there "
              "on its own, and this local client exits", flush=True)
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
               env: dict[str, str], kernels: dict[str, Any] | None = None) -> dict[str, Any]:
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
            "kernels": kernels or {"mode": "none"},
            "exit_file": EXIT_FILE, "starts_file": STARTS_FILE, "started_line": STARTED, "kernels_file": KERNELS_FILE,
            "launch_file": LAUNCH_FILE}


# ---------------------------------------------------------------------------------------------------- kernels

KERNEL_MODES = ("auto", "off", "refresh")


def image_signature(image: str | None, python: str | None, pip: list[str] | None, apt: list[str] | None) -> str:
    """What a script job's image is made of, as the key its kernel check is remembered under (``fastpath.known``):
    the same image, Python, packages and system packages are the same image."""
    raw = json.dumps({"image": image, "python": python, "pip": sorted(pip or []), "apt": sorted(apt or [])},
                     sort_keys=True)
    return "job-" + hashlib.sha256(raw.encode()).hexdigest()[:12]


def kernel_spec(state: Path, mode: str | None, base_model: str | None, named: bool, image: str | None,
                python: str | None, pip: list[str] | None, apt: list[str] | None) -> dict[str, Any]:
    """The kernel check a Modal script job runs (``MODAL_APP``): its mode ("auto" by default; "off" skips it,
    "refresh" rebuilds at the newest releases), the base model whose modeling code says which kernel packages
    can be used, where that name came from, and what an earlier check of the same model on the same image found
    (then no CPU check runs again)."""
    from opentrain.recipes.backends import fastpath
    from opentrain.recipes.backends.modal_backend import BUILD_CORES, BUILD_GIB

    mode = (mode or "auto").strip().lower()
    if mode == "off":
        return {"mode": "off", "why": "kernels: off was asked"}
    if not base_model:
        return {"mode": "none", "why": "no base model named (base_model, or the chat's filed recipe)"}
    sig = image_signature(image, python, pip, apt)
    out: dict[str, Any] = {"mode": mode, "base_model": base_model, "from": "job" if named else "the filed recipe",
                           "signature": sig, "fastpath_py": fastpath.__file__, "fastpath_dir": "/opt/opentrain",
                           "build_cpu": float(BUILD_CORES), "build_memory": BUILD_GIB * 1024}
    if mode != "refresh" and (seen := fastpath.known(str(state), base_model, sig)):
        out["known"] = seen
    return out


def record_kernels(state: Path, local_out: Path, spec: dict[str, Any] | None) -> dict[str, Any] | None:
    """What the job's kernel check wrote (``kernels.json``), and, when it checked and every package it wants
    imports or was built, remembered for the next job on the same image."""
    try:
        got = json.loads((local_out / "kernels.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(got, dict):
        return None
    if spec and spec.get("signature") and got.get("built") is not None and got.get("checked") is None:
        from opentrain.recipes.backends import fastpath

        report = {k: got.get(k) for k in ("model_type", "image", "packages", "built", "have")}
        if report["packages"] is not None:
            fastpath.remember(str(state), str(spec["base_model"]), spec["signature"], report)
    return got


def merge_kernels(local_out: Path) -> None:
    """What the job's container installed (``KERNELS_FILE``, copied back from the volume) merged into the launch's
    kernel check (``kernels.json``), so ``record_kernels`` reads one record."""
    try:
        got = json.loads((local_out / KERNELS_FILE).read_text())
        path = local_out / "kernels.json"
        kern = json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, ValueError):
        return
    if isinstance(got, dict) and isinstance(kern, dict):
        path.write_text(json.dumps({**kern, **got}, indent=1))


def kernels_line(k: dict[str, Any] | None) -> str:
    """The job's kernel facts as one sentence ("" when it was not asked)."""
    if not k or k.get("mode") in (None, "none"):
        return (f"Kernels: not checked ({k['why']})." if k and k.get("why") else "")
    if k.get("mode") == "off":
        return "Kernels: not checked (kernels: off)."
    if k.get("error"):
        return f"Kernels: not available: {k['error']}."
    pk = k.get("packages")
    if pk is not None and not pk:
        why = "" if k.get("transformers", True) else " (transformers is not in the job image)"
        return f"Kernels: {k.get('base_model')}'s modeling code names no optional kernel packages{why}."
    parts = []
    have = k.get("have") or {}
    if done := {**{p: v for p, v in have.items() if v}, **(k.get("installed") or {})}:
        parts.append("installed: " + ", ".join(f"{p} {v}" for p, v in done.items()))
    built = k.get("built") or {}
    if left := [p for p in k.get("not_installed") or [] if p not in done]:
        parts.append("not available: " + "; ".join(
            f"{p} ({built[p][len('build failed: '):][:200] if str(built.get(p, '')).startswith('build failed') else 'see the job log'})"
            for p in left))
    where = f" into {k['into']}" if k.get("into") else ""
    return f"Kernels for {k.get('base_model')} ({k.get('image') or 'this image'}){where}: " + "; ".join(
        parts or ["none installed"]) + "."


# ---------------------------------------------------------------------------------------------------- on the provider
# The app runs detached (``modal run --detach``): it goes on when the local client ends (a server restart, a
# laptop asleep). What the job is doing is then asked of Modal, and what it left is read from the volume.


def app_name(key: str) -> str:
    return f"opentrain-job-{key}"


def stop_command(key: str, profile: str | None = None) -> str:
    """The job's ``cancel_command``: stop its app on Modal, found by its name (a detached run has no deployed name
    ``modal app stop`` could look up), in the Modal profile it was launched on."""
    import shlex
    import sys

    return (f"{shlex.quote(sys.executable)} -m opentrain.kernel.managed_job stop {shlex.quote(app_name(key))}"
            + (f" {shlex.quote(profile)}" if profile else ""))


def apps_of(key: str, ids: list[str] | tuple[str, ...] = ()) -> list[dict[str, Any]] | None:
    """The job's apps in Modal's app list (by its name, or the app ids its records hold: ``provider_ref``,
    ``modal_apps``), live ones first; None when Modal could not be asked."""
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


def _vol_entries(path: str) -> list[tuple[Any, bool]]:
    """Every entry under ``path`` on the job volume and whether it is a folder. Modal's SDK; a free call."""
    import modal
    from modal.volume import FileEntryType

    from opentrain.serve.modal_account import sdk

    return [(e, e.type == FileEntryType.DIRECTORY)
            for e in modal.Volume.from_name(VOLUME, **sdk()).listdir(path, recursive=True)]


def _vol_list(path: str) -> list[tuple[str, int, bool]]:
    """Every entry under ``path`` on the job volume: (path, bytes, is a folder)."""
    return [(str(e.path), int(e.size or 0), folder) for e, folder in _vol_entries(path)]


def _vol_files(path: str) -> list[tuple[str, int, float]]:
    """Every file under ``path`` on the job volume with when it was last written: (path, bytes, time)."""
    return [(str(e.path), int(e.size or 0), float(e.mtime or 0)) for e, folder in _vol_entries(path) if not folder]


def vol_file(path: str) -> tuple[int, int] | None:
    """The size and date of one file on the job volume; None when it is not there."""
    import modal

    from opentrain.serve.modal_account import sdk

    try:
        for e in modal.Volume.from_name(VOLUME, **sdk()).listdir(path):
            if str(e.path).strip("/") == path and "dir" not in str(getattr(e, "type", "")).lower():
                return int(e.size or 0), int(e.mtime or 0)
    except (modal.exception.NotFoundError, FileNotFoundError):
        pass
    return None


def _vol_read(path: str) -> bytes:
    import modal

    from opentrain.serve.modal_account import sdk

    return b"".join(modal.Volume.from_name(VOLUME, **sdk()).read_file(path))


_CKPT = re.compile(r"(?:^|/)(?:checkpoint|step|ckpt|global_step)[-_]?(\d+)(?:/|$)", re.IGNORECASE)


def saved_now(key: str) -> dict[str, Any]:
    """The files in the job's output folder on the volume as it stands, without OpenTrain's own
    (``job_facts.OURS``): what a running container has committed. Raises when it cannot be listed (before the
    container made the folder, or with no network)."""
    from opentrain.kernel.job_facts import OURS

    root = f"jobs/{key}"
    files = [(mtime, path.removeprefix(root).lstrip("/"), size) for path, size, mtime in _vol_files(root)]
    files = [f for f in files if f[1] not in OURS]
    mtime, newest, _ = max(files, default=(0.0, "", 0))
    return {"folder": f"{REMOTE_ROOT}/{key} on the {VOLUME} volume", "files": len(files),
            "bytes": sum(size for *_, size in files),
            **({"newest": newest, "newest_at": mtime} if mtime else {})}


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
                if field == "starts" and isinstance(value, list) and value:
                    facts["started_at"] = float(value[0])
            except Exception:  # noqa: BLE001 - listed, not read: said by its absence
                pass
    return facts


def up_at(line: str) -> float | None:
    """When the job's container came up, from its first line (``STARTED``); None for any other line."""
    m = re.match(re.escape(STARTED) + r" \((\d+)\)$", line.strip())
    return float(m.group(1)) if m else None


LOOK_SECONDS = 20.0
"""How long the end of a job waits for the volume to say whether it ran: past it, it is not known."""


def ran(key: str) -> tuple[bool, float | None, float | None]:
    """Whether the job's container ever came up, from what it left on the volume, with when and when its entry ended
    where that is recorded. False only when Modal answered and nothing was left: only the container writes there. True
    when it is not known (Modal cannot be reached, a file cannot be read): its time counts, never $0 on a guess."""
    import contextvars
    import threading

    got: list[dict[str, Any]] = []
    look = threading.Thread(target=contextvars.copy_context().run,  # asks the job's own Modal account (``using``)
                            args=(lambda: got.append(left_on_volume(key)),), daemon=True)  # the SDK sets no limit
    look.start()
    look.join(LOOK_SECONDS)
    facts = got[0] if got else {"error": "no answer"}
    if err := facts.get("error"):
        return not err.startswith(("NotFound", "FileNotFound")), None, None  # no folder: nothing ever wrote one
    ended = facts["exit"].get("ended") if isinstance(facts.get("exit"), dict) else None
    return (any(facts.get(k) for k in ("files", "starts", "exit")), facts.get("started_at"),
            float(ended) if isinstance(ended, (int, float)) else None)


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
    """``python -m opentrain.kernel.managed_job stop opentrain-job-<key> [profile]``: the job's cancel_command."""
    from opentrain.serve.modal_account import using

    if len(argv) in (2, 3) and argv[0] == "stop" and argv[1].startswith("opentrain-job-"):
        with using(argv[2] if len(argv) == 3 else None):
            ok, said = stop_apps(argv[1][len("opentrain-job-"):])
        print("; ".join(said))
        return 0 if ok else 1
    print("usage: python -m opentrain.kernel.managed_job stop opentrain-job-<key> [profile]")
    return 2


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
