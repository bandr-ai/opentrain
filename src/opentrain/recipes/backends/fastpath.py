"""The optional kernel packages a model can run on, for any model: found in transformers' own code, built once
per image, installed in seconds on every later run.

transformers marks each fast path it has with ``use_kernel_func_from_hub_with_fallback("<function>",
"<package>")``: a function that runs on ``<package>`` when it imports and on plain PyTorch when it does not
(transformers 5.22.2: ``causal_conv1d``, ``fla`` and ``mamba_ssm``, across about two dozen model families).
Nothing here lists models or names a family. ``wanted`` reads the decorator out of the model's modeling code
(transformers' own, or the repo's remote code), so a model added to transformers tomorrow is covered the day
transformers marks its kernels, and a model with no fast path asks for nothing.

Many of these packages ship only as CUDA source, and prebuilt wheels lag new torch releases (the images run
torch 2.14; causal-conv1d's own wheels and the ``kernels-community`` builds stop well before that). So a missing
package is built once, on a CPU container with the CUDA compiler (``build``), at the newest release that
installs against the image's exact versions, and the wheel is kept on the volume under the image's key (torch,
its CUDA and Python). A torch bump changes the key, so the next run builds the newest release again. Hub kernels
stay off: nothing here fetches code at model load.

Shipped to the GPU as it stands (next to ``runtime.py``), and imported by the server, so it imports only the
standard library at the top. Named fastpath, not kernels: transformers imports the ``kernels`` package.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Callable
from typing import Any

FALLBACK = re.compile(r"use_kernel_func_from_hub_with_fallback\(\s*['\"][^'\"]+['\"]\s*,\s*['\"]([\w.]+)['\"]")
# The import name -> its PyPI name where the two differ by more than "_" and "-". A library-level fact, not a
# model-level one; an unknown import name is tried as its own PyPI name
DIST = {"fla": "flash-linear-attention"}
# Every GPU type OpenTrain rents: A10 8.6, A100 8.0, L4/L40S 8.9, H100/H200 9.0, B200 10.0
ARCHS = "8.0;8.6;8.9;9.0;10.0"


# What the build container has on top of the training image's packages, to compile with. A built package may
# also need one of these at run time (causal-conv1d needs ninja), and the training image lacks them, so a
# wheel of each one a kept wheel asks for is kept with it (``_keep_tools``). opentrain_modal installs these.
BUILD_TOOLS = ("setuptools", "wheel", "ninja", "packaging", "pip")


def dist_of(package: str) -> str:
    return DIST.get(package, package.replace("_", "-"))


def canon(name: str) -> str:
    """A distribution name the way wheel files spell it (PEP 503, then "-" as "_")."""
    return re.sub(r"[-_.]+", "_", name).lower()


def wanted_in(sources: list[str]) -> list[str]:
    """The top-level packages these modeling sources can run their fast paths on."""
    return sorted({m.split(".")[0] for s in sources for m in FALLBACK.findall(s)})


def modeling_dirs(kind: str, models: str) -> list[str]:
    """transformers' folders under ``models`` for a ``model_type``: its own name, else the folder whose
    configuration declares that type."""
    import glob

    own = os.path.join(models, kind.replace("-", "_"))
    if kind and os.path.isdir(own):
        return [own]
    said = re.compile(r"model_type\s*=\s*['\"]" + re.escape(kind) + r"['\"]")
    found = sorted({os.path.dirname(f) for f in glob.glob(os.path.join(models, "*", "configuration_*.py"))
                    if kind and said.search(open(f, errors="replace").read())})
    # a text config other folders copy (qwen3_5_text in minicpm's): the folder its name starts with
    named = [d for d in found if kind.replace("-", "_").startswith(os.path.basename(d))]
    return named or found


def modeling_sources(model_id: str) -> tuple[str, list[str]]:
    """The model's type and the text of the modeling code it loads: transformers' own files for a built-in
    architecture, the repo's Python files for remote code. Imports neither transformers nor the model (a
    framework such as Unsloth must be imported before transformers)."""
    import importlib.util
    import json

    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(model_id, "config.json")) as f:
        cfg = json.load(f)
    kind = str(cfg.get("model_type") or "")
    found = importlib.util.find_spec("transformers")  # where it is, without importing it
    files: list[str] = []
    if found and found.submodule_search_locations:
        for d in modeling_dirs(kind, os.path.join(list(found.submodule_search_locations)[0], "models")):
            files += sorted(os.path.join(d, f) for f in os.listdir(d) if re.fullmatch(r"modeling_.*\.py", f))
    if cfg.get("auto_map"):  # remote code: the repo's own modeling files
        from huggingface_hub import snapshot_download

        where = snapshot_download(model_id, allow_patterns=["*.py"])
        files += sorted(os.path.join(where, f) for f in os.listdir(where) if f.endswith(".py"))
    out = []
    for f in files:
        with open(f, errors="replace") as fh:
            out.append(fh.read())
    return kind, out


def image_key() -> str:
    """What a built wheel must match: torch (with its CUDA build) and Python."""
    import torch

    cuda = (torch.version.cuda or "cpu").replace(".", "")
    return re.sub(r"[^\w.]+", "_", f"torch{torch.__version__.split('+')[0]}-cu{cuda}-py{sys.version_info[0]}"
                                     f"{sys.version_info[1]}")


def cache_of(root: str) -> str:
    return os.path.join(root, image_key())


def wheels(where: str, dist: str) -> list[str]:
    """The wheels of ``dist`` kept in ``where``, newest version last (by file time: a rebuild is newer)."""
    if not os.path.isdir(where):
        return []
    mine = [f for f in os.listdir(where) if f.endswith(".whl") and canon(f.split("-")[0]) == canon(dist)]
    return sorted((os.path.join(where, f) for f in mine), key=os.path.getmtime)


def version_of(package: str) -> str | None:
    """The installed version of the distribution that provides import name ``package``, when it imports. The
    import is tried in a child process: some of these import transformers, which a framework such as Unsloth
    must import first."""
    from importlib.metadata import PackageNotFoundError, packages_distributions, version

    try:
        ok = subprocess.run([sys.executable, "-c", f"import {package}"], capture_output=True, timeout=300).returncode
    except (OSError, subprocess.SubprocessError):
        return None
    if ok != 0:  # a missing package and a broken build both mean the slow path
        return None
    for d in packages_distributions().get(package, []) or [dist_of(package)]:
        try:
            return version(d)
        except PackageNotFoundError:
            continue
    return "unknown"


def pinned() -> str:
    """Every installed distribution at its version: a build and an install may add packages, never move one."""
    from importlib.metadata import distributions

    seen = {}
    for d in distributions():
        name = d.metadata["Name"]
        if name and canon(name) not in seen:
            seen[canon(name)] = f"{name}=={d.version}"
    return "\n".join(sorted(seen.values())) + "\n"


def _pip(*args: str, env: dict[str, str] | None = None, timeout: float = 600) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pip", *args], capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", **(env or {})})


def install(root: str, packages: list[str], say: Callable[[str], None]) -> dict[str, Any]:
    """Make each wanted package import, from the wheels kept for this image, before the model loads (the
    fast path is chosen when transformers imports the modeling code). Returns ``{package: version or None}``;
    ``say`` gets one line for each package that stays on the slow path, and why."""
    out: dict[str, Any] = {}
    where = cache_of(root)
    for pkg in packages:
        have = version_of(pkg)
        if have:
            out[pkg] = have
            continue
        dist = dist_of(pkg)
        if not wheels(where, dist):
            out[pkg] = None
            say(f"{pkg} is not built for this image yet ({image_key()}): this run uses transformers' PyTorch "
                f"fallback for it, which is slower")
            continue
        cons = os.path.join(where, ".constraints.txt")
        with open(cons, "w") as f:
            f.write(pinned())
        p = _pip("install", "--no-index", "--find-links", where, "-c", cons, dist)
        out[pkg] = version_of(pkg) if p.returncode == 0 else None
        if out[pkg] is None:
            say(f"{pkg} did not install from its built wheel, so this run uses the slower PyTorch fallback: "
                f"{(p.stderr or p.stdout).strip()[-300:]}")
    return out


def resolve(dist: str, cons: str, env: dict[str, str]) -> tuple[list[tuple[str, str]], str]:
    """What installing ``dist`` here would add, as ``[(name, version)]``, chosen by pip's own resolver with
    every installed package held at its version: the newest release of ``dist`` that works on this image, and
    the new packages it needs. Returns ``([], why)`` when no release does."""
    import json
    import tempfile

    fd, report = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    p = _pip("install", "--dry-run", "--no-build-isolation", "--quiet", "--report", report,
             "-c", cons, dist, env=env, timeout=1800)
    if p.returncode != 0:
        return [], (p.stderr or p.stdout).strip()[-600:]
    with open(report) as f:
        picked = [(i["metadata"]["name"], i["metadata"]["version"]) for i in json.load(f).get("install", [])]
    os.unlink(report)
    return [(n, v) for n, v in picked if _installed(n) != v], ""


def _requires(wheel: str) -> list[str]:
    """The requirement names a wheel declares that apply here (no extras)."""
    import zipfile

    from packaging.requirements import Requirement

    with zipfile.ZipFile(wheel) as z:
        meta = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
        lines = z.read(meta).decode(errors="replace").splitlines()
    out = []
    for ln in lines:
        if ln.startswith("Requires-Dist:"):
            r = Requirement(ln.split(":", 1)[1].strip())
            if not r.marker or r.marker.evaluate({"extra": ""}):
                out.append(r.name)
    return out


def _keep_tools(where: str, say: Callable[[str], None]) -> None:
    """Keep a wheel of each build tool a kept wheel needs at run time, at the version built with."""
    import shutil
    import tempfile

    need = {canon(n) for w in os.listdir(where) if w.endswith(".whl")
            for n in _requires(os.path.join(where, w)) if canon(n) in {canon(t) for t in BUILD_TOOLS}}
    for tool in sorted(need):
        ver = _installed(tool)
        if not ver or wheels(where, tool):
            continue
        tmp = tempfile.mkdtemp()
        p = _pip("download", "--no-deps", "--only-binary", ":all:", "-d", tmp, f"{tool}=={ver}")
        for f in os.listdir(tmp) if p.returncode == 0 else []:
            shutil.copy(os.path.join(tmp, f), where)
        if p.returncode != 0:
            say(f"could not keep {tool} {ver}, which a built package needs: {(p.stderr or p.stdout).strip()[-200:]}")
        shutil.rmtree(tmp, ignore_errors=True)


def _installed(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def compiler_mismatch() -> str:
    """Why this container's CUDA compiler cannot build for its torch ("" when it can, or has no compiler to
    ask): a CUDA extension must compile with the CUDA major.minor torch was built with."""
    try:
        import torch

        out = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=60).stdout
    except (ImportError, OSError, subprocess.SubprocessError):
        return ""
    found = re.search(r"release (\d+\.\d+)", out)
    if not found or not torch.version.cuda or found.group(1) == ".".join(torch.version.cuda.split(".")[:2]):
        return ""
    return (f"nvcc is CUDA {found.group(1)} and torch {torch.__version__} is built for CUDA {torch.version.cuda} "
            "(set the build image's CUDA to torch's)")


def build(root: str, packages: list[str], say: Callable[[str], None], refresh: bool = False) -> dict[str, Any]:
    """Build a wheel for each package not yet kept for this image (all of them with ``refresh``), at the newest
    release that installs against the image's exact versions, with every new dependency it needs; on a CPU
    container that has the CUDA compiler and the training image's packages. Returns ``{package: version or the
    reason it failed}``."""
    import shutil
    import tempfile

    mismatch = compiler_mismatch()
    if mismatch:
        say(f"cannot compile kernel packages here: {mismatch}")
        return {pkg: f"build failed: {mismatch}" for pkg in packages}
    where = cache_of(root)
    os.makedirs(where, exist_ok=True)
    cons = os.path.join(where, ".constraints.txt")
    with open(cons, "w") as f:
        f.write(pinned())
    # the system compiler: a standalone Python's sysconfig names the clang it was built with, which is not here
    env = {"CC": os.environ.get("CC", "gcc"), "CXX": os.environ.get("CXX", "g++"),
           "TORCH_CUDA_ARCH_LIST": os.environ.get("TORCH_CUDA_ARCH_LIST", ARCHS),
           "MAX_JOBS": os.environ.get("MAX_JOBS", str(max(1, (os.cpu_count() or 2) // 2)))}
    out: dict[str, Any] = {}
    for pkg in packages:
        dist = dist_of(pkg)
        kept = wheels(where, dist)
        if kept and not refresh:
            out[pkg] = os.path.basename(kept[-1]).split("-")[1]
            continue
        plan, err = resolve(dist, cons, env)
        if not err and not any(canon(n) == canon(dist) for n, _ in plan):
            err = f"pip found no release of {dist} to add"
        tmp = tempfile.mkdtemp()
        if not err:
            say(f"building {dist} for {image_key()}: " + ", ".join(f"{n} {v}" for n, v in plan)
                + " (once for this image; compiled packages take minutes)")
        for name, ver in [] if err else plan:
            # --no-build-isolation: a CUDA package compiles against the torch installed here, not a fresh one
            p = _pip("wheel", "--no-deps", "--no-build-isolation", "-w", tmp, f"{name}=={ver}", env=env,
                     timeout=3 * 3600)
            if p.returncode != 0:
                err = f"{name} {ver}: {(p.stderr or p.stdout).strip()[-600:]}"
                break
        if err:
            out[pkg] = f"build failed: {err}"
            say(f"could not build {dist}: runs keep the PyTorch fallback for {pkg}. {err[-300:]}")
        else:
            for f in os.listdir(tmp):
                if f.endswith(".whl"):
                    shutil.copy(os.path.join(tmp, f), where)
                    os.utime(os.path.join(where, f))  # newest last, for ``wheels``
            out[pkg] = dict((canon(n), v) for n, v in plan)[canon(dist)]
            say(f"built {dist} {out[pkg]} for {image_key()}")
        shutil.rmtree(tmp, ignore_errors=True)
    _keep_tools(where, say)
    return out


# ------------------------------------------------------------------ the server's record of what each model wants


def record_path(state_dir: str) -> str:
    return os.path.join(state_dir, "fastpath.json")


def known(state_dir: str, model: str, image: str) -> dict[str, Any] | None:
    """What an earlier check found for this model on this image, when every package it wants was built;
    None means check (and build) before the run."""
    import json

    try:
        with open(record_path(state_dir)) as f:
            seen = json.load(f).get(f"{model}|{image}")
    except (OSError, ValueError):
        return None
    if not seen or any(not isinstance(v, str) or v.startswith("build failed") for v in seen["built"].values()):
        return None
    return seen


def remember(state_dir: str, model: str, image: str, report: dict[str, Any]) -> None:
    import json
    import tempfile

    path = record_path(state_dir)
    try:
        with open(path) as f:
            seen = json.load(f)
    except (OSError, ValueError):
        seen = {}
    seen[f"{model}|{image}"] = report
    os.makedirs(state_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=state_dir, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(seen, f, indent=1)
    os.replace(tmp, path)


def said(report: dict[str, Any]) -> str:
    """One log line for a check: what the model can run on and what is built."""
    if not report.get("packages"):
        return f"{report.get('model_type') or 'this model'}: no optional kernel packages in its modeling code"
    return f"{report.get('model_type')}: fast paths on " + ", ".join(
        f"{p} {v if isinstance(v, str) and not v.startswith('build failed') else '(not built: PyTorch fallback)'}"
        for p, v in report["built"].items())
