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


def dist_of(package: str) -> str:
    return DIST.get(package, package.replace("_", "-"))


def canon(name: str) -> str:
    """A distribution name the way wheel files spell it (PEP 503, then "-" as "_")."""
    return re.sub(r"[-_.]+", "_", name).lower()


def wanted_in(sources: list[str]) -> list[str]:
    """The top-level packages these modeling sources can run their fast paths on."""
    return sorted({m.split(".")[0] for s in sources for m in FALLBACK.findall(s)})


def modeling_sources(model_id: str) -> tuple[str, list[str]]:
    """The model's type and the text of the modeling code it loads: transformers' own files for a built-in
    architecture, the repo's Python files for remote code."""
    import importlib.util
    from pathlib import Path

    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES, model_type_to_module_name

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    kind = getattr(cfg, "model_type", "") or ""
    files: list[Path] = []
    if kind in CONFIG_MAPPING_NAMES:
        spec = importlib.util.find_spec(f"transformers.models.{model_type_to_module_name(kind)}")
        for where in (spec.submodule_search_locations or []) if spec else []:
            files += sorted(Path(where).glob("modeling_*.py"))
    if getattr(cfg, "auto_map", None):  # remote code: the repo's own modeling files
        from huggingface_hub import snapshot_download

        files += sorted(Path(snapshot_download(model_id, allow_patterns=["*.py"])).glob("*.py"))
    return kind, [f.read_text(errors="replace") for f in files]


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
    """The installed version of the distribution that provides import name ``package``, when it imports."""
    import importlib
    from importlib.metadata import PackageNotFoundError, packages_distributions, version

    try:
        importlib.import_module(package)
    except Exception:  # noqa: BLE001 - a missing package and a broken build both mean the slow path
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
    env = {"TORCH_CUDA_ARCH_LIST": os.environ.get("TORCH_CUDA_ARCH_LIST", ARCHS),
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
