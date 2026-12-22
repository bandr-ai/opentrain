"""Workspaces and the verifier: the one place a task's code is checked out and judged.

A workspace is the task's repo exported at its base commit into a temp folder, as a fresh repository
with one commit and no history (so the answer cannot be read from ``git log``). Nothing touches the
user's own checkout. The verifier overlays the task's test files (as
they stood at the reference commit) and runs the test command. The verdict comes from the exit
code alone, so no model, and no runner, grades its own work.

Locally this is a light sandbox: the code runs as the user. Harbor/Docker execution of the same
task folder is the isolated path (``opentrain lint --harbor``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from opentrain.data.tasks import Task


class WorkspaceError(RuntimeError):
    pass


SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|COOKIE|SESSION|AUTH|PRIVATE)",
                         re.IGNORECASE)
SECRET_PREFIX = ("AWS_", "GH_", "GITHUB_", "ANTHROPIC", "OPENAI", "RUNPOD", "FIREWORKS", "TINKER", "AZURE_",
                 "OPENTRAIN_SERVE", "CLAUDE_CODE_OAUTH")


_HOST_PYTHON = {"VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME", "CONDA_PREFIX", "CONDA_DEFAULT_ENV"}
"""OpenTrain's own Python environment: a box's tests must use the repo's, never the one OpenTrain runs in."""


def box_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """The environment code in a box runs with (the agent's shell, the verifier): the person's own, minus
    anything that looks like a credential (keys, tokens, cloud logins). Tests and builds get PATH, HOME,
    language and tool settings; they never get the keys to the person's accounts."""
    env = {k: v for k, v in os.environ.items()
           if not SECRET_NAME.search(k) and not k.upper().startswith(SECRET_PREFIX) and k not in _HOST_PYTHON}
    env.update(extra or {})
    return env


ENV_DIRS = (".venv", "venv", "node_modules", ".tox", "vendor/bundle")
"""Untracked dependency folders a task's tests need but a fresh worktree lacks. They are linked
from the main clone, read-only in spirit: an attempt that changes dependencies changes them for
the user too, so the agent's prompt says not to install packages."""

@dataclass(frozen=True)
class Verdict:
    passed: bool
    exit_code: int | None
    seconds: float
    output: str
    """The tail of the test output. Never shown to the trainer for held-out tasks."""
    timed_out: bool = False
    over_memory: bool = False
    """Killed for using more than ``MEMORY_MB`` (all its processes together)."""
    tests: dict[str, str] | None = None
    """Per-test outcomes of a pytest run (node id -> ``passed``, ``failed``, ``error``, ...), read from its
    short summary; None when the command is not pytest or printed no summary."""
    setup: dict[str, str] = field(default_factory=dict)
    """What the box did to its environment before the run, by project folder (``prepare_env``)."""


def _git(repo: str | Path, *args: str, check: bool = True, input: str | None = None) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, input=input)
    if check and out.returncode != 0:
        raise WorkspaceError(f"git {' '.join(args[:3])}: {out.stderr.strip()[:500]}")
    return out.stdout


@contextlib.contextmanager
def checkout(task: Task, keep: bool = False, setup: dict[str, str] | None = None,
             root: Path | None = None) -> Iterator[Path]:
    """A throwaway copy of the task's repo at ``base_commit``, with no history.

    The files at the base commit are exported (``git archive``) into a new repository holding one
    commit. A worktree of the real repo would share its whole history, and the answer is in it: ``git
    log --all`` lists the very commit the task was made from and ``git show`` prints its diff. Here
    the only commit is the starting point, so ``git diff`` still shows what an attempt changed.
    ``setup``, when given, is filled with what ``prepare_env`` did; ``root``: the folder the temp folder goes
    in (the system's temp folder by default).
    """
    if not Path(task.repo).is_dir():
        raise WorkspaceError(f"repo {task.repo} is not on this machine")
    tmp = Path(tempfile.mkdtemp(prefix=f"ot-{task.task_id[:12]}-", dir=root))
    ws = tmp / "repo"
    try:
        export(task.repo, task.base_commit, ws)
        if task.start_patch:
            apply_start(ws, task.start_patch)
        done = prepare_env(Path(task.repo), ws, python="venv/bin/python" in (task.test_command or ""))
        if setup is not None:
            setup.update(done)
        yield ws
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)


def export(repo: str | Path, commit: str, dest: Path) -> None:
    """The tree at ``commit`` as a fresh one-commit repository at ``dest`` (no remotes, no history).

    Files are written with ``read-tree`` + ``checkout-index`` into a private index, not ``git archive``:
    archive leaves out anything marked ``export-ignore`` in ``.gitattributes``, which is often the tests."""
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="ot-index-") as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
        for args in (["read-tree", commit], ["checkout-index", "-a", "-f", f"--prefix={dest}/"]):
            r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env)
            if r.returncode != 0:
                raise WorkspaceError(f"could not export {commit[:10]}: {r.stderr.strip()[:300]}")
    ident = ["-c", "user.name=opentrain", "-c", "user.email=opentrain@localhost", "-c", "commit.gpgsign=false",
             "-c", "core.hooksPath=/dev/null"]
    _git(dest, "init", "-q", "-b", "main")
    # A one-commit throwaway repo: no background auto-gc or maintenance. Committing a big tree (opentrain's)
    # starts a detached `git gc --auto` that is still writing into .git when the folder is deleted
    # ("Directory not empty", 11 commits lost in the Dec 10 mining run).
    for key, value in (("gc.auto", "0"), ("gc.autoDetach", "false"), ("maintenance.auto", "false")):
        _git(dest, "config", key, value)
    _git(dest, "add", "-A", "-f")
    _git(dest, *ident, "commit", "-q", "--no-verify", "--allow-empty", "-m", "start")


def apply_start(ws: Path, patch: str) -> None:
    """Put a generated task's starting change in place and fold it into the one starting commit."""
    r = subprocess.run(["git", "-C", str(ws), "apply", "--whitespace=nowarn", "-"], input=patch, capture_output=True,
                       text=True)
    if r.returncode != 0:
        raise WorkspaceError(f"the task's start patch does not apply: {r.stderr.strip()[:300]}")
    ident = ["-c", "user.name=opentrain", "-c", "user.email=opentrain@localhost", "-c", "commit.gpgsign=false",
             "-c", "core.hooksPath=/dev/null"]
    _git(ws, "add", "-A", "-f")
    _git(ws, *ident, "commit", "-q", "--no-verify", "--amend", "-m", "start")


def env_dirs(repo: Path, depth: int = 3) -> list[str]:
    """Dependency folders anywhere in the top few levels (monorepos keep ``web/node_modules``,
    ``api/.venv``), never looking inside one, nor inside ``.git``."""
    names = {Path(r).name for r in ENV_DIRS}
    found: list[str] = [r for r in ENV_DIRS if "/" in r and (repo / r).is_dir()]

    def walk(d: Path, level: int) -> None:
        try:
            children = sorted(c for c in d.iterdir() if c.is_dir() and not c.is_symlink())
        except OSError:
            return
        for c in children:
            if c.name in names:
                found.append(str(c.relative_to(repo)))
            elif level < depth and c.name != ".git" and not c.name.startswith("."):
                walk(c, level + 1)

    walk(repo, 1)
    return found


def link_env(repo: Path, ws: Path, skip: set[str] | None = None) -> list[str]:
    """Link the main clone's dependency folders into the worktree, where git does not track them.
    ``skip``: folders the box builds itself instead (``prepare_env``)."""
    linked = []
    for rel in env_dirs(repo):
        if skip and rel in skip:
            continue
        src, dest = repo / rel, ws / rel
        if src.is_dir() and not dest.exists() and dest.parent.is_dir():
            tracked = subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", rel],
                                     capture_output=True).returncode == 0
            if not tracked:
                dest.parent.mkdir(parents=True, exist_ok=True)
                _box_copy(src, dest)
                linked.append(rel)
    return linked


ENV_CACHE = Path(tempfile.gettempdir()) / "opentrain-envcache"

LOCKS = {"pnpm-lock.yaml": ["pnpm", "install", "--frozen-lockfile", "--ignore-scripts", "--prefer-offline"],
         "package-lock.json": ["npm", "ci", "--ignore-scripts", "--prefer-offline", "--no-audit", "--no-fund"],
         "yarn.lock": ["yarn", "install", "--frozen-lockfile", "--ignore-scripts"],
         "bun.lockb": ["bun", "install", "--frozen-lockfile"], "bun.lock": ["bun", "install", "--frozen-lockfile"]}
_env_locks: dict[str, threading.Lock] = {}


def _project_dirs(ws: Path, marker: str, depth: int = 3) -> list[str]:
    """Folders (relative, "" for the root) in the top few levels of ``ws`` that hold ``marker``."""
    out = []
    for p in sorted(q for d in range(depth + 1) for q in ws.glob("/".join(["*"] * d + [marker]))):
        rel = str(p.parent.relative_to(ws))
        if not any(part in ENV_DIRS or part.startswith(".") for part in Path(rel).parts):
            out.append("" if rel == "." else rel)
    return list(dict.fromkeys(out))


def prepare_env(repo: Path, ws: Path, timeout: float = 900, python: bool = False) -> dict[str, str]:
    """Make the box able to run its tests, the way a per-repo image would (built once, reused).

    - A uv project (``uv.lock``) gets its own ``.venv`` in the box: its dependencies synced once per repo and
      lockfile into OpenTrain's cache (``uv_cache``), cloned in, then ``uv sync`` installs the project itself.
      The extras that hold pytest and the dev group come with it, so it is complete even when the person's
      own venv was synced without the test tools.

    Returns what was done per project folder: the exact command, or why it failed (recorded on the task, so a
    rejection for the environment can name the missing piece).
    - A JavaScript project with a lockfile and no ``node_modules`` in the person's clone gets one
      installed once per lockfile into OpenTrain's cache and cloned into each box.
    - A Python project with no venv of its own (no ``.venv``/``venv`` in the person's clone and no
      ``uv.lock``) gets one, when ``python`` asks for it (the test command runs ``.venv/bin/python``):
      built once per set of manifests from the project's own declared dependencies plus pytest, kept in
      OpenTrain's cache and cloned into each box. Never the machine's bare ``python3``, which has none of
      the project's dependencies.
    - Everything else links the main clone's dependency folders, as before.
    """
    done: dict[str, str] = {}
    uv_dirs = _project_dirs(ws, "uv.lock") if shutil.which("uv") else []
    skip = {f"{d}/{v}" if d else v for d in uv_dirs for v in (".venv", "venv")}
    link_env(repo, ws, skip=skip)
    for d in uv_dirs:
        cmd = uv_sync_command(ws / d, repo / d)
        built, why = uv_cache(repo, ws / d, cmd, timeout)
        if built is not None:
            _box_copy(built, ws / d / ".venv")
            _relink_venv(ws / d / ".venv", built)
            # the cached env has every dependency; this installs the project (and workspace members) from the box
            r = _run(cmd, ws / d, timeout, {"UV_PROJECT_ENVIRONMENT": ".venv"})
            if r.returncode == 0:
                done[d or "."] = " ".join(cmd)
                continue
            why = (r.stderr or r.stdout).strip() + " (installing the project; its dependencies are in place)"
        done[d or "."] = f"`{' '.join(cmd)}` failed: {why.strip()[-300:]}"
        own = repo / d / ".venv"
        if own.is_dir() and not (ws / d / ".venv").exists():  # fall back to a copy of the person's own venv
            _box_copy(own, ws / d / ".venv")
            done[d or "."] += "; using a copy of the repo's own .venv"
    if python:
        for d in _python_projects(ws):
            if d in uv_dirs or any((ws / d / v).exists() for v in (".venv", "venv")):
                continue
            built, why = python_cache(ws / d, timeout)
            if built is None:
                done[d or "."] = f"python env from the project's manifests failed: {why}"
                continue
            _box_copy(built, ws / d / ".venv")
            _relink_venv(ws / d / ".venv", built)
            _add_source_paths(ws / d)
            done[d or "."] = "python env from the project's manifests (uv venv + uv pip install of its declared deps)"
    for lock, cmd in LOCKS.items():
        for d in _project_dirs(ws, lock):
            dest = ws / d / "node_modules"
            if dest.exists() or not shutil.which(cmd[0]) or not (ws / d / "package.json").is_file():
                continue
            built, why = node_cache(ws / d, lock, cmd, timeout)
            if built is not None:
                _box_copy(built, dest)
                done[d or "."] = " ".join(cmd)
            else:
                done[d or "."] = f"`{' '.join(cmd)}` failed: {why.strip()[-300:]}"
    return done


def uv_sync_command(project: Path, own: Path | None = None) -> list[str]:
    """How a uv project's environment is made, here and in its container (``envs.detect``): ``uv sync`` from
    the lockfile with the extras that hold pytest, on the Python the person's own venv uses (so wheels exist
    for it)."""
    extras = _pytest_extras(project / "pyproject.toml")
    cmd = ["uv", "sync", "--frozen", "--quiet", *[x for e in extras for x in ("--extra", e)]]
    cfg = (own / ".venv" / "pyvenv.cfg") if own is not None else None
    if cfg is not None and cfg.is_file():
        ver = re.search(r"^version(?:_info)?\s*=\s*(\d+\.\d+)", cfg.read_text(), re.M)
        if ver:
            cmd += ["--python", ver.group(1)]
    return cmd


def uv_cache(repo: Path, project: Path, cmd: list[str], timeout: float) -> tuple[Path | None, str]:
    """A uv project's dependencies, synced once per repo and lockfile (and sync command) into OpenTrain's
    cache and cloned into every box of that repo: every task of a commit range that shares a lockfile shares
    one environment, and a sync that fails is tried once, not once per box. The project itself and its
    workspace members are left out (each box installs its own); path dependencies are copied in, not linked
    to the first box. (path, "") or (None, why it could not be built)."""
    from opentrain.data.tasks import repo_identity

    blob = repo_identity(str(repo)).encode() + " ".join(cmd).encode()
    for f in ("pyproject.toml", "uv.lock", ".python-version"):
        if (project / f).is_file():
            blob += b"|" + (project / f).read_bytes()
    key = hashlib.sha256(blob).hexdigest()[:16]

    def build(home: Path) -> str | None:
        r = _run([*cmd, "--no-install-workspace", "--no-editable"], project, timeout,
                 {"UV_PROJECT_ENVIRONMENT": str(home / ".venv")})
        if r.returncode != 0:
            return f"$ {' '.join(cmd)}\n{r.stdout}{r.stderr}"
        return None

    return _cached_build(f"uv-{key}", ".venv", build)


def _run(cmd: list[str], cwd: Path, timeout: float, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                              env={**os.environ, **(env or {})})
    except (subprocess.TimeoutExpired, OSError) as exc:
        return subprocess.CompletedProcess(cmd, 1, "", f"{type(exc).__name__}: {exc}")


def _relink_venv(venv: Path, built: Path) -> None:
    """Point a copied venv's scripts at the copy: their ``#!`` line names the venv they were installed in, so
    ``.venv/bin/pytest`` in a box would otherwise run the cached venv's Python and miss what the box adds."""
    old, new = str(built).encode(), str(venv).encode()
    for f in (venv / "bin").glob("*"):
        try:
            if f.is_symlink() or not f.is_file() or f.stat().st_size > 64_000:
                continue
            data = f.read_bytes()
        except OSError:
            continue
        if old in data[:1024]:
            mode = f.stat().st_mode
            f.unlink()  # a clone shares blocks with the cache until written: write a new file, never into it
            f.write_bytes(data.replace(old, new))
            f.chmod(mode)


PY_MANIFESTS = ("pyproject.toml", "setup.py", "setup.cfg", "requirements.txt")
_TEST_GROUPS = ("dev", "test", "tests", "testing")


def _python_projects(ws: Path) -> list[str]:
    out: list[str] = []
    for m in PY_MANIFESTS:
        out += _project_dirs(ws, m)
    return sorted(dict.fromkeys(out), key=lambda d: (d.count("/"), d))


def python_requirements(project: Path) -> tuple[list[str], list[Path], str | None]:
    """(requirement specs, requirement files, python version) a project declares for running its tests:
    its dependencies, the extras and dependency groups that hold its test tools, Poetry's main and dev
    dependencies, ``install_requires`` from setup.py/setup.cfg, and ``requirements*.txt`` files.
    The project itself is not installed: the box's own source is put on the path instead."""
    import ast
    import configparser
    import tomllib

    specs: list[str] = []
    version: str | None = None
    pp = project / "pyproject.toml"
    if pp.is_file():
        try:
            doc = tomllib.loads(pp.read_text())
        except (ValueError, OSError):
            doc = {}
        proj = doc.get("project") or {}
        specs += [str(d) for d in proj.get("dependencies") or []]
        version = proj.get("requires-python")
        for name, deps in (proj.get("optional-dependencies") or {}).items():
            if name in _TEST_GROUPS or any(str(d).lower().startswith("pytest") for d in deps):
                specs += [str(d) for d in deps]
        for name, deps in (doc.get("dependency-groups") or {}).items():
            if name in _TEST_GROUPS:
                specs += [str(d) for d in deps if isinstance(d, str)]
        poetry = (doc.get("tool") or {}).get("poetry") or {}
        groups = [poetry.get("dependencies") or {}, poetry.get("dev-dependencies") or {}]
        groups += [((poetry.get("group") or {}).get(g) or {}).get("dependencies") or {} for g in _TEST_GROUPS]
        for deps in groups:
            for name, spec in deps.items():
                if name.lower() == "python":
                    version = version or (spec if isinstance(spec, str) else None)
                elif not (isinstance(spec, dict) and ("path" in spec or "git" in spec)):
                    specs.append(name)
    cfg = project / "setup.cfg"
    if cfg.is_file():
        cp = configparser.ConfigParser()
        try:
            cp.read_string(cfg.read_text())
            specs += [x.strip() for x in cp.get("options", "install_requires", fallback="").splitlines() if x.strip()]
        except (configparser.Error, OSError):
            pass
    setup = project / "setup.py"
    if setup.is_file():
        try:
            for node in ast.walk(ast.parse(setup.read_text())):
                if isinstance(node, ast.keyword) and node.arg in ("install_requires", "tests_require"):
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        specs += [e.value for e in node.value.elts if isinstance(e, ast.Constant)
                                  and isinstance(e.value, str)]
        except (SyntaxError, OSError, ValueError):
            pass
    files = sorted(p for p in project.glob("requirements*.txt") if p.is_file())
    pv = project / ".python-version"
    if pv.is_file() and pv.read_text().strip():
        version = pv.read_text().strip().splitlines()[0]
    specs = [x for x in dict.fromkeys(specs) if x and not x.startswith(("-e", "file:", "."))]
    return specs, files, version


def _py_request(version: str | None) -> str | None:
    """A uv --python request from requires-python or .python-version (">=3.10,<4" -> ">=3.10")."""
    if not version:
        return None
    v = version.split(",")[0].strip().lstrip("^~=")
    m = re.match(r"(>=|>)?\s*(\d+\.\d+)", v)
    if not m:
        return None
    return f">={m.group(2)}" if m.group(1) or version.strip().startswith(("^", "~")) else m.group(2)


def python_cache(project: Path, timeout: float) -> tuple[Path | None, str]:
    """A venv with the project's declared dependencies and pytest, built once per set of manifests and
    kept in OpenTrain's cache; (its path, "") or (None, why it could not be built)."""
    specs, files, version = python_requirements(project)
    blob = "\n".join(sorted(specs)).encode() + b"|" + (version or "").encode()
    for f in files:
        blob += f.read_bytes()
    key = hashlib.sha256(blob).hexdigest()[:16]

    def build(home: Path) -> str | None:
        venv = home / ".venv"
        uv = shutil.which("uv")
        steps: list[list[str]] = []
        if uv:
            req = _py_request(version)
            steps.append([uv, "venv", "--quiet", *(["--python", req] if req else []), str(venv)])
            pip = [uv, "pip", "install", "--quiet", "--python", str(venv / "bin" / "python")]
        else:
            steps.append([shutil.which("python3") or "python3", "-m", "venv", str(venv)])
            pip = [str(venv / "bin" / "python"), "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
        steps.append([*pip, "pytest", *specs, *[x for f in files for x in ("-r", str(f))]])
        log = ""
        for cmd in steps:
            try:
                r = subprocess.run(cmd, cwd=project, capture_output=True, text=True, timeout=timeout,
                                   env={**os.environ, "CI": "1"})
            except (subprocess.TimeoutExpired, OSError) as exc:
                r = subprocess.CompletedProcess(cmd, 1, "", f"{type(exc).__name__}: {exc}")
            log += f"$ {' '.join(cmd[:4])} ...\n{r.stdout}{r.stderr}"
            if r.returncode != 0:
                if cmd is steps[-1] and len(specs) + len(files):  # pytest alone still runs dependency-free tests
                    r2 = subprocess.run([*pip, "pytest"], cwd=project, capture_output=True, text=True,
                                        timeout=timeout)
                    if r2.returncode == 0:
                        (home / "partial").write_text(log[-4000:])
                        break
                return log
        return None

    def ready(venv: Path) -> bool:
        # Temporary directory cleanup can remove package files while leaving .ok.
        return (venv / "bin/python").is_file() and any(
            venv.glob("lib/python*/site-packages/pytest/__main__.py"))

    built, why = _cached_build(f"py-{key}", ".venv", build, valid=ready)
    return built, why[-300:]


def _add_source_paths(project: Path) -> None:
    """Put the box's own source on the copied venv's path (``src/`` layouts, monorepo subfolders): the
    project is never installed into the cached venv, so the code under test is always the box's."""
    for sp in (project / ".venv" / "lib").glob("python*/site-packages"):
        paths = [str(p) for p in (project / "src", project) if p.is_dir()]
        (sp / "_opentrain_box.pth").write_text("\n".join(paths) + "\n")


def pytest_extras(pyproject_text: str) -> list[str]:
    """The optional-dependency extras that bring pytest (``[project.optional-dependencies] dev = [pytest]``);
    the dev dependency group comes with ``uv sync`` already."""
    import tomllib

    try:
        doc = tomllib.loads(pyproject_text)
    except ValueError:
        return []
    extras = (doc.get("project") or {}).get("optional-dependencies") or {}
    return [k for k, deps in extras.items() if any(str(d).lower().startswith("pytest") for d in deps)]


def _pytest_extras(pyproject: Path) -> list[str]:
    try:
        return pytest_extras(pyproject.read_text())
    except OSError:
        return []


def node_cache(project: Path, lock: str, cmd: list[str], timeout: float) -> tuple[Path | None, str]:
    """``node_modules`` installed once for this package.json + lockfile, kept in OpenTrain's cache;
    (its path, "") or (None, why it could not be built)."""
    key = hashlib.sha256((project / "package.json").read_bytes() + (project / lock).read_bytes()).hexdigest()[:16]

    def build(home: Path) -> str | None:
        for f in ("package.json", lock, ".npmrc"):
            if (project / f).is_file():
                shutil.copy2(project / f, home / f)
        try:
            r = subprocess.run(cmd, cwd=home, capture_output=True, text=True, timeout=timeout,
                               env={**os.environ, "CI": "1"})
        except subprocess.TimeoutExpired:
            return f"{cmd[0]} install timed out after {timeout:g}s"
        if r.returncode != 0 or not (home / "node_modules").is_dir():
            return r.stdout + r.stderr or f"{cmd[0]} install made no node_modules"
        return None

    return _cached_build(f"node-{key}", "node_modules", build)


def _cached_build(name: str, product: str, build: Callable[[Path], str | None], *,
                  valid: Callable[[Path], bool] | None = None) -> tuple[Path | None, str]:
    """``<cache>/<name>/<product>``, built once by ``build(home)`` (None on success, else its log) across
    threads and processes. A failed build is remembered for an hour, so each new box does not repeat a long
    failing install; ``(path, "")`` or ``(None, why)``."""
    import fcntl

    home = ENV_CACHE / name
    ENV_CACHE.mkdir(parents=True, exist_ok=True)
    with _env_locks.setdefault(name, threading.Lock()), open(ENV_CACHE / f"{name}.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if (home / ".ok").exists() and (valid is None or valid(home / product)):
            return home / product, ""
        failed = home / ".failed"
        if failed.exists() and time.time() - failed.stat().st_mtime < 3600:
            return None, failed.read_text()
        shutil.rmtree(home, ignore_errors=True)
        home.mkdir(parents=True)
        err = build(home)
        if err is None and valid is not None and not valid(home / product):
            err = "Incomplete environment after installation"
        if err is not None:
            failed.write_text(err[-4000:])
            return None, err
        (home / ".ok").write_text("")
        return home / product, ""


def _box_copy(src: Path, dest: Path) -> None:
    """The box's own copy-on-write copy of a dependency folder (APFS clones: ~3 s for 12k files).

    Each box gets its own, so a test run or an attempt that writes into ``node_modules`` (a ``.vite``
    cache, an install) cannot damage the folder for the next box or for the person. Where no clone can
    be made, the folder is linked as before."""
    if not _clone_tree(src, dest):  # never a link back to the person's own folder
        shutil.copytree(src, dest, symlinks=True)


def _clone_tree(src: Path, dest: Path) -> bool:
    """Copy-on-write clone (APFS clonefile, or reflink/hardlinks on Linux): fast, and a write or
    delete in the clone never reaches the source."""
    import platform

    # copy-on-write clones only: hardlinks (cp -al) would let a box write into the person's own files
    cmds = ([["cp", "-c", "-R", str(src), str(dest)]] if platform.system() == "Darwin"
            else [["cp", "-a", "--reflink=always", str(src), str(dest)]])
    for cmd in cmds:
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            return True
        shutil.rmtree(dest, ignore_errors=True)
    return False


def diff(workspace: Path, exclude: tuple[str, ...] = ()) -> str:
    """Everything changed in the workspace since its base commit, new files included."""
    _git(workspace, "add", "-A", "-N")
    args = ["diff", "--binary", "HEAD", "--", "."]
    args += [f":(exclude){p}" for p in exclude]
    return _git(workspace, *args)


def apply_patch(workspace: Path, patch: str) -> None:
    if not patch.strip():
        return
    out = subprocess.run(["git", "-C", str(workspace), "apply", "--whitespace=nowarn", "-"],
                         input=patch, capture_output=True, text=True)
    if out.returncode != 0:
        raise WorkspaceError(f"patch does not apply: {out.stderr.strip()[:500]}")


def reference_patch(task: Task) -> str:
    """The reference answer: base..reference, test files left out (the verifier brings its own)."""
    args = ["diff", "--binary", task.base_commit, task.reference_commit, "--", "."]
    args += [f":(exclude){p}" for p in task.test_files]
    return _git(task.repo, *args)


TEST_CONFIG = re.compile(
    r"(^|/)(conftest\.py|pytest\.ini|tox\.ini|setup\.cfg|\.coveragerc|noxfile\.py|\.rspec|phpunit\.xml(\.dist)?"
    r"|(jest|vitest|playwright|karma|cypress)\.config\.[cm]?[jt]s|vitest\.workspace\.[jt]s|\.mocharc\.[a-z]+)$"
)
"""Files that decide how tests run. An attempt that edits one could make every test pass without
doing the work, so they are always put back as they stood at the reference before grading.
Known gap: test settings inside ``pyproject.toml`` or ``package.json`` are not restored, because
real solutions legitimately change those files."""


def _names(cmd: list[str], input: str | None = None) -> str:
    """A git command's output with any file name in it readable, whatever bytes it holds."""
    r = subprocess.run(["git", *cmd], capture_output=True, text=True, input=input, errors="surrogateescape")
    if r.returncode != 0:
        raise WorkspaceError(f"git {' '.join(cmd[2:4])}: {r.stderr.strip()[:300]}")
    return r.stdout


def tree(repo: str | Path, commit: str) -> dict[str, tuple[str, str]]:
    """Every file at ``commit``: path -> (mode, blob id)."""
    out = {}
    for row in _names(["-C", str(repo), "ls-tree", "-r", "-z", "--full-tree", commit]).split("\0"):
        head, _, rel = row.partition("\t")
        if rel:
            mode, _, blob = head.split()
            out[rel] = (mode, blob)
    return out


def _dependency(rel: str) -> bool:
    return any(f"/{rel}/".find(f"/{d}/") >= 0 for d in (*ENV_DIRS, ".git"))


def _changed_tests(task: Task, workspace: Path) -> list[str]:
    """The files in ``workspace`` the grader puts back: test settings that are not as they stood at the reference, and
    test files the attempt edited, added or deleted. Read from the files themselves against the task's own commits,
    never from the workspace's git: an attempt owns that repository, and ``git status`` there does not mention a file
    it committed or ignored."""
    from opentrain.data.bench.gitstate import TEST_FILE

    def graders(rel: str) -> bool:
        return not _dependency(rel) and "\n" not in rel and bool(TEST_FILE.search(rel) or TEST_CONFIG.search(rel))

    want = {rel: v for rel, v in tree(task.repo, task.base_commit).items() if graders(rel) and not TEST_CONFIG.search(rel)}
    want |= {rel: v for rel, v in tree(task.repo, task.reference_commit).items()
             if graders(rel) and TEST_CONFIG.search(rel)}
    found: list[str] = []
    for top, dirs, files in os.walk(workspace):
        here = Path(top).relative_to(workspace)
        dirs[:] = [d for d in dirs if not _dependency((here / d).as_posix())]
        links = [d for d in dirs if (Path(top) / d).is_symlink()]  # a linked folder is one entry, as git has it
        found += [rel for f in [*files, *links] if graders(rel := (here / f).as_posix())]
    linked = {rel for rel in found if (workspace / rel).is_symlink()}
    plain = [rel for rel in found if rel not in linked]
    # hashed as git would store them (line endings, large-file filters): a file only checked out differently is no change.
    # By the task repo's git settings, not the workspace's: a filter is a command, and the attempt could name its own
    # there, run here outside the sandbox and free to say a rigged file reads as the original
    own = _names(["-C", str(task.repo), "rev-parse", "--absolute-git-dir"]).strip()
    ids = _names(["-C", str(workspace), f"--git-dir={own}", f"--work-tree={workspace}", "hash-object", "--stdin-paths"],
                 "".join(f"{p}\n" for p in plain)).split()
    now = dict(zip(plain, ids, strict=True))
    for rel in linked:
        same = want.get(rel, ("", ""))[0] == "120000" and os.readlink(workspace / rel) == _names(
            ["-C", str(task.repo), "cat-file", "blob", want[rel][1]])
        now[rel] = want[rel][1] if same else ""
    return sorted(rel for rel in {*now, *want} if now.get(rel) != want.get(rel, ("", None))[1])


def overlay_tests(task: Task, workspace: Path) -> None:
    """Put the task's test files in place, exactly as they stood at the reference commit, and undo
    any change the attempt made to other test files or to test configuration."""
    protected = [p for p in _changed_tests(task, workspace) if p not in task.test_files]
    for rel in [*task.test_files, *protected]:
        dest = workspace / rel
        content = subprocess.run(["git", "-C", task.repo, "show", f"{task.reference_commit}:{rel}"],
                                 capture_output=True)
        emptied = rel in task.test_files and not content.stdout.strip()
        if dest.is_symlink():  # written through, a link would change what it points at
            dest.unlink()
        if content.returncode != 0 or emptied:  # deleted, or emptied, at the reference
            if dest.is_file():
                dest.unlink()  # deleted (or never present) at the reference
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content.stdout)


PYTEST_REPORT = "-rfEsxXp"
"""Added to every pytest run (``PYTEST_ADDOPTS``): its short summary then lists each test's outcome
(``PASSED``/``FAILED``/``ERROR`` and the node id), which the controls and the grade read. No output of
passing tests is added."""
_IS_PYTEST = re.compile(r"(?<![\w-])(py\.?test)(?![\w-])")
_SUMMARY = re.compile(r"^(PASSED|FAILED|ERROR|XFAIL|XPASS) (\S+?::[^\s\[]*(?:\[.*?\])?|\S+)(?: - (.*))?$", re.M)
_IMPORT_FAIL = re.compile(r"^(ImportError|ModuleNotFoundError)\b")


def is_pytest(command: str | None) -> bool:
    return bool(_IS_PYTEST.search(command or ""))


def pytest_outcomes(output: str) -> dict[str, str] | None:
    """Each test's outcome from a pytest short summary: ``passed``, ``failed`` (an assertion or other error in
    the test body), ``error`` (setup/teardown errors, a whole file that failed to collect, and failures that
    are only an ImportError: the test never got to check behaviour), ``xfailed``, ``xpassed``. None when there
    is no summary to read."""
    out: dict[str, str] = {}
    failed: set[str] = set()  # pytest lists a test as failed or passed, never both: a second word is not pytest's
    for m in _SUMMARY.finditer(output or ""):
        word, node, msg = m.group(1), m.group(2).strip(), (m.group(3) or "").strip()
        if word == "FAILED" and "::" in node and not _IMPORT_FAIL.match(msg):
            out[node] = "failed"
            failed.add(node)
        elif word in ("FAILED", "ERROR"):
            out.setdefault(node, "error")
        elif node not in failed:
            out[node] = {"PASSED": "passed", "XFAIL": "xfailed", "XPASS": "xpassed"}[word]
    return out or None


def missing_tests(tests: dict[str, str] | None, fail_to_pass: tuple[str, ...], pass_to_pass: tuple[str, ...]) -> list[str]:
    """The fail-to-pass and pass-to-pass tests that did not pass (all of them when no outcomes were read)."""
    want = [*fail_to_pass, *pass_to_pass]
    return [t for t in want if (tests or {}).get(t) != "passed"]


def _passed_lines_dropped(output: str, tests: dict[str, str] | None) -> str:
    """The output without its ``PASSED <test>`` lines (a long list that would push the failures out of the
    kept tail)."""
    if not tests:
        return output
    kept = [ln for ln in output.splitlines(keepends=True) if not ln.startswith("PASSED ")]
    n = sum(1 for v in tests.values() if v == "passed")
    return "".join(kept) + (f"({n} PASSED lines left out)\n" if n else "")


def run_box(command: str, workspace: Path, env: dict[str, str], timeout: float,
            capped: bool = True) -> tuple[int | None, str, bool, bool]:
    """Run ``command`` over an attempt's work, which it may execute: in the sandbox, away from OpenTrain's server,
    and stopped at ``timeout`` and, when ``capped``, past ``MEMORY_MB``. ``(exit code, output, timed out, over memory)``; no code when it was
    stopped. ``env``: from ``box_env``, so it holds none of the person's keys."""
    from opentrain.kernel.sandbox import wrap

    proc = subprocess.Popen(wrap(["bash", "-c", command], server=False), cwd=workspace, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    out, timed_out, over_memory = _watch(proc, timeout, capped)
    return None if (timed_out or over_memory) else proc.returncode, out or "", timed_out, over_memory


def run_tests(task: Task, workspace: Path, timeout: float = 900) -> Verdict:
    """Run the task's tests in ``workspace``. The verdict is the exit code, except for a pytest task whose
    controls recorded its fail-to-pass and pass-to-pass tests: then it passes when every one of those passes
    (SWE-bench's rule), whatever else the run does."""
    from opentrain.evals.judge import is_judged, verdict

    if is_judged(task.test_command):  # no tests in the repo: checks plus a judge (opentrain.evals.judge)
        return verdict(task, workspace, timeout)
    overlay_tests(task, workspace)
    start = time.monotonic()
    env = box_env({"CI": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    pytest = is_pytest(task.test_command)
    if pytest:
        env["PYTEST_ADDOPTS"] = f"{env.get('PYTEST_ADDOPTS', '')} {PYTEST_REPORT}".strip()
    # A linked .venv may hold an editable install pointing at the main clone. Putting the
    # worktree's own source first makes the tests import the code under test, not the user's copy.
    own = [str(p) for p in (workspace / "src", workspace) if p.is_dir()]
    env["PYTHONPATH"] = os.pathsep.join(own + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    code, out, timed_out, over_memory = run_box(task.test_command, workspace, env, timeout)
    secs = time.monotonic() - start
    tests = pytest_outcomes(out) if pytest else None
    out = _passed_lines_dropped(out or "", tests)
    passed = code == 0
    if task.fail_to_pass and code is not None:
        missing = missing_tests(tests, task.fail_to_pass, task.pass_to_pass)
        passed = not missing
        out += (f"\ngraded on {len(task.fail_to_pass)} fail-to-pass and {len(task.pass_to_pass)} pass-to-pass tests: "
                + (f"{len(missing)} did not pass ({', '.join(missing[:5])})" if missing else "all passed") + "\n")
    return Verdict(passed, code, round(secs, 2), out[-4000:], timed_out, over_memory, tests)


MEMORY_MB = int(os.environ.get("OPENTRAIN_TEST_MEMORY_MB", "2048"))
"""Most a test run may use, all its processes together. A broken version of the code (the commit's
parent, a partial fix) can make a test loop or pile up memory; on a laptop that must not freeze the machine.
2 GB: a vitest suite with its workers sits around 1 GB (bandr-platform: 10 tasks failed some runs at a 1 GB
cap and passed every run at 2 GB); four tests at once stay under 8 GB."""


def _group_rss_mb(pgid: int) -> float:
    out = subprocess.run(["ps", "-A", "-o", "pgid=,rss="], capture_output=True, text=True).stdout
    kb = 0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == str(pgid) and parts[1].isdigit():
            kb += int(parts[1])
    return kb / 1024


def _watch(proc: subprocess.Popen, timeout: float, capped: bool = True) -> tuple[str, bool, bool]:
    """Wait for ``proc``; kill its process group on the timeout or, when ``capped``, past ``MEMORY_MB``."""
    import threading

    chunks: list[str] = []
    reader = threading.Thread(target=lambda: chunks.append(proc.stdout.read() if proc.stdout else ""), daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout
    timed_out = over_memory = False
    while proc.poll() is None:
        if time.monotonic() > deadline:
            timed_out = True
        elif capped and MEMORY_MB and _group_rss_mb(proc.pid) > MEMORY_MB:
            over_memory = True
        if timed_out or over_memory:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            break
        time.sleep(0.5)
    proc.wait()
    reader.join(timeout=10)
    return "".join(chunks), timed_out, over_memory


def verify(task: Task, patch: str, timeout: float = 900) -> Verdict:
    """Apply ``patch`` to a fresh checkout at the base commit and run the verifier on it."""
    setup: dict[str, str] = {}
    with checkout(task, setup=setup) as ws:
        try:
            apply_patch(ws, patch)
        except WorkspaceError as exc:
            return Verdict(False, None, 0.0, str(exc), setup=setup)
        return dataclasses.replace(run_tests(task, ws, timeout), setup=setup)
