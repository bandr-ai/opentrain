"""Environments: a repo at a commit as a container any Harbor runner can build (Docker, Modal, Daytona, ...).

Each task folder carries its own build context, so a task runs anywhere with nothing cloned:

    environment/Dockerfile      base image for the toolchain, dependencies, the repo, a git baseline
    environment/deps/           the dependency manifests only (pyproject.toml, uv.lock, package.json, ...)
    environment/repo.tar        ``git archive`` of the repo at the task's commit (no history, no future)

The manifests are copied and installed before the code, so every task of a repo whose dependencies did
not change shares that layer: Docker and Modal build the dependencies once per repo, not once per task.
Inside, the project is at ``/app`` with a virtualenv at ``/app/.venv`` for Python, so a test command
recorded on the laptop (``.venv/bin/python -m pytest ...``, ``uv run pytest``) runs unchanged.
"""

from __future__ import annotations

import io
import re
import subprocess
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

APP = "/app"

_PY_MANIFESTS = ("pyproject.toml", "uv.lock", "poetry.lock", "setup.py", "setup.cfg", "Pipfile", "Pipfile.lock",
                 ".python-version")
_NODE_MANIFESTS = ("package.json", "package-lock.json", "pnpm-lock.yaml", "yarn.lock", ".nvmrc")
_GO_MANIFESTS = ("go.mod", "go.sum")
_RUST_MANIFESTS = ("Cargo.toml", "Cargo.lock")


@dataclass
class Toolchain:
    kind: str                      # python | node | go | rust | java | unknown
    manager: str                   # uv | poetry | pip | npm | pnpm | yarn | go | cargo | maven | gradle | none
    base_image: str
    manifests: list[str] = field(default_factory=list)
    deps: list[str] = field(default_factory=list)      # run after the manifests are copied
    project: list[str] = field(default_factory=list)   # run after the code is copied
    extra_python: bool = False                         # a node/go/rust repo that also has Python tests
    subdir: str = ""                                    # the folder the tests run in, "" for the root


def _git(repo: str | Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def _files_at(repo: str | Path, commit: str) -> set[str]:
    return set(_git(repo, "ls-tree", "-r", "--name-only", commit).splitlines())


def _show(repo: str | Path, commit: str, path: str) -> str:
    try:
        return _git(repo, "show", f"{commit}:{path}")
    except subprocess.CalledProcessError:
        return ""


def _python_version(repo: str | Path, commit: str, files: set[str], sub: str = "") -> str:
    pv, pp = f"{sub}.python-version", f"{sub}pyproject.toml"
    if pv in files:
        m = re.match(r"\s*(3\.\d+)", _show(repo, commit, pv))
        if m:
            return m.group(1)
    if pp in files:
        m = re.search(r'requires-python\s*=\s*"[>=~^]*\s*(3\.\d+)', _show(repo, commit, pp))
        if m:
            minor = int(m.group(1).split(".")[1])
            return "3.12" if minor < 12 else m.group(1)  # newest well-supported at or above the floor
    return "3.12"


def project_dir(test_command: str | None) -> str:
    """The subfolder a test command runs in (``cd api && pytest`` -> ``api``), or "" for the repo root."""
    m = re.match(r"\s*cd\s+([^\s&;|]+)\s*&&", test_command or "")
    if not m or m.group(1) in (".", "./") or m.group(1).startswith(("/", "~", "$")):
        return ""
    return m.group(1).strip("/").removeprefix("./")


def detect(repo: str | Path, commit: str, test_command: str | None = None) -> Toolchain:
    """What the repo needs at ``commit``: the manifests in the folder the tests run in (else the root)."""
    files = _files_at(repo, commit)
    sub = project_dir(test_command)
    if sub and not any(f.startswith(sub + "/") for f in files):
        sub = ""
    pre = f"{sub}/" if sub else ""
    home = f"{APP}/{sub}" if sub else APP
    has = lambda *names: [pre + n for n in names if pre + n in files]  # noqa: E731
    py = has(*_PY_MANIFESTS) + sorted(f for f in files if re.fullmatch(re.escape(pre) + r"requirements[\w.-]*\.txt", f))
    at = lambda c: f"cd {home} && {c}" if sub else c  # noqa: E731
    if has("package.json"):
        node = has(*_NODE_MANIFESTS)
        if pre + "pnpm-lock.yaml" in node:
            mgr, cmd = "pnpm", "corepack enable && pnpm install --frozen-lockfile"
        elif pre + "yarn.lock" in node:
            mgr, cmd = "yarn", "corepack enable && yarn install --frozen-lockfile"
        else:
            mgr, cmd = "npm", "npm ci" if pre + "package-lock.json" in node else "npm install"
        return Toolchain("node", mgr, "node:22-bookworm", node, [at(cmd)], [], extra_python=bool(py), subdir=sub)
    if has("go.mod"):
        return Toolchain("go", "go", "golang:1.23-bookworm", has(*_GO_MANIFESTS), [at("go mod download")], [], subdir=sub)
    if has("Cargo.toml"):
        # after the code is in: a manifest with no src/ has no targets, and cargo fetch refuses it; building the
        # tests here means a check or an attempt compiles only what it changed
        return Toolchain("rust", "cargo", "rust:1-bookworm", has(*_RUST_MANIFESTS), [],
                         [at("cargo fetch && cargo test --no-run")], subdir=sub)
    if has("pom.xml"):
        # go-offline fetches the plugins and dependencies, not the JUnit provider surefire resolves when it
        # first runs tests: one run after the code is in (failures ignored) caches it for ``mvn -o test``
        warm = "mvn -q -B test -Dmaven.test.failure.ignore=true -DfailIfNoTests=false -Dsurefire.failIfNoSpecifiedTests=false"
        return Toolchain("java", "maven", "maven:3.9-eclipse-temurin-21", has("pom.xml"),
                         [at("mvn -q -B dependency:go-offline || true")], [at(f"{warm} || true")], subdir=sub)
    if has("build.gradle", "build.gradle.kts"):
        gradle = has("build.gradle", "build.gradle.kts", "settings.gradle", "settings.gradle.kts", "gradle.properties",
                     "gradle/libs.versions.toml")
        return Toolchain("java", "gradle", "gradle:8-jdk21", gradle, [],
                         [at("gradle --no-daemon -q testClasses && (gradle --no-daemon -q test --continue || true)")],
                         subdir=sub)
    if py:
        ver = _python_version(repo, commit, files, pre)
        venv = f"{home}/.venv"
        pip = f"uv pip install --python {venv}/bin/python -q"
        if pre + "uv.lock" in files:
            # the same sync as the local box (``workspace.uv_sync_command``): with the extras that hold pytest
            from opentrain.data.workspace import pytest_extras

            extras = pytest_extras(_show(repo, commit, pre + "pyproject.toml")) if pre + "pyproject.toml" in files else []
            sync = f"UV_PROJECT_ENVIRONMENT={venv} uv sync" + "".join(f" --extra {e}" for e in extras)
            # A project in a subfolder may depend on a path outside it (``../..``): the manifests-only layer
            # cannot resolve that before the repo is copied in, so the one sync after the copy does it all.
            early = [] if sub else [at(f"{sync} --frozen --no-install-project")]
            return Toolchain("python", "uv", f"python:{ver}-slim-bookworm", py,
                             early,
                             [at(f"{sync} --frozen"), f"{pip} pytest"], subdir=sub)
        reqs = [f for f in py if f.rsplit("/", 1)[-1].startswith("requirements")]
        deps = [f"uv venv {venv} --python {ver} -q"] + [f"{pip} -r {APP}/{r} || true" for r in reqs]
        proj = []
        if has("pyproject.toml", "setup.py", "setup.cfg"):
            proj.append(at(f"{pip} -e '.[test,tests,dev]' || {pip} -e ."))
        proj.append(f"{pip} pytest")
        return Toolchain("python", "pip", f"python:{ver}-slim-bookworm", py, deps, proj, subdir=sub)
    return Toolchain("unknown", "none", "debian:bookworm-slim", [], [], [], subdir=sub)


def dockerfile(tc: Toolchain, start_patch: bool = False) -> str:
    """The build file for a toolchain. Manifests first (a shared layer per repo), then the code."""
    apt = "git ca-certificates curl build-essential" + (" python3 python3-venv" if tc.extra_python else "")
    lines = [
        "# OpenTrain environment: the repo at one commit, its dependencies installed, a git baseline for diffs.",
        f"FROM {tc.base_image}",
        f"RUN apt-get update && apt-get install -y --no-install-recommends {apt} && rm -rf /var/lib/apt/lists/*",
        "COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /usr/local/bin/",
        f"WORKDIR {APP}",
    ]
    if tc.manifests:
        lines.append("COPY deps/ ./")
    lines += [f"RUN {c}" for c in tc.deps]
    # COPY + tar, not ADD: Modal's image builder (Harbor on Modal) takes ADD only for one http(s) URL
    lines.append("COPY repo.tar /tmp/repo.tar")
    lines.append("RUN tar -xf /tmp/repo.tar && rm /tmp/repo.tar")
    lines += [f"RUN {c}" for c in tc.project]
    if start_patch:  # a generated task: its bug goes in before the baseline, so git diff shows only the fix
        lines += ["COPY start.patch /tmp/start.patch", "RUN git apply --whitespace=nowarn /tmp/start.patch "
                  "&& rm /tmp/start.patch"]
    lines.append("RUN (git init -q 2>/dev/null || true) && git add -A && git -c user.email=env@opentrain -c user.name=env "
                 "commit -qm base --no-verify || true")
    lines.append(f"ENV PATH={APP}/{tc.subdir + '/' if tc.subdir else ''}.venv/bin:$PATH")
    return "\n".join(lines) + "\n"


def snapshot_tar(repo: str | Path, commit: str) -> bytes:
    """The files at ``commit`` as a tar, without history. Not ``git archive``: that drops paths marked
    ``export-ignore``, which are often the tests."""
    import tempfile

    from opentrain.data.workspace import export

    with tempfile.TemporaryDirectory(prefix="ot-snap-") as tmp:
        dest = Path(tmp) / "repo"
        export(repo, commit, dest)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for p in sorted(dest.rglob("*")):
                rel = p.relative_to(dest)
                if rel.parts[0] == ".git" or p.is_dir():
                    continue
                tar.add(p, arcname=str(rel), recursive=False)
        return buf.getvalue()


def write(env_dir: Path, repo: str | Path, commit: str, tc: Toolchain | None = None, *, snapshot: bool = True,
          test_command: str | None = None, start_patch: str = "") -> Toolchain:
    """Fill ``env_dir`` (a task's ``environment/``) with the Dockerfile, the manifests and (``snapshot``) the repo.

    The task store keeps tasks without the snapshot (it is the repo's size); ``opentrain.evals.harbor.materialize``
    adds it when a task runs in a container or is exported."""
    tc = tc or detect(repo, commit, test_command)
    env_dir.mkdir(parents=True, exist_ok=True)
    archive = snapshot_tar(repo, commit)
    if snapshot:
        (env_dir / "repo.tar").write_bytes(archive)
    deps = env_dir / "deps"
    if tc.manifests:
        deps.mkdir(exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            for name in tc.manifests:
                member = tar.getmember(name)
                f = tar.extractfile(member)
                if f is not None:
                    (deps / name).parent.mkdir(parents=True, exist_ok=True)
                    (deps / name).write_bytes(f.read())
    if start_patch:
        (env_dir / "start.patch").write_text(start_patch)
    (env_dir / "Dockerfile").write_text(dockerfile(tc, start_patch=bool(start_patch)))
    return tc


def container_command(command: str, repo: str | Path) -> str:
    """A test command recorded on the laptop, as it runs inside the container at ``/app``."""
    root = str(Path(repo).expanduser().resolve())
    out = command.replace(root + "/", "").replace(root, ".")
    out = re.sub(r"(^|&&\s*|;\s*)cd\s+\.\s*&&\s*", r"\1", out)
    return out.strip()
