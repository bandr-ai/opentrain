"""Which outside library each integration was written against, and a check that says when one has moved on.

``TRACKED`` lists every SDK or framework OpenTrain's code calls into, at the version that code was written and
checked against (read from its docs and source). The Modal frameworks' versions come from their image pins, so
there is one place to change them. ``python -m opentrain.recipes.frameworks.tracked`` asks PyPI for each package's
latest release and prints what is behind; ``--open-issues`` opens (or updates) one GitHub issue per package
that is behind, through ``gh``. A weekly GitHub workflow runs it (``.github/workflows/framework-versions.yml``).

Nothing here changes code or pins: a person reads the new version's docs first (CONTRIBUTING.md, "Framework
integrations"), then updates the integration and its line here.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.request
from dataclasses import dataclass

LABEL = "framework-update"
TITLE = "Framework update: {package}"
"""One issue per package; the title never changes, so the check finds the one it opened before."""


@dataclass(frozen=True)
class Tracked:
    name: str
    """The integration, as OpenTrain names it (a trainer or a framework)."""
    package: str
    """The PyPI package."""
    version: str
    """The version OpenTrain's code was written and checked against."""
    docs: str
    files: tuple[str, ...]
    """Where the integration lives: what to update and re-read."""


def _pinned(framework: str, package: str) -> str:
    """The ``==`` version of ``package`` in a Modal framework's image pins."""
    from importlib import import_module

    for pin in import_module(f"{__package__}.{framework}").FRAMEWORK.pins:
        m = re.match(r"^([A-Za-z0-9_.-]+)(\[[^\]]*\])?==([^\s;]+)$", pin)
        if m and m.group(1).lower() == package.lower():
            return m.group(3)
    raise LookupError(f"{framework} pins no exact version of {package}")


def _unsloth_released() -> str:
    from opentrain.recipes.frameworks.unsloth import RELEASED

    return RELEASED


def tracked() -> list[Tracked]:
    """vLLM is not here on its own: TRL decides which vLLM it supports, so it moves when TRL does."""
    return [
        Tracked("tinker", "tinker", "0.40.0", "https://tinker-docs.thinkingmachines.ai/",
                ("src/opentrain/recipes/backends/tinker.py", "src/opentrain/recipes/backends/tinker_worker.py",
                 "src/opentrain/recipes/backends/harbor_rl.py")),
        Tracked("tinker", "tinker-cookbook", "0.7.1", "https://github.com/thinking-machines-lab/tinker-cookbook",
                ("src/opentrain/recipes/backends/tinker_worker.py",)),
        Tracked("river", "river-client", "0.24.0", "https://docs.river.ai/",
                ("src/opentrain/recipes/backends/river.py", "src/opentrain/recipes/backends/river_worker.py")),
        Tracked("trl", "trl", _pinned("trl", "trl"), "https://huggingface.co/docs/trl",
                ("src/opentrain/recipes/frameworks/trl.py", "src/opentrain/recipes/frameworks/runners/trl_run.py")),
        # pinned to main commits until a release fits (``frameworks.unsloth``): a newer release is the signal
        Tracked("unsloth", "unsloth", _unsloth_released(), "https://unsloth.ai/docs",
                ("src/opentrain/recipes/frameworks/unsloth.py",
                 "src/opentrain/recipes/frameworks/runners/unsloth_run.py")),
        Tracked("art", "openpipe-art", _pinned("art", "openpipe-art"), "https://art.openpipe.ai/",
                ("src/opentrain/recipes/frameworks/art.py", "src/opentrain/recipes/frameworks/runners/art_run.py")),
        Tracked("skyrl", "skyrl-train", _pinned("skyrl", "skyrl-train"), "https://docs.skyrl.ai/docs",
                ("src/opentrain/recipes/frameworks/skyrl.py", "src/opentrain/recipes/frameworks/runners/skyrl_run.py",
                 "src/opentrain/recipes/frameworks/runners/skyrl_env.py")),
        Tracked("skyrl", "skyrl-gym", _pinned("skyrl", "skyrl-gym"), "https://docs.skyrl.ai/docs",
                ("src/opentrain/recipes/frameworks/runners/skyrl_env.py",)),
    ]


def version_key(v: str) -> tuple[int, ...] | None:
    """A release version as comparable numbers; None for a pre-release or dev build (never reported)."""
    if not re.fullmatch(r"\d+(\.\d+)*(\.post\d+)?", v):
        return None
    return tuple(int(x) for x in re.findall(r"\d+", v))


def latest(package: str, timeout: float = 20) -> str:
    """The newest final release on PyPI."""
    req = urllib.request.Request(f"https://pypi.org/pypi/{package}/json", headers={"User-Agent": "opentrain-ci"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https host
        data = json.load(r)
    finals = [v for v, files in (data.get("releases") or {}).items()
              if version_key(v) and files and not all(f.get("yanked") for f in files)]
    return max(finals, key=version_key) if finals else data["info"]["version"]


def behind(t: Tracked, newest: str) -> bool:
    a, b = version_key(t.version), version_key(newest)
    return bool(a and b and b > a)


def issue_body(t: Tracked, newest: str) -> str:
    files = "\n".join(f"- `{f}`" for f in t.files)
    return f"""**{t.package}** has a new release: **{newest}**. OpenTrain's `{t.name}` integration was written and \
checked against **{t.version}**.

- Release history: https://pypi.org/project/{t.package}/#history
- Docs: {t.docs}

Nothing breaks on its own: OpenTrain keeps using {t.version} until someone updates it. Update it when a user \
needs something only the new version has (most often a new model).

**Before changing code** (CONTRIBUTING.md, "Framework integrations"):
1. Read the docs and changelog for {newest}, and the parts of its source OpenTrain calls.
2. Note what was renamed, removed or changed by default.
3. Update the integration:
{files}
4. Update its version in `src/opentrain/recipes/frameworks/tracked.py` (and the image pin or docstring that names it).
5. Run the tests, then one tiny real run before merging.

_Opened by the weekly framework version check (`.github/workflows/framework-versions.yml`)._"""


def _gh(args: list[str], runner=subprocess.run) -> str:
    out = runner(["gh", *args], capture_output=True, text=True, check=True)
    return out.stdout


def open_issues(stale: list[tuple[Tracked, str]], runner=subprocess.run) -> list[str]:
    """One open issue per stale package: opened if there is none, commented on when a newer release appears,
    left alone when it already names this release. Returns what was done, one line each."""
    done = []
    if not stale:
        return done
    _gh(["label", "create", LABEL, "--color", "C5DEF5", "--force",
         "--description", "A library an integration was written against has a new release"], runner)
    existing = json.loads(_gh(["issue", "list", "--label", LABEL, "--state", "open", "--limit", "200",
                               "--json", "number,title,body,comments"], runner) or "[]")
    for t, newest in stale:
        title = TITLE.format(package=t.package)
        found = next((i for i in existing if i["title"] == title), None)
        if found is None:
            _gh(["issue", "create", "--title", title, "--label", LABEL, "--body", issue_body(t, newest)], runner)
            done.append(f"opened: {title} ({t.version} -> {newest})")
            continue
        seen = found.get("body", "") + "".join(c.get("body", "") for c in found.get("comments") or [])
        if f"**{newest}**" in seen:
            done.append(f"unchanged: {title} already names {newest}")
            continue
        _gh(["issue", "comment", str(found["number"]), "--body",
             f"Newer release since this was opened: **{newest}** (OpenTrain is still on {t.version}).\n\n"
             f"- Release history: https://pypi.org/project/{t.package}/#history\n- Docs: {t.docs}"], runner)
        done.append(f"commented: {title} ({newest})")
    return done


def check(fetch=latest) -> tuple[list[tuple[Tracked, str]], list[str]]:
    """(packages behind their latest release with that release, a report line per package)."""
    stale, lines = [], []
    for t in tracked():
        try:
            newest = fetch(t.package)
        except Exception as exc:  # noqa: BLE001 - one unreachable package must not hide the rest
            lines.append(f"? {t.package}: could not ask PyPI ({type(exc).__name__}: {exc})")
            continue
        if behind(t, newest):
            stale.append((t, newest))
            lines.append(f"! {t.package}: {t.version} -> {newest} ({t.name})")
        else:
            lines.append(f"  {t.package}: {t.version} (latest {newest})")
    return stale, lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m opentrain.recipes.frameworks.tracked",
                                 description="Report integrations whose library has a newer release on PyPI.")
    ap.add_argument("--open-issues", action="store_true", help="open or update one GitHub issue per stale package "
                                                               "(needs gh and GH_TOKEN with issues: write)")
    args = ap.parse_args(argv)
    stale, lines = check()
    print("\n".join(lines))
    if args.open_issues:
        for line in open_issues(stale):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
