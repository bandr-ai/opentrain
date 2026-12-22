"""An OS-level wall around every command an agent or a candidate model runs.

Tool lists and path checks are not a wall against a process with a shell: ``python -c`` can read
any file the user can. So every shell the harness starts — the engine's ``shell`` tool, the
teacher sampling a task, a candidate model being scored — runs inside a sandbox that cannot read
or write:

- any project's held-out tasks (``<state>/heldout``) and evaluator scratch space,
- any project's event log (``<state>/opentrain.db``),
- the user's stored OpenTrain credentials,
- the key browser cookies are signed with: with it, a shell could sign itself in as the person and read
  sealed items through the server.

A shell that is not the agent's own (a candidate model being scored, the teacher, a grader script: ``wrap(...,
server=False)``) is also kept off the OpenTrain server: no connection to its port, and no reading the file that
holds its password. The agent's shell keeps both, since ``ot`` talks to the server. On Linux, bwrap cannot block
one port without taking the whole network away, so there only the password file is hidden.

A project's state is ``~/.opentrain/projects/<name>-<hash>/`` (docs/STORAGE.md); folders from before
that, ``<repo>/.opentrain/``, are covered too. macOS uses ``sandbox-exec`` (Seatbelt) with a regex
profile that covers every project in either place at once, plus the exact paths of the projects this
process opened (a home moved with ``OPENTRAIN_HOME`` has no fixed shape).
Linux uses ``bwrap`` when installed, hiding the sealed folders of known projects under empty
tmpfs mounts. Where neither exists the command runs unsandboxed and ``status`` says so; the
path checks in the tools still apply.

The evaluator itself (OpenTrain's own code, in its own process) is never sandboxed: it is the
one reader of held-out tasks.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

_KNOWN: set[str] = set()  # state dirs of projects this process has opened (for bwrap)


def register(state: Path) -> None:
    _KNOWN.add(str(Path(state).resolve()))


def disabled() -> bool:
    return os.environ.get("OPENTRAIN_SANDBOX", "").lower() in ("0", "off", "false", "none")


def kind() -> str:
    if disabled():
        return "off"
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return "seatbelt"
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        return "bwrap"
    return "none"


def _auth_file() -> str:
    from opentrain.kernel import credentials

    return str(credentials.path().resolve())


def secrets() -> tuple[str, str]:
    """The files no agent tool opens: saved keys, and the key that signs the person's sign-in."""
    return _auth_file(), _cookie_key_file()


def _cookie_key_file() -> str:
    from opentrain.server.service import cookie_key_path

    return str(cookie_key_path().resolve())


_SERVER_PORTS: set[int] = set()  # ports this process serves the OpenTrain API on


def register_server(port: int) -> None:
    _SERVER_PORTS.add(int(port))


def server_ports() -> list[int]:
    """Every port an OpenTrain server here may listen on: this process's, the registered service's, the one named
    by OPENTRAIN_SERVER, and the default."""
    import urllib.parse

    from opentrain.server.service import DEFAULT_PORT, read_registration

    ports = {DEFAULT_PORT, *_SERVER_PORTS}
    reg = read_registration()
    for url in (reg.url if reg else "", os.environ.get("OPENTRAIN_SERVER", "")):
        try:
            if port := urllib.parse.urlsplit(url).port:
                ports.add(port)
        except ValueError:
            pass
    return sorted(ports)


def _registration_file() -> str:
    from opentrain.server.service import registration_path

    return str(registration_path().resolve())


def _off_server() -> str:
    """Seatbelt rules that keep a shell away from the OpenTrain server: its ports and its password."""
    reg = _registration_file().replace("\\", "\\\\").replace('"', '\\"')
    rules = "".join(f'(deny network-outbound (remote ip "*:{port}"))\n' for port in server_ports())
    return rules + f'(deny file-read* file-write* (literal "{reg}"))\n'


def _own_code() -> list[str]:
    """OpenTrain's own running code (``paths.own_source``): read-only to every sandboxed command."""
    from opentrain.kernel.tools.paths import own_source

    return own_source()


def _read_only_code() -> str:
    """Seatbelt rules that keep OpenTrain's running code read-only: any program may read it, none may change it,
    whatever the command looks like. A write fails with "Operation not permitted" from the OS."""
    quoted = (r.replace("\\", "\\\\").replace('"', '\\"') for r in _own_code())
    return "".join(f'(deny file-write* (subpath "{q}"))\n' for q in quoted)


def seatbelt_profile() -> str:
    auth = _auth_file().replace("\\", "\\\\").replace('"', '\\"')
    key = _cookie_key_file().replace("\\", "\\\\").replace('"', '\\"')
    state = r"/\.opentrain/(projects/[^/]+/)?"
    sealed = f'"{state}(heldout|evaluator)(/|$)"'
    db = f'"{state}opentrain\\.db(-wal|-shm)?$"'
    # what was spent and the person's spend limit: readable, never written from a shell (only the server writes)
    from opentrain.kernel.spend import RECORDS

    money = f'"{state}runs/({"|".join(_rx(n) for n in RECORDS)})$"'
    exact = ""
    for known in sorted(_KNOWN):
        q = known.replace("\\", "\\\\").replace('"', '\\"')
        exact += (f'(deny file-read* file-write* (subpath "{q}/heldout") (subpath "{q}/evaluator")'
                  f' (regex #"^{_rx(known)}/opentrain\\.db(-wal|-shm)?$"))\n')
    return ("(version 1)\n(allow default)\n"
            f"(deny file-read* file-write* (regex #{sealed}))\n"
            f"(deny file-read* file-write* (regex #{db}))\n"
            f"(deny file-write* (regex #{money}))\n"
            f"{exact}"
            f'(deny file-read* file-write* (literal "{auth}"))\n'
            f'(deny file-read* file-write* (literal "{key}"))\n')


def _rx(path: str) -> str:
    """``path`` as a literal in a Seatbelt regex (POSIX: escape only what is special there)."""
    return "".join("\\" + c if c in ".^$*+?()[]{}|\\" else c for c in path).replace('"', '\\"')


def wrap(argv: list[str], *, server: bool = True, own_code: bool = False) -> list[str]:
    """``argv`` run inside the sandbox (unchanged when there is none). ``server=False``: a shell that is not the
    agent's (a candidate model, the teacher, a grader) cannot reach the OpenTrain server either. OpenTrain's own
    running code is read-only inside it unless ``own_code`` (the project being worked on is OpenTrain itself)."""
    k = kind()
    if k == "seatbelt":
        return ["sandbox-exec", "-p", seatbelt_profile() + ("" if own_code else _read_only_code())
                + ("" if server else _off_server()), *argv]
    if k == "bwrap":
        out = ["bwrap", "--dev-bind", "/", "/", "--die-with-parent"]
        if not own_code:
            for root in _own_code():
                if Path(root).exists():
                    out += ["--ro-bind", root, root]
        for state in sorted(_KNOWN):
            for sub in ("heldout", "evaluator"):
                p = Path(state) / sub
                if p.exists():
                    out += ["--tmpfs", str(p)]
            for name in ("opentrain.db", "opentrain.db-wal", "opentrain.db-shm"):
                p = Path(state) / name
                if p.exists():
                    out += ["--ro-bind", "/dev/null", str(p)]
            for name in ("ledger.jsonl", "limits.json", "live.json"):  # what was spent, the person's limit: read-only here
                p = Path(state) / "runs" / name
                if p.exists():
                    out += ["--ro-bind", str(p), str(p)]
        secrets = [Path(_auth_file()), Path(_cookie_key_file())] + ([] if server else [Path(_registration_file())])
        for secret in secrets:
            if secret.exists():
                out += ["--ro-bind", "/dev/null", str(secret)]
        return out + argv
    return argv


def confine(argv: list[str], scratch: Path | None = None) -> list[str] | None:
    """``argv`` in a tighter wall, for a grader script that is handed held-out rows: on top of
    :func:`wrap`, no network and no writes anywhere (the project included) but ``scratch``, a folder of
    its own that only it can see. None when there is no OS sandbox here."""
    k = kind()
    if k == "seatbelt":
        extra = '(deny network*)\n(deny file-write*)\n(allow file-write* (subpath "/dev"))\n'
        if scratch is not None:
            q = str(Path(scratch).resolve()).replace("\\", "\\\\").replace('"', '\\"')
            extra += f'(allow file-read* file-write* (subpath "{q}"))\n'
        return ["sandbox-exec", "-p", seatbelt_profile() + _off_server() + extra, *argv]
    if k == "bwrap":
        out = wrap(argv, server=False)
        head = ["bwrap", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--tmpfs", "/tmp", "--unshare-net",
                "--die-with-parent"]
        opts = out[out.index("--die-with-parent") + 1:len(out) - len(argv)]
        own = [] if scratch is None else ["--bind", str(Path(scratch).resolve()), str(Path(scratch).resolve())]
        return head + opts + own + argv  # its scratch last: writable and seen, past /tmp and the hidden folders
    return None
