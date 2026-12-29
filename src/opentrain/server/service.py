"""Finding, starting and registering the one OpenTrain server per user.

The running server writes ``$XDG_STATE_HOME/opentrain/service.json`` (mode 0600) with its url, pid,
version and password. Clients read it, probe ``/api/health`` with the password, and start a server
in the background when there is none or its version differs. This is opencode's service model.
"""

from __future__ import annotations

import base64
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from opentrain import __version__

DEFAULT_PORT = 7477  # "OT" on a phone pad, near opencode's 0xC0DE neighbourhood but not on it


def state_home() -> Path:
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return base / "opentrain"


def data_home() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "opentrain"


def config_home() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "opentrain"


def cookie_key_path() -> Path:
    """The key browser cookies are signed with (and the person's own sign-in links). The agent's sandbox
    cannot read it."""
    return Path(os.environ.get("OPENTRAIN_COOKIE_KEY_FILE") or state_home() / "cookie.key")


def registration_path() -> Path:
    return Path(os.environ.get("OPENTRAIN_SERVICE_FILE") or state_home() / "service.json")


@dataclass
class Registration:
    url: str
    pid: int
    version: str
    password: str

    def auth_header(self) -> str:
        return "Basic " + base64.b64encode(f"opentrain:{self.password}".encode()).decode()


def new_password() -> str:
    return secrets.token_urlsafe(24)


def write_registration(reg: Registration) -> Path:
    path = registration_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(reg.__dict__, f)
    os.replace(tmp, path)
    return path


def clear_registration(pid: int) -> None:
    reg = read_registration()
    if reg and reg.pid == pid:
        registration_path().unlink(missing_ok=True)


def read_registration() -> Registration | None:
    try:
        d = json.loads(registration_path().read_text())
        return Registration(url=d["url"], pid=int(d["pid"]), version=d["version"], password=d["password"])
    except (OSError, ValueError, KeyError):
        return None


def probe(reg: Registration, timeout: float = 1.5) -> dict | None:
    req = urllib.request.Request(reg.url.rstrip("/") + "/api/health", headers={"Authorization": reg.auth_header()})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None


def discover() -> Registration | None:
    """The running server, if its registration answers and its version matches ours."""
    reg = read_registration()
    if reg is None:
        return None
    health = probe(reg)
    if not health or health.get("version") != __version__:
        return None
    return reg


def stop(reg: Registration | None = None, wait: float = 45.0) -> bool:
    """Ask the server to stop and wait (up to ``wait`` seconds) until its process is gone: it holds the
    home's lock until it has finished shutting down, so a server started before then could not take it."""
    reg = reg or read_registration()
    if reg is None:
        return False
    if not ours(reg):  # a stale file: its pid may be any process now, so it is never signalled
        registration_path().unlink(missing_ok=True)
        return False
    try:
        os.kill(reg.pid, 15)
    except OSError:
        pass
    registration_path().unlink(missing_ok=True)
    wait_gone(reg.pid, wait)
    return True


def ours(reg: Registration) -> bool:
    """The registered pid is still that server: it answers and says so, or (busy, not answering) its command line
    is an OpenTrain server's. A server that died leaves its file behind, and the pid gets reused."""
    health = probe(reg, timeout=3.0)
    if health is not None:
        return health.get("pid") == reg.pid
    try:  # -ww: ps cuts a command line at COLUMNS, which Python's readline sets on Linux just by being imported
        cmd = subprocess.run(["ps", "-ww", "-p", str(reg.pid), "-o", "command="], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "opentrain.server" in cmd or "opentrain serve" in cmd


def wait_gone(pid: int, timeout: float) -> bool:
    """True once process ``pid`` has exited (or ``timeout`` passed: False)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:  # alive, someone else's
            pass
        else:
            try:  # our own child that exited stays a zombie until reaped
                if os.waitpid(pid, os.WNOHANG)[0] == pid:
                    return True
            except ChildProcessError:
                pass
        time.sleep(0.2)
    return False


LAUNCHD_LABEL = "ai.bandr.opentrain.server"

CALLER_SESSION = ("T3CODE_", "CLAUDECODE", "CLAUDE_CODE_SESSION", "CLAUDE_CODE_CHILD", "CLAUDE_CODE_ENTRYPOINT",
                  "CLAUDE_CODE_MESSAGING", "CLAUDE_CODE_TASK_LIST", "CLAUDE_CODE_EXECPATH", "CLAUDE_CODE_STARTER",
                  "CLAUDE_AGENT_SDK", "CODEX_THREAD", "CODEX_SANDBOX", "CODEX_SESSION")
CALLER_SESSION_NAMES = {"CLAUDE_PID", "TERM_SESSION_ID", "ITERM_SESSION_ID", "TMUX", "TMUX_PANE", "STY", "WINDOWID"}
"""Name prefixes (and names) of variables that belong to the session that asked for the server (a coding agent's thread or
session, a terminal or tmux pane), not to the server. A server carrying them is treated as part of
that session: settling the thread kills it, with every job it runs. Keys, PATH and settings are kept."""


def server_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The environment the background server starts with: this one without the caller's session variables."""
    env = dict(os.environ if environ is None else environ)
    return {k: v for k, v in env.items() if not k.startswith(CALLER_SESSION) and k not in CALLER_SESSION_NAMES}


def start_detached(lock_wait: float = 90.0) -> None:
    """Start the background server (``--service``) in its own session. It waits up to ``lock_wait``
    seconds for the home's lock, so it can be started while the server it replaces is still shutting down."""
    log = state_home() / "server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "opentrain.server", "--service", "--lock-wait", str(lock_wait)]
    if sys.platform == "darwin" and _start_with_launchd(argv, log):
        return
    if sys.platform.startswith("linux") and _start_with_systemd(argv, log):
        return
    with open(log, "ab") as out:
        subprocess.Popen(argv, stdout=out, stderr=out, stdin=subprocess.DEVNULL, start_new_session=True,
                         cwd=str(Path.home()), env=server_env())


def _start_with_launchd(argv: list[str], log: Path) -> bool:
    """Have launchd start the server, so it belongs to no one's process tree.

    A server started as a child, even a detached one, is killed along with the program that started
    it when that program cleans up its children: T3 Code does this about two minutes after an agent's
    turn ends, which took down every server an agent had started. A launchd job outlives whoever asked
    for it. The job is one-shot (no KeepAlive), so ``opentrain stop`` still stops it for good.
    False when launchd could not take it, and the caller starts the server itself.
    """
    import plistlib

    domain = f"gui/{os.getuid()}"
    _bootout_finished_jobs(domain)
    label = f"{LAUNCHD_LABEL}.{time.time_ns()}"  # a new label each time: a restarting server must not boot itself out
    plist = state_home() / f"{label}.plist"
    job = {"Label": label, "ProgramArguments": argv, "RunAtLoad": True, "KeepAlive": False,
           "AbandonProcessGroup": True, "WorkingDirectory": str(Path.home()),
           "EnvironmentVariables": server_env(),  # what a child would inherit (keys, PATH, password), not the caller's session
           "StandardOutPath": str(log), "StandardErrorPath": str(log)}
    try:
        fd = os.open(plist, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # it carries the environment
        with os.fdopen(fd, "wb") as f:
            plistlib.dump(job, f)
        r = subprocess.run(["launchctl", "bootstrap", domain, str(plist)], capture_output=True, timeout=15)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        plist.unlink(missing_ok=True)  # launchd has read it


def _start_with_systemd(argv: list[str], log: Path) -> bool:
    """Linux's launchd: a transient ``systemd --user`` service, outside the caller's process tree.

    Used only where the user's systemd outlives the login: with lingering on, or in a desktop session.
    Without lingering, an SSH logout stops the user's systemd and every service in it, where a plain
    detached child would have lived on, so there the caller starts the server itself.
    False when systemd could not take it (no systemd, no user bus, a container).
    """
    import shutil

    if not shutil.which("systemd-run") or not _systemd_user_outlives_login():
        return False
    unit = f"opentrain-server-{time.time_ns()}"
    envfile = state_home() / f"{unit}.env"
    try:
        fd = os.open(envfile, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # it carries the environment
        with os.fdopen(fd, "w") as f:
            for key, value in server_env().items():
                if "\n" not in value and key.replace("_", "").isalnum():
                    f.write(f'{key}="{_systemd_quote(value)}"\n')
        r = subprocess.run(["systemd-run", "--user", "--quiet", "--collect", f"--unit={unit}",
                            "--property=Type=exec",  # returns once the server is running: the file is read
                            "--property=KillMode=process",  # its jobs' processes outlive it, as with launchd
                            f"--property=EnvironmentFile={envfile}",
                            f"--property=WorkingDirectory={Path.home()}",
                            f"--property=StandardOutput=append:{log}", f"--property=StandardError=append:{log}",
                            *argv], capture_output=True, timeout=30)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        envfile.unlink(missing_ok=True)


def _systemd_user_outlives_login() -> bool:
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return True
    try:
        r = subprocess.run(["loginctl", "show-user", str(os.getuid()), "--property=Linger", "--value"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and r.stdout.strip() == "yes"


def _systemd_quote(value: str) -> str:
    """A value for a double-quoted EnvironmentFile entry, taken literally: backslash the four
    characters systemd treats specially there (backslash, double quote, backtick, dollar)."""
    return "".join("\\" + c if c in '\\"`$' else c for c in value)


def _bootout_finished_jobs(domain: str) -> None:
    """Unload earlier servers' launchd jobs whose process has exited, so they do not pile up."""
    try:
        out = subprocess.run(["launchctl", "list"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return
    for line in out.splitlines():
        pid, _status, label = (line.split("\t") + ["", "", ""])[:3]
        if label.startswith(LAUNCHD_LABEL + ".") and pid == "-":
            subprocess.run(["launchctl", "bootout", f"{domain}/{label}"], capture_output=True, timeout=15)


def ensure(timeout: float = 15.0) -> Registration:
    """Return the running server, starting one in the background when needed."""
    reg = discover()
    if reg:
        return reg
    old = read_registration()
    if old and probe(old):  # a server of another version: replace it
        stop(old)
    log = state_home() / "server.log"
    start_detached(lock_wait=timeout)
    deadline = time.time() + timeout
    while time.time() < deadline:
        reg = discover()
        if reg:
            return reg
        time.sleep(0.15)
    raise RuntimeError(f"the OpenTrain server did not start within {timeout:.0f}s; see {log}")
