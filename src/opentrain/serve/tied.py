"""Run a command that ends when the process that started this one does, however that ends:

    python -I tied.py <command> [args...]        # started with a pipe on stdin, in a session of its own

Its stdin is a pipe only the starter holds open. The system closes it when the starter exits, a SIGKILL included, and
the command's whole process group is stopped then; also when this process is told to stop, or the command itself exits
and leaves something running. An eval's model server runs under this (``serve.local``), so none is left holding this
machine's memory. Standard library only: it runs by path, outside OpenTrain's package.
"""

import os
import signal
import subprocess
import sys
import threading
import time

GRACE = 10


def running(group: int) -> list[int]:
    """The processes of a group that still run. One that exited and is not collected yet does not: the system counts it
    in the group all the same. Read from /proc where there is one, since a small container has no ``ps``. When they
    cannot be listed, the leader alone, as running."""
    if os.path.isdir("/proc/self"):
        rows = []
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open(f"/proc/{pid}/stat") as f:
                    state, _, pgid = f.read().rpartition(")")[2].split()[:3]  # the name before it may hold anything
            except (OSError, ValueError):  # it ended meanwhile
                continue
            rows.append((pid, pgid, state))
    else:
        try:
            ps = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True, text=True, timeout=10,
                                start_new_session=True)  # not in the group it lists
        except (OSError, subprocess.TimeoutExpired):
            return [group]
        rows = [r.split() for r in ps.stdout.splitlines()]
    return [int(pid) for pid, pgid, state in rows if int(pgid) == group and state[0] not in "ZX"]


def main(cmd: list[str]) -> None:
    child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
    group = hasattr(os, "killpg") and os.getpgrp() == os.getpid()  # else only its own child is its to stop
    told = [getattr(signal, name) for name in ("SIGTERM", "SIGINT", "SIGHUP") if hasattr(signal, name)]

    def end(*_) -> None:
        """Stop the group, this process with it. A command that exited by itself: with its exit code."""
        code = child.poll()
        if not group:
            child.terminate()
            os._exit(1)
        for name in told:  # a second one does not start the wait again
            signal.signal(name, signal.SIG_IGN)
        os.killpg(0, signal.SIGTERM)
        if code is not None:
            until = time.monotonic() + GRACE
            while (left := [pid for pid in running(os.getpid()) if pid != os.getpid()]) and time.monotonic() < until:
                time.sleep(0.1)
            for pid in left:  # one by one, not the group: this process has the exit code to pass on
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            os._exit(code if code >= 0 else 128 - code)
        try:
            child.wait(timeout=GRACE)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(0, signal.SIGKILL)

    def exited() -> None:
        code = child.wait()
        if not group:
            os._exit(code)
        os.kill(os.getpid(), signal.SIGTERM)  # ``end`` runs in the main thread

    for name in told:
        signal.signal(name, end)
    threading.Thread(target=exited, daemon=True).start()
    while os.read(0, 1):
        pass
    end()


if __name__ == "__main__":
    main(sys.argv[1:])
