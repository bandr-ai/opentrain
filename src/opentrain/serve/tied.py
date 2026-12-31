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

GRACE = 10


def main(cmd: list[str]) -> None:
    child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
    group = hasattr(os, "killpg") and os.getpgrp() == os.getpid()  # else only its own child is its to stop

    def end(*_) -> None:
        """Stop the group, this process with it. A command that exited by itself: with its exit code."""
        code = child.poll()
        if not group:
            child.terminate()
            os._exit(1)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        os.killpg(0, signal.SIGTERM)
        if code is not None:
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

    for name in ("SIGTERM", "SIGINT", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), end)
    threading.Thread(target=exited, daemon=True).start()
    while os.read(0, 1):
        pass
    end()


if __name__ == "__main__":
    main(sys.argv[1:])
