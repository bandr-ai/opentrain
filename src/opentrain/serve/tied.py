"""Run a command that ends when the process that started this one does, however that ends:

    python -I tied.py <command> [args...]        # started with a pipe on stdin, in a session of its own

Its stdin is a pipe only the starter holds open. The system closes it when the starter exits, a SIGKILL included, and
the command's whole process group is stopped then. An eval's model server runs under this (``serve.local``), so none
is left holding this machine's memory. Standard library only: it runs by path, outside OpenTrain's package.
"""

import os
import signal
import subprocess
import sys
import threading

GRACE = 10


def main(cmd: list[str]) -> None:
    child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)
    ending = threading.Event()

    def exited() -> None:
        code = child.wait()
        if not ending.is_set():
            os._exit(code if code >= 0 else 128 - code)

    threading.Thread(target=exited, daemon=True).start()
    while os.read(0, 1):
        pass
    ending.set()
    if not hasattr(os, "killpg") or os.getpgrp() != os.getpid():  # not leading a group: only its own child is its
        child.terminate()
        return
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.killpg(0, signal.SIGTERM)
    try:
        child.wait(timeout=GRACE)
    except subprocess.TimeoutExpired:
        pass
    os.killpg(0, signal.SIGKILL)


if __name__ == "__main__":
    main(sys.argv[1:])
