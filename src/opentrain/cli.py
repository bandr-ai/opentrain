"""The ``opentrain`` command (aliases ``ot``, ``opentrain-cli``); the verbs live in ``commands/top.py``."""

from __future__ import annotations


def main(argv: list[str] | None = None) -> int:
    from opentrain.app.commands.top import main as top_main

    return top_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
