"""List the base models Tinker serves on this account, with what each supports. A free call: it reads the
server's capabilities and starts no sampling or training. The key comes from OpenTrain's stored credentials
(or TINKER_API_KEY), and is never printed.

    uv run --extra tinker python scripts/tinker_models.py [substring ...]
"""

from __future__ import annotations

import os
import sys


def main(argv: list[str]) -> int:
    if not os.environ.get("TINKER_API_KEY"):
        from opentrain.kernel import credentials

        stored = credentials.get("tinker") or {}
        if not stored.get("key"):
            print("no Tinker key: set TINKER_API_KEY or connect Tinker in OpenTrain's Settings", file=sys.stderr)
            return 2
        os.environ["TINKER_API_KEY"] = stored["key"]
    import tinker

    caps = tinker.RestClient().get_server_capabilities().result()
    rows = []
    for m in getattr(caps, "supported_models", None) or []:
        d = m.model_dump() if hasattr(m, "model_dump") else (m if isinstance(m, dict) else {"model_name": str(m)})
        rows.append({k: v for k, v in d.items() if v not in (None, [], {})})
    want = [a.lower() for a in argv]
    shown = [r for r in rows if not want or any(w in str(r.get("model_name", "")).lower() for w in want)]
    print(f"tinker {tinker.__version__}: {len(rows)} models, {len(shown)} shown")
    for r in shown:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
