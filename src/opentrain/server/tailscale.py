"""The Tailscale Serve URL that fronts this machine's OpenTrain server, if one is published."""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.parse
from pathlib import Path


def _endpoint(url: str) -> tuple[str, int] | None:
    parts = urllib.parse.urlsplit(url if "://" in url else "http://" + url)
    if not parts.hostname:
        return None
    host = parts.hostname.lower()
    if host == "localhost":
        host = "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return host, port


def _https_origin(hostport: str) -> str:
    if hostport.endswith(":443"):
        return "https://" + hostport[:-4]
    return "https://" + hostport


def origin_for(config: dict, local_url: str) -> str | None:
    """The public https origin in a ``tailscale serve status --json`` document that proxies ``local_url``
    at ``/``. A path mount is ignored: the app's pages and ``/api`` live at the root."""
    want = _endpoint(local_url)
    if want is None:
        return None
    for hostport, site in (config.get("Web") or {}).items():
        handlers = (site or {}).get("Handlers") or {}
        proxy = (handlers.get("/") or {}).get("Proxy")
        if proxy and _endpoint(proxy) == want:
            return _https_origin(hostport)
    return None


def _binary() -> str | None:
    found = shutil.which("tailscale")
    if found:
        return found
    mac = Path("/Applications/Tailscale.app/Contents/MacOS/Tailscale")
    return str(mac) if mac.is_file() else None


def serve_origin(local_url: str) -> str | None:
    """The https origin Tailscale is publishing for ``local_url``, or None when Serve is not."""
    binary = _binary()
    if binary is None:
        return None
    try:
        out = subprocess.run([binary, "serve", "status", "--json"], capture_output=True, text=True, timeout=4)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    try:
        config = json.loads(out.stdout)
    except ValueError:
        return None
    return origin_for(config, local_url)
