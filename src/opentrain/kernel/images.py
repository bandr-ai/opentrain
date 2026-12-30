"""Files the person attaches to a chat, and images the agent opens with ``read``.

An attached file is saved under the project's state folder (``attachments/``) and the message names its path.
The agent opens a text file (a log, a trace, a CSV, code) with ``read``, and inspects any other kind (a PDF, a zip,
a parquet file) with bash. ``read`` of an image returns the picture itself to an engine that can show one (Claude
Code, Codex, Cursor and Antigravity through the MCP bridge, the Anthropic API natively) and a one-line description to
any other. Tool parts keep only the path, never the bytes: the picture is read from disk each time a request carries it.
"""

from __future__ import annotations

import base64
import re
import secrets
import time
from pathlib import Path
from typing import Any

MAX_BYTES = 5 * 1024 * 1024  # the largest image the model APIs take
MAX_FILE = 30 * 1024 * 1024  # any other file: the most one upload carries (the server's MAX_UPLOAD)
EXT = {"image/png": "png", "image/jpeg": "jpg", "image/gif": "gif", "image/webp": "webp"}


def sniff(data: bytes) -> str | None:
    """The image type of ``data`` by its first bytes, or None when it is not a PNG, JPEG, GIF or WebP."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def attachments(project: Any) -> Path:
    return Path(project.state) / "attachments"


def suffix(name: str) -> str:
    """The extension of the person's file name, kept so the agent knows what it holds ('.jsonl'); '' when it has
    none or an odd one."""
    m = re.search(r"\.([A-Za-z0-9]{1,10})$", name or "")
    return f".{m.group(1).lower()}" if m else ""


def save(project: Any, data: bytes, name: str = "") -> Path:
    """Keep an attached file; its name is when it came and a random tag, never the person's file name (an image
    takes its type's extension, any other file the extension of ``name``)."""
    mime = sniff(data)
    if mime and len(data) > MAX_BYTES:
        raise ValueError(f"images up to {MAX_BYTES // (1024 * 1024)} MB can be attached")
    if not data:
        raise ValueError("the file is empty")
    if len(data) > MAX_FILE:
        raise ValueError(f"files up to {MAX_FILE // (1024 * 1024)} MB can be attached")
    folder = attachments(project)
    folder.mkdir(parents=True, exist_ok=True)
    ext = f".{EXT[mime]}" if mime else suffix(name)
    path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}{ext}"
    path.write_bytes(data)
    return path


def label(name: str) -> str:
    """The person's file name as a message line shows it: one line, no brackets, short."""
    clean = re.sub(r"[\[\]()\r\n\t]", " ", name or "").strip()
    return clean[:120]


def attached(project: Any, path: str) -> Path | None:
    """``path`` when it is a file this project's chat attached (anything else a message names is ignored)."""
    try:
        p = Path(path).expanduser().resolve()
        p.relative_to(attachments(project).resolve())
    except (OSError, ValueError):
        return None
    return p if p.is_file() else None


def describe(path: Path, data: bytes, mime: str) -> str:
    return f"{path}: {mime.split('/')[1].upper()} image, {max(1, len(data) // 1024)} KB."


def payload(meta: dict[str, Any] | None) -> tuple[str, str] | None:
    """(mime, base64) of the image a tool result showed, read again from disk; None when it showed none or the
    file is gone or too large."""
    img = (meta or {}).get("image") or {}
    path = img.get("path")
    if not path:
        return None
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    mime = sniff(data)
    if not mime or len(data) > MAX_BYTES:
        return None
    return mime, base64.b64encode(data).decode("ascii")
