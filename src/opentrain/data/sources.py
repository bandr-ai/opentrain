"""Rows from wherever a dataset lives, in whatever file format it is in.

Every source comes down to files on this machine: a local file or folder, an http(s) URL, an ``s3://`` or
``gs://`` object (through the person's own ``aws`` or ``gcloud`` login), or a Kaggle dataset or competition.
Downloads are streamed to disk, never held whole in memory; archives are unpacked to disk. Then one reader
takes any table: CSV, TSV, JSON, JSONL, Parquet, Excel, gzipped or not, reading only the rows asked for.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from opentrain.data.datasets import KAGGLE, DatasetError, kaggle_auth, parse_bytes

TABLES = (".csv", ".tsv", ".jsonl", ".ndjson", ".json", ".parquet", ".pq", ".xlsx", ".xls")
"""Table files, also gzipped (``.csv.gz``)."""
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz")


def is_remote(where: str) -> bool:
    return bool(re.match(r"^(https?|s3|gs)://", where or ""))


def _suffix(name: str) -> str:
    n = name.lower().removesuffix(".gz")
    return next((s for s in TABLES if n.endswith(s)), "")


def download(where: str, dest: Path, *, headers: dict[str, str] | None = None) -> Path:
    """A remote file onto disk under ``dest`` (a folder), streamed. s3:// and gs:// use the person's own CLI
    login, so a private bucket works exactly when it works for them."""
    dest.mkdir(parents=True, exist_ok=True)
    name = Path(urllib.parse.urlparse(where).path).name or "download"
    out = dest / name
    if where.startswith(("s3://", "gs://")):
        folder = where.endswith("/")
        if folder:
            out = dest / "folder"
        cli = (["aws", "s3", "cp", "--no-progress"] if where.startswith("s3://") else ["gcloud", "storage", "cp"]) \
            + (["--recursive"] if folder else []) + [where, str(out)]
        if not shutil.which(cli[0]):
            raise DatasetError(f"reading {where} needs the {cli[0]} CLI, logged in (or give an https:// link to it)")
        r = subprocess.run(cli, capture_output=True, text=True, timeout=3600)  # noqa: S603 - fixed argv
        if r.returncode:
            raise DatasetError(f"{cli[0]} could not copy {where}: {(r.stderr or r.stdout).strip()[-300:]}")
        return out
    req = urllib.request.Request(where, headers={"User-Agent": "opentrain", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=300) as r, out.open("wb") as fh:  # noqa: S310 - http(s) only
            cd = r.headers.get("Content-Disposition") or ""
            shutil.copyfileobj(r, fh, 1 << 20)
    except urllib.error.HTTPError as exc:
        raise DatasetError(f"{where}: HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DatasetError(f"{where}: {exc}") from None
    m = re.search(r'filename="?([^";]+)', cd)
    if m and Path(m.group(1)).name != out.name:  # the server's own name says what the file is
        out = out.rename(dest / Path(m.group(1)).name)
    return out


def unpack(path: Path) -> Path:
    """An archive as a folder beside it (once); anything else as it is."""
    n = path.name.lower()
    if path.is_dir() or _suffix(n) or not n.endswith(ARCHIVES) and not _is_zip(path):  # .xlsx is a zip too
        return path
    out = path.parent / (path.name + ".d")
    if not out.exists():
        tmp = path.parent / (path.name + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            shutil.unpack_archive(str(path), str(tmp), format="zip" if _is_zip(path) else None)
        except (shutil.ReadError, ValueError, OSError) as exc:
            raise DatasetError(f"could not unpack {path.name}: {exc}") from None
        tmp.rename(out)
    return out


def _is_zip(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(4) == b"PK\x03\x04"
    except OSError:
        return False


def tables(root: Path) -> list[Path]:
    """The table files in a folder (archives in it unpacked), largest first."""
    root = unpack(root)
    if root.is_file():
        return [root] if _suffix(root.name) else []
    found = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts):
            if p.name.lower().endswith(ARCHIVES):
                found += tables(p)
            elif _suffix(p.name):
                found.append(p)
    return sorted(found, key=lambda p: -p.stat().st_size)


def pick(root: Path, file: str | None) -> Path:
    """The table to read: the one named (a name or a path inside), else the largest."""
    found = tables(root)
    if file:
        want = file.strip("/")
        found = [p for p in found if p.name == want or p.as_posix().endswith("/" + want)]
    if not found:
        inside = sorted(p.name for p in unpack(root).rglob("*") if p.is_file())[:20] if unpack(root).is_dir() \
            else [root.name]
        raise DatasetError(f"no {'file ' + file if file else 'table (' + ', '.join(TABLES) + ')'} there; "
                           f"it has: {', '.join(inside) or 'nothing'}")
    return found[0]


def _open_text(path: Path):
    raw = gzip.open(path, "rb") if path.name.lower().endswith(".gz") else path.open("rb")
    return io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="")


def _lines(path: Path) -> Iterator[dict[str, Any]]:
    with _open_text(path) as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise DatasetError(f"{path.name} line {n} is not JSON: {exc}") from None


def _with_library(module: str, package: str, code: str, path: Path, limit: int) -> list[dict[str, Any]]:
    """Read with a library OpenTrain does not install by default: here when it is installed, else in a
    throwaway ``uv`` environment that has it (as Harbor is run)."""
    try:
        __import__(module)
    except ImportError:
        if not shutil.which("uv"):
            raise DatasetError(f"reading {path.name} needs {package}: pip install {package} "
                               "(or opentrain-cli[data])") from None
        r = subprocess.run(["uv", "run", "-q", "--no-project", "--with", package, "python", "-I", "-c",  # noqa: S603
                            code, str(path), str(limit)], capture_output=True, text=True, timeout=1800)
        if r.returncode:
            raise DatasetError(f"could not read {path.name}: {r.stderr.strip()[-300:]}") from None
        return [json.loads(ln) for ln in r.stdout.splitlines() if ln.strip()]
    ns: dict[str, Any] = {"__name__": "opentrain_reader"}
    exec(code, ns)  # noqa: S102 - our own reader, defined below
    return list(ns["rows"](str(path), limit))


PARQUET = '''
import json, sys
def rows(path, limit):
    import pyarrow.parquet as pq
    n = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        for r in batch.to_pylist():
            if n >= limit:
                return
            n += 1
            yield r
if __name__ == "__main__":
    for r in rows(sys.argv[1], int(sys.argv[2])):
        print(json.dumps(r, default=str))
'''

EXCEL = '''
import json, sys
def rows(path, limit):
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    it = ws.iter_rows(values_only=True)
    head = [str(h) if h is not None else f"column_{i}" for i, h in enumerate(next(it, ()))]
    for n, r in enumerate(it):
        if n >= limit:
            return
        yield {h: v for h, v in zip(head, r)}
if __name__ == "__main__":
    for r in rows(sys.argv[1], int(sys.argv[2])):
        print(json.dumps(r, default=str))
'''


def read_table(path: Path, limit: int) -> list[dict[str, Any]]:
    """Up to ``limit`` rows of one table file; line formats are read lazily, so a big file costs its first rows."""
    kind = _suffix(path.name)
    if kind in (".parquet", ".pq"):
        return _with_library("pyarrow", "pyarrow", PARQUET, path, limit)
    if kind in (".xlsx", ".xls"):
        return _with_library("openpyxl", "openpyxl", EXCEL, path, limit)
    if kind in (".csv", ".tsv"):
        csv.field_size_limit(1 << 30)
        with _open_text(path) as fh:
            reader = csv.DictReader(fh, delimiter="\t" if kind == ".tsv" else ",")
            return [dict(r) for _, r in zip(range(limit), reader)]
    if kind in (".jsonl", ".ndjson"):
        return [r for _, r in zip(range(limit), _lines(path))]
    with _open_text(path) as fh:  # .json: a list, an object holding one, or JSON lines under a .json name
        head = fh.read(1 << 16).lstrip()
    if head.startswith("{") and "\n{" in head:
        try:
            json.loads(head.split("\n", 1)[0])
            return [r for _, r in zip(range(limit), _lines(path))]
        except ValueError:
            pass
    with _open_text(path) as fh:
        return parse_bytes(fh.read().encode(), path.name.removesuffix(".gz"))[:limit]


def kaggle_files(ref: str, dest: Path) -> Path:
    """A Kaggle dataset (``owner/name``) or competition (``competitions/<name>``), downloaded and unpacked."""
    m = re.fullmatch(r"competitions/([\w.-]+)", ref or "")
    if not m and not re.fullmatch(r"[\w.-]+/[\w.-]+", ref or ""):
        raise DatasetError(f"{ref!r} is not a Kaggle dataset (owner/name) or competition (competitions/<name>)")
    url = f"{KAGGLE}/competitions/data/download-all/{m.group(1)}" if m else f"{KAGGLE}/datasets/download/{ref}"
    dest = dest / re.sub(r"[^\w.-]+", "_", ref)
    done = next(dest.glob("*.d"), None) if dest.exists() else None
    if done:
        return done
    try:
        return unpack(download(url, dest, headers=kaggle_auth()))
    except DatasetError as exc:
        if "HTTP 403" in str(exc) and m:
            raise DatasetError(f"Kaggle refused {ref}: accept the competition's rules at "
                               f"kaggle.com/competitions/{m.group(1)}/rules with the account in /connect kaggle, "
                               "then try again") from None
        if "HTTP 401" in str(exc) or "HTTP 403" in str(exc):
            raise DatasetError(f"Kaggle refused {ref}: connect a Kaggle key (/connect kaggle), or it is private") \
                from None
        raise


def locate(where: str, cache: Path) -> Path:
    """Files on this machine for ``where``: a local path, a URL, s3:// or gs://, or ``kaggle:<ref>``."""
    if where.startswith("kaggle:"):
        return kaggle_files(where.removeprefix("kaggle:"), cache / "kaggle")
    if is_remote(where):
        import hashlib

        key = hashlib.sha256(where.encode()).hexdigest()[:16]
        dest = cache / "remote" / key
        got = [p for p in dest.iterdir() if not p.name.endswith((".part", ".d"))] if dest.exists() else []
        return unpack(got[0] if got else download(where, dest))
    p = Path(where).expanduser()
    if not p.exists():
        raise DatasetError(f"no such file or folder: {p}")
    return unpack(p) if p.is_file() else p


def read(where: str, cache: Path, *, file: str | None = None, limit: int = 2000) -> tuple[list[dict[str, Any]], dict]:
    """Up to ``limit`` rows from ``where`` (see :func:`locate`), and where they came from."""
    table = pick(locate(where, cache), file)
    rows = read_table(table, max(1, int(limit)))
    bad = next((i for i, r in enumerate(rows) if not isinstance(r, dict)), None)
    if bad is not None:
        raise DatasetError(f"{table.name}: row {bad + 1} is not an object with named fields")
    return rows, {"from": where, "file": table.name}
