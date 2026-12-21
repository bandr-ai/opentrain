"""Rows from wherever a dataset lives (here, a URL, a bucket, Kaggle), in whatever table format."""

from __future__ import annotations

import gzip
import http.server
import json
import threading
import zipfile

import pytest

from opentrain.data import sources
from opentrain.data.datasets import DatasetError, read_kaggle


def _rows(n):
    return [{"question": f"what is {i}+1", "answer": str(i + 1)} for i in range(n)]


def test_every_line_format_reads_only_the_rows_asked_for(tmp_path):
    (tmp_path / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _rows(50)))
    with gzip.open(tmp_path / "b.csv.gz", "wt") as fh:
        fh.write("question,answer\n" + "".join(f"q{i},{i}\n" for i in range(30)))
    (tmp_path / "c.tsv").write_text("question\tanswer\nx\ty\n")
    (tmp_path / "d.json").write_text(json.dumps({"data": _rows(3)}))
    (tmp_path / "e.json").write_text("".join(json.dumps(r) + "\n" for r in _rows(4)))  # JSON lines named .json
    assert len(sources.read(str(tmp_path / "a.jsonl"), tmp_path, limit=5)[0]) == 5
    assert sources.read(str(tmp_path / "b.csv.gz"), tmp_path, limit=2)[0] == [{"question": "q0", "answer": "0"},
                                                                              {"question": "q1", "answer": "1"}]
    assert sources.read(str(tmp_path / "c.tsv"), tmp_path)[0] == [{"question": "x", "answer": "y"}]
    assert len(sources.read(str(tmp_path / "d.json"), tmp_path)[0]) == 3
    assert len(sources.read(str(tmp_path / "e.json"), tmp_path)[0]) == 4


def test_an_import_spreads_across_a_sorted_table(tmp_path):
    rows = [{"text": f"t{i}", "label": "neg" if i < 600 else "pos"} for i in range(1000)]
    (tmp_path / "sorted.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "sorted.csv").write_text("text,label\n" + "".join(f"{r['text']},{r['label']}\n" for r in rows))
    for name in ("sorted.jsonl", "sorted.csv"):
        got, src = sources.read(str(tmp_path / name), tmp_path, limit=100, spread=True)
        assert len(got) == 100 and {r["label"] for r in got} == {"neg", "pos"} and src["rows_total"] == 1000
        assert got == sources.read(str(tmp_path / name), tmp_path, limit=100, spread=True)[0]
        pos = [int(r["text"][1:]) for r in got]
        assert pos == sorted(pos)
    got, src = sources.read(str(tmp_path / "sorted.jsonl"), tmp_path, limit=5000, spread=True)
    assert got == rows and "rows_total" not in src  # all of it fits: as before
    assert sources.read(str(tmp_path / "sorted.jsonl"), tmp_path, limit=3)[0] == rows[:3]  # unspread: the head


def test_a_folder_or_archive_gives_its_largest_table_or_the_one_named(tmp_path):
    with zipfile.ZipFile(tmp_path / "set.zip", "w") as z:
        z.writestr("README.md", "hi")
        z.writestr("small.csv", "q,a\n1,2\n")
        z.writestr("data/train.jsonl", "".join(json.dumps(r) + "\n" for r in _rows(40)))
    rows, got = sources.read(str(tmp_path / "set.zip"), tmp_path)
    assert len(rows) == 40 and got["file"] == "train.jsonl"
    assert sources.read(str(tmp_path / "set.zip"), tmp_path, file="small.csv")[0] == [{"q": "1", "a": "2"}]
    with pytest.raises(DatasetError, match="no file nope.csv there; it has: .*README.md"):
        sources.read(str(tmp_path / "set.zip"), tmp_path, file="nope.csv")


def test_parquet_is_read_in_batches(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    pq.write_table(pa.Table.from_pylist(_rows(2000)), tmp_path / "t.parquet")
    rows, got = sources.read(str(tmp_path / "t.parquet"), tmp_path, limit=700)
    assert len(rows) == 700 and rows[699] == {"question": "what is 699+1", "answer": "700"}


def test_excel_is_a_table_not_an_archive(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    wb.active.append(["question", "answer"])
    wb.active.append(["2+2", 4])
    wb.save(tmp_path / "t.xlsx")
    assert sources.read(str(tmp_path / "t.xlsx"), tmp_path)[0] == [{"question": "2+2", "answer": 4}]


def test_a_table_format_needing_a_missing_library_says_how_to_get_it(tmp_path, monkeypatch):
    (tmp_path / "t.parquet").write_bytes(b"PAR1")
    monkeypatch.setattr(sources, "_with_library", lambda m, pkg, code, p, n: (_ for _ in ()).throw(
        DatasetError(f"reading {p.name} needs {pkg}")))
    with pytest.raises(DatasetError, match="needs pyarrow"):
        sources.read(str(tmp_path / "t.parquet"), tmp_path)


def _reader(code):
    ns = {"__name__": "opentrain_reader"}
    exec(code, ns)  # noqa: S102 - the readers sources.py runs
    return ns


def test_the_library_readers_draw_the_same_spread_as_the_streaming_path():
    from opentrain.data.datasets import spread

    for n, k, seed in ((1000, 50, "a.parquet:a"), (30, 50, "x"), (500, 7, "y")):
        assert _reader(sources.READER)["spread"](iter(range(n)), k, seed) == spread(iter(range(n)), k, seed)


class _Parquet:
    """pyarrow.parquet as the reader uses it: metadata row counts, row groups read one at a time."""

    groups = [list(range(s, s + 1000)) for s in range(0, 100_000, 1000)]
    read: list[int] = []

    class ParquetFile:
        def __init__(self, path):
            g = _Parquet.groups
            self.num_row_groups = len(g)
            self.metadata = type("M", (), {"num_rows": sum(map(len, g)),
                                           "row_group": lambda self, i: type("G", (), {"num_rows": len(g[i])})()})()

        def read_row_group(self, i):
            _Parquet.read.append(i)
            rows = [{"n": n} for n in _Parquet.groups[i]]
            return type("T", (), {"take": lambda self, idx: type("L", (), {
                "to_pylist": lambda self: [rows[j] for j in idx]})()})()

        def iter_batches(self, batch_size):
            raise AssertionError("a spread read never reads every batch")


def test_a_big_parquet_is_spread_from_its_metadata_reading_only_the_row_groups_drawn(monkeypatch):
    """A multi-million-row Parquet file was read whole and every row sent back over the pipe, then sampled. The
    rows are drawn from its metadata row count, where the library reads, and only their row groups are read."""
    import sys
    import types

    pa = types.ModuleType("pyarrow")
    pa.parquet = _Parquet
    monkeypatch.setitem(sys.modules, "pyarrow", pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", _Parquet)
    table = _reader(sources.PARQUET)["table"]
    _Parquet.read = []
    rows, total = table("big.parquet", 30, "where:big.parquet")
    got = [r["n"] for r in rows]
    assert total == 100_000 and len(got) == 30 and got == sorted(got) and len(set(got)) == 30
    assert len(_Parquet.read) <= 30 and got[0] < 20_000 and got[-1] > 80_000  # across the table, not its head
    assert table("big.parquet", 30, "where:big.parquet")[0] == rows  # the same seed, the same rows
    assert table("big.parquet", 30, "another")[0] != rows


def test_the_reader_subprocess_sends_back_only_the_rows_drawn():
    """What ``uv run`` prints when the library is not installed here: the table's row count, then the drawn rows,
    parsed into the same rows the in-process reader returns."""
    import subprocess
    import sys

    code = sources.READER + ("def table(path, limit, seed):\n"
                             "    return spread(({'n': n} for n in range(int(path))), limit, seed)\n") + sources.MAIN
    r = subprocess.run([sys.executable, "-I", "-c", code, "50000", "20", json.dumps("s")], capture_output=True,
                       text=True, check=True)
    assert len(r.stdout.splitlines()) == 21
    assert sources._parsed(r.stdout) == _reader(code)["table"]("50000", 20, "s")
    assert sources._parsed(r.stdout)[1] == 50000


def test_a_spread_import_of_a_library_table_asks_the_reader_for_only_the_rows_it_keeps(tmp_path, monkeypatch):
    (tmp_path / "t.xlsx").write_bytes(b"PK\x03\x04")
    asked = []

    def reader(module, package, code, path, limit, seed=None):
        asked.append((package, limit, seed))
        return [{"n": 1}], 5000

    monkeypatch.setattr(sources, "_with_library", reader)
    rows, src = sources.read(str(tmp_path / "t.xlsx"), tmp_path, limit=100, spread=True)
    assert asked == [("openpyxl", 100, f"{tmp_path / 't.xlsx'}:t.xlsx")] and src["rows_total"] == 5000


def test_a_url_is_streamed_to_disk_once(tmp_path):
    body = "".join(json.dumps(r) + "\n" for r in _rows(12)).encode()
    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Disposition", 'attachment; filename="rows.jsonl"')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/download?id=7"
    try:
        assert len(sources.read(url, tmp_path)[0]) == 12
        assert sources.read(url, tmp_path, limit=3)[1]["file"] == "rows.jsonl" and hits == ["/download?id=7"]
    finally:
        srv.shutdown()


def test_a_bucket_needs_the_persons_own_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(sources.shutil, "which", lambda name: None)
    with pytest.raises(DatasetError, match="needs the aws CLI"):
        sources.read("s3://bucket/rows.jsonl", tmp_path)
    with pytest.raises(DatasetError, match="needs the gcloud CLI"):
        sources.read("gs://bucket/rows.jsonl", tmp_path)


def test_kaggle_datasets_and_competitions_are_unpacked_on_disk(tmp_path, monkeypatch):
    got = []

    def download(url, dest, headers=None):
        got.append(url)
        if "competitions" in url and "titanic" not in url:
            raise DatasetError(f"{url}: HTTP 403")
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest / "x.zip", "w") as z:
            z.writestr("train.csv", "q,a\n1,2\n3,4\n")
        return dest / "x.zip"

    monkeypatch.setattr(sources, "download", download)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "t")
    rows, src = read_kaggle("someone/sums", cache=tmp_path)
    assert rows == [{"q": "1", "a": "2"}, {"q": "3", "a": "4"}] and src == {"kaggle": "someone/sums", "file": "train.csv"}
    read_kaggle("someone/sums", cache=tmp_path)  # unpacked once
    assert got == ["https://www.kaggle.com/api/v1/datasets/download/someone/sums"]
    assert read_kaggle("competitions/titanic", cache=tmp_path)[0][0] == {"q": "1", "a": "2"}
    with pytest.raises(DatasetError, match="accept the competition's rules"):
        read_kaggle("competitions/secret", cache=tmp_path)


@pytest.mark.parametrize("name", ["../../escaped.txt", "link/escaped.txt"])
def test_a_downloaded_tar_cannot_write_outside_its_folder(tmp_path, name):
    import io
    import tarfile

    from opentrain.data import sources
    from opentrain.data.datasets import DatasetError

    path = tmp_path / "a" / "b" / "set.tar.gz"
    path.parent.mkdir(parents=True)
    with tarfile.open(path, "w:gz") as tar:
        link = tarfile.TarInfo("link")
        link.type, link.linkname = tarfile.SYMTYPE, str(tmp_path)
        tar.addfile(link)
        body = tarfile.TarInfo(name)
        body.size = 2
        tar.addfile(body, io.BytesIO(b"hi"))
    with pytest.raises(DatasetError, match="could not unpack"):
        sources.unpack(path)
    assert not list(tmp_path.rglob("escaped.txt"))


def test_an_ordinary_archive_still_unpacks_and_a_broken_one_is_said(tmp_path):
    import tarfile

    from opentrain.data import sources
    from opentrain.data.datasets import DatasetError

    (tmp_path / "rows.csv").write_text("a,b\n1,2\n")
    with tarfile.open(tmp_path / "set.tgz", "w:gz") as tar:
        tar.add(tmp_path / "rows.csv", "in/rows.csv")
    assert (sources.unpack(tmp_path / "set.tgz") / "in" / "rows.csv").read_text() == "a,b\n1,2\n"
    for broken in ("x.zip", "x.tar"):
        (tmp_path / broken).write_text("not an archive")
        with pytest.raises(DatasetError, match="could not unpack"):
            sources.unpack(tmp_path / broken)
