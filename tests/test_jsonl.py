"""JSON Lines split at newlines only: a row holding U+2028 (kept raw by ensure_ascii=False) is one row."""

from opentrain import jsonl
from opentrain.data import datasets


def test_a_row_with_a_line_separator_inside_a_string_stays_one_row():
    text = '{"a": "x\u2028y\u0085z"}\n{"b": 1}\r\n\n'
    assert len(text.splitlines()) > 3  # what the readers used to split on
    assert jsonl.loads(text) == [{"a": "x\u2028y\u0085z"}, {"b": 1}]
    assert jsonl.lines("a\nb\n") == ["a", "b"] and jsonl.lines("") == []


def test_the_dataset_store_reads_back_what_it_wrote(tmp_path):
    rows = [{"id": "r1", "prompt": "line one\u2028line two", "completion": "ok\u2029"}, {"id": "r2", "prompt": "p"}]
    p = tmp_path / "rows.jsonl"
    datasets._write(p, rows)
    assert datasets._read(p) == rows and datasets._count(p) == 2
