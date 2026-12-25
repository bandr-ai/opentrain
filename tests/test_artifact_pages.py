"""Artifacts drawn as one finished page: charts to scale, agent HTML kept static, one renderer."""

import pytest

from opentrain.app import artifact_page as ap
from opentrain.app import artifacts as art
from opentrain.kernel.state import state_dir

TEXT = [{"type": "text", "text": "x"}, {"type": "stats", "items": [{"label": "tasks", "value": 6}]}]


def test_ticks_are_round_and_cover_the_range():
    t, step = ap.ticks(0, 0.93)
    assert t[0] == 0 and t[-1] >= 0.93 and step in (0.2, 0.25)
    t, step = ap.ticks(3, 1206)
    assert t[0] == 0 and t[-1] >= 1206 and step in (200, 250, 500)


def test_a_line_chart_is_drawn_to_scale_in_the_page_colours():
    b = {"type": "chart", "kind": "line", "title": "Training loss", "x_label": "step",
         "series": [{"name": "loss", "points": [[0, 2.0], [10, 1.0], [20, 0.5]]}]}
    svg = ap.chart_svg(b)
    assert svg.startswith("<figure>") and "<polyline" in svg and "var(--c1)" in svg
    assert ">0.5<" in svg  # the last value is labelled
    assert "#" not in svg.split("<svg", 1)[1].split("</svg>")[0].replace("&#", "")  # no fixed colours


def test_a_bar_chart_groups_series_by_category():
    b = {"type": "chart", "kind": "bar", "unit": "%", "max": 100,
         "series": [{"name": "base", "points": [["css", 30], ["api", 0]]},
                    {"name": "trained", "points": [["css", 60], ["api", 10]]}]}
    svg = ap.chart_svg(b)
    assert svg.count("</title></path>") == 4 and ">100%<" in svg and 'class="legend"' in svg


def test_agent_html_stays_static():
    dirty = ('<div class="tl" onclick="steal()"><script>fetch("https://x.example")</script>'
             '<a href="javascript:alert(1)">x</a><iframe src="https://x.example"></iframe>'
             '<style>.tl{color:var(--ink)}</style><svg viewBox="0 0 10 10"><rect width="5" height="5" fill="var(--c1)"/></svg></div>')
    clean = ap.clean_html(dirty)
    for bad in ("<script", "onclick", "javascript:", "<iframe"):
        assert bad not in clean
    assert "<style>" in clean and "<svg" in clean


def test_new_blocks_are_checked(tmp_path):
    ok = [{"type": "callout", "tone": "warn", "title": "Few tasks", "text": "6 held-out tasks."},
          {"type": "chart", "kind": "line", "series": [{"name": "loss", "points": [[0, 1], [1, 0.5]]}]},
          {"type": "html", "html": "<p>hi</p><script>x()</script>"}]
    a = art.save(tmp_path, kind="run_page", title="Run", blocks=ok)
    assert "<script" not in a["blocks"][2]["html"]
    for bad in ({"type": "callout", "tone": "loud", "text": "x"},
                {"type": "chart", "kind": "pie", "series": [{"points": [[0, 1]]}]},
                {"type": "chart", "series": [{"points": [1, 2]}]},
                {"type": "html", "html": "x" * (art.MAX_HTML + 1)}):
        with pytest.raises(art.ArtifactError):
            art.save(tmp_path, kind="run_page", title="Run", blocks=[bad])


def test_the_page_is_the_same_in_the_app_and_shared(tmp_path):
    a = art.save(tmp_path, kind="run_page", title="Run <1>", blocks=TEXT,
                 decision={"question": "Go?", "options": ["yes", "no"]})
    shared, inside = art.to_html(a), art.to_html(a, embed=True, theme="dark")
    assert "Run &lt;1&gt;" in shared and "Go?" in shared  # the shared page carries the decision
    assert "Go?" not in inside and 'data-theme="dark"' in inside  # the app draws the decision itself


def test_inside_the_app_the_title_is_said_once(tmp_path):
    a = art.save(tmp_path, kind="run_page", title="Run <1>", summary="It **worked**.", blocks=TEXT)
    shared, inside = art.to_html(a), art.to_html(a, embed=True)
    # the shared page is whole: kind and time, the title as its heading, the summary
    assert "<h1>Run &lt;1&gt;</h1>" in shared and 'class="eyebrow"' in shared
    assert shared.count("<b>worked</b>") == 1
    # inside the app, the app draws the kind, time and title above the frame: the page starts at its summary
    assert "<h1>" not in inside and 'class="eyebrow"' not in inside
    assert inside.count("<b>worked</b>") == 1 and "<title>Run &lt;1&gt;</title>" in inside
    plain = art.to_html(art.save(tmp_path, kind="run_page", title="Plain", blocks=TEXT), embed=True)
    assert "<header>" not in plain  # no summary: no empty header either


def test_the_page_route_forbids_scripts_and_outside_loads(live):
    import urllib.request

    c = live.client(live.proj)
    c.get("/api/status")  # opens the project, so its state folder exists
    art.save(state_dir(live.proj), kind="run_page", title="Run", blocks=TEXT)
    req = urllib.request.Request(c._url("/api/artifacts/run-page-1/html", {"embed": "1"}), headers=c.headers)
    with urllib.request.urlopen(req) as r:
        csp, body = r.headers["Content-Security-Policy"], r.read().decode()
    assert "default-src 'none'" in csp and "script-src" not in csp and "frame-ancestors 'self'" in csp
    assert 'class="embed"' in body


def test_flow_groups_only_explicit_adjacent_parallel_steps():
    html = ap.block({"type": "flow", "steps": [
        {"label": "Prepare", "state": "done"},
        {"label": "Score A", "parallel_group": "score"},
        {"label": "Score B", "parallel_group": "score"},
        {"label": "Compare"},
    ]})
    assert html.count('class="flow-stage"') == 3
    assert html.count("Planned in parallel") == 1
    assert "Workflow snapshot" in html
    assert "<svg" not in html  # plain bordered boxes, no hand-drawn outline


def test_a_flow_of_parts_draws_no_status_and_a_bar_keeps_its_note_apart():
    """On 2026-12-24 a data page drew prompts.csv as "1 · Planned" under "Workflow snapshot", and a bar of score 4.47
    from 36 rows read "4.4736 rows"."""
    parts = ap.block({"type": "flow", "steps": [{"label": "prompts.csv"}, {"label": "ratings.jsonl"}]})
    assert "Planned" not in parts and "Workflow snapshot" not in parts and "prompts.csv" in parts
    bar = ap.block({"type": "bars", "items": [{"label": "Hindi reply", "value": 4.47, "max": 5, "note": "36 rows"}]})
    assert '<span class="v">4.47</span>' in bar and '<span class="bn">36 rows</span>' in bar  # one number at the end


def test_a_split_shows_each_part_of_one_whole_and_folds_a_long_tail():
    html = ap.block({"type": "split", "items": [{"label": "on topic", "value": 41}, {"label": "off topic", "value": 199}]})
    assert ">17%<" in html and ">83%<" in html and "<b>199</b>" in html
    many = ap.block({"type": "split", "items": [{"label": f"k{i}", "value": 10 - i} for i in range(8)]})
    assert many.count('class="sg') == 6 and "3 more" in many
    part = ap.block({"type": "split", "items": [{"label": "checked", "value": 30}], "total": 120})
    assert "the rest" in part and ">25%<" in part


def test_a_matrix_shades_by_size_and_outlines_agreement():
    html = ap.block({"type": "matrix", "rows": ["1", "2"], "columns": ["1", "2"], "values": [[8, 1], [2, 30]],
                     "diagonal": True, "totals": True})
    assert html.count('class="dg') + html.count(' dg"') == 2  # the two cells where the raters agree
    assert 'class="hi dg"' in html  # the largest cell is dark enough to carry light text
    assert ">41<" in html  # the grand total


def test_matrix_values_must_fit_its_rows_and_columns():
    with pytest.raises(art.ArtifactError):
        art.check_blocks([{"type": "matrix", "rows": ["a", "b"], "columns": ["x"], "values": [[1]]}])
    assert art.check_blocks([{"type": "matrix", "rows": ["a"], "columns": ["x", "y"], "values": [[1, 2]]}])


def test_a_bar_chart_keeps_thin_bars_with_tooltips_and_greys_what_is_not_the_point():
    html = ap.block({"type": "chart", "kind": "bar", "highlight": ["off"],
                     "series": [{"name": "rows", "points": [["on", 41], ["off", 199]]}]})
    assert html.count("</title></path>") == 2 and "off: 199" in html
    assert html.count('fill-opacity="0.45"') == 1  # "on" recedes
    widths = [float(w) for w in __import__("re").findall(r"H([\d.]+)Q", html)]
    assert widths  # rounded data ends are drawn as paths


def test_a_word_unit_is_said_once_and_a_symbol_rides_on_each_number():
    """On 2026-12-24 a matrix with unit "rows" printed "9rows" in every cell."""
    grid = ap.block({"type": "matrix", "rows": ["a"], "columns": ["x"], "values": [[9]], "unit": "rows"})
    assert "9rows" not in grid and ">9<" in grid and "(rows)" in grid and "a · x: 9 rows" in grid
    words = ap.chart_svg({"kind": "bar", "unit": "rows", "series": [{"name": "n", "points": [["1", 72]]}]})
    assert "72rows" not in words and ">rows<" in words  # named once, on the axis
    pct = ap.chart_svg({"kind": "bar", "unit": "%", "series": [{"name": "n", "points": [["a", 40]]}]})
    assert ">40%<" in pct


def test_a_page_with_a_wrong_kind_of_value_still_draws():
    chart = {"type": "chart", "kind": "bar", "series": [{"name": "a", "points": [["x", 1], ["y", 2]]}]}
    for odd in (True, 3, "x", {"x": 1}, None):
        assert "<svg" in ap.block({**chart, "highlight": odd})
    for odd in (["done"], {"is": "done"}, 1):
        assert "Train" in ap.block({"type": "flow", "steps": [{"label": "Train", "state": odd}, {"label": "Score"}]})
