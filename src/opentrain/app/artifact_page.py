"""An artifact drawn as one finished page: the same page in the app (in a locked frame) and when shared.

One renderer, so the in-app view and the page someone is sent look the same. The page is static:
no scripts and nothing loaded from outside (the route serves it with a CSP that forbids both), so a
page the agent wrote can show anything but can send nothing anywhere. Charts are drawn here as SVG,
to scale, in the page's own colour tokens, so they read in light and dark.
"""

from __future__ import annotations

import html
import math
import re
from pathlib import Path
from typing import Any

APP_ASSETS = Path(__file__).resolve().parents[1] / "web" / "app" / "assets"

# Reading column; the summary sits before the detail. Colours are tokens, defined for light, for a
# dark system setting, and for an explicit choice either way (the app passes ?theme=).
CSS = """
:root{
  --bg:#fafaf8;--ink:#17181b;--muted:#55585e;--faint:#8a8d93;--line:#e1e1dc;--soft:#ecece8;--raised:#ffffff;
  --good:#2b7a4b;--bad:#c0392b;--warn:#a8650a;--info:#2f6fb0;
  --good-bg:#e9f4ec;--bad-bg:#fbeceb;--warn-bg:#f9f0e4;--info-bg:#eaf0fa;
  --c1:#b0730a;--c2:#2f6fb0;--c3:#2b7a4b;--c4:#7a5ea8;--c5:#c0392b;
  --display:"Geist",ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --text:"Geist",ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --mono:"Geist Mono","SF Mono",ui-monospace,Menlo,Consolas,monospace;
  color-scheme:light}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --bg:#16181c;--ink:#e8e6e1;--muted:#a7a9ad;--faint:#6f737a;--line:#2a2e35;--soft:#101215;--raised:#1c1f24;
  --good:#7fd88f;--bad:#ff8a80;--warn:#f0b45a;--info:#8ab4ff;
  --good-bg:#14261a;--bad-bg:#2c1716;--warn-bg:#2a2114;--info-bg:#152238;
  --c1:#f2b33d;--c2:#8ab4e8;--c3:#7bc98f;--c4:#c3a6f0;--c5:#f0776c;color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#16181c;--ink:#e8e6e1;--muted:#a7a9ad;--faint:#6f737a;--line:#2a2e35;--soft:#101215;--raised:#1c1f24;
  --good:#7fd88f;--bad:#ff8a80;--warn:#f0b45a;--info:#8ab4ff;
  --good-bg:#14261a;--bad-bg:#2c1716;--warn-bg:#2a2114;--info-bg:#152238;
  --c1:#f2b33d;--c2:#8ab4e8;--c3:#7bc98f;--c4:#c3a6f0;--c5:#f0776c;color-scheme:dark}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 var(--text)}
main{max-width:860px;margin:0 auto;padding-block:28px 56px;
  padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));
  display:flex;flex-direction:column;gap:28px}
body.embed{background:transparent}
.embed main{padding:0 0 8px;max-width:none;gap:24px}
.embed .lead{font-size:15px;line-height:23px}
header{display:flex;flex-direction:column;gap:8px}
.eyebrow{font:500 13px/1.2 var(--text);color:var(--muted)}
h1{font:650 30px/1.15 var(--display);margin:0;text-wrap:balance;letter-spacing:-.01em}
.lead{margin:0;color:var(--muted);font-size:16px;max-width:65ch}
section{display:flex;flex-direction:column;gap:12px;min-width:0}
h2{font:600 15px/1.3 var(--display);margin:0;padding-top:20px;border-top:1px solid var(--line);text-wrap:balance}
p{margin:0;max-width:68ch}
.prose{display:flex;flex-direction:column;gap:10px}
code{font:.88em var(--mono);background:var(--soft);padding:.1em .35em;border-radius:4px}
a{color:var(--info)}
.num{font-variant-numeric:tabular-nums}
/* figures that lead the page */
.stats{display:flex;flex-wrap:wrap;gap:1px;background:var(--line);
  border:1px solid var(--line);border-radius:10px;overflow:hidden}
.stat{flex:1 1 170px;background:var(--raised);padding:14px 16px;display:flex;flex-direction:column;gap:4px;min-width:0}
.stat .k{font:500 13px/1.2 var(--text);color:var(--muted)}
.stat .v{font:650 28px/1.1 var(--display);font-variant-numeric:tabular-nums;letter-spacing:-.01em}
.stat .n{font-size:13px;color:var(--muted);line-height:1.4}
.t-good{color:var(--good)}.t-bad{color:var(--bad)}.t-warn{color:var(--warn)}.t-info{color:var(--info)}
/* horizontal bars: one scale per group */
.bars{display:grid;gap:10px;font-size:14px}
.br{display:grid;grid-template-columns:minmax(110px,32%) 1fr auto;gap:1px 14px;align-items:center}
.br .l{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.br .bn{grid-column:1/-1;font-size:12.5px;line-height:1.35;color:var(--muted);min-width:0}
.track{height:8px;background:var(--soft);border-radius:4px;overflow:hidden}
.fill{height:100%;background:var(--c1);border-radius:4px}
.br .v{color:var(--ink);font-weight:600;font-variant-numeric:tabular-nums;text-align:right;font-size:13px}
/* one whole in parts: a tall segmented bar and a legend that names each part */
.split{display:flex;gap:2px;height:28px;min-width:0}
.sg{min-width:3px;display:flex;align-items:center;padding:0 8px;overflow:hidden;white-space:nowrap;
  font:600 12px/1 var(--text);color:var(--bg);font-variant-numeric:tabular-nums}
.sg:first-child{border-radius:4px 0 0 4px}.sg:last-child{border-radius:0 4px 4px 0}.sg:only-child{border-radius:4px}
.sg.rest{background:var(--soft);color:var(--muted)}
.split-key{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13.5px;color:var(--muted)}
.split-key i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.split-key b{color:var(--ink);font-weight:600;font-variant-numeric:tabular-nums}
/* two things counted against each other: a grid shaded by size, one hue */
.mxw{overflow-x:auto}
.mx{border-collapse:separate;border-spacing:2px;width:auto;font-size:13px}
.mx th{background:none;border:0;padding:4px 8px;font:500 12.5px/1.25 var(--text);color:var(--muted);white-space:normal;max-width:160px}
.mx thead th{text-align:center;vertical-align:bottom}
.mx tbody th{text-align:right}
.mx .ax{color:var(--faint);font-size:12px;text-align:left}
.mx td{border:0;padding:8px 10px;min-width:46px;text-align:center;border-radius:4px;font-variant-numeric:tabular-nums;color:var(--ink)}
.mx td.hi{color:var(--bg);font-weight:600}
.mx td.dg{box-shadow:inset 0 0 0 2px var(--ink)}
.mx td.tot,.mx th.tot{background:none;color:var(--muted);font-weight:600}
/* charts */
figure{margin:0;display:flex;flex-direction:column;gap:8px;min-width:0}
figure svg{width:100%;height:auto;display:block;overflow:visible}
figcaption{font-size:13px;color:var(--muted)}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:var(--muted)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.axis{fill:var(--faint);font:11px var(--text);font-variant-numeric:tabular-nums}
.grid{stroke:var(--line);stroke-width:1}
.base{stroke:var(--faint);stroke-width:1}
.vlabel{fill:var(--ink);font:600 11.5px var(--text);font-variant-numeric:tabular-nums}
/* tables */
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th{font:600 13px/1.2 var(--text);color:var(--muted);text-align:left;
  padding:10px 12px;background:var(--soft);border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:9px 12px;border-bottom:1px solid var(--line);vertical-align:top}
tr:last-child td{border-bottom:0}
td.r,th.r{text-align:right;font-variant-numeric:tabular-nums}
.chip{display:inline-block;font:600 11.5px/1 var(--text);padding:4px 8px;border-radius:999px;white-space:nowrap}
.chip.good{color:var(--good);background:var(--good-bg)}.chip.bad{color:var(--bad);background:var(--bad-bg)}
.chip.warn{color:var(--warn);background:var(--warn-bg)}
/* side by side */
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.pane{display:flex;flex-direction:column;gap:6px;min-width:0}
.pane .k{font:500 13px/1.2 var(--text);color:var(--muted)}
pre{margin:0;white-space:pre-wrap;word-break:break-word;font:12.5px/1.55 var(--mono);background:var(--soft);
  border:1px solid var(--line);border-radius:8px;padding:12px;max-height:420px;overflow:auto}
/* callouts: the one thing that needs attention */
.callout{border-radius:10px;padding:14px 16px;display:flex;flex-direction:column;gap:4px;background:var(--info-bg)}
.callout b{font:600 14.5px/1.35 var(--display)}
.callout.good{background:var(--good-bg)}.callout.good b{color:var(--good)}
.callout.warn{background:var(--warn-bg)}.callout.warn b{color:var(--warn)}
.callout.bad{background:var(--bad-bg)}.callout.bad b{color:var(--bad)}
.callout.info b{color:var(--info)}
ul{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:6px;max-width:68ch}
.decision{border:1px solid var(--line);border-radius:10px;padding:16px;display:flex;flex-direction:column;gap:6px;background:var(--raised)}
.decision .opts{display:flex;flex-wrap:wrap;gap:8px}
.decision .opt{border:1px solid var(--line);border-radius:999px;padding:4px 12px;font-size:13.5px}
.decision .opt.on{border-color:var(--ink);font-weight:600}
.custom{min-width:0}
footer{font-size:12.5px;color:var(--faint)}
.flow{list-style:none;margin:0;padding:0;display:grid;gap:22px}
.flow-stage{position:relative;display:grid;justify-items:center;gap:5px;min-width:0}
.flow-stage+.flow-stage::before{content:"↓";position:absolute;top:-23px;line-height:22px;color:var(--muted)}
.flow-row{display:flex;flex-wrap:wrap;gap:10px;width:100%;justify-content:center}
.fs{position:relative;display:grid;align-content:center;justify-items:center;gap:3px;text-align:center;
  box-sizing:border-box;flex:1 1 180px;max-width:340px;padding:12px 16px;min-width:0;
  overflow-wrap:anywhere;--stroke:var(--line);border:1px solid var(--stroke);background:var(--raised);color:var(--ink);border-radius:10px}
.fs b{font:600 15px/1.35 var(--display)}
.fs-n,.flow-caption{font:500 12px/1.35 var(--text);color:var(--muted)}
.fs-note{font-size:13px;color:var(--muted);line-height:1.4}
.fs.done{--stroke:color-mix(in srgb,var(--good) 45%,var(--line))}.fs.running{--stroke:var(--warn)}
.funnel{display:grid;gap:10px}
.fu-row{display:grid;grid-template-columns:minmax(120px,30%) 1fr auto;gap:4px 14px;align-items:center;font-size:14px}
.fu-track{height:14px;background:var(--soft);border-radius:4px;overflow:hidden}
.fu-fill{height:100%;background:var(--c1);border-radius:4px}
.fu-v{font:650 15px/1 var(--display);font-variant-numeric:tabular-nums;text-align:right}
.fu-note{grid-column:2/-1;font-size:12.5px;color:var(--muted);margin-top:-2px}
.fu-row.zero .fu-v{color:var(--bad)}
/* a recipe: Data, Training, Eval as cards; evidence folded below. Plain and large: it is read, not scanned */
.rc{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.rc-card{border:1px solid var(--line);border-radius:12px;background:var(--raised);padding:18px 20px;
  display:flex;flex-direction:column;gap:12px;min-width:0}
.rc-card.wide{grid-column:1/-1}
.rc-h{font:600 16px/1.3 var(--display);color:var(--ink)}
.rc-list{list-style:none;padding:0;margin:0;gap:0;max-width:none}
.rc-list li{padding:10px 0;border-top:1px solid var(--line);display:flex;flex-direction:column;gap:2px;min-width:0}
.rc-list li:first-child{border-top:0;padding-top:0}
.rc-ds{font:600 16px/1.4 var(--text);overflow-wrap:anywhere}
.rc-ds a{text-decoration:none}.rc-ds a:hover{text-decoration:underline}
.rc-meta{font-size:14.5px;line-height:1.5;color:var(--muted);overflow-wrap:anywhere}
.rc-meta a{text-decoration:none}.rc-meta a:hover{text-decoration:underline}
.rc-sub{font:600 13px/1.2 var(--text);color:var(--muted);margin-top:6px}
.rc-plain{margin:0;padding-left:18px;display:flex;flex-direction:column;gap:3px;font-size:15px;max-width:none}
.rc-method{font:650 22px/1.25 var(--display);letter-spacing:-.01em}
.rc-kv{display:grid;grid-template-columns:auto 1fr;column-gap:24px;margin:0;font-size:15px}
.rc-kv dt,.rc-kv dd{margin:0;padding:7px 0;border-top:1px solid var(--line)}
.rc-kv dt:first-of-type,.rc-kv dt:first-of-type+dd{border-top:0}
.rc-kv dt{color:var(--muted);white-space:nowrap}
.rc-kv dd{font-weight:600;font-variant-numeric:tabular-nums;overflow-wrap:anywhere;min-width:0}
.rc-muted{color:var(--muted);font-size:15px;line-height:1.55}
.rc-note{font-size:15px;line-height:1.55}
.rc-note b{font-weight:600}
.rc-steps{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:4px;font-size:15px}
.rc-folds{display:flex;flex-direction:column;gap:10px}
.rc-fold{border:1px solid var(--line);border-radius:12px;padding:0 20px}
.rc-fold summary{cursor:pointer;padding:14px 0;font:600 15px/1.2 var(--text);list-style:none}
.rc-fold summary::-webkit-details-marker{display:none}
.rc-fold summary::before{content:"▸";color:var(--muted);display:inline-block;width:16px}
.rc-fold[open] summary::before{content:"▾"}
.rc-fold summary span{color:var(--muted);font-weight:500}
.rc-fold .rc-list{padding-bottom:14px}
@media (max-width:640px){h1{font-size:25px}.pair{grid-template-columns:1fr}.br{grid-template-columns:minmax(90px,38%) 1fr auto}
  .chart-scroll{overflow-x:auto}.chart-scroll svg{min-width:520px}.rc{grid-template-columns:1fr}}
@media print{.scroll{overflow:visible}}
"""

SERIES = ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)"]
TONES = ("good", "warn", "bad", "info")


def esc(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def inline(text: Any) -> str:
    """A small, safe subset of markdown: **bold**, `code`, [links](https://...)."""
    t = esc(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2" target="_blank" rel="noreferrer">\1</a>', t)


# ---------------------------------------------------------------------------- numbers and scales

def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    m = re.fullmatch(r"\s*[$€£]?\s*(-?[\d,]*\.?\d+)\s*(%|s|ms|x|k|M)?\s*", str(v))
    return float(m.group(1).replace(",", "")) if m else None


def _fmt(v: float, step: float = 1.0) -> str:
    if abs(v) >= 1000 and step >= 1:
        return f"{v:,.0f}"
    if step >= 1 or float(v).is_integer():
        return f"{v:.0f}"
    places = min(4, max(1, -int(math.floor(math.log10(step)))))
    return f"{v:.{places}f}"


def ticks(lo: float, hi: float, n: int = 5) -> tuple[list[float], float]:
    """Round tick values covering [lo, hi], about n of them, and the step between them."""
    if hi == lo:
        hi = lo + (abs(lo) or 1)
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    out, v = [], start
    while v < hi - 1e-9 * step:
        out.append(round(v, 10))
        v += step
    out.append(round(v, 10))
    return out, step


# ---------------------------------------------------------------------------- charts

W, H = 680, 260
ML, MR, MT, MB = 52, 20, 18, 40


def _legend(series: list[dict[str, Any]]) -> str:
    if len(series) < 2:
        return ""
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{SERIES[i % len(SERIES)]}"></i>{esc(s.get("name", ""))}</span>'
        for i, s in enumerate(series)) + "</div>"


def _units(raw: Any) -> tuple[str, str]:
    """(suffix, name) for a unit. A symbol ("%", "s", "$", "ms", "x") rides on every number; a word ("rows",
    "tasks", "tokens") is said once, where the axis or the grid names what it counts, and never glued on."""
    u = str(raw or "").strip()
    if not u:
        return "", ""
    if " " in u or re.fullmatch(r"[^\W\d_]{3,}", u):
        return "", esc(u)
    return esc(u), ""


def chart_svg(b: dict[str, Any]) -> str:
    series = [s for s in b.get("series") or [] if s.get("points")]
    if not series:
        return ""
    unit, name = _units(b.get("unit"))
    if name:
        b = {**b, "y_label": b.get("y_label") or name, "_unit_name": name}
    title = esc(b.get("title") or b.get("y_label") or "chart")
    if b.get("kind") == "bar":
        return _bar_svg(series, unit, title, b)
    return _line_svg(series, unit, title, b)


def _axes(y_ticks: list[float], step: float, y, unit: str, b: dict[str, Any]) -> list[str]:
    out = []
    for t in y_ticks:
        yy = y(t)
        out.append(f'<line class="grid" x1="{ML}" x2="{W - MR}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
        out.append(f'<text class="axis" x="{ML - 8}" y="{yy + 3.5:.1f}" text-anchor="end">{_fmt(t, step)}{unit}</text>')
    if b.get("y_label"):
        out.append(f'<text class="axis" x="{ML}" y="{MT - 6}" text-anchor="start">{esc(b["y_label"])}</text>')
    if b.get("x_label"):
        out.append(f'<text class="axis" x="{W - MR}" y="{H - 4}" text-anchor="end">{esc(b["x_label"])}</text>')
    return out


def _line_svg(series: list[dict[str, Any]], unit: str, title: str, b: dict[str, Any]) -> str:
    pts = [[(_num(p[0]), _num(p[1])) for p in s["points"] if isinstance(p, (list, tuple)) and len(p) >= 2]
           for s in series]
    pts = [[(x, yv) for x, yv in s if x is not None and yv is not None] for s in pts]
    xs = [x for s in pts for x, _ in s]
    ys = [yv for s in pts for _, yv in s]
    if not xs:
        return ""
    lo = min(ys) if min(ys) < 0 or b.get("zero") is False else 0.0
    if b.get("zero") is False:
        pad = (max(ys) - min(ys)) * 0.08 or 1
        lo = min(ys) - pad
    y_ticks, step = ticks(lo, max(ys))
    x0, x1 = min(xs), max(xs)  # the data's own range: no empty tail after the last step
    x_ticks, xstep = ticks(x0, x1, 6)
    x_ticks = [t for t in x_ticks if x0 - 1e-9 <= t <= x1 + 1e-9]
    y0, y1 = y_ticks[0], y_ticks[-1]
    x = lambda v: ML + (v - x0) / ((x1 - x0) or 1) * (W - ML - MR)  # noqa: E731
    y = lambda v: MT + (1 - (v - y0) / ((y1 - y0) or 1)) * (H - MT - MB)  # noqa: E731
    out = _axes(y_ticks, step, y, unit, b)
    for t in x_ticks:
        out.append(f'<text class="axis" x="{x(t):.1f}" y="{H - MB + 16}" text-anchor="middle">{_fmt(t, xstep)}</text>')
    out.append(f'<line class="base" x1="{ML}" x2="{W - MR}" y1="{H - MB}" y2="{H - MB}"/>')
    for i, s in enumerate(pts):
        if not s:
            continue
        s = sorted(s)
        color = SERIES[i % len(SERIES)]
        line = " ".join(f"{x(a):.1f},{y(v):.1f}" for a, v in s)
        if len(pts) == 1 and len(s) > 1:
            area = f"{x(s[0][0]):.1f},{y(y0):.1f} {line} {x(s[-1][0]):.1f},{y(y0):.1f}"
            out.append(f'<polygon points="{area}" fill="{color}" fill-opacity="0.10" stroke="none"/>')
        out.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" '
                   'stroke-linejoin="round" stroke-linecap="round"/>')
        ex, ev = s[-1]
        out.append(f'<circle cx="{x(ex):.1f}" cy="{y(ev):.1f}" r="3.5" fill="{color}"/>')
        out.append(f'<text class="vlabel" x="{min(x(ex), W - MR):.1f}" y="{y(ev) - 9:.1f}" text-anchor="end">'
                   f'{_fmt(ev, step / 10)}{unit}</text>')
    return _figure(out, title, series, b)


def _bar_svg(series: list[dict[str, Any]], unit: str, title: str, b: dict[str, Any]) -> str:
    cats: list[str] = []
    for s in series:
        for p in s["points"]:
            if isinstance(p, (list, tuple)) and len(p) >= 2 and str(p[0]) not in cats:
                cats.append(str(p[0]))
    vals = {(i, str(p[0])): _num(p[1]) for i, s in enumerate(series) for p in s["points"]
            if isinstance(p, (list, tuple)) and len(p) >= 2}
    ys = [v for v in vals.values() if v is not None] or [0.0]
    y_ticks, step = ticks(min(0.0, min(ys)), max(ys) if max(ys) > 0 else 1)
    if b.get("max") is not None and _num(b["max"]) is not None:
        y_ticks, step = ticks(min(0.0, min(ys)), float(_num(b["max"])))
    y0, y1 = y_ticks[0], y_ticks[-1]
    y = lambda v: MT + (1 - (v - y0) / ((y1 - y0) or 1)) * (H - MT - MB)  # noqa: E731
    out = _axes(y_ticks, step, y, unit, b)
    band = (W - ML - MR) / max(len(cats), 1)
    # bars stay thin and the band's leftover is air: a few categories do not become slabs
    bw = min((band * 0.72) / max(len(series), 1), 36.0)
    lit = b.get("highlight")
    hl = {str(h) for h in (lit if isinstance(lit, list) else [] if lit is None else [lit])}  # the categories the chart is about; the rest recede
    labelled = bw >= 14
    for ci, c in enumerate(cats):
        x0 = ML + ci * band + (band - bw * len(series)) / 2
        for si in range(len(series)):
            v = vals.get((si, c))
            if v is None:
                continue
            bx = x0 + si * bw
            w = max(bw - 2, 1)
            top, base = y(max(v, 0)), y(min(v, 0))
            back = bool(hl) and c not in hl
            fill = "var(--faint)" if back else SERIES[si % len(SERIES)]
            fade = ' fill-opacity="0.45"' if back else ""
            name = series[si].get("name")
            tip = (f"{c}{' · ' + str(name) if name and len(series) > 1 else ''}: {_fmt(v, step / 10)}{unit}"
                   + (f" {b['_unit_name']}" if b.get("_unit_name") else ""))
            out.append(f'<path d="{_bar_path(bx, top, w, base - top, v >= 0)}" fill="{fill}"'
                       f'{fade}><title>{esc(tip)}</title></path>')
            if labelled:
                ly = top - 6 if v >= 0 else base + 14
                out.append(f'<text class="vlabel" x="{bx + w / 2:.1f}" y="{ly:.1f}" text-anchor="middle">'
                           f'{_fmt(v, step / 10)}{unit}</text>')
        room = max(6, int(band / 6.6))
        label = c if len(c) <= room else c[:room - 1] + "…"
        out.append(f'<text class="axis" x="{ML + ci * band + band / 2:.1f}" y="{H - MB + 16}" text-anchor="middle">'
                   f"{esc(label)}<title>{esc(c)}</title></text>")
    out.append(f'<line class="base" x1="{ML}" x2="{W - MR}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    return _figure(out, title, series, b)


def _bar_path(x: float, top: float, w: float, h: float, up: bool) -> str:
    """A bar with a 4px rounded data end and a square end on the baseline."""
    h = max(h, 0.5)
    r = min(4.0, w / 2, h)
    if up:
        return (f"M{x:.1f},{top + h:.1f}V{top + r:.1f}Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f}"
                f"H{x + w - r:.1f}Q{x + w:.1f},{top:.1f} {x + w:.1f},{top + r:.1f}V{top + h:.1f}Z")
    return (f"M{x:.1f},{top:.1f}V{top + h - r:.1f}Q{x:.1f},{top + h:.1f} {x + r:.1f},{top + h:.1f}"
            f"H{x + w - r:.1f}Q{x + w:.1f},{top + h:.1f} {x + w:.1f},{top + h - r:.1f}V{top:.1f}Z")


def _figure(parts: list[str], title: str, series: list[dict[str, Any]], b: dict[str, Any]) -> str:
    svg = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{title}" preserveAspectRatio="xMidYMid meet">'
           + "".join(parts) + "</svg>")
    cap = f"<figcaption>{inline(b['note'])}</figcaption>" if b.get("note") else ""
    # on a phone the drawing keeps a readable size and scrolls sideways inside itself, not the page
    return f'<figure>{_legend(series)}<div class="chart-scroll">{svg}</div>{cap}</figure>'


# ---------------------------------------------------------------------------- agent-written HTML

_DROP = re.compile(r"<(script|iframe|object|embed|frame|frameset|applet|noscript|template)\b[^>]*>.*?</\1\s*>",
                   re.I | re.S)
_VOID = re.compile(r"<\/?(script|iframe|object|embed|frame|frameset|applet|link|meta|base|form|input|button|"
                   r"textarea|select|noscript|template)\b[^>]*>", re.I)
_ON = re.compile(r"""\s+on[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)""", re.I)
_JS = re.compile(r"""(href|src|xlink:href|action|formaction)\s*=\s*(["']?)\s*(javascript|vbscript|data:text/html)""", re.I)


def clean_html(src: str) -> str:
    """Static markup and CSS only. The page's CSP already refuses scripts and outside loads; this
    keeps the stored page honest about it too."""
    s = _DROP.sub("", src)
    s = _VOID.sub("", s)
    s = _ON.sub("", s)
    return _JS.sub(r"\1=\2#", s)


# ---------------------------------------------------------------------------- blocks

def _cell(c: Any) -> tuple[str, str]:
    """(html, class) for a table cell: pass/fail as chips, numbers right-aligned."""
    s = "" if c is None else str(c)
    low = s.strip().lower()
    if low in ("pass", "passed", "yes", "fixed", "better"):
        return f'<span class="chip good">{esc(s)}</span>', ""
    if low in ("fail", "failed", "no", "regressed", "worse"):
        return f'<span class="chip bad">{esc(s)}</span>', ""
    if low.startswith("no:") or low in ("mixed", "skipped"):
        return f'<span class="chip warn">{esc(s)}</span>', ""
    return inline(s), ("r" if _num(c) is not None else "")


def block(b: dict[str, Any]) -> str:
    t = b.get("type")
    head = f"<h2>{esc(b['title'])}</h2>" if b.get("title") and t not in ("callout",) else ""
    if t == "text":
        body = "".join(f"<p>{inline(p)}</p>" for p in str(b.get("text", "")).split("\n\n") if p.strip())
        return f'<section>{head}<div class="prose">{body}</div></section>'
    if t == "stats":
        tiles = "".join(
            f'<div class="stat"><span class="k">{esc(i.get("label"))}</span>'
            f'<span class="v{" t-" + i["tone"] if i.get("tone") in TONES else ""}">{esc(i.get("value"))}</span>'
            + (f'<span class="n">{inline(i["note"])}</span>' if i.get("note") else "") + "</div>"
            for i in b.get("items") or [])
        return f'<section>{head}<div class="stats">{tiles}</div></section>'
    if t == "bars":
        items = [i for i in b.get("items") or [] if isinstance(i, dict)]
        top = max([_num(i.get("max")) or 0 for i in items] + [_num(i.get("value")) or 0 for i in items] + [1])
        rows = []
        for i in items:
            v = _num(i.get("value")) or 0
            m = _num(i.get("max")) or top
            tone = f'background:var(--{i["tone"]});' if i.get("tone") in TONES else ""
            # the bar's end carries one number; anything else said about the row sits under its name
            shown = i.get("text") if str(i.get("text") or "").strip() else i.get("value")
            note = str(i.get("note") or "").strip()
            tip = " · ".join(x for x in (str(i.get("label") or ""), f"{shown}" + (
                f" of {i['max']}" if i.get("max") is not None else ""), note) if x)
            rows.append(f'<div class="br" title="{esc(tip)}"><span class="l">{esc(i.get("label"))}</span>'
                        f'<div class="track"><div class="fill" style="{tone}width:{min(100, v / (m or 1) * 100):.1f}%"></div></div>'
                        f'<span class="v">{esc(shown)}</span>'
                        + (f'<span class="bn">{inline(note)}</span>' if note else "") + "</div>")
        return f'<section>{head}<div class="bars">{"".join(rows)}</div></section>'
    if t == "split":
        return f"<section>{head}{_split(b)}</section>"
    if t == "matrix":
        return f"<section>{head}{_matrix(b)}</section>"
    if t == "chart":
        return f"<section>{head}{chart_svg(b)}</section>"
    if t == "flow":
        steps = [x for x in b.get("steps") or [] if isinstance(x, dict)]
        labels = {"done": "Done", "running": "In progress", "skip": "Skipped", "todo": "Planned"}
        groups: list[list[str]] = []
        previous = None
        for i, st in enumerate(steps):
            given = str(st.get("state")) in labels
            state = st["state"] if given else "todo"
            group = st.get("parallel_group")
            if not isinstance(group, str) or not group.strip() or group != previous:
                groups.append([])
            previous = group
            meta = " · ".join(esc(st[k]) for k in ("cost", "time") if st.get(k))
            groups[-1].append(
                f'<div class="fs {state}"><span class="fs-n">{i + 1}' + (f" · {labels[state]}" if given else "")
                + (f" · {meta}" if meta else "") + f'</span><b>{esc(st.get("label"))}</b>'
                + (f'<span class="fs-note">{inline(st["note"])}</span>' if st.get("note") else "") + "</div>")
        stages = []
        for group_boxes in groups:
            together = "Planned in parallel" if any(str(st.get("state")) in labels for st in steps) else "Side by side"
            caption = f'<span class="flow-caption">{together}</span>' if len(group_boxes) > 1 else ""
            stages.append(f'<li class="flow-stage">{caption}<div class="flow-row">{"".join(group_boxes)}</div></li>')
        # steps with a state are work (a plan); without one, parts of something (files, a pipeline): no status
        caption = '<p class="flow-caption">Workflow snapshot · status at time of writing</p>' \
            if any(str(st.get("state")) in labels for st in steps) else ""
        return f'<section>{head}{caption}<ol class="flow">{"".join(stages)}</ol></section>'
    if t == "funnel":
        items = [x for x in b.get("items") or [] if isinstance(x, dict)]
        top = max([_num(x.get("value")) or 0 for x in items] + [1])
        rows = []
        for x in items:
            v = _num(x.get("value")) or 0
            w = max(2.0, v / top * 100) if v else 0
            rows.append(f'<div class="fu-row{" zero" if not v else ""}"><span class="fu-l">{esc(x.get("label"))}</span>'
                        f'<div class="fu-track"><div class="fu-fill" style="width:{w:.1f}%"></div></div>'
                        f'<span class="fu-v">{esc(x.get("value"))}</span>'
                        + (f'<span class="fu-note">{inline(x["note"])}</span>' if x.get("note") else "") + "</div>")
        return f'<section>{head}<div class="funnel">{"".join(rows)}</div></section>'

    if t == "table":
        cols = b.get("columns") or []
        rows = b.get("rows") or []
        numeric = [bool(rows) and all(_num(r[j]) is not None for r in rows if j < len(r) and str(r[j]).strip())
                   for j in range(len(cols))]
        th = "".join(f'<th class="{"r" if numeric[j] else ""}">{esc(c)}</th>' for j, c in enumerate(cols))
        body = []
        for r in rows:
            tds = []
            for c in r:
                inner, cls = _cell(c)
                tds.append(f'<td class="{cls}">{inner}</td>')
            body.append("<tr>" + "".join(tds) + "</tr>")
        return f'<section>{head}<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div></section>'
    if t == "samples":
        out = []
        for i in b.get("items") or []:
            sub = f"<h2>{esc(i['title'])}</h2>" if i.get("title") else ""
            out.append(f'<section>{sub}<div class="pair">'
                       f'<div class="pane"><span class="k">{esc(i.get("left_label"))}</span><pre>{esc(i.get("left"))}</pre></div>'
                       f'<div class="pane"><span class="k">{esc(i.get("right_label"))}</span><pre>{esc(i.get("right"))}</pre></div>'
                       "</div></section>")
        return (f"<section>{head}</section>" if head else "") + "".join(out)
    if t == "list":
        return f'<section>{head}<ul>{"".join(f"<li>{inline(i)}</li>" for i in b.get("items") or [])}</ul></section>'
    if t == "callout":
        tone = b.get("tone") if b.get("tone") in TONES else "info"
        title = f"<b>{esc(b['title'])}</b>" if b.get("title") else ""
        body = "".join(f"<p>{inline(p)}</p>" for p in str(b.get("text", "")).split("\n\n") if p.strip())
        return f'<div class="callout {tone}">{title}{body}</div>'
    if t == "html":
        return f'<section>{head}<div class="custom">{clean_html(str(b.get("html", "")))}</div></section>'
    return ""


def _split(b: dict[str, Any]) -> str:
    """One whole in up to six parts: block widths by value, each part's share on it where it fits, and a key that
    names every part with its count. A longer tail folds into one "other" part."""
    items = [x for x in b.get("items") or [] if isinstance(x, dict) and (_num(x.get("value")) or 0) > 0]
    if len(items) > 6:
        rest = sum(_num(x["value"]) or 0 for x in items[5:])
        items = items[:5] + [{"label": "other", "value": rest, "note": f"{len(items) - 5} more"}]
    parts = [(x, _num(x["value"]) or 0.0) for x in items]
    total = max(_num(b.get("total")) or 0.0, sum(v for _, v in parts)) or 1.0
    left = total - sum(v for _, v in parts)
    if left > 0:
        parts.append(({"label": b.get("rest_label") or "the rest", "value": _fmt(left), "rest": True}, left))
    segs, key = [], []
    for k, (x, v) in enumerate(parts):
        share = v / total
        pct = "<1%" if share < .01 else f"{share * 100:.0f}%"
        color = "var(--soft)" if x.get("rest") else (
            f"var(--{x['tone']})" if x.get("tone") in TONES else SERIES[k % len(SERIES)])
        tip = f"{x.get('label')}: {x.get('value')} of {_fmt(total)} ({pct})" + (f" · {x['note']}" if x.get("note") else "")
        segs.append(f'<div class="sg{" rest" if x.get("rest") else ""}" style="flex:{v:g} 1 0;'
                    f'{"" if x.get("rest") else "background:" + color}" title="{esc(tip)}">{pct if share >= .08 else ""}</div>')
        key.append(f'<span><i style="background:{color}"></i>{esc(x.get("label"))} <b>{esc(x.get("value"))}</b>'
                   + (f" · {inline(x['note'])}" if x.get("note") else "") + "</span>")
    cap = f"<figcaption>{inline(b['note'])}</figcaption>" if b.get("note") else ""
    return (f'<figure><div class="split" role="img" aria-label="{esc(b.get("title") or "parts of a whole")}">'
            f'{"".join(segs)}</div><div class="split-key">{"".join(key)}</div>{cap}</figure>')


def _matrix(b: dict[str, Any]) -> str:
    """Counts of one thing against another (rater against rater, answer against question, label against
    prediction): a grid shaded by size in one hue, the number in every cell, and the matching cells outlined
    when the two sides share their labels (``diagonal``)."""
    rows, cols = [str(r) for r in b.get("rows") or []], [str(c) for c in b.get("columns") or []]
    vals = [list(r) for r in b.get("values") or []]
    nums = [_num(v) for r in vals for v in r]
    top = max([n for n in nums if n is not None] + [0.0]) or 1.0
    hue = f"var(--{b['tone']})" if b.get("tone") in TONES else "var(--c2)"
    # the grid holds bare numbers; what they count is said once, in the corner and in each cell's tooltip
    sym, word = _units(b.get("unit"))
    said = f" {word}" if word else sym
    totals = bool(b.get("totals"))
    corner = " / ".join(esc(x) for x in (b.get("y_label"), b.get("x_label")) if x) + (
        f" ({word or sym})" if word or sym else "")
    th = "".join(f'<th scope="col">{esc(c)}</th>' for c in cols) + ('<th class="tot" scope="col">total</th>' if totals else "")
    body = []
    for ri, r in enumerate(rows):
        cells = []
        line = vals[ri] if ri < len(vals) else []
        for ci, c in enumerate(cols):
            raw = line[ci] if ci < len(line) else None
            n = _num(raw)
            share = (n or 0) / top
            bg = f"background:color-mix(in srgb,{hue} {max(share * 88, 4 if n else 0):.0f}%,var(--raised))"
            cls = " ".join(x for x in ("hi" if share > .55 else "", "dg" if b.get("diagonal") and r == c else "") if x)
            cells.append(f'<td class="{cls}" style="{bg}" title="{esc(r)} · {esc(c)}: {esc(raw)}{said}">'
                         f'{esc("" if raw is None else raw)}</td>')
        if totals:
            cells.append(f'<td class="tot">{_fmt(sum(_num(v) or 0 for v in line))}</td>')
        body.append(f'<tr><th scope="row">{esc(r)}</th>{"".join(cells)}</tr>')
    if totals:
        sums = [sum(_num(line[ci]) or 0 for line in vals if ci < len(line)) for ci in range(len(cols))]
        body.append('<tr><th class="tot" scope="row">total</th>' + "".join(
            f'<td class="tot">{_fmt(v)}</td>' for v in sums) + f'<td class="tot">{_fmt(sum(sums))}</td></tr>')
    cap = f"<figcaption>{inline(b['note'])}</figcaption>" if b.get("note") else ""
    return (f'<figure><div class="mxw"><table class="mx"><thead><tr><th class="ax">{corner}</th>{th}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>{cap}</figure>')


def _fonts() -> str:
    """The app's own type (Geist for text and figures, Geist Mono for code) from its built files, so a page
    inside the app reads in the same face as the app around it."""
    faces = []
    for family, glob, weight in (("Geist", "geist-[!m]*.woff2", "300 700"), ("Geist Mono", "geist-mono-*.woff2", "400 600")):
        for f in sorted(APP_ASSETS.glob(glob)):
            faces.append(f'@font-face{{font-family:"{family}";font-weight:{weight};font-display:swap;'
                         f'src:url("/assets/{f.name}") format("woff2")}}')
    return "".join(faces)


def _when(art: dict[str, Any]) -> str:
    """'30 Nov 2026, 12:57' from the artifact's ISO time."""
    from datetime import datetime
    raw = str(art.get("created", ""))
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).strftime("%-d %b %Y, %H:%M")
    except ValueError:
        return raw[:16].replace("T", " ")


def page(art: dict[str, Any], *, embed: bool = False, theme: str | None = None) -> str:
    """The whole artifact as one page. ``embed``: shown inside the app (the app draws the decision)."""
    d = art.get("decision") or {}
    dec = ""
    if d and not embed:
        opts = "".join(f'<span class="opt{" on" if d.get("chosen") == o else ""}">{esc(o)}</span>' for o in d["options"])
        state = (f"<p>Decided: <b>{esc(d['chosen'])}</b>{(' · ' + esc(d['note'])) if d.get('note') else ''}</p>"
                 if d.get("chosen") else '<p class="lead" style="font-size:13.5px">Open it in OpenTrain to decide.</p>')
        dec = f'<div class="decision"><b>{esc(d["question"])}</b><div class="opts">{opts}</div>{state}</div>'
    kind = art["kind"].replace("_", " ").capitalize()
    ver = f", version {art['version']}" if art["version"] > 1 else ""
    lead = f'<p class="lead">{inline(art["summary"])}</p>' if art.get("summary") else ""
    # inside the app, the app draws the kind, time and title above the frame (with its actions): the page
    # starts at the summary, so nothing is said twice
    head = (f"<header>{lead}</header>" if lead else "") if embed else (
        f'<header><span class="eyebrow">{esc(kind)}{ver}, {esc(_when(art))}</span>'
        f'<h1>{esc(art["title"])}</h1>{lead}</header>')
    links = ""
    if art.get("links") and not embed:
        links = f'<footer>Built on: {", ".join(esc(x) for x in art["links"])}</footer>'
    attr = f' data-theme="{theme}"' if theme in ("light", "dark") else ""
    return (f'<!doctype html><html lang="en"{attr}><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
            f'<base target="_blank"><title>{esc(art["title"])}</title>'
            f"<style>{_fonts() if embed else ''}{CSS}</style></head>"
            f'<body class="{"embed" if embed else ""}"><main>{head}'
            + "".join(block(b) for b in art.get("blocks") or []) + dec + links
            + ("" if embed else "<footer>Made with OpenTrain</footer>") + "</main></body></html>")
