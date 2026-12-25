"""A job's graphs as a PNG, for the agent to look at: the points and axes ``kernel.views`` worked out for Live, drawn
with nothing but the standard library (OpenTrain installs no plotting package, and a server has no browser)."""

from __future__ import annotations

import math
import struct
import time
import zlib
from typing import Any

COLOURS = ("#c64b2b", "#2f6fb0", "#f2a600", "#00b894", "#6a4ce2", "#ee7fac", "#008a17")
"""Live's own series colours (``--s1`` to ``--s7`` in ``web/src/styles.css``), in their order. Later series are grey."""
REST, INK, FAINT, GRID, PAPER = "#8b929b", "#22262b", "#59616c", "#e1e4e8", "#ffffff"
W, PLOT_H, PAD = 1100, 340, 16
LEGEND_MAX = 14

_FONT = bytes.fromhex(
    "000000000000005f00000007000700147f147f14242a7f2a12231308646236495620500008070300001c2241000041221c00"
    "2a1c7f1c2a08083e080800807030000808080808000060600020100804023e5149453e00427f400072494949462141494d33"
    "1814127f1027454545393c4a49493141211109073649494936464949291e00001400000040340000000814224114141414140041"
    "22140802015909063e415d594e7c1211127c7f494949363e414141227f4141413e7f494949417f090909013e414151737f0808087f"
    "00417f41002040413f017f081422417f404040407f021c027f7f0408107f3e4141413e7f090909063e4151215e7f09192946"
    "264949493203017f01033f4040403f1f2040201f3f4038403f6314081463030478040361594d4543007f414141020408102000"
    "4141417f04020102044040404040000307080020545478407f28444438384444442838444428" "7f3854545418" "00087e0902"
    "18a4a49c787f0804047800447d40002040403d007f1028440000417f40007c047804787c080404783844444438fc18242418"
    "18242418fc7c0804040848545454240404" "3f44243c4040207c1c2040201c3c4030403c44281028444c9090907c4464544c44"
    "0008364100000077000000413608000201020402")
"""A 5x7 pixel font, one byte a column, for the characters from space to ~."""


class Canvas:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.px = bytearray(b"\xff" * (w * h * 3))
        self.clip = (0, 0, w, h)

    def dot(self, x: int, y: int, c: tuple[int, int, int], a: float = 1.0) -> None:
        x0, y0, x1, y1 = self.clip
        if x0 <= x < x1 and y0 <= y < y1 and a > 0:
            i = (y * self.w + x) * 3
            if a >= 1:
                self.px[i:i + 3] = bytes(c)
            else:
                for k in range(3):
                    self.px[i + k] = round(self.px[i + k] * (1 - a) + c[k] * a)

    def rect(self, x: float, y: float, w: float, h: float, c: tuple[int, int, int], a: float = 1.0) -> None:
        x0, y0 = max(round(x), self.clip[0]), max(round(y), self.clip[1])
        x1, y1 = min(round(x + w), self.clip[2]), min(round(y + h), self.clip[3])
        if x1 <= x0:
            return
        for yy in range(y0, y1):
            if a >= 1:
                i = (yy * self.w + x0) * 3
                self.px[i:i + (x1 - x0) * 3] = bytes(c) * (x1 - x0)
            else:
                for xx in range(x0, x1):
                    self.dot(xx, yy, c, a)

    def line(self, x0: float, y0: float, x1: float, y1: float, c: tuple[int, int, int], a: float = 1.0,
             dash: int = 0) -> None:
        """Two pixels thick, its edges softened. Only the part inside the clip is walked."""
        steep = abs(y1 - y0) > abs(x1 - x0)
        if steep:
            x0, y0, x1, y1 = y0, x0, y1, x1
        if x0 > x1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        lo, hi = (self.clip[1], self.clip[3]) if steep else (self.clip[0], self.clip[2])
        g = (y1 - y0) / (x1 - x0) if x1 != x0 else 0.0
        for x in range(max(round(x0), lo - 1), min(round(x1), hi) + 1):
            if dash and (x // dash) % 2:
                continue
            y = y0 + g * (min(max(x, x0), x1) - x0)
            base = math.floor(y - 1)
            for k, cover in ((base, base + 1 - (y - 1)), (base + 1, 1.0), (base + 2, y - 1 - base)):
                self.dot(k if steep else x, x if steep else k, c, a * cover)

    def disc(self, x: float, y: float, r: float, c: tuple[int, int, int], a: float = 1.0) -> None:
        for yy in range(math.floor(y - r - 1), math.ceil(y + r + 1) + 1):
            for xx in range(math.floor(x - r - 1), math.ceil(x + r + 1) + 1):
                self.dot(xx, yy, c, a * min(1.0, max(0.0, r + 0.5 - math.hypot(xx - x, yy - y))))

    def text(self, x: float, y: float, s: str, c: tuple[int, int, int], size: int = 2, anchor: str = "start") -> None:
        s = plain(s)
        x = round(x - (0 if anchor == "start" else width(s, size) / (2 if anchor == "middle" else 1)))
        for ch in s:
            at = (ord(ch) - 32) * 5
            for col in range(5):
                bits = _FONT[at + col]
                for row in range(8):
                    if bits >> row & 1:
                        self.rect(x + col * size, round(y) + row * size, size, size, c)
            x += 6 * size

    def png(self) -> bytes:
        raw = b"".join(b"\0" + bytes(self.px[y * self.w * 3:(y + 1) * self.w * 3]) for y in range(self.h))

        def chunk(kind: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def plain(s: str) -> str:
    """Text in the characters the font has."""
    s = str(s).replace("·", "-").replace("…", "...").replace("–", "-").replace("—", "-").replace("’", "'")
    return "".join(ch if " " <= ch <= "~" else "?" for ch in s)


def width(s: str, size: int = 2) -> int:
    return len(plain(s)) * 6 * size


def cut(s: str, room: float, size: int = 2) -> str:
    n = max(1, int(room / (6 * size)))
    s = plain(s)
    return s if len(s) <= n else s[: max(1, n - 2)] + ".."


def rgb(h: str) -> tuple[int, int, int]:
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def show(v: float, field: str = "") -> str:
    """A tick's text: seconds in (``t``) and the clock (``at``) as times, any other number short."""
    if field == "at":
        return time.strftime("%H:%M", time.localtime(v))
    if field == "t":
        return f"{v:.0f}s" if v < 120 else f"{v / 60:.0f}m" if v < 7200 else f"{v / 3600:.1f}h"
    if abs(v) >= 1e4:
        for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if abs(v) >= size:
                return f"{v / size:.4g}{unit}"
    return f"{v:.4g}"


class Scale:
    def __init__(self, lo: float, hi: float, a: float, b: float, log: bool = False):
        self.log = log and lo > 0
        self.lo, self.hi = (math.log10(lo), math.log10(hi)) if self.log else (lo, hi)
        if self.hi <= self.lo:
            self.lo, self.hi = self.lo - 0.5, self.hi + 0.5
        self.a, self.b = a, b

    def __call__(self, v: float) -> float | None:
        if self.log:
            if v <= 0:
                return None
            v = math.log10(v)
        return self.a + (v - self.lo) / (self.hi - self.lo) * (self.b - self.a)

    def ticks(self, n: int) -> list[float]:
        from opentrain.kernel.views import ticks

        if self.log:
            got = [10.0 ** k for k in range(math.floor(self.lo), math.ceil(self.hi) + 1)]
            if sum(self.lo <= math.log10(v) <= self.hi for v in got) < 2:
                got = sorted({v * m for v in got for m in (1, 2, 5)})
            return [v for v in got if self.lo - 1e-9 <= math.log10(v) <= self.hi + 1e-9]
        pad = (self.hi - self.lo) * 1e-9
        return [v for v in ticks(self.lo, self.hi, n) if self.lo - pad <= v <= self.hi + pad]


def colour(s: dict[str, Any]) -> tuple[int, int, int]:
    return rgb(s.get("hue") or (COLOURS[s["color"]] if s["color"] < len(COLOURS) else REST))


def png(graphs: list[dict[str, Any]]) -> bytes | None:
    """The graphs one under another, as Live lists them; None when there is none to draw."""
    graphs = [g for g in graphs if g["kind"] != "none"]
    if not graphs:
        return None
    plans = [(g, *_size(g)) for g in graphs]
    c = Canvas(W, sum(h for _, h, _ in plans) + PAD)
    y = PAD
    for g, h, per_row in plans:
        try:
            _graph(c, g, y, per_row)
        except (ArithmeticError, ValueError):  # numbers no scale can hold: the other graphs are still seen
            c.clip = (0, 0, c.w, c.h)
            c.text(PAD, y + 30, "this graph's numbers could not be drawn", rgb(FAINT))
        y += h
    return c.png()


def _legend(g: dict[str, Any]) -> list[dict[str, Any]]:
    """Each name once, however many layers and panels draw it."""
    return sorted({s["name"]: s for p in g.get("panels") or [] for s in p["series"]}.values(), key=lambda s: s["color"])


def _size(g: dict[str, Any]) -> tuple[int, int]:
    if g["kind"] == "table":
        return 70 + 20 * (min(len(g["cells"]), 20) + 1), 1
    per_row = 1 if len(g["panels"]) == 1 else 2 if len(g["panels"]) <= 4 else 3
    rows = math.ceil(len(g["panels"]) / per_row)
    return 62 + rows * (PLOT_H if per_row == 1 else 250) + 24, per_row


def _graph(c: Canvas, g: dict[str, Any], top: int, per_row: int) -> None:
    ink, faint = rgb(INK), rgb(FAINT)
    c.text(PAD, top, cut(g.get("title") or "untitled", W - 2 * PAD), ink)
    if g["kind"] == "table":
        cols = g["columns"][:8]
        room = (W - 2 * PAD) / max(1, len(cols))
        for i, row in enumerate([cols, *g["cells"][-20:]]):
            for k, v in enumerate(row[:8]):
                c.text(PAD + k * room, top + 30 + i * 20, cut("" if v is None else str(v), room - 12), ink if i else faint)
        return
    x = PAD
    legend = _legend(g)
    for n, s in enumerate(legend[:LEGEND_MAX]):
        label = cut(s["name"], 240)
        if x + width(label) + 40 > W - 60:
            c.text(x, top + 26, f"+{len(legend) - n}", faint)
            break
        c.rect(x, top + 30, 14, 6, colour(s))
        c.text(x + 20, top + 26, label, faint)
        x += width(label) + 40
    h = PLOT_H if per_row == 1 else 250
    w = (W - 2 * PAD) / per_row
    for i, p in enumerate(g["panels"]):
        _panel(c, g, p, PAD + (i % per_row) * w, top + 50 + (i // per_row) * h, w - 12, h - 14)


def _panel(c: Canvas, g: dict[str, Any], p: dict[str, Any], x0: float, y0: float, w: float, h: float) -> None:
    ink, faint, grid = rgb(INK), rgb(FAINT), rgb(GRID)
    xa, ya, y2 = g["x"], g["y"], g.get("y2")
    left, right, top, bottom = x0 + 74, x0 + w - (66 if y2 else 14), y0 + 32, y0 + h - 44
    c.text(x0, y0, cut(ya["label"], w / 2 - 10), faint)
    if p["title"]:
        c.text((left + right) / 2, y0, cut(p["title"], w / 2), ink, anchor="middle")
    if y2:
        c.text(x0 + w, y0, cut(y2["label"], w / 2 - 10), faint, anchor="end")
    if not p["series"] or not (ya["range"] or y2):
        c.text((left + right) / 2, (top + bottom) / 2, "nothing to draw yet", faint, anchor="middle")
        return
    lo, hi = ya["range"] or y2["range"]
    sy = Scale(lo, hi, bottom, top, ya["log"])
    sy2 = Scale(*y2["range"], bottom, top) if y2 else sy
    for v in sy.ticks(5):
        yy = sy(v)
        c.rect(left, yy, right - left, 1, grid)
        c.text(left - 8, yy - 7, show(v), faint, anchor="end")
    for v in sy2.ticks(5) if y2 else []:
        c.text(right + 8, sy2(v) - 7, show(v), faint)
    cats = xa["cats"]
    if cats is not None:
        band = (right - left) / max(1, len(cats))
        sx = Scale(0, max(1, len(cats)), left + band / 2, right + band / 2)
        every = max(1, math.ceil(max([width(cat) for cat in cats] or [1]) / 1.0 / max(band, 1) / 1.6))
        for i, cat in enumerate(cats):
            if i % every == 0:
                c.text(sx(i), bottom + 8, cut(cat, band * every - 8), faint, anchor="middle")
    else:
        band = 0.0
        a, b = xa["range"] or (0, 1)
        sx = Scale(a, b, left + 4, right - 4, xa["log"])
        for v in sx.ticks(6 if w > 600 else 3):
            c.text(sx(v), bottom + 8, show(v, xa["label"]), faint, anchor="middle")
    c.text(right, bottom + 26, cut(xa["label"], right - left), faint, anchor="end")
    c.rect(left, bottom, right - left, 1, faint)
    c.clip = (round(left) - 5, round(top) - 5, round(right) + 6, round(bottom) + 1)
    beside = [s for s in p["series"] if s["kind"] in ("bars", "spread")]
    stacked: dict[tuple[float, bool], float] = {}
    for s in p["series"]:
        col, sc = colour(s), sy2 if s["axis"] == "right" else sy
        slot = min(band * 0.8 / max(1, len(beside)), 60.0)
        for x, v, *_ in s.get("bars") or []:
            if g.get("stack"):
                was = stacked.get((x, v < 0), 0.0)
                stacked[(x, v < 0)] = was + v
                a, b, bw, at = sc(was), sc(was + v), min(band * 0.8, 60.0), sx(x) - min(band * 0.8, 60.0) / 2
            else:
                a, b, bw = sc(0) if not sc.log else bottom, sc(v), slot
                at = sx(x) + (beside.index(s) - len(beside) / 2) * slot
            if a is not None and b is not None:
                c.rect(at, min(a, b), max(1, bw - 2), max(1, abs(a - b)), col)
        for a, b, n in s.get("bins") or []:
            if not n:
                continue
            c.rect(sx(a) + 1, sc(n), max(1, sx(b) - sx(a) - 2), (bottom if sc.log else sc(0)) - sc(n), col, 0.6 if len(p["series"]) > 1 else 1)
        for b in s.get("boxes") or []:
            at = sx(b["x"]) + (beside.index(s) - len(beside) / 2 + 0.5) * slot
            spots = {k: bottom if (at_y := sc(b[k])) is None else at_y for k in ("lo", "q1", "mid", "q3", "hi")}
            for i, (v, *_) in enumerate(b["pts"]):
                if (yy := sc(v)) is not None:
                    c.disc(at + ((i * 7) % 11 - 5) / 11 * slot * 0.6, yy, 2, col, 0.45)
            c.rect(at - slot * 0.35, spots["q3"], slot * 0.7, spots["q1"] - spots["q3"], col, 0.25)
            c.rect(at - slot * 0.35, spots["mid"] - 1, slot * 0.7, 3, col)
            c.rect(at, spots["hi"], 1, spots["q3"] - spots["hi"], col)
            c.rect(at, spots["q1"], 1, spots["lo"] - spots["q1"], col)
        for name, alpha in (("raw", 0.3), ("segs", 1.0)):
            for seg in s.get(name) or []:
                pts = [(px, py) for q in seg if (px := sx(q[0])) is not None and (py := sc(q[1])) is not None]
                if s["kind"] == "points" or len(pts) == 1:
                    for px, py in pts:
                        c.disc(px, py, 4, col, 0.75 * alpha)
                    continue
                for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                    if s["kind"] == "area" and name == "segs":
                        for xx in range(round(ax), round(bx)):
                            yy = ay + (by - ay) * (xx - ax) / ((bx - ax) or 1)
                            c.rect(xx, yy, 1, bottom - yy, col, 0.12)
                    c.line(ax, ay, bx, by, col, alpha)
    for m in g.get("marks") or []:
        at = sx(m["x"]) if m.get("x") is not None else sy(m["y"])
        if at is None:
            continue
        if m.get("x") is not None:
            c.line(at, top, at, bottom, faint, dash=6)
            c.text(at + 6, top, cut(m.get("label") or "", 260), faint)
        else:
            c.line(left, at, right, at, faint, dash=6)
            c.text(right - 6, at - 18, cut(m.get("label") or "", 260), faint, anchor="end")
    c.clip = (0, 0, c.w, c.h)
