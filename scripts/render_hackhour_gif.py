"""Hack Hour figure: today's exam is tomorrow's practice.

Everything sits on one time axis that scrolls past a fixed seal. New commits on the unseen side become the
sealed eval; the model is scored, trained on what it has seen, scored again; then time moves on and that eval
slides across the seal into practice. The loop is seamless because the process is.

uv run --no-project --with pillow python scripts/render_hackhour_gif.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _gifkit import Canvas, bezier, clamp, contact_sheet, ease, ease_in_out, ease_out, lerp, mix, render, seg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/assets/hack-hour-loop.gif"

W, H, FPS, T = 1200, 640, 20, 10.0
N = round(T * FPS)

BG, INK, DIM, LINE = "#0c0e0d", "#ebe9e2", "#717873", "#2a2f2c"
GREEN, AMBER = "#6fdc9f", "#f0b35a"

SX = 800  # the seal, fixed on screen
P = 340  # one lap of time, in pixels (the width of the unseen zone)
LX0, LX1 = 60, 1140
TL_Y, SES_Y, COM_Y = 150, 134, 166
TILE, GAP, GX0, GY0 = 34, 14, 33, 262
MX, MY, MR = 430, 462, 54  # the model

# phases (seconds within the lap)
A0, B0, C0, D0, E0 = 0.0, 1.4, 3.0, 5.8, 7.4
STEPS = [("seal new work", A0, B0), ("score", B0, C0), ("train on the rest", C0, D0),
         ("score again", D0, E0), ("exam → practice", E0, T)]

BEFORE = {2, 7, 9}
AFTER = {0, 2, 3, 7, 8, 9, 11}


def jit(i, k, amp):
    return amp * math.sin(i * 12.9898 + k * 78.233) * 0.5 + amp * math.sin(i * 4.1 + k) * 0.5


def scroll(t):
    return P * ease_in_out(seg(t, E0 + 0.2, T - 0.25))


def edge(x):
    return clamp((x - LX0) / 90) * clamp((LX1 + 6 - x) / 46)


def commit_x(b, i):
    return SX + b * P + 16 + i * (306 / 11) + jit(i, 1, 5)


def session_x(b, j):
    return SX + b * P + 22 + j * 47 + jit(j, 2, 9)


def tile_xy(b, i):
    r, c = divmod(i, 6)
    return SX + b * P + GX0 + c * (TILE + GAP) + TILE / 2, GY0 + r * (TILE + GAP) + TILE / 2


def drop_times(i):
    s = A0 + 0.1 + i * 0.085
    return s, s + 0.38


def eval_time(i, start):
    return start + 0.1 + i * 0.11


def draw_lock(c, x, y, color):
    c.arc(x, y - 3, 5.5, math.pi, 2 * math.pi, color, 1.6)
    c.line([(x - 5.5, y - 3), (x - 5.5, y)], color, 1.6)
    c.line([(x + 5.5, y - 3), (x + 5.5, y)], color, 1.6)
    c.rect(x - 8, y, x + 8, y + 10, fill=color, radius=2)


def tile_colors(t, i):
    """Fill and outline of a tile in the current eval (block 0), before it crosses the seal."""
    fill, out = BG, AMBER
    tb, td = eval_time(i, B0), eval_time(i, D0)
    if t >= tb:
        if i in BEFORE:
            fill, out = mix(BG, INK, 0.5), mix(BG, INK, 0.75)
        else:
            fill, out = BG, mix(BG, AMBER, 0.45)
    if t >= td:
        if i in AFTER:
            fill, out = GREEN, GREEN
        else:
            fill, out = BG, mix(BG, AMBER, 0.45)
    return fill, out


PRACTICE = (mix(BG, INK, 0.11), mix(BG, INK, 0.24))


def draw_timeline(c, t, s):
    c.line([(LX0, TL_Y), (LX1, TL_Y)], LINE, 1.4)
    c.poly([(LX1 + 8, TL_Y), (LX1, TL_Y - 4.5), (LX1, TL_Y + 4.5)], LINE)
    for b in range(-3, 3):
        for j in range(7):
            x = session_x(b, j) - s
            e = edge(x)
            if e <= 0:
                continue
            c.circle(x, SES_Y, 4.6, fill=mix(BG, DIM, e * 0.9))
        for i in range(12):
            x = commit_x(b, i) - s
            e = edge(x)
            if e <= 0:
                continue
            unseen = clamp((x - SX) / 10 + 0.5)
            col_seen = mix(BG, DIM, e * 0.9)
            col_new = mix(BG, AMBER, e)
            if unseen > 0.5:
                c.rect(x - 4.5, COM_Y - 4.5, x + 4.5, COM_Y + 4.5, outline=col_new, width=1.5)
            else:
                c.rect(x - 4.5, COM_Y - 4.5, x + 4.5, COM_Y + 4.5, fill=col_seen)


def draw_tiles(c, t, s):
    for b in range(-3, 2):
        for i in range(12):
            x, y = tile_xy(b, i)
            x -= s
            e = edge(x)
            if e <= 0:
                continue
            if b < 0:
                fill, out = PRACTICE
                scale = 1.0
            elif b == 0:
                if t < drop_times(i)[1]:
                    continue
                scale = 0.6 + 0.4 * ease_out(seg(t, drop_times(i)[1], drop_times(i)[1] + 0.25))
                fill, out = tile_colors(t, i)
                f = clamp((SX + TILE / 2 - x) / TILE)  # crossing the seal turns it into practice
                fill, out = mix(fill, PRACTICE[0], f), mix(out, PRACTICE[1], f)
            else:
                continue
            fill, out = mix(BG, fill, e), mix(BG, out, e)
            h = TILE / 2 * scale
            c.rect(x - h, y - h, x + h, y + h, fill=fill, outline=out, width=1.4, radius=4)


def draw_drops(c, t):
    for i in range(12):
        t0, t1 = drop_times(i)
        if not (t0 <= t < t1 + 0.05):
            continue
        p = ease(seg(t, t0, t1))
        x0, y0 = commit_x(0, i), COM_Y + 6
        x1, y1 = tile_xy(0, i)
        y = lerp(y0, y1, p)
        x = lerp(x0, x1, p)
        for k in range(10, 0, -1):
            q = max(0, p - k * 0.03)
            c.circle(lerp(x0, x1, q), lerp(y0, y1, q), 0.6 + 1.6 * (1 - k / 10), fill=mix(BG, AMBER, (1 - k / 10) * 0.7))
        c.circle(x, y, 2.8, fill=AMBER)


def draw_sweep(c, t, start, color):
    times = [eval_time(i, start) for i in range(12)]
    if not (times[0] - 0.08 <= t < times[-1] + 0.3):
        return
    k = max(0, min(11, sum(1 for x in times if x <= t) - 1))
    frac = seg(t, times[k], times[k] + 0.11) if k < 11 else 0
    a = tile_xy(0, k)
    b = tile_xy(0, min(11, k + 1))
    tx, ty = lerp(a[0], b[0], ease(frac)), lerp(a[1], b[1], ease(frac))
    fade = 1 - seg(t, times[-1] + 0.05, times[-1] + 0.3)
    ox, oy = MX + MR * 0.72, MY - MR * 0.72
    c.line([(ox, oy), (tx, ty)], mix(BG, color, 0.42 * fade), 1.3)
    c.circle(ox, oy, 3, fill=mix(BG, color, fade))
    for i, x in enumerate(times):
        if x <= t < x + 0.3:
            f = 1 - (t - x) / 0.3
            px, py = tile_xy(0, i)
            h = TILE / 2 + 4 + 3 * (1 - f)
            c.rect(px - h, py - h, px + h, py + h, outline=mix(BG, color, f), width=1.4, radius=6)


def draw_rows(c, t):
    fade = 1 - ease(seg(t, E0, E0 + 0.7))
    x0 = SX + GX0
    for row, (label, start, passed, color) in enumerate(
        (("before", B0, BEFORE, INK), ("after", D0, AFTER, GREEN))
    ):
        y = 388 + row * 30
        c.text(x0, y, label, "mono", 15, DIM, anchor="lm")
        for i in range(12):
            x = x0 + 92 + i * 16.5
            if t >= eval_time(i, start) and fade > 0:
                if i in passed:
                    c.circle(x, y, 5, fill=mix(BG, color, fade))
                else:
                    c.circle(x, y, 4.4, outline=mix(BG, DIM, 0.8 * fade), width=1.2)
            else:
                c.circle(x, y, 1.4, fill=mix(BG, LINE, 1))


def draw_particles(c, t, s):
    """Training: what the model has seen streams into it."""
    for j in range(48):
        t0 = C0 + 0.05 + j * 0.048
        t1 = t0 + 0.8
        if not (t0 <= t < t1):
            continue
        p = ease_in_out(seg(t, t0, t1))
        if j % 3 == 0:
            b, k = -1 - (j // 3) % 2, (j * 5) % 7
            src = (session_x(b, k) - s, SES_Y)
        else:
            b, k = -1 - (j // 2) % 2, (j * 7) % 12
            x, y = tile_xy(b, k)
            src = (x - s, y)
        if src[0] < LX0 + 20:
            src = (src[0] + P, src[1])
        dst = (MX, MY)
        c1 = (src[0], src[1] + 110)
        c2 = (MX + (src[0] - MX) * 0.3, MY - 150)
        for k2 in range(9, 0, -1):
            q = max(0, p - k2 * 0.025)
            x, y = bezier(src, c1, c2, dst, q)
            c.circle(x, y, 0.5 + 1.5 * (1 - k2 / 9), fill=mix(BG, GREEN, (1 - k2 / 9) * 0.55))
        x, y = bezier(src, c1, c2, dst, p)
        r_fade = 1 - seg(p, 0.85, 1.0)
        c.circle(x, y, 2.6, fill=mix(BG, GREEN, r_fade))


def draw_model(c, t):
    train = seg(t, C0, D0)
    lit = ease(seg(t, C0, C0 + 0.4)) * (1 - ease(seg(t, E0, E0 + 0.8)))
    glow = 0.16 + 0.34 * lit * (0.6 + 0.4 * train)
    c.glow(MX, MY, MR * 2.0, GREEN, glow, BG)
    c.circle(MX, MY, MR + 0.5, fill=BG)
    c.circle(MX, MY, MR, outline=mix(LINE, GREEN, 0.25 + 0.5 * lit), width=1.4)
    # ticks rotate once per lap, plus one extra turn during training (both whole turns: seamless)
    rot = 2 * math.pi * (t / T) + 2 * math.pi * ease_in_out(train)
    for k in range(36):
        a = rot + k * 2 * math.pi / 36
        r0, r1 = MR + 7, MR + (13 if k % 3 == 0 else 10)
        col = mix(BG, DIM, 0.55 + 0.3 * lit)
        c.line([(MX + r0 * math.cos(a), MY + r0 * math.sin(a)), (MX + r1 * math.cos(a), MY + r1 * math.sin(a))], col, 1.2)
    if lit > 0:
        prog = ease_in_out(train)
        if prog > 0.002:
            c.arc(MX, MY, MR, -math.pi / 2, -math.pi / 2 + 2 * math.pi * prog, mix(BG, GREEN, lit), 3.0, n=180)
    c.sym(MX, MY - 4, "π", "θ", 46, INK, sub_kind="serif-i")
    c.text(MX, MY + MR + 34, "Qwen3.5-4B", "mono", 15, DIM)


def draw_labels(c, t):
    # header
    c.text(LX0, 42, "h a c k   h o u r", "mono-b", 15, AMBER, anchor="lm")
    c.text(LX1, 42, "one lap = one hour, on your laptop", "mono", 15, DIM, anchor="rm")
    # the seal
    phase = 11 * 4 * (t / T)
    c.dashed([(SX, 104), (SX, 352)], mix(BG, AMBER, 0.55), 1.3, dash=5, gap=6, phase=phase)
    draw_lock(c, SX, 86, AMBER)
    c.text(SX - 18, 90, "seen", "mono", 15, DIM, anchor="rm")
    c.text(SX + 18, 90, "unseen", "mono", 15, AMBER, anchor="lm")
    # legend and region names
    c.circle(LX0 + 5, 200, 4.4, fill=DIM)
    c.text(LX0 + 16, 200, "sessions", "mono", 14, DIM, anchor="lm")
    c.rect(LX0 + 104, 196, LX0 + 113, 205, fill=DIM)
    c.text(LX0 + 121, 200, "commits", "mono", 14, DIM, anchor="lm")
    c.text(LX1, 200, "now", "mono", 14, AMBER, anchor="rm")
    c.text(LX0, 240, "practice", "mono", 15, DIM, anchor="lm")
    c.text(SX + GX0, 240, "sealed eval", "mono", 15, AMBER, anchor="lm")


def draw_footer(c, t):
    y = 604
    gap = 22
    sep = "▸"
    widths = [c.text_w(s, "mono", 15) for s, *_ in STEPS]
    sw = c.text_w(sep, "mono", 15)
    total = sum(widths) + (len(STEPS) - 1) * (2 * gap + sw)
    x = W / 2 - total / 2
    c.line([(LX0, y - 30), (LX1, y - 30)], mix(BG, LINE, 0.8), 1)
    for k, ((label, a, b), w) in enumerate(zip(STEPS, widths)):
        on = a <= t < b
        p = seg(t, a, b)
        col = INK if on else mix(BG, DIM, 0.75)
        c.text(x, y, label, "mono", 15, col, anchor="lm")
        if on:
            c.line([(x, y + 15), (x + w * p, y + 15)], AMBER if k in (0, 4) else GREEN, 2)
        x += w
        if k < len(STEPS) - 1:
            c.text(x + gap + sw / 2, y, sep, "mono", 15, mix(BG, DIM, 0.6))
            x += 2 * gap + sw


def draw_frame(i):
    t = i / FPS
    s = scroll(t)
    c = Canvas(W, H, BG)
    # faint tint for the unseen side
    c.rect(SX, 104, LX1, 352, fill=mix(BG, AMBER, 0.035))
    draw_labels(c, t)
    draw_timeline(c, t, s)
    draw_tiles(c, t, s)
    draw_drops(c, t)
    draw_rows(c, t)
    draw_model(c, t)
    draw_particles(c, t, s)
    draw_sweep(c, t, B0, INK)
    draw_sweep(c, t, D0, GREEN)
    draw_footer(c, t)
    return c.final()


if __name__ == "__main__":
    tmp = render(draw_frame, N, FPS, OUT, colors=160, dither="none")
    picks = [int(x * FPS) for x in (0.9, 2.4, 4.4, 6.9, 8.6, 9.95)]
    contact_sheet(tmp, picks, Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/assets/_sheet_hackhour.png")
    print(OUT, OUT.stat().st_size // 1024, "KB", N, "frames")
