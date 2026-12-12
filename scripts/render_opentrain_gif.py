"""README figure: the loop causes the curve.

uv run --no-project --with pillow python scripts/render_opentrain_gif.py
"""

import math
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from _gifkit import Canvas, bezier, contact_sheet, ease, ease_out, lerp, mix, render, seg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/assets/opentrain-loop.gif"

W, H, FPS = 1200, 600, 20
PAPER, INK, GRAY, FAINT, RULE = "#f8f6f0", "#1d2321", "#7a827d", "#e4e6df", "#c9cec6"
GREEN, GREEN_SOFT = "#2c6e58", "#d6e6dc"

INTRO, LAP, HOLD, FADE = 0.6, 2.5, 2.6, 0.7
RUNS = [
    # score, kept, what was tried
    (0.17, True, "base model"),
    (0.39, True, "SFT · TRL · Modal"),
    (0.31, False, "RL · SkyRL · RunPod"),
    (0.55, True, "RL · SkyRL · Modal"),
    (0.66, True, "GEPA · local"),
]
END = INTRO + LAP * len(RUNS)
TOTAL = END + HOLD + FADE
N = round(TOTAL * FPS)

CX, CY, R = 300, 276, 146
STATIONS = {  # angle (radians, screen coords), position
    "work": -math.pi / 2,
    "tasks": math.pi,
    "train": math.pi / 2,
    "eval": 0.0,
}
LAND = 0.93  # lap fraction when the measurement lands on the chart
EMIT = 0.75  # lap fraction when the comet reaches the eval

AX0, AX1, AY0, AY1 = 672, 1136, 448, 132  # chart frame


def spos(name, r=R):
    a = STATIONS[name]
    return CX + r * math.cos(a), CY + r * math.sin(a)


def px(i):
    return AX0 + 46 + i * (AX1 - AX0 - 80) / (len(RUNS) - 1)


def py(score):
    return AY0 - score / 0.72 * (AY0 - AY1)


def comet_angle(u):
    # Counter-clockwise on screen: top -> left -> bottom -> right -> top.
    return -math.pi / 2 - 2 * math.pi * u


def station_heat(t, name):
    """How strongly a station glows: peaks when the comet passes it."""
    if t < INTRO or t > END:
        return 0.0
    k, u = divmod((t - INTRO) / LAP, 1)
    target = {"work": 0.0, "tasks": 0.25, "train": 0.5, "eval": 0.75}[name]
    d = min(abs(u - target), abs(u - target - 1), abs(u - target + 1))
    return max(0.0, 1 - d / 0.09) ** 1.5


def state_at(t):
    """Landed runs and the progress of the latest landing animation."""
    landed = []
    for k in range(len(RUNS)):
        land_t = INTRO + (k + LAND) * LAP
        if t >= land_t:
            landed.append((k, ease_out(seg(t, land_t, land_t + 0.45))))
    return landed


def draw_station_icon(c, name, x, y, color):
    if name == "work":  # a branch of commits
        c.line([(x, y - 12), (x, y + 12)], color, 1.6)
        for dy in (-8, 0, 8):
            c.circle(x, y + dy, 3.1, fill=PAPER, outline=color, width=1.6)
    elif name == "tasks":  # a task and its passing test
        c.rect(x - 10, y - 10, x + 10, y + 10, outline=color, width=1.6, radius=2)
        c.line([(x - 5, y + 0.5), (x - 1.5, y + 4.5), (x + 5.5, y - 4.5)], color, 2.0)
    elif name == "train":  # nabla: a gradient step
        c.line([(x - 10, y - 7), (x + 10, y - 7), (x, y + 10), (x - 10, y - 7)], color, 1.6)
    elif name == "eval":  # sealed
        c.arc(x, y - 3, 6, math.pi, 2 * math.pi, color, 1.6)
        c.line([(x - 6, y - 3), (x - 6, y + 0)], color, 1.6)
        c.line([(x + 6, y - 3), (x + 6, y + 0)], color, 1.6)
        c.rect(x - 9, y, x + 9, y + 12, fill=color, radius=2)


def draw_static(c):
    # Loop track with direction marks between stations.
    c.arc(CX, CY, R, 0, 2 * math.pi, RULE, 1.3, n=360)

    # Chart frame.
    c.line([(AX0, AY1 - 8), (AX0, AY0), (AX1, AY0)], INK, 1.2)
    for s in (0.2, 0.4, 0.6):
        c.dashed([(AX0 + 1, py(s)), (AX1, py(s))], FAINT, 1, dash=3, gap=5)
    c.text(AX0, AY1 - 26, "score on unseen tasks", "serif-i", 19, GRAY, anchor="lm")
    c.text(AX1 - 30, AY0 + 24, "runs", "serif-i", 19, GRAY, anchor="rm")
    c.line([(AX1 - 24, AY0 + 25), (AX1 - 4, AY0 + 25)], GRAY, 1.3)
    c.poly([(AX1, AY0 + 25), (AX1 - 7, AY0 + 21.5), (AX1 - 7, AY0 + 28.5)], GRAY)
    for i in range(len(RUNS)):
        c.line([(px(i), AY0), (px(i), AY0 + 5)], INK, 1.2)

    # Caption, set like a paper figure.
    lead, body = "Figure 1.  ", "Every run is scored on tasks it never trained on. Only improvements are kept."
    wl, wb = c.text_w(lead, "serif", 19), c.text_w(body, "serif-i", 19)
    x0 = W / 2 - (wl + wb) / 2
    c.text(x0, 574, lead, "serif", 19, INK, anchor="lm")
    c.text(x0 + wl, 574, body, "serif-i", 19, GRAY, anchor="lm")


def draw_stations(c, t):
    labels = {
        "work": ("your work", "repos · sessions"),
        "tasks": ("tasks", "with tests"),
        "train": ("train", None),
        "eval": ("eval", "held out"),
    }
    for name in STATIONS:
        x, y = spos(name)
        h = station_heat(t, name)
        r = 25 + 3 * h
        if h > 0:
            c.circle(x, y, r + 9 * h, fill=mix(PAPER, GREEN_SOFT, h * 0.9))
        c.circle(x, y, r, fill=PAPER, outline=mix(RULE, GREEN, max(h, 0.0)), width=1.4 + 0.6 * h)
        draw_station_icon(c, name, x, y, mix(INK, GREEN, h))
        title, sub = labels[name]
        col = mix(INK, GREEN, h)
        if name == "work":
            c.text(x, y - 72, title, "serif", 23, col)
            c.text(x, y - 48, sub, "serif-i", 17, GRAY)
        elif name == "tasks":
            c.text(x - 40, y - 9, title, "serif", 23, col, anchor="rm")
            c.text(x - 40, y + 13, sub, "serif-i", 17, GRAY, anchor="rm")
        elif name == "train":
            c.text(x, y + 50, title, "serif", 23, col)
        elif name == "eval":
            c.text(x + 40, y - 9, title, "serif", 23, col, anchor="lm")
            c.text(x + 40, y + 13, sub, "serif-i", 17, GRAY, anchor="lm")


def current_run(t):
    if t < INTRO:
        return 0, 0.0
    k = min(len(RUNS) - 1, int((t - INTRO) // LAP))
    return k, (t - INTRO) / LAP - k


def draw_chip(c, t):
    """What this run tries, under 'train'. Crossfades at the start of each lap."""
    x, y = spos("train")
    y += 82
    k, u = current_run(t)
    a = ease(seg(u, 0.0, 0.12)) if k > 0 else 1.0
    if t > END:
        a = 1.0
    prev = RUNS[k - 1][2] if k > 0 else RUNS[0][2]
    for label, alpha in ((prev, 1 - a), (RUNS[k][2], a)):
        if alpha <= 0.02:
            continue
        w = c.text_w(label, "mono", 15) + 26
        c.rect(x - w / 2, y - 15, x + w / 2, y + 15, fill=mix(PAPER, "#eeefe9", alpha),
               outline=mix(PAPER, RULE, alpha), width=1, radius=15)
        c.text(x, y + 0.5, label, "mono", 15, mix(PAPER, INK, alpha))


def draw_model(c, t):
    landed = state_at(t)
    kept = [k for k, p in landed if RUNS[k][1] and p > 0.5]
    idx_now = len(kept) - 1 if kept else 0
    # crossfade the subscript when a new version is kept
    change = None
    for k, p in landed:
        if RUNS[k][1] and k > 0 and p < 1:
            change = (k, p)
    sub = str(max(idx_now, 0))
    if change:
        k, p = change
        before = sum(1 for j in range(k) if RUNS[j][1]) - 1
        after = before + 1
        a = ease(seg(p, 0.15, 0.85))
        c.sym(CX, CY - 8, "π", str(before), 56, mix(PAPER, INK, 1 - a))
        c.sym(CX, CY - 8, "π", str(after), 56, mix(PAPER, INK, a))
    else:
        c.sym(CX, CY - 8, "π", sub, 56, INK)
    c.text(CX, CY + 34, "your model", "serif-i", 17, GRAY)


def draw_comet(c, t):
    if t < INTRO or t > END:
        return
    u = (t - INTRO) / LAP
    head = comet_angle(u % 1 + int(u))
    trail = 0.9  # radians of tail
    n = 40
    for i in range(n, 0, -1):
        f = i / n
        a = head + trail * f  # behind the head (angle increases backwards)
        x, y = CX + R * math.cos(a), CY + R * math.sin(a)
        c.circle(x, y, 3.6 * (1 - f) + 0.6, fill=mix(PAPER, GREEN, (1 - f) ** 1.4))
    x, y = CX + R * math.cos(head), CY + R * math.sin(head)
    c.circle(x, y, 9, fill=mix(PAPER, GREEN_SOFT, 0.9))
    c.circle(x, y, 5, fill=GREEN)


def draw_flight(c, t):
    """The measurement travelling from the eval station to its point on the chart."""
    for k, (score, kept, _) in enumerate(RUNS):
        t0, t1 = INTRO + (k + EMIT) * LAP, INTRO + (k + LAND) * LAP
        if not (t0 <= t < t1):
            continue
        p = ease(seg(t, t0, t1))
        a = spos("eval")
        b = (px(k), py(score))
        c1 = (a[0] + 80, a[1] - 30)
        c2 = (b[0] - 60, b[1] - 60)
        for j in range(48, 0, -1):
            q = max(0.0, p - j * 0.005)
            x, y = bezier(a, c1, c2, b, q)
            c.circle(x, y, 0.8 + 2.6 * (1 - j / 48), fill=mix(PAPER, GREEN, (1 - j / 48) ** 1.3 * 0.85))
        x, y = bezier(a, c1, c2, b, p)
        c.circle(x, y, 4.6, fill=GREEN if kept or k == 0 else GRAY)


def draw_chart(c, t, fade=1.0):
    landed = state_at(t)
    if not landed:
        return
    col = lambda color: mix(PAPER, color, fade)  # noqa: E731
    best_y = None
    best_x = None
    # best-so-far staircase
    for k, p in landed:
        score, kept, _ = RUNS[k]
        x, y = px(k), py(score)
        if best_y is None:
            best_y, best_x = y, x
            continue
        hx = lerp(best_x, x, min(1, p * 1.6))
        c.line([(best_x, best_y), (hx, best_y)], col(GREEN), 2.4)
        if kept:
            vy = lerp(best_y, y, ease(seg(p, 0.55, 1.0)))
            if p > 0.55:
                c.line([(x, best_y), (x, vy)], col(GREEN), 2.4)
            if p >= 1:
                best_y = y
            best_x = x
        else:
            if p > 0.4:
                c.dashed([(x, best_y + 7), (x, y - 8)], col(RULE), 1.2, dash=2, gap=4)
            best_x = x
    # points on top
    kept_idx = 0
    for k, p in landed:
        score, kept, _ = RUNS[k]
        x, y = px(k), py(score)
        pulse = 1 - p
        if k == 0:
            c.circle(x, y, 6, fill=col(INK))
            c.sym(x, y + 26, "π", "0", 21, col(GRAY))
            c.text(x, y + 47, "base", "serif-i", 16, col(GRAY))
            continue
        if kept:
            kept_idx += 1
            if pulse > 0:
                c.circle(x, y, 6 + 16 * (1 - pulse), outline=mix(PAPER, GREEN, pulse * fade), width=1.4)
            c.circle(x, y, 6.5, fill=col(GREEN))
            c.sym(x - 4, y - 24, "π", str(kept_idx), 21, col(INK))
        else:
            c.circle(x, y, 6, fill=col(PAPER), outline=col(GRAY), width=1.6)
            a = ease(seg(p, 0.3, 1.0)) * fade
            c.text(x, y + 24, "not kept", "serif-i", 16, mix(PAPER, GRAY, a))


def frame_at(t, fade=1.0):
    c = Canvas(W, H, PAPER)
    draw_static(c)
    draw_comet(c, t)
    draw_stations(c, t)
    draw_model(c, t) if fade >= 1 else None
    draw_chip(c, t)
    draw_flight(c, t)
    draw_chart(c, t, fade)
    return c


def draw_frame(i):
    t = i / FPS
    if t > END + HOLD:
        # Fade the results out and return to the opening state so the loop is seamless.
        p = ease(seg(t, END + HOLD, TOTAL))
        a = frame_at(END + HOLD - 0.01).final()
        b = frame_at(0).final()
        return Image.blend(a, b, p)
    return frame_at(t).final()


if __name__ == "__main__":
    tmp = render(draw_frame, N, FPS, OUT, colors=128, dither="none")
    picks = [int(s * FPS) for s in (0.5, 2.0, 3.2, 6.0, 8.6, 13.9)]
    contact_sheet(tmp, picks, Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/assets/_sheet_opentrain.png")
    print(OUT, OUT.stat().st_size // 1024, "KB", N, "frames")
