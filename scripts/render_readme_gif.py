"""Render the README figure: uv run --no-project --with pillow scripts/render_readme_gif.py."""

import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/assets"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 1600, 880
PAPER, INK, GRAY, RULE = "#faf9f5", "#242a2a", "#626b65", "#acb6ac"
GREEN, PALE = "#316d59", "#e5eee7"


@lru_cache
def face(size, kind="serif"):
    paths = {
        "serif": [
            "/System/Library/Fonts/Supplemental/Baskerville.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        ],
        "sans": ["/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
        "mono": ["/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"],
    }
    for path in paths[kind]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def text(d, x, y, value, size=24, color=INK, kind="serif", anchor="mm"):
    d.text((x, y), value, font=face(size, kind), fill=color, anchor=anchor)


def curve(a, b, c, e, n=90):
    return [
        tuple(
            (1 - t) ** 3 * a[k] + 3 * (1 - t) ** 2 * t * b[k] + 3 * (1 - t) * t * t * c[k] + t**3 * e[k] for k in (0, 1)
        )
        for t in [i / (n - 1) for i in range(n)]
    ]


def path(d, points, active, dashed):
    if not dashed:
        d.line(points, fill=GREEN if active else RULE, width=2, joint="curve")
    a, b = points[-3], points[-1]
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    d.polygon(
        [
            b,
            (b[0] - 11 * math.cos(ang - 0.4), b[1] - 11 * math.sin(ang - 0.4)),
            (b[0] - 11 * math.cos(ang + 0.4), b[1] - 11 * math.sin(ang + 0.4)),
        ],
        fill=GREEN if active else GRAY,
    )


def document(d, x, y):
    d.rectangle((x, y, x + 62, y + 78), fill=PAPER, outline=GRAY, width=1)
    for i, n in enumerate([37, 29, 37, 21]):
        d.line((x + 12, y + 18 + i * 13, x + 12 + n, y + 18 + i * 13), fill=GRAY, width=1)


def route(d, points, t, dashed=False):
    # Resample by distance so motion is continuous around corners.
    from bisect import bisect_left

    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.dist(a, b))

    def at(f):
        s = max(0, min(1, f)) * lengths[-1]
        i = max(1, bisect_left(lengths, s))
        q = (s - lengths[i - 1]) / (lengths[i] - lengths[i - 1])
        return tuple(a + (b - a) * q for a, b in zip(points[i - 1], points[i]))

    active = 0 <= t <= 1
    if dashed:
        for i in range(0, int(lengths[-1]), 17):
            d.line([at(i / lengths[-1]), at((i + 9) / lengths[-1])], fill=GREEN if active else RULE, width=2)
        tip = [at(0.97), at(0.99), at(1)]
    path(d, tip if dashed else points, active, dashed)
    if active:
        for j in range(26):
            f = t - j * 4 / lengths[-1]
            if f < 0:
                break
            x, y = at(f)
            r = (7 if not j else 3) * (1 - j / 26)
            d.ellipse((x - r, y - r, x + r, y + r), fill=GREEN)


def frame(i):
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)
    text(d, 800, 83, "Post-training, made simple.", 66)
    # A held-out branch is drawn before the first update.
    hold = (
        curve((184, 280), (184, 211), (220, 190), (287, 190))
        + [(1313, 190)]
        + curve((1313, 190), (1380, 190), (1416, 211), (1416, 265))
    )
    route(d, hold, i / 45, True)
    text(d, 800, 159, "reserve unseen tasks", 26, GRAY)
    route(d, [(266, 349), (380, 349), (467, 349)], i / 17)
    route(d, curve((701, 326), (749, 260), (851, 260), (899, 326)), (i - 17) / 14)
    route(d, curve((899, 374), (851, 440), (749, 440), (701, 374)), (i - 31) / 14)
    text(d, 800, 244, "reward", 26, GREEN)
    text(d, 800, 456, "practice", 26, GREEN)
    route(d, [(1118, 349), (1210, 349), (1290, 349)], (i - 46) / 16)
    text(d, 1204, 318, "candidate", 24, GRAY)
    back = (
        curve((1416, 532), (1416, 568), (1398, 586), (1350, 586))
        + [(250, 586)]
        + curve((250, 586), (202, 586), (184, 568), (184, 532))
    )
    route(d, back, (i - 83) / 53)
    text(d, 800, 554, "Keep measured improvements and repeat", 28, GREEN)
    for j in range(3):
        document(d, 130 + j * 22, 328 - j * 16)
    for j in range(3):
        x = 487 + j * 75
        y = 303 + abs(j - 1) * 13
        d.rectangle((x, y, x + 60, y + 80), outline=GRAY, width=2)
        text(d, x + 30, y + 25, "</>", 18, INK, "mono")
        if j != 1 or i >= 23:
            d.line((x + 18, y + 54, x + 27, y + 63, x + 43, y + 44), fill=GREEN, width=4)
        else:
            for a in (-1, 1):
                d.line((x + 21, y + 54 - a * 9, x + 39, y + 54 + a * 9), fill=GRAY, width=3)
    layers = [[(930 + j * 80, 349 + (k - (n - 1) / 2) * 40) for k in range(n)] for j, n in enumerate((3, 4, 3))]
    for left, right in zip(layers, layers[1:]):
        for a in left:
            for b in right:
                d.line((a, b), fill=RULE, width=2)
    for j, layer in enumerate(layers):
        for x, y in layer:
            d.ellipse(
                (x - 8, y - 8, x + 8, y + 8),
                outline=GREEN,
                width=2,
                fill=GREEN if 31 + j * 4 <= i < 39 + j * 4 else PAPER,
            )
    # Paired outcomes show both gains and a regression.
    for k, label in enumerate(("before", "after")):
        y = 322 + k * 54
        text(d, 1381, y, label, 23, GRAY, anchor="rm")
        for j in range(5):
            x = 1405 + j * 27
            passed = j in ((0, 2), (0, 1, 3, 4))[k]
            visible = not k or i < 46 or i >= 62 + j * 4
            d.ellipse(
                (x - 9, y - 9, x + 9, y + 9),
                outline=GREEN if visible and passed else RULE,
                width=2,
                fill=GREEN if visible and passed else PAPER,
            )
    for x, title, sub in [
        (184, "Your work", "repos & sessions"),
        (592, "Personal gym", "tasks & tests"),
        (1010, "Your model", "train & refine"),
        (1416, "Personal eval", "held-out tasks"),
    ]:
        text(d, x, 460, title, 37)
        text(d, x, 504, sub, 25, GRAY)
    # One shared orchestration layer with independent attachment points.
    d.rectangle((62, 635, 1538, 717), fill=GREEN)
    text(d, 800, 675, "OpenTrain orchestrates the loop", 39, PAPER)
    for x, title, examples in [
        (246, "Model", "Qwen · Inkling"),
        (615, "Method", "GEPA · SFT · RL"),
        (985, "Framework", "Native · TRL · SkyRL"),
        (1354, "Compute", "Local · Modal · RunPod"),
    ]:
        d.line((x, 717, x, 754), fill=GREEN, width=2)
        d.ellipse((x - 7, 710, x + 7, 724), fill=PAPER, outline=GREEN, width=2)
        text(d, x, 784, title, 33)
        text(d, x, 828, examples, 25, GRAY)
    return im


if __name__ == "__main__":
    frame(81).save(OUT / "opentrain-workflow.png")
    frame(0).save(
        OUT / "opentrain-workflow.gif",
        save_all=True,
        append_images=(frame(i) for i in range(1, 136)),
        duration=70,
        loop=0,
        optimize=True,
    )
