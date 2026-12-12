"""Shared helpers for the README animations: supersampled PIL frames, easing, fonts, GIF encoding."""

import math
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

S = 3  # supersampling factor

FONTS = {
    "serif": ("/System/Library/Fonts/NewYork.ttf", 0),
    "serif-i": ("/System/Library/Fonts/NewYorkItalic.ttf", 0),
    "bask": ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 0),
    "bask-i": ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 2),
    "mono": ("/System/Library/Fonts/SFNSMono.ttf", 0),
    "mono-b": ("/System/Library/Fonts/Menlo.ttc", 1),
    "sans": ("/System/Library/Fonts/SFNS.ttf", 0),
}


@lru_cache
def font(kind, size):
    path, index = FONTS[kind]
    return ImageFont.truetype(path, int(size * S), index=index)


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def seg(t, a, b):
    """Progress of t through [a, b], clamped to 0..1."""
    return clamp((t - a) / (b - a)) if b > a else float(t >= a)


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_in_out(x):
    x = clamp(x)
    return 4 * x**3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def lerp(a, b, t):
    return a + (b - a) * t


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def mix(c1, c2, t):
    a, b = hexrgb(c1) if isinstance(c1, str) else c1, hexrgb(c2) if isinstance(c2, str) else c2
    return tuple(int(round(lerp(x, y, clamp(t)))) for x, y in zip(a, b))


def bezier(p0, p1, p2, p3, t):
    u = 1 - t
    return tuple(u**3 * a + 3 * u * u * t * b + 3 * u * t * t * c + t**3 * d for a, b, c, d in zip(p0, p1, p2, p3))


class Canvas:
    """Draw in output pixels; everything is scaled by S and downsampled at the end."""

    def __init__(self, w, h, bg):
        self.w, self.h = w, h
        self.img = Image.new("RGB", (w * S, h * S), hexrgb(bg) if isinstance(bg, str) else bg)
        self.d = ImageDraw.Draw(self.img)

    @staticmethod
    def c(color):
        return hexrgb(color) if isinstance(color, str) else color

    def line(self, pts, color, width=1.0):
        self.d.line([(x * S, y * S) for x, y in pts], fill=self.c(color), width=max(1, round(width * S)), joint="curve")

    def dashed(self, pts, color, width=1.0, dash=6, gap=5, phase=0.0):
        """Dashes along a polyline; phase (px) shifts the pattern so it can march."""
        lengths = [0.0]
        for p0, p1 in zip(pts, pts[1:]):
            lengths.append(lengths[-1] + math.dist(p0, p1))
        total, period = lengths[-1], dash + gap

        def at(d):
            for k in range(1, len(lengths)):
                if d <= lengths[k] or k == len(lengths) - 1:
                    L = lengths[k] - lengths[k - 1] or 1.0
                    q = (d - lengths[k - 1]) / L
                    return tuple(lerp(a, b, q) for a, b in zip(pts[k - 1], pts[k]))

        start = -(phase % period)
        n = int(total // period) + 2
        for k in range(n):
            d0, d1 = max(0.0, start + k * period), min(total, start + k * period + dash)
            if d1 > d0:
                self.line([at(d0), at(d1)], color, width)

    def circle(self, x, y, r, fill=None, outline=None, width=1.0):
        self.d.ellipse(
            ((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S),
            fill=self.c(fill) if fill else None,
            outline=self.c(outline) if outline else None,
            width=max(1, round(width * S)),
        )

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, width=1.0, radius=0):
        self.d.rounded_rectangle(
            (x0 * S, y0 * S, x1 * S, y1 * S),
            radius=radius * S,
            fill=self.c(fill) if fill else None,
            outline=self.c(outline) if outline else None,
            width=max(1, round(width * S)),
        )

    def poly(self, pts, fill):
        self.d.polygon([(x * S, y * S) for x, y in pts], fill=self.c(fill))

    def arc(self, x, y, r, a0, a1, color, width=1.0, n=120):
        pts = [(x + r * math.cos(lerp(a0, a1, i / n)), y + r * math.sin(lerp(a0, a1, i / n))) for i in range(n + 1)]
        self.line(pts, color, width)

    def text(self, x, y, s, kind, size, color, anchor="mm"):
        self.d.text((x * S, y * S), s, font=font(kind, size), fill=self.c(color), anchor=anchor)

    def text_w(self, s, kind, size):
        return self.d.textlength(s, font=font(kind, size)) / S

    def sym(self, x, y, base, sub, size, color, kind="serif-i", sub_kind="serif", anchor="mm"):
        """A symbol with a subscript, e.g. pi_t, centred on (x, y)."""
        bw = self.text_w(base, kind, size)
        sw = self.text_w(sub, sub_kind, size * 0.56) if sub else 0
        total = bw + sw + (size * 0.04 if sub else 0)
        left = x - total / 2 if anchor == "mm" else (x if anchor == "lm" else x - total)
        self.text(left, y, base, kind, size, color, anchor="lm")
        if sub:
            self.text(left + bw + size * 0.04, y + size * 0.28, sub, sub_kind, size * 0.56, color, anchor="lm")
        return total

    def glow(self, x, y, r, color, strength, bg):
        """Soft radial glow made of stacked translucent-looking discs (blended toward bg)."""
        for i in range(10, 0, -1):
            rr = r * i / 10
            a = strength * (1 - i / 10) ** 1.6
            self.circle(x, y, rr, fill=mix(bg, color, a * 0.55 + 0.0))

    def final(self):
        return self.img.resize((self.w, self.h), Image.LANCZOS)


def render(draw_frame, n, fps, out_gif, workers=8, colors=256, dither="sierra2_4a"):
    """Render n frames with draw_frame(i) -> PIL.Image and encode an optimised looping GIF with ffmpeg."""
    tmp = Path(tempfile.mkdtemp(prefix="gifkit-"))
    with ProcessPoolExecutor(workers) as pool:
        for i, img in enumerate(pool.map(draw_frame, range(n), chunksize=4)):
            img.save(tmp / f"f{i:04d}.png")
    out_gif = Path(out_gif)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    pattern = str(tmp / "f%04d.png")
    palette = tmp / "palette.png"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern,
         "-vf", f"palettegen=max_colors={colors}:stats_mode=full", str(palette)],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern, "-i", str(palette),
         "-lavfi", f"paletteuse=dither={dither}:diff_mode=rectangle", "-loop", "0", str(out_gif)],
        check=True,
    )
    return tmp


def contact_sheet(frames_dir, picks, out_png, scale=0.5):
    imgs = [Image.open(Path(frames_dir) / f"f{i:04d}.png") for i in picks]
    w, h = int(imgs[0].width * scale), int(imgs[0].height * scale)
    cols = 2
    rows = math.ceil(len(imgs) / cols)
    sheet = Image.new("RGB", (cols * w, rows * h), (128, 128, 128))
    for k, im in enumerate(imgs):
        sheet.paste(im.resize((w, h), Image.LANCZOS), ((k % cols) * w, (k // cols) * h))
    sheet.save(out_png)


def cleanup(tmp):
    shutil.rmtree(tmp, ignore_errors=True)
