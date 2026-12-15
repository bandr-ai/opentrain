// The empty home's pictures: one family, a dithered field in the theme's accent on its sunken ink, each card its own
// shape (Paper Shaders, WebGL). They hold still until their card is hovered, so the page is calm and the GPU idle.
import { Dithering, ImageDithering } from "@paper-design/shaders-react";
import { N, RIDGES, TOP, TRAIL_D, W, H } from "./Glyphs";
import { useEffect, useState } from "react";

type Shape = "warp" | "simplex" | "dots" | "wave" | "ripple" | "swirl" | "sphere";

const hex = (c: string) => {
  const m = /^#?([0-9a-f]{6})$/i.exec(c.trim());
  return m ? [0, 2, 4].map((k) => parseInt(m[1].slice(k, k + 2), 16)) : null;
};
/** a, moved t of the way to b (hex colours; a when either is not one) */
const mix = (a: string, b: string, t: number) => {
  const x = hex(a), y = hex(b);
  if (!x || !y) return a;
  return "#" + x.map((v, k) => Math.round(v + (y[k] - v) * t).toString(16).padStart(2, "0")).join("");
};

const read = () => {
  const s = getComputedStyle(document.documentElement);
  const v = (k: string, d: string) => s.getPropertyValue(k).trim() || d;
  const back = v("--sunken", "#0a0b0c"), front = v("--accent", "#e0663f");
  return { back, front, dim: mix(back, v("--muted", "#a5a9af"), 0.62), card: v("--raised", "#17191c") };
};

/** The theme's colours, read again when the theme changes. */
function useInk() {
  const [ink, setInk] = useState(read);
  useEffect(() => {
    const o = new MutationObserver(() => setInk(read()));
    o.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
    return () => o.disconnect();
  }, []);
  return ink;
}

const still = typeof matchMedia !== "undefined" && matchMedia("(prefers-reduced-motion: reduce)").matches;

export function HomeArt({ shape, live, scale = 1 }: { shape: Shape; live: boolean; scale?: number }) {
  const { back, front } = useInk();
  return (
    <Dithering className="home-art" colorBack={back} colorFront={front} shape={shape} type="4x4" size={2}
      scale={scale} speed={live && !still ? 0.5 : 0} frame={12000} />
  );
}

/* The two pictures that show their own subject, drawn as greyscale images the shader dithers: grey becomes the
   muted ink, white the accent. Each is one tile drawn three times, so while its card is hovered the picture can
   scroll a whole tile and land where it began (a session streaming by, rows coming in). */

const rng = (seed: number) => () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
const TW = 420, TH = 260;
const G = { text: "#b4b4b4", soft: "#7a7a7a", line: "#3a3a3a", hot: "#ffffff" };
const bar = (x: number, y: number, w: number, h: number, c: string) =>
  `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(h, w).toFixed(1)}" height="${h}" rx="${h / 2}" fill="${c}"/>`;
const tiled = (tile: string) => {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${TW * 2}" height="${TH * 6}" viewBox="0 0 ${TW} ${TH * 3}">`
    + `<rect width="${TW}" height="${TH * 3}" fill="#000"/>`
    + [0, 1, 2].map((k) => `<g transform="translate(0 ${k * TH})">${tile}</g>`).join("") + "</svg>";
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
};

/** A coding-agent session: your prompt, the agent's reply, the code it wrote with its keywords lit, a tool call. */
const TRACE_IMG = (() => {
  const r = rng(7);
  let y = 14, out = "";
  const prompt = () => {
    out += `<path d="M18 ${y} l5 4 -5 4" stroke="${G.hot}" stroke-width="2.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>`;
    out += bar(34, y + 0.5, 120 + r() * 150, 7, G.text); y += 22;
  };
  const reply = (n: number) => { for (let k = 0; k < n; k++) { out += bar(34, y, (k === n - 1 ? 110 : 250) + r() * 90, 6, G.soft); y += 12; } y += 8; };
  const code = (n: number) => {
    const top = y - 8;
    let inner = "";
    for (let k = 0; k < n; k++) {
      let x = 50 + [0, 0, 14, 28, 14, 0][k % 6];
      const toks = 2 + Math.floor(r() * 4);
      for (let t = 0; t < toks && x < 360; t++) {
        const w = 14 + r() * 46, hot = t === 0 && k % 3 === 0;
        inner += bar(x, y, w, 6, hot ? G.hot : t % 2 ? G.soft : G.text); x += w + 7;
      }
      y += 13;
    }
    out += `<rect x="34" y="${top}" width="360" height="${y - top + 2}" rx="7" fill="#161616" stroke="${G.line}" stroke-width="1.5"/>` + inner;
    y += 14;
  };
  const tool = () => {
    out += `<rect x="34" y="${y - 1}" width="8" height="8" rx="2" fill="${G.hot}"/>` + bar(48, y, 70 + r() * 60, 6, G.text) + bar(48 + 140, y, 60, 6, G.soft);
    y += 22;
  };
  prompt(); reply(2); code(6); tool(); prompt(); reply(1); code(3);
  return tiled(out);
})();

/** A dataset: rows of prompt and answer, each with its label lit. Kept to the left of the tile: the small cards
    show only that part. */
const DATASET_IMG = (() => {
  const r = rng(11);
  const rowH = 26, rows = TH / rowH;
  let out = "";
  for (let k = 0; k < rows; k++) {
    const y = k * rowH;
    out += `<rect x="14" y="${y}" width="226" height="1.5" fill="${G.line}"/>`;
    out += bar(22, y + 10, 50 + r() * 50, 6, G.text);
    out += bar(132, y + 10, 26 + r() * 40, 6, G.soft);
    out += r() < 0.75
      ? `<path d="M213 ${y + 13} l4 4 8 -8" stroke="${G.hot}" stroke-width="2.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>`
      : bar(211, y + 10, 16, 6, G.soft);
  }
  out += `<rect x="122" y="0" width="1.5" height="${TH}" fill="${G.line}"/><rect x="200" y="0" width="1.5" height="${TH}" fill="${G.line}"/>`;
  return tiled(out);
})();

export function TileArt({ kind, live }: { kind: "trace" | "dataset"; live: boolean }) {
  const { back, front, dim } = useInk();
  return (
    <span className={`home-tile ${kind}${live && !still ? " live" : ""}`}>
      <ImageDithering className="home-tile-px" image={kind === "trace" ? TRACE_IMG : DATASET_IMG} colorBack={back}
        colorFront={dim} colorHighlight={front} type="4x4" size={2} colorSteps={2} fit="cover" speed={0} />
    </span>
  );
}

/* Concrete pictures that keep the live shader: the same moving dither as the other cards fills the picture, and a
   real object is drawn over it in the card's dark ink with windows cut through it (a table's cells, a terminal's
   screen, the face of an example card), so the live pattern shows through exactly where the object holds its
   content. The stencil is scaled to cover the box from the left, like the picture under it. */

type StencilKind = "table" | "terminal" | "cards";
const svgUrl = (vb: [number, number], body: string) =>
  `url("data:image/svg+xml;charset=utf-8,${encodeURIComponent(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${vb[0]}" height="${vb[1]}" viewBox="0 0 ${vb[0]} ${vb[1]}">${body}</svg>`)}")`;
/** a rounded rectangle as path data, for cutting windows out of the ink with the even-odd rule */
const rp = (x: number, y: number, w: number, h: number, r: number) =>
  `M${x + r} ${y}H${x + w - r}Q${x + w} ${y} ${x + w} ${y + r}V${y + h - r}Q${x + w} ${y + h} ${x + w - r} ${y + h}`
  + `H${x + r}Q${x} ${y + h} ${x} ${y + h - r}V${y + r}Q${x} ${y} ${x + r} ${y}Z`;
const ink = (vb: [number, number], holes: string, c: string) =>
  `<path fill-rule="evenodd" fill="${c}" d="M-20 -20H${vb[0] + 20}V${vb[1] + 20}H-20Z ${holes}"/>`;
const tick = (x: number, y: number, w: number, c: string, sw = w * 0.26) =>
  `<path d="M${x} ${y} l${w * 0.36} ${w * 0.36} ${w * 0.64} -${w * 0.7}" fill="none" stroke="${c}" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round"/>`;
const blk = (x: number, y: number, w: number, h: number, c: string, r = h / 2) =>
  `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${w.toFixed(1)}" height="${h}" rx="${r}" fill="${c}"/>`;

/** a dataset as a table: a header, then rows of prompt, answer and label, every cell a window on live data */
function tableArt(c: string) {
  const vb: [number, number] = [280, 300], cols = [[12, 118], [136, 72], [214, 46]], rowH = 34, g = 6;
  let holes = "", over = "";
  for (let k = 0; k * rowH < vb[1]; k++) {
    const y = 10 + k * rowH;
    cols.forEach(([x, w], j) => {
      holes += rp(x, y, w, rowH - g, 5) + " ";
      if (k === 0) over += blk(x + 8, y + 10, j === 2 ? 18 : w * 0.42, 8, c);       // the header's names
      else if (j === 2) over += tick(x + 13, y + 15, 20, c, 5.5);                    // each row's label
    });
  }
  return { vb, shape: "simplex" as const, scale: 0.4, over: svgUrl(vb, ink(vb, holes, c) + over) };
}

/** a dataset as a stack of examples: the cards behind show their edges, the front one its question, answer, check */
function cardsArt(c: string) {
  const vb: [number, number] = [280, 300];
  const holes = rp(56, 26, 196, 40, 12) + " " + rp(38, 50, 196, 40, 12) + " " + rp(18, 76, 200, 196, 14);
  const gaps = blk(48, 62, 200, 8, c, 4) + blk(30, 88, 200, 8, c, 4);                // each card's edge over the next
  const face = blk(36, 100, 26, 14, c, 4) + blk(70, 100, 120, 14, c) + blk(36, 128, 150, 9, c) + blk(36, 146, 128, 9, c)
    + blk(36, 182, 26, 14, c, 4) + blk(70, 182, 96, 14, c) + blk(36, 210, 140, 9, c) + tick(176, 236, 26, c, 7);
  return { vb, shape: "swirl" as const, scale: 0.42, over: svgUrl(vb, ink(vb, holes, c) + gaps + face) };
}

/** a coding-agent session as a terminal: its window, and the prompt and code knocked out of a live screen */
function terminalArt(c: string) {
  const r = rng(3), vb: [number, number] = [470, 320];
  const holes = [30, 48, 66].map((x) => rp(x - 5.5, 24.5, 11, 11, 5.5)).join(" ") + " " + rp(16, 46, 438, 320, 10);
  let over = "", y = 70;
  const prompt = (w: number) => {
    over += `<path d="M34 ${y} l11 9 -11 9" fill="none" stroke="${c}" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>`;
    over += blk(60, y + 1, w, 16, c, 5); y += 36;
  };
  const code = (n: number) => {
    for (let k = 0; k < n; k++) {
      let x = 60 + [0, 22, 44, 44, 22, 0][k % 6];
      for (let t = 0, m = 2 + Math.floor(r() * 3); t < m && x < 410; t++) {
        const w = 26 + r() * 70; over += blk(x, y, w, 13, c, 4); x += w + 11;
      }
      y += 24;
    }
    y += 12;
  };
  prompt(200); code(6); prompt(150);
  over += blk(60, y, 12, 18, c, 2);                                                  // the cursor, waiting
  return { vb, shape: "simplex" as const, scale: 0.5, over: svgUrl(vb, ink(vb, holes, c) + over) };
}

export function StencilArt({ kind, live }: { kind: StencilKind; live: boolean }) {
  const { back, front, card } = useInk();
  const a = (kind === "table" ? tableArt : kind === "cards" ? cardsArt : terminalArt)(card);
  return (
    <span className={`home-stencil ${kind}`}>
      <Dithering className="home-art" colorBack={mix(back, front, 0.2)} colorFront={front} shape={a.shape} type="4x4"
        size={2} scale={a.scale} speed={live && !still ? 0.5 : 0} frame={12000} />
      <span className="home-stencil-ink" style={{ backgroundImage: a.over }} />
    </span>
  );
}

/* The hill, in the cards' hand: the same ridgelines drawn as a lit greyscale image (each slice bright at its crest,
   falling to dark below, nearer slices brighter) that the shader dithers, and the trail and flag drawn crisp over
   it in the accent, so the climb reads first. */
const HILL_IMG = (() => {
  const s = 3; // drawn larger than shown, so the dither has detail to work with
  const grads = RIDGES.map((r) => {
    const top = Math.min(...[...r.line.matchAll(/[ML][\d.]+ ([\d.-]+)/g)].map((m) => +m[1]));
    const lit = Math.round(90 + (r.i / N) * 165);
    return `<linearGradient id="g${r.i}" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="${top}" y2="${top + 46}">`
      + `<stop offset="0" stop-color="rgb(${lit},${lit},${lit})"/><stop offset="1" stop-color="#000"/></linearGradient>`;
  }).join("");
  const fills = RIDGES.map((r) => `<path d="${r.fill}" fill="url(#g${r.i})"/>`).join("");
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W * s}" height="${H * s}" viewBox="0 0 ${W} ${H}">`
    + `<defs>${grads}</defs><rect width="${W}" height="${H}" fill="#000"/>${fills}</svg>`;
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
})();

export function ClimbDither() {
  const s = getComputedStyle(document.documentElement);
  const v = (k: string, d: string) => s.getPropertyValue(k).trim() || d;
  useInk(); // drawn again when the theme changes
  return (
    <div className="climb-dither" aria-hidden="true">
      <ImageDithering className="climb-dither-px" image={HILL_IMG} colorBack={v("--bg", "#0d0e10")}
        colorFront={v("--muted", "#a5a9af")} colorHighlight={v("--text", "#ece9e4")} type="4x4" size={2}
        colorSteps={2} fit="cover" speed={0} />
      <svg className="climb-dither-trail" viewBox={`0 0 ${W} ${H}`} fill="none">
        <mask id="climb-reveal" maskUnits="userSpaceOnUse" x="-20" y="-40" width={W + 40} height={H + 60}>
          <path d={TRAIL_D} pathLength={1} className="climb-reveal" />
        </mask>
        <path d={TRAIL_D} className="rv-trail" mask="url(#climb-reveal)" />
        <g className="rv-flag" transform={`translate(${TOP[0].toFixed(1)} ${TOP[1].toFixed(1)})`}>
          <g className="climb-flag-in">
            <path d="M0 0V-17" className="rv-flag-pole" />
            <path d="M0 -17L10 -13.5L0 -10Z" className="rv-flag-cloth" />
          </g>
        </g>
      </svg>
    </div>
  );
}
