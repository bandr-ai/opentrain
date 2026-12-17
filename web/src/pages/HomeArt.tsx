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

/* The coding-session picture, a greyscale image the shader dithers: grey becomes the muted ink, white the accent.
   It is one tile drawn three times, so while its card is hovered it can scroll a whole tile and land where it began,
   like a session streaming by. */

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

export function TileArt({ live }: { live: boolean }) {
  const { back, front, dim } = useInk();
  return (
    <span className={`home-tile${live && !still ? " live" : ""}`}>
      <ImageDithering className="home-tile-px" image={TRACE_IMG} colorBack={back}
        colorFront={dim} colorHighlight={front} type="4x4" size={2} colorSteps={2} fit="cover" speed={0} />
    </span>
  );
}

/* The dataset picture keeps the live shader and still shows a real table: the same moving dither as the other cards
   fills the picture, and the table is drawn over it in the card's ink with its cells cut through, so the live pattern
   shows exactly where the data goes. The stencil is scaled to cover the box from the left, like the picture under it. */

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

export function TableArt({ live }: { live: boolean }) {
  const { back, front, card } = useInk();
  const a = tableArt(card);
  return (
    <span className="home-stencil">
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

/* A model's own hill, for its card on home: one peak per version from the base on, each as high as its pass rate,
   drawn as lit greyscale ridges the shader dithers (like the hero's hill), with the trail between the peaks and the
   flag on the version in use drawn crisp over it. A version that did worse is a real dip. It holds still; while its
   card is hovered the trail draws itself up to the flag. Past the first few cards on a page (each shader is a WebGL
   canvas, and a browser keeps only so many) the same ridges are drawn as plain SVG. */
const MW = 300, MH = 126, FOOT = MH - 2, SKY = 26;

type Step = { name: string; passed: number; tasks: number };

function peaks(steps: Step[]) {
  const n = Math.max(1, steps.length);
  const edge = n === 2 ? 78 : 56, span = MW - 2 * edge;
  return steps.map((s, k) => {
    const rate = s.tasks ? s.passed / s.tasks : 0;
    const x = n === 1 ? MW / 2 : edge + (span * k) / (n - 1);
    return { ...s, x, y: FOOT - 8 - rate * (FOOT - 8 - SKY), rate };
  });
}

/** A peak's outline: a smooth bump on the ground line, as wide as the gap to its neighbours allows. */
function bump(x: number, y: number, half: number) {
  const l = x - half, r = x + half;
  return `M${l.toFixed(1)} ${FOOT} C${(l + half * 0.55).toFixed(1)} ${FOOT} ${(x - half * 0.35).toFixed(1)} ${y.toFixed(1)} ${x.toFixed(1)} ${y.toFixed(1)}`
    + ` C${(x + half * 0.35).toFixed(1)} ${y.toFixed(1)} ${(r - half * 0.55).toFixed(1)} ${FOOT} ${r.toFixed(1)} ${FOOT} Z`;
  // (a peak's sides are steep near the top and flatten into the ground, like the hero's ridges)
}

function ridges(ps: ReturnType<typeof peaks>) {
  const half = ps.length > 1 ? Math.min(104, Math.max(44, (ps[1].x - ps[0].x) * 0.85)) : 104;
  return ps.map((p, k) => ({ d: bump(p.x, p.y, half), top: p.y, lit: Math.round(110 + ((k + 1) / ps.length) * 145) }));
}

function hillImage(ps: ReturnType<typeof peaks>) {
  const s = 3;
  const rs = ridges(ps);
  const grads = rs.map((r, k) => `<linearGradient id="m${k}" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="${r.top.toFixed(1)}" y2="${(r.top + 44).toFixed(1)}">`
    + `<stop offset="0" stop-color="rgb(${r.lit},${r.lit},${r.lit})"/><stop offset="1" stop-color="#000"/></linearGradient>`).join("");
  const fills = rs.map((r, k) => `<path d="${r.d}" fill="url(#m${k})"/>`).join("");
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${MW * s}" height="${MH * s}" viewBox="0 0 ${MW} ${MH}">`
    + `<defs>${grads}</defs><rect width="${MW}" height="${MH}" fill="#000"/>${fills}</svg>`;
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

export function ModelHill({ steps, flag, shader, label }: { steps: Step[]; flag?: string | null; shader: boolean; label: string }) {
  const { back, dim } = useInk();
  const s = getComputedStyle(document.documentElement);
  const v = (k: string, d: string) => s.getPropertyValue(k).trim() || d;
  const ps = peaks(steps.length ? steps : [{ name: "base", passed: 0, tasks: 0 }]);
  const img = hillImage(ps);
  const top = ps.find((p) => p.name === flag) || ps[ps.length - 1];
  const trail = ps.map((p, k) => `${k ? "L" : "M"}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
  const id = `mh-${label.replace(/[^a-z0-9]/gi, "")}`;
  return (
    <span className="model-hill" role="img" aria-label={label}>
      {shader
        ? <ImageDithering className="model-hill-px" image={img} colorBack={v("--sunken", back)} colorFront={v("--muted", dim)}
            colorHighlight={v("--text", "#ece9e4")} type="4x4" size={2} colorSteps={2} fit="contain" speed={0} />
        : <svg className="model-hill-px" viewBox={`0 0 ${MW} ${MH}`} preserveAspectRatio="xMidYMid meet" aria-hidden="true">
            <defs>{ridges(ps).map((r, k) => (
              <linearGradient key={k} id={`${id}-g${k}`} gradientUnits="userSpaceOnUse" x1="0" x2="0" y1={r.top} y2={r.top + 44}>
                <stop offset="0" stopColor="var(--muted)" stopOpacity={0.25 + 0.5 * (r.lit - 110) / 145} />
                <stop offset="1" stopColor="var(--muted)" stopOpacity="0" />
              </linearGradient>))}</defs>
            {ridges(ps).map((r, k) => <path key={k} d={r.d} fill={`url(#${id}-g${k})`} />)}
          </svg>}
      <svg className="model-hill-trail" viewBox={`0 0 ${MW} ${MH}`} preserveAspectRatio="xMidYMid meet" fill="none" aria-hidden="true">
        <mask id={`${id}-reveal`} maskUnits="userSpaceOnUse" x="-20" y="-20" width={MW + 40} height={MH + 40}>
          <path d={trail} pathLength={1} className="model-hill-reveal" />
        </mask>
        <path d={trail} className="rv-trail" mask={`url(#${id}-reveal)`} />
        {ps.map((p) => <circle key={p.name} cx={p.x} cy={p.y} r={p === top ? 3.4 : 2.6}
          className={p === top ? "model-hill-dot is-top" : "model-hill-dot"} />)}
        <g className="rv-flag model-hill-flag" transform={`translate(${top.x.toFixed(1)} ${(top.y - 3).toFixed(1)})`}>
          <path d="M0 0V-19" className="rv-flag-pole" />
          <path d="M0 -19L12 -14.5L0 -10Z" className="rv-flag-cloth" />
        </g>
      </svg>
    </span>
  );
}

/** Sealed tasks nothing has been scored on yet: the hill is still to climb, so it is only a dashed outline over the
 *  ground, with no trail and no flag. */
export function BaseCamp() {
  const d = bump(MW / 2, SKY + 14, 120);
  return (
    <span className="model-hill" aria-hidden="true">
      <svg className="model-hill-px" viewBox={`0 0 ${MW} ${MH}`} preserveAspectRatio="xMidYMid meet" fill="none">
        <path d={`M0 ${FOOT}H${MW}`} className="base-camp-ground" />
        <path d={d} className="base-camp-peak" />
        <circle cx={MW / 2 - 120} cy={FOOT} r="3" className="model-hill-dot" />
      </svg>
    </span>
  );
}
