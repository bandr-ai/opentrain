// The empty home's pictures: one family, a dithered field in the theme's accent on its sunken ink, each card its own
// shape (Paper Shaders, WebGL). They hold still until their card is hovered, so the page is calm and the GPU idle.
import { Dithering, ImageDithering } from "@paper-design/shaders-react";
import { N, RIDGES, TOP, TRAIL_D, W, H } from "./Glyphs";
import { useEffect, useState } from "react";

type Shape = "warp" | "simplex" | "dots" | "wave" | "ripple" | "swirl" | "sphere";

const read = () => {
  const s = getComputedStyle(document.documentElement);
  const v = (k: string, d: string) => s.getPropertyValue(k).trim() || d;
  return { back: v("--sunken", "#0a0b0c"), front: v("--accent", "#e0663f") };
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
        <path d={TRAIL_D} className="rv-trail" />
        <g className="rv-flag" transform={`translate(${TOP[0].toFixed(1)} ${TOP[1].toFixed(1)})`}>
          <path d="M0 0V-17" className="rv-flag-pole" />
          <path d="M0 -17L10 -13.5L0 -10Z" className="rv-flag-cloth" />
        </g>
      </svg>
    </div>
  );
}
