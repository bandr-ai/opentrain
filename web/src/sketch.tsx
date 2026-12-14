import { CSSProperties, ReactNode, useEffect, useMemo, useRef, useState } from "react";
import rough from "roughjs";
import type { Drawable, Options } from "roughjs/bin/core";

// Hand-drawn shapes (rough.js) for the pages that explain a run: Plan and Live. The strokes use
// currentColor and the fills a CSS variable, so light and dark need no redraw. Seeds come from ids,
// so a box keeps its wobble between renders instead of shimmering on every update.

const gen = rough.generator();

export function seedOf(s: string) {
  let h = 7;
  for (const c of s) h = (h * 31 + c.charCodeAt(0)) | 0;
  return (Math.abs(h) % 100000) + 1;
}

function Strokes({ d, dash, width }: { d: Drawable; dash?: string; width?: number }) {
  return <>{gen.toPaths(d).map((p, i) => (
    <path key={i} className="sk-stroke" d={p.d} fill="none" stroke="currentColor" strokeWidth={width ?? p.strokeWidth} strokeDasharray={dash} strokeLinecap="round" />
  ))}</>;
}

function rr(x: number, y: number, w: number, h: number, r: number) {
  return `M${x + r},${y} L${x + w - r},${y} Q${x + w},${y} ${x + w},${y + r} L${x + w},${y + h - r} Q${x + w},${y + h} ${x + w - r},${y + h} `
    + `L${x + r},${y + h} Q${x},${y + h} ${x},${y + h - r} L${x},${y + r} Q${x},${y} ${x + r},${y} Z`;
}

function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize((s) => (s.w === el.offsetWidth && s.h === el.offsetHeight ? s : { w: el.offsetWidth, h: el.offsetHeight })));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, size] as const;
}

const BASE: Options = { roughness: 1.1, bowing: 1, strokeWidth: 1.5 };

/** A box with a hand-drawn edge. `fill` is a CSS colour (a var() is fine); `dashed` for something dropped or optional. */
export function SketchBox({ seed, fill, dashed, className = "", style, children, as = "div", ...rest }: {
  seed: string; fill?: string; dashed?: boolean; className?: string; style?: CSSProperties; children?: ReactNode; as?: "div" | "li" | "section";
} & Record<string, unknown>) {
  const [ref, { w, h }] = useSize<HTMLDivElement>();
  const s = seedOf(seed);
  const d = useMemo(() => (w && h ? gen.path(rr(2, 2, w - 4, h - 4, 9), { ...BASE, seed: s }) : null), [w, h, s]);
  const Tag = as as "div";
  return (
    <Tag ref={ref} className={`sk-box ${className}`} style={style} {...rest}>
      {/* The fill is a plain CSS background, not SVG: themes and extensions that recolor SVG leave it alone. */}
      <span className="sk-fill sk-fill-box" aria-hidden="true" style={{ "--sk-fill": fill || "var(--raised)" } as CSSProperties} />
      <svg className="sk-bg" aria-hidden="true" width={w} height={h}>
        {d && <Strokes d={d} dash={dashed ? "7 6" : undefined} />}
      </svg>
      {children}
    </Tag>
  );
}

/** A small hand-drawn circle with something inside: a step number, a tick, a cross. */
export function SketchDot({ seed, size = 26, fill, dashed, className = "", children, title }: {
  seed: string; size?: number; fill?: string; dashed?: boolean; className?: string; children?: ReactNode; title?: string;
}) {
  const s = seedOf(seed);
  const d = useMemo(() => gen.circle(size / 2, size / 2, size - 4, { ...BASE, roughness: 0.9, seed: s }), [size, s]);
  return (
    <span className={`sk-dot ${className}`} style={{ width: size, height: size }} title={title}>
      <span className="sk-fill sk-fill-dot" aria-hidden="true" style={{ "--sk-fill": fill || "var(--raised)" } as CSSProperties} />
      <svg aria-hidden="true" width={size} height={size}>
        <Strokes d={d} dash={dashed ? "4 4" : undefined} />
      </svg>
      <span className="sk-dot-in">{children}</span>
    </span>
  );
}

/** A short hand-drawn arrow pointing down, between two boxes. */
export function SketchArrow({ seed, dashed }: { seed: string; dashed?: boolean }) {
  const s = seedOf(seed);
  const [line, head] = useMemo(() => [
    gen.line(14, 2, 14, 24, { ...BASE, seed: s }),
    gen.linearPath([[8, 17], [14, 25], [20, 17]], { ...BASE, roughness: 0.6, seed: s + 1 }),
  ], [s]);
  return <svg className="sk-arrow" width="28" height="28" aria-hidden="true"><Strokes d={line} dash={dashed ? "5 5" : undefined} /><Strokes d={head} /></svg>;
}

export type Station = { id: string; label: string; state: "done" | "failed" | "running" | "todo" | "skipped" };

/** The run as a route: one station per step, the line drawn through them, the current one ringed. */
export function SketchRoute({ stations, current, onPick }: { stations: Station[]; current: number; onPick?: (i: number) => void }) {
  const [ref, { w }] = useSize<HTMLDivElement>();
  const H = 64, pad = 22, y = 30;
  const n = stations.length;
  const xs = stations.map((_, i) => (n === 1 ? w / 2 : pad + (i * (w - pad * 2)) / (n - 1)));
  const key = stations.map((s) => s.id).join();
  const line = useMemo(() => (w && n > 1 ? gen.curve(xs.map((x, i) => [x, y + (i % 2 ? 3 : -3)] as [number, number]), { ...BASE, roughness: 1.4, seed: seedOf(key) }) : null),
    // xs follows w and n
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [w, n, key]);
  return (
    <div ref={ref} className="sk-route" style={{ height: H }}>
      {w > 0 && <svg width={w} height={H} aria-hidden="true">{line && <g className="sk-route-line"><Strokes d={line} width={2} /></g>}</svg>}
      {w > 0 && stations.map((st, i) => (
        <button key={st.id} className={`sk-station st-${st.state} ${i === current ? "is-current" : ""}`} style={{ left: xs[i], top: y }}
          onClick={() => onPick?.(i)} aria-label={`Step ${i + 1}: ${st.label}, ${st.state}`} title={st.label}>
          <SketchDot seed={st.id} size={i === current ? 34 : 26} fill={STATION_FILL[st.state]} dashed={st.state === "skipped"}>
            {st.state === "done" ? "✓" : st.state === "failed" ? "✕" : i + 1}
          </SketchDot>
        </button>
      ))}
    </div>
  );
}

export const STATION_FILL: Record<Station["state"], string> = {
  done: "var(--sk-green)", failed: "var(--sk-red)", running: "var(--sk-yellow)", todo: "var(--raised)", skipped: "var(--raised)",
};

// Lettering for the hand-drawn pages: the app's normal type by default, Kalam if the person picks it.
const LETTERING_KEY = "opentrain.lettering";
export type Lettering = "normal" | "hand";

export function lettering(): Lettering {
  try { return localStorage.getItem(LETTERING_KEY) === "hand" ? "hand" : "normal"; } catch { return "normal"; }
}

export function applyLettering(next?: Lettering) {
  const v = next ?? lettering();
  if (next) try { localStorage.setItem(LETTERING_KEY, next); } catch { /* private mode */ }
  if (v === "hand") document.documentElement.dataset.lettering = "hand"; else delete document.documentElement.dataset.lettering;
}
