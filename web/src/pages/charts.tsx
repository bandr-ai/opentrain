import { PointerEvent, ReactNode, useEffect, useRef, useState } from "react";

// Two charts, drawn by hand so they match the app: a line over progress (loss, reward) with a hover readout,
// and a bar list (one bar per model or reason, labelled, value in text ink). One series per chart, so the
// title names it and no legend is needed. Marks wear the accent; text never does.

function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [w, setW] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return { ref, w };
}

const tick = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3));

/** `points`: [x in 0..1 (progress), y]. */
export function LineChart({ points, height = 150, label, format = tick, xLabel = "progress", live }: {
  points: [number, number][]; height?: number; label: string; format?: (v: number) => string; xLabel?: string; live?: boolean;
}) {
  const { ref, w } = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const L = 44, R = 10, T = 10, B = 22;
  const ys = points.map((p) => p[1]);
  const lo = Math.min(...ys), hi = Math.max(...ys);
  const span = hi - lo || Math.abs(hi) || 1;
  const y0 = lo - span * 0.08, y1 = hi + span * 0.08;
  const iw = Math.max(10, w - L - R), ih = height - T - B;
  // x is progress in 0..1; anything else (raw step numbers) is scaled to fit rather than drawn off the edge
  const xs = points.map((p) => p[0]);
  const xlo = Math.min(0, ...xs), xhi = Math.max(1, ...xs);
  const X = (v: number) => L + ((v - xlo) / (xhi - xlo)) * iw;
  const Y = (v: number) => T + ((y1 - v) / (y1 - y0)) * ih;
  const d = points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ");
  const move = (e: PointerEvent<SVGSVGElement>) => {
    const x = xlo + ((e.clientX - e.currentTarget.getBoundingClientRect().left - L) / iw) * (xhi - xlo);
    let best = 0;
    points.forEach((p, i) => { if (Math.abs(p[0] - x) < Math.abs(points[best][0] - x)) best = i; });
    setHover(best);
  };
  const h = hover !== null ? points[hover] : null;
  const last = points[points.length - 1];
  return (
    <figure className="chart">
      <figcaption><span className="label">{label}</span>{last && <b>{format(last[1])}</b>}{live && <span className="faint small"> live</span>}</figcaption>
      <div ref={ref} className="chart-box" style={{ height }}>
        {w > 0 && points.length > 1 && (
          <svg width={w} height={height} onPointerMove={move} onPointerLeave={() => setHover(null)} role="img"
            aria-label={`${label}: from ${format(points[0][1])} to ${format(last[1])}`}>
            {[y0 + (y1 - y0) * 0.1, (y0 + y1) / 2, y1 - (y1 - y0) * 0.1].map((v) => (
              <g key={v}>
                <line x1={L} x2={L + iw} y1={Y(v)} y2={Y(v)} className="grid" />
                <text x={L - 6} y={Y(v) + 4} textAnchor="end" className="axis-t">{format(v)}</text>
              </g>
            ))}
            <line x1={L} x2={L + iw} y1={T + ih} y2={T + ih} className="axis" />
            <text x={L} y={height - 6} className="axis-t">0%</text>
            <text x={L + iw} y={height - 6} textAnchor="end" className="axis-t">100% {xLabel}</text>
            <path d={d} className="line" />
            <circle cx={X(last[0])} cy={Y(last[1])} r={4} className="end" />
            {h && (
              <g>
                <line x1={X(h[0])} x2={X(h[0])} y1={T} y2={T + ih} className="cross" />
                <circle cx={X(h[0])} cy={Y(h[1])} r={4} className="end" />
              </g>
            )}
          </svg>
        )}
        {h && (
          <div className="tip" style={{ left: Math.min(Math.max(X(h[0]) - 60, 0), Math.max(0, w - 130)), top: 0 }}>
            <b>{format(h[1])}</b> <span className="faint">at {Math.round(((h[0] - xlo) / (xhi - xlo)) * 100)}%</span>
          </div>
        )}
      </div>
    </figure>
  );
}

export type Bar = { key: string; label: ReactNode; value: number; text: string; note?: ReactNode; title?: string; strong?: boolean };

/** Horizontal bars on a shared 0..max scale (max defaults to the largest value; pass 1 for rates). */
export function BarList({ bars, max }: { bars: Bar[]; max?: number }) {
  const top = max ?? Math.max(...bars.map((b) => b.value), 0) ?? 1;
  return (
    <div className="barlist" role="list">
      {bars.map((b) => (
        <div key={b.key} className={`barlist-row ${b.strong ? "strong" : ""}`} role="listitem" title={b.title}>
          <span className="barlist-l">{b.label}</span>
          <span className="barlist-track"><i style={{ width: `${top > 0 ? Math.max(0.5, (b.value / top) * 100) : 0}%` }} /></span>
          <span className="barlist-v">{b.text}</span>
          {b.note && <span className="barlist-n">{b.note}</span>}
        </div>
      ))}
    </div>
  );
}

/** A count's bars over equal-width buckets (sizes of examples, say). */
export function Histogram({ values, buckets = 12, format = (v: number) => String(Math.round(v)), label }: {
  values: number[]; buckets?: number; format?: (v: number) => string; label: string;
}) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const hi = sorted[Math.floor(sorted.length * 0.98)] || sorted[sorted.length - 1] || 1; // the long tail in the last bar
  const size = hi / buckets || 1;
  const counts = Array.from({ length: buckets }, () => 0);
  values.forEach((v) => { counts[Math.min(buckets - 1, Math.floor(v / size))] += 1; });
  const top = Math.max(...counts);
  const med = sorted[Math.floor(sorted.length / 2)];
  return (
    <figure className="chart">
      <figcaption><span className="label">{label}</span><b>median {format(med)}</b></figcaption>
      <div className="hist">
        {counts.map((c, i) => (
          <span key={i} title={`${format(i * size)}–${i === buckets - 1 ? "more" : format((i + 1) * size)}: ${c}`}>
            <i style={{ height: `${top ? Math.max(c ? 4 : 0, (c / top) * 100) : 0}%` }} />
          </span>
        ))}
      </div>
      <div className="hist-x faint"><span>0</span><span>{format(hi)}+</span></div>
    </figure>
  );
}
