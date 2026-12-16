import { PointerEvent, ReactNode, useEffect, useId, useRef, useState } from "react";

// Two charts, drawn by hand so they match the app: a line over progress (loss, reward) with a hover readout,
// and a bar list (one bar per model or reason, labelled, value in text ink). A line chart has one main series
// and at most one second (validation, say), each keyed in the caption by its mark. Marks wear the series
// colours; text never does.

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

const tick = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2)
  : Math.abs(v) >= 0.01 || v === 0 ? v.toFixed(3) : v.toPrecision(2));

type XY = [number, number, ...unknown[]];
export type Second = { label: string; points: XY[]; dots?: boolean };

/** What the x axis counts. Progress (0..1 of training) unless told otherwise: steps, epochs, rounds, candidates,
 *  time, or anything a run reports. `domain` keeps the axis this wide (all the steps planned, say). */
export type XAxis = { label: string; format: (v: number) => string; domain?: [number, number]; whole?: boolean };
export const PROGRESS: XAxis = { label: "progress", format: (v) => `${Math.round(v * 100)}%`, domain: [0, 1] };

/** Round tick values between lo and hi, about `n` of them (1, 2 or 5 times a power of ten apart). */
export function niceTicks(lo: number, hi: number, n: number): number[] {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / Math.max(1, n), mag = 10 ** Math.floor(Math.log10(raw)), f = raw / mag;
  const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}

/** A trend through noisy readings: an exponential moving average, corrected for its start (no pull toward 0). */
export function smoothed(ys: number[], span = Math.max(5, Math.round(ys.length / 25))): number[] {
  const a = 2 / (span + 1);
  let m = 0, w = 0;
  return ys.map((y) => { m = (1 - a) * m + a * y; w = (1 - a) * w + a; return m / w; });
}

/** More readings than this: the line is their trend (`smoothed`), the readings sit faintly behind it. */
export const NOISY = 40;

/** `points`: [x, y] on the `x` axis. `second`: another series on the same axes (validation loss, or each
 *  candidate as a dot), in the second series colour, with a dot on every reading. `note`: what to look for.
 *  `readout`: what the curves say right now, worked out from them; shown above the note.
 *  `marks`: dashed lines across the chart at these x values (where each epoch starts).
 *  `describe(i)`: where point i was taken, for the hover ("step 412 of 640 · 1h 12m in").
 *  `full`: the roomy version (a page of its own): five y ticks instead of three. */
export function LineChart({ points, height = 150, label, format = tick, x = PROGRESS, describe, live, second, note, domain,
  readout, marks, full }: {
  points: XY[]; height?: number; label: string; format?: (v: number) => string; x?: XAxis; describe?: (i: number) => string;
  live?: boolean; second?: Second; note?: string; domain?: [number, number];
  readout?: { text: ReactNode; warn?: boolean }; marks?: { x: number; label?: string }[]; full?: boolean;
}) {
  const { ref, w } = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const clip = `clip${useId().replace(/:/g, "")}`;
  const R = 10, T = 10, B = 22;
  const trend = points.length > NOISY ? smoothed(points.map((p) => p[1])) : null;
  const shown = trend ? points.map((p, i) => [p[0], trend[i]] as XY) : points;  // what the line follows
  const both = second && second.points.length ? [...shown, ...second.points] : shown;
  const ys = both.map((p) => p[1]);
  // `domain`: values the axis always spans (0..1 for a rate), so noise near zero is not blown up into a trend.
  // With a trend, the raw readings may poke out of the axis (clipped): the axis is for the trend.
  const lo = Math.min(...ys, ...(domain ? [domain[0]] : [])), hi = Math.max(...ys, ...(domain ? [domain[1]] : []));
  const span = hi - lo || Math.abs(hi) || 1;
  const y0 = domain && lo === domain[0] ? lo : lo - span * 0.08, y1 = domain && hi === domain[1] ? hi : hi + span * 0.12;
  const yt = niceTicks(y0, y1, full ? 5 : 3).filter((v) => v >= y0 && v <= y1);
  const ticks = yt.length >= 2 ? yt : [y0 + (y1 - y0) * 0.1, (y0 + y1) / 2, y1 - (y1 - y0) * 0.1];
  // one gutter for nearly every label, so charts in a column start their x axes at the same place
  const L = Math.max(52, 12 + 6.6 * Math.max(...ticks.map((v) => format(v).length)));
  const iw = Math.max(10, w - L - R), ih = height - T - B;
  const xs = both.map((p) => p[0]);
  const xlo = Math.min(x.domain ? x.domain[0] : Math.min(...xs), ...xs);
  const xhi = Math.max(x.domain ? x.domain[1] : Math.max(...xs), ...xs, xlo + 1e-9);
  const X = (v: number) => L + ((v - xlo) / (xhi - xlo)) * iw;
  const Y = (v: number) => T + ((y1 - v) / (y1 - y0)) * ih;
  const path = (pts: XY[]) => pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ");
  const xt = niceTicks(xlo, xhi, Math.max(2, Math.floor(iw / 90))).filter((v) => v >= xlo && v <= xhi && (!x.whole || Number.isInteger(v)));
  const move = (e: PointerEvent<SVGSVGElement>) => {
    const at = xlo + ((e.clientX - e.currentTarget.getBoundingClientRect().left - L) / iw) * (xhi - xlo);
    let best = 0;
    points.forEach((p, i) => { if (Math.abs(p[0] - at) < Math.abs(points[best][0] - at)) best = i; });
    setHover(best);
  };
  const h = hover !== null ? points[hover] : null;
  // the second series' reading nearest the hovered one (validation is measured now and then, so the hover says where)
  const h2 = h && second?.points.length ? second.points.reduce((a, b) => (Math.abs(b[0] - h[0]) < Math.abs(a[0] - h[0]) ? b : a)) : null;
  const last = shown[shown.length - 1];
  const lastSecond = second?.points[second.points.length - 1];
  const dots = second && (second.dots || second.points.length <= 80);
  return (
    <figure className="chart">
      <figcaption><span className="chart-key"><i className="k1" /></span><span className="label">{label}</span>{last && <b>{format(last[1])}</b>}
        {trend && <span className="faint small">trend</span>}
        {second && lastSecond && <span className="chart-second"><i />{second.label} <b>{format(lastSecond[1])}</b></span>}
        {live && <span className="faint small"> live</span>}</figcaption>
      <div ref={ref} className="chart-box" style={{ height }}>
        {w > 0 && points.length > 1 && (
          <svg width={w} height={height} onPointerMove={move} onPointerLeave={() => setHover(null)} role="img"
            aria-label={`${label}: from ${format(shown[0][1])} to ${format(last[1])}${lastSecond ? `; ${second!.label} ${format(lastSecond[1])}` : ""}`}>
            <defs><clipPath id={clip}><rect x={L} y={T} width={iw} height={ih} /></clipPath></defs>
            {ticks.map((v) => (
              <g key={v}>
                <line x1={L} x2={L + iw} y1={Y(v)} y2={Y(v)} className="grid" />
                <text x={L - 6} y={Y(v) + 4} textAnchor="end" className="axis-t">{format(v)}</text>
              </g>
            ))}
            {(marks || []).filter((m) => m.x > xlo && m.x < xhi).map((m) => (
              <g key={m.x}>
                <line x1={X(m.x)} x2={X(m.x)} y1={T} y2={T + ih} className="mark" />
                {m.label && iw > 240 && <text x={X(m.x) + 4} y={T + 10} className="axis-t mark-t">{m.label}</text>}
              </g>
            ))}
            <line x1={L} x2={L + iw} y1={T + ih} y2={T + ih} className="axis" />
            {xt.map((v, i) => (
              <text key={v} x={X(v)} y={height - 6} textAnchor={i === 0 && X(v) - L < 12 ? "start" : X(v) > L + iw - 30 ? "end" : "middle"}
                className="axis-t">{x.format(v)}{i === xt.length - 1 ? ` ${x.label}` : ""}</text>
            ))}
            <g clipPath={`url(#${clip})`}>
              {trend && <path d={path(points)} className="line-raw" />}
              {second && second.points.length > 1 && !second.dots && <path className="line2" d={path(second.points)} />}
              {dots && second!.points.map((p, i) => <circle key={i} cx={X(p[0])} cy={Y(p[1])} r={second!.dots ? 3.5 : 3} className="dot2" />)}
              <path d={path(shown)} className="line" />
            </g>
            <circle cx={X(last[0])} cy={Y(last[1])} r={4} className="end" />
            {h && (
              <g>
                <line x1={X(h[0])} x2={X(h[0])} y1={T} y2={T + ih} className="cross" />
                <circle cx={X(h[0])} cy={Y(shown[hover!][1])} r={4} className="end" />
                {h2 && <circle cx={X(h2[0])} cy={Y(h2[1])} r={4.5} className="end2" />}
              </g>
            )}
          </svg>
        )}
        {h && (
          <div className="tip" style={{ left: Math.min(Math.max(X(h[0]) + 10, 0), Math.max(0, w - 250)), top: 0 }}>
            <div className="faint">{describe ? describe(hover!) : `${x.format(h[0])} ${x === PROGRESS ? "through training" : x.label}`}</div>
            <div><i className="k1" /> {label} <b>{format(trend ? trend[hover!] : h[1])}</b>{trend && <span className="faint"> (this step {format(h[1])})</span>}</div>
            {h2 && <div><i className="k2" /> {second!.label} <b>{format(h2[1])}</b>
              {h2[0] !== h[0] && <span className="faint"> at {x === PROGRESS ? `${x.format(h2[0])}` : `${x.label} ${x.format(h2[0])}`}</span>}</div>}
          </div>
        )}
      </div>
      {readout && <p className={`chart-readout${readout.warn ? " warn" : ""}`}>{readout.text}</p>}
      {note && <p className="chart-note">{note}</p>}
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
