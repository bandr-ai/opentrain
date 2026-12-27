import { KeyboardEvent, MouseEvent, ReactNode, useEffect, useId, useRef, useState } from "react";
import { Job } from "../api";
import { useResource } from "../useResource";
import { niceTicks } from "./charts";
import { FileOf, Opened, OpenFiles, sameFile, short } from "./JobFiles";

// The graphs of a job as the agent designed them (`job.views`). The server works out what each one draws from every
// row the job printed (kernel/views.py) and this draws it: any mix of lines, areas, points, bars and spreads over
// each other, a panel per value, a second scale, reference lines. Nothing here chooses an axis, a mark or a split.

type XY = [number, number, number?];
type Box = { x: number; n: number; lo: number; q1: number; mid: number; q3: number; hi: number; pts: [number, number][] };
type Series = { name: string; kind: "line" | "area" | "points" | "bars" | "spread" | "histogram"; axis: "left" | "right"; color: number; hue?: string; n: number;
  last?: number; segs?: XY[][]; raw?: XY[][]; bars?: [number, number, number, number?][]; bins?: [number, number, number][]; boxes?: Box[] };
type Panel = { title: string; series: Series[] };
type AxisSpec = { label: string; range: [number, number] | null; log: boolean };
type Cell = string | number | null;
export type Graph = {
  kind: "graph" | "table" | "none"; title?: string; note?: string; made_of?: string; wide?: boolean; open?: string; stack?: boolean;
  panels: Panel[]; facts: string[]; x: AxisSpec & { cats: string[] | null }; y: AxisSpec; y2: AxisSpec | null;
  marks: { x?: number; y?: number; label?: string }[]; rows: Row[]; columns?: string[]; cells?: Cell[][];
  files?: (FileOf | null)[];
};
type Row = { [field: string]: Cell | FileOf };
type Drawn = { rows: number; start: number; graphs: Graph[] };

const HUES = 7;
const hue = (s: Series) => s.hue || (s.color < HUES ? `var(--s${s.color + 1})` : "var(--faint)");

/** A number as an axis or a readout says it. `t` is seconds into the job and `at` the clock. */
function say(v: Cell | undefined, field = ""): string {
  if (v == null) return "";
  if (typeof v === "string") return v;
  if (field === "at") return new Date(v * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  if (field === "t") return v < 120 ? `${Math.round(v)}s` : v < 7200 ? `${Math.round(v / 60)}m` : `${(v / 3600).toFixed(1)}h`;
  if (Math.abs(v) >= 1e4) return new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 2 }).format(v);
  return String(+v.toPrecision(4));
}

/** Every graph of the job, two side by side where there is room unless one asks for the full width. */
export function JobGraphs({ job }: { job: Job }) {
  const running = job.state === "running";
  const { data, error } = useResource<Drawn>(`/api/job/${encodeURIComponent(job.id)}/graphs`, {
    // while it runs the poll keeps up with its rows; its end and any redraw after it come as events
    events: (e) => e.type === "job.updated" && e.data?.id === job.id && e.data?.state !== "running",
    poll: running ? 4000 : false,
  });
  const [opened, setOpened] = useState<Opened[]>([]); // files opened from any of the graphs, the newest first
  if (!data) return error ? <p className="lr-pulse warn">The graphs could not be drawn: {error.message}</p> : null;
  const graphs = data.graphs.filter((g) => g.kind !== "none");
  const files: Files = { opened, open: (o) => setOpened((had) => {
    const next = { ...o, color: o.color || colourOf(graphs, o.file), turn: Math.max(0, ...had.map((x) => x.turn)) + 1 };
    return had.some((x) => sameFile(x.file, o.file)) ? had.map((x) => (sameFile(x.file, o.file) ? { ...x, turn: next.turn } : x)) : [next, ...had].slice(0, 8);
  }) };
  if (!graphs.length) return null;
  return (
    <div className="train-charts">
      <div className={`chart-grid${graphs.length === 1 ? " one" : ""}`}>
        {graphs.map((g, i) => <GraphView key={`${i}${g.title}`} g={g} files={files} />)}
      </div>
      <OpenFiles opened={opened} close={(o) => setOpened((had) => had.filter((x) => x !== o))} clear={() => setOpened([])} />
    </div>
  );
}

type Files = { opened: Opened[]; open: (o: Omit<Opened, "turn">) => void };

/** The colour a file's row has in the graphs, so a clip opened from a table is told apart the same way. */
function colourOf(graphs: Graph[], file: FileOf): string | undefined {
  for (const g of graphs) for (const p of g.panels) for (const s of p.series) {
    const refs = [...(s.segs || []).flat().map((q) => q[2]), ...(s.bars || []).map((b) => b[3]), ...(s.boxes || []).flatMap((b) => b.pts.map((q) => q[1]))];
    if (refs.some((r) => { const f = r === undefined ? null : (g.rows[r]?._file as FileOf | undefined); return f && sameFile(f, file); })) return hue(s);
  }
}

function GraphView({ g, files }: { g: Graph; files: Files }) {
  const names = [...new Map(g.panels.flatMap((p) => p.series).map((s) => [s.name, s])).values()].sort((a, b) => a.color - b.color);
  const [only, setOnly] = useState<string | null>(null);
  const picked = names.some((s) => s.name === only) ? only : null;
  const dim = (s: Series) => picked !== null && s.name !== picked;
  return (
    <figure className={`chart jg${g.wide || g.panels.length > 1 ? " wide" : ""}`}>
      {g.title && <figcaption><span className="label">{g.title}</span></figcaption>}
      {names.length > 1 && (
        <div className="jg-key">
          {names.map((s) => (
            <button key={s.name} type="button" className={dim(s) ? "off" : ""} aria-pressed={picked === s.name}
              onClick={() => setOnly(picked === s.name ? null : s.name)}>
              <i style={{ background: hue(s) }} />{s.name}{s.last !== undefined && s.kind === "line" && <b>{say(s.last)}</b>}
            </button>
          ))}
        </div>
      )}
      {g.kind === "table" ? <Rows g={g} files={files} /> : (
        <div className={`jg-panels n${Math.min(3, g.panels.length)}`}>
          {g.panels.map((p) => <PanelView key={p.title} g={g} p={p} dim={dim} files={files} />)}
        </div>
      )}
      {g.made_of && <p className="chart-note">{g.made_of[0].toUpperCase() + g.made_of.slice(1)}.</p>}
      {g.note && <p className="chart-note">{g.note}</p>}
    </figure>
  );
}

function Rows({ g, files }: { g: Graph; files: Files }) {
  if (!g.cells?.length) return <p className="jg-none">No rows yet.</p>;
  const cols = g.columns!, opens = !!g.files?.some(Boolean);
  return (
    <div className="jg-table"><table className="table">
      <thead><tr>{opens && <th aria-label="Open" />}{cols.map((c) => <th key={c}>{c.replace(/_/g, " ")}</th>)}</tr></thead>
      <tbody>{g.cells.map((row, i) => {
        const file = g.files?.[i], on = file && files.opened.some((o) => sameFile(o.file, file));
        const said = row.map((v, k) => (cols[k] === g.open ? "" : typeof v === "number" ? `${cols[k].replace(/_/g, " ")} ${say(v, cols[k])}` : say(v))).filter(Boolean);
        const open = () => file && files.open({ file, name: said[0] || short(file[1]), about: said.slice(1, 5).join(" · ") || short(file[1]) });
        return (
          <tr key={i} className={`${file ? "click" : ""}${on ? " on" : ""}`} onClick={open}>
            {opens && <td className="jg-open">{file && <button type="button" aria-label={`Open ${short(file[1])}`}><svg width="10" height="10" viewBox="0 0 12 12" aria-hidden><path d="M2.8 1.2v9.6L10.6 6z" /></svg></button>}</td>}
            {row.map((v, k) => <td key={k} className={typeof v === "number" ? "num" : ""} title={typeof v === "string" ? v : undefined}>{file && cols[k] === g.open ? short(file[1]) : say(v, cols[k])}</td>)}</tr>);
      })}</tbody>
    </table></div>
  );
}

/** Where a value sits between two pixels, evenly or by its logarithm; null when it has no place on the scale. */
function scale(range: [number, number], a: number, b: number, log = false) {
  const L = log && range[0] > 0;
  let [lo, hi] = L ? [Math.log10(range[0]), Math.log10(range[1])] : range;
  if (!(hi > lo)) { lo -= 0.5; hi += 0.5; }
  const at = (v: number) => (L && v <= 0 ? null : a + (((L ? Math.log10(v) : v) - lo) / (hi - lo)) * (b - a));
  const back = (px: number) => { const v = lo + ((px - a) / (b - a)) * (hi - lo); return L ? 10 ** v : v; };
  const ticks = (n: number) => {
    if (!L) return niceTicks(lo, hi, n).filter((v) => v >= lo && v <= hi);
    const tens = Array.from({ length: Math.ceil(hi) - Math.floor(lo) + 1 }, (_, i) => 10 ** (Math.floor(lo) + i));
    const inside = (v: number) => Math.log10(v) >= lo - 1e-9 && Math.log10(v) <= hi + 1e-9;
    return tens.filter(inside).length > 1 ? tens.filter(inside) : tens.flatMap((v) => [v, 2 * v, 5 * v]).filter(inside);
  };
  return { at, back, ticks };
}

type Hit = { x: number; y: number; color: string; head: string; lines: [string, string][]; row?: number };

function PanelView({ g, p, dim, files }: { g: Graph; p: Panel; dim: (s: Series) => boolean; files: Files }) {
  const box = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(0);
  const [hit, setHit] = useState<Hit | null>(null);
  const clip = `jg${useId().replace(/:/g, "")}`;
  useEffect(() => {
    if (!box.current) return;
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)));
    ro.observe(box.current);
    return () => ro.disconnect();
  }, []);
  const H = g.panels.length > 2 ? 190 : 250, T = 22, B = 38, R = g.y2 ? 54 : 12;
  const main = g.y.range || g.y2?.range;
  const empty = !p.series.length || !main;
  const yTicks = main ? scale(main, H - B, T, g.y.range ? g.y.log : false).ticks(5) : [];
  const L = Math.max(44, 14 + 6.8 * Math.max(0, ...yTicks.map((v) => say(v).length)));
  const iw = Math.max(10, w - L - R), ih = H - T - B;
  const left = scale(main || [0, 1], T + ih, T, !!g.y.range && g.y.log);
  const right = g.y2?.range ? scale(g.y2.range, T + ih, T) : left;
  const cats = g.x.cats, band = cats ? iw / Math.max(1, cats.length) : 0;
  const nx = scale(g.x.range || [0, 1], L + 6, L + iw - 6, g.x.log);
  const X = (v: number) => (cats ? L + band * (v + 0.5) : nx.at(v));
  const Yof = (s: Series) => (s.axis === "right" ? right : left).at;
  const xName = (v: number) => (cats ? cats[v] : say(v, g.x.label));

  const beside = p.series.filter((s) => s.kind === "bars" || s.kind === "spread");
  const slot = Math.min((band * 0.76) / Math.max(1, g.stack ? 1 : beside.length), 44);
  const shift = (s: Series) => (g.stack && s.kind === "bars" ? 0 : (beside.indexOf(s) - (beside.length - 1) / 2) * slot);
  const every = cats ? Math.max(1, Math.ceil((Math.min(110, Math.max(...cats.map((c) => c.length), 1) * 6.6) + 10) / Math.max(1, band))) : 1;

  // what the pointer can be over: every mark's own spot, with the row it stands for
  const hits: Hit[] = [];
  const marks: ReactNode[] = [];
  const tops = new Map<string, number>();
  const rowLines = (row?: number): [string, string][] => (row === undefined || !g.rows[row] ? []
    : Object.entries(g.rows[row]).filter(([k, v]) => v != null && !(k === "job" || k === "n" || (k === "start" && v === 1)) && !k.startsWith("_"))
      .slice(0, 12).map(([k, v]) => [k, say(v as Cell, k)]));
  const path = (pts: [number, number][]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");
  if (w > 0 && !empty) for (const [si, s] of p.series.entries()) {
    const color = hue(s), Y = Yof(s), off = dim(s), key = `${si}`;
    const place = (q: XY) => { const x = X(q[0]), y = Y(q[1]); return x === null || y === null ? null : [x, y] as [number, number]; };
    const add = (h: Hit) => { if (!off) hits.push(h); };
    const out: ReactNode[] = [];
    for (const [k, seg] of (s.raw || []).entries()) out.push(<path key={`r${k}`} d={path(seg.map(place).filter((q) => q !== null))} className="jg-raw" stroke={color} />);
    for (const [k, seg] of (s.segs || []).entries()) {
      const pts = seg.map(place);
      const on = pts.filter((q) => q !== null);
      seg.forEach((q, i) => { const at = pts[i]; if (at) add({ x: at[0], y: at[1], color, row: q[2], head: `${s.name}: ${say(q[1])}`, lines: q[2] === undefined ? [[g.x.label, xName(q[0])]] : rowLines(q[2]) }); });
      if (s.kind === "points" || on.length === 1) out.push(...on.map((q, i) => <circle key={`${k}.${i}`} cx={q[0]} cy={q[1]} r={on.length > 400 ? 3 : 4} className="jg-dot" fill={color} />));
      else {
        if (s.kind === "area" && on.length) out.push(<path key={`a${k}`} d={`${path(on)}L${on[on.length - 1][0].toFixed(1)},${T + ih}L${on[0][0].toFixed(1)},${T + ih}Z`} fill={color} opacity={0.12} />);
        out.push(<path key={k} d={path(on)} className="jg-line" stroke={color} />);
      }
    }
    for (const [x, v, n, row] of s.bars || []) {
      const under = `${x}${v < 0}`, from = g.stack ? tops.get(under) || 0 : 0;
      if (g.stack) tops.set(under, from + v);
      const a = Y(from) ?? T + ih, b = Y(from + v);
      if (b === null) continue;
      const bw = Math.max(2, slot - 2), bx = X(x)! + shift(s) - bw / 2, top = Math.min(a, b), h = Math.max(1, Math.abs(a - b));
      out.push(<path key={`b${x}`} d={bar(bx, top, bw, h, g.stack ? 0 : Math.min(4, bw / 2, h), v < 0)} fill={color} stroke="var(--raised)" strokeWidth={g.stack ? 1 : 0} />);
      add({ x: bx + bw / 2, y: top, color, row, head: `${s.name}: ${say(v)}`, lines: row === undefined ? [[g.x.label, xName(x)], ["rows", String(n)]] : rowLines(row) });
    }
    for (const [a, b, n] of s.bins || []) {
      const x0 = X(a)!, x1 = X(b)!, y = Y(n)!;
      if (n) out.push(<path key={`h${a}`} d={bar(x0 + 1, y, Math.max(1, x1 - x0 - 2), T + ih - y, 2, false)} fill={color} opacity={p.series.length > 1 ? 0.6 : 1} />);
      if (n) add({ x: (x0 + x1) / 2, y, color, head: `${n} rows`, lines: [[g.x.label, `${say(a)} to ${say(b)}`], ...(p.series.length > 1 ? [["", s.name] as [string, string]] : [])] });
    }
    for (const b of s.boxes || []) {
      const cx = X(b.x)! + shift(s), [lo, q1, mid, q3, hi] = [b.lo, b.q1, b.mid, b.q3, b.hi].map((v) => Y(v) ?? T + ih), bw = Math.max(6, slot * 0.72);
      b.pts.forEach(([v, row], i) => {
        const y = Y(v), x = cx + (((i * 7) % 11) - 5) / 11 * bw * 0.8;
        if (y === null) return;
        out.push(<circle key={`p${b.x}.${i}`} cx={x} cy={y} r={2.6} fill={color} opacity={0.4} />);
        add({ x, y, color, row, head: `${s.name}: ${say(v)}`, lines: rowLines(row) });
      });
      out.push(<g key={`x${b.x}`} stroke={color}><line x1={cx} x2={cx} y1={hi} y2={q3} /><line x1={cx} x2={cx} y1={q1} y2={lo} />
        <rect x={cx - bw / 2} width={bw} y={q3} height={Math.max(1, q1 - q3)} rx={3} fill={color} fillOpacity={0.16} strokeOpacity={0.5} />
        <line x1={cx - bw / 2} x2={cx + bw / 2} y1={mid} y2={mid} strokeWidth={2.5} /></g>);
      add({ x: cx, y: mid, color, head: `${s.name}: median ${say(b.mid)}`, lines: [["middle half", `${say(b.q1)} to ${say(b.q3)}`], ["range", `${say(b.lo)} to ${say(b.hi)}`], ["rows", String(b.n)]] });
    }
    marks.push(<g key={key} opacity={off ? 0.12 : 1}>{out}</g>);
  }
  const near = (e: MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    let best: Hit | null = null, d = Infinity;
    for (const h of hits) { const k = (h.x - px) ** 2 + ((h.y - py) * 0.7) ** 2; if (k < d) { d = k; best = h; } }
    return best && d < 60 ** 2 ? best : null;
  };
  const fileOf = (h: Hit | null) => (h?.row === undefined ? undefined : g.rows[h.row]?._file) as FileOf | undefined;
  // with the keyboard: the arrows go from mark to mark, Enter opens its file
  const keys = (e: KeyboardEvent) => {
    const marks = hits.filter(fileOf).sort((a, b) => a.x - b.x || a.y - b.y), at = marks.findIndex((h) => hit && h.x === hit.x && h.y === hit.y && h.row === hit.row && h.head === hit.head);
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key], f = fileOf(hit);
    if (step && marks.length) setHit(marks[at < 0 ? 0 : (at + step + marks.length) % marks.length]);
    else if (e.key === "Enter" && hit && f) files.open(openedFrom(hit, f));
    else return;
    e.preventDefault();
  };
  const openedFrom = (h: Hit, file: FileOf): Omit<Opened, "turn"> => ({ file, name: h.head.slice(0, h.head.lastIndexOf(":")), color: h.color,
    about: h.lines.filter(([k, v]) => k !== g.open && k !== "t" && v !== h.head.slice(0, h.head.lastIndexOf(":"))).slice(0, 5).map(([k, v]) => `${k.replace(/_/g, " ")} ${v}`).join(" · ") || short(file[1]) });
  return (
    <div className="jg-panel">
      {p.title && <div className="jg-panel-t">{p.title}</div>}
      <div ref={box} className="chart-box" style={{ height: H }}>
        {empty ? <p className="jg-none">Nothing to draw yet.</p> : w > 0 && (
          <svg width={w} height={H} onPointerMove={(e) => setHit(near(e))} onPointerLeave={() => setHit(null)}
            onClick={(e) => { const h = near(e), f = fileOf(h); if (h && f) files.open(openedFrom(h, f)); }} style={fileOf(hit) ? { cursor: "pointer" } : undefined}
            tabIndex={hits.some(fileOf) ? 0 : undefined} onMouseDown={(e) => e.preventDefault()} onKeyDown={keys} onBlur={() => setHit(null)} role={hits.some(fileOf) ? "application" : "img"}
            aria-label={`${g.title || g.y.label}${p.title ? `, ${p.title}` : ""}: ${p.series.map((s) => `${s.name}, ${s.n} values`).join("; ")}`}>
            <defs><clipPath id={clip}><rect x={L - 5} y={T - 5} width={iw + 10} height={ih + 6} /></clipPath></defs>
            <text x={0} y={10} className="axis-t">{g.y.label.replace(/_/g, " ")}</text>
            {g.y2 && <text x={w} y={10} textAnchor="end" className="axis-t">{g.y2.label.replace(/_/g, " ")}</text>}
            {yTicks.map((v) => { const y = left.at(v)!; return (
              <g key={v}><line x1={L} x2={L + iw} y1={y} y2={y} className="grid" />
                <text x={L - 7} y={y + 4} textAnchor="end" className="axis-t">{say(v)}</text></g>); })}
            {g.y2?.range && right.ticks(5).map((v) => <text key={v} x={L + iw + 7} y={right.at(v)! + 4} className="axis-t">{say(v)}</text>)}
            <line x1={L} x2={L + iw} y1={T + ih} y2={T + ih} className="axis" />
            {cats ? cats.map((c, i) => i % every === 0 && (
              <text key={c} x={X(i)!} y={T + ih + 16} textAnchor="middle" className="axis-t">{fit(c, band * every - 6)}<title>{c}</title></text>))
              : nx.ticks(Math.max(2, Math.floor(iw / 90))).map((v) => { const x = nx.at(v)!; return (
                <text key={v} x={x} y={T + ih + 16} textAnchor={x > L + iw - 14 ? "end" : "middle"} className="axis-t">{say(v, g.x.label)}</text>); })}
            <text x={L + iw} y={H - 5} textAnchor="end" className="axis-t">{(g.x.label === "t" ? "time in" : g.x.label === "n" ? "order" : g.x.label).replace(/_/g, " ")}</text>
            <g clipPath={`url(#${clip})`}>{marks}</g>
            {g.marks.map((m, i) => {
              const x = m.x !== undefined ? X(m.x) : null, y = m.y !== undefined ? left.at(m.y) : null;
              if (x !== null && x >= L && x <= L + iw) return <g key={i}><line x1={x} x2={x} y1={T} y2={T + ih} className="jg-mark" />
                <text x={x + (x > L + iw - 120 ? -5 : 5)} y={T + 9} textAnchor={x > L + iw - 120 ? "end" : "start"} className="axis-t mark-t">{m.label}</text></g>;
              if (y !== null && y >= T && y <= T + ih) return <g key={i}><line x1={L} x2={L + iw} y1={y} y2={y} className="jg-mark" />
                <text x={L + iw - 4} y={y - 5} textAnchor="end" className="axis-t mark-t">{m.label}</text></g>;
              return null;
            })}
            {files.opened.length > 0 && hits.filter((h) => { const f = fileOf(h); return f && files.opened.some((o) => sameFile(o.file, f)); })
              .map((h, i) => <circle key={i} cx={h.x} cy={h.y} r={7.5} className="jg-opened" />)}
            {hit && <circle cx={hit.x} cy={hit.y} r={5.5} fill={hit.color} stroke="var(--raised)" strokeWidth={2} pointerEvents="none" />}
          </svg>
        )}
        {hit && (
          <div className="tip jg-tip" style={{ ...(hit.x > w / 2 ? { right: w - hit.x + 12 } : { left: hit.x + 12 }), top: Math.max(0, Math.min(hit.y - 20, H - 40 - 17 * hit.lines.length)) }}>
            <div><i style={{ background: hit.color }} /><b>{hit.head}</b></div>
            {hit.lines.map(([k, v]) => <div key={k + v} className="jg-kv"><span>{k.replace(/_/g, " ")}</span>{v}</div>)}
            {fileOf(hit) && <div className="jg-kv">Click to open</div>}
          </div>
        )}
      </div>
    </div>
  );
}

const fit = (s: string, px: number) => { const n = Math.max(3, Math.floor(px / 6.4)); return s.length > n ? `${s.slice(0, n - 1)}…` : s; };

/** A bar square on its baseline, its data end rounded. */
function bar(x: number, y: number, w: number, h: number, r: number, down: boolean): string {
  r = Math.min(r, h, w / 2);
  return down ? `M${x},${y}H${x + w}V${y + h - r}q0,${r} ${-r},${r}H${x + r}q${-r},0 ${-r},${-r}Z`
    : `M${x},${y + h}V${y + r}q0,${-r} ${r},${-r}H${x + w - r}q${r},0 ${r},${r}V${y + h}Z`;
}
