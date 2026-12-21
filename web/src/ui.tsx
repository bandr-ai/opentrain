import { Component, type CSSProperties, type MouseEvent, ReactNode, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { CiteRef, renderMarkdown } from "./markdown";

// ------------------------------------------------------------------ pixel glyphs and the mascot
//
// No icon set: a handful of 8x8 pixel glyphs where a mark says more than a word, and a pixel monkey (bandr's
// mascot) for the brand, empty tabs and "working". Drawn as crisp rects so they stay sharp at any size.

const glyphs: Record<string, string[]> = {
  terminal: ["########", "#......#", "#.#....#", "#..#...#", "#.#....#", "#...##.#", "#......#", "########"],
  thought: ["..####..", ".#....#.", "#.#.#..#", "#......#", ".######.", "...#....", "..#.....", "........"],
  file: [".#####..", ".#...##.", ".#....#.", ".#.##.#.", ".#....#.", ".#.##.#.", ".#....#.", ".######."],
  activity: ["........", "...#....", "...##...", "..#.#.#.", "###.####", "....#...", "........", "........"],
  check: ["........", ".......#", "......##", "#....##.", "##..##..", ".####...", "..##....", "........"],
  x: ["##....##", ".##..##.", "..####..", "...##...", "..####..", ".##..##.", "##....##", "........"],
  sidebar: ["########", "#..#...#", "#..#...#", "#..#...#", "#..#...#", "#..#...#", "########", "........"],
  upload: ["...##...", "..####..", ".######.", "...##...", "...##...", "#..##..#", "#......#", "########"],
  hf: [".######.", "#......#", "#.#..#.#", "#......#", "#.#..#.#", "#..##..#", "#......#", ".######."],
  pen: ["......##", ".....###", "....###.", "...###..", "..###...", ".###....", "##......", "##......"],
};

function pixels(rows: string[], color: (ch: string) => string | null) {
  const out: ReactNode[] = [];
  rows.forEach((row, y) => {
    for (let x = 0; x < row.length; x++) {
      const c = color(row[x]);
      if (c) out.push(<rect key={`${x}.${y}`} x={x} y={y} width={1.04} height={1.04} {...(c === "currentColor" ? { fill: c } : { style: { "--pixel": c } as CSSProperties })} />);
    }
  });
  return out;
}

export function Icon({ name, className }: { name: keyof typeof glyphs | string; className?: string }) {
  const rows = glyphs[name];
  if (!rows) return null;
  return (
    <svg viewBox="0 0 8 8" className={`px ${className || ""}`} shapeRendering="crispEdges" aria-hidden="true">
      {pixels(rows, (ch) => (ch === "#" ? "currentColor" : null))}
    </svg>
  );
}

const MONKEY = [
  "......BBBB......",
  "....BBBBBBBB....",
  "...BBBBBBBBBB...",
  ".BBBBTTBBTTBBBB.",
  "BTTBTTTTTTTTBTTB",
  "BTTBTWETTWETBTTB",
  "BTTBTEETTEETBTTB",
  ".BBBTTTTTTTTBBB.",
  "...BTTTTTTTTB...",
  "...BTTNTTNTTB...",
  "...BTTTTTTTTB...",
  "....BTTMMTTB....",
  ".....BTTTTB.....",
  "......BBBB......",
];
const FUR: Record<string, string> = { B: "var(--fur)", T: "var(--face)", E: "var(--eye)", W: "#ffffff", N: "var(--fur)", M: "var(--fur)" };

/** bandr's monkey, in pixels. `mood`: "idle", "working" (bobs) or "sleeping" (eyes shut, for empty states). */
export function Monkey({ size = 32, mood = "idle", className }: { size?: number; mood?: "idle" | "working" | "sleeping"; className?: string }) {
  const rows = mood === "sleeping"
    ? MONKEY.map((r, y) => (y === 5 ? r.replace(/[WE]/g, "T") : y === 6 ? r.replace(/E/g, "M") : r))
    : MONKEY;
  return (
    <svg viewBox="0 0 16 14" width={size} height={(size * 14) / 16} shapeRendering="crispEdges" aria-hidden="true"
      className={`monkey monkey-${mood}${className ? ` ${className}` : ""}`}>
      {pixels(rows, (ch) => FUR[ch] || null)}
    </svg>
  );
}

// ------------------------------------------------------------------ toasts

type Toast = { id: number; text: string; bad?: boolean };
let toasts: Toast[] = [];
const toastSubs = new Set<() => void>();
let toastSeq = 0;

export function toast(text: string, bad = false) {
  const id = ++toastSeq;
  toasts = [...toasts, { id, text, bad }];
  toastSubs.forEach((f) => f());
  setTimeout(() => {
    toasts = toasts.filter((t) => t.id !== id);
    toastSubs.forEach((f) => f());
  }, bad ? 7000 : 3500);
}

export function toastError(e: unknown) {
  toast(e instanceof Error ? e.message : String(e), true);
}

export function Toasts() {
  const list = useSyncExternalStore(
    (f) => {
      toastSubs.add(f);
      return () => void toastSubs.delete(f);
    },
    () => toasts,
  );
  return (
    <div className="toasts" role="status" aria-live="polite">
      {list.map((t) => (
        <div key={t.id} className={`toast ${t.bad ? "bad" : ""}`}>{t.text}</div>
      ))}
    </div>
  );
}

// ------------------------------------------------------------------ modal

export function Modal({ title, onClose, children, foot, wide }: {
  title: ReactNode; onClose: () => void; children: ReactNode; foot?: ReactNode; wide?: boolean;
}) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  return (
    <div className="modal-back" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className={`modal ${wide ? "wide" : ""}`} role="dialog" aria-modal="true">
        <div className="modal-head">
          <h2>{title}</h2>
          <button className="btn ghost sm" onClick={onClose} aria-label="Close"><Icon name="x" /></button>
        </div>
        <div className="modal-body">{children}</div>
        {foot && <div className="modal-foot">{foot}</div>}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ small pieces

export function Progress({ value }: { value?: number | null }) {
  const indet = value === null || value === undefined;
  return (
    <div className={`progress ${indet ? "indet" : ""}`}>
      <i style={{ width: `${Math.round((value ?? 0) * 100)}%` }} />
    </div>
  );
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="empty">
      <h2>{title}</h2>
      {children && <p>{children}</p>}
      {action}
    </div>
  );
}

/** Markdown, rendered. `mine`: the person's own message (line breaks as typed, typed tags shown as text). */
export function Markdown({ text, mine = false, cites }: { text: string; mine?: boolean; cites?: CiteRef[] }) {
  const html = useMemo(() => renderMarkdown(text, mine, cites), [text, mine, cites]);
  // a code block's Copy button (the rendered HTML carries the button; one handler here serves them all)
  const onClick = (e: MouseEvent<HTMLDivElement>) => {
    const b = (e.target as Element).closest<HTMLButtonElement>("button.md-copy");
    const code = b?.closest(".md-code")?.querySelector("code")?.textContent;
    if (!b || code == null) return;
    navigator.clipboard?.writeText(code).then(() => {
      b.textContent = "Copied";
      window.setTimeout(() => { b.textContent = "Copy"; }, 1500);
    }).catch(() => {});
  };
  return <div className="md" onClick={onClick} dangerouslySetInnerHTML={{ __html: html }} />;
}

// ------------------------------------------------------------------ formatting

export function money(x?: number | null) {
  if (!x) return "$0";
  return x >= 0.01 ? `$${x.toFixed(2)}` : `$${x.toFixed(4)}`;
}

export function dur(s?: number | null) {
  if (s === null || s === undefined) return "";
  if (s < 1) return `${Math.round(s * 1000)}ms`;
  if (s < 60) return s < 10 ? `${s.toFixed(1)}s` : `${Math.round(s)}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${String(Math.floor(s % 60)).padStart(2, "0")}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}

/** How long ago `t` was (seconds since the epoch, or an ISO string): "just now", "5m ago", "3h ago", then the date.
 *  `short` is the terse form for tight lists: "now", "5m", "3h", "2d", "4mo". */
export function ago(t?: number | string | null, { short = false } = {}) {
  if (!t) return "";
  const ms = typeof t === "string" ? Date.parse(t) : t * 1000;
  const s = (Date.now() - ms) / 1000;
  if (short) {
    if (s < 60) return "now";
    if (s < 3600) return `${Math.floor(s / 60)}m`;
    if (s < 86400) return `${Math.floor(s / 3600)}h`;
    if (s < 86400 * 30) return `${Math.floor(s / 86400)}d`;
    return `${Math.floor(s / 86400 / 30)}mo`;
  }
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return shortDate(ms);
}

/** A date as "Mar 4" (from ms since the epoch or an ISO string); empty when there is none or it does not parse. */
export function shortDate(t?: number | string | null) {
  if (t == null || t === "") return "";
  const d = new Date(t);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

/** A token count, short: 950, 1.5k, 12k, 1.2M. */
export function tokens(n: number) {
  const short = (x: number, d: number) => x.toFixed(d).replace(/\.0$/, "");
  return n >= 1e6 ? `${short(n / 1e6, n >= 1e7 ? 0 : 1)}M` : n >= 1e3 ? `${short(n / 1e3, n >= 1e4 ? 0 : 1)}k` : `${n}`;
}

export function pct(x?: number | null) {
  return x === null || x === undefined ? "—" : `${(x * 100).toFixed(x >= 0.995 || x === 0 ? 0 : 1)}%`;
}

// ------------------------------------------------------------------ data hooks

export function useAsync<T>(fn: () => Promise<T>, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const seq = useRef(0);
  const reload = useCallback(() => {
    const n = ++seq.current;
    setLoading(true);
    fn()
      .then((d) => {
        if (n === seq.current) {
          setData(d);
          setError(null);
        }
      })
      .catch((e) => n === seq.current && setError(e instanceof Error ? e.message : String(e)))
      .finally(() => n === seq.current && setLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  useEffect(reload, [reload]);
  return { data, error, loading, reload, setData };
}

/** Whether a CSS media query matches, following changes. */
export function useMedia(query: string): boolean {
  return useSyncExternalStore(
    (f) => {
      const m = window.matchMedia(query);
      m.addEventListener("change", f);
      return () => m.removeEventListener("change", f);
    },
    () => window.matchMedia(query).matches,
  );
}

/** The time now in seconds, ticking every `ms` while `on` (for elapsed times that count up). */
export function useNow(on: boolean, ms = 1000): number {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!on) return;
    setNow(Date.now() / 1000);
    const t = setInterval(() => setNow(Date.now() / 1000), ms);
    return () => clearInterval(t);
  }, [on, ms]);
  return now;
}

/** Run `fn` at once on the first call, then at most every `ms` while calls keep arriving: a call inside the
 *  window runs once more at its end, so the last event is never lost and the first is never delayed. */
export function throttle(fn: () => void, ms: number) {
  let t: ReturnType<typeof setTimeout> | null = null;
  let pending = false;
  const tick = () => {
    if (pending) {
      pending = false;
      fn();
      t = setTimeout(tick, ms);
    } else t = null;
  };
  return () => {
    if (t) { pending = true; return; }
    fn();
    t = setTimeout(tick, ms);
  };
}

/** Whether two server responses are the same data (both plain JSON): a reload that found nothing new keeps the
 *  object already shown, so nothing re-renders for it. */
export function same(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (a === undefined || b === undefined) return false;
  try { return JSON.stringify(a) === JSON.stringify(b); } catch { return false; }
}

/** Whether this tab is in the background (polls wait; events still arrive). */
export const pageHidden = () => typeof document !== "undefined" && document.visibilityState === "hidden";

/** Call `fn` each time the tab comes back to the foreground. Returns the unsubscribe. */
export function onVisible(fn: () => void): () => void {
  const f = () => { if (!pageHidden()) fn(); };
  document.addEventListener("visibilitychange", f);
  return () => document.removeEventListener("visibilitychange", f);
}


/** A view that throws shows what broke and a way back, instead of blanking the whole app. */
export class Boundary extends Component<{ children: ReactNode; resetKey?: string }, { error: Error | null; key?: string }> {
  state: { error: Error | null; key?: string } = { error: null, key: this.props.resetKey };
  static getDerivedStateFromError(error: Error) { return { error }; }
  static getDerivedStateFromProps(p: { resetKey?: string }, s: { error: Error | null; key?: string }) {
    return p.resetKey !== s.key ? { error: null, key: p.resetKey } : null;
  }
  componentDidCatch(error: Error) { console.error("view failed:", error); }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="card card-pad" style={{ margin: 24 }}>
        <b>This view hit an error.</b>
        <p className="small faint">{String(this.state.error.message || this.state.error)}</p>
        <div className="row">
          <button className="btn sm" onClick={() => this.setState({ error: null })}>Try again</button>
          <button className="btn sm ghost" onClick={() => window.location.reload()}>Reload the page</button>
        </div>
      </div>
    );
  }
}
