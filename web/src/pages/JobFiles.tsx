import { KeyboardEvent, PointerEvent, useEffect, useRef, useState } from "react";
import { withDir } from "../api";
import { useResource } from "../useResource";

// The files opened from a job's graphs, under them, the newest first. Sound is drawn as well as played: what
// frequencies it holds over time, and how loud it is, every clip on one time scale so two of them can be compared by
// eye before by ear. Images, video and text show in place.

/** The job that made a file and the file's path as that job printed it. */
export type FileOf = [string, string];
export type Opened = { file: FileOf; name: string; color?: string; about: string };
type FileAbout = { kind: "audio" | "video" | "image" | "text" | null; name: string; bytes: number };
type Sound = { seconds: number; frames: Uint8Array; columns: number; peaks: Float32Array };

const ROWS = 128, FFT = 1024, RATE = 44100, LOW = 60, HIGH = 16000, RANGE_DB = 75;
export const sameFile = (a: FileOf, b: FileOf) => a[0] === b[0] && a[1] === b[1];
/** A path's last two names: enough to tell files apart, with the whole path on hover. */
export const short = (path: string) => path.split("/").slice(-2).join("/");
const clock = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
const mel = (hz: number) => Math.log10(1 + hz / 700), hertz = (m: number) => 700 * (10 ** m - 1);

export function OpenFiles({ opened, close, clear }: { opened: Opened[]; close: (o: Opened) => void; clear: () => void }) {
  const [long, setLong] = useState<Record<string, number>>({}); // seconds of each clip, for the scale they share
  const box = useRef<HTMLDivElement>(null);
  const newest = opened[0]?.file.join();
  useEffect(() => { if (newest) box.current?.scrollIntoView({ block: "nearest", behavior: "smooth" }); }, [newest]);
  if (!opened.length) return null;
  const longest = Math.max(0, ...opened.map((o) => long[o.file.join()] || 0));
  return (
    <div className="jf" ref={box}>
      {opened.map((o, i) => <FileView key={o.file.join()} o={o} play={i === 0} longest={longest} close={() => close(o)}
        heard={(s) => setLong((had) => ({ ...had, [o.file.join()]: s }))} />)}
      {opened.length > 1 && <button type="button" className="jf-clear" onClick={clear}>Close all</button>}
    </div>
  );
}

function FileView({ o, play, longest, heard, close }: { o: Opened; play: boolean; longest: number; heard: (s: number) => void; close: () => void }) {
  const [job, path] = o.file;
  const at = `/api/job/${encodeURIComponent(job)}/file?path=${encodeURIComponent(path)}`;
  const { data, error, reload } = useResource<FileAbout>(`${at}&about=1`);
  const src = withDir(at);
  const head = (
    <>
      <b>{o.color && <i style={{ background: o.color }} />}{o.name}</b>
      <span className="jf-about" title={path}>{o.about}</span>
    </>
  );
  const tail = (
    <>
      <a href={src} download={data?.name || true} title={path} aria-label={`Download ${short(path)}`}>
        <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden><path d="M7 1.5v7.5M3.8 6 7 9.2 10.2 6M2 12.2h10" /></svg></a>
      <button type="button" onClick={close} aria-label={`Close ${short(path)}`}>
        <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden><path d="m3 3 8 8M11 3l-8 8" /></svg></button>
    </>
  );
  if (data?.kind === "audio") return <Clip src={src} play={play} longest={longest} heard={heard} head={head} tail={tail} name={short(path)} />;
  return (
    <div className="jf-file">
      <div className="jf-h">{head}<span className="jf-end">{tail}</span></div>
      {error ? <p className="lr-pulse warn">{error.message}. <button type="button" className="link-ish" onClick={reload}>Try again</button></p>
        : !data ? <p className="jf-wait">Getting the file…</p>
          : data.kind === "video" ? <video controls autoPlay={play} src={src} />
            : data.kind === "image" ? <img src={src} alt={path} />
              : data.kind === "text" ? <TextOf src={src} bytes={data.bytes} />
                : <p className="jf-wait">This kind of file does not show here; download it to open it.</p>}
    </div>
  );
}

function TextOf({ src, bytes }: { src: string; bytes: number }) {
  const [text, setText] = useState("");
  useEffect(() => {
    const c = new AbortController();
    fetch(src, { signal: c.signal, headers: { Range: "bytes=0-199999" } }).then((r) => r.text()).then(setText, () => {});
    return () => c.abort();
  }, [src]);
  return <pre>{text}{bytes > 200_000 && "\n… the first 200 KB; download it for the rest"}</pre>;
}

/** One clip: play, its frequencies over time, its loudness under them, and where the sound is now. */
function Clip({ src, play, longest, heard, head, tail, name }: {
  src: string; play: boolean; longest: number; heard: (s: number) => void; head: React.ReactNode; tail: React.ReactNode; name: string;
}) {
  const audio = useRef<HTMLAudioElement>(null), view = useRef<HTMLDivElement>(null), canvas = useRef<HTMLCanvasElement>(null);
  const [sound, setSound] = useState<Sound | null>(null);
  const [failed, setFailed] = useState(false);
  const [now, setNow] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [w, setW] = useState(0);
  const tell = useRef(heard);
  useEffect(() => { tell.current = heard; });
  useEffect(() => {
    let alive = true;
    listen(src).then((s) => { if (alive) { setSound(s); tell.current(s.seconds); } }, () => { if (alive) setFailed(true); });
    return () => { alive = false; };
  }, [src]);
  useEffect(() => {
    if (!view.current) return;
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)));
    ro.observe(view.current);
    return () => ro.disconnect();
  }, []);
  const seconds = sound?.seconds || 0, wide = Math.max(1, Math.round(w * (longest > 0 && seconds ? seconds / longest : 1)));
  useEffect(() => {
    if (!sound || !canvas.current || w < 2) return;
    const draw = () => canvas.current && paint(canvas.current, sound, wide);
    draw();
    const theme = window.matchMedia("(prefers-color-scheme: dark)"), root = new MutationObserver(draw);
    theme.addEventListener("change", draw);
    root.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => { theme.removeEventListener("change", draw); root.disconnect(); };
  }, [sound, wide, w]);
  useEffect(() => {
    if (!playing) return;
    let id = 0;
    const step = () => { if (audio.current) setNow(audio.current.currentTime); id = requestAnimationFrame(step); };
    step();
    return () => cancelAnimationFrame(id);
  }, [playing]);
  const seek = (s: number) => { if (audio.current && seconds) { audio.current.currentTime = Math.min(seconds, Math.max(0, s)); setNow(audio.current.currentTime); } };
  const toggle = () => { const a = audio.current; if (a) void (a.paused ? a.play().catch(() => {}) : a.pause()); };
  const drag = (e: PointerEvent<HTMLDivElement>) => {
    if (e.type === "pointerdown") e.currentTarget.setPointerCapture(e.pointerId);
    else if (!(e.buttons & 1)) return;
    seek(((e.clientX - e.currentTarget.getBoundingClientRect().left) / wide) * seconds);
  };
  const keys = (e: KeyboardEvent) => {
    if (e.key === " ") toggle(); else if (e.key === "ArrowLeft") seek(now - 0.5); else if (e.key === "ArrowRight") seek(now + 0.5); else return;
    e.preventDefault();
  };
  return (
    <div className="jf-file jf-clip">
      <div className="jf-h">
        <button type="button" className="jf-play" onClick={toggle} aria-label={`${playing ? "Pause" : "Play"} ${name}`}>
          <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden>{playing ? <path d="M2.5 1.5h2.4v9H2.5zM7.1 1.5h2.4v9H7.1z" /> : <path d="M2.8 1.2v9.6L10.6 6z" />}</svg>
        </button>
        {head}
        <span className="jf-end"><span className="jf-time">{clock(now)}{seconds > 0 && ` / ${clock(seconds)}`}</span>{tail}</span>
      </div>
      <div className="jf-view" ref={view}>
        {sound ? (
          <div className="jf-sound" style={{ width: wide }} role="slider" tabIndex={0} aria-label={`Position in ${name}`} aria-valuemin={0}
            aria-valuemax={seconds} aria-valuenow={now} aria-valuetext={clock(now)} onPointerDown={drag} onPointerMove={drag} onKeyDown={keys}>
            <canvas ref={canvas} />
            {[1000, 4000, 12000].map((hz) => <span key={hz} className="jf-hz" style={{ top: SPEC * (1 - (mel(hz) - mel(LOW)) / (mel(HIGH) - mel(LOW))) }}>{hz / 1000}k</span>)}
            <span className="jf-now" style={{ left: (now / seconds) * wide }} />
          </div>
        ) : <div className="jf-sound none">{failed ? "This browser cannot read the sound to draw it; it may still play." : ""}</div>}
      </div>
      <audio ref={audio} src={src} autoPlay={play} preload="auto" onPause={() => setPlaying(false)} onEnded={() => setNow(0)}
        onPlay={(e) => {
          setPlaying(true); // one sound at a time: starting this one pauses the others
          document.querySelectorAll<HTMLMediaElement>(".jf audio, .jf video").forEach((m) => m !== e.currentTarget && m.pause());
        }} />
    </div>
  );
}

const SPEC = 104, WAVE = 34; // heights: the frequencies, then the loudness

/** Fetch a clip and work out what is drawn of it. */
async function listen(src: string): Promise<Sound> {
  const r = await fetch(src);
  if (!r.ok) throw new Error(String(r.status));
  const buf = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await r.arrayBuffer());
  const x = new Float32Array(buf.length);
  for (let c = 0; c < buf.numberOfChannels; c++) { const d = buf.getChannelData(c); for (let i = 0; i < d.length; i++) x[i] += d[i] / buf.numberOfChannels; }
  const columns = Math.min(1200, Math.max(1, Math.ceil(x.length / (FFT / 4)))), hop = x.length / columns;
  // each row of the picture is a band of frequencies, as wide as the ear hears them apart
  const edge = Array.from({ length: ROWS + 1 }, (_, i) => (hertz(mel(LOW) + (i / ROWS) * (mel(HIGH) - mel(LOW))) * FFT) / RATE);
  const hann = Float32Array.from({ length: FFT }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FFT));
  const re = new Float32Array(FFT), im = new Float32Array(FFT), db = new Float32Array(columns * ROWS), peaks = new Float32Array(columns);
  let top = -Infinity;
  for (let c = 0; c < columns; c++) {
    const from = Math.floor(c * hop), mid = Math.floor(from + hop / 2 - FFT / 2);
    for (let i = from; i < Math.min(x.length, from + Math.ceil(hop)); i++) peaks[c] = Math.max(peaks[c], Math.abs(x[i]));
    for (let i = 0; i < FFT; i++) { re[i] = (x[mid + i] || 0) * hann[i]; im[i] = 0; }
    fft(re, im);
    for (let k = 0; k < ROWS; k++) {
      const a = edge[k], b = edge[k + 1];
      let p = 0;
      if (b - a < 1) { // a band narrower than one bin: between its two neighbours
        const m = (a + b) / 2, i = Math.floor(m), f = m - i;
        p = (re[i] ** 2 + im[i] ** 2) * (1 - f) + (re[i + 1] ** 2 + im[i + 1] ** 2) * f;
      } else for (let i = Math.floor(a); i < b; i++) p = Math.max(p, re[i] ** 2 + im[i] ** 2);
      const v = 10 * Math.log10(p + 1e-12);
      db[c * ROWS + k] = v;
      if (v > top) top = v;
    }
    if (c % 200 === 199) await new Promise((ok) => setTimeout(ok)); // the page stays live while a long clip is read
  }
  return { seconds: buf.duration, columns, peaks, frames: Uint8Array.from(db, (v) => Math.max(0, Math.min(255, 255 * (1 + (v - top) / RANGE_DB)))) };
}

/** An in-place radix-2 transform. */
function fft(re: Float32Array, im: Float32Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const step = (-2 * Math.PI) / len;
    for (let k = 0; k < len / 2; k++) {
      const wr = Math.cos(step * k), wi = Math.sin(step * k);
      for (let i = k; i < n; i += len) {
        const j = i + len / 2, tr = re[j] * wr - im[j] * wi, ti = re[j] * wi + im[j] * wr;
        re[j] = re[i] - tr; im[j] = im[i] - ti; re[i] += tr; im[i] += ti;
      }
    }
  }
}

// quiet to loud, away from the page's own colour in either theme
const DARK = ["#161515", "#3d1a12", "#8f3318", "#e0663f", "#f6b877", "#fff4df"], LIGHT = ["#f7f5f2", "#f5d9cc", "#e59a7c", "#c64b2b", "#7d2614", "#2b0e08"];

function paint(el: HTMLCanvasElement, s: Sound, wide: number) {
  const css = getComputedStyle(el), bg = parseInt(css.getPropertyValue("--bg").trim().slice(1, 3), 16);
  const stops = (bg < 128 ? DARK : LIGHT).map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
  const ratio = window.devicePixelRatio || 1, g = el.getContext("2d")!;
  el.width = wide * ratio; el.height = (SPEC + WAVE) * ratio;
  el.style.width = `${wide}px`; el.style.height = `${SPEC + WAVE}px`;
  const small = document.createElement("canvas");
  small.width = s.columns; small.height = ROWS;
  const sg = small.getContext("2d")!, img = sg.createImageData(s.columns, ROWS);
  for (let c = 0; c < s.columns; c++) for (let k = 0; k < ROWS; k++) {
    const v = (s.frames[c * ROWS + k] / 255) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(v)), f = v - i, o = ((ROWS - 1 - k) * s.columns + c) * 4;
    for (let q = 0; q < 3; q++) img.data[o + q] = stops[i][q] * (1 - f) + stops[i + 1][q] * f;
    img.data[o + 3] = 255;
  }
  sg.putImageData(img, 0, 0);
  g.scale(ratio, ratio);
  g.imageSmoothingQuality = "high";
  g.drawImage(small, 0, 0, wide, SPEC);
  g.fillStyle = css.getPropertyValue("--muted");
  const mid = SPEC + WAVE / 2 + 2, bars = Math.max(1, Math.floor(wide / 3));
  for (let b = 0; b < bars; b++) {
    let p = 0;
    for (let c = Math.floor((b / bars) * s.columns); c < Math.max(Math.floor((b / bars) * s.columns) + 1, ((b + 1) / bars) * s.columns); c++) p = Math.max(p, s.peaks[Math.min(c, s.columns - 1)]);
    const h = Math.max(1, Math.min(1, p) * (WAVE - 6));
    g.fillRect(b * 3, mid - h / 2, 2, h);
  }
}
