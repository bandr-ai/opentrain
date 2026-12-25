import { KeyboardEvent, PointerEvent, ReactNode, SyntheticEvent, useEffect, useId, useMemo, useRef, useState } from "react";
import { withDir } from "../api";
import { useResource } from "../useResource";

// The files opened from a job's graphs, under them, the newest first. A clip is a line: play it, and how loud
// it is over time, every clip on one scale of time and loudness so gaps, lengths and levels compare by eye. Images, video
// and text show in place.

/** The job that made a file and the file's path as that job printed it. */
export type FileOf = [string, string];
/** `turn` goes up each time it is opened, so opening it again plays it again. */
export type Opened = { file: FileOf; name: string; color?: string; about: string; turn: number };
type FileAbout = { kind: "audio" | "video" | "image" | "text" | null; name: string; bytes: number };
type Sound = { loud: Float32Array; most: number };
type Size = { seconds: number; most: number };

export const sameFile = (a: FileOf, b: FileOf) => a[0] === b[0] && a[1] === b[1];
/** A path's last two names: enough to tell files apart, with the whole path on hover. */
export const short = (path: string) => path.split("/").slice(-2).join("/");
const clock = (s: number) => { const t = Math.round(s * 10); return `${Math.floor(t / 600)}:${((t % 600) / 10).toFixed(1).padStart(4, "0")}`; };

type Scale = { seconds: number; loud: number };

export function OpenFiles({ opened, close, clear }: { opened: Opened[]; close: (o: Opened) => void; clear: () => void }) {
  const [sizes, setSizes] = useState<Record<string, Size>>({}); // what each clip came to, for the scales they share
  const box = useRef<HTMLDivElement>(null);
  const newest = Math.max(0, ...opened.map((o) => o.turn));
  useEffect(() => { if (newest) box.current?.scrollIntoView({ block: "nearest", behavior: "smooth" }); }, [newest]);
  if (!opened.length) return null;
  const read = opened.map((o) => sizes[o.file.join()]).filter(Boolean);
  const scale = { seconds: Math.max(0, ...read.map((s) => s.seconds)), loud: Math.max(0, ...read.map((s) => s.most)) };
  return (
    <div className="jf" ref={box}>
      {opened.map((o) => <FileView key={o.file.join()} o={o} scale={scale} close={() => close(o)}
        heard={(s) => setSizes((had) => ({ ...had, [o.file.join()]: s }))} />)}
      {opened.length > 1 && <button type="button" className="jf-clear" onClick={clear}>Close all</button>}
    </div>
  );
}

function FileView({ o, scale, heard, close }: { o: Opened; scale: Scale; heard: (s: Size) => void; close: () => void }) {
  const [job, path] = o.file;
  const at = `/api/job/${encodeURIComponent(job)}/file?path=${encodeURIComponent(path)}`;
  const { data, error, reload } = useResource<FileAbout>(`${at}&about=1`);
  const src = withDir(at);
  const video = useRef<HTMLVideoElement>(null);
  useEffect(() => { again(video.current); }, [o.turn, data]);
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
  if (data?.kind === "audio") return <Clip src={src} turn={o.turn} scale={scale} heard={heard} color={o.color} head={head} tail={tail} name={short(path)} />;
  return (
    <div className="jf-file">
      <div className="jf-h">{head}<span className="jf-end">{tail}</span></div>
      {error ? <p className="lr-pulse warn">{error.message}. <button type="button" className="link-ish" onClick={reload}>Try again</button></p>
        : !data ? <p className="jf-wait">Getting the file…</p>
          : data.kind === "video" ? <video controls ref={video} onPlay={alone} src={src} />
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

const TALL = 48, DRAWN_S = 600; // a longer sound plays on a plain line: drawing it would hold all of it in memory

/** Play from the start. */
const again = (m: HTMLMediaElement | null) => { if (m) { m.currentTime = 0; void m.play().catch(() => {}); } };

/** One sound at a time: starting this one pauses the others. */
const alone = (e: SyntheticEvent<HTMLMediaElement>) => document.querySelectorAll<HTMLMediaElement>(".jf audio, .jf video")
  .forEach((m) => m !== e.currentTarget && m.pause());

/** One clip: play, and its loudness, filled in up to where the sound is now. */
function Clip({ src, turn, scale, heard, color, head, tail, name }: {
  src: string; turn: number; scale: Scale; heard: (s: Size) => void; color?: string; head: ReactNode; tail: ReactNode; name: string;
}) {
  const audio = useRef<HTMLAudioElement>(null), view = useRef<HTMLDivElement>(null);
  const [seconds, setSeconds] = useState(0);
  const [sound, setSound] = useState<Sound | "none" | null>(null); // none: it cannot be drawn, and still plays
  const [now, setNow] = useState(0);
  const [over, setOver] = useState<number | null>(null); // the time under the pointer
  const [playing, setPlaying] = useState(false);
  const [bad, setBad] = useState(false); // the browser cannot read it as sound
  const [w, setW] = useState(0);
  const tell = useRef(heard);
  useEffect(() => { tell.current = heard; });
  useEffect(() => { again(audio.current); }, [turn]);
  useEffect(() => {
    if (!seconds) return;
    const c = new AbortController();
    const done = (s: Sound | "none") => { if (!c.signal.aborted) { setSound(s); tell.current({ seconds, most: s === "none" ? 0 : s.most }); } };
    if (seconds > DRAWN_S) done("none"); else listen(src, c.signal).then(done, () => done("none"));
    return () => c.abort();
  }, [src, seconds]);
  useEffect(() => {
    if (!view.current) return;
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)));
    ro.observe(view.current);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    if (!playing) return;
    let id = 0;
    const step = () => { if (audio.current) setNow(audio.current.currentTime); id = requestAnimationFrame(step); };
    step();
    return () => cancelAnimationFrame(id);
  }, [playing]);
  const clip = `jf${useId().replace(/:/g, "")}`;
  const wide = Math.max(1, Math.round(w * (sound && scale.seconds > seconds ? seconds / scale.seconds : 1)));
  const shape = useMemo(() => (sound && sound !== "none" ? bars(sound, wide, scale.loud) : ""), [sound, wide, scale.loud]);
  const x = seconds ? Math.min(1, now / seconds) * wide : 0;
  const seek = (s: number) => { if (audio.current && seconds) { audio.current.currentTime = Math.min(seconds, Math.max(0, s)); setNow(audio.current.currentTime); } };
  const toggle = () => { const a = audio.current; if (a) void (a.paused ? a.play().catch(() => {}) : a.pause()); };
  const drag = (e: PointerEvent<HTMLDivElement>) => {
    const at = Math.min(seconds, Math.max(0, ((e.clientX - e.currentTarget.getBoundingClientRect().left) / wide) * seconds));
    setOver(at);
    if (!(e.buttons & 1)) return;
    if (e.type === "pointerdown") e.currentTarget.setPointerCapture(e.pointerId);
    seek(at);
  };
  const keys = (e: KeyboardEvent) => {
    const to = { ArrowLeft: now - 0.5, ArrowDown: now - 0.5, ArrowRight: now + 0.5, ArrowUp: now + 0.5, Home: 0, End: seconds }[e.key];
    if (e.key === " ") toggle(); else if (to !== undefined) seek(to); else return;
    e.preventDefault();
  };
  return (
    <div className={`jf-file jf-clip${playing ? " on" : ""}`}>
      <button type="button" className="jf-play" onClick={toggle} aria-label={`${playing ? "Pause" : "Play"} ${name}`}>
        <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden>{playing ? <path d="M2.5 1.5h2.4v9H2.5zM7.1 1.5h2.4v9H7.1z" /> : <path d="M2.8 1.2v9.6L10.6 6z" />}</svg>
      </button>
      <div className="jf-who">{head}</div>
      <div className={`jf-view${sound || bad ? "" : " wait"}`} style={bad ? { background: "none" } : undefined} ref={view}>
        {bad && <p className="jf-wait">The browser cannot play this file as sound; download it to open it.</p>}
        {sound && (
          <div className="jf-sound" style={{ width: wide }} role="slider" tabIndex={0} aria-label={`Position in ${name}`} aria-valuemin={0}
            aria-valuemax={seconds} aria-valuenow={now} aria-valuetext={clock(now)} onPointerDown={drag} onPointerMove={drag}
            onPointerLeave={() => setOver(null)} onKeyDown={keys}>
            <svg width={wide} height={TALL} aria-hidden>
              <defs><clipPath id={clip}><rect width={x} height={TALL} /></clipPath></defs>
              <path d={shape} className="jf-rest" />
              <g className="jf-past" clipPath={`url(#${clip})`} fill={color || "var(--muted)"}>
                {sound === "none" && <rect y={TALL / 2 - 1.5} width={wide} height={3} rx={1.5} />}<path d={shape} /></g>
              {over !== null && <rect x={(over / seconds) * wide} width={1} height={TALL} className="jf-over" />}
              {(playing || now > 0) && <rect x={Math.min(x, wide - 1.5)} width={1.5} height={TALL} className="jf-now" />}
            </svg>
          </div>
        )}
      </div>
      <span className="jf-end"><span className="jf-time">{over !== null ? <b>{clock(over)}</b> : (playing || now > 0) && <b>{clock(now)}</b>}{seconds > 0 && <i>{clock(seconds)}</i>}</span>{tail}</span>
      <audio ref={audio} src={src} preload="auto" onLoadedMetadata={(e) => { if (Number.isFinite(e.currentTarget.duration)) setSeconds(e.currentTarget.duration); }}
        onError={() => setBad(true)} onPause={() => setPlaying(false)} onEnded={() => setNow(0)}
        onPlay={(e) => { setPlaying(true); alone(e); }} />
    </div>
  );
}

const PART_S = 0.01, WINDOW = 5; // loudness is kept per 10 ms; the loudest 50 ms fills the height

/** Fetch a clip and work out how loud it is over time. */
async function listen(src: string, signal: AbortSignal): Promise<Sound> {
  const r = await fetch(src, { signal });
  if (!r.ok) throw new Error(String(r.status));
  const buf = await new OfflineAudioContext(1, 1, 44100).decodeAudioData(await r.arrayBuffer());
  const n = Math.max(1, Math.ceil(buf.duration / PART_S)), size = buf.length / n;
  const loud = new Float32Array(n); // the mean square of each part, over every channel
  for (let c = 0; c < buf.numberOfChannels; c++) {
    const x = buf.getChannelData(c);
    for (let k = 0; k < n; k++) {
      let sum = 0;
      const from = Math.floor(k * size), to = Math.min(x.length, Math.floor((k + 1) * size));
      for (let i = from; i < to; i++) sum += x[i] * x[i];
      loud[k] += sum / Math.max(1, to - from) / buf.numberOfChannels;
    }
  }
  let most = 0;
  for (let k = 0, sum = 0; k < n; k++) {
    sum += loud[k] - (k >= WINDOW ? loud[k - WINDOW] : 0);
    most = Math.max(most, sum / Math.min(WINDOW, n));
  }
  return { loud, most: Math.sqrt(most) };
}

/** The loudness as one path of rounded bars about a middle line. */
function bars(s: Sound, wide: number, most: number): string {
  const n = Math.max(1, Math.floor(wide / 4)), out: string[] = [];
  for (let b = 0; b < n; b++) {
    const from = Math.floor((b / n) * s.loud.length), to = Math.max(from + 1, Math.floor(((b + 1) / n) * s.loud.length));
    let sum = 0;
    for (let k = from; k < to; k++) sum += s.loud[k];
    const h = Math.max(2, Math.min(1, Math.sqrt(sum / (to - from)) / (most || 1)) * TALL);
    out.push(`M${b * 4},${(TALL - h) / 2 + 1}a1,1 0 0 1 2,0v${(h - 2).toFixed(1)}a1,1 0 0 1 -2,0z`);
  }
  return out.join("");
}
