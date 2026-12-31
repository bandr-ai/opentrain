import { ReactNode, useEffect, useLayoutEffect, useRef, useState } from "react";
import { api, Api, apiAt, withDir } from "../api";
import { store, stored, useApp } from "../App";
import { toastError } from "../ui";
import { Cite, setCiteTarget, withCites } from "./Cite";
import { EditorHandle, MdEditor } from "./Editor";
import { concreteModel, ModelPicker, useFavourites } from "./ModelPicker";

// The box you type into, slash commands, and a way for any page to fill it (starters, buttons).

export type Command = { name: string; description: string };

export function useCommands() {
  const [cmds, setCmds] = useState<Command[]>([]);
  useEffect(() => {
    api.get<Command[]>("/api/command").then(setCmds).catch(() => {});
  }, []);
  return cmds;
}

/** A file attached to a message: its path on the server and the person's own name for it. */
export type SentFile = { path: string; name: string };

/** `force`: stop the command the agent is running first. Otherwise the command goes on and the agent hears the
 *  message at once; a reply it is only writing is replaced. */
export async function send(sid: string, text: string, commands: Command[], files: SentFile[] = [], force = false,
  api: Api = apiAt()) {
  const interrupt = force ? "force" : true;
  const m = text.match(/^\/(\S+)\s*([\s\S]*)$/);
  if (files.length) {
    await api.post(`/api/session/${sid}/prompt`, { text, files, interrupt });
  } else if (m && commands.some((c) => c.name === m[1])) {
    await api.post(`/api/session/${sid}/command`, { name: m[1], arguments: m[2], ...(force ? { interrupt } : {}) });
  } else {
    await api.post(`/api/session/${sid}/prompt`, { text, interrupt });
  }
}

// ------------------------------------------------------------------ composer fill (starters, buttons)

type Fill = (text: string, submit?: boolean) => void;
let fillTarget: Fill | null = null;
/** Put text in the agent's composer (and optionally send it). A starter never overwrites what the person typed:
 *  it replaces an empty draft or the starter put there before (untouched); over their own words it asks first,
 *  offering to add it below the draft or keep the draft as it is. Sending one never clears their draft. */
export function fillComposer(text: string, submit = false) {
  fillTarget?.(text, submit);
}

// ------------------------------------------------------------------ attached files (pasted, dropped, picked)

export const IMAGE_TYPES = ["image/png", "image/jpeg", "image/gif", "image/webp"];
const MAX_IMAGE = 5 * 1024 * 1024; // the largest image the model APIs take
const MAX_FILE = 30 * 1024 * 1024; // any other file: the most one upload carries
export const isImage = (f: File) => IMAGE_TYPES.includes(f.type);

/** A file's size the way a person reads it. */
export function fileSize(n: number) {
  return n < 1024 ? `${n} B` : n < 1024 * 1024 ? `${Math.round(n / 1024)} KB` : `${(n / 1024 / 1024).toFixed(1)} MB`;
}

let attachTarget: ((files: File[]) => void) | null = null;
/** Attach files to the chat box on screen (a drop anywhere on the page lands here). False when there is none. */
export function attachToComposer(files: File[]): boolean {
  if (!attachTarget) return false;
  attachTarget(files);
  return true;
}

type Attached = { key: string; name: string; size: number; preview?: string; path?: string; error?: string };

const asBase64 = (f: File) => new Promise<string>((resolve, reject) => {
  const r = new FileReader();
  r.onload = () => resolve(String(r.result).replace(/^data:[^,]*,/, ""));
  r.onerror = () => reject(r.error || new Error(`could not read ${f.name || "the file"}`));
  r.readAsDataURL(f);
});

/** A page with its corner folded: an attached file that is not an image. */
export function FileGlyph() {
  return (
    <svg className="file-glyph" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" /><path d="M14 3v5h5" />
    </svg>
  );
}

/** An attached file's address on the server, for showing (an image) or downloading it. */
export function attachmentUrl(path: string) {
  return withDir(`/api/attachment?path=${encodeURIComponent(path)}`);
}

// ------------------------------------------------------------------ autonomous mode

const AUTO_KEY = "opentrain.autonomous";

/** Whether a new chat starts in autonomous mode: the last choice made on a new chat, remembered. */
export function useAutonomousDefault(): [boolean, (on: boolean) => void] {
  const [on, setOn] = useState(() => stored(AUTO_KEY) === "1");
  return [on, (v: boolean) => { setOn(v); store(AUTO_KEY, v ? "1" : null); }];
}

const MINUTES_KEY = "opentrain.autonomous.minutes";
const DEFAULT_MINUTES = 240;

/** How long a new Autoresearch run works (minutes; null: until done): the last choice, remembered (4h at first). */
export function useAutoMinutesDefault(): [number | null, (m: number | null) => void] {
  const [m, setM] = useState<number | null>(() => {
    const raw = stored(MINUTES_KEY);
    if (raw === null || raw === undefined || raw === "") return DEFAULT_MINUTES;
    const v = Number(raw);
    return v > 0 ? v : null;
  });
  return [m, (v: number | null) => { setM(v); store(MINUTES_KEY, String(v || 0)); }];
}

const PRESETS: { label: string; minutes: number | null }[] = [
  { label: "1h", minutes: 60 }, { label: "4h", minutes: 240 }, { label: "24h", minutes: 1440 },
  { label: "∞", minutes: null },
];
const WARN_MINUTES = 10;

export function short(minutes: number): string {
  if (minutes >= 60) {
    const h = Math.floor(minutes / 60), m = Math.floor(minutes % 60);
    return m ? `${h}h ${m}m` : `${h}h`;
  }
  return `${Math.max(0, Math.ceil(minutes))}m`;
}

const clock = (epochS: number) => new Date(epochS * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });

/** Minutes left on a running timed run (0 once up), refreshed every 15 seconds; null when not timed or not started. */
export function useLeft(until?: number | null): number | null {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!until) return;
    setNow(Date.now() / 1000);
    const t = window.setInterval(() => setNow(Date.now() / 1000), 15_000);
    return () => window.clearInterval(t);
  }, [until]);
  return until ? Math.max(0, (until - now) / 60) : null;
}

// The Autoresearch mark: a pixel flask, drawn 2px a pixel like the app's other glyphs. #: the glass (the text colour),
// L: the brew (the accent), B: bubbles, which rise while a run is going.
const FLASK = [
  ".######.",
  "..#..#..",
  "..#.B#..",
  ".#....#.",
  "#..B...#",
  "#LLLLLL#",
  "#LLLBLL#",
  ".######.",
];
const INK: Record<string, string> = { "#": "currentColor", L: "var(--accent)", B: "var(--info)" };
const RISE: Record<string, string> = { "2,4": "ar-up ar-d2", "4,3": "ar-up", "6,4": "ar-up ar-d2" };

/** The Autoresearch mark. `off`: one colour, the pill's own. `live`: a run is going, so its bubbles rise. */
export function AutoMark({ size = 16, off = false, live = false }: { size?: number; off?: boolean; live?: boolean }) {
  const cells: ReactNode[] = [];
  FLASK.forEach((row, y) => [...row].forEach((ch, x) => {
    if (ch === ".") return;
    cells.push(<rect key={`${x}.${y}`} x={x} y={y} width={1.04} height={1.04} fill={off ? "currentColor" : INK[ch]}
      className={live ? RISE[`${y},${x}`] : undefined} />);
  }));
  return (
    <svg className={`ar-mark${live ? " live" : ""}`} width={size} height={size} viewBox="0 0 8 8"
      shapeRendering="crispEdges" aria-hidden="true">{cells}</svg>
  );
}

export type AutoState = {
  on: boolean; minutes: number | null; until?: number | null;
  /** the run hit its time limit: the work was stopped and the report written (or being written) */
  cut?: boolean; reporting?: boolean;
};

/** Autoresearch in the chat bar: off, a click turns it on and opens its clock; on, a click opens the clock.
 *  Picking a time or clicking away keeps it on; the switch in the clock turns it off. */
function AutoPill({ state, setOn, setMinutes }: {
  state: AutoState; setOn: (on: boolean) => void; setMinutes: (m: number | null) => void;
}) {
  const { on, minutes, until, cut, reporting } = state;
  const [open, setOpen] = useState(false);
  const [typed, setTyped] = useState(minutes ? String(minutes) : "");
  const box = useRef<HTMLDivElement>(null);
  const btn = useRef<HTMLButtonElement>(null);
  // fixed to the window, above the pill: the chat bar clips what overflows it
  const [at, setAt] = useState<{ left: number; bottom: number } | null>(null);
  useLayoutEffect(() => {
    if (!open || !btn.current) return;
    const place = () => {
      const r = btn.current!.getBoundingClientRect();
      setAt({ left: Math.max(16, Math.min(r.left, window.innerWidth - 336)), bottom: window.innerHeight - r.top + 8 });
    };
    place();
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [open]);
  const left = useLeft(on && minutes ? until : null);
  const running = on && !!minutes && left !== null;
  useEffect(() => { setTyped(minutes && !PRESETS.some((p) => p.minutes === minutes) ? String(minutes) : ""); }, [minutes, open]);
  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: globalThis.KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("mousedown", away); document.removeEventListener("keydown", esc); };
  }, [open]);
  const click = () => {
    if (!on) setOn(true);
    setOpen(!open || !on);
  };
  const pick = (m: number | null) => { if (m !== minutes) setMinutes(m); setOpen(false); };
  const commit = () => {
    const m = Math.round(Number(typed));
    if (m > 0 && m !== minutes) setMinutes(m);
  };
  const ends = minutes ? (running ? until! : Date.now() / 1000 + minutes * 60) : null;
  const done = running ? Math.min(100, Math.max(0, 100 * (1 - left! / minutes!))) : null; // the pill's progress line

  let cls = "ar-pill", time: string | null = null;
  let lead: ReactNode = <AutoMark off={!on && !cut} live={running && left! > 0} />;
  let label = "Autoresearch";
  if (reporting) {
    cls += " warn"; lead = <span className="ar-spin" aria-hidden="true" />; label = "Wrapping up";
  } else if (cut && !on) {
    cls += " done"; label = "Done";
  } else if (on) {
    cls += " on";
    time = !minutes ? "∞" : running ? short(left!) : short(minutes);
    if (running && left! <= WARN_MINUTES) cls += " warn";
  }
  const title = reporting ? "The run is over: the work is stopped and the report is being written"
    : cut && !on ? "Autoresearch finished: the report is in the chat. Click to start another run."
    : on ? (ends ? (running ? `Autoresearch until ${clock(ends)}.` : `Autoresearch for ${short(minutes!)} from the next message.`) + ` Click to change the time or turn it off.` : "Autoresearch until the work is done. Click to change.")
    : "Autoresearch: it works on its own for as long as you say";
  return (
    <div className="ar" ref={box}>
      <button type="button" ref={btn} className={cls} aria-haspopup="dialog" aria-expanded={open} aria-pressed={on}
        onClick={click} title={title}>
        {lead}<span>{label}</span>
        {time && <span className="ar-t">{time}</span>}
        {done !== null && <span className="ar-fill" style={{ width: `${done}%` }} />}
      </button>
      {open && on && (
        <div className="ar-pop" role="dialog" aria-label="Autoresearch"
          style={at ? { left: at.left, bottom: at.bottom } : { visibility: "hidden" }}>
          <div className="ar-head">
            <AutoMark live={running && left! > 0} />
            <b>Autoresearch</b>
            <button type="button" role="switch" aria-checked="true" className="ar-switch" title="Turn Autoresearch off"
              onClick={() => { setOn(false); setOpen(false); }}><span /></button>
          </div>
          <div className="ar-seg" role="radiogroup" aria-label="How long">
            {PRESETS.map((p) => (
              <button key={p.label} type="button" role="radio" aria-checked={minutes === p.minutes}
                className={`ar-chip${minutes === p.minutes ? " on" : ""}`} title={p.minutes ? undefined : "Until the work is done"}
                onMouseDown={(e) => e.preventDefault()} onClick={() => pick(p.minutes)}>{p.label}</button>
            ))}
            <label className={`ar-min${typed ? " on" : ""}`}>
              <input type="number" min={1} step={1} inputMode="numeric" value={typed} placeholder="Custom"
                aria-label="Minutes" onChange={(e) => setTyped(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); commit(); setOpen(false); } }} onBlur={commit} />
              {typed && <span>min</span>}
            </label>
          </div>
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ composer

export function Composer({ onSend, model, setModel, effort, setEffort, redirect, waiting, onStop, placeholder, commands, autonomous,
  setAutonomous, autoMinutes, autoUntil, setAutoMinutes, auto, helpers, setHelpers }: {
  onSend: (t: string, files: SentFile[], force?: boolean) => Promise<void> | void; model: string; setModel: (m: string) => void;
  effort?: string; setEffort?: (e: string) => void;
  /** Autonomous mode for this chat (or the next one): shown as a switch when `setAutonomous` is given. */
  autonomous?: boolean; setAutonomous?: (on: boolean) => void;
  /** How long autonomous mode works (minutes; null: until done), and when a running one ends (epoch seconds). */
  autoMinutes?: number | null; autoUntil?: number | null; setAutoMinutes?: (m: number | null) => void;
  /** The chat's whole Autoresearch state, when it has one (running, cut off, writing its report). */
  auto?: AutoState;
  /** The model this chat's new subagents run on, once one was asked for ("" goes back to the chat's own). */
  helpers?: { model: string; effort: string }; setHelpers?: (model: string, effort: string) => void;
  /** The turn is running: a message can also stop what it runs. An open question is `waiting` instead: the text answers it. */
  redirect?: boolean; waiting?: boolean; onStop?: () => void;
  placeholder?: string; commands: Command[];
}) {
  const { models, defaultModel } = useApp();
  const [favs] = useFavourites();
  // the chat runs on a named model, never on "default": an empty or default choice becomes one, and that is what is sent
  useEffect(() => {
    if (!models.length) return;
    const named = concreteModel(model || defaultModel, models, favs);
    if (named && named !== model) setModel(named);
  }, [model, defaultModel, models, favs, setModel]);
  // the box's text as Markdown ([quote N] where a citation sits) and how many citations it holds
  const [text, setTextState] = useState("");
  const [ncites, setNcites] = useState(0);
  const ed = useRef<EditorHandle>(null);
  /** Put text in the box; gives back how the box reads it back (what later drafts are compared with). */
  const setText = (t: string) => {
    const now = ed.current ? ed.current.set(t) : t;
    setTextState(now);
    return now;
  };
  const [sending, setSending] = useState(false);
  const [pick, setPick] = useState(0);
  // a starter offered over the person's own draft, waiting on "Insert starter" or "Keep draft"
  const [offer, setOffer] = useState<string | null>(null);
  const [attached, setAttached] = useState<Attached[]>([]);
  const picker = useRef<HTMLInputElement>(null);
  const uploading = attached.some((i) => !i.path && !i.error);
  const ready: SentFile[] = attached.filter((i) => i.path).map((i) => ({ path: i.path!, name: i.name }));
  const addFiles = (files: File[]) => {
    for (const f of files) {
      const key = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      const pic = isImage(f);
      const name = f.name || (pic ? "pasted image" : "pasted file");
      if (!f.size) { toastError(new Error(`${name} is empty`)); continue; }
      if (pic && f.size > MAX_IMAGE) { toastError(new Error(`${name} is larger than 5 MB, the most an image can be`)); continue; }
      if (f.size > MAX_FILE) { toastError(new Error(`${name} is larger than 30 MB: put it in the project folder and name its path instead`)); continue; }
      setAttached((cur) => [...cur, { key, name, size: f.size, preview: pic ? URL.createObjectURL(f) : undefined }]);
      const here = apiAt();
      asBase64(f)
        .then((data) => here.post<{ path: string }>("/api/attachment", { data, name }))
        .then((r) => setAttached((cur) => cur.map((i) => i.key === key ? { ...i, path: r.path } : i)))
        .catch((e) => setAttached((cur) => cur.map((i) => i.key === key ? { ...i, error: e instanceof Error ? e.message : String(e) } : i)));
    }
  };
  const removeFile = (key: string) => setAttached((cur) => {
    const gone = cur.find((i) => i.key === key);
    if (gone?.preview) URL.revokeObjectURL(gone.preview);
    return cur.filter((i) => i.key !== key);
  });
  const addRef = useRef(addFiles);
  addRef.current = addFiles;
  useEffect(() => {
    attachTarget = (files) => { addRef.current(files); ed.current?.focusEnd(); };
    return () => { attachTarget = null; };
  }, []);
  const draft = useRef(text);
  draft.current = text;
  const filled = useRef<string | null>(null); // the starter last put in, while the draft still equals it

  const focusEnd = () => requestAnimationFrame(() => ed.current?.focusEnd());

  /** `own`: the draft in the box goes (cleared once sent), with its citations; a button's text leaves it alone.
   *  `force`: stop the running command first. */
  const submitText = async (raw: string, own = true, force = false) => {
    const box = own && ed.current ? ed.current.value() : { md: raw, cites: [] as Cite[] };
    const t = box.md.trim();
    const files = own ? ready : [];
    if ((!t && !files.length && !box.cites.length) || sending || (own && uploading)) return;
    setSending(true);
    try {
      await onSend(withCites(t, box.cites), files, force);
      if (own) {
        setText(""); filled.current = null; setOffer(null);
        attached.forEach((i) => { if (i.preview) URL.revokeObjectURL(i.preview); });
        setAttached([]);
      }
    } catch (e) {
      toastError(e);
    } finally {
      setSending(false);
    }
  };

  const latest = useRef(submitText);
  latest.current = submitText;
  useEffect(() => {
    fillTarget = (t, submit) => {
      if (submit) { latest.current(t, false); return; }
      const cur = draft.current;
      if (!cur.trim() || cur === filled.current) {
        filled.current = setText(t);
        setOffer(null);
      } else if (cur.trim() !== t.trim()) setOffer(t);
      focusEnd();
    };
    return () => { fillTarget = null; };
  }, []);
  // a citation from the conversation lands at the cursor; "Send" in its comment box sends the message with it
  useEffect(() => {
    setCiteTarget((c, now) => {
      ed.current?.cite(c);
      if (now) latest.current("", true);
    });
    return () => setCiteTarget(null);
  }, []);

  const slash = text.startsWith("/") && !text.includes(" ") ? commands.filter((c) => c.name.startsWith(text.slice(1))) : [];

  const insertOffer = () => {
    if (offer === null) return;
    setTextState(ed.current ? ed.current.append(offer) : `${text.replace(/\s+$/, "")}\n\n${offer}`);
    filled.current = null;
    setOffer(null);
    focusEnd();
  };
  const empty = !text.trim() && !ready.length && !ncites;
  const keepDraft = () => { setOffer(null); ed.current?.focusEnd(); };

  /** A key in the box, before the box itself: true when it was taken here (the box then does nothing with it). */
  const onKey = (e: KeyboardEvent): boolean => {
    if (offer !== null && e.key === "Escape") { keepDraft(); return true; }
    if (slash.length) {
      if (e.key === "ArrowDown") { setPick((p) => (p + 1) % slash.length); return true; }
      if (e.key === "ArrowUp") { setPick((p) => (p - 1 + slash.length) % slash.length); return true; }
      if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey)) {
        setText(`/${slash[Math.min(pick, slash.length - 1)].name} `);
        return true;
      }
    }
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      submitText(text, true, !!redirect && (e.metaKey || e.ctrlKey));
      return true;
    }
    return false;
  };

  return (
    <div className="composer-wrap">
      {slash.length > 0 && (
        <div className="slash">
          {slash.map((c, i) => (
            <div key={c.name} onMouseDown={(e) => { e.preventDefault(); setText(`/${c.name} `); ed.current?.focusEnd(); }}
              className={i === pick ? "on" : ""}>
              <span className="mono">/{c.name}</span> <span className="muted small">{c.description}</span>
            </div>
          ))}
        </div>
      )}
      {offer !== null && (
        <div className="composer-offer small" role="group" aria-label="Starter over your draft"
          onKeyDown={(e) => { if (e.key === "Escape") { e.preventDefault(); keepDraft(); } }}>
          <span className="composer-offer-t">You have a draft. Add the starter below it, or keep your draft as it is?</span>
          <span className="composer-offer-a">
            <button type="button" className="btn sm ghost" onClick={keepDraft}>Keep draft</button>
            <button type="button" className="btn sm" onClick={insertOffer} title={offer}>Insert starter</button>
          </span>
        </div>
      )}
      {/* a file dropped anywhere on the page lands here (the page's DropZone hands it over) */}
      <div className="composer">
        <span className="prompt-mark">&gt;</span>
        {attached.length > 0 && (
          <div className="composer-images" aria-label="Attached files">
            {attached.map((i) => i.preview ? (
              <figure key={i.key} className={i.error ? "bad" : i.path ? "" : "loading"} title={i.error || i.name}>
                <a href={i.preview} target="_blank" rel="noreferrer" title={`Open ${i.name}`}><img src={i.preview} alt={i.name} /></a>
                {!i.path && !i.error && <span className="spinner" aria-label="Uploading" />}
                <button type="button" aria-label={`Remove ${i.name}`} onClick={() => removeFile(i.key)}>×</button>
              </figure>
            ) : (
              <div key={i.key} className={`composer-file${i.error ? " bad" : i.path ? "" : " loading"}`} title={i.error || i.name}>
                <FileGlyph />
                <span className="composer-file-t"><span className="composer-file-n">{i.name}</span>
                  <span className="muted small">{i.error ? "Not attached" : fileSize(i.size)}</span></span>
                {!i.path && !i.error && <span className="spinner" aria-label="Uploading" />}
                <button type="button" aria-label={`Remove ${i.name}`} onClick={() => removeFile(i.key)}>×</button>
              </div>
            ))}
          </div>
        )}
        <MdEditor ref={ed} id="composer" placeholder={placeholder} onKey={onKey} onFiles={(f) => addRef.current(f)}
          onChange={(md, n) => { setTextState(md); setNcites(n); setPick(0); }} />
        {helpers && (helpers.model || helpers.effort) && setHelpers && (
          <div className="helpers-on">
            <span>Subagents run on</span>
            <ModelPicker variant="quiet" named value={helpers.model} fallback={model} models={models} title="The model new subagents of this chat run on"
              onChange={(ref) => setHelpers(ref, helpers.effort)} effort={helpers.effort} onEffort={(e) => setHelpers(helpers.model, e)} />
            <button type="button" aria-label="Stop choosing a model for subagents" title="Stop choosing: subagents run on this chat's model again"
              onClick={() => setHelpers("", "")}>×</button>
          </div>
        )}
        <div className="composer-bar">
          <button type="button" className="composer-attach" aria-label="Attach files" title="Attach files: images, logs, traces, data (or paste or drop them)"
            onClick={() => picker.current?.click()}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="m21.4 11.1-9.2 9.2a6 6 0 0 1-8.5-8.5l9.2-9.2a4 4 0 0 1 5.7 5.7l-9.2 9.2a2 2 0 0 1-2.8-2.8l8.5-8.5" />
            </svg>
          </button>
          <input ref={picker} type="file" multiple hidden
            onChange={(e) => { addFiles([...(e.target.files || [])]); e.target.value = ""; }} />
          {setAutonomous && setAutoMinutes && <AutoPill state={auto ?? { on: !!autonomous, minutes: autoMinutes ?? null, until: autoUntil }}
            setOn={setAutonomous} setMinutes={setAutoMinutes} />}
          <span className="grow" />
          <div className="send-actions">
          <ModelPicker variant="quiet" named value={model} onChange={setModel} models={models} fallback={defaultModel} title="The model the agent runs on"
            effort={effort} onEffort={setEffort} />
          {onStop && <button type="button" className="btn sm ghost" onClick={onStop} title="Stop the agent">Stop</button>}
          {redirect && !empty && <button type="button" className="btn sm ghost" onClick={() => submitText(text, true, true)} disabled={sending || uploading}
            title="Stop the running command, then send this (⌘ or Ctrl + Enter)">Stop &amp; send</button>}
          <button type="button" className="btn primary sm" onClick={() => submitText(text)} disabled={empty || sending || uploading}
            title={redirect ? "Send now; a running command goes on" : waiting ? "Send your answer" : "Send"}>
            {sending ? <span className="spinner" /> : null} Send
          </button>
          </div>
        </div>
      </div>
    </div>
  );
}
