import { KeyboardEvent, ReactNode, useEffect, useLayoutEffect, useRef, useState } from "react";
import { api } from "../api";
import { store, stored, useApp } from "../App";
import { toastError } from "../ui";
import { ModelPicker } from "./ModelPicker";

// The box you type into, slash commands, and a way for any page to fill it (starters, buttons).

export type Command = { name: string; description: string };

export function useCommands() {
  const [cmds, setCmds] = useState<Command[]>([]);
  useEffect(() => {
    api.get<Command[]>("/api/command").then(setCmds).catch(() => {});
  }, []);
  return cmds;
}

export async function send(sid: string, text: string, commands: Command[]) {
  const m = text.match(/^\/(\S+)\s*([\s\S]*)$/);
  if (m && commands.some((c) => c.name === m[1])) {
    await api.post(`/api/session/${sid}/command`, { name: m[1], arguments: m[2] });
  } else {
    await api.post(`/api/session/${sid}/prompt`, { text, interrupt: true });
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
  { label: "Until done", minutes: null },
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

/** The Autoresearch mark: a loop around a dot. */
export function AutoMark({ size = 15, off = false }: { size?: number; off?: boolean }) {
  return (
    <svg className={`ar-mark${off ? " off" : ""}`} width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">
      <path d="M12 4a8 8 0 1 1-7.4 5" fill="none" strokeWidth="2.2" strokeLinecap="round" className="ar-loop" />
      <path d="M2.8 4.6 4.6 9.4 9.3 7.7" fill="none" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" className="ar-loop" />
      <circle cx="12" cy="12" r="2.6" className="ar-dot" />
    </svg>
  );
}

export type AutoState = {
  on: boolean; minutes: number | null; until?: number | null;
  /** the run hit its time limit: the work was stopped and the report written (or being written) */
  cut?: boolean; reporting?: boolean;
};

/** Autoresearch in the chat bar: off, a click turns it on and opens the clock; on, a click opens the clock.
 *  Picking a time or clicking away keeps it on; "Turn off" is in the clock. */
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
      setAt({ left: Math.max(16, Math.min(r.left, window.innerWidth - 376)), bottom: window.innerHeight - r.top + 8 });
    };
    place();
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [open]);
  const left = useLeft(on && minutes ? until : null);
  useEffect(() => { setTyped(minutes ? String(minutes) : ""); }, [minutes, open]);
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
  const ends = minutes ? (until && left !== null ? until : Date.now() / 1000 + minutes * 60) : null;

  let cls = "ar-pill", tail: ReactNode = null, fill: number | null = null, lead: ReactNode = <AutoMark off={!on && !cut} />;
  let label = "Autoresearch";
  if (reporting) {
    cls += " warn"; lead = <span className="ar-spin" aria-hidden="true" />; label = "Wrapping up";
  } else if (cut && !on) {
    cls += " done"; label = "Done"; tail = minutes ? short(minutes) : null;
  } else if (on) {
    cls += " on";
    if (!minutes) tail = "∞";
    else if (left === null) tail = short(minutes);
    else {
      tail = left > 0 ? short(left) : "0m";
      fill = Math.min(100, Math.max(0, 100 * (1 - left / minutes)));
      if (left <= WARN_MINUTES) cls += " warn";
    }
  }
  const title = reporting ? "Time is up: the work is stopped and the report is being written"
    : cut && !on ? "Autoresearch finished: the report is in the chat. Click to start another run."
    : on ? (minutes ? `Autoresearch until ${clock(ends!)}. Click to change the time or turn it off.` : "Autoresearch until the work is done. Click to change.")
    : "Autoresearch: it works on its own for as long as you say";
  return (
    <div className="ar" ref={box}>
      <button type="button" ref={btn} className={cls} aria-haspopup="dialog" aria-expanded={open} aria-pressed={on}
        onClick={click} title={title}>
        {lead}<span>{label}</span>
        {tail && <><span className="ar-sep">·</span><span className="ar-t">{tail}</span></>}
        {fill !== null && <span className="ar-fill" style={{ width: `${fill}%` }} />}
      </button>
      {open && on && (
        <div className="ar-pop" role="dialog" aria-label="Autoresearch time"
          style={at ? { left: at.left, bottom: at.bottom } : { visibility: "hidden" }}>
          <div className="ar-head">
            <AutoMark size={22} />
            <div><b>Autoresearch</b><span>Set the clock. It cooks.</span></div>
          </div>
          <div className="ar-seg">
            {PRESETS.map((p) => (
              <button key={p.label} type="button" className={`ar-chip${minutes === p.minutes ? " on" : ""}`}
                onMouseDown={(e) => e.preventDefault()} onClick={() => pick(p.minutes)}>{p.label}</button>
            ))}
            <label className="ar-min">
              <input type="number" min={1} step={1} inputMode="numeric" value={typed} placeholder="–"
                aria-label="Minutes" onChange={(e) => setTyped(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); commit(); setOpen(false); } }} onBlur={commit} />
              min
            </label>
          </div>
          <div className="ar-foot">
            <span>{ends ? `ends ${clock(ends)} · then lights out + a report` : "runs till it's done · then a report"}</span>
            <button type="button" className="ar-off" onClick={() => { setOn(false); setOpen(false); }}>Turn off</button>
          </div>
        </div>
      )}
    </div>
  );
}

/** The running clock above the chat bar: how much of the run is left, and when it ends. */
export function AutoStrip({ minutes, until, reporting }: { minutes: number; until: number; reporting?: boolean }) {
  const left = useLeft(until) ?? 0;
  const done = Math.min(100, Math.max(0, 100 * (1 - left / minutes)));
  return (
    <div className={`ar-strip${reporting || left <= 0 ? " up" : left <= WARN_MINUTES ? " warn" : ""}`} role="status">
      <AutoMark size={16} />
      <span className="ar-strip-name">Autoresearch</span>
      <span className="ar-track"><span style={{ width: `${done}%` }} /></span>
      <b>{reporting || left <= 0 ? "time's up · wrapping up" : `${short(left)} left`}</b>
      <span className="ar-strip-end">ends {clock(until)}</span>
    </div>
  );
}

// ------------------------------------------------------------------ composer

export function Composer({ onSend, model, setModel, redirect, waiting, onStop, placeholder, commands, autonomous,
  setAutonomous, autoMinutes, autoUntil, setAutoMinutes, auto }: {
  onSend: (t: string) => Promise<void> | void; model: string; setModel: (m: string) => void;
  /** Autonomous mode for this chat (or the next one): shown as a switch when `setAutonomous` is given. */
  autonomous?: boolean; setAutonomous?: (on: boolean) => void;
  /** How long autonomous mode works (minutes; null: until done), and when a running one ends (epoch seconds). */
  autoMinutes?: number | null; autoUntil?: number | null; setAutoMinutes?: (m: number | null) => void;
  /** The chat's whole Autoresearch state, when it has one (running, cut off, writing its report). */
  auto?: AutoState;
  /** The turn is running and a send will interrupt it. An open question is `waiting` instead: the text answers it. */
  redirect?: boolean; waiting?: boolean; onStop?: () => void;
  placeholder?: string; commands: Command[];
}) {
  const { models, defaultModel } = useApp();
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const [pick, setPick] = useState(0);
  // a starter offered over the person's own draft, waiting on "Insert starter" or "Keep draft"
  const [offer, setOffer] = useState<string | null>(null);
  const ta = useRef<HTMLTextAreaElement>(null);
  const draft = useRef(text);
  draft.current = text;
  const filled = useRef<string | null>(null); // the starter last put in, while the draft still equals it

  useLayoutEffect(() => {
    const el = ta.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(220, el.scrollHeight) + "px";
  }, [text]);

  const focusEnd = () => requestAnimationFrame(() => {
    const el = ta.current;
    if (!el) return;
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length);
  });

  /** `own`: the text is the draft in the box (cleared once sent); a button's text leaves the draft alone. */
  const submitText = async (raw: string, own = true) => {
    const t = raw.trim();
    if (!t || sending) return;
    setSending(true);
    try {
      await onSend(t);
      if (own) { setText(""); filled.current = null; setOffer(null); }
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
        setText(t);
        filled.current = t;
        setOffer(null);
      } else if (cur.trim() !== t.trim()) setOffer(t);
      focusEnd();
    };
    return () => { fillTarget = null; };
  }, []);

  const slash = text.startsWith("/") && !text.includes(" ") ? commands.filter((c) => c.name.startsWith(text.slice(1))) : [];

  const insertOffer = () => {
    if (offer === null) return;
    setText((cur) => `${cur.replace(/\s+$/, "")}\n\n${offer}`);
    filled.current = null;
    setOffer(null);
    focusEnd();
  };
  const keepDraft = () => { setOffer(null); ta.current?.focus(); };

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (offer !== null && e.key === "Escape") { e.preventDefault(); keepDraft(); return; }
    if (slash.length) {
      if (e.key === "ArrowDown") { setPick((p) => (p + 1) % slash.length); e.preventDefault(); return; }
      if (e.key === "ArrowUp") { setPick((p) => (p - 1 + slash.length) % slash.length); e.preventDefault(); return; }
      if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey)) {
        setText(`/${slash[Math.min(pick, slash.length - 1)].name} `);
        e.preventDefault();
        return;
      }
    }
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submitText(text);
    }
  };

  return (
    <div className="composer-wrap">
      {slash.length > 0 && (
        <div className="slash">
          {slash.map((c, i) => (
            <div key={c.name} onMouseDown={(e) => { e.preventDefault(); setText(`/${c.name} `); ta.current?.focus(); }}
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
      <div className="composer">
        <span className="prompt-mark">&gt;</span>
        <textarea id="composer" ref={ta} value={text} rows={1} placeholder={placeholder}
          onChange={(e) => { setText(e.target.value); setPick(0); }} onKeyDown={onKey} />
        <div className="composer-bar">
          <ModelPicker variant="quiet" value={model} onChange={setModel} models={models} fallback={defaultModel} title="The model the agent runs on" />
          {setAutonomous && setAutoMinutes && <AutoPill state={auto ?? { on: !!autonomous, minutes: autoMinutes ?? null, until: autoUntil }}
            setOn={setAutonomous} setMinutes={setAutoMinutes} />}
          <span className="grow" />
          <div className="send-actions">
          {onStop && <button type="button" className="btn sm ghost" onClick={onStop} title="Stop the current turn">Stop</button>}
          <button type="button" className="btn primary sm" onClick={() => submitText(text)} disabled={!text.trim() || sending}
            title={redirect ? "Stop the current turn and send this instead" : waiting ? "Send your answer" : "Send"}>
            {sending ? <span className="spinner" /> : null} {redirect ? "Send & redirect" : "Send"}
          </button>
          </div>
        </div>
      </div>
    </div>
  );
}
