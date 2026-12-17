import { KeyboardEvent, useEffect, useLayoutEffect, useRef, useState } from "react";
import { api } from "../api";
import { store, stored, useApp } from "../App";
import { toastError } from "../ui";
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

const AUTO_ON = "Autonomous: OpenTrain approves its own plan and steps, takes its recommended answers, and runs the "
  + "work to the end without stopping for you. Spend is shown on the chat; tell it a limit and it keeps to it. Click to have it ask you again.";
const AUTO_OFF = "Turn on autonomous mode: OpenTrain approves its own plan and steps, makes the calls itself, and "
  + "runs the work to the end.";

function AutonomousSwitch({ on, set }: { on: boolean; set: (on: boolean) => void }) {
  return (
    <button type="button" role="switch" aria-checked={on} className={`auto-switch${on ? " on" : ""}`}
      onClick={() => set(!on)} title={on ? AUTO_ON : AUTO_OFF}>
      <span className="auto-track"><span className="auto-knob" /></span>
      Autonomous
    </button>
  );
}

// ------------------------------------------------------------------ composer

export function Composer({ onSend, model, setModel, redirect, waiting, onStop, placeholder, commands, autonomous,
  setAutonomous }: {
  onSend: (t: string) => Promise<void> | void; model: string; setModel: (m: string) => void;
  /** Autonomous mode for this chat (or the next one): shown as a switch when `setAutonomous` is given. */
  autonomous?: boolean; setAutonomous?: (on: boolean) => void;
  /** The turn is running and a send will interrupt it. An open question is `waiting` instead: the text answers it. */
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
  }, [model, defaultModel, models, favs]);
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
          {setAutonomous && <AutonomousSwitch on={!!autonomous} set={setAutonomous} />}
          <span className="grow" />
          <div className="send-actions">
          <ModelPicker variant="quiet" named value={model} onChange={setModel} models={models} fallback={defaultModel} title="The model the agent runs on" />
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
