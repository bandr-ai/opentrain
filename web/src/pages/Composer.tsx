import { KeyboardEvent, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useApp } from "../App";
import { toastError } from "../ui";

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
/** Put text in the agent's composer (and optionally send it). */
export function fillComposer(text: string, submit = false) {
  fillTarget?.(text, submit);
}

// ------------------------------------------------------------------ composer

export function Composer({ onSend, model, setModel, redirect, waiting, onStop, placeholder, commands }: {
  onSend: (t: string) => Promise<void> | void; model: string; setModel: (m: string) => void;
  /** The turn is running and a send will interrupt it. An open question is `waiting` instead: the text answers it. */
  redirect?: boolean; waiting?: boolean; onStop?: () => void;
  placeholder?: string; commands: Command[];
}) {
  const { models, defaultModel } = useApp();
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const [pick, setPick] = useState(0);
  const ta = useRef<HTMLTextAreaElement>(null);

  useLayoutEffect(() => {
    const el = ta.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(220, el.scrollHeight) + "px";
  }, [text]);

  const submitText = async (raw: string) => {
    const t = raw.trim();
    if (!t || sending) return;
    setSending(true);
    try {
      await onSend(t);
      setText("");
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
      if (submit) latest.current(t);
      else {
        setText(t);
        requestAnimationFrame(() => {
          ta.current?.focus();
          ta.current?.setSelectionRange(t.length, t.length);
        });
      }
    };
    return () => { fillTarget = null; };
  }, []);

  const slash = text.startsWith("/") && !text.includes(" ") ? commands.filter((c) => c.name.startsWith(text.slice(1))) : [];

  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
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

  const groups = useMemo(() => {
    const g: Record<string, typeof models> = {};
    for (const m of models) if (m.connected || m.ref === model) (g[m.provider_name] ||= []).push(m);
    return g;
  }, [models, model]);

  return (
    <div style={{ position: "relative" }}>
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
      <div className="composer">
        <span className="prompt-mark">&gt;</span>
        <textarea id="composer" ref={ta} value={text} rows={1} placeholder={placeholder}
          onChange={(e) => { setText(e.target.value); setPick(0); }} onKeyDown={onKey} />
        <div className="composer-bar">
          <select className="select" value={model} onChange={(e) => setModel(e.target.value)} title="The model the agent runs on">
            <option value="">{defaultModel ? `${defaultModel}` : "default model"}</option>
            {Object.entries(groups).map(([g, ms]) => (
              <optgroup key={g} label={g}>
                {ms.map((m) => <option key={m.ref} value={m.ref}>{m.name}</option>)}
              </optgroup>
            ))}
          </select>
          <span className="grow" />
          {onStop && <button type="button" className="btn sm ghost" onClick={onStop} title="Stop the current turn">Stop</button>}
          <button type="button" className="btn primary sm" onClick={() => submitText(text)} disabled={!text.trim() || sending}
            title={redirect ? "Stop the current turn and send this instead" : waiting ? "Send your answer" : "Send"}>
            {sending ? <span className="spinner" /> : null} {redirect ? "Send & redirect" : "Send"}
          </button>
        </div>
      </div>
    </div>
  );
}
