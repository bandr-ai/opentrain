import { useEffect, useRef, useState } from "react";
import { api, type ModelCard, type Session } from "../api";
import { go, useApp } from "../App";
import { Composer, fillComposer, send, useCommands } from "./Composer";

// The chat bar, pinned to the bottom of the Models, Tasks and Recipes pages. A chat started here can be about
// one model: the chat remembers it (in its metadata), so the model's page lists it. On home it says instead what
// kind of agent is being trained (coding, deep research): the training agent reads that and picks the tasks, data
// recipes and grader that suit it.

/** The kinds of agent home offers. The ids match the server's guidance (``core/context.py``, AGENT_KINDS). */
export const AGENT_KINDS = [
  { id: "coding", name: "Coding agent" },
  { id: "research", name: "Deep Research agent" },
];

const KIND_KEY = "opentrain.agent-kind";

function savedKind(): string {
  try { return localStorage.getItem(KIND_KEY) || ""; } catch { return ""; }
}

export function Dock({ models, about, setAbout, kinds, suggestions, placeholder }: {
  models: ModelCard[]; about: string; setAbout?: (id: string) => void; kinds?: boolean;
  suggestions?: string[]; placeholder?: string;
}) {
  const { reloadSessions } = useApp();
  const commands = useCommands();
  const [model, setModel] = useState("");
  const [kind, setKindState] = useState(() => (kinds ? savedKind() : ""));
  const setKind = (k: string) => {
    setKindState(k);
    try { localStorage.setItem(KIND_KEY, k); } catch { /* a convenience only */ }
  };

  const start = async (text: string) => {
    const metadata = { ...(about ? { about } : {}), ...(kinds && kind ? { kind } : {}) };
    const s = await api.post<Session>("/api/session", {
      ...(model ? { model } : {}), ...(Object.keys(metadata).length ? { metadata } : {}),
    });
    await send(s.id, text, commands);
    reloadSessions();
    go("c", s.id);
  };

  // only real models: sealed tasks nothing is scored on yet are not one
  const modelOptions = [{ id: "", name: "All models" }, ...models.filter((m) => m.scored).map((m) => ({ id: m.id, name: m.name }))];

  return (
    <div className="rv-dock">
      <div className="rv-dock-in">
        {(suggestions?.length || setAbout || kinds) ? (
          <div className="rv-dock-row">
            {suggestions?.map((q) => <button key={q} className="rv-chip" onClick={() => fillComposer(q, true)}>{q}</button>)}
            {kinds ? (
              <PillMenu label="What you're training" options={[{ id: "", name: "Any agent" }, ...AGENT_KINDS]} value={kind}
                onChange={setKind} extra={{ name: "+ Something else", run: () => fillComposer("Train an agent that ") }} />
            ) : setAbout && (
              <PillMenu label="This chat is about" options={modelOptions} value={about} onChange={setAbout}
                extra={{ name: "+ A new model", run: () => fillComposer("Make a new model that ") }} />
            )}
          </div>
        ) : null}
        <Composer onSend={start} model={model} setModel={setModel} commands={commands}
          placeholder={placeholder || "Tell the agent what to train, compare or explain"} />
      </div>
    </div>
  );
}

/** A small menu that opens above its pill, not the browser's own select: the native menu jumps to cover the
 *  button and looks nothing like the rest of the bar. */
function PillMenu({ label, options, value, onChange, extra }: {
  label: string; options: { id: string; name: string }[]; value: string; onChange: (id: string) => void;
  extra?: { name: string; run: () => void };
}) {
  const root = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const current = options.find((o) => o.id === value) || options[0];

  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => { if (!root.current?.contains(e.target as Node)) setOpen(false); };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", onDoc);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("mousedown", onDoc); document.removeEventListener("keydown", onKey); };
  }, [open]);

  return (
    <div ref={root} className="rv-about">
      <button type="button" className={`rv-about-btn${value ? " on" : ""}`} aria-haspopup="listbox" aria-expanded={open}
        aria-label={`${label}: ${current.name}`} title={label} onClick={() => setOpen(!open)}>
        <span className="mp-name">{current.name}</span>
        <span className="mp-caret" aria-hidden="true">▾</span>
      </button>
      {open && (
        <div className="rv-about-pop" role="listbox" aria-label={label}>
          <div className="rv-about-h">{label}</div>
          {options.map((o) => (
            <button type="button" key={o.id || "none"} role="option" aria-selected={o.id === value}
              className={`mp-opt${o.id === value ? " on" : ""}`} onClick={() => { onChange(o.id); setOpen(false); }}>
              <span className="mp-opt-name">{o.name}</span>
            </button>
          ))}
          {extra && (
            <button type="button" className="mp-opt rv-about-new" onClick={() => { setOpen(false); extra.run(); }}>
              <span className="mp-opt-name">{extra.name}</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
}
