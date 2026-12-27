import { useEffect, useRef, useState } from "react";
import { apiAt, type ModelCard, type Session } from "../api";
import { useApp } from "../App";
import { go, stillHere } from "../place";
import { Composer, fillComposer, send, SentFile, useAutoMinutesDefault, useAutonomousDefault, useCommands } from "./Composer";

// The chat bar, pinned to the bottom of the Models, Tasks and Recipes pages. A chat started here can be about
// one model: the chat remembers it (in its metadata), so the model's page lists it.

export function Dock({ models, about, setAbout, placeholder }: {
  models: ModelCard[]; about: string; setAbout?: (id: string) => void; placeholder?: string;
}) {
  const { reloadSessions } = useApp();
  const commands = useCommands();
  const [model, setModel] = useState("");
  const [effort, setEffort] = useState("");
  const [autonomous, setAutonomous] = useAutonomousDefault();
  const [autoMinutes, setAutoMinutes] = useAutoMinutesDefault();

  const start = async (text: string, files: SentFile[] = [], force = false) => {
    const metadata = { ...(about ? { about } : {}), ...(autonomous ? { autonomous: true, ...(autoMinutes ? { auto_minutes: autoMinutes } : {}) } : {}) };
    const here = apiAt(), still = stillHere();
    const s = await here.post<Session>("/api/session", {
      ...(model ? { model } : {}), ...(effort ? { effort } : {}), ...(Object.keys(metadata).length ? { metadata } : {}),
    });
    await send(s.id, text, commands, files, force, here);
    reloadSessions();
    if (still()) go("c", s.id);
  };

  // only real models: sealed tasks nothing is scored on yet are not one
  const modelOptions = [{ id: "", name: "All models" }, ...models.filter((m) => m.scored).map((m) => ({ id: m.id, name: m.name }))];

  return (
    <div className="rv-dock">
      <div className="rv-dock-in">
        {setAbout ? (
          <div className="rv-dock-row">
            <PillMenu label="This chat is about" options={modelOptions} value={about} onChange={setAbout}
              extra={{ name: "+ A new model", run: () => fillComposer("Help me define a new model. Ask me what it should do and what data I have.") }} />
          </div>
        ) : null}
        <Composer onSend={start} model={model} setModel={setModel} effort={effort} setEffort={setEffort} commands={commands}
          autonomous={autonomous} setAutonomous={setAutonomous} autoMinutes={autoMinutes} setAutoMinutes={setAutoMinutes}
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
