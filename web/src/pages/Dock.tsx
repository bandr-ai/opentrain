import { useEffect, useRef, useState } from "react";
import { api, type ModelCard, type Session } from "../api";
import { go, useApp } from "../App";
import { Composer, fillComposer, send, useCommands } from "./Composer";

// The chat bar, pinned to the bottom of the Models, Tasks and Recipes pages. A chat started here can be about
// one model: the chat remembers it (in its metadata), so the model's page lists it.

export function Dock({ models, about, setAbout, suggestions, placeholder }: {
  models: ModelCard[]; about: string; setAbout?: (id: string) => void;
  suggestions?: string[]; placeholder?: string;
}) {
  const { reloadSessions } = useApp();
  const commands = useCommands();
  const [model, setModel] = useState("");

  const start = async (text: string) => {
    const s = await api.post<Session>("/api/session", {
      ...(model ? { model } : {}), ...(about ? { metadata: { about } } : {}),
    });
    await send(s.id, text, commands);
    reloadSessions();
    go("c", s.id);
  };

  return (
    <div className="rv-dock">
      <div className="rv-dock-in">
        {(suggestions?.length || (setAbout && models.length > 0)) ? (
          <div className="rv-dock-row">
            {suggestions?.map((q) => <button key={q} className="rv-chip" onClick={() => fillComposer(q, true)}>{q}</button>)}
            {setAbout && models.length > 0 && (
              <AboutMenu models={models} about={about} setAbout={setAbout} />
            )}
          </div>
        ) : null}
        <Composer onSend={start} model={model} setModel={setModel} commands={commands}
          placeholder={placeholder || "Tell the agent what to train, compare or explain"} />
      </div>
    </div>
  );
}

/** Which model a new chat is about. A small menu that opens above its button, not the browser's own select:
 *  the native menu jumps to cover the button and looks nothing like the rest of the bar. */
function AboutMenu({ models, about, setAbout }: { models: ModelCard[]; about: string; setAbout: (id: string) => void }) {
  const root = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const options = [{ id: "", name: "no model in particular" }, ...models.map((m) => ({ id: m.id, name: m.name }))];
  const current = options.find((o) => o.id === about) || options[0];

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
      <span id="rv-about-label">About</span>
      <button type="button" className="rv-about-btn" aria-haspopup="listbox" aria-expanded={open} aria-labelledby="rv-about-label"
        onClick={() => setOpen(!open)}>
        <span className="mp-name">{current.name}</span>
        <span className="mp-caret" aria-hidden="true">▾</span>
      </button>
      {open && (
        <div className="rv-about-pop" role="listbox" aria-label="About">
          {options.map((o) => (
            <button type="button" key={o.id || "none"} role="option" aria-selected={o.id === about}
              className={`mp-opt${o.id === about ? " on" : ""}`} onClick={() => { setAbout(o.id); setOpen(false); }}>
              <span className="mp-mark" aria-hidden="true" />
              <span className="mp-opt-name">{o.name}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
