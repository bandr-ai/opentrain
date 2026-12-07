import { useState } from "react";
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
              <label className="rv-about">About
                <select value={about} onChange={(e) => setAbout(e.target.value)}>
                  <option value="">no model in particular</option>
                  {models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
                </select>
              </label>
            )}
          </div>
        ) : null}
        <Composer onSend={start} model={model} setModel={setModel} commands={commands}
          placeholder={placeholder || "Tell the agent what to train, compare or explain"} />
      </div>
    </div>
  );
}
