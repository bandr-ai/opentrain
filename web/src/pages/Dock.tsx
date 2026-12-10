import { useEffect, useRef, useState } from "react";
import { api, type ModelCard, type Session } from "../api";
import { go, useApp } from "../App";
import { Composer, fillComposer, send, useAutonomousDefault, useCommands } from "./Composer";
import { toastError } from "../ui";

// The chat bar, pinned to the bottom of the Models, Tasks and Recipes pages. A chat started here can be about
// one model: the chat remembers it (in its metadata), so the model's page lists it. On home it says instead what
// kind of agent is being trained (coding, deep research): the training agent reads that and picks the tasks, data
// recipes and grader that suit it. Until the project has its first chat, home also asks for the budget: the most
// its jobs may spend (the Trainfile's budget line, also in Settings).

/** The kinds of agent home offers. The ids match the server's guidance (``core/context.py``, AGENT_KINDS). */
export const AGENT_KINDS = [
  { id: "coding", name: "Coding agent" },
  { id: "research", name: "Deep Research agent" },
];

/** The budgets home offers before the first chat; any other amount is set in Settings. */
const BUDGETS = ["$5 a week", "$20 a week", "$50 a week"];

export function Dock({ models, about, setAbout, kinds, kind: fixedKind, placeholder }: {
  models: ModelCard[]; about: string; setAbout?: (id: string) => void; kinds?: boolean;
  /** the kind this project is about (Hack Hour: coding): chosen for the person, not remembered from an old chat */
  kind?: string; placeholder?: string;
}) {
  const { reloadSessions, sessions, board, reloadBoard } = useApp();
  const firstTime = !!kinds && board !== null && !sessions.some((x) => !x.parent_id);
  const budgetNow = board?.budget.text.split(",")[0].trim() || "";
  const budgets = [...new Set([...BUDGETS, ...(budgetNow ? [budgetNow] : [])])].map((b) => ({ id: b, name: `${b} budget` }));
  const setBudget = async (b: string) => {
    try { await api.post("/api/settings", { values: { budget: b } }); reloadBoard(); } catch (e) { toastError(e); }
  };
  const commands = useCommands();
  const [model, setModel] = useState("");
  const [autonomous, setAutonomous] = useAutonomousDefault();
  // coding unless the person picks another kind for this chat; never carried over from an earlier visit
  const [picked, setKind] = useState("");
  const kind = kinds ? (fixedKind || picked || "coding") : "";

  const start = async (text: string) => {
    const metadata = { ...(about ? { about } : {}), ...(kinds && kind && kind !== "any" ? { kind } : {}),
      ...(autonomous ? { autonomous: true } : {}) };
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
        {(setAbout || kinds) ? (
          <div className="rv-dock-row">
            {kinds ? (
              <>
                <PillMenu label="What you're training" prefix="Training: " options={[...AGENT_KINDS, { id: "any", name: "Any agent" }]} value={kind}
                  onChange={setKind} extra={{ name: "+ Something else", run: () => fillComposer("Train an agent that ") }} />
                {firstTime && budgetNow && (
                  <PillMenu label="The most training jobs may spend" options={budgets} value={budgetNow} onChange={setBudget}
                    extra={{ name: "+ Another amount", run: () => go("settings") }} />
                )}
              </>
            ) : setAbout && (
              <PillMenu label="This chat is about" options={modelOptions} value={about} onChange={setAbout}
                extra={{ name: "+ A new model", run: () => fillComposer("Make a new model that ") }} />
            )}
          </div>
        ) : null}
        <Composer onSend={start} model={model} setModel={setModel} commands={commands}
          autonomous={autonomous} setAutonomous={setAutonomous}
          placeholder={placeholder || "Tell the agent what to train, compare or explain"} />
      </div>
    </div>
  );
}

/** A small menu that opens above its pill, not the browser's own select: the native menu jumps to cover the
 *  button and looks nothing like the rest of the bar. */
function PillMenu({ label, prefix = "", options, value, onChange, extra }: {
  label: string; prefix?: string; options: { id: string; name: string }[]; value: string; onChange: (id: string) => void;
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
        <span className="mp-name">{prefix}{current.name}</span>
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
