import { ModelPicker } from "./ModelPicker";
import { applyLettering, lettering, Lettering } from "../sketch";
import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { useApp } from "../App";
import { Modal, toast, toastError, useAsync } from "../ui";
import { loadSettings, preview, saveSettings, type SoundSettings } from "../sounds";

// Settings, in three parts a person can find their way through: this project's rules (the Trainfile, as a
// form, each setting with one sentence on what it means), connections grouped by what they are for, and
// the model the agent runs on. The Trainfile stays a plain file: "Edit as text" shows it.

type Setting = { key: string; name: string; explain: string; value: string };
type SettingsT = {
  path: string | null; exists: boolean; error: string | null; text: string; settings: Setting[]; target: string;
  ignored: { path: string; text: string } | null;
  spent: number | null; api_spent: number | null; sealed: { sealed: number; training: number } | null;
};
type Conn = {
  id: string; name: string; group: string; what: string; env?: string | null; url?: string; connected: boolean;
  via?: string | null; hint?: string | null; how?: string | null;
};

const SECTIONS = [["project", "This project"], ["connections", "Connections"], ["agent", "The agent's model"], ["look", "Look"], ["sounds", "Sounds"]] as const;

export default function Settings() {
  const [section, setSection] = useState<string>(() => window.location.hash.split("?s=")[1] || "project");
  return (
    <div className="page settings"><div className="page-inner settings-inner">
      <nav className="settings-nav" aria-label="Settings">
        <h1>Settings</h1>
        {SECTIONS.map(([id, label]) => (
          <button key={id} className={section === id ? "on" : ""} onClick={() => setSection(id)}>{label}</button>
        ))}
      </nav>
      <div className="settings-body">
        {section === "project" && <Project />}
        {section === "connections" && <Connections />}
        {section === "agent" && <AgentModel />}
        {section === "look" && <Look />}
        {section === "sounds" && <Sounds />}
      </div>
    </div></div>
  );
}

// ------------------------------------------------------------------ this project: the Trainfile as a form
//
// Only the rules every chat shares: the server keeps them and no chat can change them (the optional GPU budget,
// data, the gate, the sealed share). What to post-train is not here: each chat picks its base model and trainer from its own goal.
// Every rule is a real control, not free text, so no phrasing can quietly flip a safety rule.

const PERIODS = [["week", "a week"], ["day", "a day"], ["month", "a month"], ["run", "per chat"]] as const;
const ASK = "local until I approve";
const LEAVE = "may leave this machine";

function parseBudget(v: string): { dollars: string; period: string } {
  const d = v.match(/\$\s*(\d+(?:\.\d+)?)/)?.[1] ?? "";
  const low = v.toLowerCase();
  const period = /day|daily/.test(low) ? "day" : /month/.test(low) ? "month" : /week/.test(low) ? "week" : "run";
  return { dollars: d, period };
}
// No dollars: no budget line, so no cap (spend is still shown).
const budgetText = (dollars: string, period: string) =>
  dollars ? `$${dollars} ${PERIODS.find(([p]) => p === period)?.[1] ?? "a week"}` : "";
const mayLeave = (v: string) => ["may leave", "may leave this machine", "allowed", "can leave", "can leave this machine"]
  .includes(v.toLowerCase().split(/\s+/).join(" "));
const home = (p?: string | null) => (p || "").replace(/^\/Users\/[^/]+/, "~");

function Project() {
  const { data, reload } = useAsync(() => api.get<SettingsT>("/api/settings"), []);
  const { reloadStatus } = useApp();
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [asText, setAsText] = useState(false);
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (data) setDraft(Object.fromEntries(data.settings.map((s) => [s.key, s.value]))); }, [data]);
  const changed = useMemo(() => (data ? data.settings.filter((s) => (draft[s.key] ?? "") !== s.value) : []), [data, draft]);
  const set = (patch: Record<string, string>) => setDraft((d) => ({ ...d, ...patch }));
  const after = () => { reload(); reloadStatus(); };

  const save = async () => {
    setBusy(true);
    try {
      await api.post("/api/settings", { values: Object.fromEntries(changed.map((s) => [s.key, draft[s.key] ?? ""])) });
      toast("Saved");
      after();
    } catch (e) { toastError(e); } finally { setBusy(false); }
  };
  const adopt = async () => {
    if (!data?.ignored) return;
    try { await api.post("/api/settings", { text: data.ignored.text }); toast("Copied into this project"); after(); }
    catch (e) { toastError(e); }
  };

  if (!data) return <p className="faint"><span className="spinner" /> loading…</p>;
  const b = parseBudget(draft.budget ?? "");
  const leave = mayLeave(draft.data ?? "");
  const customData = !!draft.data && ![ASK, LEAVE].includes(draft.data);
  const pct = (draft.heldout ?? "30%").replace(/\s*%\s*$/, "");
  const win = { week: "this week", day: "today", month: "this month", run: "" }[b.period] ?? "";
  const limit = Number(b.dollars) || 0;
  const windowed = limit > 0 && b.period !== "run";  // spend in the budget's window, against the cap

  return (
    <section className="proj-set">
      <header className="set-head">
        <h2>This project</h2>
        <p className="muted">Rules every chat here follows. Each chat picks its own model.</p>
      </header>

      {data.ignored && (
        <div className="proj-note">
          <p><b>{home(data.ignored.path)} no longer applies.</b> Each project now keeps its own.</p>
          <button className="btn sm" onClick={adopt}>Copy its settings here</button>
        </div>
      )}
      {data.error && <p className="err">The Trainfile has a mistake: {data.error}. Fix it as text below.</p>}

      {asText ? <AsText data={data} onSaved={() => { setAsText(false); after(); }} /> : (
        <>
          <Row title="GPU budget" explain="Optional. Caps GPU spend: training, serving and scoring on your GPU accounts. Empty: no cap.">
            <div className="budget-in">
              <span>$</span>
              <input className="input" inputMode="decimal" value={b.dollars} aria-label="Dollars" placeholder="no cap"
                onChange={(e) => set({ budget: budgetText(e.target.value.replace(/[^\d.]/g, ""), b.period) })} />
              <select className="input" value={b.period} aria-label="Per" disabled={!b.dollars}
                onChange={(e) => set({ budget: budgetText(b.dollars, e.target.value) })}>
                {PERIODS.map(([p, l]) => <option key={p} value={p}>{l}</option>)}
              </select>
            </div>
            {data.spent != null && (
              <div className="spend">
                {windowed && <div className="spend-bar"><i style={{ width: `${Math.min(100, (data.spent / limit) * 100)}%` }} /></div>}
                <span className="small muted">
                  {windowed
                    ? `$${data.spent.toFixed(2)} of GPU time ${win} · $${Math.max(0, limit - data.spent).toFixed(2)} left`
                    : `$${data.spent.toFixed(2)} of GPU time in this project so far${limit > 0 ? " · the cap applies to each chat" : ""}`}
                  {data.api_spent ? ` · $${data.api_spent.toFixed(2)} on model APIs by jobs (not capped)` : ""}
                </span>
                <span className="small faint">The agent's own model is not counted here; its cost shows on each chat.</span>
              </div>
            )}
          </Row>

          <Row title="Your data" explain="Uploading your code and sessions to a provider.">
            <Choice value={leave ? "leave" : "ask"} onChange={(v) => set({ data: v === "leave" ? LEAVE : ASK })} options={[
              ["ask", "Ask first", ""],
              ["leave", "Allowed", ""],
            ]} />
            {customData && <p className="small faint">File says “{draft.data}” (read as {leave ? "allowed" : "ask first"}).</p>}
          </Row>

          <Row title="Sealed tasks" explain="Kept aside to score models. Never trained on.">
            <div className="unit-in">
              <input className="input" inputMode="numeric" value={pct} aria-label="Sealed percent"
                onChange={(e) => set({ heldout: `${e.target.value.replace(/[^\d.]/g, "")}%` })} />
              <span>%</span>
            </div>
            <p className="small muted">
              {data.sealed ? <>{data.sealed.sealed} sealed · {data.sealed.training} training. </> : null}Applies to new tasks only.
            </p>
          </Row>

          <Row title="Scoring limit" explain="Scores on the sealed tasks per chat, so it can't tune to them.">
            <div className="unit-in">
              <input className="input" inputMode="numeric" value={draft["eval cap"] ?? ""} aria-label="Scores per chat"
                onChange={(e) => set({ "eval cap": e.target.value.replace(/\D/g, "") })} />
              <span>per chat</span>
            </div>
          </Row>

          {(draft["base model"] || draft.trainer) && (
            <p className="small faint legacy">The file's model and trainer lines are ignored in chats.</p>
          )}

          {data.settings.filter((s) => !["goal", "budget", "trainer", "base model", "models", "heldout", "eval cap", "promote", "data"].includes(s.key))
            .map((s) => (
              <Row key={s.key} title={s.name} explain={s.explain}>
                <input className="input" value={draft[s.key] ?? ""} onChange={(e) => set({ [s.key]: e.target.value })} />
              </Row>
            ))}

          <div className="set-foot">
            <button className="btn ghost sm" onClick={() => setAsText(true)}>Edit as text</button>
            <span className="grow small faint" title={data.target}>{home(data.exists ? data.path : data.target)}{data.exists ? "" : " (not saved yet)"}</span>
            {changed.length > 0 && <button className="btn" onClick={() => setDraft(Object.fromEntries(data.settings.map((s) => [s.key, s.value])))}>Undo</button>}
            <button className="btn primary" disabled={busy || (!changed.length && data.exists)} onClick={save}>
              {changed.length ? `Save ${changed.length} change${changed.length > 1 ? "s" : ""}` : "Save"}
            </button>
          </div>
        </>
      )}
    </section>
  );
}

function Row({ title, explain, children }: { title: string; explain: string; children: React.ReactNode }) {
  return (
    <div className="set-row">
      <div className="set-l"><b>{title}</b><span>{explain}</span></div>
      <div className="set-r">{children}</div>
    </div>
  );
}

function Choice({ value, options, onChange }: { value: string; options: [string, string, string][]; onChange: (v: string) => void }) {
  return (
    <div className="choices" role="radiogroup">
      {options.map(([id, label, sub]) => (
        <button key={id} type="button" role="radio" aria-checked={value === id} className={`choice wide ${value === id ? "on" : ""}`} onClick={() => onChange(id)}>
          <b>{label}</b>{sub && <span className="muted">{sub}</span>}
        </button>
      ))}
    </div>
  );
}

function AsText({ data, onSaved }: { data: SettingsT; onSaved: () => void }) {
  const [text, setText] = useState(data.text);
  const [err, setErr] = useState<string | null>(null);
  const save = async () => {
    try {
      await api.post("/api/settings", { text });
      toast("Saved");
      onSaved();
    } catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
  };
  return (
    <div>
      <textarea className="textarea editor" value={text} onChange={(e) => { setText(e.target.value); setErr(null); }} spellCheck={false} rows={24} />
      <div className="set-foot">
        <span className="grow small">{err && <span className="err">{err}</span>}</span>
        <button className="btn" onClick={onSaved}>Back to the form</button>
        <button className="btn primary" disabled={text === data.text} onClick={save}>Save</button>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ connections, by what they are for

const GROUPS: [string, string, string][] = [
  ["agent", "Agent", "Runs your chats, on your own plan."],
  ["compute", "Training", "GPUs and training services, billed by the provider."],
  ["models", "API models", "Optional, for the agent or a judge."],
  ["data", "Data", "Datasets and base models in, trained models out."],
];

function Connections() {
  const { data, reload } = useAsync(() => api.get<Conn[]>("/api/integration"), []);
  const { reloadModels, reloadStatus } = useApp();
  const [connecting, setConnecting] = useState<Conn | null>(null);
  const [key, setKey] = useState("");
  const [signing, setSigning] = useState(false);
  const refresh = () => { reload(); reloadModels(); reloadStatus(); };

  const connect = async () => {
    try {
      await api.post(`/api/integration/${connecting!.id}/connect`, { key });
      toast(`${connecting!.name} connected`);
      setConnecting(null);
      setKey("");
      refresh();
    } catch (e) { toastError(e); }
  };
  const signInRunPod = async () => {
    const tab = window.open("about:blank", "_blank");
    try {
      setSigning(true);
      const start = await api.post<{ request: string; url: string }>("/api/integration/runpod/login");
      if (tab) tab.location.href = start.url; else window.open(start.url, "_blank");
      for (let i = 0; i < 300; i++) {
        await new Promise((r) => setTimeout(r, 2000));
        const st = await api.get<{ connected: boolean }>(`/api/integration/runpod/login/${start.request}`);
        if (st.connected) { toast("RunPod connected"); refresh(); return; }
      }
      toast("RunPod sign-in timed out");
    } catch (e) { tab?.close(); toastError(e); } finally { setSigning(false); }
  };
  const disconnect = async (c: Conn) => {
    if (!confirm(`Remove the stored key for ${c.name}?`)) return;
    try { await api.del(`/api/integration/${c.id}`); refresh(); } catch (e) { toastError(e); }
  };

  if (!data) return <p className="faint"><span className="spinner" /> loading…</p>;
  return (
    <section>
      <header className="set-head">
        <h2>Connections</h2>
        <p className="muted">Keys stay on this machine and are never shown to the agent.</p>
      </header>
      {GROUPS.map(([g, title, blurb]) => {
        const rows = data.filter((c) => c.group === g).sort((a, b) => Number(b.connected) - Number(a.connected));
        if (!rows.length) return null;
        return (
          <div key={g} className="conn-group">
            <h3>{title}</h3>
            <p className="small faint">{blurb}</p>
            {rows.map((c) => (
              <div key={c.id} className={`conn-row ${c.connected ? "is-on" : ""}`}>
                <div className="conn-l">
                  <b>{c.name.replace(/ \(.*\)$/, "")}</b>
                  <span className="small muted">{c.what}</span>
                </div>
                <div className="conn-s small">
                  {c.connected ? <span className="ok">Connected</span> : <span className="faint">Not connected</span>}
                  {c.connected && c.via && <span className="faint" title={c.via}>{viaText(c)}</span>}
                  {!c.connected && c.how && <span className="faint">{c.how}</span>}
                </div>
                <div className="conn-a">
                  {c.id === "runpod" && !c.connected && <button className="btn sm primary" disabled={signing} onClick={signInRunPod}>{signing ? "Waiting for RunPod…" : "Sign in"}</button>}
                  {c.env && (c.via === "connected"
                    ? <button className="btn sm" onClick={() => disconnect(c)}>Remove key</button>
                    : <button className="btn sm" onClick={() => setConnecting(c)}>{c.connected ? "Replace key" : "Add key"}</button>)}
                  {c.url && !c.connected && <a className="small" href={c.url} target="_blank" rel="noreferrer">{c.env ? "Get a key" : "Install"}</a>}
                </div>
              </div>
            ))}
          </div>
        );
      })}
      {connecting && (
        <Modal title={`Connect ${connecting.name}`} onClose={() => setConnecting(null)} foot={<>
          <button className="btn" onClick={() => setConnecting(null)}>Cancel</button>
          <button className="btn primary" disabled={!key.trim()} onClick={connect}>Save key</button>
        </>}>
          <label className="field"><span>API key</span>
            <input className="input mono" type="password" autoFocus value={key} onChange={(e) => setKey(e.target.value)} onKeyDown={(e) => e.key === "Enter" && key.trim() && connect()} />
            {connecting.id === "fireworks" && <small>Chats can run on Fireworks models with this key, and text fine-tunes bill to it too. Coding traces, the ones with tool calls, still train on Modal, RunPod, or Tinker.</small>}
            {connecting.env && <small>Or set {connecting.env} where the server runs.{connecting.url && <> <a href={connecting.url} target="_blank" rel="noreferrer">Get a key</a>.</>}</small>}
          </label>
        </Modal>
      )}
    </section>
  );
}

function viaText(c: Conn) {
  const v = c.via || "";
  if (v === "connected") return `key saved${c.hint ? ` (${c.hint})` : ""}`;
  if (v.startsWith("$")) return `from ${v}`;
  if (v.startsWith("found at")) return v.replace(/^found at /, "from ").replace(/^from \/Users\/[^/]+/, "from ~");
  if (v.startsWith("/")) return "installed";
  return v;
}

// ------------------------------------------------------------------ the agent's model

function AgentModel() {
  const { models, defaultModel, reloadModels } = useApp();
  return (
    <section>
      <header className="set-head">
        <h2>The agent's model</h2>
        <p className="muted">What new chats run on, and the default judge. Each chat can change it.</p>
      </header>
      <div className="set-row">
        <div className="set-l"><b>New chats use</b><span>Connected models only.</span></div>
        <div className="set-r">
          <ModelPicker value={defaultModel} models={models} onChange={async (ref) => {
            try { await api.post("/api/model/default", { ref }); reloadModels(); toast("Saved"); } catch (er) { toastError(er); }
          }} />
        </div>
      </div>
      <Telemetry />
    </section>
  );
}

// Sounds stay in this browser. Background is a chat other than the one on screen, a hidden tab, or a window
// that is not focused. Both sounds are on unless the person picks Off.
const SOUND_MODES: [SoundSettings["mode"], string][] = [["off", "Off"], ["background", "Background chats"], ["all", "All chats"]];

function Look() {
  const [v, setV] = useState<Lettering>(() => lettering());
  return (
    <section>
      <header className="set-head"><h2>Look</h2></header>
      <div className="set-row">
        <div className="set-l"><b>Lettering on Live and Plan</b></div>
        <div className="set-r">
          <div className="choices" role="radiogroup" aria-label="Lettering">
            {([["normal", "Normal"], ["hand", "Handwritten"]] as [Lettering, string][]).map(([id, label]) => (
              <button key={id} type="button" role="radio" aria-checked={v === id} className={`choice ${v === id ? "on" : ""}`}
                style={id === "hand" ? { fontFamily: '"Kalam", cursive' } : undefined}
                onClick={() => { setV(id); applyLettering(id); }}><b>{label}</b></button>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}

function Sounds() {
  const [s, setS] = useState<SoundSettings>(() => loadSettings());
  const set = (next: SoundSettings) => { setS(next); saveSettings(next); };
  return (
    <section>
      <header className="set-head">
        <h2>Sounds</h2>
        <p className="muted">When a reply finishes, and when a chat needs you.</p>
      </header>
      <div className="set-row">
        <div className="set-l">
          <b>Play sounds</b>
          <span>Background: any chat not on screen.</span>
        </div>
        <div className="set-r">
          <div className="choices" role="radiogroup" aria-label="When to play sounds">
            {SOUND_MODES.map(([id, label]) => (
              <button key={id} type="button" role="radio" aria-checked={s.mode === id} className={`choice ${s.mode === id ? "on" : ""}`}
                onClick={() => set({ ...s, mode: id })}><b>{label}</b></button>
            ))}
          </div>
        </div>
      </div>
      <div className="set-row">
        <div className="set-l"><b>Volume</b><span>Previews play even when off.</span></div>
        <div className="set-r">
          <label className="sound-vol">
            <input type="range" min={0} max={1} step={0.05} value={s.volume} aria-label="Sound volume"
              onChange={(e) => set({ ...s, volume: Number(e.target.value) })} />
            <span>{Math.round(s.volume * 100)}%</span>
          </label>
          <div className="sound-actions">
            <button type="button" className="btn sm" onClick={() => preview("reply-complete")}>Play reply</button>
            <button type="button" className="btn sm" onClick={() => preview("needs-input")}>Play question</button>
          </div>
        </div>
      </div>
    </section>
  );
}

// Anonymous usage counts (which commands, jobs and pages, never content), on unless turned off here.
function Telemetry() {
  const { data, reload } = useAsync(() => api.get<{ enabled: boolean; reason: string }>("/api/telemetry"), []);
  if (!data) return null;
  const locked = !data.enabled && data.reason !== "turned off";
  return (
    <div className="set-row">
      <div className="set-l">
        <b>Anonymous usage counts</b>
        <span>Which features are used. Never content.{locked ? ` Off: ${data.reason}.` : ""} See the <a href="#/terms">terms of use</a>.</span>
      </div>
      <div className="set-r">
        <label><input type="checkbox" checked={data.enabled} disabled={locked} onChange={async (e) => {
          try { await api.post("/api/telemetry", { enabled: e.target.checked }); reload(); } catch (er) { toastError(er); }
        }} /> Send</label>
      </div>
    </div>
  );
}
