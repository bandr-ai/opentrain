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
type SettingsT = { path: string | null; exists: boolean; error: string | null; text: string; settings: Setting[] };
type Trainer = { name: string; available: boolean; detail: string; base_models: { id: string; params?: string; note?: string }[] };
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

function Project() {
  const { data, reload } = useAsync(() => api.get<SettingsT>("/api/settings"), []);
  const trainers = useAsync(() => api.get<{ trainers: Trainer[] }>("/api/trainer"), []);
  const { reloadStatus } = useApp();
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [asText, setAsText] = useState(false);
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (data) setDraft(Object.fromEntries(data.settings.map((s) => [s.key, s.value]))); }, [data]);
  const changed = useMemo(() => (data ? data.settings.filter((s) => (draft[s.key] ?? "") !== s.value) : []), [data, draft]);
  const list = (trainers.data?.trainers || []).filter((t) => t.name !== "fake" && t.name !== "local");
  const trainer = list.find((t) => t.name === draft.trainer);

  const save = async () => {
    setBusy(true);
    try {
      await api.post("/api/settings", { values: Object.fromEntries(changed.map((s) => [s.key, draft[s.key] ?? ""])) });
      toast("Saved");
      reload();
      reloadStatus();
    } catch (e) { toastError(e); } finally { setBusy(false); }
  };

  if (!data) return <p className="faint"><span className="spinner" /> loading…</p>;
  const field = (key: string) => data.settings.find((s) => s.key === key);
  const row = (key: string, input: React.ReactNode) => {
    const s = field(key);
    if (!s) return null;
    return (
      <div className="set-row" key={key}>
        <div className="set-l"><b>{label(s)}</b><span>{s.explain}</span></div>
        <div className="set-r">{input}</div>
      </div>
    );
  };
  const text = (key: string, props: React.InputHTMLAttributes<HTMLInputElement> = {}) => (
    <input className="input" value={draft[key] ?? ""} onChange={(e) => setDraft({ ...draft, [key]: e.target.value })} {...props} />
  );

  return (
    <section>
      <header className="set-head">
        <h2>This project</h2>
        <p className="muted">The rules every chat in this project shares: what it may spend, where it trains, what stays sealed. Each chat has its own goal. The server keeps every one of these; the agent cannot change them.</p>
      </header>
      {data.error && <p className="err">The Trainfile has a mistake: {data.error}. Fix it as text below.</p>}
      {asText ? <AsText data={data} onSaved={() => { setAsText(false); reload(); reloadStatus(); }} /> : (
        <>
          {row("budget", text("budget", { placeholder: "$30 a week" }))}
          {row("trainer", (
            <div className="choices">
              {list.map((t) => (
                <button key={t.name} className={`choice ${draft.trainer === t.name ? "on" : ""}`} onClick={() => setDraft({ ...draft, trainer: t.name })}>
                  <b>{t.name}</b><span className={t.available ? "ok" : "faint"}>{t.available ? "ready" : "not set up"}</span>
                </button>
              ))}
              {trainer && !trainer.available && <p className="small warn-t">{trainer.detail}</p>}
            </div>
          ))}
          {row("base model", (
            <>
              {text("base model", { list: "bases", className: "input mono" })}
              <datalist id="bases">{(trainer?.base_models || []).map((b) => <option key={b.id} value={b.id}>{[b.params, b.note].filter(Boolean).join(", ")}</option>)}</datalist>
            </>
          ))}
          {row("heldout", text("heldout", { placeholder: "30%", style: { maxWidth: 120 } }))}
          {row("eval cap", text("eval cap", { inputMode: "numeric", style: { maxWidth: 120 } }))}
          {row("promote", text("promote"))}
          {row("data", text("data"))}
          {data.settings.filter((s) => !["goal", "budget", "trainer", "base model", "heldout", "eval cap", "promote", "data"].includes(s.key))
            .map((s) => row(s.key, text(s.key)))}
          <div className="set-foot">
            <button className="btn ghost sm" onClick={() => setAsText(true)}>Edit as text</button>
            <span className="grow small faint" title={data.path || undefined}>{data.exists ? `Saved in ${data.path?.replace(/^\/Users\/[^/]+/, "~")}` : "Not saved yet: these are the defaults."}</span>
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

function label(s: Setting) {
  const names: Record<string, string> = {
    goal: "Goal", budget: "Budget", trainer: "Where training runs", "base model": "Base model", heldout: "Sealed",
    "eval cap": "Scores per run", promote: "Replace the current model when", data: "Your data",
  };
  return names[s.key] || s.name;
}

function AsText({ data, onSaved }: { data: SettingsT; onSaved: () => void }) {
  const [text, setText] = useState(data.text);
  const [err, setErr] = useState<string | null>(null);
  const save = async () => {
    try {
      const j = await api.post<{ error?: unknown }>("/api/policy", { text });
      if (j?.error) { setErr(typeof j.error === "string" ? j.error : JSON.stringify(j.error)); return; }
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
  ["agent", "Who does the work", "The coding agent that runs your chats and solves training tasks, on your own plan."],
  ["compute", "Where training runs", "GPUs and training services. Each job's cost comes from the provider's own bill."],
  ["models", "Models by API key", "Optional: hosted models for the agent or a judge, billed per token."],
  ["data", "Data", "Where datasets and base models come from, and where a trained model can go."],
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
        <p className="muted">Keys stay on this machine (readable only by you) and are never sent to the agent.</p>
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
  const groups = Object.entries(models.filter((m) => m.connected).reduce<Record<string, typeof models>>((g, m) => ((g[m.provider_name] ||= []).push(m), g), {}));
  return (
    <section>
      <header className="set-head">
        <h2>The agent's model</h2>
        <p className="muted">What new chats run on, and the default judge when answers are graded by a model. A chat can pick another in its composer.</p>
      </header>
      <div className="set-row">
        <div className="set-l"><b>New chats use</b><span>Only connected models are listed; add more under Connections.</span></div>
        <div className="set-r">
          <select className="select" value={defaultModel} onChange={async (e) => {
            try { await api.post("/api/model/default", { ref: e.target.value }); reloadModels(); toast("Saved"); } catch (er) { toastError(er); }
          }}>
            {!models.some((m) => m.ref === defaultModel) && <option value={defaultModel}>{defaultModel}</option>}
            {groups.map(([g, ms]) => <optgroup key={g} label={g}>{ms.map((m) => <option key={m.ref} value={m.ref}>{m.name}</option>)}</optgroup>)}
          </select>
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
        <div className="set-l"><b>Lettering on Live and Plan</b><span>The boxes and arrows stay hand-drawn either way.</span></div>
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
        <p className="muted">One sound when a reply finishes, and another when a chat asks a question, proposes a step, or needs permission. Played here only. The browser is not asked for notification permission.</p>
      </header>
      <div className="set-row">
        <div className="set-l">
          <b>Play sounds</b>
          <span>Background means a chat other than the one open now, or this tab is hidden, or the window is not focused. With no chat open, every chat counts as background.</span>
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
        <div className="set-l"><b>Volume</b><span>Previews play even when sounds are off, so you can hear them first.</span></div>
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
        <span>Which commands, jobs and pages are used, and how they end. Never prompts, code, data, paths or names.{locked ? ` Off: ${data.reason}.` : ""}</span>
      </div>
      <div className="set-r">
        <label><input type="checkbox" checked={data.enabled} disabled={locked} onChange={async (e) => {
          try { await api.post("/api/telemetry", { enabled: e.target.checked }); reload(); } catch (er) { toastError(er); }
        }} /> Send</label>
      </div>
    </div>
  );
}
