import { PlanView } from "./Plan";
import { JobDetail } from "./Jobs";
import { useEffect, useRef, useState } from "react";
import { api, withDir } from "../api";
import { useResource } from "../useResource";
import { ago, Empty, money, toast, toastError } from "../ui";
import { go, PLAN_PAGES, useApp } from "../App";

// Artifacts: the pages that lead the work. Each one shows evidence for one step; a few ask the one
// thing that is the person's to decide (spending on a plan, what goes live).
//   #/a           every artifact, newest first
//   #/a/<id>      one artifact (its latest version), its decision, its links

type Decision = {
  question: string; options: string[]; chosen?: string; note?: string; at?: string; by?: string;
  approves?: { needs: string[]; cost_usd: number } | null;
};

/** The go-ahead button says what it approves: "Run it (about $0.65)". */
const optionLabel = (d: Decision, o: string, i: number) =>
  i === 0 && d.approves?.cost_usd ? `${o} (about ${money(d.approves.cost_usd)})` : o;

export type Artifact = {
  id: string; kind: string; title: string; summary: string; version: number; created: string;
  source: string; links: string[]; decision: Decision | null; blocks?: unknown[]; session_id?: string;
  /** The chat tab the page lives in (live, data, metrics, runs); none: a tab of its own. */
  tab?: string | null;
};

const KIND: Record<string, string> = {
  data_card: "Data card", eval_comparison: "Eval", recipe_plan: "Plan", run_page: "Run", release: "Release",
  cost_ledger: "Spend",
};
export const kindLabel = (k: string) => KIND[k] || (k.charAt(0).toUpperCase() + k.slice(1)).replace(/_/g, " ");

/** The tools whose result is an artifact; the chat shows it as a card and opens it. */
export const ARTIFACT_TOOLS = new Set(["data_card", "eval_comparison", "artifact_make"]);

/** The artifact id in such a tool's result, if it finished. */
export function artifactIdOf(tool: { name: string; state: string; output?: string }): string | null {
  if (!ARTIFACT_TOOLS.has(tool.name) || tool.state !== "completed" || !tool.output) return null;
  try { return JSON.parse(tool.output).id || null; } catch { return (tool.output.match(/"id":\s*"([^"]+)"/) || [])[1] || null; }
}

/** What an older plan page says instead of asking: plans are approved on the chat's live plan now. */
const PLAN_NOTE = "Plans are approved in the chat's Live tab, step by step.";

/** Record a decision and hand it to the agent's conversation, so the work goes on from there. */
export async function decideArtifact(id: string, option: string, note: string, sid: string | null): Promise<Artifact> {
  const a = await api.post<Artifact>(`/api/artifacts/${encodeURIComponent(id)}/decide`, { option, note });
  const d = a.decision;
  const go = d?.approves && option === d.options[0]
    ? ` This approves the whole plan (${d.approves.needs.join(", ")}${d.approves.cost_usd ? `, up to about ${money(d.approves.cost_usd)}` : ""}): do all of it now without asking again.`
    : "";
  if (sid) {
    const said = option ? `${option}.${note ? ` ${note}` : ""}` : `They answered in their own words instead of picking an option: ${note}`;
    await api.post(`/api/session/${sid}/prompt`, {
      text: `${d?.question} ${said}${go} (decided on ${a.title}, #/a/${a.id})`, decided: true,
    }).catch(() => toast("Decision saved; the agent will see it next time it looks."));
  }
  return a;
}

/** An artifact as a card in the conversation: what it is, its decision as buttons, a link to open it. */
export function ArtifactInline({ id }: { id: string }) {
  const { sid, savedArtifact } = useApp();
  const a = useArtifact(id).artifact;
  const [busy, setBusy] = useState(false);
  if (!a) return null;
  const d = a.decision;
  const asks = d && !d.chosen && !PLAN_PAGES.has(a.kind);
  const pick = async (o: string) => {
    setBusy(true);
    try { savedArtifact(await decideArtifact(a.id, o, "", sid)); } catch (e) { toastError(e); } finally { setBusy(false); }
  };
  return (
    <div className="card card-pad art-inline">
      <div><span className="kind">{kindLabel(a.kind)}</span></div>
      <a className="art-title" href={`#/a/${encodeURIComponent(a.id)}`}>{a.title}</a>
      {a.summary && <div className="small">{a.summary}</div>}
      {d && d.chosen && <div className="small faint">Decided: {d.chosen}</div>}
      {d && !d.chosen && !asks && <div className="small faint">{PLAN_NOTE}</div>}
      {d && asks && (
        <div className="row" style={{ flexWrap: "wrap", marginTop: 8 }}>
          <span className="small">{d.question}</span>
          {d.options.map((o, i) => (
            <button key={o} disabled={busy} className={`btn sm ${i === 0 ? "primary" : ""}`} onClick={() => pick(o)}>{optionLabel(d, o, i)}</button>
          ))}
        </div>
      )}
      <div style={{ marginTop: 6 }}><a className="small" href={`#/a/${encodeURIComponent(a.id)}`}>Open page</a></div>
    </div>
  );
}

/** One artifact, from the app's list of them (the one poll for pages); fetched on its own only while the list
 *  does not have it yet (just made) or to say it does not exist. */
function useArtifact(id: string): { artifact: Artifact | null; error: string | null } {
  const { artifacts } = useApp();
  const listed = artifacts?.find((a) => a.id === id) ?? null;
  const single = useResource<Artifact>(listed || artifacts === null ? null : `/api/artifacts/${encodeURIComponent(id)}`);
  return {
    artifact: listed ?? single.data ?? null,
    error: listed ? null : single.error ? String(single.error.message || single.error) : null,
  };
}

/** The pages this chat's agent put in one of its tabs, newest first, each kept current in place. */
export function TabPages({ sid, tab }: { sid: string; tab: string }) {
  const { artifacts } = useApp();
  const mine = (artifacts || []).filter((a) => a.session_id === sid && a.tab === tab);
  if (!mine.length) return null;
  return <>{mine.map((a) => <section key={a.id} className="now-card tab-page"><ArtifactView key={a.id} id={a.id} /></section>)}</>;
}

export default function Artifacts({ id }: { id?: string }) {
  // keyed by the page, so a note typed on one page is never sent with another page's decision
  return id ? <ArtifactView key={id} id={id} /> : <ArtifactList />;
}

function ArtifactList() {
  const { artifacts: list } = useApp();
  const [busy, setBusy] = useState(false);

  const makeCard = async () => {
    setBusy(true);
    try { const a = await api.post<Artifact>("/api/artifacts/data-card"); go("a", a.id); }
    catch (e) { toastError(e); } finally { setBusy(false); }
  };

  return (
    <div className="artifacts">
      <div className="row" style={{ marginBottom: 14 }}>
        <h2 style={{ margin: 0 }}>Artifacts</h2>
        <span className="grow" />
        <button className="btn" disabled={busy} onClick={makeCard}>{busy ? "Reading your data…" : "Make the data card"}</button>
      </div>
      {list === null ? <div className="faint">Loading…</div> : list.length === 0 ? (
        <div className="card"><Empty title="No artifacts yet">
          Each step of the work ends in a page here: what the model will learn from, the plan, the run, whether it got
          better, the release. Each one asks you one decision. Import your coding sessions, then make the data card.
        </Empty></div>
      ) : (
        <div className="art-list">
          {list.map((a) => (
            <a key={a.id} className="card art-row" href={`#/a/${encodeURIComponent(a.id)}`}>
              <div className="row"><span className="kind">{kindLabel(a.kind)}</span><span className="faint small">updated {ago(a.created)}</span></div>
              <div className="art-title">{a.title}</div>
              <div className="small">{a.summary}</div>
              {a.decision && (
                <div className={`small ${a.decision.chosen || PLAN_PAGES.has(a.kind) ? "faint" : "art-ask"}`}>
                  {a.decision.chosen ? `Decided: ${a.decision.chosen}` : PLAN_PAGES.has(a.kind) ? PLAN_NOTE : `Needs you: ${a.decision.question}`}
                </div>
              )}
            </a>
          ))}
        </div>
      )}
    </div>
  );
}

function ArtifactView({ id }: { id: string }) {
  const { sid, savedArtifact } = useApp();
  const { artifact: a, error: err } = useArtifact(id);
  const [note, setNote] = useState("");

  if (err) return <div className="card"><Empty title="Not found">{err}</Empty></div>;
  if (!a) return <div className="faint">Loading…</div>;

  if (a.kind === "canonical_plan" && a.session_id) return <PlanView sid={a.session_id} />;
  if (a.kind === "experiment" && a.source.startsWith("job:")) return <JobDetail id={a.source.slice(4)} />;

  const decide = async (option: string) => {
    try {
      savedArtifact(await decideArtifact(id, option, note, sid));
      setNote("");
      toast(!option ? "Sent to the agent." : sid ? `Decided: ${option}. Sent to the agent.` : `Decided: ${option}.`);
    } catch (e) { toastError(e); }
  };

  return (
    <article className="artifact">
      <div className="art-tools">
        <span className="grow" />
        <a className="btn sm ghost" href={withDir(`/api/artifacts/${encodeURIComponent(a.id)}/html`)} target="_blank" rel="noreferrer">Open in a new tab</a>
      </div>
      <ArtifactFrame id={a.id} version={a.version} />
      {a.links.length > 0 && (
        <p className="small faint">Built on: {a.links.map((l, i) => (
          <span key={l}>{i ? ", " : ""}<a href={`#/a/${encodeURIComponent(l)}`}>{l}</a></span>))}</p>
      )}
      {a.decision && (
        <div className="card card-pad art-decision">
          <b>{a.decision.question}</b>
          {a.decision.chosen ? (
            <p>Decided: <b>{a.decision.chosen}</b>
              {a.decision.note ? ` (${a.decision.note})` : ""} <span className="faint">{ago(a.decision.at)}</span></p>
          ) : PLAN_PAGES.has(a.kind) ? (
            <p className="faint">{PLAN_NOTE}</p>
          ) : (
            <>
              <input className="input" placeholder="or answer in your own words, then Enter" value={note}
                onChange={(e) => setNote(e.target.value)} style={{ margin: "10px 0" }}
                onKeyDown={(e) => { if (e.key === "Enter" && note.trim()) { e.preventDefault(); decide(""); } }} />
              <p className="faint small" style={{ margin: "0 0 8px" }}>Enter sends it as your answer; with an option below, it goes along as a note.</p>
              <div className="row" style={{ flexWrap: "wrap" }}>
                {a.decision.options.map((o, i) => (
                  <button key={o} className={`btn ${i === 0 ? "primary" : ""}`} onClick={() => decide(o)}>{optionLabel(a.decision!, o, i)}</button>
                ))}
              </div>
            </>
          )}
        </div>
      )}
    </article>
  );
}

/** The artifact's page as the server draws it (the same page that is shared), in a frame that can run
 *  nothing and load nothing from outside, sized to its content. */
function ArtifactFrame({ id, version }: { id: string; version: number }) {
  const ref = useRef<HTMLIFrameElement>(null);
  const [height, setHeight] = useState(600);
  useEffect(() => {
    const f = ref.current;
    if (!f) return;
    let ro: ResizeObserver | null = null;
    const fit = () => {
      const doc = f.contentDocument;
      if (!doc?.documentElement) return;
      setHeight(Math.max(200, doc.documentElement.scrollHeight));
      ro?.disconnect();
      ro = new ResizeObserver(() => setHeight(Math.max(200, doc.documentElement.scrollHeight)));
      ro.observe(doc.body);
    };
    f.addEventListener("load", fit);
    return () => { f.removeEventListener("load", fit); ro?.disconnect(); };
  }, [id, version]);
  return (
    <iframe ref={ref} key={`${id}@${version}`} className="art-frame" title={id} style={{ height }}
      sandbox="allow-same-origin allow-popups allow-popups-to-escape-sandbox"
      src={withDir(`/api/artifacts/${encodeURIComponent(id)}/html?embed=1&version=${version}`)} />
  );
}
