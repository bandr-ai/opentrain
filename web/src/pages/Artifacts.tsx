import { PlanView } from "./Plan";
import { JobDetail } from "./Jobs";
import { Ref, useEffect, useRef, useState } from "react";
import { api, ApiError, withDir } from "../api";
import { useResource } from "../useResource";
import { ago, Empty, money, toast, toastError } from "../ui";
import { go, PLAN_PAGES, useApp } from "../App";
import { RecipeVersionBadge, RecipeVersionBar } from "./RecipeVersions";

// Artifacts: the pages that lead the work. Each one shows evidence for one step; a few ask the one
// thing that is the person's to decide (spending on a plan, what goes live).
//   #/a           every artifact, newest first
//   #/a/<id>      one artifact (its latest version), its decision, its links · #/a/<id>?v=<n> that version

type Decision = {
  question: string; options: string[]; chosen?: string; note?: string; at?: string; by?: string;
  approves?: { needs: string[]; cost_usd: number } | null;
};

/** The go-ahead button says what it approves: "Run it (about $0.65)". */
const optionLabel = (d: Decision, o: string, i: number) =>
  i === 0 && d.approves?.cost_usd ? `${o} (about ${money(d.approves.cost_usd)})` : o === "Not yet: keep improving" ? "Not yet" : o;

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
const kindLabel = (k: string) => KIND[k] || (k.charAt(0).toUpperCase() + k.slice(1)).replace(/_/g, " ");

/** The tools whose result is an artifact; the chat shows it as a card and opens it. */
const ARTIFACT_TOOLS = new Set(["data_card", "eval_comparison", "artifact_make"]);

/** The artifact id in such a tool's result, if it finished. */
export function artifactIdOf(tool: { name: string; state: string; output?: string }): string | null {
  if (!ARTIFACT_TOOLS.has(tool.name) || tool.state !== "completed" || !tool.output) return null;
  try { return JSON.parse(tool.output).id || null; } catch { return (tool.output.match(/"id":\s*"([^"]+)"/) || [])[1] || null; }
}

/** What an older plan page says instead of asking: plans are approved on the chat's live plan now. */
const PLAN_NOTE = "Plans are approved in the chat's Live tab, step by step.";

/** Record a decision and hand it to the agent's conversation, so the work goes on from there. `version` is the
 *  version on screen: if the page changed since, the server refuses (409) instead of deciding the new one blind. */
async function decideArtifact(id: string, option: string, note: string, sid: string | null,
  version?: number): Promise<Artifact> {
  const a = await api.post<Artifact>(`/api/artifacts/${encodeURIComponent(id)}/decide`,
    { option, note, ...(version ? { version } : {}) });
  const d = a.decision;
  const go = d?.approves && option === d.options[0]
    ? ` This approves the whole plan (${d.approves.needs.join(", ")}${d.approves.cost_usd ? `, up to about ${money(d.approves.cost_usd)}` : ""}): do all of it now without asking again.`
    : "";
  if (sid) {
    const said = option ? `${option}.${note ? ` ${note}` : ""}` : `They answered in their own words instead of picking an option: ${note}`;
    await api.post(`/api/session/${sid}/prompt`, {
      text: `${d?.question} ${said}${go} (decided on ${a.title}, #/a/${a.id})`, decided: true, said: option ? said : note,
    }).catch(() => toast("Decision saved; the agent will see it next time it looks."));
  }
  return a;
}

/** The page changed after it was opened: the decision was refused, and the page now shows the latest version. */
const isStale = (e: unknown) => e instanceof ApiError && e.status === 409;

/** One decision at a time, sent with the version on screen: the clicked button shows it is sending at once and
 *  every option waits; an error puts them back, and a refused stale decision says the page changed. */
function useDecide(a: Artifact | null, owner?: string) {
  const { sid, savedArtifact, reloadArtifacts } = useApp();
  const [pending, setPending] = useState<string | null>(null);
  const [stale, setStale] = useState<number | null>(null); // the version the refused decision was made on
  const decide = async (option: string, note: string): Promise<boolean> => {
    if (!a || pending !== null) return false;
    setPending(option);
    setStale(null);
    try {
      savedArtifact(await decideArtifact(a.id, option, note, owner ?? sid, a.version));
      return true;
    } catch (e) {
      if (isStale(e)) { setStale(a.version); reloadArtifacts(); } else toastError(e);
      return false;
    } finally { setPending(null); }
  };
  return { decide, pending, stale: stale !== null && a ? { seen: stale, now: a.version } : null };
}

function StaleNote({ seen, now }: { seen: number; now: number }) {
  return (
    <p className="small art-stale" role="alert">
      {now > seen
        ? <>This page changed while you were deciding: you read version {seen}, it is now version {now}. Nothing was decided. Read the update, then choose again.</>
        : <>This page changed while you were deciding, so nothing was decided. Loading the current version…</>}
    </p>
  );
}

/** The same pending decision can be answered from home or its chat. */
export function PendingDecision({ page, chat }: { page: Artifact; chat?: string }) {
  const { decide, pending, stale } = useDecide(page, page.session_id);
  const [confirmVersion, setConfirmVersion] = useState<number | null>(null);
  const d = page.decision;
  if (!d || d.chosen) return null;
  const confirming = confirmVersion === page.version && !!d.approves;
  const review = "#/a/" + encodeURIComponent(page.id);
  const busy = pending !== null;
  const submit = async (option: string) => {
    await decide(option, "");
    setConfirmVersion(null);
  };
  return <section className="decision-pin" aria-label={d.question}>
    <div className="decision-heading">
      <h2>{d.question}</h2>
      <a href={review}>{page.kind === "eval_comparison" ? "Compare" : "Details"} ↗</a>
    </div>
    {chat && page.session_id && <a className="decision-chat" href={"#/c/" + encodeURIComponent(page.session_id)}>{chat}</a>}
    {page.summary && <p>{page.summary}</p>}
    {stale && <StaleNote {...stale} />}
    {confirming && d.approves ? <>
      <p role="status">{d.approves.needs.length === 1 && d.approves.needs[0] === "promote"
        ? "Allow the agent to promote this model?"
        : "Approve the plan for " + d.approves.needs.join(", ") + "?"}</p>
      <div className="decision-actions">
        <button className="btn sm" disabled={busy} onClick={() => setConfirmVersion(null)}>Cancel</button>
        <button className="btn sm primary" disabled={busy} onClick={() => submit(d.options[0])}>
          {busy ? "Saving…" : "Confirm " + optionLabel(d, d.options[0], 0)}
        </button>
      </div>
    </> : <div className="decision-actions">
      {d.options.map((option, i) => <button key={option} className="btn sm" disabled={busy}
        onClick={() => i === 0 && d.approves ? setConfirmVersion(page.version) : submit(option)}>
        {pending === option ? "Saving…" : optionLabel(d, option, i)}
      </button>)}
    </div>}
  </section>;
}

/** An artifact as a card in the conversation: what it is, its decision as buttons, a link to open it. */
export function ArtifactInline({ id }: { id: string }) {
  const a = useArtifact(id).artifact;
  const { decide, pending, stale } = useDecide(a);
  if (!a) return null;
  const d = a.decision;
  const asks = d && !d.chosen && !PLAN_PAGES.has(a.kind);
  return (
    <div className="card card-pad art-inline">
      <div><span className="kind">{kindLabel(a.kind)}</span></div>
      <a className="art-title" href={`#/a/${encodeURIComponent(a.id)}`}>{a.title}</a>
      {a.summary && <div className="small">{a.summary}</div>}
      {d && d.chosen && <div className="small faint">Decided: {d.chosen}</div>}
      {d && !d.chosen && !asks && <div className="small faint">{PLAN_NOTE}</div>}
      {d && asks && (
        <div className="row art-inline-ask">
          <span className="small">{d.question}</span>
          {d.options.map((o, i) => (
            <button key={o} disabled={pending !== null} aria-busy={pending === o} className={`btn sm ${i === 0 ? "primary" : ""}`}
              onClick={() => decide(o, "")}>{pending === o && <span className="spinner" />}{optionLabel(d, o, i)}</button>
          ))}
        </div>
      )}
      {stale && <StaleNote {...stale} />}
      <div className="art-inline-open"><a className="small" href={`#/a/${encodeURIComponent(a.id)}`}>Open page</a></div>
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

/** Newest first, deterministically: by creation instant, then version, then id. */
const newest = (a: Artifact, b: Artifact) =>
  (Date.parse(b.created) || 0) - (Date.parse(a.created) || 0) || b.version - a.version || (b.id > a.id ? 1 : b.id < a.id ? -1 : 0);

/** The pages this chat's agent put in one of its tabs, newest first, each kept current in place. */
export function TabPages({ sid, tab }: { sid: string; tab: string }) {
  const { artifacts } = useApp();
  const mine = (artifacts || []).filter((a) => a.session_id === sid && a.tab === tab).sort(newest);
  if (!mine.length) return null;
  return <>{mine.map((a) => <section key={a.id} className="now-card tab-page"><ArtifactView key={a.id} id={a.id} /></section>)}</>;
}

/** Live's pages: the agent's notes (its newest page in the Live tab that is not a decision), the recipe, and the
 *  rest, older pages and decision pages, listed under them. The recipe is filed again whenever a run differs from
 *  it, so it takes the main place only while the agent has written nothing else: saving it never hides the notes. */
export function livePages(artifacts: Artifact[] | null, sid: string): { main: Artifact | null; recipe: Artifact | null; earlier: Artifact[] } {
  const mine = (artifacts || []).filter((a) => a.session_id === sid && a.tab === "live").sort(newest);
  const pages = mine.filter((a) => !a.decision);
  const filed = pages.find((a) => a.kind === "recipe_design") ?? null;
  const main = pages.find((a) => a.kind !== "recipe_design") ?? filed;
  const recipe = filed === main ? null : filed;
  return { main, recipe, earlier: mine.filter((a) => a !== main && a !== recipe) };
}

/** The main document on Live, drawn without a frame around it: its title in the app's own type with a small
 *  action to open it on its own, then the page. `shown` is the version on screen, which may lag the newest one
 *  while the reader is further down (Live offers "New findings" instead of moving the page under them). */
export function LiveDocument({ shown, headRef, folded, inUse, behind = 0 }: { shown: Artifact; headRef?: Ref<HTMLHeadingElement>; folded?: boolean;
  /** folded: whether a run is using this recipe now */ inUse?: boolean;
  /** how many jobs ended after the page was written: it cannot know about them, and says so */ behind?: number }) {
  // A recipe already in use (its run is going) is folded to one line under the run: open it to read it again.
  if (folded) return (
    <details className="live-doc live-doc-folded live-disclosure" aria-label={shown.title}>
      <summary>
        <span className="live-caption">{inUse ? "Recipe in use" : "Recipe"}</span>
        <span className="live-action"><span>View recipe</span><span>Hide recipe</span></span>
        <span className="live-preview">{shown.title}</span>
      </summary>
      <div className="live-doc-body">
        <DocHead a={shown} headRef={headRef} compact />
        <ArtifactFrame id={shown.id} version={shown.version} title={shown.title} />
      </div>
    </details>
  );
  return (
    <article className="live-doc" aria-label={shown.title}>
      <DocHead a={shown} headRef={headRef} compact={shown.kind === "recipe_design"} />
      {behind > 0 && <p className="live-behind" role="note">Written before {behind === 1 ? "the latest result" : `the latest ${behind} results`} above.</p>}
      <ArtifactFrame id={shown.id} version={shown.version} title={shown.title} />
    </article>
  );
}

/** Older pages of this chat's Live tab, one line each: title and when it last changed. */
export function EarlierPages({ pages }: { pages: Artifact[] }) {
  if (!pages.length) return null;
  return (
    <section className="live-earlier" aria-label="Earlier pages">
      <h3 className="live-k">Earlier pages</h3>
      <ul>
        {pages.map((a) => (
          <li key={a.id}><a href={`#/a/${encodeURIComponent(a.id)}`}>
            <span className="live-earlier-t">{a.title}</span>
            {a.decision && !a.decision.chosen && !PLAN_PAGES.has(a.kind) && <span className="live-earlier-ask">Needs your decision</span>}
            <span className="live-earlier-at">{ago(a.created)}</span>
          </a></li>
        ))}
      </ul>
    </section>
  );
}

/** A page's heading as the app draws it: kind and time, the title, and opening it in a new tab as a quiet action. */
function DocHead({ a, headRef, old, compact }: { a: Artifact; headRef?: Ref<HTMLHeadingElement>; old?: boolean; compact?: boolean }) {
  const recipe = a.kind === "recipe_design";
  return (
    <header className={`doc-head${compact ? " compact" : ""}`}>
      <div className="doc-meta">
        {recipe && compact && <RecipeVersionBadge page={a.id} at={a.version} />}
        <span>{kindLabel(a.kind)}{!recipe && a.version > 1 ? ` · version ${a.version}` : ""} · {old ? "saved" : "updated"} {ago(a.created)}</span>
        <a className="doc-open" href={withDir(`/api/artifacts/${encodeURIComponent(a.id)}/html${old ? `?version=${a.version}` : ""}`)} target="_blank" rel="noreferrer"
          aria-label={`Open “${a.title}” in a new tab`} title="Open in a new tab">Open ↗</a>
      </div>
      <h2 className="doc-title" ref={headRef} tabIndex={-1}>{a.title}</h2>
    </header>
  );
}

export default function Artifacts({ id }: { id?: string }) {
  // keyed by the page, so a note typed on one page is never sent with another page's decision.
  // `<id>?v=<n>` opens that version of the page (a recipe as it was filed), not the newest.
  const [page, query] = (id || "").split("?");
  const v = Number(new URLSearchParams(query || "").get("v")) || undefined;
  return page ? <ArtifactView key={id} id={page} at={v} /> : <ArtifactList />;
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
      <div className="row art-list-head">
        <h2>Artifacts</h2>
        <span className="grow" />
        <button className="btn" disabled={busy} onClick={makeCard}>{busy ? "Reading your data…" : "Make the data card"}</button>
      </div>
      {list === null ? <div className="faint">Loading…</div> : list.length === 0 ? (
        <div className="card"><Empty title="No pages yet">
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

function ArtifactView({ id, at }: { id: string; at?: number }) {
  const { sid } = useApp();
  const { artifact: a, error: err } = useArtifact(id);
  const [note, setNote] = useState("");
  const { decide: send, pending, stale } = useDecide(a);
  // an older version, as it was saved: its own title, version and date for the header
  const then = useResource<Artifact>(at ? `/api/artifacts/${encodeURIComponent(id)}?version=${at}` : null).data;

  if (err) return <div className="card"><Empty title="Not found">{err}</Empty></div>;
  if (!a) return <div className="faint">Loading…</div>;

  if (a.kind === "canonical_plan" && a.session_id) return <PlanView sid={a.session_id} />;
  if (a.kind === "experiment" && a.source.startsWith("job:")) return <JobDetail id={a.source.slice(4)} />;

  const decide = async (option: string) => {
    if (!(await send(option, note))) return; // the note stays for another try
    setNote("");
    toast(!option ? "Sent to the agent." : sid ? `Decided: ${option}. Sent to the agent.` : `Decided: ${option}.`);
  };

  const old = at && at < a.version ? at : undefined;
  return (
    <article className="artifact">
      <DocHead a={then && old ? then : a} old={!!(then && old)} />
      {a.kind === "recipe_design" && <RecipeVersionBar page={a.id} at={old || a.version} latest={a.version} />}
      {old && a.kind !== "recipe_design" && (
        <div className="card card-pad art-old">
          This is the page as it was at version {old}. <a href={`#/a/${encodeURIComponent(a.id)}`}>Open the current version</a>
        </div>
      )}
      <ArtifactFrame key={old || a.version} id={a.id} version={old || a.version} title={a.title} />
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
              <input className="input art-note" placeholder="or answer in your own words, then Enter" value={note}
                onChange={(e) => setNote(e.target.value)} readOnly={pending !== null}
                onKeyDown={(e) => { if (e.key === "Enter" && note.trim()) { e.preventDefault(); decide(""); } }} />
              <p className="faint small art-note-hint">Enter to reply, or choose an option to include your note.</p>
              <div className="row art-options">
                {a.decision.options.map((o, i) => (
                  <button key={o} className={`btn ${i === 0 ? "primary" : ""}`} disabled={pending !== null} aria-busy={pending === o}
                    onClick={() => decide(o)}>{pending === o && <span className="spinner" />}{optionLabel(a.decision!, o, i)}</button>
                ))}
              </div>
              {stale && <StaleNote {...stale} />}
            </>
          )}
        </div>
      )}
    </article>
  );
}

/** The artifact's page as the server draws it (the same page that is shared), in a frame that can run
 *  nothing and load nothing from outside, sized to its content. A new version loads into the same frame: the
 *  old page stays on screen until the new one has loaded, and the frame keeps its height until the new page
 *  is measured, so an update never flashes blank or makes the panel jump. */
function ArtifactFrame({ id, version, title }: { id: string; version: number; title: string }) {
  const ref = useRef<HTMLIFrameElement>(null);
  const [height, setHeight] = useState(0);
  useEffect(() => {
    const f = ref.current;
    if (!f) return;
    let ro: ResizeObserver | null = null;
    const fit = () => {
      ro?.disconnect();
      const doc = f.contentDocument;
      if (!doc?.documentElement || !doc.body) return;
      // the body's own height: the document's scrollHeight is never less than the frame, so it could not shrink
      const measure = () => setHeight(Math.max(48, Math.ceil(doc.body.getBoundingClientRect().height)));
      measure();
      ro = new ResizeObserver(measure);
      ro.observe(doc.body);
    };
    f.addEventListener("load", fit);
    return () => { f.removeEventListener("load", fit); ro?.disconnect(); };
  }, []);
  return (
    <iframe ref={ref} className={`art-frame${height ? "" : " loading"}`} title={title} style={{ height: height || 320 }}
      sandbox="allow-same-origin allow-popups allow-popups-to-escape-sandbox"
      src={withDir(`/api/artifacts/${encodeURIComponent(id)}/html?embed=1&version=${version}`)} />
  );
}
