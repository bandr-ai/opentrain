import { measured } from "./Experiment";
import { Fragment, ReactNode, RefObject, useEffect, useRef, useState } from "react";
import { api, events, Job, Message, Permission, Proposal, Question } from "../api";
import { useApp } from "../App";
import { ago, dur, toastError, useNow } from "../ui";
import { useResource } from "../useResource";
import { LiveLog } from "./LiveLog";
import { LiveRun } from "./LiveRun";
import { Artifact, EarlierPages, LiveDocument, livePages } from "./Artifacts";
import { groupSteps, planPending, PlanView, Station, stationOf, usePlan } from "./Plan";
import { ThisRun } from "./Recipes";
import { RecipeDesignLive } from "./RecipeLive";

// Live views, so nobody has to ask the agent "how is it going". Everything here updates from server events.
//   ChatLive       one chat: what it is doing this minute, its jobs with live curves, what waits for you

export type Step = { id: string; name: string; title: string; label?: string; error?: string; state: string; at: number; output?: string };

const ACTION: Record<string, string> = {
  traces_scan: "Find sessions", traces_import: "Import sessions", tasks_mine: "Mine tasks",
  tasks_from_history: "Build tasks from commits", eval_request: "Start evaluation", dataset_train: "Start training",
  job_wait: "Wait for job", data_card: "Summarize data", artifact_make: "Update findings", propose: "Propose a step",
  question: "Ask for input", read: "Read file", bash: "Run command", grep: "Search files", status: "Check project",
  backends: "Check compute options", students: "Check model fit", train_estimate: "Estimate training cost",
  tasks_list: "List tasks", themes_set: "Group failures", themes_choose: "Choose a focus",
  moments: "Inspect failures", traces: "Review sessions", skill: "Read instructions", students_list: "List models",
};

/** The chat's recent steps, live: loaded per chat (and again on reconnect), then kept up by part events. With
 *  them, how the chat's latest agent turn ended (the message's `finish`, e.g. "interrupted"), so a turn cut off
 *  mid-step is known from the record, not guessed from an error's wording. */
export function useSteps(sid: string, keep = 10): { steps: Step[]; finish?: string } {
  const history = useResource<Message[]>(`/api/session/${sid}/message`);
  const [steps, setSteps] = useState<{ sid: string; list: Step[] }>({ sid, list: [] });
  const [finish, setFinish] = useState<{ sid: string; v?: string }>({ sid });
  useEffect(() => {
    if (!history.data) return;
    const lastUser = history.data.map((m) => m.role).lastIndexOf("user");
    const list = history.data.slice(lastUser + 1).flatMap((m) => m.parts.filter((p) => p.tool).map((p) => ({ ...toStep(p.id, p.tool!, p.tool?.time?.start || m.time?.created),
      output: typeof p.tool?.metadata?.output === "string" ? (p.tool.metadata.output as string) : undefined }))).slice(-keep);
    setSteps({ sid, list });
    setFinish({ sid, v: [...history.data].reverse().find((m) => m.role === "assistant")?.finish });
  }, [sid, history.data, keep]);
  useEffect(() => events.on((e) => {
    const d = e.data || {};
    if (d.session_id === sid && e.type === "message.created") {
      if (d.role === "user") setSteps({ sid, list: [] });
      if (d.role === "assistant" || d.role === "user") setFinish({ sid });
    }
    if (d.session_id === sid && e.type === "message.updated" && typeof d.finish === "string") setFinish({ sid, v: d.finish });
  }), [sid]);
  useEffect(() => events.on((e) => {
    const d = e.data || {};
    if ((e.type !== "part.created" && e.type !== "part.updated") || !d.tool) return;
    // an update carries only what changed: merge it into the step it belongs to
    setSteps((cur) => {
      if (cur.sid !== sid) return cur;
      const ss = cur.list;
      const i = ss.findIndex((x) => x.id === d.id);
      if (i >= 0) {
        const n = [...ss];
        const t = d.tool.name || d.tool.title ? toStep(d.id, { ...d.tool, name: d.tool.name || ss[i].name }) : null;
        n[i] = { ...ss[i], state: d.tool.error ? "error" : d.tool.state || ss[i].state, error: d.tool.error || ss[i].error,
          title: t ? t.title : ss[i].title, label: t ? t.label : ss[i].label,
          output: typeof d.tool.metadata?.output === "string" ? d.tool.metadata.output : ss[i].output };
        return { sid, list: n };
      }
      if (d.session_id !== sid || !d.tool.name) return cur;
      return { sid, list: [...ss, toStep(d.id, d.tool, e.time)].slice(-keep) };
    });
  }), [sid, keep]);
  return { steps: steps.sid === sid ? steps.list : [], finish: finish.sid === sid ? finish.v : undefined };
}

type ChatAsks = { q: Question[]; p: Proposal[]; perms: Permission[] };

/** The version of Live's main document on screen. A newer version is applied at once while the reader is at the
 *  top of the panel; further down it waits (the page never moves under them) and `pending` says one is ready.
 *  Scrolling back to the top, or `apply`, shows it. Equal or older versions are ignored. */
function useHeldDoc(latest: Artifact | null, root: RefObject<HTMLElement | null>) {
  const [shown, setShown] = useState<Artifact | null>(latest);
  const want = useRef(latest);
  want.current = latest;
  const scroller = () => root.current?.closest(".panel-body") as HTMLElement | null;
  const atTop = () => (scroller()?.scrollTop ?? 0) <= 48 && !window.getSelection()?.toString();
  useEffect(() => {
    if (!latest) { setShown(null); return; }
    setShown((cur) => (!cur || cur.id !== latest.id && atTop() || cur.id === latest.id && latest.version > cur.version && atTop()
      ? latest : cur.id === latest.id && latest.version === cur.version ? latest : cur));
  }, [latest]); // eslint-disable-line react-hooks/exhaustive-deps
  const pending = !!latest && !!shown && (latest.id !== shown.id || latest.version > shown.version);
  useEffect(() => {
    const el = scroller();
    if (!pending || !el) return;
    const onScroll = () => { if (atTop()) setShown(want.current); };
    el.addEventListener("scroll", onScroll, { passive: true });
    return () => el.removeEventListener("scroll", onScroll);
  }, [pending]); // eslint-disable-line react-hooks/exhaustive-deps
  return { shown, pending, apply: () => setShown(want.current) };
}

type Release = { state: string; at?: number; evidence?: string };
const releaseOf = (j: Job) => (j as Job & { release?: Release }).release;

const DOING_KIND: Record<string, string> = { train: "Training", eval: "Scoring", sample: "Practice attempts", mine: "Making tasks",
  generate: "Making practice bugs", prove: "Checking tasks in Docker", import: "Importing sessions", rewrite: "Rewriting tasks" };

/** The jobs that ended, newest first, split into the few to show and the rest. A subagent's own job (a review, a
 *  search) is shown only when it failed or nothing else ran: it must not push a run's result out of sight. */
function endedJobs(jobs: Job[]): { shown: Job[]; rest: Job[] } {
  const ended = jobs.filter((j) => j.state !== "running").sort((a, b) => (b.time?.ended || 0) - (a.time?.ended || 0));
  const work = ended.filter((j) => j.kind !== "subagent" || j.state === "failed");
  const shown = (work.length ? work : ended).slice(0, 3);
  return { shown, rest: ended.filter((j) => !shown.includes(j)) };
}

/** One chat, live: the panel beside its conversation. Every fact here (the plan, what runs, how it ended, whether it
 *  still moves) is the app's own record, in an order the app decides, so it is right even when the agent writes
 *  nothing. Top to bottom: what waits on you, what is happening, how the latest jobs ended, then the agent's notes. */
export function ChatLive({ sid, onPlan }: { sid: string; onPlan?: () => void }) {
  const { jobs, busy, open, asks: all, artifacts, sessions } = useApp();
  const { steps, finish } = useSteps(sid);
  const asks: ChatAsks = {
    q: all.questions.filter((q) => q.session_id === sid),
    p: all.proposals.filter((p) => p.session_id === sid),
    perms: all.permissions.filter((p) => p.session_id === sid),
  };
  const pages = open.filter((a) => a.session_id === sid);
  const own = new Set([sid, ...sessions.filter((s) => s.parent_id === sid).map((s) => s.id)]); // its subagents' jobs too
  const mine = jobs.filter((j) => j.session_id && own.has(j.session_id));
  const running = mine.filter((j) => j.state === "running");
  const { shown: done, rest: earlierJobs } = endedJobs(mine);
  const { plan } = usePlan(sid);
  const agent = busy[sid] ?? sessions.find((s) => s.id === sid)?.status;
  const working = !!agent && agent !== "idle" && agent !== "waiting";
  const waiting = asks.q.length + asks.p.length + asks.perms.length + pages.length > 0;
  // A plan waiting for the person's click, first time or after a revision: Live shows it with its Approve
  // button whenever it waits, since nothing past the approved steps runs until it is approved.
  const pendingPlan = planPending(plan);
  const firstApproval = pendingPlan && !plan.steps.some((s) => s.job_id);
  const groups = plan ? groupSteps(plan.steps) : [];
  const stations = groups.map(({ step }) => ({
    id: step.id, label: step.label, state: step.state === "cancelled" ? "failed" as const : stationOf(step),
    parallel: step.parallel_group, cancelled: step.state === "cancelled",
  }));
  const at = stations.findIndex((x) => x.state === "running");
  const finished = stations.length > 0 && at < 0 && !stations.some((x) => x.state === "todo");

  const root = useRef<HTMLDivElement>(null);
  const { main, recipe, earlier } = livePages(artifacts, sid);
  const doc = useHeldDoc(main, root);
  const head = useRef<HTMLHeadingElement>(null);
  const showNew = () => { // the newest version, and the reader taken to its headline
    doc.apply();
    requestAnimationFrame(() => { head.current?.scrollIntoView({ block: "start" }); head.current?.focus({ preventScroll: true }); });
  };
  const cut = !working && agent !== "waiting" && finish === "interrupted";
  // the recipe agent works in its own chat: while it designs, its real steps are this chat's status
  const designing = sessions.filter((s) => s.parent_id === sid && s.agent === "recipe")
    .find((s) => { const st = busy[s.id] ?? s.status; return !!st && st !== "idle"; });
  const lastEnd = Math.max(0, ...mine.map((j) => j.time?.ended || 0));

  // Keep the current work above the last published finding.
  let status: ReactNode = null;
  if (designing) status = <RecipeDesignLive sid={designing.id} />;
  else if (cut || (working && !running.length && !waiting && !pendingPlan)) status = <DoingNow sid={sid} steps={steps} working={working} cut={cut} />;
  else if (running.length) {
    const j = running[0];
    status = <p className="live-status"><span className="live-dot on" aria-hidden="true" />
      <span className="live-status-what"><b>{DOING_KIND[j.kind] || "Running"}</b>{j.progress != null && ` · ${Math.round(j.progress * 100)}%`}
        {running.length > 1 && ` · ${running.length} jobs in parallel`}</span></p>;
  } else if (finished) {
    const failed = stations.filter((x) => x.state === "failed").length;
    status = <p className="live-status"><span className="live-dot" aria-hidden="true" />
      <span className="live-status-what"><b>{failed ? `Stopped · ${failed} step${failed > 1 ? "s" : ""} incomplete` : "Finished"}</b>
        {` · ${stations.filter((x) => x.state === "done").length} of ${stations.length} steps ran`}</span>
      <span className="live-status-side">{lastEnd > 0 && `${ago(lastEnd)} · `}
        {onPlan ? <button className="link-ish live-plan-link" onClick={onPlan}>Plan ↗</button> : null}</span></p>;
  }
  const showPlan = !pendingPlan && !finished && stations.length > 0;
  const recent = steps.filter((s) => s.state === "completed" || s.state === "error").slice(-3);
  const evidence = running.length > 0 || done.length > 0 || showPlan;
  const empty = !recent.length && !status && !waiting && !pendingPlan && !doc.shown && !evidence;

  return (
    <div className="now live-view live-panel" ref={root}>
      {doc.pending && <div className="live-new-wrap"><button className="live-new" onClick={showNew}>New findings ↑</button></div>}
      {pendingPlan && <PlanView sid={sid} />}
      {!firstApproval && waiting && <Waiting page={asks.q.length + asks.p.length + asks.perms.length ? undefined : pages[0]} />}
      {status}
      {showPlan && <PlanMap stations={stations} active={at} onPlan={onPlan} />}
      {running.length > 0 && <section className="live-evidence" aria-label="Current work">
        {running.map((j) => <LiveRun key={j.id} job={j} />)}
      </section>}
      {mine.length > 0 && <LiveLog jobs={mine}><ThisRun sid={sid} /></LiveLog>}
      {done.length > 0 && <section className="live-results" aria-label="Results">
        <h3 className="live-k">{finished ? "Results" : "Latest results"}</h3>
        {done.map((j) => <ResultRow key={j.id} job={j} />)}
        {earlierJobs.length > 0 && <details className="live-older">
          <summary>{earlierJobs.length} earlier{failures(earlierJobs)}</summary>
          {earlierJobs.map((j) => <ResultRow key={j.id} job={j} />)}
        </details>}
      </section>}
      {doc.shown && <LiveDocument shown={doc.shown} headRef={head} inUse
        behind={doc.shown.kind === "recipe_design" ? 0 : endedAfter(mine, doc.shown.created)}
        folded={doc.shown.kind === "recipe_design" && running.length > 0} />}
      {recipe && <LiveDocument shown={recipe} folded inUse={running.length > 0} />}
      {(!working || waiting || pendingPlan || running.length > 0) && recent.length > 0 && <Activity steps={recent} />}
      {empty && <p className="live-empty">No activity yet.</p>}
      <EarlierPages pages={earlier} />
    </div>
  );
}

type PlanNode = Station & { parallel?: string; cancelled: boolean };

/** A declared group describes intent. Jobs running together are direct evidence. */
function PlanMap({ stations, active, onPlan }: { stations: PlanNode[]; active: number; onPlan?: () => void }) {
  const rows: PlanNode[][] = [];
  for (const step of stations) {
    const last = rows[rows.length - 1];
    if (step.parallel && last?.[0].parallel === step.parallel) last.push(step);
    else rows.push([step]);
  }
  const running = stations.filter((s) => s.state === "running");
  const index = active >= 0 ? active : stations.findIndex((s) => s.state === "todo");
  const concurrent = running.length > 1;
  const focus = rows.findIndex((row) => row.includes(stations[index]));
  const start = Math.max(0, Math.min(focus - 1, rows.length - 3));
  const visible = concurrent ? [running] : rows.slice(start, start + 3);
  return (
    <section className="work-map" aria-label="Plan progress">
      <div className="work-caption">
        <span>{concurrent ? `${running.length} steps running in parallel` :
          `${active >= 0 ? "In progress" : "Planned"} · Step ${index + 1} of ${stations.length}`}</span>
        {onPlan && <button className="link-ish" onClick={onPlan}>Full plan ↗</button>}
      </div>
      <div className="work-path">
        {visible.map((row, i) => (
          <Fragment key={row[0].id}>
            {i > 0 && <span className="work-arrow" aria-hidden="true" />}
            {row.length > 1 && !concurrent && <span className="branch-label">Planned in parallel</span>}
            <div className="work-branches">
              {row.map((s) => (
                <div key={s.id} className={`work-node st-${s.state}`}>
                  <button onClick={onPlan}>
                    <small>{stations.indexOf(s) + 1} · {s.cancelled ? "cancelled" : STATION_WORD[s.state]}</small>
                    <strong>{s.label}</strong>
                  </button>
                </div>
              ))}
            </div>
          </Fragment>
        ))}
      </div>
    </section>
  );
}

const STATION_WORD: Record<Station["state"], string> = { done: "done", failed: "failed", running: "running", todo: "planned", skipped: "dropped" };

const failures = (jobs: Job[]) => {
  const n = jobs.filter((j) => j.state === "failed").length;
  return n ? ` · ${n} failed` : "";
};

/** How many runs ended after a page was written (a subagent's job is not news the page has to carry). */
function endedAfter(jobs: Job[], written: string): number {
  const at = Date.parse(written) / 1000;
  return at ? jobs.filter((j) => j.kind !== "subagent" && j.state !== "running" && (j.time?.ended || 0) > at).length : 0;
}

/** What a finished job came to. One that stopped partway says so before what it had measured by then. */
function outcomeOf(j: Job, m: ReturnType<typeof measured>): string {
  const cut = j.state === "failed" ? "failed" : j.state === "cancelled" ? "stopped" : null;
  if (m && m.graded) return `${cut ? `${cut} partway · ` : ""}${m.passed} of ${m.graded} passed`;
  if (cut) return cut === "failed" && (j.kind === "eval" || j.kind === "sample") ? "failed before measuring anything" : cut;
  return j.kind === "train" ? "training finished" : "finished";
}

/** One finished job: a mark for how it ended, what it measured, and a link to its log. */
function ResultRow({ job: j }: { job: Job }) {
  const m = measured(j);
  const mark = j.state === "failed" ? "failed" : j.state === "cancelled" ? "skipped" : "done";
  const pct = m && m.graded ? m.passed / m.graded : null;
  const r = releaseOf(j);
  const rel = !r || r.state === "not_needed" ? null : r.state === "released" ? { text: "machine released", warn: false }
    : r.state === "failed" ? { text: "machine may still be running", warn: true } : { text: "release unconfirmed", warn: true };
  return (
    <a className="live-result" href={`#/jobs/${j.id}`}>
      <span className={`res-dot st-${mark}`} aria-hidden="true">{mark === "failed" ? "✕" : mark === "skipped" ? "–" : "✓"}</span>
      <div><b>{j.title}</b>
        <span>{outcomeOf(j, m)}
          {j.time?.ended ? ` · ${ago(j.time.ended)}` : ""}{rel && <span className={rel.warn ? "live-rel warn" : "live-rel"}> · {rel.text}</span>}</span>
        {j.state === "failed" && j.error && <span className="live-err">{j.error.slice(0, 200)}</span>}</div>
      {pct !== null && <span className="live-meter" aria-hidden="true"><i style={{ width: `${Math.max(pct * 100, 3)}%` }} /></span>}
      <span aria-hidden="true" className="faint">↗</span>
    </a>
  );
}

/** One line saying the chat waits on you, and a jump to where you answer: the question in the chat, or the page
 *  that asks a decision. Nothing of the question itself is repeated here. */
function Waiting({ page }: { page?: Artifact }) {
  const go = () => {
    window.dispatchEvent(new CustomEvent("opentrain:show-chat"));
    setTimeout(() => {
      const ask = document.querySelector(".chat-col .ask");
      ask?.scrollIntoView({ behavior: "smooth", block: "center" });
      (ask?.querySelector("button, input, textarea") as HTMLElement | null)?.focus({ preventScroll: true });
    }, 60);
  };
  return page
    ? <a className="waiting-row" href={`#/a/${encodeURIComponent(page.id)}`}>
      <span className="waiting-what"><b>{page.decision?.question || page.title}</b></span><span>Decide →</span></a>
    : <button className="waiting-row" onClick={go}><b>Reply needed</b><span>Reply →</span></button>;
}

function toStep(id: string, tool: { name?: string; state?: string; title?: string; error?: string }, at?: number): Step {
  const name = tool.name || "step";
  const action = ACTION[name] || name.replace(/_/g, " ");
  const label = (tool.title && tool.title !== tool.name ? tool.title : action).slice(0, 140);
  return { id, name, title: action, label: label[0].toUpperCase() + label.slice(1), error: tool.error,
    state: tool.error ? "error" : tool.state || "pending", at: at || Date.now() / 1000 };
}

/** What the agent is doing this minute, on top of Live, plan or no plan: the step running now and for how long
 *  (its latest output a click away), "Thinking" between steps, or, when the turn was cut off (its message
 *  finished as "interrupted"), that it stopped and a way to carry on. A still dot, no spinner: the time moving
 *  says it is alive. */
function DoingNow({ sid, steps, working, cut }: { sid: string; steps: Step[]; working: boolean; cut: boolean }) {
  const step = [...steps].reverse().find((s) => s.state === "running");
  const last = steps[steps.length - 1];
  const now = useNow(working);
  const [sending, setSending] = useState(false);
  if (cut) {
    const carryOn = async () => {
      setSending(true);
      try { await api.post(`/api/session/${sid}/prompt`, { text: "Carry on from where you stopped.", said: "" }); } catch (e) { toastError(e); }
      finally { setSending(false); }
    };
    return (
      <div className="doing doing-cut live-status">
        <span className="live-dot warn" aria-hidden="true" />
        <span className="doing-what">{last?.state === "error"
          ? <><b>Stopped mid-step</b> · {last.label}</> : <b>The agent stopped before finishing its reply</b>}</span>
        <button className="btn sm" disabled={sending} aria-busy={sending} onClick={carryOn}>{sending ? "Sending…" : "Carry on"}</button>
      </div>
    );
  }
  if (!working) return null;
  const secs = step ? Math.max(0, Math.round(now - step.at)) : 0;
  // Show actual work in this turn. Parallel calls have no implied order.
  const active = steps.filter((s) => s.state === "running" || s.state === "pending");
  if (!steps.length) return <p className="live-status"><span className="live-dot on" />Working…</p>;
  return <Activity steps={active.length ? active : steps.slice(-3)} elapsed={step ? dur(secs) || "just now" : undefined} />;
}

function Activity({ steps, elapsed }: { steps: Step[]; elapsed?: string }) {
  const count = steps.filter((s) => s.state === "running").length;
  const label = count > 1 ? `${count} tools running in parallel` : count ? "Working now" :
    steps.some((s) => s.state === "pending") ? "Queued" : "Recent steps";
  return (
    <section className="work-map" aria-label="Agent activity">
      <div className="work-caption"><span>{label}</span>{elapsed && count === 1 && <span>{elapsed}</span>}</div>
      <div className="activity-steps">
        {steps.map((s) => (
          <details key={s.id}>
            <summary>
              <span className={`activity-mark is-${s.state}`} aria-hidden="true">
                {s.state === "completed" ? "✓" : s.state === "error" ? "×" : "•"}
              </span>
              <span>{s.label}</span><small>{s.state}</small>
            </summary>
            <pre>{s.error || s.output?.trimEnd().split("\n").slice(-8).join("\n") || (s.label !== s.title ? s.title : "No output recorded.")}</pre>
          </details>
        ))}
      </div>
    </section>
  );
}
