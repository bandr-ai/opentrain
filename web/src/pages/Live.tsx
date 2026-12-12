import { measured } from "./Experiment";
import { ReactNode, RefObject, useEffect, useRef, useState } from "react";
import { api, events, Job, Message, Permission, Proposal, Question } from "../api";
import { useApp } from "../App";
import { dur, money, toastError, useNow } from "../ui";
import { useResource } from "../useResource";
import { LoopJob, UsageStrip } from "./LoopLive";
import { LiveLog } from "./LiveLog";
import { LiveRun } from "./LiveRun";
import { Artifact, EarlierPages, LiveDocument, livePages } from "./Artifacts";
import { groupSteps, planPending, PlanView, stationOf, usePlan } from "./Plan";
import { SketchDot, SketchRoute, Station, STATION_FILL } from "../sketch";
import { ThisRun } from "./Recipes";

// Live views, so nobody has to ask the agent "how is it going". Everything here updates from server events.
//   ChatLive       one chat: what it is doing this minute, its jobs with live curves, what waits for you
//   RunningNow     jobs running anywhere in the project, live

type Step = { id: string; name: string; title: string; label?: string; error?: string; state: string; at: number; output?: string };

const VERB: Record<string, string> = {
  traces_scan: "looked for traces", traces_import: "imported traces", tasks_mine: "mined tasks",
  tasks_from_history: "made tasks from commits", eval_request: "started an eval", dataset_train: "started training",
  job_wait: "waited on a job", data_card: "made the data card", artifact_make: "made a page", propose: "proposed a step",
  question: "asked you", read: "read a file", bash: "ran a command", grep: "searched files", status: "checked the project",
  backends: "checked where to train", students: "checked which models fit", train_estimate: "priced the run",
  tasks_list: "listed the tasks", themes_set: "named what went wrong", themes_choose: "picked what to fix",
  moments: "read what went wrong", traces: "read the traces", skill: "read a playbook", students_list: "listed models",
};

/** The chat's recent steps, live: loaded per chat (and again on reconnect), then kept up by part events. With
 *  them, how the chat's latest agent turn ended (the message's `finish`, e.g. "interrupted"), so a turn cut off
 *  mid-step is known from the record, not guessed from an error's wording. */
function useSteps(sid: string): { steps: Step[]; finish?: string } {
  const history = useResource<Message[]>(`/api/session/${sid}/message`);
  const [steps, setSteps] = useState<{ sid: string; list: Step[] }>({ sid, list: [] });
  const [finish, setFinish] = useState<{ sid: string; v?: string }>({ sid });
  useEffect(() => {
    if (!history.data) return;
    const list = history.data.flatMap((m) => m.parts.filter((p) => p.tool).map((p) => ({ ...toStep(p.id, p.tool!, p.tool?.time?.start || m.time?.created),
      output: typeof p.tool?.metadata?.output === "string" ? (p.tool.metadata.output as string) : undefined }))).slice(-10);
    setSteps({ sid, list });
    setFinish({ sid, v: [...history.data].reverse().find((m) => m.role === "assistant")?.finish });
  }, [sid, history.data]);
  useEffect(() => events.on((e) => {
    const d = e.data || {};
    if (d.session_id === sid && e.type === "message.created" && d.role === "assistant") setFinish({ sid });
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
      return { sid, list: [...ss, toStep(d.id, d.tool, e.time)].slice(-10) };
    });
  }), [sid]);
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

/** One chat, live: the panel beside its conversation. Read top to bottom: what is happening, what waits on you, the
 *  current answer (the agent's main page), the evidence the app measures itself, what comes next, then the detail. */
export function ChatLive({ sid, onPlan }: { sid: string; onPlan?: () => void }) {
  const { jobs, busy, open, asks: all, artifacts, board } = useApp();
  const { steps, finish } = useSteps(sid);
  const asks: ChatAsks = {
    q: all.questions.filter((q) => q.session_id === sid),
    p: all.proposals.filter((p) => p.session_id === sid),
    perms: all.permissions.filter((p) => p.session_id === sid),
  };
  const pages = open.filter((a) => a.session_id === sid);
  const mine = jobs.filter((j) => j.session_id === sid);
  const running = mine.filter((j) => j.state === "running");
  const done = mine.filter((j) => j.state !== "running").sort((a, b) => (b.time?.ended || 0) - (a.time?.ended || 0)).slice(0, 3);
  const { plan } = usePlan(sid);
  const agent = busy[sid];
  const working = !!agent && agent !== "idle" && agent !== "waiting";
  const waiting = asks.q.length + asks.p.length + asks.perms.length + pages.length > 0;
  const firstApproval = planPending(plan) && !plan.steps.some((s) => s.job_id);
  const groups = plan ? groupSteps(plan.steps) : [];
  const stations: Station[] = groups.map((g) => ({ id: g.step.id, label: g.step.label, state: stationOf(g.step) }));
  const at = stations.findIndex((x) => x.state === "running");
  const open_ = at >= 0 ? at : stations.findIndex((x) => x.state === "todo" || x.state === "failed");
  const finished = stations.length > 0 && open_ < 0; // every step ran (or was dropped)
  const next = groups.find((g) => stationOf(g.step) === "todo");
  const root = useRef<HTMLDivElement>(null);
  const { main, earlier } = livePages(artifacts, sid);
  const doc = useHeldDoc(main, root);
  const head = useRef<HTMLHeadingElement>(null);
  const showNew = () => { // the newest version, and the reader taken to its headline
    doc.apply();
    requestAnimationFrame(() => { head.current?.scrollIntoView({ block: "start" }); head.current?.focus({ preventScroll: true }); });
  };
  const cut = !working && agent !== "waiting" && finish === "interrupted";
  const lastEnd = Math.max(0, ...mine.map((j) => j.time?.ended || 0));
  const paid = running.some((j) => (j.estimate_usd || j.cost_usd || 0) > 0);

  // the status line: one concrete fact about this minute
  let status: ReactNode = null;
  if (cut || working) status = <DoingNow sid={sid} steps={steps} working={working} cut={cut} />;
  else if (running.length) {
    const j = running[0];
    status = <p className="live-status"><span className="live-dot on" aria-hidden="true" />
      <span className="live-status-what"><b>{DOING_KIND[j.kind] || "Running"}</b>{j.progress != null && ` · ${Math.round(j.progress * 100)}%`}
        {running.length > 1 && ` · ${running.length} jobs`}</span>
      {paid && board?.budget && <span className="live-status-side">{money(board.budget.remaining_usd)} left of {money(board.budget.limit_usd)}</span>}</p>;
  } else if (finished) {
    const failed = stations.filter((x) => x.state === "failed").length;
    status = <p className="live-status"><span className="live-dot" aria-hidden="true" />
      <span className="live-status-what"><b>{failed ? `Stopped · ${failed} step${failed > 1 ? "s" : ""} failed` : "Finished"}</b>
        {` · ${stations.filter((x) => x.state === "done").length} of ${stations.length} steps ran`}</span>
      <span className="live-status-side">{lastEnd > 0 && `${ago(lastEnd)} · `}
        {onPlan ? <button className="link-ish live-plan-link" onClick={onPlan}>Plan ↗</button> : null}</span></p>;
  }
  const evidence = running.length > 0 || done.length > 0 || (plan && stations.length > 0 && !firstApproval);
  const empty = !status && !waiting && !firstApproval && !doc.shown && !evidence;

  return (
    <div className="now live-view sk-live" ref={root}>
      {doc.pending && <div className="live-new-wrap"><button className="live-new" onClick={showNew}>New findings ↑</button></div>}
      {status}
      {firstApproval ? <PlanView sid={sid} /> : waiting && <Waiting page={asks.q.length + asks.p.length + asks.perms.length ? undefined : pages[0]} />}
      {doc.shown && <LiveDocument shown={doc.shown} headRef={head} />}
      {!firstApproval && evidence && <section className="live-evidence" aria-label="Current work">
        {plan && stations.length > 0 && !finished && (
          <div className="sk-route-card" aria-label="Where the plan is">
            <SketchRoute stations={stations} current={Math.max(0, open_)} onPick={onPlan ? () => onPlan() : undefined} />
            <div className="sk-route-now">
              <span className="sk-kicker">Step {open_ + 1} of {stations.length}</span>
              <b>{stations[open_]?.label}</b>
              <span className={`sk-state st-${stations[open_]?.state}`}>{STATION_WORD[stations[open_]?.state || "todo"]}</span>
              <button className="btn sm ghost" onClick={onPlan}>Plan ↗</button>
            </div>
          </div>
        )}
        {running.map((j) => <LiveRun key={j.id} job={j} />)}
        {done.length > 0 && <div className="sk-results"><h3 className="live-k">{finished ? "Results" : "Latest results"}</h3>
          {done.map((j) => <ResultRow key={j.id} job={j} />)}
        </div>}
      </section>}
      {!firstApproval && next && (running.length > 0 || done.length > 0) && (
        <p className="live-next"><span className="live-k">Planned</span> {next.step.label}
          {next.step.minutes ? <span className="faint"> · about {next.step.minutes} min</span> : null}</p>
      )}
      {empty && <p className="live-empty">What this chat finds, plans and runs shows up here as it happens.</p>}
      {(mine.length > 0 || !!board?.budget) && (
        <details className="live-more">
          <summary>Activity and logs</summary>
          <div className="live-more-body">
            <UsageStrip sid={sid} />
            {mine.length > 0 && <LiveLog jobs={mine} />}
            <ThisRun sid={sid} />
          </div>
        </details>
      )}
      <EarlierPages pages={earlier} />
    </div>
  );
}

const STATION_WORD: Record<Station["state"], string> = { done: "done", failed: "failed", running: "running", todo: "up next", skipped: "dropped" };

/** One finished job: a hand-drawn mark for how it ended, what it measured, and a link to its log. */
function ResultRow({ job: j }: { job: Job }) {
  const m = measured(j);
  const mark = j.state === "failed" ? "failed" : j.state === "cancelled" ? "skipped" : "done";
  const pct = m && m.graded ? m.passed / m.graded : null;
  const r = releaseOf(j);
  const rel = !r || r.state === "not_needed" ? null : r.state === "released" ? { text: "machine released", warn: false }
    : r.state === "failed" ? { text: "machine may still be running", warn: true } : { text: "release unconfirmed", warn: true };
  return (
    <a className="sk-result" href={`#/jobs/${j.id}`}>
      <SketchDot seed={`${j.id}:r`} size={28} fill={STATION_FILL[mark]} dashed={mark === "skipped"}>{mark === "failed" ? "✕" : mark === "skipped" ? "–" : "✓"}</SketchDot>
      <div><b>{j.title}</b>
        <span>{m && m.graded ? `${m.passed} of ${m.graded} passed` : j.state === "failed" ? "failed before measuring anything" : j.state === "cancelled" ? "cancelled" : "finished · nothing measured"}
          {j.time?.ended ? ` · ${ago(j.time.ended)}` : ""}{rel && <span className={rel.warn ? "sk-rel warn" : "sk-rel"}> · {rel.text}</span>}</span>
        {j.state === "failed" && j.error && <span className="sk-err">{j.error.slice(0, 200)}</span>}</div>
      {pct !== null && <span className="sk-meter" aria-hidden="true"><i style={{ width: `${Math.max(pct * 100, 3)}%` }} /></span>}
      <span aria-hidden="true" className="faint">↗</span>
    </a>
  );
}

function ago(t: number) {
  const s = Date.now() / 1000 - t;
  return s < 90 ? "just now" : s < 5400 ? `${Math.round(s / 60)} min ago` : s < 129600 ? `${Math.round(s / 3600)} h ago` : `${Math.round(s / 86400)} d ago`;
}

/** Jobs running anywhere in the project; nothing at all when nothing runs. */
export function RunningNow() {
  const { jobs } = useApp();
  const running = jobs.filter((j) => j.state === "running");
  if (!running.length) return null;
  return (
    <section className="now-card">
      <h2><span className="dot busy" /> Running now</h2>
      {running.map((j) => <LoopJob key={j.id} job={j} />)}
    </section>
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
      <span className="waiting-what"><b>Needs your decision</b> {page.decision?.question || page.title}</span><span>Decide →</span></a>
    : <button className="waiting-row" onClick={go}><b>Waiting on you</b><span>Answer it →</span></button>;
}

function toStep(id: string, tool: { name?: string; state?: string; title?: string; error?: string }, at?: number): Step {
  const name = tool.name || "step";
  const verb = VERB[name] || name.replace(/_/g, " ");
  const detail = tool.title && tool.title !== tool.name && !VERB[name] ? `: ${tool.title}` : "";
  const label = (tool.title && tool.title !== tool.name ? tool.title : verb).slice(0, 140);
  return { id, name, title: `${verb}${detail}`.slice(0, 140), label: label[0].toUpperCase() + label.slice(1), error: tool.error,
    state: tool.error ? "error" : tool.state || "pending", at: at || Date.now() / 1000 };
}

/** What the agent is doing this minute, on top of Live, plan or no plan: the step running now and for how long
 *  (its latest output a click away), "Thinking" between steps, or, when the turn was cut off (its message
 *  finished as "interrupted"), that it stopped and a way to carry on. A still dot, no spinner: the time moving
 *  says it is alive. */
function DoingNow({ sid, steps, working, cut }: { sid: string; steps: Step[]; working: boolean; cut: boolean }) {
  const step = [...steps].reverse().find((s) => s.state === "running" || s.state === "pending");
  const last = steps[steps.length - 1];
  const now = useNow(working);
  const [sending, setSending] = useState(false);
  if (cut) {
    const carryOn = async () => {
      setSending(true);
      try { await api.post(`/api/session/${sid}/prompt`, { text: "Carry on from where you stopped." }); } catch (e) { toastError(e); }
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
  const out = (step?.output || "").trimEnd().split("\n").slice(-8).join("\n");
  return (
    <details className="doing live-status">
      <summary>
        <span className="live-dot on" aria-hidden="true" />
        <span className="doing-what">{step ? step.label : "Thinking"}</span>
        {step && <span className="doing-time">{dur(secs) || "just now"}</span>}
      </summary>
      {out ? <pre className="doing-out">{out}</pre> : <p className="doing-out faint">{step ? "No output yet." : "Working out the next step."}</p>}
    </details>
  );
}
