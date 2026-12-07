import { measured } from "./Experiment";
import { useEffect, useState } from "react";
import { api, events, Job, Message, Permission, Proposal, Question } from "../api";
import { useApp } from "../App";
import { dur, toastError, useNow } from "../ui";
import { useResource } from "../useResource";
import { LoopJob, UsageStrip } from "./LoopLive";
import { LiveLog } from "./LiveLog";
import { LiveRun } from "./LiveRun";
import { Artifact } from "./Artifacts";
import { groupSteps, planPending, PlanView, stationOf, usePlan } from "./Plan";
import { SketchBox, SketchDot, SketchRoute, Station, STATION_FILL } from "../sketch";
import { TabPages } from "./Artifacts";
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

/** The chat's recent steps, live: loaded per chat (and again on reconnect), then kept up by part events. */
function useSteps(sid: string) {
  const history = useResource<Message[]>(`/api/session/${sid}/message`);
  const [steps, setSteps] = useState<{ sid: string; list: Step[] }>({ sid, list: [] });
  useEffect(() => {
    if (!history.data) return;
    const list = history.data.flatMap((m) => m.parts.filter((p) => p.tool).map((p) => ({ ...toStep(p.id, p.tool!, p.tool?.time?.start || m.time?.created),
      output: typeof p.tool?.metadata?.output === "string" ? (p.tool.metadata.output as string) : undefined }))).slice(-10);
    setSteps({ sid, list });
  }, [sid, history.data]);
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
  return steps.sid === sid ? steps.list : [];
}

type ChatAsks = { q: Question[]; p: Proposal[]; perms: Permission[] };

/** One chat, live: the panel beside its conversation. */
export function ChatLive({ sid, onPlan }: { sid: string; onPlan?: () => void }) {
  const { jobs, busy, open, asks: all } = useApp();
  const steps = useSteps(sid);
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
  const blocked = asks.q.length + asks.perms.length > 0; // the agent waits on the person: nothing else is happening
  const firstApproval = planPending(plan) && !plan.steps.some((s) => s.job_id);
  const groups = plan ? groupSteps(plan.steps) : [];
  const stations: Station[] = groups.map((g) => ({ id: g.step.id, label: g.step.label, state: stationOf(g.step) }));
  const cur = Math.max(0, stations.findIndex((x) => x.state === "running") >= 0 ? stations.findIndex((x) => x.state === "running")
    : stations.findIndex((x) => x.state === "todo" || x.state === "failed"));
  const next = groups.find((g) => stationOf(g.step) === "todo");
  return (
    <div className="now live-view sk-live">
      <UsageStrip sid={sid} jobs={mine} />
      <DoingNow sid={sid} steps={steps} agent={agent} />
      {plan && stations.length > 0 && !firstApproval && (
        <section className="sk-route-card" aria-label="Where the run is">
          <SketchRoute stations={stations} current={cur} onPick={onPlan ? () => onPlan() : undefined} />
          <div className="sk-route-now">
            <span className="sk-kicker">Step {cur + 1} of {stations.length}</span>
            <b className="sk-hand">{stations[cur]?.label}</b>
            <span className={`sk-state st-${stations[cur]?.state}`}>{STATION_WORD[stations[cur]?.state || "todo"]}</span>
            <button className="btn sm ghost" onClick={onPlan}>Plan ↗</button>
          </div>
        </section>
      )}
      {firstApproval ? <PlanView sid={sid} /> : <>
        {asks.q.length + asks.p.length + asks.perms.length + pages.length > 0 && <Waiting page={asks.q.length + asks.p.length + asks.perms.length ? undefined : pages[0]} />}
        <section className="live-experiments" aria-label="Current work">
          {running.map((j) => <LiveRun key={j.id} job={j} />)}
          {!running.length && !blocked && (
            <SketchBox seed={`${sid}:idle`} dashed className="sk-idle">
              <h2 className="sk-hand">{agent && agent !== "idle" ? "Getting the next step ready" : "Nothing running"}</h2>
              {next ? <p>Next up: <b>{next.step.label}</b>{next.step.minutes ? <span className="muted"> · ~{next.step.minutes} min</span> : null}</p>
                : <p className="muted">{plan ? "Every step in the plan has run." : "A plan with prices shows up here before anything long or paid starts."}</p>}
            </SketchBox>
          )}
        </section>
        {mine.length > 0 && <LiveLog jobs={mine} />}
        {done.length > 0 && <section className="sk-results"><h2 className="sk-hand">Latest results</h2>
          {done.map((j) => <ResultRow key={j.id} job={j} />)}
        </section>}
        <ThisRun sid={sid} />
      </>}
      <TabPages sid={sid} tab="live" />
    </div>
  );
}

const STATION_WORD: Record<Station["state"], string> = { done: "done", failed: "failed", running: "running", todo: "up next", skipped: "dropped" };

/** One finished job: a hand-drawn mark for how it ended, what it measured, and a link to its log. */
function ResultRow({ job: j }: { job: Job }) {
  const m = measured(j);
  const mark = j.state === "failed" ? "failed" : j.state === "cancelled" ? "skipped" : "done";
  const pct = m && m.graded ? m.passed / m.graded : null;
  return (
    <a className="sk-result" href={`#/jobs/${j.id}`}>
      <SketchDot seed={`${j.id}:r`} size={28} fill={STATION_FILL[mark]} dashed={mark === "skipped"}>{mark === "failed" ? "✕" : mark === "skipped" ? "–" : "✓"}</SketchDot>
      <div><b>{j.title}</b>
        <span>{m && m.graded ? `${m.passed} of ${m.graded} passed` : j.state === "failed" ? "failed before measuring anything" : j.state === "cancelled" ? "cancelled" : "finished · nothing measured"}
          {j.time?.ended ? ` · ${ago(j.time.ended)}` : ""}</span></div>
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
    ? <a className="waiting-row" href={`#/a/${encodeURIComponent(page.id)}`}><b>Waiting on you</b><span>Open it →</span></a>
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

const SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏";

/** What the agent is doing this minute, always on top of Live, plan or no plan: the step running now and for how
 *  long (its latest output a click away), "Thinking" between steps, or, when a turn stopped mid-step, that it
 *  stopped and a way to carry on. Nothing when the agent is idle and nothing was cut off. */
function DoingNow({ sid, steps, agent }: { sid: string; steps: Step[]; agent?: string }) {
  const working = !!agent && agent !== "idle" && agent !== "waiting";
  const step = [...steps].reverse().find((s) => s.state === "running" || s.state === "pending");
  const last = steps[steps.length - 1];
  const cut = !working && agent !== "waiting" && last?.state === "error" && /ended before|interrupted|cancel/i.test(last.error || "");
  const now = useNow(working);
  const [frame, setFrame] = useState(0);
  const [sending, setSending] = useState(false);
  useEffect(() => {
    if (!working || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
    const t = setInterval(() => setFrame((x) => (x + 1) % SPIN.length), 90);
    return () => clearInterval(t);
  }, [working]);
  if (cut) {
    const carryOn = async () => {
      setSending(true);
      try { await api.post(`/api/session/${sid}/prompt`, { text: "Carry on from where you stopped." }); } catch (e) { toastError(e); }
      finally { setSending(false); }
    };
    return (
      <div className="doing doing-cut">
        <span className="doing-mark" aria-hidden="true">■</span>
        <span className="doing-what"><b>Stopped mid-step</b> {last.label}</span>
        <button className="btn sm" disabled={sending} onClick={carryOn}>Carry on</button>
      </div>
    );
  }
  if (!working) return null;
  const secs = step ? Math.max(0, Math.round(now - step.at)) : 0;
  const out = (step?.output || "").trimEnd().split("\n").slice(-8).join("\n");
  return (
    <details className="doing">
      <summary>
        <span className="doing-mark" aria-hidden="true">{SPIN[frame]}</span>
        <span className="doing-what">{step ? step.label : "Thinking"}</span>
        {step && <span className="doing-time">{dur(secs) || "just now"}</span>}
      </summary>
      {out ? <pre className="doing-out">{out}</pre> : <p className="doing-out faint">{step ? "No output yet." : "Working out the next step."}</p>}
    </details>
  );
}
