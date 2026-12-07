import { measured } from "./Experiment";
import { useEffect, useState } from "react";
import { api, events, Job, Message, Permission, Proposal, Question } from "../api";
import { useApp } from "../App";
import { dur, money, toastError, useNow } from "../ui";
import { useResource } from "../useResource";
import { LoopJob, UsageStrip } from "./LoopLive";
import { LiveLog } from "./LiveLog";
import { LiveRun } from "./LiveRun";
import { Artifact, decideArtifact } from "./Artifacts";
import { describe } from "./Asks";
import { groupSteps, planPending, PlanView, stationOf, usePlan } from "./Plan";
import { SketchBox, SketchDot, SketchRoute, Station, STATION_FILL } from "../sketch";
import { TabPages } from "./Artifacts";
import { ThisRun } from "./Recipes";

// Live views, so nobody has to ask the agent "how is it going". Everything here updates from server events.
//   ChatLive       one chat: what it is doing this minute, its jobs with live curves, what waits for you
//   RunningNow     jobs running anywhere in the project, live

type Step = { id: string; name: string; title: string; state: string; at: number; output?: string };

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
        n[i] = { ...ss[i], state: d.tool.error ? "error" : d.tool.state || ss[i].state,
          title: d.tool.name || d.tool.title ? toStep(d.id, { ...d.tool, name: d.tool.name || ss[i].name }).title : ss[i].title,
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
  const { jobs, busy, open, asks: all, reloadAsks, savedArtifact } = useApp();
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
  const asking = asks.q.length + asks.p.length + asks.perms.length + pages.length;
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
        {asking > 0 && <Needs asks={asks} pages={pages} sid={sid} onDecided={savedArtifact} onAnswered={reloadAsks} />}
        <section className="live-experiments" aria-label="Current work">
          {running.map((j) => <LiveRun key={j.id} job={j} />)}
          {!running.length && !blocked && (
            <SketchBox seed={`${sid}:idle`} dashed className="sk-idle">
              <h2 className="sk-hand">{agent && agent !== "idle" ? "Getting the next step ready" : "Nothing running"}</h2>
              {next ? <p>Next up: <b>{next.step.label}</b>{next.step.minutes ? <span className="muted"> · ~{next.step.minutes} min</span> : null}</p>
                : <p className="muted">{plan ? "Every step in the plan has run." : "A plan with prices shows up here before anything long or paid starts."}</p>}
              <AgentNow steps={steps} agent={agent} />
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

function Needs({ asks, pages, sid, onDecided, onAnswered }: {
  asks: ChatAsks; pages: Artifact[]; sid: string; onDecided: (a: Artifact) => void; onAnswered: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const pick = async (a: Artifact, o: string) => {
    setBusy(true);
    try { onDecided(await decideArtifact(a.id, o, "", sid)); } catch (e) { toastError(e); } finally { setBusy(false); }
  };
  const allow = async (p: Permission, reply: "once" | "reject") => {
    setBusy(true);
    try { await api.post(`/api/session/${p.session_id}/permission/${p.id}/reply`, { reply }); } catch (e) { toastError(e); }
    finally { setBusy(false); onAnswered(); }
  };
  return (
    <SketchBox as="section" seed={`${sid}:waiting`} fill="color-mix(in srgb, var(--accent) 7%, var(--raised))" className="now-needs sk-waiting">
      <h2 className="sk-hand">Waiting for you</h2>
      {pages.map((a) => a.decision && (
        <div key={a.id} className="now-need">
          <b>{a.decision.question}</b>
          <span className="faint small"> on <a href={`#/a/${encodeURIComponent(a.id)}`}>{a.title}</a></span>
          <div className="row wrap" style={{ gap: 6, marginTop: 8 }}>
            {a.decision.options.map((o, i) => (
              <button key={o} disabled={busy} className={`btn sm ${i === 0 ? "primary" : ""}`} onClick={() => pick(a, o)}>
                {i === 0 && a.decision?.approves?.cost_usd ? `${o} (about ${money(a.decision.approves.cost_usd)})` : o}
              </button>
            ))}
          </div>
        </div>
      ))}
      {asks.perms.map((p) => (
        <div key={p.id} className="now-need">
          <b>Wants to {describe(p)}</b>
          <div className="row wrap" style={{ gap: 6, marginTop: 8 }}>
            <button disabled={busy} className="btn sm primary" onClick={() => allow(p, "once")}>Allow</button>
            <button disabled={busy} className="btn sm" onClick={() => allow(p, "reject")}>Deny</button>
          </div>
        </div>
      ))}
      {asks.q.map((q) => (
        <div key={q.id} className="now-need">
          <b>{q.questions.map((x) => x.question).join(" ")}</b>
          {q.time?.deadline && <span className="faint small"> If you don't answer, the agent goes with “{q.questions[0].recommended || q.questions[0].options[0]}” {deadlineText(q.time.deadline)}.</span>}
        </div>
      ))}
      {asks.p.map((p) => (
        <div key={p.id} className="now-need"><b>{p.title}</b><span className="faint small"> {money(p.cost_usd)}{p.minutes ? `, about ${p.minutes} min` : ""}</span></div>
      ))}
      {(asks.q.length > 0 || asks.p.length > 0) && <p className="faint small">Answer it in the chat.</p>}
    </SketchBox>
  );
}

function toStep(id: string, tool: { name?: string; state?: string; title?: string; error?: string }, at?: number): Step {
  const name = tool.name || "step";
  const verb = VERB[name] || name.replace(/_/g, " ");
  const detail = tool.title && tool.title !== tool.name && !VERB[name] ? `: ${tool.title}` : "";
  return { id, name, title: `${verb}${detail}`.slice(0, 140), state: tool.error ? "error" : tool.state || "pending", at: at || Date.now() / 1000 };
}

function deadlineText(deadline: number) {
  const s = Math.round(deadline - Date.now() / 1000);
  return s <= 0 ? "now" : s < 90 ? `in ${s}s` : `in ${Math.round(s / 60)} min`;
}

/** What the agent is doing this minute: the step running now, for how long, and its output as it comes. */
function AgentNow({ steps, agent }: { steps: Step[]; agent?: string }) {
  const step = [...steps].reverse().find((s) => s.state === "running" || s.state === "pending");
  const working = !!agent && agent !== "idle";
  const now = useNow(working && !!step);
  if (!working || !step) return null;
  const secs = Math.max(0, Math.round(now - step.at));
  const out = (step.output || "").trimEnd().split("\n").slice(-6).join("\n");
  return (
    <section className="now-card agent-now">
      <div className="row">
        <span className="dot busy" />
        <b className="grow">{step.title}</b>
        <span className="faint small">{dur(secs) || "just now"}</span>
      </div>
      {out ? <pre className="logs peek">{out}</pre>
        : secs > 20 ? <p className="faint small">No output yet. It is still running; you can write in the chat any time.</p> : null}
    </section>
  );
}
