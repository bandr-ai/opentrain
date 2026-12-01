import { useEffect, useState } from "react";
import { api, events, Job, Message, Permission, Proposal, Question } from "../api";
import { useApp } from "../App";
import { ago, money, pct, Progress, toastError } from "../ui";
import { useResource } from "../useResource";
import { Artifact, decideArtifact } from "./Artifacts";
import { describe } from "./Asks";
import { Curve } from "./Board";
import { Scorecard } from "./Scorecard";

// Live views, so nobody has to ask the agent "how is it going". Everything here updates from server events.
//   ChatLive       one chat: what it is doing this minute, its jobs with live curves, what waits for you
//   RunningNow     jobs running anywhere in the project (shown on Home only while something runs)

type Step = { id: string; name: string; title: string; state: string; at: number };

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
    const list = history.data.flatMap((m) => m.parts.filter((p) => p.tool).map((p) => toStep(p.id, p.tool!, m.time?.created))).slice(-10);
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
          title: d.tool.name || d.tool.title ? toStep(d.id, { ...d.tool, name: d.tool.name || ss[i].name }).title : ss[i].title };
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
export function ChatLive({ sid }: { sid: string }) {
  const { jobs, busy, board, open, asks: all, reloadAsks, savedArtifact } = useApp();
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
  const waiting = asks.q.length + asks.p.length + asks.perms.length + pages.length;
  const agent = busy[sid];
  return (
    <div className="now">
      <header className="now-head">
        <h1>{headline(running, agent, waiting, steps, pages)}</h1>
        <p className="faint small">Live: this updates by itself while the chat works.</p>
      </header>
      {board && <RunStrip board={board} waitingOnYou={waiting > 0} />}
      {waiting > 0 && <Needs asks={asks} pages={pages} sid={sid} onDecided={savedArtifact} onAnswered={reloadAsks} />}
      {(running.length > 0 || done.length > 0) && (
        <section className="now-card">
          <h2>{running.length ? "Running" : "Jobs from this chat"}</h2>
          {[...running, ...done].map((j) => <JobLive key={j.id} job={j} />)}
        </section>
      )}
      <section className="now-card">
        <h2>What the agent did</h2>
        {steps.length === 0 ? <p className="faint">Nothing yet. Steps show up here as the agent takes them.</p> : (
          <ol className="now-steps">
            {steps.slice().reverse().map((s) => (
              <li key={s.id}>
                <span className={`dot ${s.state === "running" || s.state === "pending" ? "busy" : s.state === "error" ? "bad" : "good"}`} />
                <span className="grow">{s.title}</span>
                <span className="faint small">{ago(s.at)}</span>
              </li>
            ))}
          </ol>
        )}
      </section>
      {board && board.scoreboard.length > 0 && (
        <section className="now-card"><h2>Scores on held-out tasks</h2><Scorecard board={board} /></section>
      )}
    </div>
  );
}

/** Jobs running anywhere in the project; nothing at all when nothing runs. */
export function RunningNow() {
  const { jobs } = useApp();
  const running = jobs.filter((j) => j.state === "running");
  if (!running.length) return null;
  return (
    <section className="now-card">
      <h2><span className="dot busy" /> Running now</h2>
      {running.map((j) => <JobLive key={j.id} job={j} />)}
    </section>
  );
}

/** Where the run stands, step by step, from the board: done (with its number), running, waiting on you, next. */
function RunStrip({ board, waitingOnYou }: { board: NonNullable<ReturnType<typeof useApp>["board"]>; waitingOnYou: boolean }) {
  const show = board.stages.filter((s) => s.key !== "goal" && s.key !== "grade");
  return (
    <ol className="run-strip" aria-label="Where the run stands">
      {show.map((s) => {
        const st = s.state === "running" ? "running" : s.state === "done" ? "done" : s.current && waitingOnYou ? "you" : s.current ? "next" : "later";
        const label = { running: "running", done: "done", you: "waiting on you", next: "next", later: "" }[st];
        return (
          <li key={s.key} className={`run-step ${st}`}>
            <b>{s.label}</b>
            <span className="small">{st === "done" || st === "running" ? s.summary : label}</span>
          </li>
        );
      })}
    </ol>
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
    <section className="now-needs">
      <h2><span className="dot waiting" /> Waiting for you</h2>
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
    </section>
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

function headline(running: Job[], agent: string | undefined, waiting: number, steps: Step[], pages: Artifact[] = []) {
  if (pages[0]?.decision) return `Waiting for you: ${pages[0].decision.question}`;
  if (waiting) return "Waiting for you: one answer and the work goes on";
  const j = running[0];
  if (j) return `${j.title}${j.progress != null ? `, ${pct(j.progress)}` : ""}${running.length > 1 ? ` (+${running.length - 1} more)` : ""}`;
  if (agent && agent !== "idle") {
    const last = steps[steps.length - 1];
    return last ? `The agent is working: ${last.title}` : "The agent is working";
  }
  const last = steps[steps.length - 1];
  return last ? `Done for now. Last: ${last.title}` : "Ready. Say what to do in the chat.";
}

function JobLive({ job }: { job: Job }) {
  const elapsed = job.time?.started ? ((job.time.ended || Date.now() / 1000) - job.time.started) : null;
  const tone = job.state === "running" ? "busy" : job.state === "succeeded" ? "good" : job.state === "failed" ? "bad" : "";
  return (
    <div className="now-job">
      <div className="row">
        <span className={`dot ${tone}`} />
        <a className="grow" href={`#/jobs/${job.id}`}><b>{job.title}</b></a>
        <span className="faint small">{job.state}{elapsed ? ` in ${Math.round(elapsed / 60)} min` : ""}</span>
      </div>
      {job.state === "running" && <Progress value={job.progress} />}
      <div className="faint small">
        {job.detail || job.kind}
        {job.cost_usd ? `, ${money(job.cost_usd)} so far` : ""}{job.estimate_usd ? ` of about ${money(job.estimate_usd)}` : ""}
        {job.loss != null ? `, loss ${job.loss.toFixed(3)}` : ""}{job.reward != null ? `, reward ${job.reward.toFixed(3)}` : ""}
      </div>
      {job.error && <pre className="err small">{job.error.slice(0, 300)}</pre>}
      <div className="now-curves">
        {job.curve && job.curve.length > 1 && <figure><Curve run={{ id: job.id, title: job.title, state: job.state, curve: job.curve }} height={90} /><figcaption>loss</figcaption></figure>}
        {job.reward_curve && job.reward_curve.length > 1 && <figure><Curve run={{ id: job.id, title: job.title, state: job.state, curve: job.reward_curve }} height={90} /><figcaption>reward</figcaption></figure>}
      </div>
      <JobTail job={job} />
    </div>
  );
}

/** The job's newest log lines: open under a running job, refreshed while it runs; folded to the last few once it is done. */
function JobTail({ job }: { job: Job }) {
  const running = job.state === "running";
  const logs = useResource<{ lines: string[] }>(`/api/job/${encodeURIComponent(job.id)}/logs?tail=5`, {
    events: (e) => e.type.startsWith("job.") && e.data?.id === job.id,
    poll: running ? 3000 : false,
  });
  const lines = logs.data?.lines ?? [];
  const full = <a className="small" href={`#/jobs/${encodeURIComponent(job.id)}`}>Full log</a>;
  if (running) {
    return (
      <div className="now-log">
        <pre className="logs" aria-live="polite">{lines.length ? lines.join("\n") : logs.loading ? "…" : "No log lines yet."}</pre>
        {full}
      </div>
    );
  }
  if (!lines.length) return null;
  return (
    <details className="now-log">
      <summary className="faint small">Last log lines</summary>
      <pre className="logs">{lines.slice(-3).join("\n")}</pre>
      {full}
    </details>
  );
}

