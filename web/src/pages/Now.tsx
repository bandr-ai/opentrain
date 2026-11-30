import { useCallback, useEffect, useState } from "react";
import { api, events, Job, Message, Proposal, Question } from "../api";
import { useApp } from "../App";
import { ago, Empty, money, pct, Progress } from "../ui";
import { Curve } from "./Board";
import { Scorecard } from "./Scorecard";
import { kindLabel } from "./Artifacts";

// Now: the run, live. What is happening this minute, what it has produced, what it cost and what waits for you,
// so nobody has to ask the agent "how is it going". Everything here updates from the server's events.

type TraceView = { sources: { name: string; label: string; count: number; imported: number }[]; imported: number;
  coding: number; examples: number; repos: { repo: string; traces: number }[] };

type Step = { id: string; name: string; title: string; state: string; at: number };

const VERB: Record<string, string> = {
  traces_scan: "looked for traces", traces_import: "imported traces", tasks_mine: "mined tasks",
  tasks_from_history: "made tasks from commits", eval_request: "started an eval", dataset_train: "started training",
  job_wait: "waited on a job", data_card: "made the data card", artifact_make: "made a page", propose: "proposed a step",
  question: "asked you", read: "read", bash: "ran a command", grep: "searched", status: "checked the status",
};

export default function Now() {
  const { board, jobs, artifacts, sid, busy, sessions } = useApp();
  const [traces, setTraces] = useState<TraceView | null>(null);
  const [steps, setSteps] = useState<Step[]>([]);
  const [asks, setAsks] = useState<{ q: Question[]; p: Proposal[] }>({ q: [], p: [] });

  const loadTraces = useCallback(() => { api.get<TraceView>("/api/traces").then(setTraces).catch(() => {}); }, []);
  const loadAsks = useCallback(() => {
    Promise.all([api.get<Question[]>("/api/question").catch(() => []), api.get<Proposal[]>("/api/proposal").catch(() => [])])
      .then(([q, p]) => setAsks({ q, p }));
  }, []);

  // the agent's recent steps in the open conversation
  useEffect(() => {
    setSteps([]);
    if (!sid) return;
    api.get<Message[]>(`/api/session/${sid}/message`).then((ms) => {
      const all = ms.flatMap((m) => m.parts.filter((p) => p.tool).map((p) => toStep(p.id, p.tool!, m.time?.created)));
      setSteps(all.slice(-8));
    }).catch(() => {});
  }, [sid]);

  useEffect(() => { loadTraces(); loadAsks(); }, [loadTraces, loadAsks]);
  useEffect(() => events.on((e) => {
    const d = e.data || {};
    if (e.type.startsWith("job.")) loadTraces();
    if (e.type.startsWith("question.") || e.type.startsWith("proposal.")) loadAsks();
    if ((e.type === "part.created" || e.type === "part.updated") && d.tool) {
      // an update carries only what changed: merge it into the step it belongs to
      setSteps((ss) => {
        const i = ss.findIndex((x) => x.id === d.id);
        if (i >= 0) {
          const n = [...ss];
          n[i] = { ...ss[i], state: d.tool.error ? "error" : d.tool.state || ss[i].state,
            title: d.tool.name || d.tool.title ? toStep(d.id, { ...d.tool, name: d.tool.name || ss[i].name }).title : ss[i].title };
          return n;
        }
        if (d.session_id !== sid || !d.tool.name) return ss;
        return [...ss, toStep(d.id, d.tool, e.time)].slice(-8);
      });
    }
  }), [sid, loadTraces, loadAsks]);

  const running = jobs.filter((j) => j.state === "running");
  const recent = jobs.filter((j) => j.state !== "running").sort((a, b) => (b.time?.ended || 0) - (a.time?.ended || 0)).slice(0, 2);
  const agentState = sid ? busy[sid] : undefined;
  const title = sessions.find((s) => s.id === sid)?.title;
  const waiting = asks.q.length + asks.p.length;

  return (
    <div className="now">
      <header className="now-head">
        <h1>{headline(running, agentState, waiting, steps, board?.stages.find((s) => s.current)?.label)}</h1>
        <p className="faint small">Live. Updates by itself as the work moves{title ? ` · conversation: ${title}` : ""}.</p>
      </header>

      {waiting > 0 && (
        <section className="now-needs">
          <h2><span className="dot waiting" /> Waiting for you</h2>
          {asks.q.map((q) => (
            <div key={q.id} className="now-need">
              <b>{q.questions.map((x) => x.question).join(" · ")}</b>
              {q.time?.deadline && <span className="faint small"> · goes with “{q.questions[0].recommended || q.questions[0].options[0]}” {deadlineText(q.time.deadline)}</span>}
            </div>
          ))}
          {asks.p.map((p) => (
            <div key={p.id} className="now-need"><b>{p.title}</b><span className="faint small"> · {money(p.cost_usd)}{p.minutes ? ` · ~${p.minutes} min` : ""}</span></div>
          ))}
          <p className="faint small">Answer in the agent panel on the right.</p>
        </section>
      )}

      <div className="now-grid">
        <section className="now-card now-wide">
          <h2>Running</h2>
          {running.length === 0 && <p className="faint">Nothing is running.{recent.length ? " Last:" : ""}</p>}
          {[...running, ...(running.length ? [] : recent)].map((j) => <JobLive key={j.id} job={j} />)}
        </section>

        <section className="now-card">
          <h2>The agent</h2>
          {!sid && <p className="faint">No conversation yet. Say what the model should get better at, on the right.</p>}
          {sid && steps.length === 0 && <p className="faint">No steps yet.</p>}
          <ol className="now-steps">
            {steps.slice().reverse().map((s) => (
              <li key={s.id} className={s.state}>
                <span className={`dot ${s.state === "running" || s.state === "pending" ? "busy" : s.state === "error" ? "bad" : "good"}`} />
                <span className="grow">{s.title}</span>
                <span className="faint small">{ago(s.at)}</span>
              </li>
            ))}
          </ol>
        </section>

        <section className="now-card">
          <h2>Spend</h2>
          {board ? <Spend b={board.budget} /> : <p className="faint">…</p>}
        </section>

        <section className="now-card now-wide">
          <h2>From your traces to a model</h2>
          <Funnel traces={traces} coding={board?.coding} versions={board?.versions.length || 0} />
        </section>

        <section className="now-card now-wide">
          <h2>Scores on held-out tasks</h2>
          {board && board.scoreboard.length ? <Scorecard board={board} /> :
            <Empty title="No scores yet">The baseline appears here first, then every trained version beside it.</Empty>}
        </section>

        {artifacts && artifacts.length > 0 && (
          <section className="now-card now-wide">
            <h2>Latest pages</h2>
            <div className="now-pages">
              {artifacts.slice(0, 4).map((a) => (
                <a key={a.id} href={`#/a/${encodeURIComponent(a.id)}`} className="now-page">
                  <span className="faint small">{kindLabel(a.kind)} · {ago(a.created)}</span>
                  <b>{a.title}</b>
                  {a.decision && !a.decision.chosen && <span className="rm-ask small">needs you: {a.decision.question}</span>}
                </a>
              ))}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}

function toStep(id: string, tool: { name?: string; state?: string; title?: string; error?: string }, at?: number): Step {
  const name = tool.name || "step";
  const verb = VERB[name] || name.replace(/_/g, " ");
  const detail = tool.title && tool.title !== tool.name ? `: ${tool.title}` : "";
  return { id, name, title: `${verb}${detail}`.slice(0, 140), state: tool.error ? "error" : tool.state || "pending", at: at || Date.now() / 1000 };
}

function deadlineText(deadline: number) {
  const s = Math.round(deadline - Date.now() / 1000);
  return s <= 0 ? "now" : s < 90 ? `in ${s}s` : `in ${Math.round(s / 60)} min`;
}

function headline(running: Job[], agent: string | undefined, waiting: number, steps: Step[], next?: string) {
  if (waiting) return "Waiting for you: one answer and the work goes on";
  const j = running[0];
  if (j) return `${j.title}${j.progress != null ? ` · ${pct(j.progress)}` : ""}${running.length > 1 ? ` (+${running.length - 1} more)` : ""}`;
  if (agent && agent !== "idle") {
    const last = steps[steps.length - 1];
    return last ? `The agent is working: ${last.title}` : "The agent is working";
  }
  return next ? `Idle. Next step: ${next.toLowerCase()}` : "Idle";
}

function JobLive({ job }: { job: Job }) {
  const elapsed = job.time?.started ? ((job.time.ended || Date.now() / 1000) - job.time.started) : null;
  const tone = job.state === "running" ? "busy" : job.state === "succeeded" ? "good" : job.state === "failed" ? "bad" : "";
  return (
    <div className="now-job">
      <div className="row">
        <span className={`dot ${tone}`} />
        <a className="grow" href={`#/jobs/${job.id}`}><b>{job.title}</b></a>
        <span className="faint small">{job.state}{elapsed ? ` · ${Math.round(elapsed / 60)} min` : ""}</span>
      </div>
      {job.state === "running" && <Progress value={job.progress} />}
      <div className="faint small">
        {job.detail || job.kind}
        {job.cost_usd ? ` · ${money(job.cost_usd)} so far` : ""}{job.estimate_usd ? ` of ~${money(job.estimate_usd)}` : ""}
        {job.loss != null ? ` · loss ${job.loss.toFixed(3)}` : ""}{job.reward != null ? ` · reward ${job.reward.toFixed(3)}` : ""}
      </div>
      {job.error && <pre className="err small">{job.error.slice(0, 300)}</pre>}
      <div className="now-curves">
        {job.curve && job.curve.length > 1 && <figure><Curve run={{ id: job.id, title: job.title, state: job.state, curve: job.curve }} height={90} /><figcaption>loss</figcaption></figure>}
        {job.reward_curve && job.reward_curve.length > 1 && <figure><Curve run={{ id: job.id, title: job.title, state: job.state, curve: job.reward_curve }} height={90} /><figcaption>reward</figcaption></figure>}
      </div>
    </div>
  );
}

function Spend({ b }: { b: { spent_usd: number; reserved_usd?: number; remaining_usd: number; limit_usd: number; text: string } }) {
  const lim = b.limit_usd || 1;
  const spent = Math.min(1, b.spent_usd / lim), held = Math.min(1 - spent, (b.reserved_usd || 0) / lim);
  return (
    <div className="now-spend">
      <div className="now-big">{money(b.spent_usd)} <span className="faint small">of {b.text}</span></div>
      <div className="meter" role="img" aria-label={`${money(b.spent_usd)} spent of ${money(lim)}`}>
        <i className="spent" style={{ width: `${spent * 100}%` }} />
        <i className="held" style={{ width: `${held * 100}%` }} />
      </div>
      <div className="faint small">{money(b.remaining_usd)} left{b.reserved_usd ? ` · ${money(b.reserved_usd)} held for running jobs` : ""}</div>
    </div>
  );
}

function Funnel({ traces, coding, versions }: { traces: TraceView | null; coding?: { tasks: number; heldout: number; examples: number }; versions: number }) {
  if (!traces && !coding) return <p className="faint">…</p>;
  const found = (traces?.sources || []).reduce((n, s) => n + s.count, 0);
  const rows: [string, number, string][] = [
    ["Logs found", found, "every coding agent's logs on this machine"],
    ["Traces imported", traces?.imported || 0, "read here, credentials scrubbed"],
    ["Changed code", traces?.coding || 0, "sessions that edited a repo"],
    ["Training examples", coding?.examples || traces?.examples || 0, "requests that ended well"],
    ["Verified tasks", coding?.tasks || 0, "each with a check that decides pass or fail"],
    ["Sealed for proof", coding?.heldout || 0, "never trained on; scores come from these"],
    ["Models trained", versions, "versions of your model"],
  ];
  const max = Math.max(1, ...rows.map((r) => r[1]));
  return (
    <div className="funnel">
      {rows.map(([label, n, hint]) => (
        <div key={label} className={`f-row ${n === 0 ? "zero" : ""}`} title={hint}>
          <span className="f-label">{label}</span>
          <span className="f-track"><i style={{ width: `${Math.max(n ? 1.5 : 0, (n / max) * 100)}%` }} /></span>
          <span className="f-n">{n.toLocaleString()}</span>
        </div>
      ))}
      {coding && coding.heldout > 0 && coding.heldout < 50 && (
        <p className="f-note">{coding.heldout} sealed tasks is too few to prove a gain: a difference of one or two is noise. The agent should mine more before claiming anything.</p>
      )}
    </div>
  );
}
