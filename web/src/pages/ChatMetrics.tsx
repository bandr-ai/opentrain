import { Outcome } from "./Experiment";
import { useApp } from "../App";
import { money, Monkey, pct } from "../ui";
import { useResource } from "../useResource";
import { BarList, LineChart } from "./charts";
import { TabPages } from "./Artifacts";

// A chat's Metrics tab: the numbers that say whether it worked. Every model's score on the sealed tasks (the
// one number training has to move), how each model did on the training tasks, this chat's training curves,
// and what each job cost.

type Metrics = {
  scores: { name: string; pass_rate: number | null; tasks: number; passed: number; ungraded: number; median_seconds: number | null; mean_tokens: number | null }[];
  attempts: { model: string; tries: number; passed: number; pass_rate: number | null; graded: number; ungraded: number; tasks: number; solved: number; mean_tokens_out: number;
    mean_tool_calls: number; mean_seconds: number; ends: Record<string, number> }[];
};

const name = (m: string) => m.replace(/^teacher:/, "").replace(/^frontier:/, "frontier · ").replace(/^base:(.*\/)?/, "base · ");

export function ChatMetrics({ sid }: { sid: string }) {
  const { jobs, plans } = useApp();
  const { data } = useResource<Metrics>(`/api/session/${sid}/metrics`, {
    events: (e) => e.type === "job.updated" && e.data?.state && e.data.state !== "running", poll: 30000,
  });
  const mine = jobs.filter((j) => j.session_id === sid);
  const curves = mine.filter((j) => (j.curve?.length || 0) > 1 || (j.reward_curve?.length || 0) > 1);
  const costs = mine.filter((j) => (j.cost_usd || 0) > 0);
  const plan = plans[sid];
  const spent = costs.reduce((a, j) => a + (j.cost_usd || 0), 0);
  const estimate = plan ? plan.steps.filter((s) => !s.skipped).reduce((a, s) => a + (s.estimate_usd || 0), 0) : 0;
  const empty = data && !data.scores.length && !data.attempts.length && !curves.length && !costs.length;

  return (
    <div className="now tabpage">
      <header className="now-head">
        <h1>Did it work?</h1>
        <p className="faint small">What this chat measured: scores on the sealed tasks, how its models did on the training tasks, its curves and its spend.</p>
      </header>
      <TabPages sid={sid} tab="metrics" />
      {mine.filter((j) => j.state === "running" && j.experiment).map((j) => <section className="now-card" key={j.id}>
        <h2>{j.title} · provisional</h2><Outcome job={j} />
        <p className="small muted">Results update as attempts finish. This is not a final model comparison.</p>
      </section>)}
      {!data && <p className="faint"><span className="spinner" /> loading…</p>}
      {empty && <div className="quiet"><Monkey size={56} mood="sleeping" /><p>Nothing measured in this chat yet. Scoring a model on the sealed tasks fills this in.</p></div>}

      {data && data.scores.length > 0 && (
        <section className="now-card">
          <h2 className="label">Score on the sealed tasks</h2>
          <p className="small muted">Share of the sealed tasks each model solves, checked by their tests. Training should move the base up.</p>
          <BarList max={1} bars={data.scores.map((s) => ({
            key: s.name, label: name(s.name), value: s.pass_rate || 0, text: s.pass_rate == null ? "Not measured" : pct(s.pass_rate), strong: !s.name.startsWith("base:") && !s.name.startsWith("frontier:"),
            note: `${s.passed}/${s.tasks} graded · ${s.ungraded} ungraded${s.median_seconds ? ` · ${Math.round(s.median_seconds)}s median` : ""}${s.mean_tokens ? ` · ${Math.round(s.mean_tokens / 100) / 10}k tokens` : ""}`,
          }))} />
        </section>
      )}

      {data && data.attempts.length > 0 && (
        <section className="now-card">
          <h2 className="label">On the training tasks</h2>
          <p className="small muted">What each model managed on the tasks it learns from. A passing attempt can become a training example.</p>
          <BarList max={1} bars={data.attempts.map((a) => ({ key: a.model, label: name(a.model), value: a.pass_rate ?? 0, text: a.pass_rate == null ? "Not measured" : pct(a.pass_rate), note: `${a.passed}/${a.graded} graded · ${a.ungraded} ungraded` }))} />
          <table className="table" style={{ marginTop: 10 }}>
            <thead><tr><th>Model</th><th className="num">tasks solved</th><th className="num">tokens out</th><th className="num">tool calls</th><th className="num">seconds</th><th>how tries ended</th></tr></thead>
            <tbody>
              {data.attempts.map((a) => (
                <tr key={a.model}>
                  <td>{name(a.model)}</td><td className="num">{a.solved}/{a.tasks}</td><td className="num">{a.mean_tokens_out.toLocaleString()}</td>
                  <td className="num">{a.mean_tool_calls}</td><td className="num">{Math.round(a.mean_seconds)}</td>
                  <td className="small faint">{Object.entries(a.ends).map(([k, n]) => `${k.replace(/_/g, " ")} ${n}`).join(", ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="faint small">Averages per try.</p>
        </section>
      )}

      {curves.map((j) => (
        <section key={j.id} className="now-card">
          <h2 className="label">{j.title}</h2>
          <div className="chart-pair">
            {(j.curve?.length || 0) > 1 && <LineChart label="loss" points={j.curve!} live={j.state === "running"} />}
            {(j.reward_curve?.length || 0) > 1 && <LineChart label="reward" points={j.reward_curve!} live={j.state === "running"} format={(v) => pct(v)} />}
          </div>
        </section>
      ))}

      {costs.length > 0 && (
        <section className="now-card">
          <h2 className="label">Spend</h2>
          <p className="small muted">{money(spent)} so far{estimate ? ` of about ${money(estimate)} planned` : ""}. Each job's cost is the provider's own bill once it is in, an estimate until then.</p>
          <BarList bars={costs.map((j) => ({ key: j.id, label: j.title, value: j.cost_usd || 0, text: money(j.cost_usd),
            note: j.cost_source && j.cost_source !== "estimate" ? `${j.cost_source} bill` : "estimate" }))} />
        </section>
      )}
    </div>
  );
}
