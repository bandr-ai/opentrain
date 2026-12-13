import { Outcome } from "./Experiment";
import { useApp } from "../App";
import { money, pct } from "../ui";
import { useResource } from "../useResource";
import { BarList, LineChart } from "./charts";
import { TabPages } from "./Artifacts";
import { Attempts, Change, Comparison, CostStatus, costText, modelName as name, plural, verdict } from "../evidence";
import "./data.css";

// A chat's Metrics tab: did it work, on the same evaluation. First the paired comparison of baseline and
// candidate on matched held-out tasks (losses first, every denominator named, provisional while an eval runs),
// then practice numbers (training tasks, curves) kept apart from it, then spend as billed or estimated.

type Metrics = {
  scores: { name: string; pass_rate: number | null; tasks: number | null; passed: number | null; ungraded: number; median_seconds: number | null; mean_tokens: number | null }[];
  attempts: { model: string; tries: number; passed: number; pass_rate: number | null; graded: number; ungraded: number; tasks: number; solved: number; mean_tokens_out: number;
    mean_tool_calls: number; mean_seconds: number; ends: Record<string, number> }[];
  comparison?: Comparison;
};

export function ChatMetrics({ sid }: { sid: string }) {
  const { jobs, plans } = useApp();
  const { data } = useResource<Metrics>(`/api/session/${sid}/metrics`, {
    events: (e) => e.type === "job.updated" && e.data?.state && e.data.state !== "running", poll: 30000,
  });
  const mine = jobs.filter((j) => j.session_id === sid);
  const curves = mine.filter((j) => (j.curve?.length || 0) > 1 || (j.reward_curve?.length || 0) > 1);
  const costs = mine.filter((j) => j.cost_usd != null && j.cost_usd > 0);
  const plan = plans[sid];
  const spent = costs.reduce((a, j) => a + (j.cost_usd || 0), 0);
  const estimate = plan ? plan.steps.filter((s) => !s.skipped).reduce((a, s) => a + (s.estimate_usd || 0), 0) : 0;
  const cmp = data?.comparison;
  const inCmp = new Set([cmp?.baseline?.name, cmp?.candidate?.name].filter(Boolean));
  const otherScores = (data?.scores || []).filter((s) => !(cmp?.available && inCmp.has(s.name)) && s.pass_rate != null);

  return (
    <div className="now tabpage">
      <header className="now-head">
        <h1>Did it work?</h1>
        {data && <p className="ev-answer">{answer(cmp)}</p>}
      </header>
      <TabPages sid={sid} tab="metrics" />
      {!data && <p className="faint"><span className="spinner" /> loading…</p>}
      {cmp?.candidate && <PairedComparison c={cmp} />}
      {mine.filter((j) => j.state === "running" && j.experiment).map((j) => <section className="now-card" key={j.id}>
        <h2>{j.title} · provisional</h2><Outcome job={j} />
        <p className="small muted">Results update as attempts finish. This is not a final model comparison.</p>
      </section>)}

      {otherScores.length > 0 && (
        <section className="now-card">
          <h2 className="label">{cmp?.available ? "Other scores on held-out tasks" : "Score on the held-out tasks"}</h2>
          <p className="small muted">Each model over the tasks it was scored on. Different models may cover different tasks, so compare only within the paired view above.</p>
          <BarList max={1} bars={otherScores.map((s) => ({
            key: s.name, label: name(s.name), value: s.pass_rate || 0, text: pct(s.pass_rate), strong: !s.name.startsWith("base:") && !s.name.startsWith("frontier:"),
            note: `${s.passed ?? "?"}/${s.tasks ?? "?"} graded tasks · ${s.ungraded} ungraded${s.median_seconds ? ` · ${Math.round(s.median_seconds)}s median` : ""}${s.mean_tokens ? ` · ${Math.round(s.mean_tokens / 100) / 10}k tokens` : ""}`,
          }))} />
        </section>
      )}

      {data && (data.attempts.length > 0 || curves.length > 0) && <h2 className="cmp-h">Practice · training tasks</h2>}
      {data && data.attempts.length > 0 && (
        <section className="now-card">
          <p className="small muted">What each model managed on the tasks it learns from. Practice scores show the training signal; they cannot show that the model improved.</p>
          <BarList max={1} bars={data.attempts.map((a) => ({ key: a.model, label: name(a.model), value: a.pass_rate ?? 0, text: a.pass_rate == null ? "Not measured" : pct(a.pass_rate), note: `${a.passed}/${a.graded} graded attempts · ${a.ungraded} ungraded · ${a.tasks} tasks` }))} />
          <table className="table" style={{ marginTop: 10 }}>
            <thead><tr><th>Model</th><th className="num">tasks solved</th><th className="num">tokens out</th><th className="num">tool calls</th><th className="num">seconds</th><th>how attempts ended</th></tr></thead>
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
          <p className="faint small">Averages per attempt.</p>
        </section>
      )}

      {curves.map((j) => (
        <section key={j.id} className="now-card">
          <h2 className="label">{j.title}</h2>
          <div className="chart-pair">
            {(j.curve?.length || 0) > 1 && <LineChart label="loss" points={j.curve!} live={j.state === "running"} />}
            {(j.reward_curve?.length || 0) > 1 && <LineChart label="practice reward" points={j.reward_curve!} live={j.state === "running"} format={(v) => pct(v)} />}
          </div>
        </section>
      ))}

      {costs.length > 0 && (
        <section className="now-card">
          <h2 className="label">Spend</h2>
          <p className="small muted">{money(spent)} recorded{estimate ? ` of about ${money(estimate)} planned` : ""}. A job's cost is the provider's bill once it is in, an estimate until then.</p>
          <BarList bars={costs.map((j) => {
            const cs = (j as { cost_status?: CostStatus }).cost_status;
            return { key: j.id, label: j.title, value: j.cost_usd || 0, text: money(j.cost_usd),
              note: cs ? costText(cs, money) : j.cost_source && j.cost_source !== "estimate" ? `${j.cost_source} bill` : "estimate" };
          })} />
        </section>
      )}
    </div>
  );
}

/** The headline sentence: what the paired comparison supports, and no more. */
function answer(c: Comparison | undefined): string {
  if (!c || !c.candidate) return c?.provisional ? "An evaluation is running. Nothing is scored yet." : "Nothing scored in this chat yet. Score a model on the held-out tasks to start.";
  const cand = name(c.candidate.name);
  if (!c.available || !c.baseline) return `Only ${cand} is scored in this chat, so there is no comparison yet. Score the base model on the same held-out tasks to compare.`;
  const base = name(c.baseline.name);
  if (!c.comparable) return `No conclusion: no task was graded for both ${base} and ${cand}.`;
  const { fixed, regressed } = c.counts;
  const net = fixed - regressed;
  const v = verdict(fixed, regressed);
  const on = `on ${plural(c.graded_both, "matched graded task")}`;
  const diff = net === 0 ? `${cand} passed as many tasks as ${base} ${on}` : `${cand} passed ${Math.abs(net)} ${net > 0 ? "more" : "fewer"} ${Math.abs(net) === 1 ? "task" : "tasks"} than ${base} ${on}`;
  if (c.provisional) return `Provisional: ${diff}. An evaluation is still running, so this can change.`;
  const tail = v === "better" ? " That gap is larger than chance would explain." : v === "worse" ? " That loss is larger than chance would explain."
    : fixed + regressed === 0 ? "" : ` With ${plural(fixed + regressed, "task")} changing, chance could explain this: not a measured ${net >= 0 ? "improvement" : "regression"}.`;
  if (v === "close" && (fixed === 0 || regressed === 0)) { // every change one way, but too few to call it
    const k = fixed || regressed, way = fixed ? "improved" : "got worse";
    const what = k === c.graded_both ? `All ${plural(k, "task")} ${way}` : `${plural(k, "task")} ${way} and none ${fixed ? "regressed" : "improved"}`;
    return `${what}. The evaluation is still too small to establish a reliable ${fixed ? "gain" : "loss"}.`;
  }
  return `${diff}.${tail}`;
}

const ORDER: Change[] = ["regressed", "fixed", "unchanged_pass", "unchanged_fail"];
const WORD: Record<Change, string> = { regressed: "Regressed", fixed: "Fixed", unchanged_pass: "Still passing", unchanged_fail: "Still failing",
  ungraded: "Ungraded on one side", incomparable: "Scored differently", new: "Only the candidate scored", dropped: "Only the baseline scored" };
/** One attempt reads Passed/Failed; several read as their rate, e.g. "2/4 · 50%". */
const mark = (v: boolean | null, a?: Attempts | null) =>
  a && a.attempts > 1 ? `${a.passes}/${a.attempts} · ${Math.round(a.rate * 100)}%` : v == null ? "No verdict" : v ? "Passed" : "Failed";

function PairedComparison({ c }: { c: Comparison }) {
  const b = c.baseline, d = c.candidate!;
  const n = c.graded_both;
  const rows = (k: Change) => c.rows.filter((r) => r.change === k);
  const delta = c.rates?.delta_points;
  const side = (s: typeof b, label: string, rate: number | null | undefined, cls = "") => s && (
    <div className={`cmp-side ${cls}`}>
      <span className="df-tag">{label}</span>
      <span className="nm">{name(s.name)}</span>
      <b>{rate == null ? "—" : `${(rate * 100).toFixed(1)}%`}</b>
      <small>{rate == null ? "—" : s.attempts !== s.tasks ? `mean of ${n}` : `${Math.round(rate * n)}/${n}`} matched · scored {s.tasks} tasks{s.attempts !== s.tasks ? ` in ${s.attempts} attempts` : ""}</small>
    </div>
  );
  return (
    <section className="cmp" aria-label="Paired comparison on held-out tasks">
      {c.provisional && <p className="cmp-limits" role="status">Provisional · {c.running.map((r) => r.title || r.id).join(", ")} still running. No verdict until it finishes.</p>}
      {b && c.comparable && (
        <div className="cmp-sides">
          {side(b, "Baseline", c.rates?.baseline)}
          <div className="cmp-delta">{delta == null ? "" : <><b>{delta > 0 ? "+" : ""}{delta.toFixed(1)} pts</b>same {n} tasks</>}</div>
          {side(d, "Candidate", c.rates?.candidate, "cand")}
        </div>
      )}
      {b && c.comparable && <>
        <div className="cmp-bar" role="img" aria-label={ORDER.map((k) => `${WORD[k]} ${c.counts[k]}`).join(", ") + ` of ${n} matched graded tasks`}>
          {ORDER.map((k) => c.counts[k] ? <i key={k} className={`k-${k}`} style={{ flex: c.counts[k] }} title={`${WORD[k]} ${c.counts[k]}`} /> : null)}
        </div>
        <div className="cmp-counts">
          {ORDER.map((k) => <div key={k} className="cmp-count"><b><i className={`k-${k}`} aria-hidden="true" />{c.counts[k]}</b><span>{WORD[k]}</span></div>)}
        </div>
        <p className="cmp-den">Out of {plural(n, "task")} graded for both · {c.matched} matched by task id{c.counts.ungraded + c.counts.incomparable + c.counts.new + c.counts.dropped ? ` · ${c.counts.ungraded + c.counts.incomparable + c.counts.new + c.counts.dropped} left out` : ""}</p>
      </>}
      {c.limits.filter((l) => !l.includes("still running")).length > 0 && (
        <ul className="cmp-limits">{c.limits.filter((l) => !l.includes("still running")).map((l) => <li key={l}>{l[0].toUpperCase() + l.slice(1)}.</li>)}</ul>
      )}
      {b && c.rows.length > 0 && (
        <div className="cmp-groups">
          {(["regressed", "fixed", "ungraded", "incomparable", "new", "dropped"] as Change[]).map((k) => rows(k).length > 0 && (
            <div key={k} className="cmp-group">
              <h3>{WORD[k]} <small>{rows(k).length}</small></h3>
              <ul className="cmp-rows">{rows(k).map((r) => (
                <li key={r.task_id}><span className="mono">{r.task_id}</span>
                  <span className="chg"><span className={r.baseline === true ? "good" : r.baseline === false ? "bad" : ""}>{mark(r.baseline, r.baseline_attempts)}</span> → <b className={r.candidate === true ? "good" : r.candidate === false ? "bad" : ""}>{mark(r.candidate, r.candidate_attempts)}</b></span></li>
              ))}</ul>
            </div>
          ))}
          {rows("unchanged_pass").length + rows("unchanged_fail").length > 0 && (
            <details className="cmp-group df-details">
              <summary><h3>Unchanged <small>{rows("unchanged_pass").length + rows("unchanged_fail").length}</small></h3><span className="disclosure-caret" aria-hidden="true">▸</span></summary>
              <ul className="cmp-rows">{[...rows("unchanged_fail"), ...rows("unchanged_pass")].map((r) => (
                <li key={r.task_id}><span className="mono">{r.task_id}</span><span className="chg">{mark(r.baseline, r.baseline_attempts)} → {mark(r.candidate, r.candidate_attempts)}</span></li>
              ))}</ul>
            </details>
          )}
        </div>
      )}
    </section>
  );
}
