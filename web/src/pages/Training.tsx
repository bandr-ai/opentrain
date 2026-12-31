import { useState } from "react";
import type { Job } from "../api";
import { useApp } from "../App";
import { chatHref } from "../place";
import { changes, frameworkFact, frameworkText, gpuText, isLive, metricName, plural, RunJob, runHref, scoreText, settingName, settingText, type Training, TrainingRun } from "../training";
import { dur, money, NotLoaded, shortDate } from "../ui";
import { useResource } from "../useResource";
import { METHOD } from "./Climb";
import { fillComposer } from "./Composer";
import { JobLog } from "./JobLog";
import { Chips, Copy, Facts, Pairs, Pill, type State, Stats, Tabs, Tell } from "./kit";
import { LiveRun } from "./LiveRun";
import { Notes, Page, RunList, RunRow } from "./RunRows";
import { hasCharts, TrainCharts } from "./trainCharts";

// The chat's training runs, and one of them in full. A run opens on what a person asks first (did it work, how far did it
// get, what was it made with), with its curves, its settings, its model and its logs one tab away, each with its own link.

const SHOWS: [string, (r: TrainingRun) => boolean][] = [
  ["All", () => true], ["Running", isLive], ["Better", (r) => r.score?.verdict === "better"], ["Scored", (r) => !!r.score || r.own_scores.length > 0],
  ["Stopped early", (r) => !!r.stopped_early], ["Failed", (r) => r.state === "failed"]];

export default function TrainingPage({ sid, id, data, error }: { sid: string; id?: string; data?: Training; error?: Error | null }) {
  const [show, setShow] = useState("All");
  if (!data && error) return <Page title="Training"><NotLoaded what="the training runs" error={error} /></Page>;
  if (!data) return <Page title="Training"><p role="status" className="rv-muted">Loading…</p></Page>;
  const { runs } = data;
  if (id) {
    const [which, tab] = id.split("/");
    const run = runs.find((r) => r.id === which);
    return run ? <RunPage key={which} run={run} all={runs} tab={tab} />
      : <Page title="No such training run" back={{ label: "Training", href: chatHref(sid, "training") }}><p className="rv-muted">It may have been removed.</p></Page>;
  }
  if (runs.length === 1) return <RunPage key={runs[0].id} run={runs[0]} all={runs} />;  // nothing to choose from: the list would be a click for nothing
  const unscored = runs.filter((r) => r.state === "trained" && !r.own_scores.length && !r.stopped_early).length;
  const with_ = [...new Set(runs.filter((r) => r.framework?.by === "opentrain").map((r) => r.framework!.name))];
  const cost = runs.reduce((a, r) => a + r.cost_usd, 0);
  return (
    <Page title="Training" sub={runs.length ? [plural(runs.length, "run"), money(cost), with_.length && `trained with ${list(with_ as string[])}`].filter(Boolean).join(" · ") : undefined}>
      {!runs.length && <p className="rv-muted">No training run yet.</p>}
      {runs.length > 3 && <Chips label="Which runs" at={show} pick={setShow} of={SHOWS.map(([k, test]) => [k, runs.filter(test).length])} />}
      {runs.length > 0 && <RunList runs={runs.filter(SHOWS.find(([k]) => k === show)![1])} among={runs} />}
      {unscored > 0 && <p className="pf-tell">{unscored === runs.length ? "No run here has a recorded score" : `${unscored} finished without a recorded score`}, so nothing says whether {unscored === 1 ? "it" : "they"} helped.{" "}
        <AskScores /></p>}
    </Page>
  );
}

/** Puts the request in the message box; the person sends it. `run`: for that run only. */
const AskScores = ({ run }: { run?: TrainingRun }) => <button className="link-ish" onClick={() => fillComposer(
  `Record what ${run ? `the training run "${run.title}" (${run.id})` : "each finished training run in this chat"} scored: write outputs.json beside its results, with the model, the metric, the base's score on the same test, and which way is better. Use only numbers already in its logs or results, and say ${run ? "so if it was" : "which runs were"} never scored.`)}>
  Ask the agent to record {run ? "it" : "them"}</button>;

const PLACES: Record<string, string> = { modal: "Modal", runpod: "RunPod", colab: "Google Colab", local: "this computer" };
/** Where its GPU was, when that is a place and not a note the script left ("tinker free model"). */
const placeOf = (r: TrainingRun) => PLACES[r.where || ""] || "";
const list = (xs: string[]) => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);

/** Where a run stands, for its heading. Only a score OpenTrain checked makes it green. */
function standing(r: TrainingRun): [State, string] {
  if (isLive(r)) return ["busy", r.state === "scoring" ? "Scoring" : "Training"];
  if (r.state === "failed") return ["bad", "Failed"];
  if (r.stopped_early) return ["warn", "Stopped early"];
  if (r.score) return ({ better: ["good", "Better than the base"], worse: ["bad", "Worse than the base"], unclear: ["plain", "No clear change"], no_base: ["plain", "Scored"], practice: ["plain", "No test score yet"] } as Record<string, [State, string]>)[r.score.verdict];
  return r.state === "stopped" ? ["plain", "Stopped"] : ["plain", "Finished"];
}

const SIDE: Record<string, string> = { better: "Better than the base", worse: "Worse than the base", unclear: "Too close to the base to call", no_base: "The base was not scored on this test", practice: "Practice rows, used to choose between tries: the test decides" };

type Ran = Job & { command?: string; observed?: Record<string, number | string>; runtime?: { clock?: { last?: (number | null)[] } };
  differs_from_design?: string[]; loss?: number | null };

function RunPage({ run: r, all, tab }: { run: TrainingRun; all: TrainingRun[]; tab?: string }) {
  const job = useResource<Ran>(r.main_job ? `/api/job/${encodeURIComponent(r.main_job)}` : null, {
    events: (e) => e.type === "job.updated" && e.data?.id === r.main_job && !!e.data?.state, poll: isLive(r) ? 5000 : false }).data;
  const [state, word] = standing(r), parent = all.find((x) => x.id === r.parent), next = all.filter((x) => x.parent === r.id);
  const charts = !!job && hasCharts(job), f = r.framework;
  const tabs = [{ id: "", label: "Overview", on: true }, { id: "metrics", label: "Metrics", on: charts || !!r.trend }, { id: "config", label: "Config", on: true },
    { id: "model", label: "Model", on: r.models.length > 0 || next.length > 0 }, { id: "logs", label: "Logs", on: r.jobs.length > 0, n: r.jobs.length }]
    .filter((t) => t.on).map((t) => ({ ...t, href: runHref(r, t.id) }));
  const [name, which] = (tab || "").split(":"); // `logs:<job>`: that piece of work's log
  const at = tabs.some((t) => t.id === name) ? name : "";
  return (
    <Page title={r.title} pill={<Pill state={state}>{word}</Pill>} back={all.length > 1 ? { label: "Training", href: chatHref(r.chat, "training") } : undefined}
      under={<><Copy text={r.id}><code>{r.id}</code></Copy>
        <Facts facts={[
          { icon: "model", label: "Model", value: r.base_model?.split("/").pop(), title: r.base_model || "" },
          { icon: "data", label: "Data", value: r.data.length > 0 && <Data run={r} /> },
          { icon: "framework", label: "Framework", value: frameworkFact(f), title: f?.by === "opentrain" ? "What OpenTrain trained it with" : "Nothing recorded what really trained it" },
          { icon: "run", label: "Method", value: METHOD[r.method || ""] || r.method },
          { icon: "gpu", label: "GPU", value: gpuText(r) && [gpuText(r), placeOf(r)].filter(Boolean).join(" on ") },
          { icon: "when", label: "Started", value: r.started && shortDate(r.started * 1000) },
          { icon: "from", label: "Continues", value: parent && <a href={runHref(parent)}>{parent.title}</a> },
        ]} />
        <Tabs label="This run" at={at} tabs={tabs} /></>}>
      {at === "metrics" ? job ? <Metrics job={job} /> : <p role="status" className="rv-muted">Loading…</p> : at === "config" ? <Config run={r} job={job} /> : at === "model" ? <Model run={r} next={next} />
        : at === "logs" ? <Logs run={r} which={which} /> : <Overview run={r} all={all} job={job} charts={charts} />}
    </Page>
  );
}

const Data = ({ run: r }: { run: TrainingRun }) => <>{r.data.slice(0, 3).map((d, i) => <span key={d.name}>{i > 0 && ", "}{d.kind === "dataset"
  ? <a href={chatHref(r.chat, "data", d.name)}>{d.name}</a> : <span title={d.name}>{d.name.split("/").pop()}</span>}</span>)}{r.data.length > 3 && ` and ${r.data.length - 3} more`}</>;

/** The first line of a note a trainer left when something in the result needs care. */
const warned = (job?: Ran) => (job?.state !== "running" && /^Warning: /.test(job?.detail || "") ? job!.detail!.slice(9).split(" · ")[0] : "");

function Overview({ run: r, all, job, charts }: { run: TrainingRun; all: TrainingRun[]; job?: Ran; charts: boolean }) {
  const { artifacts } = useApp();
  const f = r.framework, s = r.steps, trained = r.jobs.find((j) => j.id === r.main_job)?.time;
  const compared = (artifacts || []).filter((a) => a.kind === "eval_comparison" && a.session_id === r.chat && r.models.some((m) => a.title.startsWith(`${m.name} vs `)));
  // the run before it that got anywhere: what was changed for this one
  const before = all.slice(all.indexOf(r) + 1).find((x) => x.method === r.method && !x.stopped_early && x.state !== "failed" && x.script === r.script);
  const changed = before ? changes(before, r) : [];
  const care = warned(job);
  return <>
    {r.stopped_early && <Tell>It stopped {s?.done && s.of ? `at step ${s.done.toLocaleString()} of ${s.of.toLocaleString()}` : "before the end"} and kept what it had learned by then, so its model is only partly trained.</Tell>}
    {f?.instead_of && <Tell>{f.instead_of.name} failed before the first step, so OpenTrain trained it with {f.name === "OpenTrain trainer" ? "its own trainer" : `${f.name} in its own loop`} instead.
      {f.instead_of.why && <> The error: <code>{f.instead_of.why}</code></>}</Tell>}
    {care && <Tell>{care[0].toUpperCase() + care.slice(1)}</Tell>}
    {r.error && <pre className="err small tr-error">{r.error}</pre>}
    <Stats stats={[
      s?.of || s?.done ? { label: "Steps", value: (s.done ?? 0).toLocaleString(), of: s.of && s.done !== s.of ? `of ${s.of.toLocaleString()}` : undefined, bar: s.of && s.done !== s.of ? (s.done ?? 0) / s.of : undefined } : null,
      r.examples ? { label: "Examples", value: r.examples.toLocaleString() } : null,
      r.trend && !charts ? { label: r.trend.of === "loss" ? "Loss" : "Reward", value: num(r.trend.last), of: `from ${num(r.trend.first)}` } : null,
      trained?.started && trained.ended ? { label: "Training time", value: dur(trained.ended - trained.started) } : null,
      { label: "Cost", value: money(r.cost_usd), of: r.cost_estimated ? "partly estimated" : undefined },
    ]} />
    {!r.scores.length && !r.own_scores.length && r.state === "trained" && !r.stopped_early && <p className="pf-tell">No score was recorded for this run, so nothing says whether it helped. <AskScores run={r} /></p>}
    {(r.scores.length > 0 || r.own_scores.length > 0) && <section><h2>Scores</h2>
      <div className="rv-card tr-list">
        {r.scores.map((x, i) => { const body = <>
          <span className="tr-what"><strong>{x.on}{x.final ? " · final test" : x.split === "practice" ? " · practice rows" : ""}</strong><small>{x.both ? `Only ${x.both.rows} of ${x.both.of} rows were graded for both, too few to compare` : x.split === "train" ? "Training rows, so it does not say the model got better" : SIDE[x.verdict]}{x.graded ? ` · ${x.graded} graded` : ""}</small></span>
          <Bars value={x.value} base={x.base} metric={x.metric} /></>;
          return x.eval ? <a key={x.eval} className="tr-row is-score" href={`#/evals/${encodeURIComponent(x.eval)}`}>{body}</a> : <div key={i} className="tr-row is-score">{body}</div>; })}
        {r.own_scores.map((x, i) => <div key={`own${i}`} className="tr-row is-score">
          <span className="tr-what"><strong>{metricName(x.metric)}</strong><small>Reported by its own script; OpenTrain did not check it{x.rows ? ` · ${x.rows} rows` : ""}</small></span>
          <Bars value={x.value} base={x.base ?? null} metric={x.metric} /></div>)}
      </div></section>}
    {job?.state === "running" ? <LiveRun job={job} /> : charts && <TrainCharts job={job!} only="main" />}
    {r.jobs.length > 1 && <section><h2>What it took</h2><ol className="kt-steps">{[...r.jobs].sort((a, b) => (a.time?.created || 0) - (b.time?.created || 0)).map((j) => <Work key={j.id} run={r} job={j} />)}</ol></section>}
    {changed.length > 0 && <section><h2>Changed since <a href={runHref(before!)}>{before!.title}</a></h2>
      <div className="rv-card tr-facts"><dl>{changed.map((c) => <Change key={c.what} {...c} />)}</dl></div></section>}
    <Notes about={[{ kind: "run", id: r.id }, ...r.models.map((m) => ({ kind: "model" as const, id: m.name }))]} also={compared} />
  </>;
}

const num = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 0.01 || v === 0 ? String(+v.toFixed(3)) : v.toPrecision(2));
const Change = ({ what, from, to }: { what: string; from: string; to: string }) => <><dt>{what[0].toUpperCase() + what.slice(1)}</dt><dd><span className="rv-muted">{from}</span> → {to}</dd></>;

function Metrics({ job }: { job: Ran }) {
  const o = job.observed ?? {}, n = (k: string) => (typeof o[k] === "number" ? o[k] as number : null);
  const peak = n("peak_memory_gb"), memory = n("memory_gb"), busy = n("utilization"), read = job.runtime?.clock?.last?.[2];
  return <>
    <TrainCharts job={job} />
    {(peak || busy || n("seconds_per_step")) && <section><h2>The machine</h2><Stats stats={[
      peak ? { label: "GPU memory, peak", value: `${Math.round(peak)} GB`, of: memory && `of ${Math.round(memory)}`, bar: memory ? peak / memory : undefined } : null,
      busy != null ? { label: "GPU busy", value: `${Math.round(busy * 100)}%`, bar: busy } : null,
      n("seconds_per_step") ? { label: "Per step", value: dur(n("seconds_per_step")) } : null,
      n("tokens_per_s") ? { label: "Speed", value: Math.round(n("tokens_per_s")!).toLocaleString(), of: "tokens/s" } : null,
      read ? { label: "Tokens read", value: read >= 1e6 ? `${(read / 1e6).toFixed(1)}M` : Math.round(read).toLocaleString() } : null,
    ]} /></section>}
  </>;
}

function Config({ run: r, job }: { run: TrainingRun; job?: Ran }) {
  const f = r.framework, lora = Object.entries(r.settings).filter(([k]) => k.startsWith("lora")), rest = Object.entries(r.settings).filter(([k]) => !k.startsWith("lora"));
  const pair = ([k, v]: [string, unknown]): [string, string] => { const n = settingName(k); return [n[0].toUpperCase() + n.slice(1), settingText(v)]; };
  return <>
    {!!job?.differs_from_design?.length && <Tell>Not as the recipe says: {job.differs_from_design.join("; ")}.</Tell>}
    <Pairs title="Framework" of={[[f?.by === "opentrain" || !f ? "Trained with" : f.by === "asked" ? "Asked for" : f.by === "service" ? "Runs on" : "Its script imports", f ? frameworkText(f) : "Not known: no record says, and the script does not either"],
      ["Set up by", f && (f.by === "script" || f.by === "service" ? "The agent's own script" : "OpenTrain")], ["Asked for", f?.instead_of?.name],
      ["With", f && [...Object.entries(f.libs ?? {}).map(([k, v]) => `${k} ${v}`), ...(f.also ?? [])].join(", ")]]} />
    <Pairs title="Training" of={[["Method", METHOD[r.method || ""] || r.method], ["Started from", r.base_model], ...rest.map(pair)]} />
    <Pairs title="LoRA" of={lora.map(pair)} />
    <Pairs title="Machine" of={[["GPU", gpuText(r)], ["Where", placeOf(r) || r.where]]} />
    {r.script && job?.command && <section><div className="tr-head"><h2>Command</h2><Copy text={job.command} /></div><pre className="kt-code">{job.command}</pre></section>}
  </>;
}

function Model({ run: r, next }: { run: TrainingRun; next: TrainingRun[] }) {
  const said: Record<string, string> = { proposed: "Not in use yet", promoted: "In use", rejected: "Not kept" };
  return <>
    {r.models.length > 0 && <div className="rv-card tr-list">{r.models.map((m) => <div key={m.name} className="tr-row is-note">
      <span className="tr-what"><strong title={m.name}>{m.name.replace(/\/+$/, "").split("/").pop()}</strong><small>{[m.kind === "version" ? "Version kept by OpenTrain" : m.said ? "Named by the script" : "Weights the script wrote",
        r.base_model && `from ${r.base_model.split("/").pop()}`, (m.partial || r.stopped_early) && "partly trained"].filter(Boolean).join(" · ")}</small></span>
      <span className="tr-cost">{m.kind === "version" ? said[m.decision || ""] ?? m.decision : <Copy text={m.name}>Copy path</Copy>}</span></div>)}</div>}
    {next.length > 0 && <section><h2>Trained further in</h2><div className="rv-card tr-list">{next.map((x) => <RunRow key={x.id} run={x} />)}</div></section>}
  </>;
}

const DID: Record<Job["state"], [State, string]> = { running: ["busy", "Running"], succeeded: ["plain", "Done"], failed: ["bad", "Failed"], cancelled: ["plain", "Stopped"] };

function Logs({ run: r, which }: { run: TrainingRun; which?: string }) {
  const job = r.jobs.find((j) => j.id === (which || r.main_job)) ?? r.jobs[0];
  return <>
    {r.jobs.length > 1 && <ol className="kt-steps">{r.jobs.map((j) => <Work key={j.id} run={r} job={j} on={j.id === job.id} />)}</ol>}
    <p className="pf-tell">{job.why && `${job.why[0].toUpperCase()}${job.why.slice(1)}. `}<a href={`#/jobs/${encodeURIComponent(job.id)}`}>Its result, command and any error</a></p>
    <JobLog key={job.id} job={job} />
  </>;
}

/** One piece of the run's work: what it was, how it went, and why it belongs to this run. */
function Work({ run, job: j, on }: { run: TrainingRun; job: RunJob; on?: boolean }) {
  const [state, word] = DID[j.state] ?? ["plain", j.state];
  return <li><a href={runHref(run, `logs:${j.id}`)} aria-current={on || undefined} title={j.why}><Pill state={j.state === "succeeded" ? "good" : state}>{j.title}</Pill>
    <small>{[j.state !== "succeeded" && word, j.smoke && "small test", j.time?.started && j.time.ended && dur(j.time.ended - j.time.started), money(j.cost_usd), j.shared && "shared with another run"].filter(Boolean).join(" · ")}</small></a></li>;
}

/** A score and its base on one scale. */
function Bars({ value, base, metric }: { value: number | null; base: number | null; metric?: string | null }) {
  const top = Math.max(1e-9, Math.abs(value ?? 0), Math.abs(base ?? 0), RATEISH(value, base) ? 1 : 0);
  const bar = (label: string, x: number | null, cls: string) => x != null && <span className={`tr-bar ${cls}`}><small>{label}</small>
    <i aria-hidden="true"><b style={{ width: `${Math.max(1, (100 * Math.abs(x)) / top)}%` }} /></i><em>{scoreText(x, metric)}</em></span>;
  return <span className="tr-bars">{bar("This run", value, "")}{bar("Base", base, "is-base")}</span>;
}
const RATEISH = (a: number | null, b: number | null) => [a, b].every((x) => x == null || (x >= 0 && x <= 1));
