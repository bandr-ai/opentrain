import { ExperimentCard, experimentCost } from "./Experiment";
import { Job } from "../api";
import { useApp } from "../App";
import { dur, money, Monkey, pct, Progress, useNow } from "../ui";
import { useResource } from "../useResource";
import { JobLogFold, JobPhaseLine, useJobTail } from "./JobPhase";
import { TabPages } from "./Artifacts";
import { RecipeCard, useRecipes } from "./Recipes";

// A chat's Runs tab: each job in full. What it ran on (provider, GPU, the card it actually got), what that
// costs an hour, its settings, how long it took and what it cost, with its live phase and log.

type Run = {
  experiment?: Job["experiment"]; result?: Job["result"];
  id: string; title: string; kind: string; state: string; progress?: number | null; detail?: string; error?: string | null;
  version?: string | null; cost_usd?: number | null; cost_source?: string | null; estimate_usd?: number | null;
  time: { created?: number; started?: number; ended?: number }; seconds?: number | null;
  provider?: string | null; gpu?: string | string[] | null; device?: string | null; usd_per_hour?: number | null; model?: string | null;
  app?: string | null; backend_job?: string; settings?: Record<string, string | number | boolean> | null; examples?: number | null;
  loss?: number | null; reward?: number | null; command?: string | null; workdir?: string | null; pid?: number | null;
};

const KIND: Record<string, string> = { train: "training", eval: "scoring", sample: "solving tasks", mine: "making tasks", command: "command" };

export function ChatRuns({ sid }: { sid: string }) {
  const { jobs } = useApp();
  const { data } = useResource<Run[]>(`/api/session/${sid}/runs`, { events: (e) => e.type.startsWith("job."), poll: 20000 });
  const runs = data || [];
  const recipes = useRecipes(sid);
  const running = runs.filter((r) => r.state === "running");
  const spent = runs.reduce((a, r) => a + (r.cost_usd || 0), 0);
  const gpuSeconds = runs.filter((r) => r.gpu || r.device).reduce((a, r) => a + (r.seconds || 0), 0);
  return (
    <div className="now tabpage">
      <header className="now-head">
        <h1>Runs</h1>
        <p className="faint small">Every job this chat started: what it ran on, its settings, how long it took and what it cost.</p>
      </header>
      <RecipeCard title="This run's training recipe" part={recipes?.training}
        empty="Not chosen yet. The agent writes it when it picks how this run trains; what the training job actually used shows beside it." />
      <TabPages sid={sid} tab="runs" />
      {!data && <p className="faint"><span className="spinner" /> loading…</p>}
      {data && runs.length === 0 && <div className="quiet"><Monkey size={56} mood="sleeping" /><p>No jobs yet. Once the plan is approved, each step shows up here as it runs.</p></div>}
      {runs.length > 0 && (
        <div className="stats">
          <div className="stat"><b>{runs.length}</b><span>jobs</span></div>
          <div className="stat"><b>{running.length}</b><span>running now</span></div>
          <div className="stat"><b>{dur(gpuSeconds) || "0s"}</b><span>on GPUs</span></div>
          <div className="stat"><b>{money(spent)}</b><span>known spend{runs.some((r) => !r.cost_source) ? " · incomplete" : ""}</span></div>
        </div>
      )}
      {runs.map((r) => <RunCard key={r.id} run={r} job={jobs.find((j) => j.id === r.id)} />)}
    </div>
  );
}

function RunCard({ run, job }: { run: Run; job?: Job }) {
  return ["sample", "eval"].includes(run.kind) ? <ExperimentCard job={job || run as Job} compact /> : <OtherRunCard run={run} job={job} />;
}

function OtherRunCard({ run, job }: { run: Run; job?: Job }) {
  const live = run.state === "running";
  const now = useNow(live);
  const { lines } = useJobTail(job || (run as unknown as Job), !!job);
  const secs = live && run.time.started ? now - run.time.started : run.seconds;
  const gpu = Array.isArray(run.gpu) ? run.gpu.join(" or ") : run.gpu;
  const tone = live ? "busy" : run.state === "succeeded" ? "good" : run.state === "failed" ? "bad" : "";

  return (
    <section className="now-card run">
      <div className="row">
        <span className={`dot ${tone}`} />
        <a className="grow" href={`#/jobs/${encodeURIComponent(run.id)}`}><b>{run.title}</b></a>
        <span className="label">{KIND[run.kind] || run.kind} · {live ? (run.progress != null ? pct(run.progress) : "running") : run.state}</span>
      </div>
      {job && <JobPhaseLine job={job} lines={lines} />}
      {live && <Progress value={run.progress} />}
      <dl className="kv run-kv">
        {run.command && <><dt>Command</dt><dd className="mono small">{run.command.slice(0, 300)}{run.workdir ? <span className="faint"> · in {run.workdir}</span> : null}</dd></>}
        {!run.command && run.pid != null && <><dt>Process</dt><dd className="mono small">pid {run.pid}{run.workdir ? <span className="faint"> · in {run.workdir}</span> : null}</dd></>}
        {run.provider && <><dt>Where</dt><dd>{run.provider}{run.app ? <span className="faint mono small"> · {run.app}</span> : null}</dd></>}
        {(gpu || run.device) && <><dt>GPU</dt><dd>{run.device || gpu}{run.device && gpu && !String(gpu).includes(run.device) ? <span className="faint"> (asked for {gpu})</span> : null}</dd></>}
        {run.usd_per_hour != null && <><dt>Rate</dt><dd>{money(run.usd_per_hour)}/hour</dd></>}
        {run.model && <><dt>Model</dt><dd className="mono small">{run.model}</dd></>}
        {run.examples != null && <><dt>Examples</dt><dd>{run.examples}</dd></>}
        {run.settings && Object.keys(run.settings).length > 0 && <><dt>Settings</dt><dd className="mono small">
          {Object.entries(run.settings).map(([k, v]) => `${k.replace(/_/g, " ")} ${String(v)}`).join(" · ")}</dd></>}
        <dt>Time</dt><dd>{secs != null ? dur(secs) : "—"}{run.time.started ? <span className="faint"> · started {new Date(run.time.started * 1000).toLocaleTimeString()}</span> : null}</dd>
        <dt>Cost</dt><dd>{experimentCost(run as Job)}</dd>
        {(run.loss != null || run.reward != null) && <><dt>Last step</dt><dd>{run.loss != null ? `loss ${run.loss.toFixed(3)}` : ""}{run.loss != null && run.reward != null ? " · " : ""}{run.reward != null ? `reward ${pct(run.reward)}` : ""}</dd></>}
        {run.version && <><dt>Made</dt><dd className="mono small">{run.version}</dd></>}
      </dl>
      {run.error && run.state !== "succeeded" && <pre className="err small">{run.error.slice(0, 600)}</pre>}
      {job && <JobLogFold job={job} lines={lines} peekLines={live ? 8 : 3} />}
    </section>
  );
}
