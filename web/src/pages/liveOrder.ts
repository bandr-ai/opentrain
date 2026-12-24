import type { Job, Plan, PlanStep } from "../api";
import type { Artifact } from "./Artifacts";

// What Live shows, worked out from the records alone. No model is asked and nothing is remembered between calls: the
// same records always give the same answer, so a reload, a restart or a silent agent cannot leave Live on an old step.

export type Spot = "plan" | "decision" | "running" | "failed" | "result" | "scores" | "data" | "notes" | "recipe";

export const ended = (j: Job) => j.state !== "running";
const endedAt = (j: Job) => j.time?.ended || 0;
const startedAt = (j: Job) => j.time?.started || j.time?.created || 0;
export const written = (a: { created: string }) => Date.parse(a.created) / 1000 || 0;
/** A subagent's own job (a review, a search) is part of the agent's work, not a step of the project. */
export const isWork = (j: Job) => j.kind !== "subagent";

/** Failed jobs nothing has put right. A step's failures are behind once the step is done or dropped (the server says
 *  so), or a later run of it worked; while it runs again they step aside, and come back if that run ends badly. A job
 *  on no step is behind once later work succeeded. The agent saying it is fixed does not count. A step that
 *  failed five times is one failure, its latest: the others are under Runs. */
export function openFailures(jobs: Job[], plan?: Plan | null): Job[] {
  const steps = (plan?.steps || []).filter((s) => !s.of && !s.unfiled);
  const runsOf = (s: PlanStep) => s.all_runs?.map((r) => r.job_id) ?? (s.job_id ? [s.job_id] : []);
  const stepOf = (j: Job) => steps.find((s) => runsOf(s).includes(j.id));
  const loose = new Set((plan?.steps || []).filter((s) => s.unfiled).map((s) => s.job_id));
  const told = new Set<PlanStep>();
  return jobs.filter((j) => {
    if (j.state !== "failed" || !isWork(j)) return false;
    const step = stepOf(j);
    if (!step && j.plan_step_id && steps.length && !loose.has(j.id)) return false; // the plan moved on without it
    if (step && (step.state === "running" || step.state === "succeeded" || step.state === "skipped" || step.skipped)) return false;
    return !jobs.some((k) => k.state === "succeeded" && startedAt(k) >= startedAt(j) && k.id !== j.id
      && (step ? stepOf(k) === step : isWork(k)));
  }).sort((a, b) => endedAt(b) - endedAt(a)).filter((j) => {
    const step = stepOf(j);
    if (!step) return true;
    return !told.has(step) && !!told.add(step);
  });
}

/** The one thing to show in full: what needs the person, then what runs, then whatever is newest. */
export function spotOf(x: { planPending: boolean; decisions: Artifact[]; jobs: Job[]; plan?: Plan | null;
  data: Artifact[]; scores: Artifact[]; notes: Artifact | null; recipe: Artifact | null }): Spot | null {
  if (x.planPending) return "plan";
  if (x.decisions.length) return x.decisions.some((a) => a.tab === "metrics") ? "scores" : "decision";
  if (x.jobs.some((j) => !ended(j) && isWork(j))) return "running";
  const failed = new Set(openFailures(x.jobs, x.plan).map((j) => j.id));
  const news: [Spot, number][] = [
    ...x.jobs.filter((j) => ended(j) && isWork(j)).map((j): [Spot, number] =>
      [failed.has(j.id) ? "failed" : j.kind === "eval" && j.state === "succeeded" ? "scores" : "result", endedAt(j)]),
    ...x.data.map((a): [Spot, number] => ["data", written(a)]),
    ...x.scores.map((a): [Spot, number] => ["scores", written(a)]),
    ...(x.notes ? [["notes", written(x.notes)] as [Spot, number]] : []),
    ...(x.recipe ? [["recipe", written(x.recipe)] as [Spot, number]] : []),
  ];
  if (!news.length) return null;
  const [spot, at] = news.reduce((a, b) => (b[1] > a[1] ? b : a));
  // notes written about a score or a data page follow it by moments: they explain it, they do not replace it
  if (spot === "notes") {
    const about = news.filter(([s, t]) => (s === "scores" || s === "data" || s === "failed") && at - t < 600).sort((a, b) => b[1] - a[1])[0];
    if (about) return about[0];
  }
  return spot;
}
