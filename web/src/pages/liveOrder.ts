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

/** The run a planned step stands on. A step can be run many times (stopped, failed, tried again), so it is never judged
 *  by its first job alone: whatever runs for it now, else its latest run. A smoke run or a score made under it is
 *  not the step itself, so that one counts only while it runs; a run still being started has nothing to say yet. */
export function currentRun(step: PlanStep, runs: PlanStep[]): PlanStep {
  if (step.skipped || step.state === "skipped") return step;
  const all = [step, ...runs].filter((s) => s.job_id);
  const going = all.filter((s) => s.state === "running");
  if (going.length) return going[going.length - 1];
  const own = all.filter((s) => s === step || (s.kind === step.kind && !!s.smoke === !!step.smoke));
  return own[own.length - 1] ?? step;
}

/** Failed jobs nothing has put right: no later run of the same step worked, and the step is still in the plan. A
 *  job outside the plan is behind once later work succeeded. The agent saying it is fixed does not count. */
export function openFailures(jobs: Job[], plan?: Plan | null): Job[] {
  const steps = plan?.steps || [];
  const stepOf = (j: Job) => {
    const s = steps.find((x) => x.job_id === j.id) ?? steps.find((x) => x.id === j.plan_step_id);
    return s ? s.of || s.id : null;
  };
  const planned = (j: Job) => !!j.plan_step_id;
  return jobs.filter((j) => {
    if (j.state !== "failed" || !isWork(j)) return false;
    const step = stepOf(j);
    if (planned(j) && steps.length && !step) return false; // the plan moved on without this step
    if (step && steps.some((s) => s.id === step && s.skipped)) return false;
    return !jobs.some((k) => k.state === "succeeded" && startedAt(k) >= startedAt(j) && k.id !== j.id
      && (step ? stepOf(k) === step : isWork(k)));
  }).sort((a, b) => endedAt(b) - endedAt(a));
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
