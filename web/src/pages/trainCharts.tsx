import { At, Job, Pt } from "../api";
import { dur, pct } from "../ui";
import { ReactNode } from "react";
import { LineChart, PROGRESS, Second, smoothed, XAxis } from "./charts";

// A training job's charts. Which ones show is not fixed: the server recommends (the method's main chart, plus
// any chart a warning points at: `charts_auto`), and the agent decides (`charts`, set with its job_charts tool,
// each with a reason). Any series the job reports can be charted, including a script's own numbers. The x axis
// is chosen the same way: steps, epochs, rounds, candidates, time or progress, whichever the run reported.

type Pts = Pt[];
type Choice = { live: string[]; metrics: string[]; why?: Record<string, string>; by?: string; x?: string };
type Warning = { chart: string; why: string };
type JobCharts = { charts?: Choice | null; charts_auto?: (Choice & { warnings?: Warning[] }) | null };

const count = (v: number) => String(Math.round(v));
const toks = (v: number) => `${Math.round(v)} tok`;
const RATE: [number, number] = [0, 1], ZERO: [number, number] = [0, 0];

type Look = { label: string; format?: (v: number) => string; domain?: [number, number]; note: string };

/** How to draw and explain each known series; anything else is drawn plainly under its own name. */
function look(name: string, method: string): Look {
  switch (name) {
    case "loss": return { label: "loss", note: method === "sft"
      ? "Both should fall. If validation turns back up while training loss keeps falling, the model is memorising its training set."
      : "Training loss: it should fall and level off." };
    case "reward": return { label: method === "rejection" ? "samples correct" : "reward", format: pct, domain: RATE, note:
      method === "rejection" ? "Share of all samples that were correct. These correct answers are what it trains on next."
      : method === "opd" ? "Grader score of the student's answers. Should rise as it moves toward the teacher."
      : "Mean grader score on the training prompts, per step. It should climb; flat means nothing is being learned." };
    case "signal": return { label: "prompts with signal", format: pct, domain: RATE,
      note: "Share of prompts whose samples disagreed. Only those teach anything. Near 0% means every sample is all right or all wrong: the task is too easy or too hard." };
    case "kl": return method === "opd"
      ? { label: "distance to teacher (KL)", domain: ZERO, note: "How differently the student and the teacher would write the student's own answers. It should fall; flat means the student is not catching up." }
      : { label: "distance from start (KL)", domain: ZERO, note: "How far the model has moved from where it began. A sudden jump while reward climbs can mean it found a loophole in the grader." };
    case "length": return { label: "answer length", format: toks, domain: ZERO, note: "Average answer length. A steady climb can mean it pads answers to win reward." };
    case "solved": return { label: "prompts solved", format: pct, domain: RATE, note: "Share of training prompts with at least one correct sample this round. Rising round to round means the model is getting better." };
    case "kept": return { label: "answers kept", format: count, domain: ZERO, note: "Correct answers kept to train on this round. Few kept means little to learn from." };
    case "best": return { label: "best prompt so far", format: pct, domain: RATE,
      note: "Each dot is a prompt GEPA wrote and scored on held-out rows; the line is the best so far. It only moves when a new prompt beats the old best." };
    case "token_acc": return { label: "token accuracy", format: pct, domain: RATE,
      note: "Share of answer tokens the model predicts exactly. It should rise; with validation, a widening gap means memorising." };
    case "val_loss": return { label: "validation loss", note: "Loss on rows held out from training. It should fall with training loss." };
    default: return { label: name.replace(/_/g, " "), note: "Reported by the run itself." };
  }
}

function methodOf(j: Job): string {
  return j.method || (j.series?.best ? "prompt" : "");
}

function seriesOf(j: Job): Record<string, Pts> {
  const out: Record<string, Pts> = {};
  if (j.curve?.length) out.loss = j.curve;
  if (j.reward_curve?.length) out.reward = j.reward_curve;
  for (const [k, v] of Object.entries(j.series || {})) if (v?.length) out[k] = v;
  return out;
}

const MAIN: Record<string, string> = { sft: "loss", rl: "reward", rejection: "solved", opd: "kl", prompt: "best", gepa: "best" };

/** What shows: the agent's choice, else the server's recommendation, else the method's main chart and the rest. */
function choiceOf(j: Job & JobCharts, have: Record<string, Pts>): Choice & { warnings: Warning[] } {
  const auto = j.charts_auto, warnings = auto?.warnings || [];
  if (j.charts?.live?.length) return { ...j.charts, warnings };
  if (auto?.live?.length) return { ...auto, warnings };
  const names = Object.keys(have).filter((k) => !(k === "val_loss" && have.loss) && !(k === "candidate" && have.best)
    && !(k === "val_token_acc" && have.token_acc));
  const main = MAIN[methodOf(j)];
  const first = main && have[main] ? main : names[0];
  return { live: first ? [first] : [], metrics: first ? [first, ...names.filter((n) => n !== first)] : [], warnings };
}

type Axis = "progress" | "step" | "epoch" | "round" | "candidate" | "time";
const AT_KEY: Record<Axis, keyof At | null> = { progress: null, step: "step", epoch: "epoch", round: "round", candidate: "candidate", time: "t" };
const X_FIRST: Record<string, Axis[]> = { sft: ["epoch", "step"], rl: ["step"], rejection: ["round", "step"], opd: ["step"], prompt: ["candidate"], gepa: ["candidate"] };

const whole = (v: number) => String(Math.round(v));
const clock = (v: number) => (v < 60 ? `${Math.round(v)}s` : v < 3600 ? `${Math.round(v / 60)}m` : `${(v / 3600).toFixed(1)}h`);

/** The x axis for this job: the agent's choice, else the server's, else the method's best one the points have. */
function axisOf(j: Job & JobCharts, have: Record<string, Pts>): Axis {
  const all = Object.values(have).flat();
  const ok = (a: Axis) => a === "progress" || (all.length > 0 && all.every((p) => p[2]?.[AT_KEY[a]!] !== undefined));
  for (const a of [j.charts?.x, j.charts_auto?.x, ...(X_FIRST[methodOf(j)] || ["step"])] as (Axis | undefined)[])
    if (a && a in AT_KEY && ok(a)) return a;
  return "progress";
}

function xAxis(a: Axis, j: Job, have: Record<string, Pts>): XAxis {
  const top = (k: keyof At) => Math.max(0, ...Object.values(have).flat().map((p) => p[2]?.[k] ?? 0));
  switch (a) {
    case "step": return { label: "step", format: whole, whole: true, domain: [0, j.steps_seen?.total || top("step")] };
    case "epoch": return { label: "epoch", format: (v) => (Number.isInteger(v) ? String(v) : v.toFixed(1)), domain: [0, j.epochs || top("epoch")] };
    case "round": return { label: "round", format: whole, whole: true, domain: [1, Math.max(2, top("round"))] };
    case "candidate": return { label: "candidate", format: whole, whole: true, domain: [1, Math.max(2, top("candidate"))] };
    case "time": return { label: "in", format: clock, domain: [0, top("t")] };
    default: return PROGRESS;
  }
}

/** Every place the reading is known, for the hover: "step 412 of 640 · epoch 1.4 · 1h 12m in". */
function describeAt(p: Pt, j: Job, x: Axis): string {
  const at = p[2] || {}, out: string[] = [];
  if (at.candidate !== undefined) out.push(`candidate ${at.candidate}`);
  if (at.round !== undefined) out.push(`round ${at.round}`);
  if (at.step !== undefined) out.push(`step ${at.step}${j.steps_seen?.total ? ` of ${j.steps_seen.total}` : ""}`);
  if (at.epoch !== undefined && (j.epochs || 0) > 1) out.push(`epoch ${at.epoch.toFixed(1)}`);
  if (at.t !== undefined) out.push(`${dur(at.t)} in`);
  if (!out.length || x === "progress") out.unshift(`${Math.round(p[0] * 100)}% through training`);
  return out.join(" · ");
}

export type Spec = { key: string; label: string; points: Pts; format?: (v: number) => string; second?: Second; note: string;
  domain?: [number, number]; why?: string; x: XAxis; describe: (i: number) => string;
  readout?: { text: ReactNode; warn?: boolean }; marks?: { x: number; label: string }[] };

const f3 = (v: number) => v.toFixed(3);

/** What the loss curves say now, from their own numbers: where validation was lowest, how far it has come back up,
 *  and where training loss is. Rising validation while training falls is memorising, said in words. */
function lossReadout(train: Pts, val: Pts | undefined, at: (p: Pt) => string): Spec["readout"] {
  if (train.length < 2) return undefined;
  const ys = train.map((p) => p[1]);
  const t = train.length > 40 ? smoothed(ys) : ys;
  const now = t[t.length - 1];
  if (!val?.length) return { text: <>Training loss went from <b>{f3(t[0])}</b> to <b>{f3(now)}</b>.</> };
  const best = val.reduce((a, b) => (b[1] < a[1] ? b : a)), last = val[val.length - 1];
  const up = last[1] - best[1];
  if (val.length >= 3 && last !== best && up > Math.max(0.01, best[1] * 0.03))
    return { warn: true, text: <>Validation loss was lowest at <b>{f3(best[1])}</b> ({at(best)}) and is up <b>+{f3(up)}</b> since,
      while training loss kept falling to <b>{f3(now)}</b>: the model is starting to memorise its training set.</> };
  if (last === best) return { text: <>Validation loss is still falling: <b>{f3(last[1])}</b> now, its lowest yet. Training
    loss <b>{f3(now)}</b>, a gap of <b>{f3(last[1] - now)}</b>.</> };
  return { text: <>Validation loss is close to its best (<b>{f3(best[1])}</b> at {at(best)}; <b>{f3(last[1])}</b> now). Training
    loss <b>{f3(now)}</b>.</> };
}

/** Where each epoch starts, on the chart's x axis (a dashed line each, labelled). */
function epochMarks(j: Job, a: Axis): Spec["marks"] {
  const n = j.epochs || 0, total = j.steps_seen?.total || 0;
  if (n < 2) return undefined;
  const at = (k: number) => (a === "epoch" ? k : a === "step" && total ? (total / n) * k : a === "progress" ? k / n : null);
  return Array.from({ length: n - 1 }, (_, i) => i + 1).flatMap((k) => { const x = at(k); return x == null ? [] : [{ x, label: `epoch ${k + 1}` }]; });
}

export function chartsFor(j: Job, where: "live" | "metrics" = "metrics"): Spec[] {
  const have = seriesOf(j);
  const c = choiceOf(j as Job & JobCharts, have);
  const m = methodOf(j);
  const a = axisOf(j as Job & JobCharts, have), key = AT_KEY[a];
  const onX = (pts: Pts): Pts => (key ? pts.map((p) => [p[2]![key]!, p[1], p[2]] as Pt) : pts);
  const x = xAxis(a, j, have);
  const at = (p: Pt) => (a === "progress" ? `${Math.round(p[0] * 100)}% through` : `${x.label} ${x.format(p[0])}`);
  const marks = epochMarks(j, a);
  return (where === "live" ? c.live : c.metrics).filter((n) => have[n]?.length).map((n) => {
    const l = look(n, m);
    const second: Second | undefined = n === "loss" && have.val_loss ? { label: "validation", points: onX(have.val_loss) }
      : n === "token_acc" && have.val_token_acc ? { label: "validation", points: onX(have.val_token_acc) }
      : n === "best" && have.candidate ? { label: "each candidate", points: onX(have.candidate), dots: true } : undefined;
    const warn = c.warnings.find((w) => w.chart === n)?.why;
    // the SFT note compares the two curves: without a validation curve it talks about training loss alone
    if (n === "loss" && !have.val_loss) l.note = "Training loss: it should fall and level off.";
    const points = onX(have[n]);
    return { key: n, ...l, points, second, why: c.why?.[n] || warn, x, marks,
      readout: n === "loss" ? lossReadout(points, n === "loss" && have.val_loss ? onX(have.val_loss) : undefined, at) : undefined,
      describe: (i: number) => describeAt(have[n][i], j, a) };
  }).filter((s) => s.points.length > 1 || (s.second?.points.length ?? 0) > 0);
}

export function TrainCharts({ job, only }: { job: Job; only?: "main" }) {
  const where = only === "main" ? "live" : "metrics";
  const specs = chartsFor(job, where);
  if (!specs.length) return null;
  const j = job as Job & JobCharts;
  const live = job.state === "running";
  const warnings = j.charts_auto?.warnings || [];
  return (
    <div className="train-charts">
      {warnings.length > 0 && <ul className="chart-warn">{warnings.map((w) => <li key={w.chart + w.why}>{w.why}</li>)}</ul>}
      {j.charts?.by === "agent" && <p className="chart-by">Charts chosen by the agent for this run</p>}
      <div className="chart-grid">
        {specs.map((c) => (
          <div key={c.key}>
            <LineChart label={c.label} points={c.points} format={c.format} second={c.second} domain={c.domain}
              readout={c.readout} marks={c.marks} full={where !== "live"}
              // on the live card the readout says it; the page of its own has room for the rule as well
              note={where === "live" && c.readout ? undefined
                : c.why && j.charts?.why?.[c.key] ? `${c.note} Watching because: ${c.why}` : c.note} live={live}
              x={c.x} describe={c.describe} height={where === "live" ? 170 : 240} />
          </div>
        ))}
      </div>
    </div>
  );
}
