import { Job } from "../api";
import { pct } from "../ui";
import { LineChart, Second } from "./charts";

// A training job's charts. Which ones show is not fixed: the server recommends (the method's main chart, plus
// any chart a warning points at: `charts_auto`), and the agent decides (`charts`, set with its job_charts tool,
// each with a reason). Any series the job reports can be charted, including a script's own numbers.

type Pts = [number, number][];
type Choice = { live: string[]; metrics: string[]; why?: Record<string, string>; by?: string };
type Warning = { chart: string; why: string };
export type JobCharts = { charts?: Choice | null; charts_auto?: (Choice & { warnings?: Warning[] }) | null };

const count = (v: number) => String(Math.round(v));
const toks = (v: number) => `${Math.round(v)} tok`;
const RATE: [number, number] = [0, 1], ZERO: [number, number] = [0, 0];

type Look = { label: string; format?: (v: number) => string; domain?: [number, number]; note: string; xLabel?: string };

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
    case "best": return { label: "best prompt so far", format: pct, domain: RATE, xLabel: "of candidates tried",
      note: "Each dot is a prompt GEPA wrote and scored on held-out rows; the line is the best so far. It only moves when a new prompt beats the old best." };
    case "val_loss": return { label: "validation loss", note: "Loss on rows held out from training. It should fall with training loss." };
    default: return { label: name.replace(/_/g, " "), note: "Reported by the run itself." };
  }
}

export function methodOf(j: Job): string {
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
  const names = Object.keys(have).filter((k) => !(k === "val_loss" && have.loss) && !(k === "candidate" && have.best));
  const main = MAIN[methodOf(j)];
  const first = main && have[main] ? main : names[0];
  return { live: first ? [first] : [], metrics: first ? [first, ...names.filter((n) => n !== first)] : [], warnings };
}

export type Spec = { key: string; label: string; points: Pts; format?: (v: number) => string; second?: Second; note: string;
  xLabel?: string; domain?: [number, number]; why?: string };

export function chartsFor(j: Job, where: "live" | "metrics" = "metrics"): Spec[] {
  const have = seriesOf(j);
  const c = choiceOf(j as Job & JobCharts, have);
  const m = methodOf(j);
  return (where === "live" ? c.live : c.metrics).filter((n) => have[n]?.length).map((n) => {
    const l = look(n, m);
    const second: Second | undefined = n === "loss" && have.val_loss ? { label: "validation", points: have.val_loss }
      : n === "best" && have.candidate ? { label: "each candidate", points: have.candidate, dots: true } : undefined;
    const warn = c.warnings.find((w) => w.chart === n)?.why;
    return { key: n, ...l, points: have[n], second, why: c.why?.[n] || warn };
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
      <div className={where === "live" ? "chart-stack" : "chart-pair"}>
        {specs.map((c) => (
          <div key={c.key}>
            <LineChart label={c.label} points={c.points} format={c.format} second={c.second} domain={c.domain}
              note={c.why && j.charts?.why?.[c.key] ? `${c.note} Watching because: ${c.why}` : c.note} live={live}
              xLabel={c.xLabel} height={where === "live" ? 120 : 150} />
          </div>
        ))}
      </div>
    </div>
  );
}
