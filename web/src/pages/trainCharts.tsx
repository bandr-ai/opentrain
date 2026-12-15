import { Job } from "../api";
import { pct } from "../ui";
import { LineChart, Second } from "./charts";

// What to chart while a model trains depends on how it trains. Each method gets one chart that answers
// "is it working?" first, then the ones that warn when it is quietly failing, each with what to look for.

type Pts = [number, number][];
export type Spec = { key: string; label: string; points: Pts; format?: (v: number) => string; second?: Second; note: string; xLabel?: string; domain?: [number, number] };

const has = (p?: Pts | null): p is Pts => !!p && p.length > 1;
const count = (v: number) => String(Math.round(v));
const toks = (v: number) => `${Math.round(v)} tok`;

export function methodOf(j: Job): string {
  return j.method || (j.series?.best ? "prompt" : "");
}

export function chartsFor(j: Job): Spec[] {
  const s = j.series || {};
  const loss = j.curve, reward = j.reward_curve;
  const out: Spec[] = [];
  const add = (c: Spec | false | null | undefined) => { if (c && has(c.points)) out.push(c); };
  switch (methodOf(j)) {
    case "sft":
      add(loss && { key: "loss", label: "loss", points: loss, second: s.val_loss?.length ? { label: "validation", points: s.val_loss } : undefined,
        note: "Both should fall. If validation turns back up while training loss keeps falling, the model is memorising its training set." });
      break;
    case "rl":
      add(reward && { key: "reward", label: "reward", points: reward, format: pct, domain: [0, 1], note: "Mean grader score on the training prompts, per step. It should climb; flat means nothing is being learned." });
      add({ key: "signal", label: "prompts with signal", points: s.signal || [], format: pct, domain: [0, 1],
        note: "Share of prompts whose samples disagreed. Only those teach anything. Near 0% means every sample is all right or all wrong: the task is too easy or too hard." });
      add({ key: "kl", label: "distance from start (KL)", points: s.kl || [], domain: [0, 0], note: "How far the model has moved from where it began. A sudden jump while reward climbs can mean it found a loophole in the grader." });
      add({ key: "length", label: "answer length", points: s.length || [], domain: [0, 0], format: toks, note: "Average answer length. A steady climb can mean it pads answers to win reward." });
      break;
    case "rejection":
      add({ key: "solved", label: "prompts solved", points: s.solved || [], format: pct, domain: [0, 1], note: "Share of training prompts with at least one correct sample this round. Rising round to round means the model is getting better." });
      add(reward && { key: "reward", label: "samples correct", points: reward, format: pct, domain: [0, 1], note: "Share of all samples that were correct. These correct answers are what it trains on next." });
      add({ key: "kept", label: "answers kept", points: s.kept || [], domain: [0, 0], format: count, note: "Correct answers kept to train on this round. Few kept means little to learn from." });
      break;
    case "opd":
      add({ key: "kl", label: "distance to teacher (KL)", points: s.kl || [], domain: [0, 0], note: "How differently the student and the teacher would write the student's own answers. It should fall; flat means the student is not catching up." });
      add(reward && { key: "reward", label: "reward", points: reward, format: pct, domain: [0, 1], note: "Grader score of the student's answers. Should rise as it moves toward the teacher." });
      break;
    case "prompt":
    case "gepa":
      add({ key: "best", label: "best prompt so far", points: s.best || [], format: pct, domain: [0, 1], xLabel: "of candidates tried",
        second: s.candidate ? { label: "each candidate", points: s.candidate, dots: true } : undefined,
        note: "Each dot is a prompt GEPA wrote and scored on held-out rows; the line is the best so far. It only moves when a new prompt beats the old best." });
      break;
  }
  if (!out.length) { // a method without its own charts: what it reports
    add(loss && { key: "loss", label: "loss", points: loss, note: "Training loss: it should fall and level off." });
    add(reward && { key: "reward", label: "reward", points: reward, format: pct, domain: [0, 1], note: "Mean grader score on the training prompts." });
  }
  return out;
}

export function TrainCharts({ job, only }: { job: Job; only?: "main" }) {
  const specs = chartsFor(job);
  const shown = only === "main" ? specs.slice(0, 1) : specs;
  if (!shown.length) return null;
  const live = job.state === "running";
  return (
    <div className={only === "main" ? "" : "chart-pair"}>
      {shown.map((c) => <LineChart key={c.key} label={c.label} points={c.points} format={c.format} second={c.second}
        note={c.note} domain={c.domain} live={live} xLabel={c.xLabel} height={only === "main" ? 120 : 150} />)}
    </div>
  );
}
