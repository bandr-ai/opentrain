import { useApp } from "../App";
import { sourceName } from "./names";
import { useResource } from "../useResource";
import type { Attempt, DataUsed, DesignedRecipe, ModelCard, Recipe, Verdict } from "../api";

// A model's climb: its score on its own sealed tasks, from the base model through every trained version. The
// line steps up only where a version was clearly better than the best before it; every version is a dot.

export function useModels() {
  const { status } = useApp();
  const result = useResource<{ models: ModelCard[] }>("/api/models", {
    events: (e) => e.type.startsWith("job.") || e.type === "trainfile.created" || e.type.startsWith("approval."),
    poll: 30000,
  });
  const data = result.data && { models: result.data.models.map(m => ({
    ...m, name: sourceName(status?.project?.name, m.id),
  })) };
  return { ...result, data };
}

export const VERDICT: Record<Verdict, string> = {
  better: "Better", worse: "Worse", close: "Too close to call", same: "No change",
};

export function verdictClass(v?: Verdict) {
  return v === "better" ? "rv-good" : v === "worse" ? "rv-bad" : "rv-muted";
}

/** The model that speaks for it now: the one in use, else the best of the climb, else the base. */
export function current(m: ModelCard): { name: string; passed: number; tasks: number } | null {
  const pick = m.in_use || m.best;
  const a = m.attempts.find((x) => x.name === pick);
  return a || m.base;
}

const rate = (x: { passed: number; tasks: number }) => (x.tasks ? x.passed / x.tasks : 0);

export function shortName(name: string) {
  return name === "base" ? "Base" : name.length > 14 ? name.slice(0, 13) + "…" : name;
}

export function Climb({ m, wide }: { m: ModelCard; wide?: boolean }) {
  const W = wide ? 420 : 300, H = wide ? 112 : 84, pad = wide ? 14 : 8, bottom = wide ? H - 22 : H - pad;
  const steps: (Attempt | { name: string; passed: number; tasks: number; verdict?: Verdict })[] =
    [...(m.base ? [m.base] : []), ...m.attempts];
  if (!steps.length) {
    return (
      <svg className="rv-climb" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Nothing scored yet">
        <line x1={pad} x2={W - pad} y1={bottom - 8} y2={bottom - 8} className="rv-climb-base" />
      </svg>
    );
  }
  const rates = steps.map(rate);
  const lo = Math.max(0, Math.min(...rates) - 0.05), hi = Math.min(1, Math.max(...rates) + 0.05);
  const y = (r: number) => bottom - ((r - lo) / (hi - lo || 1)) * (bottom - pad);
  const k = steps.length - 1;
  const x = (i: number) => (k ? pad + (i * (W - 2 * pad)) / k : W / 2);
  let best = rates[0];
  let path = `M${k ? pad : pad} ${y(best)} H${x(0)}`;
  steps.forEach((s, i) => {
    const up = i > 0 && s.verdict === "better" && rates[i] > best;
    if (up) { path += ` H${x(i)} V${y(rates[i])}`; best = rates[i]; } else path += ` H${x(i)}`;
  });
  if (!k) path = `M${pad} ${y(best)} H${W - pad}`;
  const climbed = best > rates[0];
  const label = `${m.name}: ${steps.map((s) => `${shortName(s.name)} ${s.passed} of ${s.tasks}`).join(", ")}`;
  return (
    <svg className="rv-climb" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
      {m.base && <line x1={pad} x2={W - pad} y1={y(rates[0])} y2={y(rates[0])} className="rv-climb-base" />}
      <path d={path} className={climbed ? "rv-climb-line up" : "rv-climb-line"} />
      {steps.map((s, i) => (
        <g key={s.name}>
          <circle cx={x(i)} cy={y(rates[i])} r={wide ? 4.5 : 4}
            className={i === 0 && m.base ? "rv-dot base" : s.verdict === "better" ? "rv-dot up" : "rv-dot"} />
          {wide && <text x={x(i)} y={H - 4} textAnchor={!k ? "middle" : i === 0 ? "start" : i === k ? "end" : "middle"}
            className="rv-climb-label">{shortName(s.name)}</text>}
        </g>
      ))}
    </svg>
  );
}

/** One sentence on where the climb stands. */
export function caption(m: ModelCard): string {
  const now = current(m);
  if (!now) return m.tasks ? `${m.tasks} sealed tasks, nothing scored yet.` : "No sealed tasks yet.";
  if (!m.attempts.length) return "Base model scored. No trained versions yet.";
  const n = m.attempts.length;
  const tries = `${n} trained version${n === 1 ? "" : "s"}`;
  if (m.base && m.best && m.best !== m.base.name) {
    const best = m.attempts.find((a) => a.name === m.best)!;
    return `Up ${best.passed - m.base.passed} from the base model in ${tries}.`;
  }
  return `${tries}, none clearly better than the ${m.base ? "base model" : "first"} yet.`;
}

export function useRecipes() {
  return useResource<{ data: Recipe[]; methods: Recipe[]; designed?: DesignedRecipe[] }>("/api/recipes");
}

export const METHOD: Record<string, string> = {
  prompt: "Prompt tuning", sft: "SFT", rejection: "RFT", opd: "On-policy distillation", rl: "RL",
};
const SOURCE: Record<string, string> = { attempts: "verified passes", traces: "your sessions", public: "public runs" };

/** "1,240 examples: 900 your sessions, 340 verified passes" */
export function dataLine(d: DataUsed): string {
  const parts = Object.entries(d.sources).filter(([, n]) => n > 0).map(([k, n]) => `${n.toLocaleString()} ${SOURCE[k] || k}`);
  const n = d.examples ?? Object.values(d.sources).reduce((a, b) => a + b, 0);
  if (parts.length === 1) return `${n.toLocaleString()} examples, all ${parts[0].replace(/^[\d,]+ /, "")}`;
  return `${n.toLocaleString()} examples${parts.length ? `: ${parts.join(", ")}` : ""}`;
}
