import type { DesignedRecipe } from "../api";
import { useRecipes } from "./Climb";

// A chat's recipe changes over time: the recipe as filed, each variant that ran (e.g. "epochs 2 → 3"), each redesign.
// They are numbered 1, 2, 3 in the order they happened (not by how often the page was saved), and each opens the page
// as it was then. The recipe page shows them as a row of small pills with one line about the one on screen; the
// chat's Live tab shows only which number it is.

type Entry = {
  n: number; version: number; kind: "Original" | "Variant" | "Redesign"; changes: string[];
  result?: string | null; delta: number | null; model?: string; of?: number;
};

const num = (x: unknown): string => {
  if (typeof x === "number" && x !== 0 && Math.abs(x) < 0.001) return x.toExponential().replace(/\.?0*e/, "e");
  return typeof x === "object" ? JSON.stringify(x) : String(x);
};

/** What changed, setting by setting: "epochs 2 → 3", "method sft → rl", "LoRA rank 32 → 64". */
function diff(before: Record<string, unknown>, after: Record<string, unknown>): string[] {
  const label = (k: string) => ({ lr: "learning rate", learning_rate: "learning rate", lora_rank: "LoRA rank" }[k] || k.replace(/_/g, " "));
  const out: string[] = [];
  for (const k of new Set([...Object.keys(before), ...Object.keys(after)])) {
    const a = before[k], b = after[k];
    if (JSON.stringify(a) === JSON.stringify(b)) continue;
    out.push(a === undefined ? `${label(k)} ${num(b)}` : b === undefined ? `no ${label(k)}` : `${label(k)} ${num(a)} → ${num(b)}`);
  }
  return out;
}

// one name per setting, as the server compares them: `lr` and `learning_rate` are the same setting
const ALIAS: Record<string, string> = { lr: "learning_rate", num_epochs: "epochs", rank: "lora_rank", lora_r: "lora_rank" };
const canonKey = (k: string) => ALIAS[k.toLowerCase()] || k;
const canon = (s: Record<string, unknown>) => Object.fromEntries(Object.entries(s).map(([k, v]) => [canonKey(k), v]));

function changesOf(r: DesignedRecipe, changes: Record<string, unknown>): string[] {
  const out: string[] = [];
  if (changes.method) out.push(`method ${r.method || "?"} → ${num(changes.method)}`);
  // a changed setting is stored flat ({epochs: 3}); an older record kept them under `settings`
  const nested = changes.settings && typeof changes.settings === "object" ? changes.settings as Record<string, unknown> : {};
  const moved: Record<string, unknown> = { ...nested };
  for (const [k, v] of Object.entries(changes)) if (!["method", "settings", "data_recipe"].includes(k)) moved[k] = v;
  // after a change of method the design's settings do not carry over, so each one is shown as set, not as a change
  const was = changes.method ? {} : canon(r.settings || {});
  out.push(...diff(Object.fromEntries(Object.keys(moved).map((k) => [k, was[canonKey(k)]])), moved));
  if (changes.data_recipe) out.push("data recipe changed");
  return out;
}

function redesignChanges(r: DesignedRecipe, before?: DesignedRecipe): string[] {
  if (!before) return ["a new design"];
  const out: string[] = [];
  if (r.base_model !== before.base_model) out.push(`model ${before.base_model} → ${r.base_model}`);
  if (r.method !== before.method) out.push(`method ${before.method} → ${r.method}`);
  out.push(...diff(before.settings || {}, r.settings || {}));
  const added = r.datasets.filter((d) => !before.datasets.includes(d)), dropped = before.datasets.filter((d) => !r.datasets.includes(d));
  if (added.length) out.push(`+ ${added.join(", ")}`);
  if (dropped.length) out.push(`− ${dropped.join(", ")}`);
  return out.length ? out : ["same training, new goal"];
}

const deltaOf = (result?: string | null) => {
  const d = parseFloat(result || "");
  return Number.isFinite(d) ? d : null;
};

export function useRecipeVersions(page: string): Entry[] {
  const designed = useRecipes().data?.designed ?? [];
  const mine = designed.filter((r) => r.here && r.page === page);
  const byId = new Map(designed.map((r) => [r.id, r]));
  const raw: (Omit<Entry, "n" | "of"> & { design: number })[] = [];
  for (const r of mine) {
    if (r.version) raw.push({ version: r.version, design: r.version, kind: r.replaces ? "Redesign" : "Original", result: r.result,
      delta: deltaOf(r.result), model: modelOf(r.result), changes: r.replaces ? redesignChanges(r, byId.get(r.replaces)) : [] });
    for (const v of r.variants || [])
      if (v.page === page && v.version)
        raw.push({ version: v.version, design: r.version || 0, kind: "Variant", changes: changesOf(r, v.changes), result: v.result,
          delta: deltaOf(v.result), model: modelOf(v.result) });
  }
  raw.sort((x, y) => x.version - y.version);
  const out = raw.map((e, i) => ({ ...e, n: i + 1 })) as (Entry & { design: number })[];
  for (const e of out) if (e.kind === "Variant") e.of = out.find((d) => d.version === e.design)?.n;
  return out;
}

const modelOf = (result?: string | null) => (result || "").split("; ")[0].match(/ on (\S+)$/)?.[1];
const signed = (d: number) => `${d > 0 ? "+" : ""}${d.toFixed(3)}`;

/** The version on screen, from the page version: the newest recipe at or before it. */
export function shownEntry(entries: Entry[], at: number): Entry | undefined {
  return [...entries].reverse().find((e) => e.version <= at) ?? entries[0];
}

/** "v3" for the chat's Live tab: which version of the recipe this is, and nothing more. */
export function RecipeVersionBadge({ page, at }: { page: string; at: number }) {
  const entries = useRecipeVersions(page);
  const e = shownEntry(entries, at);
  if (!e) return null;
  return <span className="rv-badge" title={`Version ${e.n} of ${entries.length} of this recipe`}>v{e.n}</span>;
}

/** On the recipe page: a row of version pills, and one plain line about the version on screen. */
export function RecipeVersionBar({ page, at, latest }: { page: string; at: number; latest: number }) {
  const entries = useRecipeVersions(page);
  if (entries.length < 2) return null;
  const shown = shownEntry(entries, at)!;
  const current = entries[entries.length - 1];
  const best = entries.reduce<Entry | null>((b, e) => (e.delta !== null && e.delta > 0 && (!b || e.delta > (b.delta ?? -Infinity)) ? e : b), null);
  const href = (e: Entry) => `#/a/${encodeURIComponent(page)}${e === current && latest === current.version ? "" : `?v=${e.version}`}`;
  const what = shown.kind === "Variant" ? `Variant of v${shown.of ?? "?"}: ${shown.changes.join(", ")}`
    : shown.kind === "Redesign" ? `Redesign: ${shown.changes.join(", ")}` : "The recipe as first designed";
  const old = shown !== current;
  return (
    <nav className={`rvb${old ? " old" : ""}`} aria-label="Versions of this recipe">
      <div className="rvb-pills">
        {entries.map((e) => (
          <a key={e.n} href={href(e)} className={`rvb-pill${e === shown ? " on" : ""}`} aria-current={e === shown ? "page" : undefined}
            title={`v${e.n}: ${e.kind}${e.delta !== null ? ` · ${signed(e.delta)}` : " · not run yet"}`}>
            v{e.n}{e === current && <span className="rvb-cur">Current</span>}{e === best && <span className="rvb-best" aria-label="best score">★</span>}
          </a>
        ))}
      </div>
      <p className="rvb-line">
        <span className="rvb-what">{what}</span>
        <span className="rvb-score">
          {shown.delta !== null
            ? <><b className={shown.delta > 0 ? "up" : "down"}>{signed(shown.delta)}</b>{shown.model ? ` on ${shown.model}` : ""}{shown === best ? " · best so far" : ""}</>
            : "not run yet"}
        </span>
        {old && <a className="rvb-go" href={href(current)}>Older version · go to v{current.n} →</a>}
      </p>
    </nav>
  );
}
