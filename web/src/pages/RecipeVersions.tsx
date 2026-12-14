import type { DesignedRecipe } from "../api";
import { useRecipes } from "./Climb";

// The versions of a chat's recipe page, as a strip of cards above the page: the recipe as first filed, each variant
// that ran (what changed, e.g. "epochs 2 → 3"), each redesign, each with its score. A card opens the page as it was
// then; the newest is the current recipe.

type Entry = {
  version: number; kind: "Original" | "Variant" | "Redesign"; title: string; changes: string[];
  result?: string | null; delta: number | null;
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

function changesOf(r: DesignedRecipe, changes: Record<string, unknown>): string[] {
  const out: string[] = [];
  if (changes.method) out.push(`method ${r.method || "?"} → ${num(changes.method)}`);
  if (changes.settings && typeof changes.settings === "object")
    out.push(...diff(r.settings || {}, { ...(r.settings || {}), ...(changes.settings as Record<string, unknown>) }));
  if (changes.data_recipe) out.push("data recipe changed");
  for (const k of Object.keys(changes)) if (!["method", "settings", "data_recipe"].includes(k)) out.push(`${k} changed`);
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
  const out: Entry[] = [];
  for (const r of mine) {
    if (r.version) out.push({ version: r.version, kind: r.replaces ? "Redesign" : "Original", title: r.goal, result: r.result,
      delta: deltaOf(r.result), changes: r.replaces ? redesignChanges(r, byId.get(r.replaces)) : [] });
    for (const v of r.variants || [])
      if (v.page === page && v.version)
        out.push({ version: v.version, kind: "Variant", title: r.goal, changes: changesOf(r, v.changes), result: v.result, delta: deltaOf(v.result) });
  }
  return out.sort((a, b) => a.version - b.version);
}

/** The strip. ``at``: the version on screen; ``latest``: the page's newest version. */
export function RecipeVersions({ page, at, latest }: { page: string; at: number; latest: number }) {
  const entries = useRecipeVersions(page);
  if (entries.length < 2) return null;
  const shown = [...entries].reverse().find((e) => e.version <= at) ?? entries[0];
  const current = entries[entries.length - 1];
  const best = entries.reduce<Entry | null>((b, e) => (e.delta !== null && e.delta > 0 && (!b || e.delta > (b.delta ?? -Infinity)) ? e : b), null);
  const href = (e: Entry) => `#/a/${encodeURIComponent(page)}${e === current && latest === current.version ? "" : `?v=${e.version}`}`;
  const old = shown !== current;
  return (
    <section className={`rver${old ? " rver-old" : ""}`} aria-label="Versions of this recipe">
      <header className="rver-head">
        {old ? (
          <>
            <span className="rver-note"><b>You are looking at v{shown.version}</b>, an earlier version. It is not what this chat runs now.</span>
            <a className="btn sm" href={href(current)}>Go to current (v{current.version}) →</a>
          </>
        ) : (
          <span className="rver-note"><b>{entries.length} versions</b> of this recipe. Click one to see it as it was.</span>
        )}
      </header>
      <ol className="rver-track">
        {entries.map((e) => (
          <li key={e.version}>
            <a href={href(e)} className={`rver-card${e === shown ? " on" : ""}`} aria-current={e === shown ? "page" : undefined}
              title={e.result || "not run yet"}>
              <span className="rver-top">
                <span className="rver-v">v{e.version}</span>
                <span className="rver-kind">{e.kind}</span>
                {e === current && <span className="rver-tag rver-now">Current</span>}
                {e === best && <span className="rver-tag rver-best">Best</span>}
              </span>
              <span className="rver-what">
                {e.kind === "Variant" || e.kind === "Redesign"
                  ? e.changes.slice(0, 3).map((c) => <span key={c}>{c}</span>)
                  : <span>{e.title}</span>}
                {e.changes.length > 3 && <span className="rver-more">+{e.changes.length - 3} more</span>}
              </span>
              <span className="rver-score">
                {e.delta !== null
                  ? <><b className={e.delta > 0 ? "up" : "down"}>{e.delta > 0 ? "+" : ""}{e.delta.toFixed(3)}</b>
                    <span>{(e.result || "").match(/ on (\S+)$/)?.[1] ? `on ${(e.result || "").match(/ on (\S+)$/)![1]}` : "held-out gain"}</span></>
                  : <span className="rver-none">Not run yet</span>}
              </span>
            </a>
          </li>
        ))}
      </ol>
    </section>
  );
}
