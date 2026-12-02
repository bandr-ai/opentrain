import { Fragment } from "react";
import { useResource } from "../useResource";

// A run's two recipes, as the agent means them and as the tools actually used them: the data recipe on the
// Data tab, the training recipe on the Runs tab, both at the top of Live as "this run".

type Part = Record<string, unknown> & { name?: string; why?: string; used?: Record<string, unknown> };
export type Recipes = { data: Part; training: Part; history: { part: string; by: string; time: number }[] };

export function useRecipes(sid: string) {
  return useResource<Recipes>(`/api/session/${sid}/recipes`, {
    events: (e) => e.type === "session.updated" && (e.data?.id === sid || e.data?.parent_id === sid),
    poll: 30000,
  }).data;
}

const LABEL: Record<string, string> = {
  examples: "examples", from_solved_tasks: "from solved tasks", from_traces: "from your traces", from_public: "public",
  traces: "traces", tasks_chosen: "tasks", held_back: "held back", skipped: "skipped", dataset: "dataset",
  method: "method", base_model: "base model", trainer: "trains on", epochs: "epochs", lora_rank: "LoRA rank",
  learning_rate: "learning rate", batch_size: "batch", settings: "settings", estimate_usd: "estimate",
  sources: "sources", leave_out: "leaves out", aim: "aims for",
};

function show(v: unknown): string {
  if (v === null || v === undefined || v === "") return "";
  if (typeof v === "number") return v < 0.01 && v > 0 ? v.toExponential(1) : String(Number.isInteger(v) ? v : +v.toFixed(4));
  if (Array.isArray(v)) return v.map(show).join(", ");
  if (typeof v === "object") return Object.entries(v as Record<string, unknown>).map(([k, x]) => `${k} ${show(x)}`).join(" · ");
  return String(v);
}

function Fields({ obj, skip }: { obj: Record<string, unknown>; skip: string[] }) {
  const rows = Object.entries(obj).filter(([k, v]) => !skip.includes(k) && show(v));
  if (!rows.length) return null;
  return <dl className="kv recipe-kv">{rows.map(([k, v]) => <Fragment key={k}><dt>{LABEL[k] || k.replace(/_/g, " ")}</dt><dd>{show(v)}</dd></Fragment>)}</dl>;
}

/** One recipe: its name and why (the agent's), its choices, and what was actually used. */
export function RecipeCard({ title, part, empty }: { title: string; part?: Part; empty: string }) {
  const has = part && Object.keys(part).length > 0;
  return (
    <section className="now-card recipe">
      <h2>{title}</h2>
      {part?.name ? <div className="recipe-name">{String(part.name)}</div> : null}
      {!has ? <p className="faint small">{empty}</p> : (
        <>
          {part!.why && <p className="recipe-why">{String(part!.why)}</p>}
          <Fields obj={part!} skip={["name", "why", "used"]} />
          {part!.used && (
            <>
              <div className="recipe-used small faint">What was actually used</div>
              <Fields obj={part!.used} skip={["at", "job_id", "sha256"]} />
            </>
          )}
        </>
      )}
    </section>
  );
}

/** The run at a glance, for the top of Live: both recipes side by side. */
export function ThisRun({ sid }: { sid: string }) {
  const r = useRecipes(sid);
  if (!r || (!Object.keys(r.data).length && !Object.keys(r.training).length)) return null;
  return (
    <div className="this-run">
      <RecipeCard title="Data recipe" part={r.data} empty="Not chosen yet." />
      <RecipeCard title="Training recipe" part={r.training} empty="Not chosen yet." />
    </div>
  );
}
