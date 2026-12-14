import { useState } from "react";
import { withDir } from "../api";
import type { Attempt, DesignedRecipe, Recipe } from "../api";
import { ago } from "../ui";
import { METHOD, useModels, useRecipes, VERDICT, verdictClass } from "./Climb";
import { fillComposer } from "./Composer";
import { Dock } from "./Dock";

// The recipe library: every recipe designed for a goal, from every project, with how it did when it ran, what
// it replaced, and a way to use or share it. Under it, OpenTrain's built-in data recipes and training methods,
// each with where it is proven and what it did on the person's own models.

type Show = "all" | "designed" | "built" | "yours";
type Size = "any" | "small" | "mid" | "large";
const SIZE: Record<Size, string> = { any: "Any size", small: "Under 2B", mid: "2B to 10B", large: "Over 10B" };
const fits = (b: number | null | undefined, s: Size) =>
  s === "any" || (b != null && (s === "small" ? b < 2 : s === "mid" ? b >= 2 && b <= 10 : b > 10));
// a real gain on some model: above zero, and when there is an interval, its low end above zero too
const gained = (r: DesignedRecipe): boolean => (r.variants || []).some((v) => gained({ ...r, variants: [], result: v.result }))
  || (r.result || "").split("; ").some((one) => {
  const d = parseFloat(one);
  const lo = one.match(/CI ([+-]?\d*\.?\d+) to/);
  return d > 0 && (!lo || parseFloat(lo[1]) > 0);
});

export default function RecipesPage() {
  const res = useModels();
  const models = res.data?.models ?? [];
  const recipes = useRecipes().data;
  const [show, setShow] = useState<Show>("all");
  const [kind, setKind] = useState("any");
  const [size, setSize] = useState<Size>("any");
  const [about, setAbout] = useState("");
  const target = models.find((m) => m.id === about) || models[0];
  const on = target ? `the ${target.name} model` : "my model";

  const tried = models.flatMap((m) => m.attempts.map((a) => ({ model: m.name, a })));
  const usedData = (id: string) => tried.filter((t) => t.a.data?.recipe === id);
  const usedMethod = (id: string) => tried.filter((t) => t.a.method === id);
  const worked = (runs: { a: Attempt }[]) => runs.some((t) => t.a.verdict === "better");
  const keep = (runs: { a: Attempt }[]) => show !== "yours" || worked(runs);

  const all = recipes?.designed ?? [];
  const kinds = [...new Set(all.map((r) => r.kind).filter(Boolean))] as string[];
  const designed = all.filter((r) => (kind === "any" || r.kind === kind) && fits(r.size_b, size) && (show !== "yours" || gained(r)));
  const data = (recipes?.data ?? []).filter((r) => keep(usedData(r.id)));
  const training = (recipes?.methods ?? []).filter((r) => keep(usedMethod(r.id)));

  return (
    <div className="rv-page">
      <div className="rv-wrap">
        <header className="rv-head">
          <h1>Recipes</h1>
        </header>
        <div className="rv-filters">
          {([["all", "All"], ["designed", "Designed"], ["built", "Built in"], ["yours", "Worked for you"]] as [Show, string][]).map(([k, l]) => (
            <button key={k} className={`rv-chip ${show === k ? "on" : ""}`} onClick={() => setShow(k)}>{l}</button>
          ))}
          {all.length > 0 && show !== "built" && <>
            <select className="rv-chip" value={kind} onChange={(e) => setKind(e.target.value)} aria-label="Task kind">
              <option value="any">Any task</option>
              {kinds.map((k) => <option key={k} value={k}>{k}</option>)}
            </select>
            <select className="rv-chip" value={size} onChange={(e) => setSize(e.target.value as Size)} aria-label="Model size">
              {(Object.keys(SIZE) as Size[]).map((k) => <option key={k} value={k}>{SIZE[k]}</option>)}
            </select>
          </>}
          <button className="rv-btn rv-push" onClick={() => fillComposer(
            `Design a training recipe for ${on}: find datasets and papers, then compare with the recipes that already exist.`, true)}>
            Design a recipe
          </button>
        </div>

        {show !== "built" && (
          <Section title="Designed" empty={all.length ? "No designed recipe matches." : "No recipe designed yet. Design one for a goal, and it is kept here with how it did."}>
            {designed.map((r) => <DesignedRow key={r.id} r={r} onUse={() => fillComposer(
              `Use the saved recipe "${r.goal}" (library:${r.id}) for ${on}: check it fits this project and train from it.`, true)} />)}
          </Section>
        )}

        {(show === "all" || show === "built" || show === "yours") && (
          <Section title="Built in: data recipes" empty={show === "yours" ? "No data recipe has clearly beaten the model before it yet." : "Loading…"}>
            {data.map((r) => (
              <Row key={r.id} r={r} name={r.name || r.id} runs={usedData(r.id)}
                onTry={() => { if (target) setAbout(target.id); fillComposer(`Build the training set for ${on} with the "${r.name}" data recipe (preset ${r.id}), then show me what each step took out.`); }} />
            ))}
          </Section>
        )}

        {(show === "all" || show === "built" || show === "yours") && (
          <Section title="Built in: training methods" empty={show === "yours" ? "No training method has clearly beaten the model before it yet." : "Loading…"}>
            {training.map((r) => (
              <Row key={r.id} r={r} name={METHOD[r.id] || r.id} runs={usedMethod(r.id)}
                onTry={() => { if (target) setAbout(target.id); fillComposer(`Plan a run of ${METHOD[r.id] || r.id} on ${on}.`); }} />
            ))}
          </Section>
        )}
      </div>
      <Dock models={models} about={about} setAbout={setAbout} />
    </div>
  );
}

function DesignedRow({ r, onUse }: { r: DesignedRecipe; onUse: () => void }) {
  const result = r.result ? r.result : "not run yet";
  const tone = r.result ? (gained(r) ? "rv-good" : "rv-muted") : "rv-faint";
  const what = [METHOD[r.method || ""] || r.method, r.base_model, r.datasets.slice(0, 3).join(", ") + (r.datasets.length > 3 ? ` +${r.datasets.length - 3}` : "")]
    .filter(Boolean).join(" · ");
  const exp = (fmt: string) => withDir(`/api/recipes/${encodeURIComponent(r.id)}/export${fmt === "json" ? "?format=json" : ""}`);
  return (
    <div className="rv-list-row rv-recipe">
      <span className="rv-grow">
        <span className="rv-recipe-name">{r.goal}</span>
        <span className="rv-muted">{what}</span>
        <span className="rv-small"><span className={tone}>{result}</span>
          {r.replaces && <span className="rv-faint"> · replaces {r.replaces}</span>}
          {r.replaced_by && <span className="rv-faint"> · replaced by {r.replaced_by}</span>}
          <span className="rv-faint"> · {r.here ? "this project" : r.project || "another project"}
            {(r.projects?.length || 0) > 1 ? ` (used in ${r.projects!.length} projects)` : ""}{r.saved_at ? `, ${ago(r.saved_at)}` : ""}</span></span>
        {(r.variants || []).map((v) => (
          <span key={v.id} className="rv-small rv-faint">{v.page && v.version
            ? <a href={`#/a/${encodeURIComponent(v.page)}?v=${v.version}`}>variant {v.id.slice(r.id.length + 1)}</a>
            : <>variant {v.id.slice(r.id.length + 1)}</>}: {Object.entries(v.changes).map(([k, x]) => `${k} ${typeof x === "object" ? JSON.stringify(x) : String(x)}`).join(", ")}
            {" · "}<span className={v.result ? (gained({ ...r, variants: [], result: v.result }) ? "rv-good" : "rv-muted") : ""}>{v.result || "not run yet"}</span></span>
        ))}
      </span>
      {r.here && r.page && <a className="rv-btn" href={`#/a/${encodeURIComponent(r.page)}${r.version ? `?v=${r.version}` : ""}`}>Read it</a>}
      <button className="rv-btn" onClick={onUse}>Use this recipe</button>
      <a className="rv-btn" href={exp("md")} download>Share</a>
    </div>
  );
}

function Section({ title, empty, children }: { title: string; empty: string; children: React.ReactNode[] }) {
  return (
    <section>
      <h2>{title}</h2>
      <div className="rv-card rv-list">
        {children.length ? children : <p className="rv-muted rv-pad">{empty}</p>}
      </div>
    </section>
  );
}

function Row({ r, name, runs, onTry }: { r: Recipe; name: string; runs: { model: string; a: Attempt }[]; onTry: () => void }) {
  return (
    <div className="rv-list-row rv-recipe">
      <span className="rv-grow">
        <span className="rv-recipe-name">{name}</span>
        <span className="rv-muted">{r.what.charAt(0).toUpperCase() + r.what.slice(1).replace(/\.?$/, ".")}</span>
        {r.proven && <span className="rv-faint rv-small">Proven: {r.proven}</span>}
        {runs.length > 0 && <span className="rv-small">On your models: {runs.map((t, i) => (
            <span key={i}>{i ? ", " : ""}{t.model} {t.a.name} <span className={verdictClass(t.a.verdict)}>{VERDICT[t.a.verdict || "same"].toLowerCase()}</span></span>))}</span>}
      </span>
      <button className="rv-btn" onClick={onTry}>Try it</button>
    </div>
  );
}
