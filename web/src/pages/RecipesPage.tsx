import { useState } from "react";
import type { Attempt, Recipe } from "../api";
import { useApp } from "../App";
import { ago } from "../ui";
import { METHOD, useModels, useRecipes, VERDICT, verdictClass } from "./Climb";
import { fillComposer } from "./Composer";
import { Dock } from "./Dock";

// Proven ways to make a model better, in the two kinds every trained version uses: a data recipe (what it
// learns from) and a training recipe (how it learns). Each says where it is proven and what it did on the
// person's own models. Recipes the agent found in papers sit under them.

type Show = "all" | "data" | "training" | "yours";

export default function RecipesPage() {
  const { artifacts } = useApp();
  const res = useModels();
  const models = res.data?.models ?? [];
  const recipes = useRecipes().data;
  const papers = (artifacts || []).filter((a) => a.kind === "research_recipes");
  const [show, setShow] = useState<Show>("all");
  const [about, setAbout] = useState("");
  const target = models.find((m) => m.id === about) || models[0];
  const on = target ? `the ${target.name} model` : "my model";

  const tried = models.flatMap((m) => m.attempts.map((a) => ({ model: m.name, a })));
  const usedData = (id: string) => tried.filter((t) => t.a.data?.recipe === id);
  const usedMethod = (id: string) => tried.filter((t) => t.a.method === id);
  const worked = (runs: { a: Attempt }[]) => runs.some((t) => t.a.verdict === "better");
  const keep = (runs: { a: Attempt }[]) => show !== "yours" || worked(runs);

  const data = (recipes?.data ?? []).filter((r) => keep(usedData(r.id)));
  const training = (recipes?.methods ?? []).filter((r) => keep(usedMethod(r.id)));

  return (
    <div className="rv-page">
      <div className="rv-wrap">
        <header className="rv-head">
          <h1>Recipes</h1>
          <p>Proven ways to make a model better. Every trained version uses two: a data recipe, what it learns from,
            and a training recipe, how it learns. Each one says where it is proven and what it did on your models.</p>
        </header>
        <div className="rv-filters">
          {([["all", "All"], ["data", "Data"], ["training", "Training"], ["yours", "Worked for you"]] as [Show, string][]).map(([k, l]) => (
            <button key={k} className={`rv-chip ${show === k ? "on" : ""}`} onClick={() => setShow(k)}>{l}</button>
          ))}
          <button className="rv-btn rv-push" onClick={() => fillComposer(
            `Research recipes from the literature for ${on}: what data and training has measurably worked on tasks like these?`, true)}>
            Find new recipes
          </button>
        </div>

        {show !== "training" && (
          <Section title="Data recipes" empty={show === "yours" ? "No data recipe has clearly beaten the model before it yet." : "Loading…"}>
            {data.map((r) => (
              <Row key={r.id} r={r} name={r.name || r.id} runs={usedData(r.id)}
                onTry={() => { if (target) setAbout(target.id); fillComposer(`Build the training set for ${on} with the "${r.name}" data recipe (preset ${r.id}), then show me what each step took out.`); }} />
            ))}
          </Section>
        )}

        {show !== "data" && (
          <Section title="Training recipes" empty={show === "yours" ? "No training recipe has clearly beaten the model before it yet." : "Loading…"}>
            {training.map((r) => (
              <Row key={r.id} r={r} name={METHOD[r.id] || r.id} runs={usedMethod(r.id)}
                onTry={() => { if (target) setAbout(target.id); fillComposer(`Plan a run of ${METHOD[r.id] || r.id} on ${on}.`); }} />
            ))}
          </Section>
        )}

        {show === "all" && papers.length > 0 && (
          <Section title="Found by the agent" empty="">
            {papers.map((p) => (
              <div key={p.id} className="rv-list-row rv-recipe">
                <span className="rv-grow">
                  <span className="rv-recipe-name">{p.title}</span>
                  <span className="rv-muted">{p.summary}</span>
                  <span className="rv-faint rv-small">From papers, {ago(p.created)}</span>
                </span>
                <a className="rv-btn" href={`#/a/${encodeURIComponent(p.id)}`}>Read it</a>
              </div>
            ))}
          </Section>
        )}
      </div>
      <Dock models={models} about={about} setAbout={setAbout} />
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
        <span className="rv-small">{runs.length
          ? <>On your models: {runs.map((t, i) => (
            <span key={i}>{i ? ", " : ""}{t.model} {t.a.name} <span className={verdictClass(t.a.verdict)}>{VERDICT[t.a.verdict || "same"].toLowerCase()}</span></span>))}</>
          : <span className="rv-faint">Not tried on your models yet.</span>}</span>
      </span>
      <button className="rv-btn" onClick={onTry}>Try it</button>
    </div>
  );
}
