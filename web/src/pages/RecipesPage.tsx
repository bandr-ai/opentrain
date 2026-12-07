import { useState } from "react";
import { useApp } from "../App";
import { useResource } from "../useResource";
import { ago } from "../ui";
import { useModels, VERDICT, verdictClass } from "./Climb";
import { fillComposer } from "./Composer";
import { Dock } from "./Dock";

// Ways to make a model better: the methods OpenTrain runs, what each did on the person's own models, and
// recipes the agent found in papers. The list grows with every run and every search.

type Source = "all" | "yours" | "papers" | "builtin";
const LABEL: Record<string, string> = {
  sft: "SFT", rejection: "Keep what passes, then train", opd: "On-policy distillation", rl: "RL",
};

export default function RecipesPage() {
  const { artifacts } = useApp();
  const res = useModels();
  const models = res.data?.models ?? [];
  const methods = useResource<{ methods: { id: string; what: string }[] }>("/api/recipes").data?.methods ?? [];
  const papers = (artifacts || []).filter((a) => a.kind === "research_recipes");
  const [src, setSrc] = useState<Source>("all");
  const [about, setAbout] = useState("");

  const tried = models.flatMap((m) => m.attempts.filter((a) => a.method).map((a) => ({ model: m.name, a })));
  const triedBy = (id: string) => tried.filter((t) => t.a.method === id);
  const target = models.find((m) => m.id === about) || models[0];

  return (
    <div className="rv-page">
      <div className="rv-wrap">
        <header className="rv-head">
          <h1>Recipes</h1>
          <p>Ways to make a model better. They come from what worked on your own models and from papers the agent
            reads, and the list grows with every run.</p>
        </header>
        <div className="rv-filters">
          {([["all", "All"], ["yours", "Worked for you"], ["papers", "From papers"], ["builtin", "Built in"]] as [Source, string][]).map(([k, l]) => (
            <button key={k} className={`rv-chip ${src === k ? "on" : ""}`} onClick={() => setSrc(k)}>{l}</button>
          ))}
          <button className="rv-btn rv-push" onClick={() => fillComposer(
            `Research recipes from the literature for ${target ? `the ${target.name} model` : "my model"}: what has measurably worked on tasks like these?`, true)}>
            Find new recipes
          </button>
        </div>

        <div className="rv-card rv-list">
          {(src === "all" || src === "builtin" || src === "yours") && methods
            .filter((m) => src !== "yours" || triedBy(m.id).some((t) => t.a.verdict === "better"))
            .map((m) => {
              const runs = triedBy(m.id);
              return (
                <div key={m.id} className="rv-list-row rv-recipe">
                  <span className="rv-grow">
                    <span className="rv-recipe-name">{LABEL[m.id] || m.id} <span className="rv-faint rv-small">Built in</span></span>
                    <span className="rv-muted">{m.what.charAt(0).toUpperCase() + m.what.slice(1)}.</span>
                    <span className="rv-small">{runs.length
                      ? <>On your models: {runs.map((t, i) => (
                        <span key={i}>{i ? ", " : ""}{t.model} <span className={verdictClass(t.a.verdict)}>{VERDICT[t.a.verdict || "same"].toLowerCase()}</span></span>))}</>
                      : <span className="rv-faint">Not tried on your models yet.</span>}</span>
                  </span>
                  <button className="rv-btn" onClick={() => { if (target) setAbout(target.id); fillComposer(`Plan a run of ${LABEL[m.id] || m.id} on ${target ? `the ${target.name} model` : "my model"}.`); }}>
                    Try it
                  </button>
                </div>
              );
            })}
          {(src === "all" || src === "papers") && papers.map((p) => (
            <div key={p.id} className="rv-list-row rv-recipe">
              <span className="rv-grow">
                <span className="rv-recipe-name">{p.title} <span className="rv-faint rv-small">From papers · {ago(p.created)}</span></span>
                <span className="rv-muted">{p.summary}</span>
              </span>
              <a className="rv-btn" href={`#/a/${encodeURIComponent(p.id)}`}>Read it</a>
            </div>
          ))}
          {src === "papers" && !papers.length && <p className="rv-muted rv-pad">Nothing from papers yet. Find new recipes asks the agent to read the literature for one of your models.</p>}
          {src === "yours" && !tried.some((t) => t.a.verdict === "better") && <p className="rv-muted rv-pad">No recipe has clearly beaten a base model here yet.</p>}
        </div>
      </div>
      <Dock models={models} about={about} setAbout={setAbout} />
    </div>
  );
}
