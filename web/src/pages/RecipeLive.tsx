import { useResource } from "../useResource";
import { dur, useNow } from "../ui";
import { Step, useSteps } from "./Live";

// While the recipe agent designs, the chat's Live tab shows what it is actually doing, built from its own tool
// calls (never written by a model): the searches, what it is reading, the reading budget, comparing, filing.

const READS = new Set(["research_search", "paper_read", "page_read"]);
const BUDGET = 30;

function mark(state: string) {
  return state === "completed" ? "✓" : state === "error" ? "✗" : state === "todo" ? "○" : "⋯";
}

export function RecipeDesignLive({ sid }: { sid: string }) {
  const { steps } = useSteps(sid, 200);
  const web = useResource<{ engines: string; note?: string; on: boolean }>("/api/web_search", { poll: 10000 });
  const now = useNow(true);
  const start = steps.length ? Math.min(...steps.map((s) => s.at)) : now;
  const done = (name: string) => steps.filter((s) => s.name === name && s.state === "completed");
  const last = (name: string) => [...steps].reverse().find((s) => s.name === name);
  const reads = steps.filter((s) => READS.has(s.name) && s.state === "completed").length;
  const data = done("dataset_search");
  const peeks = done("dataset_peek");
  const papers = done("research_search");
  const opened = steps.filter((s) => s.name === "paper_read" || s.name === "page_read").slice(-4);
  const compare = last("recipe_library");
  const filed = last("recipe_file");
  const row = (state: string, text: string, key: string) => (
    <li key={key} className={`live-recipe-${state}`}><span className="live-recipe-mark" aria-hidden="true">{mark(state)}</span>{text}</li>);
  const items = [
    data.length || last("dataset_search")
      ? row(data.length ? "completed" : last("dataset_search")!.state, `Datasets: ${data.length} search${data.length === 1 ? "" : "es"}`
        + (peeks.length ? `, looked at ${peeks.map((s) => s.label).join(", ")}` : ""), "data")
      : row("todo", "Datasets", "data"),
    papers.length || last("research_search")
      ? row(papers.length ? "completed" : last("research_search")!.state, `Papers and practice: ${papers.length} search${papers.length === 1 ? "" : "es"}`, "papers")
      : row("todo", "Papers and practice", "papers"),
    ...opened.map((s: Step) => row(s.state === "error" ? "error" : s.state, `${s.state === "completed" ? "Read" : s.state === "error" ? "Could not read" : "Reading"}: ${s.label}`, s.id)),
    row(compare ? compare.state : "todo", "Compare with the recipes that already exist", "compare"),
    row(filed ? (filed.state === "error" ? "fixing" : filed.state) : "todo",
      filed?.state === "error" ? `File the recipe: fixing ${(filed.error || "").slice(0, 90)}` : "File the recipe", "file"),
  ];
  return (
    <section className="live-recipe" aria-label="Designing the recipe">
      <p className="live-status"><span className="live-dot on" aria-hidden="true" />
        <span className="live-status-what"><b>Designing the recipe</b> · {dur(Math.max(0, now - start))}</span>
        <span className="live-status-side">{reads} of {BUDGET} reads</span></p>
      <ul className="live-recipe-list">{items}</ul>
      {web.data && <p className="live-recipe-web" title={web.data.note || ""}>Web search: {web.data.engines}
        {web.data.engines !== "SearXNG + DuckDuckGo" && web.data.note ? ` (${web.data.note})` : ""}</p>}
    </section>
  );
}
