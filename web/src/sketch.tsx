// Shared bits for the pages that explain a run (Plan and Live): the station type, and the lettering choice.

export type Station = { id: string; label: string; state: "done" | "failed" | "running" | "todo" | "skipped" };

// Lettering for the hand-drawn pages: the app's normal type by default, Kalam if the person picks it.
const LETTERING_KEY = "opentrain.lettering";
export type Lettering = "normal" | "hand";

export function lettering(): Lettering {
  try { return localStorage.getItem(LETTERING_KEY) === "hand" ? "hand" : "normal"; } catch { return "normal"; }
}

export function applyLettering(next?: Lettering) {
  const v = next ?? lettering();
  if (next) try { localStorage.setItem(LETTERING_KEY, next); } catch { /* private mode */ }
  if (v === "hand") document.documentElement.dataset.lettering = "hand"; else delete document.documentElement.dataset.lettering;
}
