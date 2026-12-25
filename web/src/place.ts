import { useSyncExternalStore } from "react";

// Where this tab is: which project, and which page of it. Both live in the address, so a link, a reload and the
// back button all lead to the same place: `/?directory=<project>#/<page>/<arg>`.
//
// A tab moves between projects without loading the app again: `openProject` changes the address and everyone who
// asks where the tab is hears of it. Two tabs on two projects never cross: each names its own project on every call.

export type Route = { page: string; arg?: string };
/** `visit` goes up each time the tab moves to another project: what was loaded for the last one is dropped. */
type Place = { directory: string | null; route: Route; visit: number };

export function parse(hash: string): Route {
  const [page, ...rest] = hash.replace(/^#\/?/, "").split("?")[0].split("/");  // "?s=": a section within the page
  return { page: page || "", arg: rest.length ? decodeURIComponent(rest.join("/")) : undefined };
}

const KEY = "ot.directory";
const inAddress = () => new URLSearchParams(window.location.search).get("directory");

/** The project a tab opens on: the address says, else the one this tab was on (a reload of an old link). */
function first(): string | null {
  const named = inAddress();
  try { return named || sessionStorage.getItem(KEY); } catch { return named; }
}

function remember(directory: string | null) {
  try { if (directory) sessionStorage.setItem(KEY, directory); } catch { /* private mode */ }
}

let place: Place = { directory: first(), route: parse(window.location.hash), visit: 0 };
remember(place.directory);
const listeners = new Set<() => void>();

function look() {
  const directory = inAddress() || place.directory;
  const moved = directory !== place.directory;
  if (moved) remember(directory);
  place = { directory, route: parse(window.location.hash), visit: place.visit + (moved ? 1 : 0) };
  listeners.forEach((l) => l());
}
window.addEventListener("hashchange", look);
window.addEventListener("popstate", look);  // back and forward, across projects too

const subscribe = (l: () => void) => { listeners.add(l); return () => void listeners.delete(l); };

export const usePlace = (): Place => useSyncExternalStore(subscribe, () => place);
/** The project this tab is on now; null until the server says which one it opened (an address that names none). */
export const currentDirectory = () => place.directory;

/** Asked after waiting for something: whether the tab is still on the project it was on when this was called, so an
 *  answer that comes late never moves someone who has gone on to another project. */
export function stillHere(): () => boolean {
  const visit = place.visit;
  return () => place.visit === visit;
}

/** Call `fn` when the tab moves to another project. */
export function onMove(fn: () => void): () => void {
  let visit = place.visit;
  return subscribe(() => { if (place.visit !== visit) { visit = place.visit; fn(); } });
}

/** A project's address, at a page of it ("#/" is home). */
export function placeHref(directory: string, hash = "#/"): string {
  return `/?directory=${encodeURIComponent(directory)}${hash}`;
}

/** Go to a page of this project. */
export function go(page: string, arg?: string) {
  window.location.hash = `#/${page}${arg ? "/" + encodeURIComponent(arg) : ""}`;
}

/** Go to a page of any project, in this tab. */
export function openProject(directory: string, hash = "#/") {
  window.history.pushState(null, "", placeHref(directory, hash));
  look();
}

/** The address named no project and the server said which one it opened: put it in the address, going nowhere. */
export function settle(directory: string) {
  if (place.directory) return;
  window.history.replaceState(null, "", placeHref(directory, window.location.hash || "#/"));
  place = { ...place, directory };
  remember(directory);
}
