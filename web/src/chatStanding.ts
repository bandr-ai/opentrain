// Where a chat stands, in one word, for the sidebar. The server says what is so (`/api/projects`); what you have
// already seen is this browser's own. The order is how much each asks of you: a chat shows only the first that holds.

export type SideJob = { kind: string; title: string; progress?: number | null };
export type SideChat = {
  id: string; title?: string; directory?: string; updated?: number;
  waiting: boolean; working: boolean; failed: boolean; replied?: number | null; job?: SideJob | null;
};
export type Standing = "need" | "fail" | "work" | "job" | "unread" | "idle";

const ORDER: Standing[] = ["need", "fail", "work", "job", "unread", "idle"];

/** When each chat was last on screen; a chat never opened here counts from `since`, the first time this browser
 *  kept track, so old chats do not all turn up as new. */
export type Seen = { since: number; chats: Record<string, number> };

export function standing(c: SideChat, seen: Seen): Standing {
  const fresh = !!c.replied && c.replied > (seen.chats[c.id] ?? seen.since);
  if (c.waiting) return "need";
  if (c.working) return "work";
  if (c.failed && fresh) return "fail";
  if (c.job) return "job";
  return fresh ? "unread" : "idle";
}

/** What a folded project says: the most pressing of its chats, so folding never hides one that waits on you. */
export function mostPressing(all: Standing[]): Standing {
  return ORDER.find((s) => all.includes(s)) ?? "idle";
}

const DOING: Record<string, string> = { train: "training", eval: "scoring" };

/** The word beside a chat's title; empty when its time says enough. */
export function standingWord(s: Standing, job?: SideJob | null): string {
  if (s === "need") return "needs you";
  if (s === "fail") return "stopped";
  if (s !== "job" || !job) return "";
  const pct = job.progress != null && job.progress > 0 && job.progress < 1 ? ` ${Math.round(job.progress * 100)}%` : "";
  return (DOING[job.kind] ?? "job running") + pct;
}

/** Said to a screen reader and on hover, where the mark alone would not be. */
export const STANDING_TEXT: Record<Standing, string> = {
  need: "Needs you", fail: "The last turn ended with an error", work: "Working", job: "A job is running",
  unread: "New reply", idle: "",
};
