// Types and small helpers for a chat's evidence views (Data, Metrics, Runs). The shapes mirror the comment
// above `_chat_scores` in src/opentrain/web/api.py; every value comes from persisted records, and a missing
// value is null or "unknown", never a zero.

export type RowView = { ask: string; answer: string; turns: number; learned_replies: number };
export type RowRef = { id: string | null; ask?: string };

export type ManifestStep = {
  step: string; in: number | null; out: number | null; dropped: number; added: number; why: string | null;
  examples: string[]; samples: RowRef[]; changes: { id: string | null; before: RowView; after: RowView }[];
};

export type Manifest = {
  available: boolean; manifest_id: string | null; format: string | null;
  output: { kind: "sft" | "rl" | "dataset"; unit: string; count: number | null; tasks: number | null; path: string | null; sha256: string | null } | null;
  sources: { name: string; kind: string; count: number | null; kept: number | null; snapshot_id: string | null }[];
  recipe: { name: string | null; hash: string | null; seed: number | null; filters: string[]; mix: Record<string, number> | null; steps: ManifestStep[] } | null;
  exclusions: { step: string; reason: string | null; count: number; examples: RowRef[] }[];
  split: { train: number | null; heldout: number | null; split_id: string | null;
    overlap_check: { ran: boolean; dropped: number; method: string | null } | null;
    frozen: { folder: string; data_sha256: string | null; split_id: string | null }[] } | null;
  grader: { type?: string; fingerprint?: string } | null;
  final_examples: { index: number; ask: string; answer: string; turns: number; source: string | null }[];
};

export type Side = { name: string; at: number; tasks: number; attempts: number; graded: number; passed: number; pass_rate: number | null };
export type Change = "regressed" | "fixed" | "ungraded" | "incomparable" | "new" | "dropped" | "unchanged_fail" | "unchanged_pass";

/** A task scored several times: its graded passes and attempts. Rows compare these rates, never a threshold. */
export type Attempts = { passes: number; attempts: number; rate: number };

export type Comparison = {
  available: boolean; baseline: Side | null; candidate: Side | null; choices: string[];
  matched: number; graded_both: number; comparable: boolean; limits: string[];
  counts: Record<Change, number>;
  rates: { baseline: number | null; candidate: number | null; delta_points: number | null } | null;
  rows: { task_id: string; baseline: boolean | null; candidate: boolean | null; change: Change;
    baseline_attempts?: Attempts | null; candidate_attempts?: Attempts | null }[];
  provisional: boolean; running: { id: string; title?: string | null; state?: string; progress?: number | null }[];
};

export type Release = { state: "pending" | "released" | "failed" | "not_needed" | "unknown" | string; at: number | null; evidence: string | null };
export type CostStatus = { usd: number | null; source: string; settlement: "billed" | "estimate" | "pending" | "running" | "unknown"; final_cost_pending: boolean };
export type JobEvidence = { release?: Release; cost_status?: CostStatus };

/** Exact two-sided sign test on the tasks that changed (same as `evals.attempts.sign_test_p`). */
export function signTestP(fixed: number, regressed: number): number {
  const n = fixed + regressed;
  if (!n) return 1;
  let c = 1, tail = 0; // c = n choose i
  for (let i = 0; i <= Math.min(fixed, regressed); i++) { tail += c; c = (c * (n - i)) / (i + 1); }
  return Math.min(1, (2 * tail) / 2 ** n);
}

/** Same rule as `web.api.verdict`: a gap is called only when the exact sign test puts chance below 5%.
 *  Five of five improving is p = 0.0625, so it stays `close`: too few tasks to call a gain. */
export function verdict(fixed: number, regressed: number): "better" | "worse" | "close" | "same" {
  if (!(fixed + regressed)) return "same";
  if (signTestP(fixed, regressed) >= 0.05) return "close";
  return fixed > regressed ? "better" : "worse";
}

/** A score name for people: `base:Qwen/Qwen3.5-4B` -> `base · Qwen3.5-4B`. */
export const modelName = (m: string) => m.replace(/^teacher:/, "").replace(/^frontier:(.*\/)?/, "frontier · ").replace(/^base:(.*\/)?/, "base · ");

export const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`;

/** What a recipe step does, in words. The step's own id stays visible beside it. */
export function stepTitle(step: string): string {
  const [name, arg] = step.split(":");
  const words: Record<string, string> = {
    dedup: "Remove exact duplicates", near_dedup: "Remove near-duplicates", decontaminate: "Remove overlap with held-out tasks",
    sealed: "Remove overlap with held-out tasks", drop_tool_loops: "Drop runs stuck in tool loops", edits_only: "Keep work that changes files",
    in_repo: "Keep work inside a repository", ended_well: "Keep work that ended well", fmt: "Drop malformed examples",
    grader: "Keep examples the grader accepts", teacher: "Keep the teacher's examples", rejection: "Keep sampled answers that passed",
    mix: "Mix sources to their weights", min_chars: "Drop very short examples", max_chars: "Drop very long examples", max_turns: "Drop very long conversations",
  };
  const base = words[name] || name.replace(/_/g, " ");
  if (!arg) return base;
  if (name === "max_turns") return `Drop conversations over ${arg} turns`;
  if (name === "max_chars") return `Drop examples over ${Number(arg).toLocaleString()} characters`;
  if (name === "min_chars") return `Drop examples under ${Number(arg).toLocaleString()} characters`;
  return `${base} (${arg})`;
}

export const RELEASE: Record<string, { text: string; tone: "good" | "warn" | "bad" | "neutral" }> = {
  released: { text: "GPU released", tone: "good" },
  pending: { text: "Still holding a GPU · may bill", tone: "warn" },
  failed: { text: "Release failed · may still bill", tone: "bad" },
  unknown: { text: "Release not recorded", tone: "neutral" },
};

export function costText(c: CostStatus | undefined, money: (x?: number | null) => string): string {
  if (!c || c.usd == null) return c?.settlement === "running" ? "Spend so far not recorded" : "Cost unknown";
  const src = c.source && c.source !== "unknown" && c.source !== "estimate" ? ` (${c.source})` : "";
  switch (c.settlement) {
    case "billed": return `${money(c.usd)} billed${src}`;
    case "pending": return `≈${money(c.usd)} estimate · final bill pending`;
    case "running": return `≈${money(c.usd)} so far`;
    case "estimate": return `≈${money(c.usd)} estimate`;
    default: return `${money(c.usd)} · settlement unknown`;
  }
}
