import { type Standing, STANDING_TEXT } from "../chatStanding";

/** A project's own pixel mark, drawn from its folder: the same everywhere and on every visit, nothing to pick. */
export function ProjectMark({ root }: { root: string }) {
  let h = 2166136261;
  for (let i = 0; i < root.length; i++) h = Math.imul(h ^ root.charCodeAt(i), 16777619);
  const cells: [number, number, number][] = [];  // x, y, and how strong: off, faint or full
  for (let y = 0; y < 5; y++) {
    for (let x = 0; x < 3; x++) {
      h = Math.imul(h ^ (h >>> 13), 1274126177);
      const strength = [0, 0, 0.34, 1, 1][((h >>> 7) & 1023) * 5 >> 10];
      if (!strength) continue;
      cells.push([x, y, strength]);
      if (x < 2) cells.push([4 - x, y, strength]);
    }
  }
  return (
    <svg className="side-mark" viewBox="0 0 5 5" fill="currentColor" shapeRendering="crispEdges" aria-hidden="true">
      {cells.map(([x, y, strength]) => <rect key={`${x}.${y}`} x={x} y={y} width={1.03} height={1.03} opacity={strength} />)}
    </svg>
  );
}

/** Where a chat stands, as a small mark: each differs in shape as well as colour. */
export function StandingMark({ standing, progress }: { standing: Standing; progress?: number | null }) {
  const part = progress != null && progress > 0 && progress < 1 ? progress : 0.25;
  return (
    <span className={`stand ${standing}`} role={standing === "idle" ? undefined : "img"}
      aria-label={STANDING_TEXT[standing] || undefined} title={STANDING_TEXT[standing] || undefined}
      style={standing === "job" ? { ["--part" as string]: `${Math.round(part * 100)}%` } : undefined}><i /></span>
  );
}
