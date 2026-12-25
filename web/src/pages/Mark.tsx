import { type Standing, STANDING_TEXT } from "../chatStanding";

/** A project's own pixel mark, drawn from its folder: the same everywhere and on every visit, nothing to pick. */
export function ProjectMark({ root }: { root: string }) {
  let h = 2166136261;
  for (let i = 0; i < root.length; i++) h = Math.imul(h ^ root.charCodeAt(i), 16777619);
  const cells: [number, number][] = [];
  for (let y = 0; y < 5; y++) {
    for (let x = 0; x < 3; x++) {
      h = Math.imul(h ^ (h >>> 13), 1274126177);
      if (((h >>> 7) & 1) || (x === 2 && y === 2)) cells.push([x, y], ...(x < 2 ? [[4 - x, y] as [number, number]] : []));
    }
  }
  return (
    <svg className="side-mark" viewBox="0 0 5 5" fill="currentColor" shapeRendering="crispEdges" aria-hidden="true">
      {cells.map(([x, y]) => <rect key={`${x}.${y}`} x={x} y={y} width={1.03} height={1.03} />)}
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
