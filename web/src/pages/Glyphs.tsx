// The home page's small drawings. One family: 32px grid, 1.6 stroke, round ends, currentColor for the line and
// the accent for the one detail that carries the meaning. The mark is the climb itself, the stepped line the
// whole product is about, so the page needs no borrowed "AI" imagery.

type P = { size?: number; className?: string };

const svg = (size: number, className?: string) => ({
  width: size, height: size, viewBox: "0 0 32 32", fill: "none", stroke: "currentColor", strokeWidth: 1.6,
  strokeLinecap: "round" as const, strokeLinejoin: "round" as const, className, "aria-hidden": true,
});

/** A model: a score that steps up version by version. */
export function GlyphClimb({ size = 28, className }: P) {
  return (
    <svg {...svg(size, className)}>
      <path d="M5 25.5H12.5V18H20V10H27" />
      <circle cx="5" cy="25.5" r="1.9" fill="var(--raised)" />
      <circle cx="12.5" cy="18" r="1.9" fill="var(--raised)" />
      <circle cx="20" cy="10" r="1.9" fill="var(--raised)" />
      <circle cx="27" cy="10" r="2.4" className="gl-hot" />
    </svg>
  );
}

/** Coding, from your history: a terminal session. */
export function GlyphTerminal({ size = 28, className }: P) {
  return (
    <svg {...svg(size, className)}>
      <rect x="4" y="6" width="24" height="20" rx="4.5" />
      <path d="M10 13.5 14 17l-4 3.5" className="gl-hot-line" />
      <path d="M17 21h5.5" />
    </svg>
  );
}

/** From a dataset: rows and columns, one answer checked. */
export function GlyphTable({ size = 28, className }: P) {
  return (
    <svg {...svg(size, className)}>
      <rect x="4" y="5" width="24" height="22" rx="4.5" />
      <path d="M4 12.5h24M4 19.5h24M14.5 12.5V27" />
      <path d="m18.4 23.6 2.1 2.1 4-4.4" className="gl-hot-line" />
    </svg>
  );
}

/** Describe it: a few lines of text and a caret still blinking. */
export function GlyphCaret({ size = 28, className }: P) {
  return (
    <svg {...svg(size, className)}>
      <path d="M5.5 9.5H26.5M5.5 15.5H26.5M5.5 21.5H15" />
      <path d="M19.5 18v7" className="gl-hot-line" strokeWidth="2.2" />
    </svg>
  );
}

/* The hill: hill climbing, drawn as a landscape. Stacked ridgelines (each one a slice through the hill, nearer
   slices lower on the page and each hiding what is behind it) make a mound, and a switchback trail climbs it from
   the near foot to the summit. The trail draws itself once, then its dashes keep walking uphill. */

const W = 360, H = 170, N = 15, XC = 222, PEAK = 7;

function ridge(i: number, x: number) {
  const base = 34 + i * 8.2;
  const height = 84 * Math.exp(-(((i - PEAK) / 4.6) ** 2)) + 5;
  const shape = Math.exp(-(((x - XC) / (62 + Math.abs(i - PEAK) * 5)) ** 2));
  const rough = 1.6 * Math.sin(x / 9 + i * 1.7) + 1.1 * Math.sin(x / 23 - i);
  return base - height * shape - rough * (0.4 + shape);
}

const RIDGES = Array.from({ length: N }, (_, i) => {
  let d = "";
  for (let x = 0; x <= W; x += 4) d += `${x ? "L" : "M"}${x} ${ridge(i, x).toFixed(1)} `;
  return { i, line: d, fill: `${d}L${W} ${H} L0 ${H} Z` };
});

// the trail: from the near foot, a switchback each slice, up to the summit's slice
const TRAIL = (() => {
  const pts: [number, number][] = [];
  const from = N - 1, steps = from - PEAK;
  for (let k = 0; k <= steps; k++) {
    const i = from - k, t = k / steps;
    const x = XC - 150 * (1 - t) ** 1.25 + (k % 2 ? 20 : -6) * (1 - t);
    pts.push([x, ridge(i, x) - 1]);
  }
  return pts;
})();
const TRAIL_D = TRAIL.map(([x, y], k) => `${k ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join(" ");
const TOP = TRAIL[TRAIL.length - 1];

export function ClimbHero() {
  return (
    <svg className="rv-hill" viewBox={`0 0 ${W} ${H}`} fill="none" aria-hidden="true">
      <defs>
        <linearGradient id="rv-hill-fade" x1="0" x2="0" y1="0" y2="1">
          <stop offset=".55" stopColor="#fff" />
          <stop offset="1" stopColor="#fff" stopOpacity="0" />
        </linearGradient>
        <linearGradient id="rv-hill-side" x1="0" x2="1" y1="0" y2="0">
          <stop offset="0" stopColor="#fff" stopOpacity="0" />
          <stop offset=".18" stopColor="#fff" />
          <stop offset=".9" stopColor="#fff" />
          <stop offset="1" stopColor="#fff" stopOpacity="0" />
        </linearGradient>
        <mask id="rv-hill-m"><rect width={W} height={H} fill="url(#rv-hill-fade)" /></mask>
        <mask id="rv-hill-s"><rect width={W} height={H} fill="url(#rv-hill-side)" /></mask>
        <mask id="rv-hill-reveal"><path className="rv-hill-reveal" d={TRAIL_D} pathLength={1} stroke="#fff" strokeWidth="6" /></mask>
      </defs>
      <g mask="url(#rv-hill-m)">
        <g mask="url(#rv-hill-s)">
          {RIDGES.map((r) => (
            <g key={r.i} className="rv-ridge" style={{ animationDelay: `${r.i * 45}ms`, opacity: 0.35 + (r.i / N) * 0.65 }}>
              <path d={r.fill} className="rv-ridge-fill" />
              <path d={r.line} className="rv-ridge-line" />
            </g>
          ))}
        </g>
        <path d={TRAIL_D} className="rv-trail" mask="url(#rv-hill-reveal)" />
      </g>
      <g className="rv-flag" transform={`translate(${TOP[0].toFixed(1)} ${TOP[1].toFixed(1)})`}>
        <path d="M0 0V-17" className="rv-flag-pole" />
        <path d="M0 -17L10 -13.5L0 -10Z" className="rv-flag-cloth" />
      </g>
    </svg>
  );
}
