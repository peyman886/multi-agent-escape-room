/**
 * Paired comparison: one line per pair, from the baseline value (left) to the two-agent value (right).
 * Colour says which system did better for that pair, so the 5 pairs read at a glance.
 */
type Point = { pair: number; baseline: number; twoAgent: number };

export function SlopeChart({ title, points, higherIsBetter = true, format = (v) => String(v) }: {
  title: string;
  points: Point[];
  higherIsBetter?: boolean;
  format?: (v: number) => string;
}) {
  const W = 320;
  const H = 230;
  const X1 = 78;
  const X2 = 242;
  const TOP = 34;
  const BOTTOM = H - 26;
  const values = points.flatMap((p) => [p.baseline, p.twoAgent]);
  let lo = Math.min(...values);
  let hi = Math.max(...values);
  if (lo === hi) { lo -= 1; hi += 1; }
  const y = (v: number) => BOTTOM - ((v - lo) / (hi - lo)) * (BOTTOM - TOP);
  const mean = (k: "baseline" | "twoAgent") => points.reduce((s, p) => s + p[k], 0) / points.length;

  const colour = (p: Point) => {
    if (p.twoAgent === p.baseline) return "var(--silver)";
    return (p.twoAgent > p.baseline) === higherIsBetter ? "var(--verdigris)" : "var(--oxblood)";
  };

  return (
    <figure className="sheet p-3">
      <figcaption className="display px-1 text-[20px]">{title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={title} direction="ltr">
        <text x={X1} y={20} textAnchor="middle" fontSize="12" fill="var(--ink-soft)">Baseline</text>
        <text x={X2} y={20} textAnchor="middle" fontSize="12" fill="var(--ink-soft)">Two-agent</text>
        <line x1={X1} y1={TOP - 6} x2={X1} y2={BOTTOM + 6} stroke="var(--line)" />
        <line x1={X2} y1={TOP - 6} x2={X2} y2={BOTTOM + 6} stroke="var(--line)" />
        {points.map((p) => (
          <g key={p.pair}>
            <line x1={X1} y1={y(p.baseline)} x2={X2} y2={y(p.twoAgent)} stroke={colour(p)} strokeWidth="2.2" />
            <circle cx={X1} cy={y(p.baseline)} r="4" fill={colour(p)} />
            <circle cx={X2} cy={y(p.twoAgent)} r="4" fill={colour(p)} />
            <text x={X1 - 10} y={y(p.baseline) + 4} textAnchor="end" fontSize="11" fill="var(--ink)">
              {format(p.baseline)}
            </text>
            <text x={X2 + 10} y={y(p.twoAgent) + 4} fontSize="11" fill="var(--ink)">
              {format(p.twoAgent)} <tspan fill="var(--ink-soft)">p{p.pair}</tspan>
            </text>
          </g>
        ))}
        {(["baseline", "twoAgent"] as const).map((k) => {
          const x = k === "baseline" ? X1 : X2;
          return <line key={k} x1={x - 14} x2={x + 14} y1={y(mean(k))} y2={y(mean(k))} stroke="var(--ink)" strokeWidth="3" />;
        })}
        <text x={(X1 + X2) / 2} y={H - 6} textAnchor="middle" fontSize="11" fill="var(--ink-soft)">
          mean: {format(Number(mean("baseline").toFixed(1)))} → {format(Number(mean("twoAgent").toFixed(1)))}
        </text>
      </svg>
    </figure>
  );
}
