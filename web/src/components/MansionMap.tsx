import type { Knowledge, VisibleObject } from "@/lib/episode";
import { PASSAGES, PLACEMENT, ROOMS, passageId, type RoomInfo } from "@/lib/world";

const W = 156;
const H = 88;
const GX = 74;
const GY = 54;
const PAD = 24;
const VB_W = 2 * PAD + 3 * W + 2 * GX;
const VB_H = 2 * PAD + 4 * H + 3 * GY;

const x0 = (r: RoomInfo) => PAD + r.col * (W + GX);
const y0 = (r: RoomInfo) => PAD + r.row * (H + GY);
const center = (r: RoomInfo) => ({ x: x0(r) + W / 2, y: y0(r) + H / 2 });
const room = (id: string) => ROOMS.find((r) => r.id === id)!;

type Props = {
  knowledge: Knowledge;
  /** "agent": only what the agents have observed. "truth": also the hidden objects (never shown to agents). */
  view?: "agent" | "truth";
  /** Optional reference route (room ids), drawn dashed. */
  route?: string[];
  className?: string;
  title?: string;
};

export function MansionMap({ knowledge, view = "agent", route, className, title = "نقشه عمارت" }: Props) {
  const here = center(room(knowledge.location));
  return (
    <svg viewBox={`0 0 ${VB_W} ${VB_H}`} className={className} role="img" aria-label={title} direction="ltr">
      <defs>
        <pattern id="fog" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="7" height="7" fill="var(--fog)" />
          <line x1="0" y1="0" x2="0" y2="7" stroke="#c3c9c1" strokeWidth="2" />
        </pattern>
      </defs>

      {/* reference route: a soft band under the corridors it uses (rooms are drawn on top) */}
      {route && route.length > 1 && (
        <polyline
          points={route.map((id) => `${center(room(id)).x},${center(room(id)).y}`).join(" ")}
          fill="none"
          stroke="var(--verdigris)"
          strokeWidth="14"
          strokeLinejoin="round"
          strokeLinecap="round"
          opacity="0.22"
        />
      )}

      {PASSAGES.map((p) => (
        <Door key={passageId(p)} a={room(p.a)} b={room(p.b)} lockKey={p.key} open={!p.key || knowledge.unlocked.includes(passageId(p))} />
      ))}

      {ROOMS.map((r) => (
        <Room
          key={r.id}
          info={r}
          visited={knowledge.visited.includes(r.id)}
          inspected={knowledge.inspected.includes(r.id)}
          seen={knowledge.seen[r.id] ?? []}
          hidden={view === "truth" && !knowledge.inspected.includes(r.id) ? PLACEMENT[r.id] ?? [] : []}
        />
      ))}

      {knowledge.trail.length > 1 && (
        <polyline
          points={knowledge.trail.map((id) => `${center(room(id)).x + 30},${center(room(id)).y + 24}`).join(" ")}
          fill="none"
          stroke="var(--brass)"
          strokeWidth="3"
          strokeLinejoin="round"
          strokeLinecap="round"
          opacity="0.45"
        />
      )}

      {/* the agent: moves with a short transition, the only animated element of the map */}
      <g style={{ transform: `translate(${here.x + 30}px, ${here.y + 24}px)`, transition: "transform 450ms ease" }}>
        <circle r="11" fill="var(--brass)" stroke="var(--ink)" strokeWidth="2" />
        <circle r="3.5" fill="var(--sheet)" />
      </g>
    </svg>
  );
}

function Door({ a, b, lockKey, open }: { a: RoomInfo; b: RoomInfo; lockKey?: string; open: boolean }) {
  const horizontal = a.row === b.row;
  const [l, r] = horizontal ? (a.col < b.col ? [a, b] : [b, a]) : a.row < b.row ? [a, b] : [b, a];
  const x1 = horizontal ? x0(l) + W : x0(l) + W / 2;
  const y1 = horizontal ? y0(l) + H / 2 : y0(l) + H;
  const x2 = horizontal ? x0(r) : x0(r) + W / 2;
  const y2 = horizontal ? y0(r) + H / 2 : y0(r);
  const mx = (x1 + x2) / 2;
  const my = (y1 + y2) / 2;
  const colour = !lockKey ? "var(--ink)" : open ? "var(--verdigris)" : "var(--oxblood)";
  return (
    <g>
      <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={colour} strokeWidth={lockKey ? 3 : 2.5} strokeDasharray={lockKey && !open ? "6 5" : undefined} />
      {lockKey && (
        <g transform={`translate(${mx} ${my})`}>
          <rect x="-8" y="-6" width="16" height="13" rx="2.5" fill={open ? "var(--verdigris-tint)" : "var(--oxblood-tint)"} stroke={colour} strokeWidth="1.6" />
          <path d={open ? "M-4,-6 v-4 a4,4 0 0 1 8,0" : "M-4,-6 v-3 a4,4 0 0 1 8,0 v3"} fill="none" stroke={colour} strokeWidth="1.6" />
          <text
            x={horizontal ? 0 : 14}
            y={horizontal ? -16 : 4}
            textAnchor={horizontal ? "middle" : "start"}
            fontSize="10"
            fill={lockKey.startsWith("brass") ? "var(--brass)" : "var(--silver)"}
            fontFamily="var(--font-mono)"
          >
            {lockKey}
          </text>
        </g>
      )}
    </g>
  );
}

function Room({ info, visited, inspected, seen, hidden }: {
  info: RoomInfo;
  visited: boolean;
  inspected: boolean;
  seen: VisibleObject[];
  hidden: { id: string; type: "key" | "clue" }[];
}) {
  const isExit = info.id === "exit";
  const fill = isExit ? "var(--verdigris-tint)" : visited ? "var(--sheet)" : "url(#fog)";
  const items = [...seen.map((o) => ({ ...o, ghost: false })), ...hidden.map((o) => ({ ...o, ghost: true }))];
  return (
    <g>
      <rect x={x0(info)} y={y0(info)} width={W} height={H} rx="5" fill={fill} stroke={visited || isExit ? "var(--ink)" : "#a9b0a7"} strokeWidth={visited ? 1.8 : 1.2} />
      <text x={x0(info) + W / 2} y={y0(info) + 34} textAnchor="middle" fontSize="21" fontFamily="var(--font-display)" fontWeight="600" fill={visited || isExit ? "var(--ink)" : "#6d7469"} direction="rtl">
        {info.fa}
      </text>
      <text x={x0(info) + W / 2} y={y0(info) + 50} textAnchor="middle" fontSize="10.5" fill="var(--ink-soft)">
        {info.en}
      </text>
      {inspected && (
        <g transform={`translate(${x0(info) + W - 16} ${y0(info) + 14})`} aria-label="inspected">
          <circle r="5" fill="none" stroke="var(--verdigris)" strokeWidth="1.6" />
          <line x1="3.5" y1="3.5" x2="7.5" y2="7.5" stroke="var(--verdigris)" strokeWidth="1.8" strokeLinecap="round" />
        </g>
      )}
      {items.map((o, i) => (
        <Item key={o.id} x={x0(info) + 12 + i * 70} y={y0(info) + 62} id={o.id} type={o.type} ghost={o.ghost} />
      ))}
    </g>
  );
}

function Item({ x, y, id, type, ghost }: { x: number; y: number; id: string; type: "key" | "clue"; ghost: boolean }) {
  const colour = type === "clue" ? "var(--verdigris)" : id.startsWith("brass") ? "var(--brass)" : "var(--silver)";
  const label = type === "clue" ? "clue" : id.replace("_key", " key");
  return (
    <g transform={`translate(${x} ${y})`} opacity={ghost ? 0.75 : 1}>
      <rect width="64" height="17" rx="8.5" fill={ghost ? "none" : "var(--sheet)"} stroke={colour} strokeWidth="1.3" strokeDasharray={ghost ? "3 3" : undefined} />
      <text x="32" y="12.2" textAnchor="middle" fontSize="10" fill={colour} fontFamily="var(--font-mono)">
        {label}
      </text>
    </g>
  );
}
