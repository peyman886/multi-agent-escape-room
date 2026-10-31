/** Episode data shapes (as written by src/escape_room/graph.py and experiments.py) and pure helpers. */

import { PASSAGES, neighbour, passageId } from "./world";

export type VisibleObject = { id: string; type: "key" | "clue"; visible?: boolean; collected?: boolean; discovered?: boolean };

export type Observation = {
  location: string;
  inventory: string[];
  objects: VisibleObject[];
  goal: string;
  exits: Record<string, string>;
  locked_exits: Record<string, string>;
};

export type ActionJson = { action: string; parameters: Record<string, string> };

export type CycleEntry =
  | { kind: "proposal"; attempt: number; text: string; prompt_tokens: number; completion_tokens: number; latency_s: number }
  | { kind: "validation"; attempt: number; valid: boolean; stage: string; code: string; message: string }
  | {
      kind: "critique";
      attempt: number;
      reason: string;
      issue: string;
      suggestion: string;
      approved: boolean;
      parse_error: string | null;
      approved_invalid: boolean;
      prompt_tokens: number;
      completion_tokens: number;
    }
  | { kind: "fallback"; try: number; strategy: string; candidate: ActionJson | null; valid: boolean; code: string; message: string };

export type Source = "producer" | "revision" | "fallback";

export type Turn = {
  step: number;
  action: ActionJson;
  action_text: string;
  source: Source;
  message: string;
  reward: number;
  observation: Observation;
  cycle: CycleEntry[];
};

export type Summary = {
  run_id: string;
  pair: number;
  system: "two_agent" | "baseline";
  seed: number;
  provider: string;
  model: string;
  reached_exit: boolean;
  clues: number;
  invalid: number;
  reward: number;
  end_reason: string;
  actions_executed: number;
  actions_producer: number;
  actions_revision: number;
  actions_fallback: number;
  proposals: number;
  revisions: number;
  invalid_structural: number;
  invalid_legality: number;
  invalid_rate: number;
  critic_reviews: number;
  critic_approved: number;
  critic_rejected_valid: number;
  critic_approved_invalid: number;
  critic_parse_errors: number;
  fallback_invocations: number;
  fallback_invalid_tries: number;
  llm_calls: number;
  llm_calls_producer: number;
  llm_calls_critic: number;
  tokens_in: number;
  tokens_out: number;
  tokens_total: number;
  runtime_s: number;
  repeated_inspects: number;
  oscillations: number;
  success_without_fallback: boolean;
};

export type EpisodeFile = { summary: Summary; history: Turn[] };

export type LiveEvent = { kind: string; step: number; tokens_used?: number; [key: string]: unknown };

/** What the agents know after `turns` (everything derives from observations, like VisibleMemory in Python). */
export type Knowledge = {
  location: string;
  inventory: string[];
  visited: string[];
  inspected: string[];
  unlocked: string[];
  seen: Record<string, VisibleObject[]>;
  trail: string[];
};

export function knowledgeAfter(turns: Turn[]): Knowledge {
  const k: Knowledge = { location: "entrance", inventory: [], visited: ["entrance"], inspected: [], unlocked: [], seen: {}, trail: ["entrance"] };
  for (const turn of turns) {
    const before = k.location;
    const obs = turn.observation;
    k.location = obs.location;
    k.inventory = obs.inventory;
    if (!k.visited.includes(obs.location)) k.visited.push(obs.location);
    if (k.trail.at(-1) !== obs.location) k.trail.push(obs.location);
    if (turn.action.action === "inspect" && !k.inspected.includes(obs.location)) k.inspected.push(obs.location);
    if (k.inspected.includes(obs.location)) k.seen[obs.location] = obs.objects;
    const target = turn.action.parameters?.target_id;
    if (turn.action.action === "use" && target && target !== "inventory") {
      const other = neighbour(before, target) ?? target;
      const p = PASSAGES.find((q) => (q.a === before && q.b === other) || (q.b === before && q.a === other));
      if (p && !k.unlocked.includes(passageId(p))) k.unlocked.push(passageId(p));
    }
  }
  return k;
}

export function describeAction(a: ActionJson | null | undefined): string {
  if (!a) return "—";
  if (a.action === "move") return `move ${a.parameters?.direction}`;
  if (a.action === "inspect") return "inspect";
  return `use ${a.parameters?.object_id} → ${a.parameters?.target_id || "inventory"}`;
}

/** Rebuilds executed turns (and the still-open cycle) from a live event stream. */
export function turnsFromEvents(events: LiveEvent[]): { turns: Turn[]; pending: CycleEntry[] } {
  const turns: Turn[] = [];
  let pending: CycleEntry[] = [];
  for (const e of events) {
    if (e.kind === "proposal" || e.kind === "validation" || e.kind === "critique") {
      pending.push({ ...(e as object), kind: e.kind } as CycleEntry);
    } else if (e.kind === "fallback_attempt") {
      pending.push({ ...(e as object), kind: "fallback" } as CycleEntry);
    } else if (e.kind === "execution") {
      const action = e.action as ActionJson;
      turns.push({
        step: e.step,
        action,
        action_text: describeAction(action),
        source: e.source as Source,
        message: e.message as string,
        reward: e.reward as number,
        observation: e.observation as Observation,
        cycle: pending,
      });
      pending = [];
    }
  }
  return { turns, pending };
}

export const SYSTEM_FA: Record<string, string> = { two_agent: "دوعاملی (Producer + Critic)", baseline: "Baseline (فقط Producer)" };

export const END_REASON_FA: Record<string, string> = {
  exit_reached: "رسیدن به خروج",
  max_actions: "سقف ۳۰ اقدام",
  token_budget: "پایان بودجه توکن",
  fallback_failed: "شکست Fallback",
  running: "در حال اجرا",
};

export const SOURCE_FA: Record<Source, string> = { producer: "پیشنهاد اولیه", revision: "پس از اصلاح", fallback: "Fallback" };
