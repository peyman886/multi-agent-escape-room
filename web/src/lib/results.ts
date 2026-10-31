import "server-only";
import { readdir, readFile } from "node:fs/promises";
import path from "node:path";
import type { EpisodeFile, Summary } from "./episode";

/** Repository root (the web app lives in <root>/web); overridable for the Docker image. */
export const REPO_ROOT = process.env.ESCAPE_ROOM_ROOT ?? path.resolve(process.cwd(), "..");
const RESULTS = path.join(REPO_ROOT, "experiments", "results");

export type Stats = { mean: number; std: number; min: number; max: number };
export type SystemStats = {
  episodes: number;
  success_rate: number;
  success_without_fallback_rate: number;
  pooled_invalid_rate: number;
} & Record<string, Stats | number>;
export type Paired = {
  diffs: number[];
  mean_diff: number;
  two_agent_higher: number;
  ties: number;
  baseline_higher: number;
  wilcoxon_p?: number | null;
};
export type Aggregate = { systems: Record<string, SystemStats>; paired: Record<string, Paired>; pairs: number };
export type Manifest = {
  created_at: string;
  provider: string;
  model: Record<string, string | boolean | null>;
  config: { game: Record<string, number>; generation: Record<string, unknown> };
  protocol: Record<string, unknown>;
  libraries: Record<string, string | null>;
  python: string;
  platform: string;
};

async function readJson<T>(file: string): Promise<T | null> {
  try {
    return JSON.parse(await readFile(file, "utf-8")) as T;
  } catch {
    return null;
  }
}

/** Result directories (finished or still running), the local model first. */
export async function listResultSets(): Promise<string[]> {
  try {
    const dirs = await readdir(RESULTS, { withFileTypes: true });
    const names = [];
    for (const d of dirs) {
      if (d.isDirectory() && (await readJson(path.join(RESULTS, d.name, "manifest.json")))) names.push(d.name);
    }
    return names.sort((a, b) => Number(b.includes("local")) - Number(a.includes("local")) || a.localeCompare(b));
  } catch {
    return [];
  }
}

const safe = (name: string) => /^[\w.\-]+$/.test(name);

export async function readAggregate(provider: string) {
  return safe(provider) ? readJson<Aggregate>(path.join(RESULTS, provider, "aggregate.json")) : null;
}

export async function readManifest(provider: string) {
  return safe(provider) ? readJson<Manifest>(path.join(RESULTS, provider, "manifest.json")) : null;
}

export async function listEpisodes(provider: string): Promise<Summary[]> {
  if (!safe(provider)) return [];
  try {
    const files = (await readdir(path.join(RESULTS, provider, "episodes"))).filter((f) => f.endsWith(".json"));
    const episodes = await Promise.all(files.map((f) => readJson<EpisodeFile>(path.join(RESULTS, provider, "episodes", f))));
    return episodes
      .filter((e): e is EpisodeFile => e !== null)
      .map((e) => e.summary)
      .sort((a, b) => a.pair - b.pair || a.system.localeCompare(b.system));
  } catch {
    return [];
  }
}

export async function readEpisode(provider: string, runId: string) {
  if (!safe(provider) || !safe(runId)) return null;
  return readJson<EpisodeFile>(path.join(RESULTS, provider, "episodes", `${runId}.json`));
}

export type TuningRow = {
  label: string;
  temperature: number;
  top_p: number;
  mean_reward: number;
  two_agent_reward: number;
  baseline_reward: number;
  two_agent_success: number;
  baseline_success: number;
};

/** Grid search over sampling settings (tuning seeds only), best first. */
export async function readTuning() {
  return readJson<TuningRow[]>(path.join(RESULTS, "tuning", "tuning.json"));
}
