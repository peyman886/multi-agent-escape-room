import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { EpisodeViewer } from "@/components/EpisodeViewer";
import { END_REASON_FA, SYSTEM_FA } from "@/lib/episode";
import { readEpisode, readManifest } from "@/lib/results";

export const dynamic = "force-dynamic";

export async function generateMetadata({ params }: PageProps<"/episodes/[provider]/[run]">): Promise<Metadata> {
  return { title: (await params).run };
}

export default async function EpisodePage({ params }: PageProps<"/episodes/[provider]/[run]">) {
  const { provider, run } = await params;
  const [episode, manifest] = await Promise.all([readEpisode(provider, run), readManifest(provider)]);
  if (!episode) notFound();
  const s = episode.summary;
  const budget = manifest?.config.game.token_budget ?? 30_000;

  return (
    <>
      <header className="flex flex-wrap items-end justify-between gap-4 pt-2 pb-6">
        <div>
          <Link href="/episodes" className="text-[13px] text-ink-soft hover:text-ink">بازگشت به فهرست اپیزودها</Link>
          <h1 className="display mt-1 text-[36px]">
            جفت {s.pair}، {SYSTEM_FA[s.system]}
          </h1>
          <p dir="ltr" className="text-right text-[13px] text-ink-soft">
            {provider} / seed {s.seed}
          </p>
        </div>
        <dl className="flex flex-wrap gap-2 text-[13px]">
          <Stat label="امتیاز" value={s.reward} strong />
          <Stat label="خروج" value={s.reached_exit ? "بله" : "خیر"} />
          <Stat label="سرنخ" value={s.clues} />
          <Stat label="نامعتبر" value={s.invalid} />
          <Stat label="اقدام" value={s.actions_executed} />
          <Stat label="فراخوانی مدل" value={s.llm_calls} />
          <Stat label="زمان (ثانیه)" value={s.runtime_s} />
          <Stat label="پایان" value={END_REASON_FA[s.end_reason] ?? s.end_reason} />
        </dl>
      </header>
      <EpisodeViewer turns={episode.history} summary={s} budget={budget} />
    </>
  );
}

function Stat({ label, value, strong }: { label: string; value: string | number; strong?: boolean }) {
  return (
    <div className={`rounded-md px-3 py-1.5 ${strong ? "bg-ink text-sheet" : "sheet"}`}>
      <dt className={strong ? "text-sheet/70" : "text-ink-soft"}>{label}</dt>
      <dd className="font-bold tabular-nums">{value}</dd>
    </div>
  );
}
