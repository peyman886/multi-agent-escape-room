import type { Metadata } from "next";
import Link from "next/link";
import { END_REASON_FA } from "@/lib/episode";
import { listEpisodes, listResultSets } from "@/lib/results";

export const metadata: Metadata = { title: "بازپخش اپیزودها" };
export const dynamic = "force-dynamic";

export default async function EpisodesPage() {
  const sets = await listResultSets();
  const all = await Promise.all(sets.map(async (s) => ({ set: s, episodes: await listEpisodes(s) })));
  return (
    <>
      <header className="pt-2 pb-6">
        <h1 className="display text-[40px]">بازپخش اپیزودها</h1>
        <p className="mt-1 max-w-[70ch] text-ink-soft">
          هر اجرای آزمایش با تاریخچه‌ی کامل ذخیره شده است. یک اپیزود را باز کنید تا گام‌به‌گام ببینید هر اقدام چطور انتخاب شد.
        </p>
      </header>
      {all.length === 0 && <p className="sheet p-6 text-ink-soft">هنوز اپیزودی ذخیره نشده است.</p>}
      {all.map(({ set, episodes }) => (
        <section key={set} className="mb-10">
          <h2 dir="ltr" className="display mb-3 text-right text-[26px]">{set}</h2>
          <div className="sheet overflow-x-auto">
            <table className="data-table">
              <thead>
                <tr>
                  <th className="num">جفت</th>
                  <th>سیستم</th>
                  <th className="num">seed</th>
                  <th className="num">امتیاز</th>
                  <th>خروج</th>
                  <th className="num">اقدام‌ها</th>
                  <th className="num">از Fallback</th>
                  <th className="num">نامعتبر</th>
                  <th className="num">توکن</th>
                  <th>علت پایان</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {episodes.map((e) => (
                  <tr key={e.run_id}>
                    <td className="num">{e.pair}</td>
                    <td>{e.system === "two_agent" ? "دوعاملی" : "Baseline"}</td>
                    <td className="num">{e.seed}</td>
                    <td className="num font-bold">{e.reward}</td>
                    <td>{e.reached_exit ? <span className="text-verdigris">✓</span> : <span className="text-oxblood">✗</span>}</td>
                    <td className="num">{e.actions_executed}</td>
                    <td className="num">{e.actions_fallback}</td>
                    <td className="num">{e.invalid}</td>
                    <td className="num">{e.tokens_total.toLocaleString("en-US")}</td>
                    <td>{END_REASON_FA[e.end_reason] ?? e.end_reason}</td>
                    <td>
                      <Link href={`/episodes/${set}/${e.run_id}`} className="text-brass underline underline-offset-4">
                        بازپخش
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ))}
    </>
  );
}
