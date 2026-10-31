import type { Metadata } from "next";
import Link from "next/link";
import { SlopeChart } from "@/components/SlopeChart";
import type { Summary } from "@/lib/episode";
import { END_REASON_FA } from "@/lib/episode";
import {
  type Aggregate,
  type Stats,
  listEpisodes,
  listResultSets,
  readAggregate,
  readManifest,
  readTuning,
} from "@/lib/results";

export const metadata: Metadata = { title: "نتایج آزمایش" };
export const dynamic = "force-dynamic";

const ROWS: { key: string; label: string; fmt?: (v: number) => string; lowerIsBetter?: boolean }[] = [
  { key: "reward", label: "امتیاز اپیزود (R)" },
  { key: "actions_executed", label: "اقدام‌های اجراشده", lowerIsBetter: true },
  { key: "clues", label: "سرنخ‌های کشف‌شده" },
  { key: "invalid", label: "پیشنهادهای نامعتبر (I)", lowerIsBetter: true },
  { key: "invalid_rate", label: "نرخ پیشنهاد نامعتبر", fmt: (v) => `${(v * 100).toFixed(1)}%`, lowerIsBetter: true },
  { key: "actions_fallback", label: "اقدام‌های Fallback", lowerIsBetter: true },
  { key: "llm_calls", label: "فراخوانی مدل", lowerIsBetter: true },
  { key: "tokens_total", label: "توکن (ورودی + خروجی)", fmt: (v) => Math.round(v).toLocaleString("en-US"), lowerIsBetter: true },
  { key: "runtime_s", label: "زمان اجرا (ثانیه)", fmt: (v) => v.toFixed(1), lowerIsBetter: true },
];

export default async function ResultsPage({ searchParams }: PageProps<"/results">) {
  const sets = await listResultSets();
  const requested = (await searchParams).set;
  const set = typeof requested === "string" && sets.includes(requested) ? requested : sets[0];
  if (!set) {
    return <p className="sheet mt-6 p-6 text-ink-soft">هنوز نتیجه‌ای ثبت نشده است.</p>;
  }
  const [aggregate, manifest, episodes, tuning] = await Promise.all([
    readAggregate(set),
    readManifest(set),
    listEpisodes(set),
    readTuning(),
  ]);
  if (!aggregate) {
    return (
      <p className="sheet mt-6 p-6 text-ink-soft">
        آزمایش <span dir="ltr">{set}</span> هنوز در حال اجراست ({episodes.length} اپیزود ذخیره شده). اپیزودهای تمام‌شده در{" "}
        <Link href="/episodes" className="text-brass underline underline-offset-4">بازپخش</Link> هستند.
      </p>
    );
  }
  const pairs = pairPoints(episodes);

  return (
    <>
      <header className="flex flex-wrap items-end justify-between gap-4 pt-2 pb-6">
        <div>
          <h1 className="display text-[40px]">نتایج آزمایش</h1>
          <p className="mt-1 max-w-[72ch] text-ink-soft">
            {aggregate.pairs} اجرای جفتی: در هر جفت هر دو سیستم با seed، تنظیمات تولید، محیط، سقف اقدام و بودجه‌ی توکن یکسان اجرا شده‌اند.
          </p>
        </div>
        {sets.length > 1 && (
          <nav className="flex gap-1" aria-label="مجموعه نتایج">
            {sets.map((s) => (
              <Link key={s} href={`/results?set=${s}`} dir="ltr" className={`rounded-md px-3 py-1.5 text-[13px] ${s === set ? "bg-ink text-sheet" : "sheet"}`}>
                {s}
              </Link>
            ))}
          </nav>
        )}
      </header>

      <section className="sheet overflow-x-auto p-2">
        <table className="data-table">
          <thead>
            <tr>
              <th>معیار</th>
              <th className="num">Baseline (میانگین ± انحراف معیار)</th>
              <th className="num">دوعاملی (میانگین ± انحراف معیار)</th>
              <th className="num">Δ جفتی (دوعاملی − Baseline)</th>
              <th>جفت‌هایی که مقدار دوعاملی بیشتر بود</th>
              <th className="num">p (Wilcoxon)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>نرخ موفقیت (رسیدن به خروج)</td>
              <td className="num">{pct(aggregate.systems.baseline?.success_rate)}</td>
              <td className="num">{pct(aggregate.systems.two_agent?.success_rate)}</td>
              <td className="num">—</td>
              <td>—</td>
              <td className="num">—</td>
            </tr>
            <tr>
              <td>موفقیت بدون هیچ اقدام Fallback</td>
              <td className="num">{pct(aggregate.systems.baseline?.success_without_fallback_rate)}</td>
              <td className="num">{pct(aggregate.systems.two_agent?.success_without_fallback_rate)}</td>
              <td className="num">—</td>
              <td>—</td>
              <td className="num">—</td>
            </tr>
            {ROWS.map((r) => (
              <tr key={r.key}>
                <td>{r.label}</td>
                <td className="num">{meanStd(aggregate, "baseline", r.key, r.fmt)}</td>
                <td className="num">{meanStd(aggregate, "two_agent", r.key, r.fmt)}</td>
                <td className="num">{diff(aggregate, r.key, r.fmt)}</td>
                <td>{aggregate.paired[r.key] ? `${aggregate.paired[r.key].two_agent_higher} از ${aggregate.pairs}` : "—"}</td>
                <td className="num">{aggregate.paired[r.key]?.wilcoxon_p ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="px-3 py-2 text-[13px] text-ink-soft">
          p: آزمون رتبه‌ای علامت‌دار Wilcoxon دقیق و دوطرفه روی تفاضل‌های جفتی (جفت‌های با تفاضل صفر کنار گذاشته می‌شوند). با ۵ جفت کوچک‌ترین p ممکن ۰٫۰۶۲۵ است؛ برای همین ۱۰ جفت اجرا شد.
        </p>
      </section>

      <section className="mt-8 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <SlopeChart title="امتیاز" points={pairs("reward")} />
        <SlopeChart title="اقدام‌های اجراشده" points={pairs("actions_executed")} higherIsBetter={false} />
        <SlopeChart title="پیشنهاد نامعتبر" points={pairs("invalid")} higherIsBetter={false} />
        <SlopeChart title="توکن مصرفی" points={pairs("tokens_total")} higherIsBetter={false} format={(v) => `${(v / 1000).toFixed(1)}k`} />
      </section>
      <p className="mt-2 text-[13px] text-ink-soft">
        هر خط یک جفت است؛ سبز یعنی سیستم دوعاملی در آن جفت بهتر بوده، قرمز یعنی بدتر، خاکستری یعنی برابر. خط ضخیم مشکی میانگین است.
      </p>

      <section className="mt-10">
        <h2 className="display text-[28px]">داده‌های خام هر اپیزود</h2>
        <div className="sheet mt-3 overflow-x-auto">
          <table className="data-table">
            <thead>
              <tr>
                <th className="num">جفت</th><th>سیستم</th><th className="num">R</th><th>خروج</th><th className="num">سرنخ</th>
                <th className="num">اقدام (P/R/F)</th><th className="num">نامعتبر (ساختار/قانون)</th>
                <th className="num">Critic (تأیید/رد معتبر/تأیید نامعتبر)</th><th className="num">توکن (ورودی/خروجی)</th>
                <th className="num">فراخوانی</th><th className="num">ثانیه</th><th>پایان</th>
              </tr>
            </thead>
            <tbody>
              {episodes.map((e) => (
                <tr key={e.run_id}>
                  <td className="num">{e.pair}</td>
                  <td><Link className="underline underline-offset-4" href={`/episodes/${set}/${e.run_id}`}>{e.system === "two_agent" ? "دوعاملی" : "Baseline"}</Link></td>
                  <td className="num font-bold">{e.reward}</td>
                  <td>{e.reached_exit ? "✓" : "✗"}</td>
                  <td className="num">{e.clues}</td>
                  <td className="num">{e.actions_executed} ({e.actions_producer}/{e.actions_revision}/{e.actions_fallback})</td>
                  <td className="num">{e.invalid} ({e.invalid_structural}/{e.invalid_legality})</td>
                  <td className="num">{e.system === "two_agent" ? `${e.critic_approved}/${e.critic_rejected_valid}/${e.critic_approved_invalid}` : "—"}</td>
                  <td className="num">{e.tokens_in.toLocaleString("en-US")}/{e.tokens_out.toLocaleString("en-US")}</td>
                  <td className="num">{e.llm_calls}</td>
                  <td className="num">{e.runtime_s}</td>
                  <td>{END_REASON_FA[e.end_reason] ?? e.end_reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {tuning && tuning.length > 0 && (
        <section className="mt-10">
          <h2 className="display text-[28px]">تنظیم پارامترهای تولید</h2>
          <p className="mt-1 max-w-[72ch] text-ink-soft">
            جست‌وجوی شبکه‌ای روی seedهای جداگانه‌ی تنظیم، هر تنظیم با هر دو سیستم؛ معیار انتخاب میانگین امتیاز هر دو سیستم است.
          </p>
          <div className="sheet mt-3 overflow-x-auto">
            <table className="data-table">
              <thead>
                <tr>
                  <th className="num">temperature</th>
                  <th className="num">top_p</th>
                  <th className="num">میانگین R هر دو</th>
                  <th className="num">R دوعاملی</th>
                  <th className="num">R Baseline</th>
                  <th className="num">خروج دوعاملی</th>
                  <th className="num">خروج Baseline</th>
                </tr>
              </thead>
              <tbody>
                {tuning.map((r) => {
                  const chosen =
                    manifest?.config.generation.temperature === r.temperature && manifest?.config.generation.top_p === r.top_p;
                  return (
                    <tr key={r.label} className={chosen ? "bg-brass-tint" : undefined}>
                      <td className="num">{r.temperature}</td>
                      <td className="num">{r.top_p}</td>
                      <td className="num font-bold">{r.mean_reward.toFixed(1)}</td>
                      <td className="num">{r.two_agent_reward.toFixed(1)}</td>
                      <td className="num">{r.baseline_reward.toFixed(1)}</td>
                      <td className="num">{Math.round(r.two_agent_success * 100)}%</td>
                      <td className="num">{Math.round(r.baseline_success * 100)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section className="mt-10 grid gap-6 lg:grid-cols-2">
        <div>
          <h2 className="display text-[28px]">الگوهای خطا</h2>
          <table className="data-table mt-3">
            <thead>
              <tr><th>الگو (مجموع اپیزودهای هر سیستم)</th><th className="num">Baseline</th><th className="num">دوعاملی</th></tr>
            </thead>
            <tbody>
              {FAILURES.map(([key, label]) => (
                <tr key={key}>
                  <td>{label}</td>
                  <td className="num">{total(episodes, "baseline", key)}</td>
                  <td className="num">{total(episodes, "two_agent", key)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {manifest && (
          <div>
            <h2 className="display text-[28px]">تنظیمات اجرا</h2>
            <table className="data-table mt-3">
              <tbody>
                {Object.entries(manifest.model).map(([k, v]) => (
                  <tr key={k}><td>{k}</td><td dir="ltr" className="json text-right">{String(v)}</td></tr>
                ))}
                <tr><td>generation</td><td dir="ltr" className="json text-right">{JSON.stringify(manifest.config.generation)}</td></tr>
                <tr><td>game</td><td dir="ltr" className="json text-right">{JSON.stringify(manifest.config.game)}</td></tr>
                {Object.entries(manifest.libraries).filter(([, v]) => v).map(([k, v]) => (
                  <tr key={k}><td>{k}</td><td dir="ltr" className="json text-right">{v}</td></tr>
                ))}
                <tr><td>python</td><td dir="ltr" className="json text-right">{manifest.python}</td></tr>
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}

const FAILURES: [keyof Summary, string][] = [
  ["invalid_structural", "خطای ساختاری JSON"],
  ["invalid_legality", "اقدام غیرقانونی (مسیر نیست، در قفل، شیء دیده‌نشده)"],
  ["repeated_inspects", "inspect تکراری یک اتاق"],
  ["oscillations", "رفت‌وبرگشت A→B→A"],
  ["critic_rejected_valid", "رد اقدام معتبر توسط Critic"],
  ["critic_approved_invalid", "تأیید اقدام نامعتبر توسط Critic"],
  ["critic_parse_errors", "خروجی ناخوانای Critic"],
  ["fallback_invalid_tries", "تلاش نامعتبر Fallback"],
];

function pairPoints(episodes: Summary[]) {
  return (metric: keyof Summary) =>
    [...new Set(episodes.map((e) => e.pair))].flatMap((pair) => {
      const b = episodes.find((e) => e.pair === pair && e.system === "baseline");
      const t = episodes.find((e) => e.pair === pair && e.system === "two_agent");
      return b && t ? [{ pair, baseline: Number(b[metric]), twoAgent: Number(t[metric]) }] : [];
    });
}

function total(episodes: Summary[], system: string, key: keyof Summary) {
  return episodes.filter((e) => e.system === system).reduce((s, e) => s + Number(e[key]), 0);
}

const pct = (v?: number) => (v === undefined ? "—" : `${Math.round(v * 100)}%`);

function meanStd(a: Aggregate, system: string, key: string, fmt = (v: number) => v.toFixed(1)) {
  const s = a.systems[system]?.[key] as Stats | undefined;
  return s ? `${fmt(s.mean)} ± ${fmt(s.std)}` : "—";
}

function diff(a: Aggregate, key: string, fmt = (v: number) => v.toFixed(1)) {
  const p = a.paired[key];
  if (!p) return "—";
  return `${p.mean_diff > 0 ? "+" : ""}${fmt(p.mean_diff)}`;
}
