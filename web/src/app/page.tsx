import Link from "next/link";
import { MansionMap } from "@/components/MansionMap";
import { MapLegend } from "@/components/StatusPanel";
import type { Knowledge } from "@/lib/episode";
import { listResultSets, readAggregate } from "@/lib/results";

export const dynamic = "force-dynamic";

const START: Knowledge = { location: "entrance", inventory: [], visited: ["entrance"], inspected: [], unlocked: [], seen: {}, trail: ["entrance"] };
// Shortest route that collects three clues (130 points, 11 actions), computed by `escape-room optimal`.
const REFERENCE_ROUTE = ["entrance", "central_hall", "library", "study", "storage", "gallery", "exit"];

export default async function Overview() {
  const sets = await listResultSets();
  const aggregate = sets[0] ? await readAggregate(sets[0]) : null;

  return (
    <>
      <section className="grid items-center gap-10 pt-4 pb-14 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
        <div>
          <h1 className="display text-[44px] leading-[1.1] md:text-[56px]">دو عامل، یک عمارت قفل‌شده</h1>
          <p className="mt-5 max-w-[56ch] text-[16.5px] text-ink-soft">
            یک Producer اقدام بعدی را پیشنهاد می‌دهد، Validator ساختار و قانونی بودنش را می‌سنجد و Critic آن را از نظر
            راهبردی نقد می‌کند. اقدام فقط وقتی اجرا می‌شود که هم معتبر باشد و هم تأیید شود؛ وگرنه Producer یک فرصت اصلاح
            دارد و بعد از آن Fallback وارد می‌شود. همه‌چیز در یک گراف LangGraph و با یک مدل برای هر دو عامل: Qwen3-4B-Instruct-2507 روی GPU لپ‌تاپ.
          </p>
          <p className="mt-4 max-w-[56ch] text-[16.5px] text-ink-soft">
            عامل‌ها نقشه و قفل‌ها را از اول می‌دانند، ولی نمی‌دانند کلیدها کجاست. هر اتاقی که ندیده‌اند برایشان در مه است.
          </p>
          <div className="mt-7 flex flex-wrap gap-3">
            <Link href="/play" className="btn btn-primary">اجرای زنده یک اپیزود</Link>
            <Link href="/results" className="btn">نتایج پنج اجرای جفتی</Link>
          </div>
        </div>
        <figure>
          <div className="sheet p-3">
            <MansionMap knowledge={START} view="truth" route={REFERENCE_ROUTE} className="w-full" title="نقشه عمارت با اشیای پنهان" />
          </div>
          <figcaption className="mt-2 text-[13px] text-ink-soft">
            نقشه‌ی ثابت بازی (شمال بالا، شرق راست). اشیای خط‌چین پنهان‌اند تا وقتی عامل در آن اتاق <span dir="ltr">inspect</span> کند؛
            نوار سبز کم‌رنگ مسیر مرجع ۱۱ اقدامی با ۱۳۰ امتیاز است.
          </figcaption>
          <MapLegend />
        </figure>
      </section>

      <section className="border-t border-line py-12">
        <h2 className="display text-[34px]">چرخه‌ی هر اقدام</h2>
        <p className="mt-2 max-w-[70ch] text-ink-soft">
          این مسیرها عیناً یال‌های گراف LangGraph هستند. Baseline همین گراف است بدون گره Critic؛ بقیه‌ی گره‌ها، پرامپت‌ها، بودجه و
          لاگ مشترک‌اند تا مقایسه منصفانه باشد.
        </p>
        <ol className="mt-8 grid gap-4 md:grid-cols-5">
          <Stage n={1} title="Producer" tone="border-brass" text="اقدام بعدی را به‌صورت JSON با فیلدهای action و parameters پیشنهاد می‌دهد." />
          <Stage n={2} title="Validator" tone="border-verdigris" text="ساختار JSON و قانونی بودن را بررسی می‌کند: وجود مسیر، باز بودن در، داشتن کلید." />
          <Stage n={3} title="Critic" tone="border-oxblood" text="با دیدن گزارش Validator، issue و reason و suggestion و approved برمی‌گرداند." />
          <Stage n={4} title="اصلاح یا Fallback" tone="border-silver" text="رد شد؟ یک فرصت اصلاح. باز هم رد؟ Fallback با حداکثر سه تلاش قاعده‌محور." />
          <Stage n={5} title="اجرا" tone="border-ink" text="فقط اقدام معتبر و تأییدشده اجرا می‌شود و مشاهده‌ی جدید به چرخه برمی‌گردد." />
        </ol>
      </section>

      <section className="grid gap-10 border-t border-line py-12 lg:grid-cols-2">
        <div>
          <h2 className="display text-[34px]">قواعد و امتیاز</h2>
          <table className="data-table mt-4">
            <thead>
              <tr><th>اقدام</th><th>پارامترها</th><th>شرط اجرا</th></tr>
            </thead>
            <tbody>
              <tr><td dir="ltr" className="json text-right">move</td><td dir="ltr" className="json text-right">direction</td><td>مسیر در آن جهت باشد و قفل نباشد</td></tr>
              <tr><td dir="ltr" className="json text-right">inspect</td><td>—</td><td>همیشه؛ اشیای اتاق را آشکار و سرنخ را کشف می‌کند</td></tr>
              <tr><td dir="ltr" className="json text-right">use</td><td dir="ltr" className="json text-right">object_id, target_id</td><td>برداشتن کلید دیده‌شده با inventory، یا باز کردن در قفل با جهت آن</td></tr>
            </tbody>
          </table>
          <p className="mt-6 text-ink-soft">
            امتیاز هر اپیزود <span dir="ltr" className="display text-[24px] text-ink">R = 100E + 10C − 5I</span>؛ E رسیدن به خروج، C
            سرنخ‌های کشف‌شده و I پیشنهادهای نامعتبر Producer (حتی اگر بعداً اصلاح شوند). سقف هر اپیزود ۳۰ اقدام و ۶۰٬۰۰۰ توکن است (برای هر دو سیستم برابر).
          </p>
        </div>
        <div>
          <h2 className="display text-[34px]">خلاصه‌ی نتایج</h2>
          {aggregate ? (
            <>
              <p className="mt-2 text-ink-soft">
                مدل <span dir="ltr">{sets[0]}</span>، {aggregate.pairs} اجرای جفتی با seed متفاوت.
              </p>
              <table className="data-table mt-4">
                <thead>
                  <tr><th>سیستم</th><th className="num">موفقیت</th><th className="num">میانگین امتیاز</th><th className="num">میانگین توکن</th></tr>
                </thead>
                <tbody>
                  {Object.entries(aggregate.systems).map(([system, s]) => (
                    <tr key={system}>
                      <td>{system === "two_agent" ? "دوعاملی" : "Baseline"}</td>
                      <td className="num">{Math.round(s.success_rate * 100)}%</td>
                      <td className="num">{(s.reward as { mean: number }).mean.toFixed(1)}</td>
                      <td className="num">{Math.round((s.tokens_total as { mean: number }).mean).toLocaleString("en-US")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <Link href="/results" className="btn mt-5">جدول کامل و تحلیل</Link>
            </>
          ) : (
            <p className="mt-3 text-ink-soft">
              هنوز نتیجه‌ای ثبت نشده. آزمایش را با <code dir="ltr" className="json inline">uv run escape-room experiment</code> اجرا کنید.
            </p>
          )}
        </div>
      </section>
    </>
  );
}

function Stage({ n, title, text, tone }: { n: number; title: string; text: string; tone: string }) {
  return (
    <li className={`sheet border-t-4 p-4 ${tone}`}>
      <span className="text-[13px] text-ink-soft tabular-nums">{n.toLocaleString("fa-IR")}</span>
      <h3 className="display text-[24px]">{title}</h3>
      <p className="mt-1 text-[14px] text-ink-soft">{text}</p>
    </li>
  );
}
