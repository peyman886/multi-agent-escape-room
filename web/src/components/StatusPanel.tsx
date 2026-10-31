import type { Knowledge } from "@/lib/episode";
import { roomFa } from "@/lib/world";

/** Inventory, inspected rooms and the token meter of an episode at the current step. */
export function StatusPanel({ knowledge, tokensUsed, budget, approx = false }: {
  knowledge: Knowledge;
  tokensUsed: number;
  budget: number;
  approx?: boolean;
}) {
  const share = Math.min(1, tokensUsed / budget);
  return (
    <dl className="mt-3 grid grid-cols-2 gap-3 text-[13.5px] sm:grid-cols-3">
      <div className="sheet px-3 py-2">
        <dt className="text-ink-soft">مکان فعلی</dt>
        <dd className="display text-[20px]">{roomFa(knowledge.location)}</dd>
      </div>
      <div className="sheet px-3 py-2">
        <dt className="text-ink-soft">کوله (inventory)</dt>
        <dd dir="ltr" className="json pt-1 text-right">{knowledge.inventory.join(", ") || "—"}</dd>
      </div>
      <div className="sheet col-span-2 px-3 py-2 sm:col-span-1">
        <dt className="text-ink-soft">اتاق‌های inspect‌شده</dt>
        <dd>{knowledge.inspected.map(roomFa).join("، ") || "—"}</dd>
      </div>
      <div className="sheet col-span-2 px-3 py-2 sm:col-span-3">
        <dt className="flex justify-between text-ink-soft">
          <span>بودجه توکن اپیزود</span>
          <span dir="ltr" className="tabular-nums">
            {approx ? "≈ " : ""}
            {tokensUsed.toLocaleString("en-US")} / {budget.toLocaleString("en-US")}
          </span>
        </dt>
        <dd className="mt-2 h-2 overflow-hidden rounded-full bg-hairline" dir="ltr">
          <div className="h-full rounded-full bg-brass transition-[width] duration-500" style={{ width: `${share * 100}%` }} />
        </dd>
      </div>
    </dl>
  );
}

export function MapLegend() {
  return (
    <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-[12.5px] text-ink-soft">
      <li className="flex items-center gap-1.5">
        <span className="inline-block size-3 rounded-sm border border-[#a9b0a7] bg-fog" /> اتاق دیده‌نشده (پنهان از عامل‌ها)
      </li>
      <li className="flex items-center gap-1.5">
        <span className="inline-block h-0 w-5 border-t-[3px] border-dashed border-oxblood" /> در قفل
      </li>
      <li className="flex items-center gap-1.5">
        <span className="inline-block h-0 w-5 border-t-[3px] border-verdigris" /> در بازشده
      </li>
      <li className="flex items-center gap-1.5">
        <span className="inline-block size-3 rounded-full border-2 border-ink bg-brass" /> عامل
      </li>
    </ul>
  );
}
