import type { Metadata } from "next";
import { LivePlay } from "@/components/LivePlay";

export const metadata: Metadata = { title: "اجرای زنده" };

export default function PlayPage() {
  return (
    <>
      <header className="pt-2 pb-6">
        <h1 className="display text-[40px]">اجرای زنده</h1>
        <p className="mt-1 max-w-[70ch] text-ink-soft">
          اپیزود روی API پایتون اجرا می‌شود و هر رویداد گراف (پیشنهاد، اعتبارسنجی، نقد، Fallback و اجرا) همان لحظه این‌جا می‌آید.
          با seed یکسان، هر دو سیستم در هر فراخوانی متناظر عدد تصادفی یکسان می‌گیرند.
        </p>
      </header>
      <LivePlay />
    </>
  );
}
