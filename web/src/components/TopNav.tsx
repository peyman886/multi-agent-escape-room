"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "نمای کلی" },
  { href: "/play", label: "اجرای زنده" },
  { href: "/episodes", label: "بازپخش اپیزودها" },
  { href: "/results", label: "نتایج آزمایش" },
  { href: "/docs", label: "مستندات کد" },
];

export function TopNav() {
  const pathname = usePathname();
  return (
    <header className="mx-auto flex w-full max-w-[1280px] flex-wrap items-center justify-between gap-x-8 gap-y-2 px-4 py-5 md:px-8">
      <Link href="/" className="flex items-center gap-3">
        <KeyMark />
        <span className="display text-[26px]">عمارت معمایی</span>
      </Link>
      <nav aria-label="بخش‌ها" className="-mx-2 flex flex-wrap gap-1 text-[14px]">
        {LINKS.map((l) => {
          const active = l.href === "/" ? pathname === "/" : pathname.startsWith(l.href);
          return (
            <Link
              key={l.href}
              href={l.href}
              aria-current={active ? "page" : undefined}
              className={`rounded-md px-3 py-1.5 transition-colors ${active ? "bg-ink text-sheet" : "text-ink-soft hover:bg-sheet hover:text-ink"}`}
            >
              {l.label}
            </Link>
          );
        })}
      </nav>
    </header>
  );
}

/** Two keys crossed: brass for the Producer, silver for the Fallback. */
function KeyMark() {
  return (
    <svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
      <g fill="none" strokeWidth="2.4" strokeLinecap="round">
        <g stroke="var(--brass)">
          <circle cx="10" cy="10" r="5" />
          <path d="M14 14 L28 28 M24 24 L27 21 M21 21 L23.5 18.5" />
        </g>
        <g stroke="var(--silver)">
          <circle cx="24" cy="10" r="5" />
          <path d="M20 14 L6 28 M10 24 L7 21" />
        </g>
      </g>
    </svg>
  );
}
