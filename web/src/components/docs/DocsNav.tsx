"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

type DocPage = { slug: string; title: string; group: string };

export function DocsNav({ pages }: { pages: DocPage[] }) {
  const pathname = usePathname();
  const groups = [...new Set(pages.map((p) => p.group))];
  return (
    <nav aria-label="فهرست مستندات" className="lg:sticky lg:top-4 lg:self-start">
      {groups.map((group) => (
        <div key={group} className="mb-5">
          <p className="mb-1.5 px-2.5 text-[13px] text-ink-soft">{group}</p>
          <ul className="flex flex-col gap-0.5">
            {pages
              .filter((p) => p.group === group)
              .map((p) => {
                const href = p.slug ? `/docs/${p.slug}` : "/docs";
                const active = pathname === href;
                return (
                  <li key={p.slug}>
                    <Link
                      href={href}
                      aria-current={active ? "page" : undefined}
                      className={`block rounded-md px-2.5 py-1.5 leading-snug transition-colors ${active ? "bg-ink text-sheet" : "text-ink-soft hover:bg-sheet hover:text-ink"}`}
                    >
                      {p.title}
                    </Link>
                  </li>
                );
              })}
          </ul>
        </div>
      ))}
    </nav>
  );
}
