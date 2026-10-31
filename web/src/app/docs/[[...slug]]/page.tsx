import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Markdown } from "@/components/docs/Markdown";
import { DOC_PAGES, readDoc } from "@/lib/docs";

export function generateStaticParams() {
  return DOC_PAGES.map((p) => ({ slug: p.slug ? [p.slug] : [] }));
}

export async function generateMetadata({ params }: PageProps<"/docs/[[...slug]]">): Promise<Metadata> {
  const slug = (await params).slug?.join("/") ?? "";
  return { title: DOC_PAGES.find((p) => p.slug === slug)?.title ?? "مستندات" };
}

export default async function DocPage({ params }: PageProps<"/docs/[[...slug]]">) {
  const slug = (await params).slug?.join("/") ?? "";
  const index = DOC_PAGES.findIndex((p) => p.slug === slug);
  const content = index >= 0 ? await readDoc(slug) : null;
  if (content === null) notFound();
  const prev = DOC_PAGES[index - 1];
  const next = DOC_PAGES[index + 1];

  return (
    <article className="docs max-w-[860px] pb-10">
      <Markdown content={content} />
      <nav className="mt-12 flex justify-between gap-4 border-t border-line pt-5" aria-label="صفحه‌ی قبل و بعد">
        {prev ? (
          <Link href={prev.slug ? `/docs/${prev.slug}` : "/docs"} className="flex flex-col">
            <span className="text-[13px] text-ink-soft">قبلی</span>
            <span className="font-medium">{prev.title}</span>
          </Link>
        ) : (
          <span />
        )}
        {next && (
          <Link href={`/docs/${next.slug}`} className="flex flex-col text-left">
            <span className="text-[13px] text-ink-soft">بعدی</span>
            <span className="font-medium">{next.title}</span>
          </Link>
        )}
      </nav>
    </article>
  );
}
