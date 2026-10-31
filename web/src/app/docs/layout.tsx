import { DocsNav } from "@/components/docs/DocsNav";
import { DOC_PAGES } from "@/lib/docs";

export default function DocsLayout({ children }: LayoutProps<"/docs">) {
  return (
    <div className="grid grid-cols-1 gap-8 pt-2 lg:grid-cols-[240px_minmax(0,1fr)]">
      <DocsNav pages={DOC_PAGES} />
      <div className="min-w-0">{children}</div>
    </div>
  );
}
