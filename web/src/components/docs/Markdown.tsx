import Link from "next/link";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { CodeBlock, SourceBlock } from "./CodeBlock";

/**
 * Renders a Persian documentation page. A code fence can embed real repository code, so the docs never drift:
 *   ```source src/escape_room/graph.py#route_decision```  -> that function
 *   ```source src/escape_room/world.py:90-99```           -> those lines
 */
export function Markdown({ content }: { content: string }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        pre: ({ children }) => <>{children}</>,
        code: ({ node, className, children }) => {
          const text = String(children ?? "");
          const lang = /language-([\w-]+)/.exec(className ?? "")?.[1];
          const meta = (node?.data as { meta?: string } | undefined)?.meta;
          if (lang === "source") return <SourceBlock spec={(meta ?? text).trim()} />;
          if (!lang && !text.includes("\n")) {
            return (
              <code dir="ltr" className="rounded-[4px] bg-hairline px-1.5 py-0.5 font-mono text-[13px]" style={{ unicodeBidi: "isolate" }}>
                {children}
              </code>
            );
          }
          return <CodeBlock code={text.replace(/\n$/, "")} lang={lang ?? "text"} />;
        },
        a: ({ href = "", children }) =>
          href.startsWith("/") ? (
            <Link href={href} className="text-brass underline underline-offset-4">{children}</Link>
          ) : (
            <a href={href} target="_blank" rel="noreferrer" className="text-brass underline underline-offset-4">{children}</a>
          ),
        table: ({ children }) => (
          <div className="sheet my-5 overflow-x-auto">
            <table className="data-table">{children}</table>
          </div>
        ),
        // A cell that starts with a figure (e.g. "120 ± 8.4") is laid out left-to-right so bidi never reorders it.
        td: ({ children }) => {
          const numeric = typeof children === "string" && /^[\s\d+\-−–.±%(]/.test(children);
          return numeric ? <td className="num">{children}</td> : <td>{children}</td>;
        },
      }}
    >
      {content}
    </ReactMarkdown>
  );
}
