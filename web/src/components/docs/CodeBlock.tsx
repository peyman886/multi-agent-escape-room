import { codeToHtml } from "shiki";
import { locateSymbol, readSource } from "@/lib/docs";

const REPO = "https://github.com/peyman886/multi-agent-escape-room/blob/main";

async function highlight(code: string, lang: string) {
  try {
    return await codeToHtml(code, { lang, theme: "github-light" });
  } catch {
    return await codeToHtml(code, { lang: "text", theme: "github-light" });
  }
}

export async function CodeBlock({ code, lang, start, file }: { code: string; lang: string; start?: number; file?: string }) {
  const html = await highlight(code, lang);
  return (
    <figure dir="ltr" className="my-5 overflow-hidden rounded-[8px] border border-line">
      {file && (
        <figcaption className="flex items-center justify-between gap-3 border-b border-line bg-paper px-4 py-2 text-[12.5px]">
          <span className="font-mono">{file}</span>
          {start !== undefined && (
            <a className="text-ink-soft hover:text-ink" href={`${REPO}/${file}#L${start}`} target="_blank" rel="noreferrer">
              line {start}
            </a>
          )}
        </figcaption>
      )}
      <div
        className="shiki-wrap overflow-x-auto text-[13px] leading-[1.65] [&_pre]:px-4 [&_pre]:py-3"
        style={start !== undefined ? ({ "--start": start - 1 } as React.CSSProperties) : undefined}
        data-numbered={start !== undefined ? "" : undefined}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    </figure>
  );
}

/** `file#symbol` or `file:from-to` -> the real code from the repository, read at render time. */
export async function SourceBlock({ spec }: { spec: string }) {
  const [file, selector] = spec.includes("#") ? spec.split("#") : spec.split(":");
  let from: number | undefined;
  let to: number | undefined;
  if (spec.includes("#")) {
    const located = await locateSymbol(file, selector);
    if (located) ({ from, to } = located);
  } else if (selector) {
    [from, to] = selector.split("-").map(Number);
  }
  const source = await readSource(file, from, to);
  if (!source) return <p className="text-danger">Source not found: {spec}</p>;
  const lang = file.endsWith(".py") ? "python" : file.endsWith(".tsx") || file.endsWith(".ts") ? "tsx" : file.endsWith(".json") ? "json" : file.endsWith(".yml") || file.endsWith(".yaml") ? "yaml" : "text";
  return <CodeBlock code={source.code} lang={lang} start={source.start} file={file} />;
}
