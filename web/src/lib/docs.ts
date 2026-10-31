import "server-only";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { REPO_ROOT } from "./results";

const CONTENT = path.join(process.cwd(), "src", "content", "docs");

export type DocPage = { slug: string; title: string; group: string };

/** Reading order of the documentation (Persian, oral-exam oriented). */
export const DOC_PAGES: DocPage[] = [
  { slug: "", title: "نمای کلی و نقشه‌ی کد", group: "شروع" },
  { slug: "setup", title: "راه‌اندازی و زیرساخت", group: "شروع" },
  { slug: "environment", title: "محیط، نقشه و مشاهده‌پذیری", group: "اجزای سیستم" },
  { slug: "validator", title: "قراردادهای JSON و Validator", group: "اجزای سیستم" },
  { slug: "agents", title: "Producer، Critic و پرامپت‌ها", group: "اجزای سیستم" },
  { slug: "graph", title: "گراف LangGraph و چرخه‌ی تعامل", group: "اجزای سیستم" },
  { slug: "fallback", title: "Fallback Policy", group: "اجزای سیستم" },
  { slug: "llm", title: "مدل زبانی، بودجه‌ی توکن و seed", group: "اجزای سیستم" },
  { slug: "experiments", title: "پروتکل آزمایش، لاگ و معیارها", group: "آزمایش" },
  { slug: "results", title: "نتایج و تحلیل خطا", group: "آزمایش" },
  { slug: "oral-exam", title: "آمادگی ارائه‌ی شفاهی", group: "ارائه" },
];

export async function readDoc(slug: string): Promise<string | null> {
  try {
    return await readFile(path.join(CONTENT, `${slug || "index"}.md`), "utf-8");
  } catch {
    return null;
  }
}

/** Lines `from`..`to` (1-based, inclusive) of a repository file; the whole file when omitted. */
export async function readSource(file: string, from?: number, to?: number): Promise<{ code: string; start: number } | null> {
  const resolved = path.resolve(REPO_ROOT, file);
  if (!resolved.startsWith(REPO_ROOT)) return null;
  try {
    const lines = (await readFile(resolved, "utf-8")).replace(/\r\n/g, "\n").split("\n");
    const start = from ?? 1;
    const end = to ?? lines.length;
    return { code: lines.slice(start - 1, end).join("\n").replace(/\n+$/, ""), start };
  } catch {
    return null;
  }
}

/** 1-based line range of a `def`/`class` (top level or method) or a top-level constant in a Python file. */
export async function locateSymbol(file: string, symbol: string): Promise<{ from: number; to: number } | null> {
  const source = await readSource(file);
  if (!source) return null;
  const lines = source.code.split("\n");
  const head = lines.findIndex(
    (l) => new RegExp(`^(\\s*)(async\\s+)?(def|class)\\s+${symbol}\\b`).test(l) || new RegExp(`^${symbol}\\s*[:=]`).test(l),
  );
  if (head < 0) return null;
  let begin = head;
  while (begin > 0 && lines[begin - 1].trimStart().startsWith("@")) begin--;
  const indent = lines[head].match(/^\s*/)![0].length;
  let end = head + 1;
  while (end < lines.length) {
    const line = lines[end];
    if (line.trim() && line.match(/^\s*/)![0].length <= indent && !/^\s*[)\]}]/.test(line)) break;
    end++;
  }
  while (end > head + 1 && !lines[end - 1].trim()) end--;
  return { from: begin + 1, to: end };
}
