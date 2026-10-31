import type { CycleEntry, Turn } from "@/lib/episode";
import { SOURCE_FA, describeAction } from "@/lib/episode";

/** One executed action and the cycle that chose it: Producer → Validator → Critic → (revision) → (Fallback) → execution. */
export function TurnCard({ turn, active = false }: { turn: Turn; active?: boolean }) {
  return (
    <article className={`sheet p-4 ${active ? "ring-2 ring-brass" : ""}`} aria-current={active ? "step" : undefined}>
      <header className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="display text-[22px]">اقدام {turn.step}</h3>
        <SourceChip source={turn.source} />
      </header>
      <CycleEntries entries={turn.cycle} />
      <Outcome text={turn.action_text} message={turn.message} reward={turn.reward} />
    </article>
  );
}

/** The still-open cycle of a live episode (no action executed yet). */
export function PendingCycle({ entries }: { entries: CycleEntry[] }) {
  if (entries.length === 0) return null;
  return (
    <article className="sheet border-dashed p-4">
      <header className="mb-3 text-[13px] text-ink-soft">در حال تصمیم‌گیری…</header>
      <CycleEntries entries={entries} />
    </article>
  );
}

export function CycleEntries({ entries }: { entries: CycleEntry[] }) {
  return (
    <ol className="flex flex-col gap-2">
      {entries.map((e, i) => (
        <li key={i}>
          <Entry entry={e} />
        </li>
      ))}
    </ol>
  );
}

function Entry({ entry: e }: { entry: CycleEntry }) {
  switch (e.kind) {
    case "proposal":
      return (
        <Row actor="Producer" tone="brass" note={e.attempt > 0 ? "اصلاح" : undefined} tokens={`${e.prompt_tokens} + ${e.completion_tokens}`}>
          <pre className="json">{e.text.trim()}</pre>
        </Row>
      );
    case "validation":
      return (
        <Row actor="Validator" tone="verdigris">
          {e.valid ? (
            <span className="text-verdigris">معتبر</span>
          ) : (
            <span>
              <code className="json rounded bg-oxblood-tint px-1.5 py-0.5 text-oxblood">{e.code}</code>{" "}
              <span dir="ltr" className="text-[13px] text-ink-soft">
                {e.message}
              </span>
            </span>
          )}
        </Row>
      );
    case "critique":
      return (
        <Row actor="Critic" tone="oxblood" tokens={`${e.prompt_tokens} + ${e.completion_tokens}`}>
          <p className={e.approved ? "text-verdigris" : "text-oxblood"}>
            {e.approved ? "تأیید" : "رد"}
            {e.approved_invalid && <span className="ms-2 text-danger">(تأیید اقدام نامعتبر — اجرا نمی‌شود)</span>}
            {e.parse_error && <span className="ms-2 text-danger">(خروجی Critic قابل خواندن نبود)</span>}
          </p>
          <dl dir="ltr" className="mt-1 grid grid-cols-[auto_1fr] gap-x-3 text-left text-[13px] text-ink-soft">
            <dt>reason</dt>
            <dd className="text-ink">{e.reason || "—"}</dd>
            {!e.approved && (
              <>
                <dt>issue</dt>
                <dd className="text-ink">{e.issue || "—"}</dd>
                <dt>suggestion</dt>
                <dd className="text-ink">{e.suggestion || "—"}</dd>
              </>
            )}
          </dl>
        </Row>
      );
    case "fallback":
      return (
        <Row actor="Fallback" tone="silver" note={`تلاش ${e.try}`}>
          <p dir="ltr" className="text-left text-[13px]">
            <span className="text-ink-soft">{e.strategy}:</span> {describeAction(e.candidate)}{" "}
            <span className={e.valid ? "text-verdigris" : "text-oxblood"}>{e.valid ? "✓ valid" : `✗ ${e.code}`}</span>
          </p>
        </Row>
      );
  }
}

const TONES = {
  brass: "border-brass bg-brass-tint/40",
  verdigris: "border-verdigris bg-verdigris-tint/40",
  oxblood: "border-oxblood bg-oxblood-tint/40",
  silver: "border-silver bg-silver-tint/50",
} as const;

function Row({ actor, tone, note, tokens, children }: {
  actor: string;
  tone: keyof typeof TONES;
  note?: string;
  tokens?: string;
  children: React.ReactNode;
}) {
  return (
    <div className={`rounded-md border-s-[3px] px-3 py-2 ${TONES[tone]}`}>
      <div className="mb-1 flex items-center justify-between gap-2 text-[12.5px]">
        <span className="font-bold text-ink">
          {actor}
          {note && <span className="ms-2 rounded bg-sheet px-1.5 py-0.5 font-normal text-ink-soft">{note}</span>}
        </span>
        {tokens && (
          <span dir="ltr" className="tabular-nums text-ink-soft" title="prompt + completion tokens">
            {tokens} tok
          </span>
        )}
      </div>
      {children}
    </div>
  );
}

function Outcome({ text, message, reward }: { text: string; message: string; reward: number }) {
  return (
    <div className="mt-3 flex flex-wrap items-baseline gap-x-3 gap-y-1 border-t border-hairline pt-3">
      <span dir="ltr" className="json rounded bg-ink px-2 py-0.5 text-sheet">
        {text}
      </span>
      <span dir="ltr" className="flex-1 text-left text-[13px] text-ink-soft">
        {message}
      </span>
      {reward !== 0 && <span dir="ltr" className="font-bold text-verdigris tabular-nums">+{reward}</span>}
    </div>
  );
}

export function SourceChip({ source }: { source: Turn["source"] }) {
  const tone = source === "fallback" ? "bg-silver-tint text-silver" : source === "revision" ? "bg-brass-tint text-brass" : "bg-verdigris-tint text-verdigris";
  return <span className={`rounded-full px-2.5 py-0.5 text-[12.5px] font-medium ${tone}`}>{SOURCE_FA[source]}</span>;
}
