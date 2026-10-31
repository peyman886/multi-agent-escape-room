"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { Summary, Turn } from "@/lib/episode";
import { knowledgeAfter } from "@/lib/episode";
import { MansionMap } from "./MansionMap";
import { MapLegend, StatusPanel } from "./StatusPanel";
import { TurnCard } from "./TurnCard";

/** Replay of a stored episode: step through the executed actions and the cycles that chose them. */
export function EpisodeViewer({ turns, summary, budget }: { turns: Turn[]; summary: Summary; budget: number }) {
  const [step, setStep] = useState(turns.length);
  const [playing, setPlaying] = useState(false);
  const [view, setView] = useState<"agent" | "truth">("agent");
  const listRef = useRef<HTMLOListElement>(null);
  const shown = useMemo(() => turns.slice(0, step), [turns, step]);
  const knowledge = useMemo(() => knowledgeAfter(shown), [shown]);

  const running = playing && step < turns.length;

  useEffect(() => {
    if (!running) return;
    const id = setTimeout(() => setStep((s) => s + 1), 900);
    return () => clearTimeout(id);
  }, [running, step]);

  useEffect(() => {
    listRef.current?.querySelector(`[data-step="${step}"]`)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [step]);

  const tokens = Math.round((summary.tokens_total * step) / Math.max(turns.length, 1));
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
      <section className="lg:sticky lg:top-4 lg:self-start">
        <div className="sheet p-3">
          <MansionMap knowledge={knowledge} view={view} className="w-full" />
          <div className="flex flex-wrap items-center gap-3 border-t border-hairline px-1 pt-3">
            <button className="btn" onClick={() => { setStep(0); setPlaying(true); }}>
              پخش از ابتدا
            </button>
            <button className="btn" onClick={() => setPlaying(!running)} disabled={step >= turns.length}>
              {running ? "توقف" : "ادامه"}
            </button>
            <input
              type="range"
              min={0}
              max={turns.length}
              value={step}
              onChange={(e) => { setPlaying(false); setStep(Number(e.target.value)); }}
              aria-label="گام بازپخش"
              className="min-w-[140px] flex-1 accent-[var(--brass)]"
              dir="ltr"
            />
            <span className="tabular-nums text-[13px] text-ink-soft" dir="ltr">
              {step} / {turns.length}
            </span>
            <label className="flex items-center gap-2 text-[13px] text-ink-soft">
              <input type="checkbox" checked={view === "truth"} onChange={(e) => setView(e.target.checked ? "truth" : "agent")} className="accent-[var(--oxblood)]" />
              نمایش اشیای پنهان
            </label>
          </div>
        </div>
        <MapLegend />
        <StatusPanel knowledge={knowledge} tokensUsed={step === turns.length ? summary.tokens_total : tokens} budget={budget} approx={step !== turns.length} />
      </section>

      <ol ref={listRef} className="flex flex-col gap-3">
        {turns.map((t) => (
          <li key={t.step} data-step={t.step} className={t.step > step ? "opacity-35" : undefined}>
            <button className="block w-full text-start" onClick={() => { setPlaying(false); setStep(t.step); }}>
              <TurnCard turn={t} active={t.step === step} />
            </button>
          </li>
        ))}
      </ol>
    </div>
  );
}
