"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { LiveEvent, Summary } from "@/lib/episode";
import { END_REASON_FA, knowledgeAfter, turnsFromEvents } from "@/lib/episode";
import { MansionMap } from "./MansionMap";
import { MapLegend, StatusPanel } from "./StatusPanel";
import { PendingCycle, TurnCard } from "./TurnCard";

type Provider = { name: string; model: string; kind: string; ready: boolean; note: string; default: boolean };
type Phase = "idle" | "running" | "done" | "error";

const DEFAULT_BUDGET = 60_000; // until the episode_start event reports the configured budget
// The browser talks to the Python API directly: a proxy in between would buffer the event stream.
const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

/** Runs an episode on the Python API and draws every event of the cycle as it arrives (Server-Sent Events). */
export function LivePlay() {
  const [providers, setProviders] = useState<Provider[] | null>(null);
  const [provider, setProvider] = useState("");
  const [system, setSystem] = useState<"two_agent" | "baseline">("two_agent");
  const [seed, setSeed] = useState(11);
  const [events, setEvents] = useState<LiveEvent[]>([]);
  const [phase, setPhase] = useState<Phase>("idle");
  const [status, setStatus] = useState("");
  const source = useRef<EventSource | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetch(`${API}/api/providers`)
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then((list: Provider[]) => {
        setProviders(list);
        setProvider((list.find((p) => p.default && p.ready) ?? list.find((p) => p.ready) ?? list[0])?.name ?? "");
      })
      .catch(() => setProviders([]));
    return () => source.current?.close();
  }, []);

  const { turns, pending } = useMemo(() => turnsFromEvents(events), [events]);
  const knowledge = useMemo(() => knowledgeAfter(turns), [turns]);
  const summary = events.find((e) => e.kind === "episode_end")?.summary as Summary | undefined;
  const tokensUsed = [...events].reverse().find((e) => typeof e.tokens_used === "number")?.tokens_used ?? 0;
  const budget = Number(events.find((e) => e.kind === "episode_start")?.token_budget ?? DEFAULT_BUDGET);

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [events.length]);

  function start() {
    source.current?.close();
    setEvents([]);
    setStatus("");
    setPhase("running");
    const es = new EventSource(`${API}/api/episodes/live?system=${system}&provider=${encodeURIComponent(provider)}&seed=${seed}`);
    source.current = es;
    es.onmessage = (msg) => {
      const event = JSON.parse(msg.data) as LiveEvent;
      if (event.kind === "status") setStatus(String(event.message));
      else if (event.kind === "error") {
        setStatus(String(event.message));
        setPhase("error");
        es.close();
      } else {
        setStatus("");
        setEvents((list) => [...list, event]);
        if (event.kind === "episode_end") {
          setPhase("done");
          es.close();
        }
      }
    };
    // EventSource reconnects by itself (which would start a new episode): close on any interruption.
    es.onerror = () => {
      es.close();
      setPhase((p) => (p === "running" ? "error" : p));
      setStatus((s) => s || "ارتباط با API قطع شد. اگر اپیزود دیگری در حال اجراست، صبر کنید و دوباره اجرا کنید.");
    };
  }

  function stop() {
    source.current?.close();
    setPhase("done");
  }

  const apiDown = providers !== null && providers.length === 0;
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
      <section className="lg:sticky lg:top-4 lg:self-start">
        <form
          className="sheet mb-3 flex flex-wrap items-end gap-4 p-4"
          onSubmit={(e) => { e.preventDefault(); start(); }}
        >
          <Field label="سیستم">
            <select value={system} onChange={(e) => setSystem(e.target.value as typeof system)} className="input">
              <option value="two_agent">دوعاملی: Producer + Critic</option>
              <option value="baseline">Baseline: فقط Producer</option>
            </select>
          </Field>
          <Field label="مدل">
            <select value={provider} onChange={(e) => setProvider(e.target.value)} className="input" disabled={!providers?.length}>
              {providers?.map((p) => (
                <option key={p.name} value={p.name} disabled={!p.ready}>
                  {p.model} ({p.kind === "openai" ? "API" : "لوکال GPU"}){p.ready ? "" : " — در دسترس نیست"}
                </option>
              ))}
            </select>
          </Field>
          <Field label="seed">
            <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} className="input w-24" dir="ltr" />
          </Field>
          {phase === "running" ? (
            <button type="button" className="btn" onClick={stop}>توقف</button>
          ) : (
            <button type="submit" className="btn btn-primary" disabled={!provider}>اجرای اپیزود</button>
          )}
        </form>

        {apiDown && (
          <p className="mb-3 rounded-md bg-oxblood-tint px-4 py-3 text-[14px] text-oxblood">
            API پایتون در دسترس نیست. آن را با <code dir="ltr" className="json inline">uv run escape-room serve</code> یا{" "}
            <code dir="ltr" className="json inline">docker compose up</code> اجرا کنید.
          </p>
        )}
        {status && <p className={`mb-3 text-[14px] ${phase === "error" ? "text-danger" : "text-ink-soft"}`}>{status}</p>}

        <div className="sheet p-3">
          <MansionMap knowledge={knowledge} className="w-full" />
        </div>
        <MapLegend />
        <StatusPanel knowledge={knowledge} tokensUsed={tokensUsed} budget={budget} />
        {summary && (
          <p className="mt-3 rounded-md bg-ink px-4 py-3 text-sheet">
            پایان اپیزود: {END_REASON_FA[summary.end_reason] ?? summary.end_reason}. امتیاز{" "}
            <b dir="ltr" className="tabular-nums">{summary.reward}</b> با{" "}
            <b className="tabular-nums">{summary.actions_executed}</b> اقدام و{" "}
            <b className="tabular-nums">{summary.llm_calls}</b> فراخوانی مدل.
          </p>
        )}
      </section>

      <section aria-live="polite" className="flex flex-col gap-3">
        {turns.length === 0 && pending.length === 0 && (
          <p className="sheet p-6 text-ink-soft">
            {phase === "running" ? "در انتظار اولین پیشنهاد Producer…" : "سیستم، مدل و seed را انتخاب کنید و اپیزود را اجرا کنید. هر پیام Producer، گزارش Validator و نقد Critic همین‌جا ظاهر می‌شود."}
          </p>
        )}
        {turns.map((t) => (
          <TurnCard key={t.step} turn={t} active={t.step === turns.length && phase !== "running"} />
        ))}
        <PendingCycle entries={pending} />
        <div ref={bottom} />
      </section>
    </div>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="flex flex-col gap-1 text-[13px] text-ink-soft">
      {label}
      {children}
    </label>
  );
}
