import { useEffect, useRef, useState } from "react";
import * as alphaTab from "@coderline/alphatab";
import type { Result, Session } from "../api";

interface Props {
  result: Result;
  jobId: string;
  session: Session;
  onRendered: () => void;
}

type View = "score" | "tab";

function fmtTime(s: number) {
  return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}

export default function ScoreView({ result, jobId, session, onRendered }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const api = useRef<alphaTab.AlphaTabApi | null>(null);
  const [view, setView] = useState<View>("score");
  const [renderError, setRenderError] = useState<string | null>(null);
  const [drawing, setDrawing] = useState(true);
  const [stemUrl, setStemUrl] = useState<string | null>(null);
  const isGuitar = result.instrument === "guitar" && !!result.musicxml_tab;
  const onRenderedRef = useRef(onRendered);
  onRenderedRef.current = onRendered;

  // Create the renderer once per result.
  useEffect(() => {
    if (!host.current) return;
    const narrow = host.current.clientWidth < 640;
    const a = new alphaTab.AlphaTabApi(host.current, {
      core: { engine: "svg", useWorkers: true, enableLazyLoading: true, fontDirectory: "/font/" },
      display: {
        layoutMode: alphaTab.LayoutMode.Page,
        staveProfile: alphaTab.StaveProfile.Score,
        scale: narrow ? 0.72 : 0.95,
        padding: narrow ? [8, 8, 8, 8] : [20, 20, 20, 20],
      },
      notation: { elements: { scoreTitle: false, scoreWordsAndMusic: false, effectTempo: true, guitarTuning: true } },
      player: { enablePlayer: false },
    } as unknown as alphaTab.Settings);
    a.renderStarted.on(() => setDrawing(true));
    a.renderFinished.on(() => {
      setDrawing(false);
      onRenderedRef.current();
    });
    a.error.on((e: Error) => {
      setDrawing(false);
      setRenderError(`The score could not be drawn: ${e.message}`);
      onRenderedRef.current();
    });
    api.current = a;
    return () => {
      a.destroy();
      api.current = null;
    };
  }, [result]);

  // Load the notation for the current view. Standard notation and tablature are two
  // renderings of the same transcription (same notes, same timing) produced by the backend.
  useEffect(() => {
    const a = api.current;
    if (!a) return;
    const xml = view === "tab" && isGuitar ? result.musicxml_tab! : result.musicxml;
    a.settings.display.staveProfile = view === "tab" ? alphaTab.StaveProfile.Tab : alphaTab.StaveProfile.Score;
    a.updateSettings();
    setRenderError(null);
    try {
      a.load(new TextEncoder().encode(xml));
    } catch (e) {
      setRenderError(`The score could not be read: ${(e as Error).message}`);
    }
  }, [view, result, isGuitar]);

  useEffect(() => {
    let url: string | null = null;
    if (result.stem_preview) {
      session.stemUrl(jobId).then((u) => {
        url = u;
        setStemUrl(u);
      });
    }
    return () => {
      if (url) URL.revokeObjectURL(url);
    };
  }, [jobId, result.stem_preview, session]);

  const download = () => {
    const xml = view === "tab" && isGuitar ? result.musicxml_tab! : result.musicxml;
    const blob = new Blob([xml], { type: "application/vnd.recordare.musicxml+xml" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `musifind-${result.instrument}${view === "tab" ? "-tab" : ""}.musicxml`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  return (
    <section aria-labelledby="score-heading" className="w-full">
      {result.preview && result.preview.draft && (
        <p role="status" className="mb-4 rounded-2xl border border-brand-200 bg-brand-50/90 px-4 py-3 text-sm text-brand-900">
          Quick draft{result.preview.full ? "" : ` of the first ${fmtTime(result.preview.until_s)}`}: made with a faster
          separation model, so expect a few more wrong or missing notes. The more accurate score is still being made and
          replaces this one automatically when it is ready.
        </p>
      )}
      {result.preview && !result.preview.draft && (
        <p role="status" className="mb-4 rounded-2xl border border-brand-200 bg-brand-50/90 px-4 py-3 text-sm text-brand-900">
          Early look: the first {fmtTime(result.preview.until_s)} of the song. The rest is still being separated, and
          the full score replaces this one when it is ready. Notes near the end of this excerpt may change.
        </p>
      )}
      {result.is_simulated && (
        <p role="alert" className="mb-4 rounded-2xl border-2 border-amber-400 bg-amber-50 px-4 py-3 text-sm font-semibold text-amber-900">
          Demonstration output: these notes are simulated and are not an analysis of your recording.
        </p>
      )}
      <div className="mb-3 flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 id="score-heading" className="text-xl font-semibold tracking-tight text-brand-900">
            {result.instrument === "guitar" ? "Guitar" : result.instrument === "piano" ? "Piano" : "Drums"} score
          </h2>
          <p className="text-xs text-slate-600">Transcribed from the isolated {result.instrument} track only.</p>
        </div>
        <div className="flex items-center gap-2">
          {isGuitar && (
            <div role="group" aria-label="Notation view" className="inline-flex rounded-xl border border-brand-200 bg-white/80 p-1 backdrop-blur">
              <button type="button" aria-pressed={view === "score"} onClick={() => setView("score")}
                className={`rounded-lg px-3 py-1.5 text-sm font-semibold transition ${view === "score" ? "bg-brand-600 text-white" : "text-brand-800 hover:bg-brand-50"}`}>
                Notation
              </button>
              <button type="button" aria-pressed={view === "tab"} onClick={() => setView("tab")}
                className={`rounded-lg px-3 py-1.5 text-sm font-semibold transition ${view === "tab" ? "bg-brand-600 text-white" : "text-brand-800 hover:bg-brand-50"}`}>
                Tab
              </button>
            </div>
          )}
          <button type="button" onClick={download} className="rounded-xl border border-brand-200 bg-white/80 px-3 py-2 text-sm font-medium text-brand-800 backdrop-blur hover:bg-brand-50">
            Download MusicXML
          </button>
        </div>
      </div>

      <div className="relative rounded-3xl border border-brand-100 bg-white/85 shadow-[0_10px_50px_-20px_rgba(91,33,182,0.4)] backdrop-blur-md">
        {drawing && !renderError && (
          <p className="absolute inset-x-0 top-6 text-center text-sm text-slate-500" aria-live="polite">Drawing the score…</p>
        )}
        {renderError && <p role="alert" className="p-6 text-sm text-red-800">{renderError}</p>}
        <div className="max-h-[75vh] min-h-[240px] overflow-auto overscroll-contain rounded-3xl" tabIndex={0} role="region" aria-label="Score. Scroll to see the whole piece.">
          <div ref={host} />
        </div>
      </div>

      <Details result={result} stemUrl={stemUrl} />
    </section>
  );
}

function pct(v: unknown): string {
  return typeof v === "number" ? `${Math.round(v * 100)}%` : "not reported";
}

function keyName(k: unknown): string | null {
  if (!k) return null;
  if (typeof k === "string") return k;
  if (typeof k === "object" && k && "name" in k) return String((k as { name: unknown }).name);
  return null;
}

function Details({ result, stemUrl }: { result: Result; stemUrl: string | null }) {
  const t = result.transcription;
  const notes = t.notes ?? [];
  const drums = t.drum_events ?? [];
  const lowConf = notes.filter((n) => (n.flags ?? []).includes("low_confidence") || (typeof n.confidence === "number" && n.confidence < 0.5)).length;
  const uncertainDrums = drums.filter((d) => d.uncertain).length;
  const warnings = [...new Set([...(result.isolation.warnings ?? []), ...((t.warnings as string[] | undefined) ?? [])])];
  const guesses = Array.isArray(t.guesses) ? (t.guesses as unknown[]).map((g) => (typeof g === "string" ? g : JSON.stringify(g))) : [];
  const counts = t.removed && typeof t.removed === "object" ? Object.entries(t.removed).filter(([, v]) => typeof v === "number" && v > 0) : [];
  // "flagged_*" entries are notes that were kept but marked (drawn in parentheses), not removed.
  const removed = counts.filter(([k]) => !k.startsWith("flagged_"));
  const flagged = counts.filter(([k]) => k.startsWith("flagged_"));
  const harmony = t.overall_harmony;

  return (
    <div className="mt-5 grid gap-4 md:grid-cols-2">
      <div className="rounded-2xl border border-brand-100 bg-white/80 p-5 text-sm backdrop-blur-md">
        <h3 className="mb-3 font-semibold text-brand-900">What was analyzed</h3>
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-slate-700">
          <dt className="text-slate-500">Source</dt>
          <dd>Isolated {result.instrument} stem{result.isolation.model ? ` (${result.isolation.model})` : ""}</dd>
          <dt className="text-slate-500">Isolation confidence</dt>
          <dd>{pct(result.isolation.confidence)}{result.isolation.status === "low_confidence" ? " (low: some other instruments may have leaked in)" : ""}</dd>
          {t.tempo_bpm ? (<><dt className="text-slate-500">Tempo</dt><dd>{Math.round(Number(t.tempo_bpm))} BPM (estimated)</dd></>) : null}
          {t.time_signature ? (<><dt className="text-slate-500">Time signature</dt><dd>{String(t.time_signature)}</dd></>) : null}
          {keyName(t.key) ? (<><dt className="text-slate-500">Key</dt><dd>{keyName(t.key)}</dd></>) : null}
          {result.instrument !== "drums" ? (
            <><dt className="text-slate-500">Notes</dt><dd>{notes.length}{lowConf ? `, ${lowConf} low-confidence (shown in parentheses)` : ""}</dd></>
          ) : (
            <><dt className="text-slate-500">Drum hits</dt><dd>{drums.length}{uncertainDrums ? `, ${uncertainDrums} with uncertain drum type` : ""}</dd></>
          )}
          {result.instrument === "guitar" ? (<><dt className="text-slate-500">Tuning</dt><dd>{describe(t.tuning) ?? "Standard (E A D G B E), assumed"}; {describe(t.capo) ?? "no capo, assumed"}</dd></>) : null}
          {removed.length > 0 ? (
            <><dt className="text-slate-500">Filtered out</dt><dd>{removed.map(([k, v]) => `${v} ${k.replace(/_/g, " ")}`).join(", ")}</dd></>
          ) : null}
          {flagged.length > 0 ? (
            <><dt className="text-slate-500">Kept but flagged</dt><dd>{flagged.map(([k, v]) => `${v} ${k.replace(/^flagged_/, "").replace(/_/g, " ")}`).join(", ")} (shown in parentheses)</dd></>
          ) : null}
        </dl>
        {stemUrl && (
          <div className="mt-4">
            <p className="mb-1 text-xs text-slate-500">Listen to the isolated {result.instrument} (preview):</p>
            <audio controls src={stemUrl} className="w-full" aria-label={`Isolated ${result.instrument} audio`} />
          </div>
        )}
      </div>
      <div className="space-y-4">
        {warnings.length > 0 && (
          <div className="rounded-2xl border border-amber-200 bg-amber-50/90 p-5 text-sm text-amber-900">
            <h3 className="mb-2 font-semibold">Limitations for this result</h3>
            <ul className="list-disc space-y-1 pl-5">{warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
          </div>
        )}
        {guesses.length > 0 && (
          <div className="rounded-2xl border border-brand-100 bg-white/80 p-5 text-sm text-slate-700 backdrop-blur-md">
            <h3 className="mb-2 font-semibold text-brand-900">Assumptions made</h3>
            <ul className="list-disc space-y-1 pl-5">{guesses.map((g, i) => <li key={i}>{g}</li>)}</ul>
          </div>
        )}
        {harmony ? (
          <div className="rounded-2xl border border-slate-200 bg-white/80 p-5 text-sm backdrop-blur-md">
            <h3 className="font-semibold text-brand-900">Overall chord progression</h3>
            <p className="mb-3 text-xs text-slate-500">Estimated from the full mix (all instruments). It is context only and is not part of the {result.instrument} score.</p>
            <Harmony value={harmony} />
          </div>
        ) : null}
      </div>
    </div>
  );
}

function describe(v: unknown): string | null {
  if (v === null || v === undefined) return null;
  if (typeof v === "string") return v;
  if (typeof v === "number") return v === 0 ? "no capo" : `capo ${v}`;
  if (typeof v === "object") {
    const o = v as Record<string, unknown>;
    if (typeof o.name === "string") return o.name + (o.assumed ? ", assumed" : "");
    if (typeof o.fret === "number") return (o.fret === 0 ? "no capo" : `capo ${o.fret}`) + (o.assumed ? ", assumed" : "");
  }
  return null;
}

function Harmony({ value }: { value: unknown }) {
  const list = Array.isArray(value)
    ? value
    : value && typeof value === "object" && Array.isArray((value as { chords?: unknown }).chords)
      ? (value as { chords: unknown[] }).chords
      : null;
  if (!list) return <p className="text-slate-600">{String(value)}</p>;
  return (
    <ol className="flex flex-wrap gap-1.5">
      {list.slice(0, 200).map((c, i) => {
        const o = c as Record<string, unknown>;
        const label = String(o.chord ?? o.label ?? o.name ?? c);
        const start = typeof o.start === "number" ? `${o.start.toFixed(1)}s` : "";
        return (
          <li key={i} className="rounded-lg bg-slate-100 px-2 py-1 font-mono text-xs text-slate-700" title={start}>
            {label}
          </li>
        );
      })}
    </ol>
  );
}
