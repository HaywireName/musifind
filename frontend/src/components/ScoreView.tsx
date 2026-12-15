import { useCallback, useEffect, useRef, useState } from "react";
import * as alphaTab from "@coderline/alphatab";
import type { Result, Session } from "../api";

interface Props {
  result: Result;
  jobId: string;
  session: Session;
  onRendered: () => void;
  /** Set while the score is still being made: which measures are transcribed so far. */
  streaming?: { total: number; ready: number[] } | null;
  /** Called (debounced) with the first measure (1-based) visible in the score viewport. */
  onFocusMeasure?: (measure: number) => void;
}

type View = "score" | "tab";
type Rect = { x: number; y: number; w: number; h: number };
type Want = { xml: string; tab: boolean; immediate: boolean; pending: Set<number> | null };

/** At most one re-render of a streaming score per this many ms (the newest partial always wins). */
const RERENDER_MS = 1500;
const FOCUS_DEBOUNCE_MS = 400;

function fmtTime(s: number) {
  return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}

function makeApi(el: HTMLElement): alphaTab.AlphaTabApi {
  const width = el.clientWidth;
  const narrow = width < 640;
  return new alphaTab.AlphaTabApi(el, {
    // Lazy loading is off so that "render finished" means every part is in the DOM: the new
    // render is drawn in a hidden buffer and only swapped in when it is complete.
    core: { engine: "svg", useWorkers: true, enableLazyLoading: false, fontDirectory: "/font/" },
    display: {
      layoutMode: alphaTab.LayoutMode.Page,
      staveProfile: alphaTab.StaveProfile.Score,
      scale: narrow ? 0.72 : 0.95,
      // A fixed number of bars per line: transcribed measures are wider than the empty
      // pending ones, so an automatic layout would reflow lines (and jump) as the score fills.
      barsPerRow: narrow ? 2 : width < 960 ? 3 : 4,
      padding: narrow ? [8, 8, 8, 8] : [20, 20, 20, 20],
    },
    notation: { elements: { scoreTitle: false, scoreWordsAndMusic: false, effectTempo: true, guitarTuning: true } },
    player: { enablePlayer: false },
  } as unknown as alphaTab.Settings);
}

/** Top of the first bar at or below the scroll position, as [bar index, offset from scrollTop]. */
function anchorOf(a: alphaTab.AlphaTabApi | null | undefined, scrollTop: number): [number, number] | null {
  for (const sys of a?.boundsLookup?.staffSystems ?? [])
    for (const bar of sys.bars) if (bar.realBounds.y + bar.realBounds.h > scrollTop) return [bar.index, bar.realBounds.y - scrollTop];
  return null;
}

function barTop(a: alphaTab.AlphaTabApi, index: number): number | null {
  for (const sys of a.boundsLookup?.staffSystems ?? []) for (const bar of sys.bars) if (bar.index === index) return bar.realBounds.y;
  return null;
}

// Two alphaTab instances are used as a front and a back buffer: a new version of the score is
// rendered in the hidden one and swapped in when done, so the score never blanks or jumps.
const SHOWN: Partial<CSSStyleDeclaration> = { position: "relative", opacity: "1", pointerEvents: "", zIndex: "1" };
const HIDDEN: Partial<CSSStyleDeclaration> = { position: "absolute", opacity: "0", pointerEvents: "none", zIndex: "0" };

export default function ScoreView({ result, jobId, session, onRendered, streaming, onFocusMeasure }: Props) {
  const scroller = useRef<HTMLDivElement>(null);
  const hostA = useRef<HTMLDivElement>(null);
  const hostB = useRef<HTMLDivElement>(null);
  const apis = useRef<(alphaTab.AlphaTabApi | null)[]>([null, null]);
  const active = useRef(-1); // buffer on screen, -1 = nothing drawn yet
  const loading = useRef<{ idx: number; key: string; pending: Set<number> | null } | null>(null);
  const shownKey = useRef<string | null>(null);
  const shownPending = useRef<Set<number> | null>(null);
  const want = useRef<Want | null>(null);
  const lastLoadAt = useRef(0);
  const lastTab = useRef(false);
  const timer = useRef<number | undefined>(undefined);
  const [view, setView] = useState<View>("score");
  const [renderError, setRenderError] = useState<string | null>(null);
  const [hasScore, setHasScore] = useState(false);
  const [dims, setDims] = useState<Rect[]>([]);
  const [stemUrl, setStemUrl] = useState<string | null>(null);
  const isGuitar = result.instrument === "guitar" && !!result.musicxml_tab;
  const onRenderedRef = useRef(onRendered);
  onRenderedRef.current = onRendered;
  const onFocusRef = useRef(onFocusMeasure);
  onFocusRef.current = onFocusMeasure;
  const lastFocus = useRef<number | null>(null);
  const focusTimer = useRef<number | undefined>(undefined);

  // First measure whose system is visible in both the score's scroll box and the window.
  const firstVisibleMeasure = useCallback((): number | null => {
    const i = active.current;
    const a = i >= 0 ? apis.current[i] : null;
    const host = i === 0 ? hostA.current : hostB.current;
    const box = scroller.current;
    const lookup = a?.boundsLookup;
    if (!a || !host || !box || !lookup) return null;
    const hostTop = host.getBoundingClientRect().top;
    const boxRect = box.getBoundingClientRect();
    const top = Math.max(boxRect.top, 0);
    const bottom = Math.min(boxRect.bottom, window.innerHeight);
    if (bottom <= top) return null;
    for (const sys of lookup.staffSystems) {
      for (const bar of sys.bars) {
        const b = bar.realBounds;
        const y0 = hostTop + b.y;
        const y1 = y0 + b.h;
        // Count a bar as visible once at least a third of it is on screen.
        if (y1 - Math.max(y0, top) >= b.h / 3 && y0 < bottom) return bar.index + 1;
      }
    }
    return null;
  }, []);

  const reportFocus = useCallback(() => {
    if (!onFocusRef.current) return;
    window.clearTimeout(focusTimer.current);
    focusTimer.current = window.setTimeout(() => {
      const m = firstVisibleMeasure();
      if (m !== null && m !== lastFocus.current && onFocusRef.current) {
        lastFocus.current = m;
        onFocusRef.current(m);
      }
    }, FOCUS_DEBOUNCE_MS);
  }, [firstVisibleMeasure]);

  const updateDims = useCallback(() => {
    const i = active.current;
    const lookup = i >= 0 ? apis.current[i]?.boundsLookup : null;
    const pending = shownPending.current;
    if (!lookup || !pending || pending.size === 0) return setDims([]);
    const out: Rect[] = [];
    for (const sys of lookup.staffSystems)
      for (const bar of sys.bars)
        if (pending.has(bar.index + 1)) out.push({ x: bar.realBounds.x, y: bar.realBounds.y, w: bar.realBounds.w, h: bar.realBounds.h });
    setDims(out);
  }, []);

  // Start the newest wanted render in the back buffer, respecting the re-render throttle.
  const pump = useCallback(() => {
    window.clearTimeout(timer.current);
    const w = want.current;
    if (!w || loading.current) return;
    const key = `${w.tab ? "tab" : "score"}:${w.xml}`;
    if (key === shownKey.current) {
      want.current = null;
      shownPending.current = w.pending;
      updateDims();
      return;
    }
    const wait = w.immediate ? 0 : RERENDER_MS - (performance.now() - lastLoadAt.current);
    if (wait > 0) {
      timer.current = window.setTimeout(pump, wait);
      return;
    }
    const idx = active.current === 0 ? 1 : 0;
    const a = apis.current[idx];
    if (!a) return;
    want.current = null;
    lastLoadAt.current = performance.now();
    loading.current = { idx, key, pending: w.pending };
    const profile = w.tab ? alphaTab.StaveProfile.Tab : alphaTab.StaveProfile.Score;
    if (a.settings.display.staveProfile !== profile) {
      a.settings.display.staveProfile = profile;
      a.updateSettings();
    }
    try {
      a.load(new TextEncoder().encode(w.xml));
    } catch (e) {
      loading.current = null;
      setRenderError(`The score could not be read: ${(e as Error).message}`);
      onRenderedRef.current();
    }
  }, [updateDims]);

  // Create both renderers once; they live as long as this view (partials and the final score).
  useEffect(() => {
    const hosts = [hostA.current, hostB.current];
    if (!hosts[0] || !hosts[1]) return;
    const created = hosts.map((el, idx) => {
      Object.assign(el!.style, HIDDEN, { top: "0", left: "0", right: "0" });
      const a = makeApi(el!);
      a.postRenderFinished.on(() => {
        const l = loading.current;
        if (l?.idx !== idx) {
          if (active.current === idx) updateDims(); // a resize re-layout of the visible score
          return;
        }
        const box = scroller.current;
        const keepTop = box?.scrollTop ?? 0;
        const prev = active.current;
        // Keep the bar at the top of the view where it is, even if lines above grew.
        const anchor = keepTop > 0 && prev >= 0 ? anchorOf(apis.current[prev], keepTop) : null;
        const newTop = anchor ? barTop(a, anchor[0]) : null;
        Object.assign(el!.style, SHOWN);
        el!.removeAttribute("aria-hidden");
        if (prev >= 0 && prev !== idx) {
          const old = hosts[prev]!;
          Object.assign(old.style, HIDDEN);
          old.setAttribute("aria-hidden", "true");
        }
        if (box) box.scrollTop = newTop !== null && anchor ? Math.max(0, newTop - anchor[1]) : keepTop;
        active.current = idx;
        shownKey.current = l.key;
        shownPending.current = l.pending;
        loading.current = null;
        setRenderError(null);
        setHasScore(true);
        updateDims();
        onRenderedRef.current();
        reportFocus();
        pump();
      });
      a.error.on((e: Error) => {
        if (loading.current?.idx !== idx) return;
        loading.current = null;
        setRenderError(`The score could not be drawn: ${e.message}`);
        onRenderedRef.current();
        pump();
      });
      return a;
    });
    apis.current = created;
    pump();
    return () => {
      window.clearTimeout(timer.current);
      window.clearTimeout(focusTimer.current);
      created.forEach((a) => a.destroy());
      apis.current = [null, null];
      active.current = -1;
      loading.current = null;
      shownKey.current = null;
      hosts.forEach((el) => el && (el.innerHTML = ""));
    };
  }, [pump, updateDims, reportFocus]);

  // Ask for the notation of the current view. Standard notation and tablature are two
  // renderings of the same transcription produced by the backend. A streaming update waits
  // for the throttle; the final score and a view switch are drawn right away.
  useEffect(() => {
    const tab = view === "tab" && isGuitar;
    want.current = {
      xml: tab ? result.musicxml_tab! : result.musicxml,
      tab,
      immediate: !streaming || tab !== lastTab.current,
      pending: streaming ? new Set(Array.from({ length: streaming.total }, (_, i) => i + 1).filter((m) => !streaming.ready.includes(m))) : null,
    };
    lastTab.current = tab;
    pump();
  }, [view, result, isGuitar, streaming, pump]);

  // Report what the user is looking at while the score is still being made.
  useEffect(() => {
    if (!onFocusMeasure) return;
    const box = scroller.current;
    box?.addEventListener("scroll", reportFocus, { passive: true });
    window.addEventListener("scroll", reportFocus, { passive: true });
    window.addEventListener("resize", reportFocus);
    reportFocus();
    return () => {
      box?.removeEventListener("scroll", reportFocus);
      window.removeEventListener("scroll", reportFocus);
      window.removeEventListener("resize", reportFocus);
      window.clearTimeout(focusTimer.current);
    };
  }, [onFocusMeasure, reportFocus]);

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
    a.download = `musifind-${result.instrument}${view === "tab" ? "-tab" : ""}${streaming ? "-partial" : ""}.musicxml`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  return (
    <section aria-labelledby="score-heading" className="w-full">
      {result.preview && !streaming && (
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
          <p className="text-xs text-slate-600">
            Transcribed from the isolated {result.instrument} track only.
            {streaming ? " Faded measures are not transcribed yet." : ""}
          </p>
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
        {!hasScore && !renderError && (
          <p className="absolute inset-x-0 top-6 text-center text-sm text-slate-500" aria-live="polite">Drawing the score…</p>
        )}
        {renderError && <p role="alert" className="p-6 text-sm text-red-800">{renderError}</p>}
        <div ref={scroller} className="max-h-[75vh] min-h-[240px] overflow-auto overscroll-contain rounded-3xl" tabIndex={0} role="region" aria-label="Score. Scroll to see the whole piece.">
          <div className="relative">
            <div ref={hostA} data-score-buffer="a" />
            <div ref={hostB} data-score-buffer="b" />
            {dims.map((r, i) => (
              <div key={i} aria-hidden="true" className="pointer-events-none absolute z-[2] rounded-sm bg-white/60"
                style={{ left: r.x, top: r.y, width: r.w, height: r.h }} />
            ))}
          </div>
        </div>
      </div>

      {!streaming && <Details result={result} stemUrl={stemUrl} />}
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
