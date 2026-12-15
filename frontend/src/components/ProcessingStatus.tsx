import { useEffect, useRef, useState } from "react";
import type { Job, JobState } from "../api";
import { CheckIcon } from "../icons";

const STAGES: { state: JobState; label: string; hint: string }[] = [
  { state: "separating", label: "Separating instrument", hint: "Isolating the selected instrument from the mix" },
  { state: "transcribing", label: "Transcribing musical information", hint: "Detecting notes, timing and durations in the isolated audio" },
  { state: "rendering", label: "Generating notation", hint: "Building the score" },
  { state: "completed", label: "Finalizing score", hint: "Drawing the score" },
];
const ORDER: JobState[] = ["queued", "separating", "transcribing", "rendering", "completed"];

interface Props {
  job: Job;
  rendering: boolean; // the browser is still drawing the score
  onRetry: (opts: { mode?: Job["mode"]; quality?: Job["quality"] }) => void;
  onCancelView: () => void;
}

export default function ProcessingStatus({ job, rendering, onRetry, onCancelView }: Props) {
  const failed = job.state === "failed";
  // When failed, we do not know the stage from state alone; use the furthest stage reached.
  const idx = ORDER.indexOf(job.state);
  return (
    <section aria-labelledby="proc-heading" className="w-full rounded-3xl border border-brand-100 bg-white/80 p-6 shadow-[0_8px_40px_-16px_rgba(91,33,182,0.35)] backdrop-blur-md sm:p-8">
      <h2 id="proc-heading" className="text-lg font-semibold text-brand-900">
        {failed ? "We couldn't produce a reliable score" : job.state === "queued" ? "Waiting for the processor…" : `Processing ${job.instrument}`}
      </h2>
      {!failed && (
        <ol className="mt-5 space-y-4" aria-live="polite">
          {STAGES.map((s, i) => {
            const stageIdx = ORDER.indexOf(s.state);
            const done = s.state === "completed" ? job.state === "completed" && !rendering : idx > stageIdx;
            const current = s.state === "completed" ? job.state === "completed" && rendering : job.state === s.state;
            const showBar = current;
            return (
              <li key={s.state} className="flex gap-3" aria-current={current ? "step" : undefined}>
                <span
                  className={[
                    "mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full border text-xs font-semibold",
                    done ? "border-brand-600 bg-brand-600 text-white" : current ? "border-brand-600 text-brand-700" : "border-slate-300 text-slate-400",
                  ].join(" ")}
                >
                  {done ? <CheckIcon className="h-3.5 w-3.5" /> : i + 1}
                  <span className="sr-only">{done ? " (done)" : current ? " (in progress)" : " (pending)"}</span>
                </span>
                <div className="min-w-0 flex-1">
                  <p className={`text-sm font-medium ${done || current ? "text-brand-900" : "text-slate-500"}`}>{s.label}</p>
                  {current && (
                    <>
                      <p className="text-xs text-slate-600">{job.detail || s.hint}</p>
                      {showBar && <StageBar value={s.state === "completed" ? null : job.stage_progress} label={s.label} />}
                    </>
                  )}
                </div>
              </li>
            );
          })}
        </ol>
      )}
      {failed && job.error && (
        <div className="mt-4" role="alert">
          <p className="text-sm text-slate-700">{job.error.message}</p>
          <p className="mt-2 text-xs text-slate-500">No score was generated, rather than show notes that may not be real.</p>
          <div className="mt-4 flex flex-wrap gap-2">
            {job.error.retryable && job.mode !== "sensitive" && (
              <button type="button" onClick={() => onRetry({ mode: "sensitive", quality: job.quality })} className="rounded-xl bg-brand-600 px-4 py-2 text-sm font-semibold text-white hover:bg-brand-700">
                Retry with sensitive note detection
              </button>
            )}
            <button type="button" onClick={onCancelView} className="rounded-xl px-4 py-2 text-sm font-medium text-slate-600 hover:bg-slate-100">
              Choose another instrument
            </button>
          </div>
        </div>
      )}
    </section>
  );
}

function StageBar({ value, label }: { value: number | null; label: string }) {
  // Real fraction from the backend when it reports one; otherwise an indeterminate bar
  // (we never invent a percentage).
  return (
    <div
      className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-brand-100"
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={value === null ? undefined : Math.round(value * 100)}
      aria-valuetext={value === null ? "In progress" : `${Math.round(value * 100)}%`}
    >
      {value === null ? (
        <div className="progress-indeterminate h-full w-2/5 rounded-full bg-brand-500" />
      ) : (
        <div className="h-full rounded-full bg-brand-600 transition-[width] duration-300" style={{ width: `${Math.max(2, value * 100)}%` }} />
      )}
    </div>
  );
}

/** Announce progress to screen readers at most this often (the visible text updates live). */
const ANNOUNCE_MS = 10_000;

/** Compact progress shown above a score that is still being made. */
export function StreamingStrip({ job, ready, total }: { job: Job; ready: number[]; total: number }) {
  const count = ready.length;
  const [announced, setAnnounced] = useState(count);
  const lastAt = useRef(0);
  useEffect(() => {
    const due = lastAt.current + ANNOUNCE_MS - Date.now();
    if (count === total || due <= 0) {
      lastAt.current = Date.now();
      setAnnounced(count);
      return;
    }
    const t = window.setTimeout(() => { lastAt.current = Date.now(); setAnnounced(count); }, due);
    return () => window.clearTimeout(t);
  }, [count, total]);

  // Segments finish out of order, so draw every run of ready measures rather than one fill.
  const runs: [number, number][] = [];
  for (const m of [...ready].sort((a, b) => a - b)) {
    const last = runs[runs.length - 1];
    if (last && m === last[1] + 1) last[1] = m;
    else if (m >= 1 && m <= total) runs.push([m, m]);
  }
  const stage = job.detail || job.stage_text;
  return (
    <div className="mb-3 rounded-2xl border border-brand-100 bg-white/80 px-4 py-3 shadow-[0_6px_30px_-16px_rgba(91,33,182,0.35)] backdrop-blur-md">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 text-sm">
        <p className="font-medium text-brand-900" aria-hidden="true">Measures ready: {count} of {total}</p>
        <p className="sr-only" aria-live="polite">Measures ready: {announced} of {total}</p>
        {stage && <p className="text-xs text-slate-600">{stage}</p>}
      </div>
      <svg
        className="mt-2 block h-1.5 w-full overflow-hidden rounded-full bg-brand-100"
        viewBox={`0 0 ${Math.max(total, 1)} 1`}
        preserveAspectRatio="none"
        role="progressbar"
        aria-label="Measures transcribed"
        aria-valuemin={0}
        aria-valuemax={total}
        aria-valuenow={count}
        aria-valuetext={`${count} of ${total} measures`}
      >
        {runs.map(([a, b]) => (
          <rect key={a} x={a - 1} y={0} width={b - a + 1} height={1} className="fill-brand-600" />
        ))}
      </svg>
    </div>
  );
}
