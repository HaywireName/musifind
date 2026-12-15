import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, Session, uploadFile } from "./api";
import type { Instrument, Job, PartialScore, Result, Upload } from "./api";
import Uploader, { validateFile } from "./components/Uploader";
import InstrumentPicker from "./components/InstrumentPicker";
import ProcessingStatus, { StreamingStrip } from "./components/ProcessingStatus";

// The notation renderer is large; load it only when a score is ready.
const ScoreView = lazy(() => import("./components/ScoreView"));

const STORE_KEY = "musifind.session";
type Msg = { type: "upload"; upload: Upload } | { type: "job"; job: Job } | { type: "partial"; partial: PartialScore };

function fmtDuration(s: number) {
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.round(s % 60)).padStart(2, "0")}`;
}

export default function App() {
  const [maxMb, setMaxMb] = useState(40);
  const [session, setSession] = useState<Session | null>(null);
  const [upload, setUpload] = useState<Upload | null>(null);
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [pendingName, setPendingName] = useState<string | null>(null);
  const [instrument, setInstrument] = useState<Instrument | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  // Early score for the part of the song separated so far (replaced by the full result).
  const [preview, setPreview] = useState<Result | null>(null);
  // The score as it is being made (SSE "partial" events); replaced by the final result.
  const [partial, setPartial] = useState<PartialScore | null>(null);
  const [scoreDrawing, setScoreDrawing] = useState(false);
  const [jobError, setJobError] = useState<string | null>(null);
  const uploadAbort = useRef<AbortController | null>(null);
  const jobAbort = useRef<AbortController | null>(null);
  const resultRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetch("/api/config").then((r) => r.ok && r.json()).then((c) => c && setMaxMb(c.max_upload_mb)).catch(() => {});
    // Restore the current tab's session after a reload (tokens live only in this tab).
    const saved = sessionStorage.getItem(STORE_KEY);
    if (saved) {
      const { uploadId, token } = JSON.parse(saved);
      const s = new Session(uploadId, token);
      s.upload().then((u) => { setSession(s); setUpload(u); followUpload(s); }).catch(() => sessionStorage.removeItem(STORE_KEY));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const followUpload = useCallback((s: Session) => {
    uploadAbort.current?.abort();
    const ctrl = new AbortController();
    uploadAbort.current = ctrl;
    s.follow<Msg>(
      "/events",
      async () => ({ type: "upload", upload: await s.upload() }),
      (m) => m.type === "upload" && setUpload(m.upload),
      (m) => m.type === "upload" && (m.upload.status === "ready" || m.upload.status === "analysis_failed"),
      ctrl.signal,
    ).catch(() => {});
  }, []);

  const reset = () => {
    uploadAbort.current?.abort();
    jobAbort.current?.abort();
    setUpload(null); setSession(null); setInstrument(null); setJob(null); setResult(null); setPreview(null); setPartial(null); setJobError(null);
  };

  const onFile = async (f: File) => {
    const problem = validateFile(f, maxMb);
    if (problem) { setUploadError(problem); return; }
    const old = session;
    reset();
    if (old) old.remove().catch(() => {}); // delete the previous recording right away
    setUploadError(null);
    setPendingName(f.name);
    setUploadPct(0);
    try {
      const { upload: u, token } = await uploadFile(f, setUploadPct);
      const s = new Session(u.id, token);
      sessionStorage.setItem(STORE_KEY, JSON.stringify({ uploadId: u.id, token }));
      setSession(s);
      setUpload(u);
      followUpload(s);
    } catch (e) {
      setUploadError(e instanceof ApiError ? e.message : "The upload failed. Please try again.");
      setPendingName(null);
    } finally {
      setUploadPct(null);
    }
  };

  const runJob = async (inst: Instrument, opts: { mode?: Job["mode"]; quality?: Job["quality"] } = {}) => {
    if (!session) return;
    jobAbort.current?.abort();
    const ctrl = new AbortController();
    jobAbort.current = ctrl;
    setInstrument(inst);
    setResult(null);
    setPreview(null);
    setPartial(null);
    setJobError(null);
    let revision = -1;
    let sawPartial = false;
    const applyPartial = (p: PartialScore | null) => {
      if (!p || ctrl.signal.aborted || typeof p.revision !== "number" || p.revision <= revision) return;
      revision = p.revision;
      if (!sawPartial) {
        sawPartial = true;
        requestAnimationFrame(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
      }
      setPartial(p);
    };
    try {
      let j = await session.startJob(inst, opts);
      setJob(j);
      let previewAt = 0;
      const loadPreview = (job: Job) => {
        const until = job.preview_until_s ?? 0;
        if (until <= previewAt || job.state !== "separating") return;
        previewAt = until;
        session.preview(job.id).then((p) => { if (p && !ctrl.signal.aborted) setPreview(p); }).catch(() => {});
      };
      if (j.state !== "completed" && j.state !== "failed") {
        const jobId = j.id;
        session.partial(jobId).then(applyPartial).catch(() => {});
        await session.follow<Msg>(
          `/jobs/${jobId}/events`,
          async () => {
            session.partial(jobId).then(applyPartial).catch(() => {});
            return { type: "job", job: await session.job(jobId) };
          },
          (m) => {
            if (m.type === "job") { j = m.job; setJob(m.job); loadPreview(m.job); }
            else if (m.type === "partial") applyPartial(m.partial);
          },
          (m) => m.type === "job" && (m.job.state === "completed" || m.job.state === "failed"),
          ctrl.signal,
        );
      }
      if (ctrl.signal.aborted) return;
      if (j.state === "completed") {
        // With a streaming score already on screen, the final one is swapped in place.
        setScoreDrawing(!sawPartial);
        const r = await session.result(j.id);
        if (ctrl.signal.aborted) return;
        setResult(r);
        setPreview(null);
        setPartial(null);
        if (!sawPartial) requestAnimationFrame(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
      }
    } catch (e) {
      if (ctrl.signal.aborted) return;
      if (e instanceof ApiError && e.status === 404) {
        sessionStorage.removeItem(STORE_KEY);
        reset();
        setUploadError("This recording has expired and was deleted. Please upload it again.");
      } else {
        setJobError(e instanceof ApiError ? e.message : "Lost contact with the server. Please try again.");
      }
    }
  };

  const busyJob = !!job && !["completed", "failed"].includes(job.state);
  const failed = job?.state === "failed";
  // A partial is shown through the normal score view as a Result without analysis details.
  const partialResult = useMemo<Result | null>(() => {
    if (!partial || !job) return null;
    return {
      instrument: job.instrument, mode: job.mode, quality: job.quality, is_simulated: false,
      isolation: { model: null, confidence: null, reliable: null, warnings: [], metrics: {} },
      transcription: { instrument: job.instrument },
      musicxml: partial.musicxml, musicxml_tab: partial.musicxml_tab ?? null,
      stem_preview: false, timings: {},
    };
  }, [partial, job?.instrument, job?.mode, job?.quality]); // eslint-disable-line react-hooks/exhaustive-deps
  const streaming = !result && !failed && partial ? partial.measures : null;
  const shown = result ?? (failed ? null : partialResult ?? preview);
  const showScore = !!result || !!streaming;
  const onFocusMeasure = useCallback(
    (m: number) => { if (session && job) session.focus(job.id, m).catch(() => {}); },
    [session, job?.id], // eslint-disable-line react-hooks/exhaustive-deps
  );

  return (
    <div className="flex min-h-screen flex-col">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:rounded-lg focus:bg-white focus:px-3 focus:py-2">
        Skip to content
      </a>
      <header
        className="flex flex-col items-center px-4 text-center transition-[padding] duration-500"
        style={{ paddingTop: showScore ? "6vh" : "calc(30vh - 2.75rem)" }}
      >
        <h1 className="bg-gradient-to-br from-brand-900 via-brand-700 to-brand-500 bg-clip-text text-5xl font-bold tracking-tight text-transparent sm:text-6xl">
          MusiFind
        </h1>
        <p className="mt-3 max-w-md text-base text-slate-600">
          Isolate one instrument from a recording and see the music it plays.
        </p>
      </header>

      <main id="main" className="mx-auto mt-10 flex w-full max-w-5xl flex-1 flex-col items-center gap-8 px-4 pb-16 sm:px-6">
        <div className="w-full max-w-2xl">
          <Uploader
            maxMb={maxMb}
            busy={uploadPct !== null || busyJob}
            progress={uploadPct}
            error={uploadError}
            fileName={upload?.filename ?? pendingName}
            onFile={onFile}
            compact={!!upload}
          />
          {upload && (
            <p className="mt-2 text-center text-xs text-slate-500">
              {fmtDuration(upload.metadata.duration_s)} · {upload.metadata.channels === 1 ? "mono" : "stereo"} · {Math.round(upload.metadata.sample_rate / 100) / 10} kHz
              {upload.metadata.bit_rate ? ` · ${Math.round(upload.metadata.bit_rate / 1000)} kbps` : ""}
            </p>
          )}
          {upload?.signal?.warnings?.map((w) => (
            <p key={w} className="mt-2 text-center text-xs text-amber-800">{w}</p>
          ))}
        </div>

        {upload && session && (
          <div className="w-full max-w-3xl">
            <InstrumentPicker upload={upload} selected={instrument} disabled={busyJob} onSelect={(i) => runJob(i)} />
          </div>
        )}

        {jobError && (
          <p role="alert" className="w-full max-w-3xl rounded-xl border border-red-200 bg-red-50/90 px-4 py-2.5 text-sm text-red-800">{jobError}</p>
        )}

        {job && !streaming && (!result || scoreDrawing) && (
          <div className="w-full max-w-3xl">
            <ProcessingStatus
              job={job}
              rendering={job.state === "completed" && scoreDrawing}
              onRetry={(o) => instrument && runJob(instrument, o)}
              onCancelView={() => { setJob(null); setInstrument(null); }}
            />
          </div>
        )}

        {shown && job && session && (
          <div ref={resultRef} className="w-full scroll-mt-6">
            {streaming && <StreamingStrip job={job} ready={streaming.ready} total={streaming.total} />}
            <Suspense fallback={<p className="text-center text-sm text-slate-500">Loading the score viewer…</p>}>
              <ScoreView
                key={job.id}
                result={shown}
                jobId={job.id}
                session={session}
                streaming={streaming}
                onFocusMeasure={busyJob ? onFocusMeasure : undefined}
                onRendered={() => result && setScoreDrawing(false)}
              />
            </Suspense>
            {result && result.quality === "standard" && instrument && !busyJob && (
              <p className="mt-3 text-center text-xs text-slate-600">
                Need the last bit of accuracy?{" "}
                <button type="button" className="font-medium text-brand-700 underline underline-offset-2 hover:text-brand-900"
                  onClick={() => runJob(instrument, { mode: result.mode as Job["mode"], quality: "high" })}>
                  Re-run at highest quality
                </button>{" "}
                (overlapping analysis windows, about twice as slow on a CPU).
              </p>
            )}
          </div>
        )}
      </main>

      <footer className="px-4 pb-6 text-center text-xs text-slate-500">
        Recordings are processed privately, never used for training, and deleted automatically after an hour of inactivity.
        {session && (
          <>
            {" "}
            <button type="button" className="underline underline-offset-2 hover:text-brand-700" onClick={() => { session.remove().catch(() => {}); sessionStorage.removeItem(STORE_KEY); reset(); setPendingName(null); }}>
              Delete my recording now
            </button>
          </>
        )}
      </footer>
    </div>
  );
}
