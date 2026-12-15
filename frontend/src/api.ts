// Typed client for the MusiFind API. The per-upload access token travels only in the
// X-MusiFind-Token header (never in URLs). Progress streams use fetch + ReadableStream
// because EventSource cannot send headers.

export type Instrument = "guitar" | "piano" | "drums";
export const INSTRUMENTS: Instrument[] = ["guitar", "piano", "drums"];

export interface Presence {
  probability: number | null;
  confidence: string | null;
  method: string | null;
}

export interface Upload {
  id: string;
  filename: string;
  status: "uploaded" | "analyzing" | "ready" | "analysis_failed";
  metadata: { format: string; codec: string; duration_s: number; sample_rate: number; channels: number; bit_rate: number | null };
  signal: { peak_dbfs: number; rms_dbfs: number; clipped_fraction: number; silent_fraction: number; warnings: string[] };
  presence: Record<Instrument, Presence> | null;
  presence_error: string | null;
  presence_refined: boolean;
  expires_at: number;
}

export type JobState = "queued" | "separating" | "transcribing" | "rendering" | "completed" | "failed";

export interface Job {
  id: string;
  upload_id: string;
  instrument: Instrument;
  mode: "standard" | "sensitive";
  quality: "standard" | "high" | "fast";
  state: JobState;
  stage_text: string;
  stage_progress: number | null;
  detail: string | null;
  error: { code: string; message: string; retryable: boolean } | null;
  cached: boolean;
  /** Set while separating: an early score for the song up to this many seconds is available. */
  preview_until_s?: number | null;
}

export interface Note {
  pitch: number;
  start: number;
  end: number;
  velocity?: number;
  confidence?: number;
  flags?: string[];
  string?: number;
  fret?: number;
}

export interface DrumEvent {
  time: number;
  component: string;
  confidence?: number;
  uncertain?: boolean;
}

export interface Transcription {
  instrument: Instrument;
  source?: Record<string, unknown>;
  tempo_bpm?: number | null;
  time_signature?: string | null;
  key?: string | { name?: string; confidence?: number } | null;
  notes?: Note[];
  drum_events?: DrumEvent[];
  removed?: Record<string, unknown> | null;
  warnings?: string[];
  overall_harmony?: unknown;
  tuning?: unknown;
  capo?: unknown;
  [k: string]: unknown;
}

export interface Result {
  instrument: Instrument;
  mode: string;
  quality: string;
  is_simulated: boolean;
  isolation: { status?: "ok" | "low_confidence" | "not_detected" | null; model: string | null; confidence: number | null; reliable: boolean | null; warnings: string[]; metrics: Record<string, unknown> };
  transcription: Transcription;
  musicxml: string;
  musicxml_tab: string | null;
  stem_preview: boolean;
  timings: Record<string, number>;
  /** Present on early results: the score covers only the first until_s seconds. */
  preview?: { until_s: number };
}

/** A score that is still being made (SSE `partial` event / GET .../partial). */
export interface PartialScore {
  musicxml: string;
  musicxml_tab: string | null;
  /** total = measures in the whole song; ready = 1-based numbers of transcribed measures. */
  measures: { total: number; ready: number[] };
  covered_s: number;
  duration_s: number;
  bar_times: number[];
  revision: number;
}

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string) {
    super(message);
  }
}

async function parse<T>(r: Response): Promise<T> {
  if (r.ok) return (r.status === 204 ? undefined : await r.json()) as T;
  let code = "error";
  let message = `Request failed (${r.status}).`;
  try {
    const body = await r.json();
    const d = body.detail;
    if (d && typeof d === "object" && "message" in d) {
      code = d.code;
      message = d.message;
    } else if (r.status === 422 && Array.isArray(d)) {
      message = "The request was not valid.";
    }
  } catch {
    /* non-JSON error */
  }
  throw new ApiError(r.status, code, message);
}

export function uploadFile(file: File, onProgress: (fraction: number) => void, signal?: AbortSignal): Promise<{ upload: Upload; token: string }> {
  // XMLHttpRequest gives real byte-level upload progress (fetch does not).
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/uploads");
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) return resolve(xhr.response);
      const d = xhr.response?.detail;
      reject(new ApiError(xhr.status, d?.code ?? "error", d?.message ?? `Upload failed (${xhr.status}).`));
    };
    xhr.onerror = () => reject(new ApiError(0, "network", "The server could not be reached. Check your connection and try again."));
    signal?.addEventListener("abort", () => xhr.abort());
    const form = new FormData();
    form.append("file", file, file.name);
    xhr.send(form);
  });
}

export class Session {
  constructor(public uploadId: string, private token: string) {}

  private h(extra: Record<string, string> = {}) {
    return { "X-MusiFind-Token": this.token, ...extra };
  }

  async upload(): Promise<Upload> {
    return (await parse<{ upload: Upload }>(await fetch(`/api/uploads/${this.uploadId}`, { headers: this.h() }))).upload;
  }

  async startJob(instrument: Instrument, opts: { mode?: Job["mode"]; quality?: Job["quality"] } = {}): Promise<Job> {
    const r = await fetch(`/api/uploads/${this.uploadId}/jobs`, {
      method: "POST",
      headers: this.h({ "Content-Type": "application/json" }),
      body: JSON.stringify({ instrument, mode: opts.mode ?? "standard", quality: opts.quality ?? "standard" }),
    });
    return (await parse<{ job: Job }>(r)).job;
  }

  async job(jobId: string): Promise<Job> {
    return (await parse<{ job: Job }>(await fetch(`/api/uploads/${this.uploadId}/jobs/${jobId}`, { headers: this.h() }))).job;
  }

  async result(jobId: string): Promise<Result> {
    return (await parse<{ result: Result }>(await fetch(`/api/uploads/${this.uploadId}/jobs/${jobId}/result`, { headers: this.h() }))).result;
  }

  async preview(jobId: string): Promise<Result | null> {
    const r = await fetch(`/api/uploads/${this.uploadId}/jobs/${jobId}/preview`, { headers: this.h() });
    if (r.status === 404) return null;
    return (await parse<{ result: Result }>(r)).result;
  }

  /** Latest partial score of a running job, or null if none has been made yet. */
  async partial(jobId: string): Promise<PartialScore | null> {
    const r = await fetch(`/api/uploads/${this.uploadId}/jobs/${jobId}/partial`, { headers: this.h() });
    if (r.status === 404) return null;
    const body = await parse<{ partial?: PartialScore } & Partial<PartialScore>>(r);
    return (body.partial ?? (body.musicxml ? (body as PartialScore) : null));
  }

  /** Tell the backend which measure the user is looking at, so it is transcribed next. */
  async focus(jobId: string, measure: number): Promise<void> {
    const r = await fetch(`/api/uploads/${this.uploadId}/jobs/${jobId}/focus`, {
      method: "POST",
      headers: this.h({ "Content-Type": "application/json" }),
      body: JSON.stringify({ measure }),
    });
    if (!r.ok) throw new ApiError(r.status, "focus", "focus failed");
  }

  async stemUrl(jobId: string): Promise<string | null> {
    const r = await fetch(`/api/uploads/${this.uploadId}/jobs/${jobId}/stem`, { headers: this.h() });
    if (!r.ok) return null;
    return URL.createObjectURL(await r.blob());
  }

  async remove(): Promise<void> {
    await parse<void>(await fetch(`/api/uploads/${this.uploadId}`, { method: "DELETE", headers: this.h() }));
  }

  /** Stream server-sent events; resolves when the server closes the stream. */
  async stream<T>(path: string, onMessage: (msg: T) => void, signal: AbortSignal): Promise<void> {
    const r = await fetch(`/api/uploads/${this.uploadId}${path}`, { headers: this.h({ Accept: "text/event-stream" }), signal });
    if (!r.ok || !r.body) await parse(r);
    const reader = r.body!.pipeThrough(new TextDecoderStream()).getReader();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;
      buf += value;
      let i: number;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, i);
        buf = buf.slice(i + 2);
        const data = block
          .split("\n")
          .filter((l) => l.startsWith("data: "))
          .map((l) => l.slice(6))
          .join("\n");
        if (data) onMessage(JSON.parse(data) as T);
      }
    }
  }

  /** Follow a stream to completion, falling back to polling if the stream drops. */
  async follow<T>(path: string, poll: () => Promise<T>, onMessage: (msg: T) => void, isDone: (msg: T) => boolean, signal: AbortSignal) {
    let last: T | null = null;
    try {
      await this.stream<T>(path, (m) => { last = m; onMessage(m); }, signal);
    } catch (e) {
      if (signal.aborted) return;
    }
    while (!signal.aborted && !(last && isDone(last))) {
      await new Promise((r) => setTimeout(r, 1500));
      if (signal.aborted) return;
      last = await poll();
      onMessage(last);
    }
  }
}
