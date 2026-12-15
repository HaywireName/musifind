"""Asynchronous processing jobs.

Model inference is CPU/GPU heavy, so it runs on a dedicated worker thread fed by a
priority queue (instrument detection first, then transcription requests in order).
HTTP handlers only enqueue work and read state, so they never block on inference.
State changes are persisted to disk and pushed to subscribers (server-sent events).

Job lifecycle:  queued -> separating -> transcribing -> rendering -> completed
                (any stage) -> failed
Upload lifecycle: uploaded -> analyzing -> ready | analysis_failed

Speed (separation is ~95% of the wait on a CPU):
  * prefetch: once an upload is analyzed and the worker is idle, a background thread
    starts separating it. One BS-RoFormer run gives every stem, so when the user picks
    an instrument the job joins that run instead of starting from zero. A prefetch is
    cancelled (between chunks) as soon as other work needs the processor.
  * early preview: while separation runs, the part of the song finished so far is
    transcribed and stored as a preview result (first after ~30 s of audio, then every
    ~60 s), so the user can start reading the score long before the whole song is done.
    `preview_until_s` on the job says how far the preview reaches. Used only when the
    transcription package has no `stream` module.
  * streaming score (STREAMING.md): the beat grid of the full mix is computed first and an
    all-pending score is published at once; separation reports finished ranges through
    on_segment, and a pool of transcription workers transcribes bar-aligned segments as
    soon as their audio is ready, nearest to the measure the user is viewing first. Every
    finished segment republishes the whole score as an SSE `partial` event.
  * hash cache: separation, beat grid, presence and final results are cached by the
    SHA-256 of the decoded audio, so the same song uploaded again completes instantly.
"""
from __future__ import annotations

import asyncio
import bisect
import itertools
import logging
import queue
import shutil
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from . import audio, pipeline, store
from .config import settings

log = logging.getLogger("musifind.jobs")

JOB_STATES = ("queued", "separating", "transcribing", "rendering", "completed", "failed")
STAGE_TEXT = {
    "queued": "Waiting for the processor",
    "separating": "Separating instrument",
    "transcribing": "Transcribing musical information",
    "rendering": "Generating notation",
    "completed": "Score ready",
    "failed": "Processing failed",
}


def result_key(instrument: str, mode: str, quality: str) -> str:
    return f"{instrument}-{mode}-{quality}"


def preview_key(key: str) -> str:
    return f"{key}-preview"


class JobManager:
    def __init__(self) -> None:
        self._q: queue.PriorityQueue = queue.PriorityQueue()
        self._seq = itertools.count()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subs: dict[str, set[asyncio.Queue]] = {}
        self._active: set[str] = set()  # upload ids with queued/running work
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._job_lock = threading.RLock()  # job dicts are updated from the worker and preview threads
        self._busy = False  # the worker is running a queue item
        # Background prefetch: {"upload_id", "cancel": Event, "thread"} or None
        self._prefetch: dict | None = None
        # Transcription models are shared; previews and final runs take turns.
        self._transcribe_lock = threading.Lock()
        # Streaming jobs: job id -> _Stream while running; job id -> focus measure.
        self._streams: dict[str, "_Stream"] = {}
        self._focus: dict[str, int] = {}
        self.workers = settings.transcribe_workers

    # ---- lifecycle ---------------------------------------------------------------
    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._thread = threading.Thread(target=self._run, name="musifind-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._q.put((99, next(self._seq), None))

    def active_uploads(self) -> set[str]:
        with self._lock:
            return set(self._active)

    # ---- pub/sub -----------------------------------------------------------------
    def subscribe(self, key: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        self._subs.setdefault(key, set()).add(q)
        return q

    def unsubscribe(self, key: str, q: asyncio.Queue) -> None:
        subs = self._subs.get(key)
        if subs:
            subs.discard(q)
            if not subs:
                self._subs.pop(key, None)

    def _publish(self, key: str, payload: dict) -> None:
        if not self._loop:
            return

        def deliver() -> None:
            for q in list(self._subs.get(key, ())):
                try:
                    q.put_nowait(payload)
                except asyncio.QueueFull:
                    pass

        self._loop.call_soon_threadsafe(deliver)

    # ---- enqueue -----------------------------------------------------------------
    def enqueue_analysis(self, upload_id: str) -> None:
        with self._lock:
            self._active.add(upload_id)
        self._q.put((0, next(self._seq), ("analyze", upload_id, None)))

    def enqueue_transcription(self, upload_id: str, instrument: str, mode: str, quality: str) -> dict:
        key = result_key(instrument, mode, quality)
        job = {
            "id": store.new_id(),
            "upload_id": upload_id,
            "instrument": instrument,
            "mode": mode,
            "quality": quality,
            "result_key": key,
            "state": "queued",
            "stage_text": STAGE_TEXT["queued"],
            "stage_progress": None,
            "detail": None,
            "error": None,
            "cached": False,
            "created_at": time.time(),
            "updated_at": time.time(),
            "history": [{"state": "queued", "at": time.time()}],
        }
        hit = store.load_result(upload_id, key) is not None  # same upload, same settings
        if not hit:
            # Identical audio processed before (any upload): copy its result over.
            rec = store.get_upload(upload_id) or {}
            hit = store.restore_cached_result(rec.get("sha256"), upload_id, key) is not None
        if hit:
            job.update(state="completed", stage_text=STAGE_TEXT["completed"], cached=True, stage_progress=1.0)
            job["history"].append({"state": "completed", "at": time.time()})
            store.save_job(job)
            return job
        store.save_job(job)
        with self._lock:
            self._active.add(upload_id)
        self._q.put((1, next(self._seq), ("transcribe", upload_id, job["id"])))
        return job

    # ---- worker ------------------------------------------------------------------
    def _run(self) -> None:
        try:
            pipeline.preload()
        except Exception:  # noqa: BLE001 - a failed preload just means the first job loads lazily
            log.warning("model preload failed\n%s", traceback.format_exc())
        while not self._stop.is_set():
            _, _, item = self._q.get()
            if item is None:
                break
            kind, upload_id, job_id = item
            self._busy = True
            try:
                if kind == "analyze":
                    self._analyze(upload_id)
                else:
                    self._transcribe(upload_id, job_id)
            except Exception:  # noqa: BLE001 - the worker must survive any job
                log.error("worker crashed on %s %s\n%s", kind, upload_id, traceback.format_exc())
            finally:
                self._busy = False
                with self._lock:
                    still = any(
                        it and it[1] == upload_id for _, _, it in list(self._q.queue)
                    )
                    if not still:
                        self._active.discard(upload_id)
            if kind == "analyze" and self._q.empty():
                self._start_prefetch(upload_id)

    # ---- prefetch ----------------------------------------------------------------
    def _start_prefetch(self, upload_id: str) -> None:
        if not settings.prefetch:
            return
        rec = store.get_upload(upload_id)
        if rec is None or rec.get("status") != "ready":
            return
        self.cancel_prefetch()  # the newest upload is the one the user is about to use
        cancel = threading.Event()
        d = store.upload_dir(upload_id)
        sha = self._upload_sha(upload_id)
        if sha is None:
            return

        def run() -> None:
            t0 = time.time()
            try:
                done = pipeline.prefetch(d / "audio.wav", store.cache_dir(sha) / "separation", cancel=cancel.is_set)
                log.info("prefetch %s %s in %.1fs", upload_id, "done" if done else "stopped", time.time() - t0)
            except Exception:  # noqa: BLE001 - prefetch is an optimisation only
                log.warning("prefetch failed for %s\n%s", upload_id, traceback.format_exc())
            finally:
                with self._lock:
                    if self._prefetch and self._prefetch["cancel"] is cancel:
                        self._prefetch = None

        t = threading.Thread(target=run, name=f"musifind-prefetch-{upload_id[:8]}", daemon=True)
        with self._lock:
            self._prefetch = {"upload_id": upload_id, "sha": sha, "cancel": cancel, "thread": t}
        t.start()

    def cancel_prefetch(self, upload_id: str | None = None, *, keep: str | None = None,
                        keep_sha: str | None = None, wait: bool = False) -> None:
        """Stop the background prefetch (only for upload_id if given; never for keep, nor
        for a prefetch of the same audio as keep_sha)."""
        with self._lock:
            pf = self._prefetch
            if not pf or (upload_id and pf["upload_id"] != upload_id) or (keep and pf["upload_id"] == keep) \
                    or (keep_sha and pf.get("sha") == keep_sha):
                return
            pf["cancel"].set()
        if wait:
            pf["thread"].join(timeout=120)

    def _analyze(self, upload_id: str) -> None:
        rec = store.get_upload(upload_id)
        if rec is None:
            return
        self._set_upload(upload_id, status="analyzing")
        d = store.upload_dir(upload_id)
        sha = self._upload_sha(upload_id)
        cached = store.load_cache_json(sha, "presence.json")
        if cached and isinstance(cached.get("presence"), dict):
            self._set_upload(upload_id, status="ready", presence=cached["presence"], presence_error=None,
                             presence_refined=bool(cached.get("refined")))
            return
        t0 = time.time()
        try:
            sep = store.cache_dir(sha) / "separation" if sha else d / "separation"
            presence = pipeline.analyze_presence(d / "audio.wav", sep)
            store.save_cache_json(sha, "presence.json", {"presence": presence, "refined": False})
            self._set_upload(
                upload_id, status="ready", presence=presence,
                presence_error=None, timings={**rec.get("timings", {}), "presence_s": round(time.time() - t0, 2)},
            )
        except pipeline.PipelineError as e:
            # Detection is advisory: the user can still pick any instrument.
            self._set_upload(upload_id, status="ready", presence=None, presence_error=e.user_message)

    def _upload_sha(self, upload_id: str) -> str | None:
        """SHA-256 of the upload's decoded audio (computed now for uploads made before
        hashes were recorded)."""
        rec = store.get_upload(upload_id)
        if rec is None:
            return None
        if rec.get("sha256"):
            return rec["sha256"]
        try:
            sha = store.file_sha256(store.upload_dir(upload_id) / "audio.wav")
            store.update_upload(upload_id, sha256=sha)
            return sha
        except (OSError, KeyError):
            return None

    def _refined_presence(self, upload_id: str, sha: str | None, refined: dict) -> None:
        self._set_upload(upload_id, presence=refined, presence_refined=True)
        store.save_cache_json(sha, "presence.json", {"presence": refined, "refined": True})

    def _save_final(self, upload_id: str, sha: str | None, key: str, result: dict) -> None:
        store.save_result(upload_id, key, result)
        store.save_cached_result(sha, key, result, store.upload_dir(upload_id) / "results" / f"{key}-stem.mp3")

    # ---- focus (streaming) -----------------------------------------------------------
    def set_focus(self, job_id: str, measure: int) -> None:
        """The measure the user is looking at; its segment is transcribed next."""
        with self._lock:
            self._focus[job_id] = measure
            st = self._streams.get(job_id)
        if st is not None:
            st.set_focus(measure)

    def _set_upload(self, upload_id: str, **changes: Any) -> None:
        try:
            rec = store.update_upload(upload_id, **changes)
        except KeyError:
            return
        self._publish(f"upload:{upload_id}", {"type": "upload", "upload": public_upload(rec)})

    def _set_job(self, job: dict, **changes: Any) -> None:
        with self._job_lock:
            prev = job.get("state")
            job.update(changes, updated_at=time.time())
            if job["state"] != prev:
                job["history"].append({"state": job["state"], "at": time.time()})
                job["stage_text"] = changes.get("stage_text") or STAGE_TEXT[job["state"]]
            try:
                store.save_job(job)
            except (KeyError, FileNotFoundError):
                return  # upload deleted meanwhile
            self._publish(f"job:{job['id']}", {"type": "job", "job": public_job(job)})

    def _save_preview(self, upload_id: str, job: dict, inst: str, mode: str, iso: Any, res: dict,
                      until_s: float, t0: float) -> None:
        store.save_result(upload_id, preview_key(job["result_key"]), {
            "instrument": inst, "mode": mode, "quality": job["quality"],
            "is_simulated": bool(res.get("is_simulated", False)),
            "isolation": pipeline.isolation_summary(iso),
            "transcription": {k: v for k, v in res.items() if k not in ("musicxml", "musicxml_tab")},
            "musicxml": res.get("musicxml"),
            "musicxml_tab": res.get("musicxml_tab") if inst == "guitar" else None,
            "stem_preview": False,
            "preview": {"until_s": until_s},
            "timings": {"preview_transcription_s": round(time.time() - t0, 2)},
            "created_at": time.time(),
        })

    # ---- early preview -------------------------------------------------------------
    def _preview_handler(self, job: dict, upload_id: str, mode: str):
        """on_preview callback for isolate(): transcribe the separated part on a side thread.
        Only the newest pending preview is kept; previews stop once the final run begins."""
        state = {"pending": None, "running": False, "closed": False}
        lock = threading.Lock()
        inst = job["instrument"]

        def work() -> None:
            while True:
                with lock:
                    iso = state["pending"]
                    state["pending"] = None
                    if iso is None or state["closed"]:
                        state["running"] = False
                        return
                info = pipeline.preview_info(iso)
                if info is None:
                    continue
                until_s, mix_part = info
                t0 = time.time()
                try:
                    with self._transcribe_lock:
                        if state["closed"]:
                            continue
                        res = pipeline.transcribe(inst, iso, mix_part, mode, lambda f, m="": None)
                    pipeline.validate_musicxml(res.get("musicxml"), what="score")
                    if inst == "guitar":
                        pipeline.validate_musicxml(res.get("musicxml_tab"), what="guitar tablature")
                except pipeline.PipelineError as e:
                    log.info("preview up to %.0fs skipped for %s: %s", until_s, job["id"], e.user_message)
                    continue
                except Exception:  # noqa: BLE001 - previews are best effort
                    log.warning("preview failed for %s\n%s", job["id"], traceback.format_exc())
                    continue
                if state["closed"]:
                    return
                # Save and announce together, so the job never moves on between the two.
                with self._job_lock:
                    if job["state"] != "separating":
                        return
                    self._save_preview(upload_id, job, inst, mode, iso, res, until_s, t0)
                    self._set_job(job, preview_until_s=until_s)

        def on_preview(iso: Any) -> None:
            with lock:
                if state["closed"]:
                    return
                state["pending"] = iso
                if state["running"]:
                    return
                state["running"] = True
            threading.Thread(target=work, name=f"musifind-preview-{job['id'][:8]}", daemon=True).start()

        def close() -> None:
            with lock:
                state["closed"] = True
                state["pending"] = None

        return on_preview, close

    def _progress_for(self, job: dict):
        last = {"t": 0.0}

        def progress_for(state: str):
            def cb(frac: float | None, msg: str = "") -> None:
                now = time.time()
                # Throttle disk writes / pushes to ~5 per second.
                if now - last["t"] < 0.2 and frac not in (0.0, 1.0):
                    return
                last["t"] = now
                f = None if frac is None else max(0.0, min(1.0, float(frac)))
                self._set_job(job, state=state, stage_progress=f, detail=(msg or None))
            return cb
        return progress_for

    def _transcribe(self, upload_id: str, job_id: str) -> None:
        job = store.get_job(upload_id, job_id)
        if job is None or job["state"] != "queued":
            return
        if pipeline.stream_available():
            try:
                self._transcribe_stream(upload_id, job)
            finally:
                with self._lock:
                    self._focus.pop(job_id, None)
            return
        d = store.upload_dir(upload_id)
        sha = self._upload_sha(upload_id)
        sep_dir = store.cache_dir(sha) / "separation" if sha else d / "separation"
        mix = d / "audio.wav"
        inst, mode, quality = job["instrument"], job["mode"], job["quality"]
        timings: dict[str, float] = {}

        progress_for = self._progress_for(job)

        # A prefetch of this upload at the default quality is the very run this job needs:
        # keep it and join it. Anything else would only compete for the processor.
        self.cancel_prefetch(keep=upload_id if quality == "standard" else None,
                             keep_sha=sha if quality == "standard" else None)
        on_preview, close_preview = (self._preview_handler(job, upload_id, mode)
                                     if settings.early_preview else (None, lambda: None))
        try:
            t = time.time()
            self._set_job(job, state="separating", stage_progress=None, detail=None)
            try:
                iso = pipeline.isolate(mix, inst, sep_dir, quality, progress_for("separating"),
                                       on_preview=on_preview)
            finally:
                close_preview()
            timings["separation_s"] = round(time.time() - t, 2)
            summary = pipeline.isolation_summary(iso)
            stem = pipeline.stem_path(iso)
            refined = pipeline.refined_presence(iso)
            if refined:
                # The full separation gives a better presence estimate than the upload-time scan.
                self._refined_presence(upload_id, sha, refined)
            if summary.get("status") == "not_detected":
                raise pipeline.PipelineError(
                    " ".join(summary.get("warnings") or [])
                    or f"No {inst} could be found in this recording, so no score was generated.",
                    code="instrument_absent", retryable=False,
                )

            t = time.time()
            self._set_job(job, state="transcribing", stage_progress=None, detail=None)
            with self._transcribe_lock:
                res = pipeline.transcribe(inst, iso, mix, mode, progress_for("transcribing"))
            timings["transcription_s"] = round(time.time() - t, 2)

            t = time.time()
            self._set_job(job, state="rendering", stage_progress=None, detail=None)
            pipeline.validate_musicxml(res.get("musicxml"), what="score")
            if inst == "guitar":
                pipeline.validate_musicxml(res.get("musicxml_tab"), what="guitar tablature")
            preview_ok = False
            if stem and stem.exists():
                try:
                    audio.encode_preview(stem, d / "results" / f"{job['result_key']}-stem.mp3")
                    preview_ok = True
                except Exception:  # noqa: BLE001 - preview is optional
                    log.warning("stem preview failed for %s", upload_id)
            timings["rendering_s"] = round(time.time() - t, 2)

            result = {
                "instrument": inst,
                "mode": mode,
                "quality": quality,
                "is_simulated": bool(res.get("is_simulated", False)),
                "isolation": summary,
                "transcription": {k: v for k, v in res.items() if k not in ("musicxml", "musicxml_tab")},
                "musicxml": res.get("musicxml"),
                "musicxml_tab": res.get("musicxml_tab") if inst == "guitar" else None,
                "stem_preview": preview_ok,
                "timings": timings,
                "created_at": time.time(),
            }
            self._save_final(upload_id, sha, job["result_key"], result)
            self._set_job(job, state="completed", stage_progress=1.0, detail=None)
        except pipeline.PipelineError as e:
            self._set_job(job, state="failed", error={"code": e.code, "message": e.user_message, "retryable": e.retryable})
        except Exception as e:  # noqa: BLE001
            log.error("job %s failed\n%s", job_id, traceback.format_exc())
            self._set_job(job, state="failed", error={
                "code": "internal_error",
                "message": "Something went wrong while processing. Please try again.",
                "retryable": True,
            })

    # ---- streaming score -----------------------------------------------------------
    def _transcribe_stream(self, upload_id: str, job: dict) -> None:
        d = store.upload_dir(upload_id)
        mix = d / "audio.wav"
        inst, mode, quality = job["instrument"], job["mode"], job["quality"]
        sha = self._upload_sha(upload_id)
        progress_for = self._progress_for(job)
        timings: dict[str, float] = {}
        t_start = time.time()
        st = _Stream(self, job, upload_id, sha, d / "work" / job["id"])
        with self._lock:
            st.focus = self._focus.get(job["id"])
            self._streams[job["id"]] = st
        self.cancel_prefetch(keep=upload_id if quality == "standard" else None,
                             keep_sha=sha if quality == "standard" else None)
        try:
            self._set_job(job, state="separating", stage_progress=None, detail=None, streaming=True)
            # The beat grid (a few seconds) runs alongside separation; the empty score is
            # published as soon as it is known.
            grid_thread = threading.Thread(target=st.prepare, args=(mix,), daemon=True,
                                           name=f"musifind-grid-{job['id'][:8]}")
            grid_thread.start()
            sep_dir = store.cache_dir(sha) / "separation" if sha else d / "separation"
            try:
                iso = pipeline.isolate(mix, inst, sep_dir, quality, progress_for("separating"),
                                       on_segment=st.on_segment, priority=st.priority)
            except pipeline.PipelineError:
                if st.error is not None:
                    raise st.error from None
                raise
            timings["separation_s"] = round(time.time() - t_start, 2)
            summary = pipeline.isolation_summary(iso)
            stem = pipeline.stem_path(iso)
            refined = pipeline.refined_presence(iso)
            if refined:
                self._refined_presence(upload_id, sha, refined)
            if summary.get("status") == "not_detected":
                raise pipeline.PipelineError(
                    " ".join(summary.get("warnings") or [])
                    or f"No {inst} could be found in this recording, so no score was generated.",
                    code="instrument_absent", retryable=False,
                )
            if stem is None or not stem.exists():
                raise pipeline.PipelineError(f"The {inst} could not be separated from the recording.",
                                             code="separation_failed")

            # Whatever is still pending is transcribed from the full stem by the same pool.
            t = time.time()
            grid_thread.join()
            st.separation_done(stem, iso)
            self._set_job(job, state="transcribing", stage_progress=st.fraction(), detail=None)
            st.wait_workers()
            if st.error is not None:
                raise st.error
            if not st.all_done():
                raise pipeline.PipelineError(f"The {inst} part could not be transcribed reliably.",
                                             code="transcription_failed")
            timings["transcription_s"] = round(time.time() - t, 2)

            t = time.time()
            self._set_job(job, state="rendering", stage_progress=None, detail=None)
            res = st.final()
            preview_ok = False
            try:
                audio.encode_preview(stem, d / "results" / f"{job['result_key']}-stem.mp3")
                preview_ok = True
            except Exception:  # noqa: BLE001 - preview is optional
                log.warning("stem preview failed for %s", upload_id)
            timings["rendering_s"] = round(time.time() - t, 2)
            if st.first_partial_at is not None:
                timings["first_partial_s"] = round(st.first_partial_at - t_start, 2)
            timings["total_s"] = round(time.time() - t_start, 2)

            result = {
                "instrument": inst,
                "mode": mode,
                "quality": quality,
                "is_simulated": bool(res.get("is_simulated", False)),
                "isolation": summary,
                "transcription": {k: v for k, v in res.items() if k not in ("musicxml", "musicxml_tab")},
                "musicxml": res.get("musicxml"),
                "musicxml_tab": res.get("musicxml_tab") if inst == "guitar" else None,
                "stem_preview": preview_ok,
                "timings": timings,
                "created_at": time.time(),
            }
            self._save_final(upload_id, sha, job["result_key"], result)
            self._set_job(job, state="completed", stage_progress=1.0, detail=None)
        except pipeline.PipelineError as e:
            st.stop()
            self._set_job(job, state="failed", error={"code": e.code, "message": e.user_message, "retryable": e.retryable})
        except Exception:  # noqa: BLE001
            st.stop()
            log.error("job %s failed\n%s", job["id"], traceback.format_exc())
            self._set_job(job, state="failed", error={
                "code": "internal_error",
                "message": "Something went wrong while processing. Please try again.",
                "retryable": True,
            })
        finally:
            st.stop()
            with self._lock:
                self._streams.pop(job["id"], None)
            shutil.rmtree(st.work_dir, ignore_errors=True)


class _SourceGone(Exception):
    """A separated range file disappeared before it was read."""


class _Abort(Exception):
    """Raised from on_segment to stop separation early once the job has failed."""
    user_message = "Processing was stopped."


_EPS = 0.05  # s of slack when checking that separated ranges cover a segment
CONTEXT_S = 1.0  # audio kept around a segment so onsets at its edges are detected


def _merge(ranges: list[tuple[float, float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1] + _EPS:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _cut(sources: list[tuple[float, float, str]], a: float, b: float, out: Path) -> None:
    """Write [a, b) of a track to `out`, stitched from (start, end, wav) sources (later
    sources win where they overlap; all hold final samples, so overlaps agree)."""
    buf = None
    sr = ch = n = 0
    for s, e, path in sources:
        lo, hi = max(a, s), min(b, e)
        if hi <= lo:
            continue
        try:
            info = sf.info(path)
        except (OSError, RuntimeError) as ex:
            raise _SourceGone(path) from ex
        if buf is None:
            sr, ch = info.samplerate, info.channels
            n = max(1, int(round((b - a) * sr)))
            buf = np.zeros((n, ch), dtype=np.float32)
        elif info.samplerate != sr or info.channels != ch:
            continue
        i0, i1 = int(round((lo - s) * sr)), int(round((hi - s) * sr))
        try:
            data, _ = sf.read(path, start=i0, stop=i1, dtype="float32", always_2d=True)
        except (OSError, RuntimeError) as ex:
            raise _SourceGone(path) from ex
        o = int(round((lo - a) * sr))
        m = max(0, min(len(data), n - o))
        buf[o:o + m] = data[:m]
    if buf is None:
        raise _SourceGone("no audio for this range")
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), buf, sr, subtype="FLOAT")


def _tracks(d: dict) -> dict[str, str]:
    """{"stem": wav, "other:<name>": wav} of an on_segment payload or isolation result."""
    t = {"stem": str(d.get("stem_wav") or d.get("stem_path"))}
    for name, path in (d.get("other_stems") or {}).items():
        if path:
            t[f"other:{name}"] = str(path)
    return t


# Isolation facts that are in song time and so valid for any slice (see detect_segment).
_ISO_KEYS = ("dominance_json", "dominance", "dominance_curve", "dominance_hop_s", "confidence",
             "reliable", "model", "status", "instrument")


class _Stream:
    """State of one streaming job: beat grid, segments, separated ranges, the transcription
    worker pool and the serialised assembly of partial scores."""

    def __init__(self, mgr: JobManager, job: dict, upload_id: str, sha: str | None, work_dir: Path) -> None:
        self.mgr, self.job, self.upload_id, self.sha, self.work_dir = mgr, job, upload_id, sha, work_dir
        self.inst, self.mode = job["instrument"], job["mode"]
        self.cond = threading.Condition()
        self.grid: dict | None = None
        self.bar_times: list[float] = []
        self.duration = 0.0
        self.segments: list[dict] = []
        self.pending: set[int] = set()
        self.running: set[int] = set()
        self.done: dict[int, list] = {}
        self.attempts: dict[int, int] = {}
        self.ranges: list[tuple[float, float, dict]] = []  # (start, end, tracks)
        self.full_stem: Path | None = None
        self.full_tracks: dict[str, str] = {}
        self.mix: Path | None = None
        self.isolation: Any = None
        self.focus: int | None = None
        self.error: pipeline.PipelineError | None = None
        self.stopped = False
        self.threads: list[threading.Thread] = []
        self.assemble_lock = threading.Lock()
        self.dirty = False
        self.revision = -1
        self.first_partial_at: float | None = None
        self.grid_ready = threading.Event()
        self.stale: set[int] = set()  # running segments whose result must be dropped

    # ---- setup -------------------------------------------------------------------
    def prepare(self, mix: Path) -> None:
        self.mix = mix
        try:
            grid = store.load_cache_json(self.sha, "grid.json")
            if not grid or not isinstance(grid.get("bar_times"), list) or len(grid["bar_times"]) < 2:
                grid = pipeline.prepare_grid(mix)
                store.save_cache_json(self.sha, "grid.json", grid)
            segs = pipeline.segment_bars(grid, settings.segment_seconds)
        except pipeline.PipelineError as e:
            self._fail(e)
            self.grid_ready.set()
            return
        except Exception:  # noqa: BLE001
            log.error("beat grid failed for %s\n%s", self.job["id"], traceback.format_exc())
            self._fail(pipeline.PipelineError("The beat and bar lines of this recording could not be found.",
                                              code="grid_failed"))
            self.grid_ready.set()
            return
        with self.cond:
            self.grid = grid
            self.bar_times = [float(x) for x in grid["bar_times"]]
            self.duration = float(grid.get("duration_s") or self.bar_times[-1])
            self.segments = [dict(s, start_s=float(s["start_s"]), end_s=float(s["end_s"])) for s in segs]
            self.pending = set(range(len(self.segments)))
            self.dirty = True
        self.grid_ready.set()
        self._assemble_partials()  # the empty score with every bar line, right away
        self._start_workers()

    def _start_workers(self) -> None:
        n = max(1, min(self.mgr.workers, len(self.segments)))
        for _ in range(n):
            t = threading.Thread(target=self._worker, daemon=True,
                                 name=f"musifind-tx-{self.job['id'][:8]}-{len(self.threads)}")
            self.threads.append(t)
            t.start()

    # ---- callbacks from separation ------------------------------------------------
    def on_segment(self, seg: Any) -> None:
        if self.error is not None or self.stopped:
            raise _Abort()
        d = pipeline._as_dict(seg)
        try:
            a, b = float(d["start_s"]), float(d["end_s"])
            if not d.get("stem_wav"):
                raise KeyError("stem_wav")
            tracks = _tracks(d)
        except (KeyError, TypeError, ValueError, AttributeError):
            log.warning("ignoring malformed on_segment payload for %s", self.job["id"])
            return
        if b <= a:
            return
        with self.cond:
            self.ranges.append((a, b, tracks))
            self.cond.notify_all()

    def priority(self) -> float | None:
        with self.cond:
            if self.focus is None or len(self.bar_times) < 2:
                return None
            m = max(1, min(self.focus, len(self.bar_times) - 1))
            return self.bar_times[m - 1]

    def set_focus(self, measure: int) -> None:
        with self.cond:
            self.focus = measure
            self.cond.notify_all()

    def separation_done(self, stem: Path, iso: Any) -> None:
        d = pipeline._as_dict(iso)
        restart = False
        with self.cond:
            self.full_tracks = {**_tracks(d), "stem": str(stem)}
            self.full_stem = stem
            self.isolation = iso
            if "backup" in str(d.get("model") or "").lower() and self.done:
                # The final stem came from a backup model, not the stems streamed so far:
                # transcribe those segments again from the final stem.
                log.info("job %s: backup stem used, re-transcribing %d streamed segments",
                         self.job["id"], len(self.done))
                # Segments still running on the old stems are redone too.
                self.stale = set(self.running)
                self.pending |= set(self.done) | self.stale
                self.done.clear()
                self.attempts.clear()
                self.dirty = True
                restart = self.grid_ready.is_set()
            self.cond.notify_all()
        if restart:
            self._start_workers()  # the first pool may already have run out of work

    # ---- scheduling -----------------------------------------------------------------
    def _measure_at(self, t: float) -> int:
        return max(1, bisect.bisect_right(self.bar_times, t + 1e-6))

    def _covered(self, seg: dict) -> bool:
        if self.full_stem is not None:
            return True
        for a, b in _merge([(r[0], r[1]) for r in self.ranges]):
            if a <= seg["start_s"] + _EPS and b >= min(seg["end_s"], self.duration) - _EPS:
                return True
        return False

    def _pick(self) -> int | None:
        cands = [i for i in self.pending if self._covered(self.segments[i])]
        if not cands:
            return None
        if self.focus is None:
            return min(cands)
        f = self.focus

        def key(i: int):
            s = self.segments[i]
            m0, m1 = self._measure_at(s["start_s"]), self._measure_at(max(s["start_s"], s["end_s"] - 1e-3))
            if m0 <= f <= m1:
                return (0, 0, i)
            # Equal distance: the bars after the focus first (the user reads forward).
            return (m0 - f, 0, i) if m0 > f else (f - m1, 1, i)
        return min(cands, key=key)

    def _worker(self) -> None:
        while True:
            with self.cond:
                while True:
                    if self.error is not None or self.stopped or not self.pending:
                        self.cond.notify_all()
                        return
                    idx = self._pick()
                    if idx is not None:
                        break
                    self.cond.wait(timeout=1.0)
                self.pending.discard(idx)
                self.running.add(idx)
                seg = self.segments[idx]
                full = self.full_stem is not None
                sources = ([(0.0, max(self.duration, seg["end_s"]) + CONTEXT_S, dict(self.full_tracks))]
                           if full else list(self.ranges))
                iso = self.isolation
            try:
                out = self._run_segment(idx, seg, sources, full, iso)
            except _SourceGone:
                with self.cond:
                    # A range file vanished: forget those ranges, retry (from the full stem later).
                    self.ranges = [r for r in self.ranges if all(Path(p).exists() for p in r[2].values())]
                    self.running.discard(idx)
                    self.pending.add(idx)
                    self.cond.notify_all()
                continue
            except Exception as e:  # noqa: BLE001
                log.warning("segment %d of job %s failed: %s (%r)", idx, self.job["id"], e, e.__cause__)
                with self.cond:
                    self.running.discard(idx)
                    self.attempts[idx] = self.attempts.get(idx, 0) + 1
                    if self.attempts[idx] >= 2:
                        self._fail(e if isinstance(e, pipeline.PipelineError) else pipeline.PipelineError(
                            f"The {self.inst} part could not be transcribed reliably.", code="transcription_failed"))
                    else:
                        self.pending.add(idx)
                    self.cond.notify_all()
                continue
            with self.cond:
                self.running.discard(idx)
                if idx in self.stale:
                    self.stale.discard(idx)
                    continue  # made from stems that were replaced; queued again
                self.done[idx] = out
                self.dirty = True
                self.cond.notify_all()
            self._assemble_partials()

    def _run_segment(self, idx: int, seg: dict, sources: list, full: bool, iso: Any) -> dict:
        start, end = seg["start_s"], seg["end_s"]
        a, b = max(0.0, start - CONTEXT_S), end + CONTEXT_S
        if not full:
            # Only use context that has been separated already.
            for lo, hi in _merge([(r[0], r[1]) for r in sources]):
                if lo <= start + _EPS and hi >= min(end, self.duration) - _EPS:
                    a, b = max(a, lo), min(b, hi)
                    break
        b = min(b, max(self.duration, end))
        # Tracks every overlapping source has (the stem always; other stems if reported).
        over = [r for r in sources if min(b, r[1]) > max(a, r[0])]
        names = set.intersection(*(set(r[2]) for r in over)) if over else {"stem"}
        tag = f"seg-{idx}-{threading.get_ident()}"
        files: dict[str, Path] = {}
        try:
            for name in sorted(names | {"stem"}):
                f = self.work_dir / f"{tag}-{name.replace(':', '_')}.wav"
                _cut([(r[0], r[1], r[2][name]) for r in sources if name in r[2]], a, b, f)
                files[name] = f
            if self.mix is not None:
                f = self.work_dir / f"{tag}-mix.wav"
                _cut([(0.0, max(self.duration, end) + CONTEXT_S, str(self.mix))], a, b, f)
                files["mix"] = f
            # Facts in song time carry over; audio paths are the slices cut above.
            base = pipeline._as_dict(iso) if iso is not None else {}
            seg_iso = {k: base[k] for k in _ISO_KEYS if base.get(k) is not None}
            seg_iso["stem_wav"] = str(files["stem"])
            seg_iso["other_stems"] = {n.split(":", 1)[1]: str(p) for n, p in files.items() if n.startswith("other:")}
            if "mix" in files:
                seg_iso["mix_wav"] = str(files["mix"])
            res = pipeline.detect_segment(self.inst, files["stem"], a, start, end, self.mode, seg_iso)
        finally:
            for f in files.values():
                f.unlink(missing_ok=True)
        return res

    # ---- assembly ---------------------------------------------------------------------
    def _snapshot(self) -> tuple[list, list, list, dict]:
        idxs = sorted(self.done)
        outs = [self.done[i] for i in idxs]
        events = [e for o in outs for e in (o.get("events") or [])]
        covered = [[self.segments[i]["start_s"], self.segments[i]["end_s"]] for i in idxs]
        removed: dict[str, int] = {}
        for o in outs:
            for k, v in (o.get("removed") or {}).items():
                if isinstance(v, (int, float)):
                    removed[k] = removed.get(k, 0) + int(v)
        engine = next((o["engine"] for o in outs if isinstance(o.get("engine"), dict) and o["engine"].get("model")), None)
        extra = {"removed": removed, "pedal": [p for o in outs for p in (o.get("pedal") or [])]}
        if engine is not None:
            extra["engine"] = engine
        return events, covered, idxs, extra

    def _assemble_partials(self) -> None:
        """Rebuild the score from all events so far. Calls are serialised; segments that
        finish while an assembly runs are folded into the next one."""
        while True:
            if not self.assemble_lock.acquire(blocking=False):
                return  # the running assembly loops again and picks this up
            try:
                while True:
                    with self.cond:
                        if not self.dirty or self.stopped:
                            break
                        self.dirty = False
                        events, covered, idxs, extra = self._snapshot()
                        iso = self.isolation
                    try:
                        res = pipeline.assemble(self.inst, self.grid, events, covered, self.mode,
                                                final=False, isolation=iso, **extra)
                        pipeline.validate_musicxml(res.get("musicxml"), what="score")
                    except pipeline.PipelineError as e:
                        log.info("partial score skipped for %s: %s", self.job["id"], e.user_message)
                        continue
                    except Exception:  # noqa: BLE001 - a partial is best effort; the final run validates
                        log.warning("partial score failed for %s\n%s", self.job["id"], traceback.format_exc())
                        continue
                    self._emit(res, covered, len(idxs), final=False)
            finally:
                self.assemble_lock.release()
            with self.cond:
                if not self.dirty or self.stopped:
                    return

    def _emit(self, res: dict, covered: list, n_done: int, *, final: bool) -> None:
        self.revision += 1
        nbars = len(self.bar_times) - 1
        measures = res.get("measures")
        if not isinstance(measures, dict) or "total" not in measures:
            ready = sorted({m for a, b in covered
                            for m in range(self._measure_at(a), self._measure_at(max(a, b - 1e-3)) + 1)})
            measures = {"total": nbars, "ready": ready}
        partial = {
            "revision": self.revision,
            "final": final,
            "musicxml": res.get("musicxml"),
            "musicxml_tab": res.get("musicxml_tab") if self.inst == "guitar" else None,
            "measures": {"total": int(measures.get("total") or nbars), "ready": list(measures.get("ready") or [])},
            "covered_s": _merge([(a, b) for a, b in covered]),
            "duration_s": self.duration,
            "bar_times": self.bar_times,
            "segments": {"total": len(self.segments), "done": n_done},
        }
        if self.first_partial_at is None:
            self.first_partial_at = time.time()
        try:
            store.save_partial(self.upload_id, self.job["id"], partial)
        except (KeyError, FileNotFoundError):
            return  # upload deleted meanwhile
        self.mgr._publish(f"job:{self.job['id']}", {"type": "partial", "partial": partial})
        changes: dict[str, Any] = {"measures": {"total": partial["measures"]["total"],
                                                "ready": len(partial["measures"]["ready"])}}
        if self.job.get("state") == "transcribing":
            changes["stage_progress"] = self.fraction()
        self.mgr._set_job(self.job, **changes)

    def final(self) -> dict:
        with self.assemble_lock:
            with self.cond:
                events, covered, idxs, extra = self._snapshot()
            res = pipeline.assemble(self.inst, self.grid, events, covered, self.mode,
                                    final=True, isolation=self.isolation, **extra)
            pipeline.validate_musicxml(res.get("musicxml"), what="score")
            if self.inst == "guitar":
                pipeline.validate_musicxml(res.get("musicxml_tab"), what="guitar tablature")
            self._emit(res, covered, len(idxs), final=True)
        return res

    # ---- status ------------------------------------------------------------------------
    def fraction(self) -> float | None:
        with self.cond:
            return len(self.done) / len(self.segments) if self.segments else None

    def all_done(self) -> bool:
        with self.cond:
            return bool(self.segments) and len(self.done) == len(self.segments)

    def wait_workers(self) -> None:
        self.grid_ready.wait()
        for t in list(self.threads):
            t.join()

    def _fail(self, e: pipeline.PipelineError) -> None:
        with self.cond:
            if self.error is None:
                self.error = e
            self.cond.notify_all()

    def stop(self) -> None:
        with self.cond:
            self.stopped = True
            self.cond.notify_all()


def public_upload(rec: dict) -> dict:
    return {
        "id": rec["id"],
        "filename": rec.get("filename"),
        "status": rec.get("status"),
        "metadata": rec.get("metadata"),
        "signal": {k: v for k, v in (rec.get("signal") or {}).items()},
        "presence": rec.get("presence"),
        "presence_error": rec.get("presence_error"),
        "presence_refined": bool(rec.get("presence_refined")),
        "expires_at": rec.get("last_access", 0) + store.settings.retention_minutes * 60,
    }


def public_job(job: dict) -> dict:
    return {k: job.get(k) for k in (
        "id", "upload_id", "instrument", "mode", "quality", "state", "stage_text",
        "stage_progress", "detail", "error", "cached", "created_at", "updated_at", "preview_until_s",
        "streaming", "measures",
    )}


manager = JobManager()
