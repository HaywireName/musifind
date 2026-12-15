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
    `preview_until_s` on the job says how far the preview reaches.
"""
from __future__ import annotations

import asyncio
import itertools
import logging
import queue
import threading
import time
import traceback
from typing import Any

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
        if store.load_result(upload_id, key) is not None:
            # Same instrument and settings were already processed for this upload: reuse.
            job.update(state="completed", stage_text=STAGE_TEXT["completed"], cached=True)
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

        def run() -> None:
            t0 = time.time()
            try:
                done = pipeline.prefetch(d / "audio.wav", d / "separation", cancel=cancel.is_set)
                log.info("prefetch %s %s in %.1fs", upload_id, "done" if done else "stopped", time.time() - t0)
            except Exception:  # noqa: BLE001 - prefetch is an optimisation only
                log.warning("prefetch failed for %s\n%s", upload_id, traceback.format_exc())
            finally:
                with self._lock:
                    if self._prefetch and self._prefetch["cancel"] is cancel:
                        self._prefetch = None

        t = threading.Thread(target=run, name=f"musifind-prefetch-{upload_id[:8]}", daemon=True)
        with self._lock:
            self._prefetch = {"upload_id": upload_id, "cancel": cancel, "thread": t}
        t.start()

    def cancel_prefetch(self, upload_id: str | None = None, *, keep: str | None = None,
                        wait: bool = False) -> None:
        """Stop the background prefetch (only for upload_id if given; never for keep)."""
        with self._lock:
            pf = self._prefetch
            if not pf or (upload_id and pf["upload_id"] != upload_id) or (keep and pf["upload_id"] == keep):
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
        t0 = time.time()
        try:
            presence = pipeline.analyze_presence(d / "audio.wav", d / "separation")
            self._set_upload(
                upload_id, status="ready", presence=presence,
                presence_error=None, timings={**rec.get("timings", {}), "presence_s": round(time.time() - t0, 2)},
            )
        except pipeline.PipelineError as e:
            # Detection is advisory: the user can still pick any instrument.
            self._set_upload(upload_id, status="ready", presence=None, presence_error=e.user_message)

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
                self._save_preview(job, upload_id, iso, res, {"until_s": until_s}, t0)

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

    def _save_preview(self, job: dict, upload_id: str, iso: Any, res: dict, preview: dict, t0: float) -> None:
        inst = job["instrument"]
        store.save_result(upload_id, preview_key(job["result_key"]), {
            "instrument": inst, "mode": job["mode"], "quality": job["quality"],
            "is_simulated": bool(res.get("is_simulated", False)),
            "isolation": pipeline.isolation_summary(iso),
            "transcription": {k: v for k, v in res.items() if k not in ("musicxml", "musicxml_tab")},
            "musicxml": res.get("musicxml"),
            "musicxml_tab": res.get("musicxml_tab") if inst == "guitar" else None,
            "stem_preview": False,
            "preview": preview,
            "timings": {"preview_transcription_s": round(time.time() - t0, 2)},
            "created_at": time.time(),
        })
        with self._job_lock:
            if job["state"] == "separating":
                self._set_job(job, preview_until_s=preview["until_s"], preview_draft=bool(preview.get("draft")))

    def _guitar_draft(self, job: dict, upload_id: str, progress) -> bool:
        """Quick guitar draft (fast separation model + the same transcriber), shown as a
        preview while the accurate separation runs. The first 30 s come first.
        Returns True when a full-song draft score was stored."""
        d = store.upload_dir(upload_id)
        mix, mode, inst = d / "audio.wav", job["mode"], job["instrument"]

        def score(iso: Any, mix_wav, preview: dict) -> None:
            t0 = time.time()
            try:
                with self._transcribe_lock:
                    res = pipeline.transcribe(inst, iso, mix_wav, mode, lambda f, m="": None)
                pipeline.validate_musicxml(res.get("musicxml"), what="score")
                pipeline.validate_musicxml(res.get("musicxml_tab"), what="guitar tablature")
            except pipeline.PipelineError as e:
                log.info("guitar draft skipped for %s: %s", job["id"], e.user_message)
                return
            self._save_preview(job, upload_id, iso, res, preview, t0)

        def on_first(iso: Any) -> None:
            info = pipeline.preview_info(iso)
            if info:
                progress(None, "Writing the quick draft of the first 30 seconds")
                score(iso, info[1], {"until_s": info[0], "draft": True})

        t = time.time()
        try:
            with pipeline.hold_main_model():  # a running prefetch waits; the draft gets the CPU
                iso = pipeline.draft_isolate(mix, inst, d / "separation",
                                             lambda f, m="": progress(None, m or "Quick draft"),
                                             on_preview=on_first)
                if pipeline.isolation_summary(iso).get("status") == "not_detected":
                    return False  # let the accurate model decide whether there is a guitar
                progress(None, "Writing the quick draft score")
                score(iso, mix, {"until_s": float(_as_float(pipeline._as_dict(iso).get("duration_s")) or 0), "draft": True, "full": True})
        except pipeline.PipelineError as e:
            log.info("guitar draft failed for %s: %s", job["id"], e.user_message)
            return False
        except Exception:  # noqa: BLE001 - the draft is an optimisation only
            log.warning("guitar draft failed for %s\n%s", job["id"], traceback.format_exc())
            return False
        log.info("guitar draft for %s in %.1fs", job["id"], time.time() - t)
        return bool(job.get("preview_draft")) and (job.get("preview_until_s") or 0) >= (
            _as_float(pipeline._as_dict(iso).get("duration_s")) or 0) - 0.5

    def _transcribe(self, upload_id: str, job_id: str) -> None:
        job = store.get_job(upload_id, job_id)
        if job is None or job["state"] != "queued":
            return
        d = store.upload_dir(upload_id)
        mix = d / "audio.wav"
        inst, mode, quality = job["instrument"], job["mode"], job["quality"]
        timings: dict[str, float] = {}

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

        # A prefetch of this upload at the default quality is the very run this job needs:
        # keep it and join it. Anything else would only compete for the processor.
        self.cancel_prefetch(keep=upload_id if quality == "standard" else None)
        try:
            t = time.time()
            self._set_job(job, state="separating", stage_progress=None, detail=None)
            drafted = False
            if (settings.guitar_draft and inst == "guitar" and quality == "standard"
                    and pipeline.draft_available(inst)
                    and not pipeline.isolation_cached(mix, inst, d / "separation", quality)):
                drafted = self._guitar_draft(job, upload_id, progress_for("separating"))
                timings["draft_s"] = round(time.time() - t, 2)
            # Partial previews of the accurate run would be shorter than a full-song draft.
            on_preview, close_preview = (self._preview_handler(job, upload_id, mode)
                                         if settings.early_preview and not drafted else (None, lambda: None))
            try:
                iso = pipeline.isolate(mix, inst, d / "separation", quality, progress_for("separating"),
                                       on_preview=on_preview)
            finally:
                close_preview()
            timings["separation_s"] = round(time.time() - t, 2)
            summary = pipeline.isolation_summary(iso)
            stem = pipeline.stem_path(iso)
            refined = pipeline.refined_presence(iso)
            if refined:
                # The full separation gives a better presence estimate than the upload-time scan.
                self._set_upload(upload_id, presence=refined, presence_refined=True)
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
            store.save_result(upload_id, job["result_key"], result)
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
        "preview_draft",
    )}


def _as_float(v: Any) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


manager = JobManager()
