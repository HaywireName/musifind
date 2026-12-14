"""Asynchronous processing jobs.

Model inference is CPU/GPU heavy, so it runs on a dedicated worker thread fed by a
priority queue (instrument detection first, then transcription requests in order).
HTTP handlers only enqueue work and read state, so they never block on inference.
State changes are persisted to disk and pushed to subscribers (server-sent events).

Job lifecycle:  queued -> separating -> transcribing -> rendering -> completed
                (any stage) -> failed
Upload lifecycle: uploaded -> analyzing -> ready | analysis_failed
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
            try:
                if kind == "analyze":
                    self._analyze(upload_id)
                else:
                    self._transcribe(upload_id, job_id)
            except Exception:  # noqa: BLE001 - the worker must survive any job
                log.error("worker crashed on %s %s\n%s", kind, upload_id, traceback.format_exc())
            finally:
                with self._lock:
                    still = any(
                        it and it[1] == upload_id for _, _, it in list(self._q.queue)
                    )
                    if not still:
                        self._active.discard(upload_id)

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

        try:
            t = time.time()
            self._set_job(job, state="separating", stage_progress=None, detail=None)
            iso = pipeline.isolate(mix, inst, d / "separation", quality, progress_for("separating"))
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
        "stage_progress", "detail", "error", "cached", "created_at", "updated_at",
    )}


manager = JobManager()
