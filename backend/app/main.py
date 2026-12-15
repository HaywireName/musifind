"""MusiFind HTTP API (FastAPI).

Every upload gets a random id and a secret access token. The token is returned once, is
stored only as a SHA-256 hash, and must be sent as the `X-MusiFind-Token` header on every
request about that upload or its jobs. Tokens never appear in URLs.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import audio, store
from .config import settings
from .jobs import manager, preview_key, public_job, public_upload
from .pipeline import INSTRUMENTS, MODES, QUALITIES

log = logging.getLogger("musifind")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


# ---- rate limiting --------------------------------------------------------------------
class RateLimiter:
    def __init__(self) -> None:
        self.hits: dict[tuple[str, str], deque] = defaultdict(deque)

    def check(self, bucket: str, client: str, limit: int) -> None:
        now = time.monotonic()
        q = self.hits[(bucket, client)]
        while q and now - q[0] > settings.rate_window_s:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(429, detail={"code": "rate_limited", "message": "Too many requests. Please wait a few minutes and try again."})
        q.append(now)


limiter = RateLimiter()


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


# ---- app ------------------------------------------------------------------------------
@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    manager.start(asyncio.get_running_loop())

    async def sweeper():
        while True:
            removed = await asyncio.to_thread(store.sweep_expired, manager.active_uploads())
            if removed:
                log.info("retention: deleted %d expired upload(s)", len(removed))
            # Hash cache: kept while any upload of that audio exists, else expires after
            # cache_retention_hours without use.
            gone = await asyncio.to_thread(lambda: store.sweep_cache(store.live_upload_hashes()))
            if gone:
                log.info("retention: deleted %d unused cache entr(ies)", len(gone))
            await asyncio.sleep(settings.cleanup_interval_s)

    task = asyncio.create_task(sweeper())
    yield
    task.cancel()
    manager.stop()


app = FastAPI(title="MusiFind API", version="1.0.0", lifespan=lifespan)
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["X-MusiFind-Token", "Content-Type"],
    )


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path.startswith("/api/"):
        resp.headers.setdefault("Cache-Control", "no-store")
    return resp


def err(status: int, code: str, message: str):
    raise HTTPException(status, detail={"code": code, "message": message})


def authorize(upload_id: str, token: str | None) -> dict:
    rec = store.get_upload(upload_id)
    # Same response for "missing" and "wrong token" so ids cannot be probed.
    if rec is None or not store.token_matches(token, rec["token_hash"]):
        err(404, "not_found", "This upload does not exist or has expired.")
    store.touch_upload(upload_id)
    return rec


@app.get("/api/health")
def health():
    from . import pipeline
    status = {}
    for name in ("musifind_separation", "musifind_transcription"):
        try:
            pipeline._load(name)
            status[name] = "available"
        except pipeline.PipelineError:
            status[name] = "missing"
    return {"ok": True, "services": status, "compute": pipeline.compute_info()}


@app.get("/api/config")
def public_config():
    return {
        "max_upload_mb": settings.max_upload_mb,
        "max_duration_s": settings.max_duration_s,
        "retention_minutes": settings.retention_minutes,
        "instruments": list(INSTRUMENTS),
        "accepted": sorted(audio.ALLOWED_EXTENSIONS),
    }


@app.post("/api/uploads", status_code=201)
async def create_upload(request: Request, file: UploadFile = File(...)):
    limiter.check("upload", client_ip(request), settings.uploads_per_window)
    name = (file.filename or "audio").replace("\\", "/").rsplit("/", 1)[-1][:200]
    ext = Path(name).suffix.lower()
    if ext not in audio.ALLOWED_EXTENSIONS:
        err(415, "unsupported_type", "Please upload an MP3 file.")

    upload_id, token = store.new_id(), store.new_token()
    d = store.upload_dir(upload_id)
    d.mkdir(parents=True)
    raw = d / f"original{ext}"
    max_bytes = settings.max_upload_mb * 1024 * 1024
    size = 0
    head = b""
    try:
        with raw.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                if not head:
                    head = chunk[:16]
                size += len(chunk)
                if size > max_bytes:
                    err(413, "too_large", f"The file is larger than {settings.max_upload_mb} MB.")
                out.write(chunk)
        if size == 0:
            err(400, "empty", "The file is empty.")
        kind = audio.sniff_magic(head)
        if kind is None or kind != ext.lstrip("."):
            err(415, "unsupported_type", "This file's contents do not look like an MP3.")
        try:
            info = await asyncio.to_thread(audio.probe, raw)
            if info.duration_s < settings.min_duration_s:
                err(422, "too_short", "The recording is too short to analyze.")
            if info.duration_s > settings.max_duration_s:
                err(422, "too_long", f"Recordings are limited to {settings.max_duration_s // 60} minutes.")
            await asyncio.to_thread(audio.decode_to_wav, raw, d / "audio.wav")
            signal = await asyncio.to_thread(audio.signal_report, d / "audio.wav")
            # Hash of the decoded audio: the key of the shared result cache.
            sha = await asyncio.to_thread(store.file_sha256, d / "audio.wav")
        except audio.AudioValidationError as e:
            err(422, "invalid_audio", str(e))
    except HTTPException:
        store.delete_upload(upload_id)
        raise
    except Exception:
        store.delete_upload(upload_id)
        log.exception("upload failed")
        err(500, "upload_failed", "The upload could not be processed. Please try again.")
    finally:
        raw.unlink(missing_ok=True)  # keep only the decoded copy

    store.create_upload(upload_id, {
        "filename": name,
        "token_hash": store.hash_token(token),
        "status": "uploaded",
        "metadata": info.to_dict(),
        "signal": signal,
        "presence": None,
        "client": None,
        "sha256": sha,
    })
    manager.enqueue_analysis(upload_id)
    rec = store.get_upload(upload_id)
    return {"upload": public_upload(rec), "token": token}


@app.get("/api/uploads/{upload_id}")
def get_upload(upload_id: str, x_musifind_token: str | None = Header(default=None)):
    return {"upload": public_upload(authorize(upload_id, x_musifind_token))}


@app.delete("/api/uploads/{upload_id}", status_code=204)
def delete_upload(upload_id: str, x_musifind_token: str | None = Header(default=None)):
    authorize(upload_id, x_musifind_token)
    if upload_id in manager.active_uploads():
        err(409, "busy", "This recording is still being processed.")
    manager.cancel_prefetch(upload_id, wait=True)
    store.delete_upload(upload_id)


class TranscribeRequest(BaseModel):
    instrument: str = Field(pattern="^(guitar|piano|drums)$")
    mode: str = Field(default="standard", pattern="^(standard|sensitive)$")
    quality: str = Field(default="standard", pattern="^(standard|high|fast)$")


@app.post("/api/uploads/{upload_id}/jobs", status_code=202)
def start_job(upload_id: str, body: TranscribeRequest, request: Request,
              x_musifind_token: str | None = Header(default=None)):
    authorize(upload_id, x_musifind_token)
    limiter.check("job", client_ip(request), settings.jobs_per_window)
    assert body.instrument in INSTRUMENTS and body.mode in MODES and body.quality in QUALITIES
    job = manager.enqueue_transcription(upload_id, body.instrument, body.mode, body.quality)
    return {"job": public_job(job)}


def _job_or_404(upload_id: str, job_id: str, token: str | None) -> dict:
    authorize(upload_id, token)
    job = store.get_job(upload_id, job_id)
    if job is None:
        err(404, "not_found", "This job does not exist or has expired.")
    return job


@app.get("/api/uploads/{upload_id}/jobs/{job_id}")
def get_job(upload_id: str, job_id: str, x_musifind_token: str | None = Header(default=None)):
    return {"job": public_job(_job_or_404(upload_id, job_id, x_musifind_token))}


@app.get("/api/uploads/{upload_id}/jobs/{job_id}/result")
def get_result(upload_id: str, job_id: str, x_musifind_token: str | None = Header(default=None)):
    job = _job_or_404(upload_id, job_id, x_musifind_token)
    if job["state"] != "completed":
        err(409, "not_ready", "The result is not ready yet.")
    result = store.load_result(upload_id, job["result_key"])
    if result is None:
        err(410, "gone", "The result has expired. Please process the recording again.")
    return JSONResponse({"job": public_job(job), "result": result})


@app.get("/api/uploads/{upload_id}/jobs/{job_id}/preview")
def get_preview(upload_id: str, job_id: str, x_musifind_token: str | None = Header(default=None)):
    """The score for the part of the song separated so far, while the job is still running."""
    job = _job_or_404(upload_id, job_id, x_musifind_token)
    result = store.load_result(upload_id, preview_key(job["result_key"]))
    if result is None:
        err(404, "not_found", "No early result is available for this job.")
    return JSONResponse({"job": public_job(job), "result": result})


@app.get("/api/uploads/{upload_id}/jobs/{job_id}/partial")
def get_partial(upload_id: str, job_id: str, x_musifind_token: str | None = Header(default=None)):
    """The latest streaming score of this job (all bars, untranscribed ones marked pending)."""
    job = _job_or_404(upload_id, job_id, x_musifind_token)
    partial = store.load_partial(upload_id, job_id)
    if partial is None:
        err(404, "not_found", "No partial score is available for this job.")
    return JSONResponse({"job": public_job(job), "partial": partial})


class FocusRequest(BaseModel):
    measure: int = Field(ge=1, le=100_000, strict=True)


@app.post("/api/uploads/{upload_id}/jobs/{job_id}/focus", status_code=202)
def set_focus(upload_id: str, job_id: str, body: FocusRequest, request: Request,
              x_musifind_token: str | None = Header(default=None)):
    """The measure the user is looking at: its part of the song is processed next."""
    job = _job_or_404(upload_id, job_id, x_musifind_token)
    limiter.check("focus", client_ip(request), settings.focus_per_window)
    if job["state"] not in ("completed", "failed"):
        manager.set_focus(job_id, body.measure)
    return {"ok": True, "measure": body.measure}


@app.get("/api/uploads/{upload_id}/jobs/{job_id}/stem")
def get_stem(upload_id: str, job_id: str, x_musifind_token: str | None = Header(default=None)):
    job = _job_or_404(upload_id, job_id, x_musifind_token)
    p = store.upload_dir(upload_id) / "results" / f"{job['result_key']}-stem.mp3"
    if job["state"] != "completed" or not p.exists():
        err(404, "not_found", "No isolated audio is available for this job.")
    return FileResponse(p, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


async def _sse(key: str, snapshot, done, extra=lambda: []) -> StreamingResponse:
    q = manager.subscribe(key)  # subscribe before reading state so no change is missed
    initial = snapshot()
    more = [] if done(initial) else extra()

    async def gen():
        try:
            yield f"data: {json.dumps(initial)}\n\n"
            if done(initial):
                return
            last_rev = -1  # partials are cumulative: never send an older or repeated one
            for m in more:
                if m.get("type") == "partial":
                    last_rev = max(last_rev, m["partial"].get("revision", -1))
                yield f"data: {json.dumps(m)}\n\n"
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if msg.get("type") == "partial":
                    rev = msg["partial"].get("revision", -1)
                    if rev <= last_rev:
                        continue
                    last_rev = rev
                yield f"data: {json.dumps(msg)}\n\n"
                if done(msg):
                    return
        finally:
            manager.unsubscribe(key, q)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/api/uploads/{upload_id}/events")
async def upload_events(upload_id: str, x_musifind_token: str | None = Header(default=None)):
    authorize(upload_id, x_musifind_token)
    return await _sse(
        f"upload:{upload_id}", lambda: {"type": "upload", "upload": public_upload(store.get_upload(upload_id))},
        lambda m: m.get("type") == "upload" and m["upload"]["status"] in ("ready", "analysis_failed"),
    )


@app.get("/api/uploads/{upload_id}/jobs/{job_id}/events")
async def job_events(upload_id: str, job_id: str, x_musifind_token: str | None = Header(default=None)):
    _job_or_404(upload_id, job_id, x_musifind_token)
    def latest_partial():
        p = store.load_partial(upload_id, job_id)
        return [{"type": "partial", "partial": p}] if p else []

    return await _sse(
        f"job:{job_id}", lambda: {"type": "job", "job": public_job(store.get_job(upload_id, job_id))},
        lambda m: m.get("type") == "job" and m["job"]["state"] in ("completed", "failed"),
        latest_partial,
    )


if settings.frontend_dist and Path(settings.frontend_dist).is_dir():
    app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")
