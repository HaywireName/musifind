"""On-disk state for uploads and jobs.

Layout (one private directory per upload, deleted as a whole by the retention sweeper):

    data/uploads/<upload_id>/
        upload.json            metadata, token hash, presence analysis
        audio.wav              decoded 44.1 kHz float32 stereo (the only copy of the audio)
        jobs/<job_id>.json     one job per (instrument, mode, quality) request
        jobs/<job_id>.partial.json   latest streaming partial score of that job
        work/<job_id>/         temporary segment slices while a job runs
        results/<key>.json     transcription results of this upload (copied from the cache on a hit)

Hash cache, shared by identical audio (SHA-256 of the decoded audio.wav), expired after
settings.cache_retention_hours without use:

    data/cache/<sha256>/
        .access                touched on every use (its mtime is the last access)
        separation/            cache owned by the separation package
        grid.json              beat/bar grid of the full mix
        presence.json          instrument detection
        results/<key>.json     final results (+ <key>-stem.mp3)

A cache entry is only reachable through an upload whose own audio has that hash, so a
token never gives access to anything but results for its own (identical) audio.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from .config import settings

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_lock = threading.RLock()


def new_id() -> str:
    return secrets.token_urlsafe(16)


def new_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def token_matches(token: str | None, token_hash: str) -> bool:
    if not token:
        return False
    return hmac.compare_digest(hash_token(token), token_hash)


def valid_id(value: str) -> bool:
    return bool(_ID_RE.match(value or ""))


def upload_dir(upload_id: str) -> Path:
    if not valid_id(upload_id):
        raise KeyError(upload_id)
    return settings.uploads_dir / upload_id


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=1))
    # On Windows, os.replace fails with PermissionError while another thread has the
    # target open for reading. Retry briefly instead of failing the job.
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


# ---- uploads -------------------------------------------------------------------------

def create_upload(upload_id: str, record: dict) -> None:
    d = upload_dir(upload_id)
    (d / "jobs").mkdir(parents=True, exist_ok=True)
    (d / "results").mkdir(exist_ok=True)
    record = {**record, "id": upload_id, "created_at": time.time(), "last_access": time.time()}
    with _lock:
        _write_json(d / "upload.json", record)


def get_upload(upload_id: str) -> dict | None:
    try:
        p = upload_dir(upload_id) / "upload.json"
    except KeyError:
        return None
    with _lock:
        if not p.exists():
            return None
        return _read_json(p)


def update_upload(upload_id: str, **changes: Any) -> dict:
    with _lock:
        rec = get_upload(upload_id)
        if rec is None:
            raise KeyError(upload_id)
        rec.update(changes)
        _write_json(upload_dir(upload_id) / "upload.json", rec)
        return rec


def touch_upload(upload_id: str) -> None:
    try:
        update_upload(upload_id, last_access=time.time())
    except KeyError:
        pass


def delete_upload(upload_id: str) -> None:
    with _lock:
        shutil.rmtree(upload_dir(upload_id), ignore_errors=True)


def list_upload_ids() -> list[str]:
    if not settings.uploads_dir.exists():
        return []
    return [p.name for p in settings.uploads_dir.iterdir() if p.is_dir() and valid_id(p.name)]


# ---- jobs ----------------------------------------------------------------------------

def job_path(upload_id: str, job_id: str) -> Path:
    if not valid_id(job_id):
        raise KeyError(job_id)
    return upload_dir(upload_id) / "jobs" / f"{job_id}.json"


def save_job(job: dict) -> None:
    with _lock:
        _write_json(job_path(job["upload_id"], job["id"]), job)


def get_job(upload_id: str, job_id: str) -> dict | None:
    try:
        p = job_path(upload_id, job_id)
    except KeyError:
        return None
    with _lock:
        return _read_json(p) if p.exists() else None


def result_path(upload_id: str, key: str) -> Path:
    return upload_dir(upload_id) / "results" / f"{key}.json"


def save_result(upload_id: str, key: str, result: dict) -> None:
    with _lock:
        _write_json(result_path(upload_id, key), result)


def load_result(upload_id: str, key: str) -> dict | None:
    p = result_path(upload_id, key)
    with _lock:
        return _read_json(p) if p.exists() else None


def sweep_expired(active: set[str], now: float | None = None) -> list[str]:
    """Delete uploads (audio, stems, results) not accessed within the retention window."""
    now = now or time.time()
    cutoff = now - settings.retention_minutes * 60
    removed = []
    for uid in list_upload_ids():
        rec = get_upload(uid)
        last = rec.get("last_access", 0) if rec else 0
        if rec is None or last < cutoff:
            if uid in active:  # never delete an upload while its job is running
                continue
            delete_upload(uid)
            removed.append(uid)
    return removed


# ---- streaming partials ----------------------------------------------------------------

def partial_path(upload_id: str, job_id: str) -> Path:
    if not valid_id(job_id):
        raise KeyError(job_id)
    return upload_dir(upload_id) / "jobs" / f"{job_id}.partial.json"


def save_partial(upload_id: str, job_id: str, partial: dict) -> None:
    with _lock:
        _write_json(partial_path(upload_id, job_id), partial)


def load_partial(upload_id: str, job_id: str) -> dict | None:
    try:
        p = partial_path(upload_id, job_id)
    except KeyError:
        return None
    with _lock:
        return _read_json(p) if p.exists() else None


# ---- hash cache --------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def cache_dir(sha: str) -> Path:
    """data/cache/<sha>/ (created and marked as used)."""
    if not _SHA_RE.match(sha or ""):
        raise KeyError(sha)
    d = settings.cache_root / sha
    (d / "results").mkdir(parents=True, exist_ok=True)
    touch_cache(sha)
    return d


def touch_cache(sha: str) -> None:
    try:
        p = settings.cache_root / sha / ".access"
        p.touch()
        os.utime(p, None)
    except OSError:
        pass


def _cache_file(sha: str, name: str) -> Path:
    return cache_dir(sha) / name


def load_cache_json(sha: str | None, name: str) -> dict | None:
    if not sha:
        return None
    try:
        p = _cache_file(sha, name)
    except KeyError:
        return None
    with _lock:
        try:
            return _read_json(p) if p.exists() else None
        except (OSError, ValueError):
            return None


def save_cache_json(sha: str | None, name: str, data: dict) -> None:
    if not sha:
        return
    try:
        p = _cache_file(sha, name)
    except KeyError:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        _write_json(p, data)


def cache_result_name(key: str) -> str:
    return f"results/{key}.json"


def save_cached_result(sha: str | None, key: str, result: dict, stem_mp3: Path | None = None) -> None:
    """Store a final result in the hash cache (and its stem preview, if any)."""
    if not sha:
        return
    save_cache_json(sha, cache_result_name(key), result)
    if stem_mp3 is not None and stem_mp3.exists():
        try:
            shutil.copyfile(stem_mp3, cache_dir(sha) / "results" / f"{key}-stem.mp3")
        except (OSError, KeyError):
            pass


def restore_cached_result(sha: str | None, upload_id: str, key: str) -> dict | None:
    """Copy a cached result for identical audio into this upload's results. None on a miss."""
    res = load_cache_json(sha, cache_result_name(key))
    if res is None:
        return None
    save_result(upload_id, key, res)
    mp3 = settings.cache_root / sha / "results" / f"{key}-stem.mp3"
    if mp3.exists():
        try:
            shutil.copyfile(mp3, upload_dir(upload_id) / "results" / f"{key}-stem.mp3")
        except OSError:
            pass
    return res


def sweep_cache(keep: set[str], now: float | None = None) -> list[str]:
    """Delete hash-cache entries not used within settings.cache_retention_hours.
    Entries whose hash is in `keep` (audio of an upload that still exists) are kept."""
    now = now or time.time()
    cutoff = now - settings.cache_retention_hours * 3600
    root = settings.cache_root
    if not root.exists():
        return []
    removed = []
    for d in root.iterdir():
        if not d.is_dir() or not _SHA_RE.match(d.name) or d.name in keep:
            continue
        marker = d / ".access"
        try:
            last = marker.stat().st_mtime if marker.exists() else d.stat().st_mtime
        except OSError:
            continue
        if last < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
    return removed


def live_upload_hashes() -> set[str]:
    out = set()
    for uid in list_upload_ids():
        rec = get_upload(uid)
        if rec and rec.get("sha256"):
            out.add(rec["sha256"])
    return out
