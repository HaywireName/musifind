"""Runtime configuration, read once from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _default_workers() -> int:
    return max(2, min(4, (os.cpu_count() or 2) // 2))


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("MUSIFIND_DATA_DIR", "./data")).resolve())
    # Upload limits
    max_upload_mb: int = field(default_factory=lambda: _int("MUSIFIND_MAX_UPLOAD_MB", 40))
    max_duration_s: int = field(default_factory=lambda: _int("MUSIFIND_MAX_DURATION_S", 600))
    min_duration_s: float = 1.0
    # Retention: uploads and all derived files are deleted this long after last access.
    retention_minutes: int = field(default_factory=lambda: _int("MUSIFIND_RETENTION_MINUTES", 60))
    cleanup_interval_s: int = field(default_factory=lambda: _int("MUSIFIND_CLEANUP_INTERVAL_S", 300))
    # Rate limiting (per client IP)
    uploads_per_window: int = field(default_factory=lambda: _int("MUSIFIND_UPLOADS_PER_WINDOW", 10))
    jobs_per_window: int = field(default_factory=lambda: _int("MUSIFIND_JOBS_PER_WINDOW", 30))
    rate_window_s: int = field(default_factory=lambda: _int("MUSIFIND_RATE_WINDOW_S", 600))
    # CORS: the frontend origin(s), comma separated. Empty means same-origin only.
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip() for o in os.environ.get("MUSIFIND_CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()
        )
    )
    # Where the separation / transcription packages live if they are not pip-installed.
    pipeline_paths: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            str(Path(p).resolve()) for p in os.environ.get("MUSIFIND_PIPELINE_PATH", "").split(os.pathsep) if p
        )
    )
    # Start separating right after upload, while the user picks an instrument (one
    # BS-RoFormer run serves guitar, piano and drums). Cancelled when other work needs the CPU.
    prefetch: bool = field(default_factory=lambda: os.environ.get("MUSIFIND_PREFETCH", "1").strip().lower() not in ("0", "false", "no"))
    # Show the start of the score while the rest of the song is still being separated.
    early_preview: bool = field(default_factory=lambda: os.environ.get("MUSIFIND_EARLY_PREVIEW", "1").strip().lower() not in ("0", "false", "no"))
    # Streaming score: transcribe bar-aligned segments as soon as their audio is separated
    # (needs musifind_transcribe.stream; falls back to the early preview flow without it).
    streaming: bool = field(default_factory=lambda: os.environ.get("MUSIFIND_STREAMING", "1").strip().lower() not in ("0", "false", "no"))
    transcribe_workers: int = field(default_factory=lambda: max(1, _int("MUSIFIND_TRANSCRIBE_WORKERS", _default_workers())))
    segment_seconds: float = field(default_factory=lambda: _float("MUSIFIND_SEGMENT_S", 8.0))
    # POST /focus is sent while the user scrolls; generous but bounded.
    focus_per_window: int = field(default_factory=lambda: _int("MUSIFIND_FOCUS_PER_WINDOW", 2000))
    # Results / separation / beat grid cached by audio SHA-256, dropped when unused this long.
    cache_retention_hours: float = field(default_factory=lambda: _float("MUSIFIND_CACHE_RETENTION_HOURS", 24))
    # Directory with the built frontend to serve (optional).
    frontend_dist: str = field(default_factory=lambda: os.environ.get("MUSIFIND_FRONTEND_DIST", ""))

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def cache_root(self) -> Path:
        return self.data_dir / "cache"


settings = Settings()
