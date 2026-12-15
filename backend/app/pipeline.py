"""Adapter between the job worker and the processing packages.

Separation (`musifind_separation`) and transcription (`musifind_transcription`) are
separate packages. This module is the only place that imports them, so the web app keeps
working (with an honest "processing service unavailable" error) when they are missing,
and either package can be swapped without touching the API.
"""
from __future__ import annotations

import importlib
import inspect
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable

from .config import settings

INSTRUMENTS = ("guitar", "piano", "drums")
MODES = ("standard", "sensitive")
QUALITIES = ("standard", "high", "fast")  # high = overlapping chunks (slowest, best); fast = Demucs, more bleed

Progress = Callable[[float | None, str], None]


class PipelineError(Exception):
    """A failure with a message that is safe to show to the user."""

    def __init__(self, user_message: str, *, code: str = "processing_failed", retryable: bool = True):
        super().__init__(user_message)
        self.user_message = user_message
        self.code = code
        self.retryable = retryable


for p in settings.pipeline_paths:
    if p not in sys.path:
        sys.path.insert(0, p)


_ALIASES = {
    "musifind_separation": ("musifind_separation",),
    "musifind_transcription": ("musifind_transcription", "musifind_transcribe"),
}


def _load(name: str):
    last: Exception | None = None
    for mod in _ALIASES.get(name, (name,)):
        try:
            return importlib.import_module(mod)
        except ImportError as e:
            last = e
    raise PipelineError(
        f"The {name.split('_')[-1]} service is not installed on this server.",
        code="service_unavailable", retryable=False,
    ) from last


def _call(fn: Callable, *args, **kwargs):
    """Call fn passing only the keyword arguments it accepts."""
    try:
        params = inspect.signature(fn).parameters
        if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
            kwargs = {k: v for k, v in kwargs.items() if k in params}
    except (TypeError, ValueError):
        pass
    return fn(*args, **kwargs)


def _user_message(exc: BaseException) -> str | None:
    for attr in ("user_message", "message"):
        v = getattr(exc, attr, None)
        if isinstance(v, str) and v:
            return v
    return None


def _as_dict(obj: Any) -> dict:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if is_dataclass(obj):
        return asdict(obj)
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return {k: v for k, v in vars(obj).items() if not k.startswith("_")}


def preload() -> None:
    """Load models once when the worker starts so the first job doesn't pay for it."""
    for name in ("musifind_separation", "musifind_transcription"):
        try:
            mod = _load(name)
        except PipelineError:
            continue
        fn = getattr(mod, "preload", None)
        if callable(fn):
            fn()


def compute_info() -> dict | None:
    """Device and precision separation runs on ("cuda"/"mps"/"cpu"), so a deployment can
    confirm the GPU is in use. None when the separation package has no such report."""
    try:
        fn = getattr(_load("musifind_separation"), "compute_info", None)
        if not callable(fn):
            return None
        d = fn()
        return {k: d.get(k) for k in ("device", "precision", "warning") if d.get(k) is not None}
    except Exception:  # noqa: BLE001 - health must not fail on this
        return None


def analyze_presence(audio_wav: Path, cache_dir: Path) -> dict:
    mod = _load("musifind_separation")
    try:
        res = _call(mod.analyze_presence, str(audio_wav), cache_dir=str(cache_dir))
    except Exception as e:  # noqa: BLE001 - convert any package failure into a user-safe error
        raise PipelineError(_user_message(e) or "Instrument detection failed.", code="presence_failed") from e
    out = {}
    raw = _as_dict(res)
    raw = raw.get("instruments", raw)
    for inst in INSTRUMENTS:
        v = raw.get(inst)
        v = _as_dict(v) if not isinstance(v, (int, float)) else {"probability": float(v)}
        prob = v.get("probability", v.get("estimate"))
        out[inst] = {
            "probability": None if prob is None else max(0.0, min(1.0, float(prob))),
            "confidence": v.get("confidence"),
            "method": v.get("method"),
        }
    return out


def isolate(audio_wav: Path, instrument: str, cache_dir: Path, quality: str, progress: Progress,
            on_preview: Callable[[Any], None] | None = None):
    mod = _load("musifind_separation")
    try:
        kw = {"on_preview": on_preview} if on_preview else {}
        return _call(
            mod.isolate, str(audio_wav), instrument, cache_dir=str(cache_dir),
            quality=quality, progress=lambda f, m="": progress(f, m), **kw,
        )
    except Exception as e:  # noqa: BLE001
        raise PipelineError(
            _user_message(e) or f"The {instrument} could not be separated from the recording.",
            code="separation_failed",
        ) from e


def draft_available(instrument: str) -> bool:
    """True when the separation package offers a quick draft for this instrument."""
    if instrument != "guitar":
        return False
    try:
        return callable(getattr(_load("musifind_separation"), "draft_isolate", None))
    except PipelineError:
        return False


def isolation_cached(audio_wav: Path, instrument: str, cache_dir: Path, quality: str) -> bool:
    try:
        fn = getattr(_load("musifind_separation"), "is_cached", None)
        return bool(callable(fn) and fn(str(audio_wav), instrument, str(cache_dir), quality))
    except Exception:  # noqa: BLE001 - only an optimisation hint
        return False


def hold_main_model():
    """Context manager pausing a running main-model separation while the draft runs."""
    import contextlib
    try:
        fn = getattr(_load("musifind_separation"), "hold_main_model", None)
    except PipelineError:
        fn = None
    return fn() if callable(fn) else contextlib.nullcontext()


def draft_isolate(audio_wav: Path, instrument: str, cache_dir: Path, progress: Progress,
                  on_preview: Callable[[Any], None] | None = None):
    mod = _load("musifind_separation")
    try:
        return _call(mod.draft_isolate, str(audio_wav), instrument, cache_dir=str(cache_dir),
                     progress=lambda f, m="": progress(f, m), on_preview=on_preview)
    except Exception as e:  # noqa: BLE001
        raise PipelineError(_user_message(e) or "The quick draft failed.", code="draft_failed") from e


def prefetch(audio_wav: Path, cache_dir: Path, cancel: Callable[[], bool]) -> bool:
    """Separate ahead of time (all stems), if the separation package supports it."""
    try:
        mod = _load("musifind_separation")
    except PipelineError:
        return False
    fn = getattr(mod, "prefetch", None)
    if not callable(fn):
        return False
    return bool(_call(fn, str(audio_wav), cache_dir=str(cache_dir), cancel=cancel))


def preview_info(iso: Any) -> tuple[float, Path] | None:
    """(seconds covered, matching mix slice) for an early partial isolation, else None."""
    d = _as_dict(iso)
    if d.get("preview_until_s") and d.get("preview_mix_wav"):
        return float(d["preview_until_s"]), Path(d["preview_mix_wav"])
    return None


def isolation_summary(iso: Any) -> dict:
    """Provenance and quality facts about the stem, safe to send to the client."""
    d = _as_dict(iso)
    return {
        "instrument": d.get("instrument"),
        "status": d.get("status"),
        "model": d.get("model") or d.get("model_name") or d.get("backend"),
        "confidence": d.get("confidence"),
        "reliable": d.get("reliable"),
        "warnings": list(d.get("warnings") or []),
        "metrics": {k: v for k, v in (d.get("metrics") or {}).items() if isinstance(v, (int, float, str, bool))},
    }


def refined_presence(iso: Any) -> dict | None:
    raw = _as_dict(iso).get("presence_refined")
    if not raw:
        return None
    raw = raw.get("instruments", raw)
    out = {}
    for inst in INSTRUMENTS:
        v = raw.get(inst)
        if not isinstance(v, dict):
            return None
        prob = v.get("probability", v.get("estimate"))
        out[inst] = {"probability": None if prob is None else float(prob), "confidence": v.get("confidence"), "method": v.get("method")}
    return out


def stem_path(iso: Any) -> Path | None:
    d = _as_dict(iso)
    p = d.get("stem_wav") or d.get("stem_path")
    return Path(p) if p else None


def transcribe(instrument: str, iso: Any, mix_wav: Path, mode: str, progress: Progress) -> dict:
    mod = _load("musifind_transcription")
    try:
        res = _call(mod.transcribe, instrument, iso, str(mix_wav), progress=lambda f, m="": progress(f, m), mode=mode)
    except Exception as e:  # noqa: BLE001
        raise PipelineError(
            _user_message(e) or f"The {instrument} part could not be transcribed reliably.",
            code="transcription_failed",
        ) from e
    res = _as_dict(res)
    if res.get("instrument") not in (None, instrument):
        raise PipelineError("Internal error: the transcription is for a different instrument.", code="provenance_mismatch")
    return res


def validate_musicxml(xml: str | None, *, what: str) -> None:
    if not xml:
        raise PipelineError(f"No {what} was produced.", code="notation_failed")
    try:
        root = ET.fromstring(xml.encode() if isinstance(xml, str) else xml)
    except ET.ParseError as e:
        raise PipelineError(f"The generated {what} was not valid MusicXML.", code="notation_failed") from e
    if root.tag not in ("score-partwise", "score-timewise"):
        raise PipelineError(f"The generated {what} was not a MusicXML score.", code="notation_failed")
