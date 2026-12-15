"""MusiFind source separation: isolate guitar, piano or drums from a recording.

    from musifind_separation import analyze_presence, isolate, SeparationError
    presence = analyze_presence("song.mp3", cache_dir="/tmp/mf")
    res = isolate("song.mp3", "guitar", cache_dir="/tmp/mf",
                  quality="standard", progress=lambda f, msg: print(f, msg))
    res.stem_wav, res.confidence, res.reliable, res.warnings
"""
from .errors import SeparationError
from .audio import AudioError, AudioInfo, probe
from .separate import INSTRUMENTS, QUALITY, IsolationResult, isolate, get_model
from .presence import analyze_presence

__all__ = ["SeparationError", "AudioError", "AudioInfo", "probe", "INSTRUMENTS", "QUALITY",
           "IsolationResult", "isolate", "analyze_presence", "get_model", "preload"]
__version__ = "0.1.0"


def preload():
    """Load both models into memory (call once at worker start to avoid a cold first job)."""
    get_model("htdemucs_6s")
    get_model("htdemucs_ft", 0)
    try:  # guitar backup (small); optional, isolate() falls back to htdemucs_6s without it
        from . import guitar_roformer
        guitar_roformer.preload()
    except Exception:  # noqa: BLE001
        pass
