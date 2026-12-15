"""MusiFind source separation: isolate guitar, piano or drums from a recording.

    from musifind_separation import analyze_presence, isolate, SeparationError
    presence = analyze_presence("song.mp3", cache_dir="/tmp/mf")
    res = isolate("song.mp3", "guitar", cache_dir="/tmp/mf",
                  quality="standard", progress=lambda f, msg: print(f, msg))
    res.stem_wav, res.confidence, res.reliable, res.warnings
"""
from .errors import SeparationError
from .audio import AudioError, AudioInfo, probe
from .separate import INSTRUMENTS, QUALITY, IsolationResult, isolate, prefetch, get_model
from .presence import analyze_presence
from .fast_guitar import draft_isolate, hold_main_model, is_cached

__all__ = ["SeparationError", "AudioError", "AudioInfo", "probe", "INSTRUMENTS", "QUALITY",
           "IsolationResult", "isolate", "prefetch", "analyze_presence", "get_model", "preload", "compute_info",
           "draft_isolate", "hold_main_model", "is_cached"]
__version__ = "0.1.0"


def preload():
    """Load the models into memory (call once at worker start to avoid a cold first job).

    BS-RoFormer SW is the default ("standard") model, so it is loaded first; the Demucs
    models serve presence detection, the backup check and quality="fast".
    """
    import logging
    from . import device, roformer
    logging.getLogger("musifind_separation").info("Separation compute: %s", device.describe())
    roformer.preload()
    get_model("htdemucs_6s")
    get_model("htdemucs_ft", 0)
    try:  # guitar backup (small); optional, isolate() falls back to htdemucs_6s without it
        from . import guitar_roformer
        guitar_roformer.preload()
    except Exception:  # noqa: BLE001
        pass


def compute_info() -> dict:
    """Device/precision separation runs with, e.g. for a health endpoint."""
    from . import device
    return device.describe()
