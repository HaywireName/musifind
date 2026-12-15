"""TEST STUB ONLY: stands in for the real separation package in API tests.
It copies the input as the 'stem'; it performs no separation."""
import os, shutil

class SeparationError(Exception):
    def __init__(self, user_message):
        super().__init__(user_message); self.user_message = user_message

def analyze_presence(path, cache_dir=None):
    return {"guitar": {"probability": 0.8, "confidence": "medium", "method": "stub"},
            "piano": {"probability": 0.2, "confidence": "low", "method": "stub"},
            "drums": {"probability": 0.9, "confidence": "high", "method": "stub"}}

def prefetch(path, cache_dir, cancel=None):
    os.makedirs(cache_dir, exist_ok=True)
    open(os.path.join(cache_dir, "prefetched"), "w").close()
    return True

calls = []  # (instrument, cache_dir) per isolate() call


def _emit_segments(path, stem, cache_dir, on_segment, priority):
    """Report separated ranges like the streaming separation would: 1.5 s ranges that do
    not line up with bars, deliberately out of order (or nearest to priority() first)."""
    import time
    import soundfile as sf
    if os.environ.get("STUB_WAIT_FOCUS") and priority:
        end = time.time() + 10
        while priority() is None and time.time() < end:
            time.sleep(0.02)
    if os.environ.get("STUB_NO_SEGMENTS"):
        return
    delay = float(os.environ.get("STUB_SEP_DELAY", "0"))
    time.sleep(delay)
    y, sr = sf.read(stem, always_2d=True)
    dur = len(y) / sr
    ranges, t = [], 0.0
    while t < dur:
        ranges.append((t, min(dur, t + 1.5)))
        t += 1.5
    order = ranges[1::2][::-1] + ranges[0::2]  # non-sequential
    focus = priority() if priority else None
    if focus is not None:
        order.sort(key=lambda r: 0 if r[0] <= focus < r[1] else min(abs(r[0] - focus), abs(r[1] - focus)))
    for a, b in order:
        out = os.path.join(cache_dir, f"seg-{instrument_tag(stem)}-{a:.2f}-{b:.2f}.wav")
        bass = os.path.join(cache_dir, f"seg-bass-{a:.2f}-{b:.2f}.wav")
        sf.write(out, y[int(round(a * sr)):int(round(b * sr))], sr)
        sf.write(bass, 0.5 * y[int(round(a * sr)):int(round(b * sr))], sr)
        on_segment({"start_s": a, "end_s": b, "stem_wav": out, "mix_wav": path, "other_stems": {"bass": bass}})
        time.sleep(delay / 4)


def instrument_tag(stem):
    return os.path.splitext(os.path.basename(stem))[0]


def isolate(path, instrument, cache_dir, progress=None, quality="standard", on_preview=None,
            on_segment=None, priority=None):
    calls.append((instrument, cache_dir))
    if os.environ.get("STUB_FAIL_SEPARATION"):
        raise SeparationError("The piano could not be isolated reliably.")
    os.makedirs(cache_dir, exist_ok=True)
    stem = os.path.join(cache_dir, f"{instrument}.wav")
    shutil.copy(path, stem)
    bass = os.path.join(cache_dir, "bass.wav")
    shutil.copy(path, bass)
    if on_segment:
        _emit_segments(path, stem, cache_dir, on_segment, priority)
    if on_preview and os.environ.get("STUB_PREVIEW"):
        on_preview({"instrument": instrument, "stem_wav": stem, "model": "stub", "confidence": 0.5,
                    "reliable": True, "warnings": [], "preview_until_s": 1.5, "preview_mix_wav": path})
        import glob, time
        results = os.path.join(os.environ["MUSIFIND_DATA_DIR"], "uploads", "*", "results", "*-preview.json")
        end = time.time() + 10
        while not glob.glob(results) and time.time() < end:
            time.sleep(0.05)
    for f in (0.0, 0.5, 1.0):
        progress and progress(f, "stub")
    return {"instrument": instrument, "stem_wav": stem, "model": "stub", "confidence": 0.5, "reliable": True, "warnings": [],
            "other_stems": {"bass": bass}, "dominance_json": None}
