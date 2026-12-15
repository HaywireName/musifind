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

def isolate(path, instrument, cache_dir, progress=None, quality="standard", on_preview=None):
    if os.environ.get("STUB_FAIL_SEPARATION"):
        raise SeparationError("The piano could not be isolated reliably.")
    os.makedirs(cache_dir, exist_ok=True)
    stem = os.path.join(cache_dir, f"{instrument}.wav")
    shutil.copy(path, stem)
    if on_preview and os.environ.get("STUB_PREVIEW"):
        on_preview({"instrument": instrument, "stem_wav": stem, "model": "stub", "confidence": 0.5,
                    "reliable": True, "warnings": [], "preview_until_s": 1.5, "preview_mix_wav": path})
        import glob, time
        results = os.path.join(os.path.dirname(cache_dir), "results", "*-preview.json")
        end = time.time() + 10
        while not glob.glob(results) and time.time() < end:
            time.sleep(0.05)
    for f in (0.0, 0.5, 1.0):
        progress and progress(f, "stub")
    return {"instrument": instrument, "stem_wav": stem, "model": "stub", "confidence": 0.5, "reliable": True, "warnings": []}
