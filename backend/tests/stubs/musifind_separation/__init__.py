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

def isolate(path, instrument, cache_dir, progress=None, quality="standard"):
    if os.environ.get("STUB_FAIL_SEPARATION"):
        raise SeparationError("The piano could not be isolated reliably.")
    os.makedirs(cache_dir, exist_ok=True)
    stem = os.path.join(cache_dir, f"{instrument}.wav")
    shutil.copy(path, stem)
    for f in (0.0, 0.5, 1.0):
        progress and progress(f, "stub")
    return {"instrument": instrument, "stem_wav": stem, "model": "stub", "confidence": 0.5, "reliable": True, "warnings": []}
