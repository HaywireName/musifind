"""TEST STUB ONLY: returns fixed fixture scores so API plumbing and rendering can be
tested without the real transcription package. Never used in production."""
import os
from pathlib import Path

XML = '<?xml version="1.0"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>X</part-name></score-part></part-list><part id="P1"><measure number="1"><note><rest/><duration>4</duration></note></measure></part></score-partwise>'
calls = []


def _fx(name):
    d = os.environ.get("STUB_FIXTURES")
    return (Path(d) / name).read_text() if d else XML


def transcribe(instrument, isolation, mix_wav, progress=None, mode="standard"):
    calls.append(instrument)
    progress and progress(1.0, "done")
    score = {"guitar": "guitar_score.musicxml", "piano": "piano.musicxml", "drums": "drums.musicxml"}[instrument]
    return {"instrument": instrument, "notes": [], "is_simulated": True,
            "musicxml": _fx(score), "musicxml_tab": _fx("guitar_tab.musicxml") if instrument == "guitar" else None,
            "overall_harmony": [{"start": 0.0, "end": 2.0, "chord": "C"}, {"start": 2.0, "end": 4.0, "chord": "G"}]}
