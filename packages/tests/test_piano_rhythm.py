"""Piano rhythm notation without audio. Run: python -m pytest -q tests/test_piano_rhythm.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from musifind_transcribe import piano  # noqa: E402
from musifind_transcribe.events import NoteEvent  # noqa: E402
from tests.check_musicxml import check  # noqa: E402

BEAT = 0.5  # 120 BPM


def _ev(q, dur_q, p, art=1.0):
    on = 1.0 + q * BEAT
    return NoteEvent(onset=on, offset=on + dur_q * BEAT * art, pitch=p, velocity=64,
                     confidence=0.8, source="t")


def _notate(notes):
    grid = 1.0 + BEAT * np.arange(-8, 40)
    return piano.notate(notes, grid, 0, 4, 120.0)   # grid index 8 = q 0 = bar 1


def _valid(xml):
    with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=False) as f:
        f.write(xml)
    try:
        _, errs = check(f.name)
        assert not errs, errs
    finally:
        os.unlink(f.name)


def test_triplet_figure_gets_a_triplet():
    notes = [_ev(q, 1 / 3, 72) for q in (0, 1 / 3, 2 / 3, 1, 4 / 3, 5 / 3)] + [_ev(2, 2, 72)]
    res = _notate(notes)
    assert "<time-modification>" in res["musicxml"] and "<tuplet" in res["musicxml"]
    _valid(res["musicxml"])


def test_early_release_is_written_as_full_value():
    # quarters released at 80% are still quarters (no 16th rests between them)
    notes = [_ev(q, 1, 67, art=0.8) for q in range(4)] + [_ev(0, 4, 48)]
    res = _notate(notes)
    t = res["musicxml"]
    rh = [n for n in res["notes"] if n.pitch == 67]
    assert all(n.dur_t == n.dur_t // 1 and n.dur_t == 24 for n in rh)
    _valid(t)
