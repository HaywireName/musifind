"""Hand/staff split without audio. Run: python -m pytest -q tests/test_piano_hands.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from musifind_transcribe import hands  # noqa: E402
from musifind_transcribe.events import NoteEvent  # noqa: E402


def _n(q, d, p):
    n = NoteEvent(onset=q / 8, offset=(q + d) / 8, pitch=p, velocity=64, confidence=0.8, source="t")
    n.start_q, n.dur_q = q, d
    return n


def test_melody_around_middle_c_stays_in_right_hand():
    # RH melody wanders B3..E4 over a LH bass in octave 2: the melody must not flip staves
    mel = [_n(4 * i, 4, p) for i, p in enumerate([60, 59, 62, 64, 60, 59, 57, 60])]
    bass = [_n(16 * i, 16, p) for i, p in enumerate([36, 43])]
    hands.split_staves(mel + bass)
    assert all(n.staff == 1 for n in mel)
    assert all(n.staff == 2 for n in bass)


def test_wide_chord_is_split_between_hands():
    chord = [_n(0, 8, p) for p in (40, 47, 64, 67, 72)]
    hands.split_staves(chord)
    assert [n.staff for n in chord] == [2, 2, 1, 1, 1]
