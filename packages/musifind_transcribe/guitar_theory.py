"""Guitar-specific music-theory post-processing: from raw model notes to the most likely
written guitar part.

Called from core.transcribe for guitar only, in this order:

    notes = clean_notes(notes, removed, ctx)          # before quantization (seconds)
    bar0, info = quantize(notes, grid, phase, bpb)    # sets start_q / dur_q (16ths)
    tab.assign_frets(notes)                           # string / fret (tab.py)

`ctx` is the shared MusicalContext (context.py, key/chords/beats from the full mix) when
available, else None. Every step here only removes, moves or re-spells what the guitar
model already heard; nothing invents notes. Each rule was kept only if it improved the
score-level evaluation (packages/eval_guitar/score_eval.py) on held-out GuitarSet tracks.
"""
from __future__ import annotations

from . import rhythm, guitar_rhythm  # noqa: F401


def clean_notes(notes, removed, ctx=None):
    """Remove notes that are very unlikely to be real played guitar notes."""
    return notes


def quantize(notes, grid, phase, beats_per_bar):
    """Place notes on the written rhythm grid. Returns (bar0, info dict).
    See guitar_rhythm.py (strum grouping, grid offset, metrical prior)."""
    return guitar_rhythm.quantize(notes, grid, phase, beats_per_bar)
