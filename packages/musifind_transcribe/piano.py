"""Piano notation: quantized note events -> a readable grand-staff score.

This is the one place where piano-specific music theory lives. `notate` is used both by
core.transcribe (real audio) and by eval_piano (ground-truth benchmark), so anything
measured by the benchmark is exactly what users get.

Stages (each replaceable on its own):
    1. quantize      seconds -> 16th-note grid positions (start_q, dur_q)
    2. cleanup       same-pitch overlaps, chord onsets, durations
    3. key/spelling  key signature + per-note (step, alter, octave)
    4. staff split   which hand / staff each note goes on
    5. voices        voices inside each staff (writer allocates by default)
    6. write         MusicXML
"""
from __future__ import annotations

from . import rhythm, musicxml, spelling
from .musicxml import Head, LOW_CONF_COLOR

LOW_CONF = 0.4


def _merge_overlaps(notes):
    from .core import _merge_overlaps as m
    return m(notes)


def quantize(notes, grid, phase, bpb):
    """Stage 1. Returns bar0 (grid index of bar 1, beat 1)."""
    return rhythm.quantize(notes, grid, phase, beats_per_bar=bpb)


def cleanup(notes, bpb):
    """Stage 2."""
    return _merge_overlaps(notes)


def key_and_spelling(notes, bpb, context=None):
    """Stage 3. Returns key dict; sets n.spelled = (step, alter, octave) on every note.
    Local keys + line-of-fifths spelling, see spelling.py."""
    return spelling.key_and_spelling(notes, bpb, context=context)


def split_staves(notes, bpb):
    """Stage 4. Sets n.staff = 1 (treble, right hand) or 2 (bass, left hand)."""
    for n in notes:
        n.staff = 1 if n.pitch >= 60 else 2
    return "Notes from middle C up go on the treble staff, below on the bass staff " \
           "(a simple split, not real hand tracking)."


def _head(n):
    low = n.confidence < LOW_CONF
    return Head(pitch=n.pitch, low_conf=low, color=LOW_CONF_COLOR if low else None,
                spelled=getattr(n, "spelled", None))


def notate(notes, grid, phase, bpb, tempo, pedal=(), source_note="", title="MusiFind transcription"):
    """Run all stages. `notes` are NoteEvents with onset/offset in seconds (start_q is
    recomputed here). pedal: list of {start, end} in seconds (start_q/end_q are set)."""
    bar0 = quantize(notes, grid, phase, bpb)
    notes = cleanup(notes, bpb)
    key = key_and_spelling(notes, bpb)
    hand_split = split_staves(notes, bpb)
    for p in pedal:
        p["start_q"] = max(0, int(round((rhythm.time_to_beat(p["start"], grid) - bar0) * rhythm.SUBDIV)))
        p["end_q"] = max(p["start_q"] + 1,
                         int(round((rhythm.time_to_beat(p["end"], grid) - bar0) * rhythm.SUBDIV)))
    rh = [(n.start_q, n.dur_q, _head(n)) for n in notes if n.staff == 1]
    lh = [(n.start_q, n.dur_q, _head(n)) for n in notes if n.staff == 2]
    from .core import _pedal_directions
    xml, rep = musicxml.write_score(
        beats=bpb, title=title, part_name="Piano", abbreviation="Pno.",
        staves=[{"clef": ("G", 2, 0), "kind": "pitched", "chords": musicxml.build_chords(rh, legato_fill=2)},
                {"clef": ("F", 4, 0), "kind": "pitched", "chords": musicxml.build_chords(lh, legato_fill=2),
                 "directions": _pedal_directions(list(pedal))}],
        fifths=key["fifths"], tempo_bpm=tempo, source_note=source_note)
    return {"musicxml": xml, "notes": notes, "key": key, "bar0": bar0,
            "notation_report": rep, "hand_split": hand_split, "guesses": []}
