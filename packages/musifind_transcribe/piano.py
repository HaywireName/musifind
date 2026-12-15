"""Piano notation: quantized note events -> a readable grand-staff score.

This is the one place where piano-specific music theory lives. `notate` is used both by
core.transcribe (real audio) and by eval_piano (ground-truth benchmark), so anything
measured by the benchmark is exactly what users get.

Stages (each replaceable on its own):
    1. quantize      seconds -> written positions (start_t, dur_t in pquant.TPQ ticks per
                     quarter: 32nds and triplets; start_q/dur_q stay in 16ths)
    2. cleanup       same-pitch overlaps, transcriber junk
    4b. durations    written lengths, per hand (needs the staff split)
    3. key/spelling  key signature + per-note (step, alter, octave)
    4. staff split   which hand / staff each note goes on
    5. voices        voices inside each staff (writer allocates by default)
    6. write         MusicXML
"""
from __future__ import annotations

from . import rhythm, musicxml, pquant, spelling, hands
from .musicxml import Head, LOW_CONF_COLOR

LOW_CONF = 0.4


def _merge_overlaps(notes):
    from .core import _merge_overlaps as m
    return m(notes)


def quantize(notes, grid, phase, bpb):
    """Stage 1. Returns (bar0 = grid index of bar 1 beat 1, beat_div = per-beat subdivision)."""
    return pquant.quantize(notes, grid, phase, bpb)


def cleanup(notes, bpb):
    """Stage 2."""
    return pquant.merge_overlaps(notes)


def durations(notes, bpb, beat_div):
    """Stage 4b: written note lengths (uses n.staff: a note usually lasts until the next
    note in the same hand)."""
    pquant.durations(notes, beat_div)


def key_and_spelling(notes, bpb, context=None):
    """Stage 3. Returns key dict; sets n.spelled = (step, alter, octave) on every note.
    Local keys + line-of-fifths spelling, see spelling.py."""
    return spelling.key_and_spelling(notes, bpb, context=context)


def split_staves(notes, bpb):
    """Stage 4. Sets n.staff = 1 (treble, right hand) or 2 (bass, left hand)."""
    hands.split_staves(notes)
    return "Each chord is divided between the hands so both stay within reach and close to " \
           "what they just played (a hand-tracking estimate, not fingering)."


def _head(n):
    low = n.confidence < LOW_CONF
    return Head(pitch=n.pitch, low_conf=low, color=LOW_CONF_COLOR if low else None,
                spelled=getattr(n, "spelled", None))


def notate(notes, grid, phase, bpb, tempo, pedal=(), source_note="", title="MusiFind transcription",
           context=None):
    """Run all stages. `notes` are NoteEvents with onset/offset in seconds (start_q is
    recomputed here). pedal: list of {start, end} in seconds (start_q/end_q are set)."""
    bar0, beat_div = quantize(notes, grid, phase, bpb)
    notes = cleanup(notes, bpb)
    key = key_and_spelling(notes, bpb, context=context)   # context: shared song key (ctx.key)
    hand_split = split_staves(notes, bpb)
    durations(notes, bpb, beat_div)
    T = pquant.TPQ   # noqa: N806
    for p in pedal:   # pedal marks: on the 16th grid, in score ticks
        p["start_q"] = max(0, int(round((rhythm.time_to_beat(p["start"], grid) - bar0) * rhythm.SUBDIV)))
        p["end_q"] = max(p["start_q"] + 1,
                         int(round((rhythm.time_to_beat(p["end"], grid) - bar0) * rhythm.SUBDIV)))
    pedal_t = [{"start_q": p["start_q"] * pquant.SIXTEENTH, "end_q": p["end_q"] * pquant.SIXTEENTH}
               for p in pedal]
    rh = [(n.start_t, n.dur_t, _head(n)) for n in notes if n.staff == 1]
    lh = [(n.start_t, n.dur_t, _head(n)) for n in notes if n.staff == 2]
    from .core import _pedal_directions
    xml, rep = musicxml.write_score(
        beats=bpb, title=title, part_name="Piano", abbreviation="Pno.",
        staves=[{"clef": ("G", 2, 0), "kind": "pitched", "chords": musicxml.build_chords(rh, legato_fill=pquant.LEGATO_FILL)},
                {"clef": ("F", 4, 0), "kind": "pitched", "chords": musicxml.build_chords(lh, legato_fill=pquant.LEGATO_FILL),
                 "directions": _pedal_directions(pedal_t)}],
        fifths=key["fifths"], tempo_bpm=tempo, source_note=source_note, divisions=T)
    return {"musicxml": xml, "notes": notes, "key": key, "bar0": bar0,
            "notation_report": rep, "hand_split": hand_split, "guesses": []}
