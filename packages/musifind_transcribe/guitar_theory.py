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

import itertools

from . import guitar_rhythm

# Tuned on GuitarSet player 00 (dev), checked on players 02 and 04 + the synthetic songs (test).
CHORD_WINDOW = 0.05       # notes starting this close together are one strum / chord
RETRIGGER_IOI = 0.15      # same-pitch re-onset this soon after the previous onset ...
RETRIGGER_CONF = 0.55     # ... and this weak is the same note re-detected, not a new pluck
SHORT_DUR = 0.08          # notes shorter than this ...
SHORT_CONF = 0.45         # ... and this weak are clicks / pick noise, not notes
CLASH_MARGIN = 0.0        # semitone clash: drop the weaker if it is weaker by more than this
KEY_WINDOW = 8.0          # pitch-class context: notes within this many seconds either side
KEY_FIT = 0.1             # a pitch class with < this share of the strongest one is out of key ...
KEY_CONF = 0.5            # ... and a note of it this weak is more likely a model error


def _chords(notes, window=CHORD_WINDOW):
    """Group notes (sorted by onset) whose onsets fall within `window` of the group's first."""
    groups, cur = [], []
    for n in sorted(notes, key=lambda n: n.onset):
        if cur and n.onset - cur[0].onset > window:
            groups.append(cur)
            cur = []
        cur.append(n)
    if cur:
        groups.append(cur)
    return groups


def _merge_retriggers(notes, removed):
    """A guitar string that is still sounding is often detected again a few tens of ms
    later (the model re-fires on the decay or on the pick noise of the next strum). A weak
    same-pitch onset very soon after the previous one is merged into it (the first note is
    lengthened), so no new note is written."""
    out, last = [], {}
    for n in sorted(notes, key=lambda n: n.onset):
        p = last.get(n.pitch)
        if p is not None and n.onset - p.onset < RETRIGGER_IOI and n.confidence < RETRIGGER_CONF:
            p.offset = max(p.offset, n.offset)
            removed["merged_retriggered_duplicate"] += 1
            continue
        out.append(n)
        last[n.pitch] = n
    return out


def _drop_short_weak(notes, removed):
    """Very short AND weak detections are pick clicks or fret noise."""
    out = []
    for n in notes:
        if n.offset - n.onset < SHORT_DUR and n.confidence < SHORT_CONF:
            removed["short_weak_blip"] += 1
        else:
            out.append(n)
    return out


def _drop_semitone_clashes(notes, removed, ctx=None):
    """Two notes a semitone apart struck together almost never occur in guitar comping
    or melody (a minor-second cluster needs a stretch or two adjacent strings at odd
    frets); it is usually one real note plus a pitch error of the model. Drop the weaker."""
    drop = set()
    for g in _chords(notes):
        if len(g) < 2:
            continue
        for a, b in itertools.combinations(g, 2):
            if abs(a.pitch - b.pitch) != 1 or id(a) in drop or id(b) in drop:
                continue
            wa, wb = a.confidence, b.confidence
            if ctx is not None:
                wa *= 0.75 + 0.25 * ctx.note_prior(a.pitch, a.onset, a.offset)
                wb *= 0.75 + 0.25 * ctx.note_prior(b.pitch, b.onset, b.offset)
            weak, strong = (a, b) if wa < wb else (b, a)
            if min(wa, wb) < max(wa, wb) - CLASH_MARGIN:
                drop.add(id(weak))
    removed["semitone_clash"] += len(drop)
    return [n for n in notes if id(n) not in drop]


def _pc_weights(notes, t0, t1, skip=None):
    w = [0.0] * 12
    for n in notes:
        if n is not skip and n.onset < t1 and n.offset > t0:
            w[n.pitch % 12] += n.confidence * min(n.offset - n.onset, 1.0)
    return w


def _drop_out_of_key_weak(notes, removed, ctx=None):
    """Tonal context from the notes themselves: a weak note whose pitch class is almost
    absent from the surrounding ~16 s of the guitar part (out of the local key and of the
    chords played) is far more often a model pitch error than a real chromatic note.
    Strong out-of-key notes (blue notes, passing tones played clearly) are kept."""
    out = []
    for n in notes:
        if n.confidence >= KEY_CONF:
            out.append(n)
            continue
        if ctx is not None:
            fit = ctx.note_prior(n.pitch, n.onset, n.offset)
            bad = fit < 0.2
        else:
            w = _pc_weights(notes, n.onset - KEY_WINDOW, n.onset + KEY_WINDOW, skip=n)
            bad = max(w) > 0 and w[n.pitch % 12] < KEY_FIT * max(w)
        if bad:
            removed["weak_out_of_key"] += 1
        else:
            out.append(n)
    return out


def clean_notes(notes, removed, ctx=None):
    """Remove notes that are very unlikely to be real played guitar notes. Only removes
    (or merges into an earlier same-pitch note); never invents or re-pitches a note."""
    notes = sorted(notes, key=lambda n: (n.onset, n.pitch))
    notes = _merge_retriggers(notes, removed)
    notes = _drop_short_weak(notes, removed)
    notes = _drop_semitone_clashes(notes, removed, ctx)
    notes = _drop_out_of_key_weak(notes, removed, ctx)
    return notes


def quantize(notes, grid, phase, beats_per_bar):
    """Place notes on the written rhythm grid. Returns (bar0, info dict).
    See guitar_rhythm.py (strum grouping, grid offset, metrical prior)."""
    return guitar_rhythm.quantize(notes, grid, phase, beats_per_bar)
