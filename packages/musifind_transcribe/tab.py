"""Guitar fretboard assignment (string/fret) for tablature.

Viterbi search over chords: each chord (notes with the same quantized start) gets a
set of playable candidate fingerings; the path minimises hand movement plus stretch.
Standard tuning, no capo (disclosed defaults; spec 5.1).
"""
from __future__ import annotations

import itertools
from collections import defaultdict

STANDARD_TUNING = [64, 59, 55, 50, 45, 40]   # string 1 (high E) .. string 6 (low E)
TUNING_NAMES = [("E", 4), ("B", 3), ("G", 3), ("D", 3), ("A", 2), ("E", 2)]
MAX_FRET = 22
MAX_SPAN = 4          # fret span for fretted notes in one chord (inclusive difference)
MAX_CANDIDATES = 60


def _positions(pitch, tuning):
    return [(s + 1, pitch - open_p) for s, open_p in enumerate(tuning)
            if 0 <= pitch - open_p <= MAX_FRET]


def _chord_candidates(pitches, tuning):
    opts = [_positions(p, tuning) for p in pitches]
    if any(not o for o in opts):
        return []
    cands = []
    for combo in itertools.product(*opts):
        strings = [s for s, _ in combo]
        if len(set(strings)) != len(strings):
            continue
        fretted = [f for _, f in combo if f > 0]
        span = (max(fretted) - min(fretted)) if fretted else 0
        if span > MAX_SPAN:
            continue
        cands.append(combo)
    # keep the most compact / lowest-position options
    cands.sort(key=lambda c: (_static_cost(c)))
    return cands[:MAX_CANDIDATES]


def _center(combo):
    fretted = [f for _, f in combo if f > 0]
    return sum(fretted) / len(fretted) if fretted else None


def _static_cost(combo):
    fretted = [f for _, f in combo if f > 0]
    span = (max(fretted) - min(fretted)) if fretted else 0
    pos = (sum(fretted) / len(fretted)) if fretted else 0
    high = sum(1 for f in fretted if f > 12)
    opens = sum(1 for _, f in combo if f == 0)
    return span * 1.0 + pos * 0.3 + high * 1.5 - opens * 0.3


def assign_frets(notes, tuning=STANDARD_TUNING):
    """Set .string/.fret on notes in place. Returns list of warnings."""
    warnings = []
    groups = defaultdict(list)
    for n in notes:
        groups[n.start_q].append(n)
    keys = sorted(groups)
    states = []  # per chord: list of (combo, notes_kept)
    for k in keys:
        chord = sorted(groups[k], key=lambda n: n.pitch)
        # dedupe identical pitches
        uniq = {}
        for n in chord:
            if n.pitch not in uniq or n.confidence > uniq[n.pitch].confidence:
                uniq[n.pitch] = n
        chord = sorted(uniq.values(), key=lambda n: n.pitch)
        cands = _chord_candidates([n.pitch for n in chord], tuning)
        dropped = []
        # if unplayable, drop the least confident notes until it is playable
        while not cands and len(chord) > 1:
            worst = min(chord, key=lambda n: n.confidence)
            chord.remove(worst)
            dropped.append(worst)
            cands = _chord_candidates([n.pitch for n in chord], tuning)
        for d in dropped:
            d.flags.append("not_playable_in_chord")
        if dropped:
            warnings.append(f"{len(dropped)} note(s) at 16th {k} could not fit a playable "
                            f"guitar fingering and are marked, not placed in the tab")
        if not cands:
            for n in chord:
                n.flags.append("out_of_guitar_range")
            continue
        states.append((cands, chord))

    # Viterbi
    if not states:
        return warnings
    INF = float("inf")
    prev_cost = [_static_cost(c) for c in states[0][0]]
    back = [[None] * len(states[0][0])]
    for i in range(1, len(states)):
        cands = states[i][0]
        cur, bp = [], []
        for c in cands:
            cc = _center(c)
            best, arg = INF, 0
            for j, p in enumerate(states[i - 1][0]):
                pc = _center(p)
                move = abs(cc - pc) if (cc is not None and pc is not None) else 0
                v = prev_cost[j] + move * 0.5
                if v < best:
                    best, arg = v, j
            cur.append(best + _static_cost(c))
            bp.append(arg)
        prev_cost = cur
        back.append(bp)
    j = min(range(len(prev_cost)), key=lambda x: prev_cost[x])
    for i in range(len(states) - 1, -1, -1):
        cands, chord = states[i]
        combo = cands[j]
        for n, (s, f) in zip(chord, combo):
            n.string, n.fret = s, f
        if i > 0:
            j = back[i][j]
    return warnings
