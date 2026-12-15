"""Guitar fretboard assignment (string/fret) for tablature.

Model: the fretting hand sits at a *position* p (index finger at fret p) and covers frets
p..p+3, one finger per fret, reaching one fret further either way (p-1, p+4) at a stretch
cost. Open strings can be played from any position. The hand position is the hidden state
of a Viterbi search over the note groups (notes with the same quantized start):

  * emission: for each position, the cheapest playable fingering of the group from there
    (one note per string, fretted notes inside the hand window, string skips and notes
    above fret 12 cost a little, open strings cost a little);
  * transition: moving the hand costs a fixed shift penalty plus a little per fret, so a
    phrase stays in one position as long as it fits, the way players solo "in a box" and
    comp with chord shapes in one area of the neck (rather than dropping every note to
    the lowest fret it can be played at).

The path is chosen over the whole piece, not greedily. Each group then gets its cheapest
fingering at the chosen position, avoiding strings whose previous note is still sounding.

Weights were tuned on GuitarSet player 00 only (string the player actually used), and
checked on players 02 and 04. Standard tuning, no capo (disclosed defaults; spec 5.1).
"""
from __future__ import annotations

import itertools
from collections import defaultdict

STANDARD_TUNING = [64, 59, 55, 50, 45, 40]   # string 1 (high E) .. string 6 (low E)
TUNING_NAMES = [("E", 4), ("B", 3), ("G", 3), ("D", 3), ("A", 2), ("E", 2)]
MAX_FRET = 22
MAX_SPAN = 4          # fret span for fretted notes in one chord (inclusive difference)
MAX_COMBOS = 4000     # safety cap on fingerings per group (6-note chords stay far below)
INF = float("inf")

PARAMS = dict(
    stretch=1.0,        # a fretted note one fret outside the 4-fret hand window
    open_cost=0.6,      # an open string (jazz/funk players mostly fret; open chords still win
                        # in open position because nothing else fits as well there)
    shift=3.0,          # moving the hand to a new position ...
    shift_per_fret=0.15,  # ... plus this per fret moved
    pos_cost=0.002,     # tie-break towards positions near pos_center, per fret
    pos_center=3,
    high_cost=1.0,      # each fretted note above fret 12
    gap_cost=0.3,       # each unplayed string inside a chord's string range (string skip)
    ring_cost=0.6,      # a new pitch on a string whose previous note is still sounding
)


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
        if fretted and max(fretted) - min(fretted) > MAX_SPAN:
            continue
        cands.append(combo)
        if len(cands) >= MAX_COMBOS:
            break
    return cands


def _shape_cost(combo, P):
    """Position-independent cost of a fingering."""
    strings = [s for s, _ in combo]
    c = P["gap_cost"] * (max(strings) - min(strings) + 1 - len(strings))
    for _, f in combo:
        if f == 0:
            c += P["open_cost"]
        elif f > 12:
            c += P["high_cost"]
    return c


def _hand_cost(combo, p, P):
    """Cost of fretting a fingering with the index finger at fret p (INF: out of reach)."""
    c = 0.0
    for _, f in combo:
        if f == 0 or p <= f <= p + 3:
            continue
        if f == p - 1 or f == p + 4:
            c += P["stretch"]
        else:
            return INF
    return c


def _hand_positions(combo, npos):
    fretted = [f for _, f in combo if f > 0]
    if not fretted:
        return range(1, npos + 1)
    return range(max(1, max(fretted) - 4), min(npos, min(fretted) + 1) + 1)


def assign_frets(notes, tuning=STANDARD_TUNING, params=None):
    """Set .string/.fret on notes in place. Returns list of warnings."""
    P = dict(PARAMS, **(params or {}))
    warnings = []
    groups = defaultdict(list)
    for n in notes:
        groups[n.start_q].append(n)
    npos = MAX_FRET - 3
    states = []  # per group: (cands, chord, emission[p], best_combo_index[p])
    for k in sorted(groups):
        chord = sorted(groups[k], key=lambda n: n.pitch)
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
        emis = [INF] * (npos + 1)
        arg = [None] * (npos + 1)
        for ci, c in enumerate(cands):
            base = _shape_cost(c, P)
            for p in _hand_positions(c, npos):
                v = base + _hand_cost(c, p, P) + P["pos_cost"] * abs(p - P["pos_center"])
                if v < emis[p]:
                    emis[p], arg[p] = v, ci
        states.append((cands, chord, emis, arg))
    if not states:
        return warnings

    # Viterbi over hand positions
    prev = {p: v for p, v in enumerate(states[0][2]) if v < INF}
    backs = [None]
    for cands, chord, emis, arg in states[1:]:
        cur, bp = {}, {}
        for p, e in enumerate(emis):
            if e == INF:
                continue
            bv, ba = prev.get(p, INF), p          # stay in position ...
            for q, v in prev.items():             # ... or shift
                t = v + P["shift"] + P["shift_per_fret"] * abs(p - q)
                if t < bv:
                    bv, ba = t, q
            cur[p], bp[p] = bv + e, ba
        prev = cur
        backs.append(bp)
    p = min(prev, key=prev.get)
    path = [0] * len(states)
    for i in range(len(states) - 1, -1, -1):
        path[i] = p
        if i > 0:
            p = backs[i][p]

    # final fingering per group at its position; a string whose previous note is still
    # sounding is avoided for a new pitch when a nearly as good alternative exists
    ringing = {}   # string -> (pitch, offset)
    for (cands, chord, emis, arg), p in zip(states, path):
        combo, best = cands[arg[p]], INF
        for c in cands:
            v = _shape_cost(c, P) + _hand_cost(c, p, P)
            if v == INF:
                continue
            v += P["ring_cost"] * sum(1 for (s, _), n in zip(c, chord)
                                      if s in ringing and ringing[s][0] != n.pitch
                                      and ringing[s][1] > n.onset + 0.05)
            if v < best:
                best, combo = v, c
        for n, (s, f) in zip(chord, combo):
            n.string, n.fret = s, f
            ringing[s] = (n.pitch, n.offset)
    return warnings
