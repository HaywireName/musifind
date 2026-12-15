"""Rhythm notation for guitar: from note onsets in seconds to written positions (16ths).

Plain rounding of every onset to the nearest 16th of the tracked beat grid has two
problems on real guitar playing; each is handled with a standard notation principle:

1. Strums. The strings of one strum sound 10-50 ms apart. Rounded one by one, a chord
   can be split over two 16ths. Onsets closer than a strum gap are grouped and written
   at one position (a guitarist reads one chord, not an arpeggio of 16ths).
2. Grid offset. Beat trackers place beats consistently a little late or early against
   the played onsets (GuitarSet: ~25 ms late). Rounding then pushes notes that sit just
   before a beat onto the wrong 16th. One constant offset is estimated from the notes
   that already sit near 8th positions and the grid is shifted by it.

Measured with packages/eval_guitar/score_eval.py (written-score note F1, tuned on GuitarSet
player 00): 0.851 -> 0.871. Triplet notation is not written yet (8th-note triplets are
rounded to the nearest 16th).

Only positions and lengths of what the model found are changed; nothing is added.
"""
from __future__ import annotations

import numpy as np

from . import rhythm

SUBDIV = rhythm.SUBDIV

PARAMS = {
    "strum_gap": 0.03,         # s: max gap between consecutive onsets of one strum (0 = off)
    "strum_span": 0.08,        # s: max total spread of one strum
    "calibrate": True,         # correct a constant offset between note onsets and the beat grid
    "calib_max": 0.08,         # s: largest offset accepted
}


def grid_offset(times, grid, P):
    """Beat trackers place beats a little late or early against played onsets (measured on
    GuitarSet: tracked beats ~25 ms after the guitar's onsets, consistently). Estimate one
    constant offset as the median distance of strum onsets from the nearest 8th position,
    using only onsets already within a 16th of an 8th position (so syncopated 16ths do
    not bias it). Returns seconds to add to the grid."""
    if not P["calibrate"] or len(times) < 8:
        return 0.0
    gidx = np.arange(len(grid))
    x = np.interp(times, grid, gidx)
    k = np.clip(np.floor(x).astype(int), 0, len(grid) - 2)
    ibi = grid[k + 1] - grid[k]
    d8 = (x * 2 - np.round(x * 2)) / 2          # beats from the nearest 8th position
    near = np.abs(d8) < 0.125
    if near.sum() < 6:
        return 0.0
    off = float(np.median((d8 * ibi)[near]))
    return off if abs(off) <= P["calib_max"] else 0.0


def _bar0(notes, grid, phase, bpb):
    first = min(n.onset for n in notes)
    fb = rhythm.time_to_beat(first, grid)
    bar0 = int(np.floor(fb + 0.25))
    while bar0 % bpb != phase:
        bar0 -= 1
    if bar0 < 0:
        raise ValueError("beat grid not extended far enough before the first note")
    return bar0


def _clusters(order, onsets, P):
    """Group note indices (sorted by onset) into strums."""
    groups = []
    for i in order:
        if (groups and P["strum_gap"] > 0
                and onsets[i] - onsets[groups[-1][-1]] <= P["strum_gap"]
                and onsets[i] - onsets[groups[-1][0]] <= P["strum_span"]):
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def _round_q(x):
    return int(round(x * SUBDIV))


def quantize(notes, grid, phase, beats_per_bar, params=None):
    """Set start_q/dur_q (16ths) on notes in place.
    Returns (bar0, info)."""
    P = dict(PARAMS)
    if params:
        P.update(params)
    info = {}
    if not notes:
        return 0, info
    grid = np.asarray(grid, dtype=float)
    onsets = np.array([n.onset for n in notes])
    order = list(np.argsort(onsets, kind="stable"))
    groups = _clusters(order, onsets, P)
    times = np.array([float(np.median(onsets[g])) for g in groups])
    off = grid_offset(times, grid, P)
    grid = grid + off
    info["grid_offset_s"] = round(off, 4)
    bar0 = _bar0(notes, grid, phase, beats_per_bar)
    x = rhythm.time_to_beat(times, grid) - bar0
    for g, xx in zip(groups, x):
        st = max(0, _round_q(float(xx)))
        for i in g:
            notes[i].start_q = st
    for n in notes:
        e = rhythm.time_to_beat(n.offset, grid) - bar0
        n.dur_q = max(1, _round_q(float(e)) - n.start_q)

    info["strums_grouped"] = int(sum(len(g) > 1 for g in groups))
    return bar0, info
