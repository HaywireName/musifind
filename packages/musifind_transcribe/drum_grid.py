"""Drum quantization refinements, applied after tempo, meter and bar 1 are chosen.

The beat tracker's grid is fitted to the whole mix and is often a little late, or sits on
the off-beats ("&") instead of the beats. On a drum part that puts every hit a 16th off,
or writes the whole groove half a beat out. Drums are the timekeeper, so here the grid's
phase within the beat is re-fitted to the drum hits themselves, and swing is detected:

1. Phase + swing fit. For each candidate phase shift d (-1/2..+1/2 beat) and swing ratio r
   (0.5 = straight, up to 0.7 = hard shuffle), score how likely the hits are under a
   per-drum "where in the beat does this drum play" profile. The profiles were counted
   from the Groove MIDI Dataset *train* split (368 human performances, hits with velocity
   >= 60; the test split used for evaluation was not looked at), e.g. kick: 59% on the
   beat, 22% on the "&", 14% on the "a", 5% on the "e". Each hit counts with its model
   confidence. The best (d, r) wins.
2. If r > 0.5 the groove is swung: the off-beat 8th played at r of the beat is written as a
   straight 8th (and the 16ths between scale with it), which is how swing and shuffle
   grooves are notated, and a guess is added to the result. MIDI keeps the played timing.
3. Bar-pattern check (flag only, never changes or adds notes): bars are compared with the
   other bars that play nearly the same pattern. A position that most of those bars play
   but this bar lacks is counted as a possible missed hit (`pattern_gaps`); a
   low-confidence hit that no similar bar has is flagged `pattern_outlier`.

Measured on 67 GMD test clips + 26 swung variants (packages/eval_drums/score_eval.py):
results in packages/eval_drums/results/drum_grid.json. Tried and NOT kept (no measurable gain): local
per-beat grid nudging, snapping ambiguous hits to the bar-pattern consensus, deleting
low-confidence pattern outliers.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import rhythm

# P(position within the beat | drum) for positions (beat, e, &, a); GMD train split, 4/4,
# velocity >= 60. See module docstring.
BEAT_PROFILE = {
    "kick": (0.594, 0.050, 0.219, 0.137),
    "snare": (0.426, 0.146, 0.232, 0.197),
    "hihat": (0.492, 0.056, 0.370, 0.083),
    "cymbal": (0.548, 0.072, 0.291, 0.090),
    "tom": (0.335, 0.164, 0.306, 0.195),
}
_CLASS = {"hihat_closed": "hihat", "hihat_open": "hihat", "crash": "cymbal", "ride": "cymbal",
          "tom_high": "tom", "tom_mid": "tom", "tom_floor": "tom"}
SWING_RATIOS = (0.5, 0.58, 0.62, 0.667, 0.7)
SIGMA = 0.05                 # timing spread around a grid position, in beats
SHIFTS = np.arange(-0.5, 0.5, 0.01)
LOW_CONF = 0.4


def _cls(component):
    return _CLASS.get(component, component)


def _loglik(frac, P, r):
    pos = (0.0, r / 2, r, (1 + r) / 2, 1.0)
    tot = np.zeros(len(frac))
    for k, p in enumerate(pos):
        tot += P[:, k % 4] * np.exp(-0.5 * ((frac - p) / SIGMA) ** 2)
    return np.log(tot + 1e-3)


def _unswing(frac, r):
    """Map a played position within the beat to its written (straight) position."""
    return np.interp(frac, [0, r / 2, r, (1 + r) / 2, 1], [0, 0.25, 0.5, 0.75, 1])


def fit_phase_and_swing(beat_pos, components, confidences, max_shift=0.5):
    """beat_pos: fractional beat index of each hit on the tracked grid.
    Returns (shift_beats, swing_ratio, info)."""
    P = np.array([BEAT_PROFILE.get(_cls(c), (0.25, 0.25, 0.25, 0.25)) for c in components])
    w = np.maximum(0.2, np.asarray(confidences, dtype=float))
    scores = {}
    for r in SWING_RATIOS:
        for d in SHIFTS[np.abs(SHIFTS) <= max_shift + 1e-9]:
            scores[(r, float(d))] = float(np.sum(w * _loglik(np.mod(beat_pos - d, 1.0), P, r)))
    (r, d), best = max(scores.items(), key=lambda kv: kv[1])
    straight = max(v for (rr, _), v in scores.items() if rr == 0.5)
    no_shift = max(scores[(rr, float(SHIFTS[np.argmin(np.abs(SHIFTS))]))] for rr in SWING_RATIOS)
    info = {"phase_shift_beats": round(d, 3), "swing_ratio": r,
            "swing_gain_per_hit": round((best - straight) / w.sum(), 4),
            "phase_gain_per_hit": round((best - no_shift) / w.sum(), 4)}
    return d, r, info


def refine(events, grid, bar0, bpb, guesses=None, max_shift=0.5):
    """Re-quantize drum hits (sets e.start_q) on a grid re-phased to the drums, with
    swing written straight. Returns an info dict (also used for result["drum_grid"]).
    Never adds or removes events."""
    if len(events) < 8:
        return {"applied": False, "reason": "too few hits"}
    u = np.array([rhythm.time_to_beat(e.onset, grid) for e in events])
    d, r, info = fit_phase_and_swing(u, [e.component for e in events], [e.confidence for e in events],
                                     max_shift)
    v = u - d
    whole = np.floor(v)
    v = whole + _unswing(v - whole, r)
    q = np.round((v - bar0) * 4).astype(int)
    bar_q = 4 * bpb
    bar_shift = 0
    if q.min() < 0:                       # the shift pushed the first hit before bar 1
        bar_shift = int(np.ceil(-q.min() / bar_q))
        q = q + bar_shift * bar_q
    for e, s in zip(events, q):
        e.start_q = int(s)
    info.update(applied=True, bar1_shift_beats=round(d - bar_shift * bpb, 3))
    if r > 0.5:
        info["swing"] = True
        if guesses is not None:
            guesses.append(f"Swing feel detected (off-beat 8ths played at about {r:.0%} of the beat): "
                           f"they are written as straight 8th notes, which is how swing is notated.")
    info.update(_pattern_check(events, bpb))
    return info


def _pattern_check(events, bpb, sim_min=0.5, min_peers=3):
    """Flag-only consistency check against bars that play nearly the same pattern."""
    bar_q = 4 * bpb
    bars = defaultdict(set)
    for e in events:
        bars[e.start_q // bar_q].add((e.start_q % bar_q, _cls(e.component)))

    def sim(a, b):
        A, B = bars[a], bars[b]
        return len(A & B) / max(1, len(A | B))

    peers = {b: [k for k in bars if k != b and sim(k, b) >= sim_min] for b in bars}
    gaps = []
    for b, pk in peers.items():
        if len(pk) < min_peers:
            continue
        counts = defaultdict(int)
        for k in pk:
            for x in bars[k]:
                counts[x] += 1
        for (pos, c), n in counts.items():
            if n >= 0.75 * len(pk) and (pos, c) not in bars[b]:
                gaps.append({"bar": b + 1, "position_16th": pos, "drum": c})
    outliers = 0
    for e in events:
        b = e.start_q // bar_q
        pk = peers.get(b, [])
        if e.confidence < LOW_CONF and len(pk) >= min_peers and \
                not any((e.start_q % bar_q, _cls(e.component)) in bars[k] for k in pk):
            e.flags.append("pattern_outlier")
            outliers += 1
    return {"pattern_gaps": gaps[:50], "pattern_gap_count": len(gaps), "pattern_outliers": outliers,
            "pattern_note": "Possible missed hits are listed only; nothing is added to the score."}
