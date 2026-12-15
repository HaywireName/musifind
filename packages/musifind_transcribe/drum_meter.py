"""Choose the drum part's tempo (beat level) and bar 1 from the groove itself.

A general beat tracker listening to the mix often counts the beat at double speed (snare
then lands on beat 3, every 16th becomes a 32nd), at half speed, or locks onto a
dotted/triplet pulse (x4/3, x3/4), and it has no idea which beat is "1". A drummer reading
the chart would never make those mistakes, because rock/pop/funk/soul/hip-hop grooves
follow strong conventions: kick on 1 (and 3), snare backbeat on 2 and 4, hi-hat or ride
keeping steady 8ths or 16ths, and tempos mostly between ~70 and ~150 BPM.

This module turns those conventions into a likelihood. P(16th position in a 4/4 bar | drum)
was counted from the Groove MIDI Dataset TRAIN split (887 human 4/4 performances, hits
with velocity >= 60, fills weighted 1/4; packages/eval_drums/train_profiles.py). The test
split used for evaluation was not used. For every candidate beat level (the tracker's
tempo x 1, 2, 1/2, 3/4, 4/3, 2/3, 3/2) and every offset of bar 1 (0.02-beat steps over a
whole bar), each detected hit is scored by how likely its drum is at that bar position
(with a little timing spread), weighted by the drum model's confidence, plus a tempo prior
(log-normal fitted to the same train split). The best candidate sets the grid. The
tracker's beat-to-beat timing (tempo drift) is kept: the new grid is a resampling of it.

Measured (packages/eval_drums, 67 GMD test clips, human drummers): hits written on the right
16th of the right bar 0.50 -> 0.77; tempo right 52% -> 88%; bar 1 right 31% -> 81%. Parameters
were tuned on drummers 1/3/5 only; held-out drummers 7/8/9 went 0.50 -> 0.79.

Only 4/4 is modelled (the train data is 98% 4/4). For other meters nothing changes.
"""
from __future__ import annotations

import numpy as np

from . import rhythm

# P(position | drum) over the 16 sixteenths of a 4/4 bar. GMD train split (see docstring).
BAR_PROFILE_4_4 = {   # "<bpm band>:<drum>": percent per 16th position
    "0-85:kick": (30.4, 0.4, 4.3, 4.3, 7.2, 2.4, 3.6, 3.3, 11.6, 4.3, 10.4, 1.6, 9.6, 2.5, 2.9, 1.1),
    "0-85:snare": (3.0, 1.4, 4.9, 3.3, 19.5, 4.4, 3.9, 7.8, 2.6, 4.4, 2.8, 7.5, 17.5, 3.3, 10.2, 3.7),
    "0-85:hihat": (10.0, 0.8, 11.4, 1.8, 11.4, 1.1, 11.1, 2.2, 10.8, 1.4, 11.5, 1.3, 11.8, 1.0, 10.9, 1.7),
    "0-85:cymbal": (20.8, 1.0, 6.3, 2.3, 12.3, 1.6, 8.3, 2.2, 10.9, 1.9, 7.2, 3.3, 11.0, 1.7, 6.7, 2.5),
    "0-85:tom": (2.0, 2.4, 2.6, 2.0, 4.5, 3.5, 4.2, 3.8, 4.6, 4.0, 6.7, 5.7, 9.6, 12.5, 18.4, 13.4),
    "85-115:kick": (24.2, 0.4, 7.4, 4.9, 11.0, 1.7, 3.0, 4.1, 15.0, 1.1, 8.3, 2.3, 9.9, 1.4, 3.4, 1.8),
    "85-115:snare": (3.2, 2.2, 4.3, 4.7, 16.8, 3.0, 5.7, 5.0, 3.4, 5.8, 5.5, 5.7, 17.1, 4.8, 7.0, 5.7),
    "85-115:hihat": (12.3, 0.5, 9.6, 1.8, 12.3, 0.8, 11.3, 1.3, 10.2, 1.7, 11.3, 1.2, 14.3, 0.8, 9.5, 1.1),
    "85-115:cymbal": (16.7, 3.1, 6.1, 1.8, 13.3, 0.7, 10.1, 1.9, 11.3, 3.0, 7.8, 1.9, 10.7, 0.8, 9.8, 1.1),
    "85-115:tom": (9.3, 2.3, 5.6, 2.3, 5.4, 2.5, 5.9, 3.8, 9.3, 5.3, 6.3, 4.7, 11.6, 5.4, 13.7, 6.5),
    "115-999:kick": (26.4, 0.7, 2.8, 5.5, 7.6, 0.8, 6.2, 1.9, 17.8, 1.0, 5.5, 5.1, 8.4, 2.3, 6.0, 1.9),
    "115-999:snare": (4.8, 1.9, 4.8, 4.5, 16.1, 2.5, 5.8, 4.4, 8.1, 5.1, 6.1, 4.9, 16.3, 3.7, 5.9, 5.0),
    "115-999:hihat": (10.2, 1.4, 8.1, 2.9, 16.2, 2.1, 7.0, 2.6, 10.1, 1.7, 7.7, 2.7, 16.3, 1.9, 6.7, 2.3),
    "115-999:cymbal": (18.3, 0.6, 5.1, 3.6, 14.3, 2.2, 4.9, 5.6, 12.2, 1.2, 7.4, 1.3, 14.0, 1.5, 4.4, 3.5),
    "115-999:tom": (8.5, 1.9, 3.2, 4.1, 5.7, 2.6, 6.3, 5.4, 7.7, 4.7, 6.8, 7.4, 10.7, 6.5, 10.4, 8.1),
}
_PROF = {k: np.asarray(v) / np.sum(v) for k, v in BAR_PROFILE_4_4.items()}
BANDS = ((0, 85), (85, 115), (115, 999))


def _profiles(components, bpm):
    lo, hi = next(b for b in BANDS if b[0] <= bpm < b[1])
    return np.stack([_PROF.get(f"{lo}-{hi}:{_cls(c)}", _UNIFORM) for c in components])
_UNIFORM = np.full(16, 1 / 16)
BPM_LOG_MEAN, BPM_LOG_STD = 4.683, 0.217      # GMD train 4/4 beats: geometric mean 108 BPM
_CLASS = {"hihat_closed": "hihat", "hihat_open": "hihat", "crash": "cymbal", "ride": "cymbal",
          "tom_high": "tom", "tom_mid": "tom", "tom_floor": "tom"}

FACTORS = (1.0, 2.0, 0.5, 0.75, 4 / 3, 2 / 3, 1.5)
SIGMA_16 = 0.2               # timing spread, in 16ths
STEP = 0.02                  # bar-1 offset search step, in beats
PRIOR_WEIGHT = 6.0           # tempo prior, in units of "per hit" log-likelihood x sqrt(N)
STEADY_BONUS = -0.5          # preference for a steady-tempo grid, x sqrt(N)
STRETCHES = tuple(np.round(np.arange(0.95, 1.0501, 0.005), 4))   # steady grid: fine tempo search
SWING = (0.5, 0.62, 0.667)   # swung 8ths are scored as written straight (see drum_grid)
SWING_TOP = 4                # swing is tried on this many best straight candidates
MAX_HITS = 300               # hits used for the fit (speed)
SWING_PENALTY = 6.0          # x sqrt(N): a straight groove is the default
JAC = 0.0                    # weight of the per-second density correction


def _cls(c):
    return _CLASS.get(c, c)


def _loglik_matrix(x16, P):
    """x16: (S, N) positions in 16ths for S offsets; P: (N, 16). Returns (S, N) log-lik."""
    lo = np.floor(x16).astype(int)
    tot = np.zeros(x16.shape)
    for k in (-1, 0, 1, 2):
        idx = lo + k
        pk = np.take_along_axis(np.broadcast_to(P, (x16.shape[0],) + P.shape),
                                (idx % 16)[..., None], axis=2)[..., 0]
        tot += pk * np.exp(-0.5 * ((x16 - idx) / SIGMA_16) ** 2)
    return np.log(tot / (SIGMA_16 * np.sqrt(2 * np.pi)) + 1e-4)


def _score_pair(u_old, mid, f, st, P, w, n_eff, tempo_old, swings):
    u = f * (mid + st * (u_old - mid))
    offs = np.arange(0, 4, STEP)
    xb = u[None, :] - offs[:, None]                        # beats from candidate bar 1
    ll = None
    for r in swings:
        if r == 0.5:
            xs = xb
        else:
            fr = xb - np.floor(xb)
            xs = np.floor(xb) + np.interp(fr, [0, r / 2, r, (1 + r) / 2, 1], [0, 0.25, 0.5, 0.75, 1])
        l_r = _loglik_matrix(xs * 4, P) @ w - (SWING_PENALTY * np.sqrt(n_eff) if r != 0.5 else 0)
        ll = l_r if ll is None else np.maximum(ll, l_r)
    ll = ll + JAC * n_eff * np.log(f)        # per-second density correction (measured: off is best)
    bpm = tempo_old * f * st
    prior = -0.5 * ((np.log(bpm) - BPM_LOG_MEAN) / BPM_LOG_STD) ** 2
    tot = ll + PRIOR_WEIGHT * np.sqrt(n_eff) * prior
    return [(float(tot[i]), f, float(offs[i]), float(ll[i] / n_eff), st, mid)
            for i in np.argsort(tot)[::-1][:3]]


def score_candidates(u_old, components, confidences, tempo_old, stretches=(1.0,)):
    """u_old: fractional beat index of each hit on the tracker grid.
    Returns a list of (score, factor, offset_beats, per-hit loglik, stretch, mid), best first.
    Straight grooves are scored for every (beat level, tempo stretch); swing is then also
    tried for the SWING_TOP best of those (swing must clearly win, see SWING_PENALTY)."""
    w = np.maximum(0.2, np.asarray(confidences, dtype=float))
    n_eff = float(w.sum())
    u_old = np.asarray(u_old, dtype=float)
    mid = float(np.median(u_old))
    per_pair = {}
    for f in FACTORS:
        for st in stretches:
            P = _profiles(components, tempo_old * f * st)
            per_pair[(f, st)] = (P, _score_pair(u_old, mid, f, st, P, w, n_eff, tempo_old, (0.5,)))
    top = sorted(per_pair, key=lambda k: -per_pair[k][1][0][0])[:SWING_TOP]
    for k in top:
        P = per_pair[k][0]
        per_pair[k] = (P, _score_pair(u_old, mid, k[0], k[1], P, w, n_eff, tempo_old, SWING))
    out = [c for _, cs in per_pair.values() for c in cs]
    out.sort(key=lambda t: -t[0])
    return out, n_eff


def choose(events, grid, tempo, bpb):
    """Returns (new_grid, tempo, info) where new_grid[0] is a downbeat (phase 0), or
    (None, None, info) if not applicable."""
    if bpb != 4 or len(events) < 12:
        return None, None, {"applied": False, "reason": "only 4/4 with 12+ hits is modelled"}
    if len(events) > MAX_HITS:      # long songs: an evenly spread subset is plenty for the fit
        events = [events[i] for i in np.linspace(0, len(events) - 1, MAX_HITS).astype(int)]
    comps, confs = [e.component for e in events], [e.confidence for e in events]
    ons = np.array([e.onset for e in events])
    options = []
    for kind, g in (("tracked", grid), ("steady", steady_grid(grid))):
        tempo_g = 60.0 / float(np.median(np.diff(g))) if kind == "steady" else tempo
        c, n_eff = score_candidates(rhythm.time_to_beat(ons, g), comps, confs, tempo_g,
                                    STRETCHES if kind == "steady" else (1.0,))
        options.append((c[0][0] + (STEADY_BONUS * np.sqrt(n_eff) if kind == "steady" else 0), kind, g, c, tempo_g))
    _, kind, grid, cands, tempo = max(options, key=lambda o: o[0])
    best = cands[0]
    _, f, off, _, st, mid = best
    # runner-up that would write the part differently (other tempo, or bar 1 elsewhere)
    alt = next((c for c in cands[1:] if c[1] != f or min(abs(c[2] - off) % 4, 4 - abs(c[2] - off) % 4) > 0.3),
               None)
    margin = (best[0] - alt[0]) / n_eff if alt else 1.0
    new_grid = resample_grid(grid, f, st, mid, off)
    info = {"applied": True, "tempo_factor": round(f, 4), "bar1_offset_beats": round(off, 3),
            "margin_per_hit": round(float(margin), 4),
            "candidates": [{"factor": round(c[1], 4), "offset": round(c[2], 2), "score": round(c[0], 1)}
                           for c in cands[:5]]}
    info["tempo_stretch"] = round(st, 4)
    info["grid"] = kind
    return new_grid, tempo * f * st, info


def steady_grid(grid):
    """The tracker's beats with tempo drift removed (straight-line fit)."""
    i = np.arange(len(grid))
    a, b = np.polyfit(i, grid, 1)
    return a * i + b


def old_index(k, f, st, mid, off):
    """Tracker-grid index of candidate beat k (k = 0 is a downbeat)."""
    return mid + ((np.asarray(k, dtype=float) + off) / f - mid) / st


def resample_grid(grid, f, st, mid, off):
    n_old = len(grid)
    k_lo = int(np.ceil(f * (mid - st * mid) - off))
    k_lo += (-k_lo) % 4                                   # grid starts on a downbeat
    k_hi = int(np.floor(f * (mid + st * (n_old - 1 - mid)) - off))
    k = np.arange(k_lo, k_hi + 1)
    return np.interp(old_index(k, f, st, mid, off), np.arange(n_old), grid)


def drum_downbeat(drum_events, beats):
    """For the shared tempo/meter context: which tracked beat (mod 4) is beat 1, from the
    drum groove alone. drum_events: objects or dicts with onset/time, component,
    confidence. beats: tracked beat times. Returns (phase, confidence 0..1)."""
    beats = np.asarray(beats, dtype=float)
    ons = np.array([getattr(e, "onset", None) if not isinstance(e, dict) else e.get("onset", e.get("time"))
                    for e in drum_events], dtype=float)
    comps = [e["component"] if isinstance(e, dict) else e.component for e in drum_events]
    conf = [e.get("confidence", 1.0) if isinstance(e, dict) else e.confidence for e in drum_events]
    if len(beats) < 8 or len(ons) < 12:
        return 0, 0.0
    u = rhythm.time_to_beat(ons, beats)
    P = _profiles(comps, 60.0 / float(np.median(np.diff(beats))))
    w = np.maximum(0.2, np.asarray(conf, dtype=float))
    offs = np.arange(4.0)
    ll = _loglik_matrix((u[None, :] - offs[:, None]) * 4, P) @ w
    order = np.argsort(ll)[::-1]
    # margin per hit of 0.02 separated right from wrong bar 1 on GMD (87% vs 33% correct)
    conf = 1 - np.exp(-(ll[order[0]] - ll[order[1]]) / w.sum() / 0.02)
    return int(order[0]), float(np.clip(conf, 0, 1))
