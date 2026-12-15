"""Piano rhythm: performed note times -> written rhythm (onsets, lengths, triplets).

Positions are in ticks of TPQ per quarter (24: holds 32nds and 8th/16th triplets as whole
numbers). Guitar and drums keep using rhythm.quantize on a plain 16th grid.

Musical model (each step says why):
  * notes a pianist means to play together are struck within a few tens of ms of each
    other, so near-simultaneous onsets are first gathered into one chord;
  * the tracked beat grid is noisy; notes that clearly sit on a beat tell us where that
    beat really was, so the grid is nudged toward them;
  * within a beat, music is either straight (8ths/16ths, sometimes 32nds) or in triplets,
    and rarely both: each beat picks the subdivision that explains its onsets best, with a
    cost for the less common ones (Cemgil/Desain-style error + complexity trade-off);
  * pianists release notes early (non-legato), so a sounding length of 70-100% of a value
    is written as that value, and most notes last until the next note in the same hand.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .rhythm import time_to_beat

TPQ = 24                     # ticks per quarter
SIXTEENTH = TPQ // 4

# per-beat subdivisions: grid steps per beat -> complexity cost (straight 16ths are free)
SUBDIVS = {4: 0.0, 3: 2.5, 8: 4.0, 6: 5.0}
ONSET_SD_S = 0.013           # onset timing noise left after the tempo fit, seconds
CHORD_S = 0.035              # onsets closer than this are one chord
COLLIDE = 6.0                # cost of two separate chords landing on one grid point


def _bar0(first_beat, phase, bpb):
    """Bar 1 starts on the downbeat at or before the first note (a note slightly ahead of
    the beat still counts as on it), so a pickup becomes leading rests."""
    bar0 = int(np.floor(first_beat + 0.25))
    while bar0 % bpb != phase:
        bar0 -= 1
    if bar0 < 0:
        raise ValueError("beat grid not extended far enough before the first note")
    return bar0


def _clusters(times):
    """Indices grouped into chords: a chain of onsets each within CHORD_S of the previous,
    never spanning more than 2*CHORD_S (a fast run must not collapse into one chord)."""
    order = np.argsort(times)
    groups, cur = [], []
    for i in order:
        if cur and (times[i] - times[cur[-1]] > CHORD_S or times[i] - times[cur[0]] > 2 * CHORD_S):
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


def _beat_offsets(pos, weight):
    """Where chords sit close to a beat, the beat was really there: return per-beat
    corrections (in beats) from the weighted median deviation, for interpolation."""
    near = np.abs(pos - np.round(pos)) < 0.09
    by_beat = defaultdict(list)
    for p, w in zip(pos[near], weight[near]):
        by_beat[int(round(p))].append((p - round(p), w))
    ks = sorted(by_beat)
    offs = []
    for k in ks:
        vals = sorted(by_beat[k])
        tot = sum(w for _, w in vals)
        acc = 0.0
        for v, w in vals:
            acc += w
            if acc >= tot / 2:
                offs.append(v)
                break
    return np.array(ks, float), np.array(offs, float)


def _beat_costs(us, sd):
    """Cost of writing one beat's chords (positions `us` relative to the beat, about
    -0.06..0.94) with each subdivision: squared timing error plus the subdivision's
    rarity cost, which is only paid if some chord actually needs the finer grid.
    Returns {G: (cost, [grid index per chord])}; index G means the next downbeat."""
    out = {}
    for G, pen in SUBDIVS.items():
        js = [min(max(int(round(u * G)), 0), G) for u in us]
        cost = sum((u - j / G) ** 2 for u, j in zip(us, js)) / (2 * sd ** 2)
        cost += COLLIDE * (len(js) - len(set(js)))
        if not all((j * 4) % G == 0 for j in js):
            cost += pen
        out[G] = (cost, js)
    return out


SWITCH = 1.0                 # cost of changing subdivision family from one beat to the next


def _switch(a, b):
    """Triplet passages and straight passages both tend to continue for a while."""
    if a == b:
        return 0.0
    return SWITCH * (0.5 if (a % 3 == 0) == (b % 3 == 0) else 1.0)


GRID_SMOOTH = 2             # beats each side for the local tempo fit (0 = off)
USE_ONSET_CORR = False


def smooth_grid(grid, w=None):
    """Tempo changes smoothly but tracked beat times jitter from beat to beat: replace
    each beat time by a local straight-line fit over +-w beats."""
    w = GRID_SMOOTH if w is None else w
    if not w or len(grid) < 2 * w + 2:
        return np.asarray(grid, float)
    g = np.asarray(grid, float)
    out = g.copy()
    idx = np.arange(len(g))
    for i in range(len(g)):
        lo, hi = max(0, i - w), min(len(g), i + w + 1)
        a, b = np.polyfit(idx[lo:hi], g[lo:hi], 1)
        out[i] = a * i + b
    return np.maximum.accumulate(out + idx * 1e-9)


GRID_SD_S = 0.015            # beat-tracker jitter
TEMPO_SD_S = 0.010           # how much one beat may differ in length from the previous
REFINE = 2                   # tempo-map refits from the quantized notes


def refit_grid(grid, times, beats, onset_sd=None):
    """Re-estimate beat times from the notes themselves. Once the rhythm is known, every
    chord (not only those on beats) says when its beat must have been; combine that with
    the tracked beats and a smooth-tempo prior (least squares, outliers down-weighted,
    since a mis-read rhythm must not bend the tempo map)."""
    from scipy.sparse import coo_matrix, identity
    from scipy.sparse.linalg import spsolve
    n = len(grid)
    so = ONSET_SD_S if onset_sd is None else onset_sd
    k = np.clip(np.floor(beats).astype(int), 0, n - 2)
    f = beats - k
    ok = (beats >= 0) & (beats <= n - 1)
    k, f, tms = k[ok], f[ok], np.asarray(times)[ok]
    w = np.ones(len(k))
    # smoothness rows: second differences
    i2 = np.arange(1, n - 1)
    D = coo_matrix((np.concatenate([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)]),
                    (np.tile(np.arange(n - 2), 3), np.concatenate([i2 - 1, i2, i2 + 1]))),
                   shape=(n - 2, n)).tocsr()
    t = np.asarray(grid, float)
    for _ in range(3):
        A = coo_matrix((np.concatenate([1 - f, f]), (np.tile(np.arange(len(k)), 2),
                                                     np.concatenate([k, k + 1]))),
                       shape=(len(k), n)).tocsr()
        W = coo_matrix((w / so ** 2, (np.arange(len(k)), np.arange(len(k)))))
        M = identity(n) / GRID_SD_S ** 2 + (D.T @ D) / TEMPO_SD_S ** 2 + A.T @ W @ A
        rhs = np.asarray(grid, float) / GRID_SD_S ** 2 + A.T @ (w * tms / so ** 2)
        t = spsolve(M.tocsc(), rhs)
        r = np.abs(A @ t - tms) / so
        w = np.where(r < 2.5, 1.0, 2.5 / np.maximum(r, 1e-9))   # Huber weights
    return np.maximum.accumulate(t + np.arange(n) * 1e-9)


def _assign(cpos, ibi_at):
    """Quantize chord positions (beats from bar 1): best subdivision per beat, found
    jointly over the piece (Viterbi) so that a run of triplets stays in triplets.
    Returns (ticks per chord, beat_div)."""
    by_beat = defaultdict(list)
    for ci, p in enumerate(cpos):
        by_beat[int(math.floor(p + 0.06))].append(ci)
    ctick = np.zeros(len(cpos), int)
    if not by_beat:
        return ctick, {}
    k0, k1 = min(by_beat), max(by_beat)
    Gs = list(SUBDIVS)
    costs = {k: _beat_costs([cpos[c] - k for c in by_beat[k]], ONSET_SD_S / ibi_at(k))
             for k in by_beat}
    acc = {G: costs.get(k0, {}).get(G, (0.0,))[0] for G in Gs}
    back = []
    for k in range(k0 + 1, k1 + 1):
        new, bk = {}, {}
        for G in Gs:
            prev = min(Gs, key=lambda P: acc[P] + _switch(P, G))
            new[G] = acc[prev] + _switch(prev, G) + (costs[k][G][0] if k in costs else 0.0)
            bk[G] = prev
        acc = new
        back.append(bk)
    G = min(Gs, key=lambda P: acc[P])
    path = {k1: G}
    for k in range(k1, k0, -1):
        G = back[k - k0 - 1][G]
        path[k - 1] = G
    beat_div = {}
    for k, cis in by_beat.items():
        G = path[k]
        js = costs[k][G][1]
        if not all((j * 4) % G == 0 for j in js):   # finer than 16ths is really used
            beat_div[k] = G
        for c, j in zip(cis, js):
            ctick[c] = k * TPQ + j * (TPQ // G)
    return ctick, beat_div


def quantize(notes, grid, phase, bpb):
    """Set n.start_t (ticks) and n.end_b (fractional end beat, for `durations`) on every
    note; also n.start_q in 16ths for code that reads it. Returns (bar0, beat_div) where
    beat_div maps beat index -> chosen subdivision."""
    if not notes:
        return 0, {}
    grid = smooth_grid(grid)
    on_s = np.array([n.onset for n in notes])
    groups = _clusters(on_s)
    ctime = np.array([np.mean(on_s[g]) for g in groups])
    bar0 = _bar0(float(time_to_beat(on_s.min(), grid)), phase, bpb)
    for it in range(REFINE + 1):
        ibi = np.diff(grid)
        cpos = time_to_beat(ctime, grid) - bar0
        if USE_ONSET_CORR and it == 0:
            ks, offs = _beat_offsets(cpos, np.array([len(g) for g in groups], float))
            if len(ks) >= 2:
                cpos = cpos - np.interp(cpos, ks, offs)
        ctick, beat_div = _assign(cpos, lambda k: ibi[min(max(k + bar0, 0), len(ibi) - 1)])
        if it < REFINE:
            grid = refit_grid(grid, ctime, ctick / TPQ + bar0)
    off_b = time_to_beat(np.array([n.offset for n in notes]), grid) - bar0
    ibi = np.diff(grid)
    for g, t in zip(groups, ctick):
        for i in g:
            notes[i].start_t = max(0, int(t))
            notes[i].end_b = float(off_b[i])
            notes[i].beat_s = float(ibi[min(max(int(t // TPQ) + bar0, 0), len(ibi) - 1)])
    for n in notes:
        n.start_q = int(round(n.start_t / SIXTEENTH))
    _provisional_ends(notes, beat_div)
    return bar0, beat_div


def _snap(b, beat_div):
    """A beat position rounded to the grid of the beat it falls in."""
    k = int(math.floor(b + 0.06))
    G = beat_div.get(k, 4)
    return k * TPQ + int(round((b - k) * G)) * (TPQ // G)


def _provisional_ends(notes, beat_div):
    for n in notes:
        n.dur_t = max(_snap(n.end_b, beat_div) - n.start_t, 1)
        n.dur_q = max(1, int(round(n.dur_t / SIXTEENTH)))


def merge_overlaps(notes):
    """Same pitch struck again before it was released: the first note ends there. Two
    detections of one pitch on one onset are one note."""
    by_pitch = defaultdict(list)
    for n in notes:
        by_pitch[n.pitch].append(n)
    out = []
    for ns in by_pitch.values():
        ns.sort(key=lambda n: n.start_t)
        for i, n in enumerate(ns):
            if i + 1 < len(ns) and ns[i + 1].start_t < n.start_t + n.dur_t:
                nxt = ns[i + 1]
                if nxt.start_t == n.start_t:
                    nxt.dur_t = max(nxt.dur_t, n.dur_t)
                    nxt.end_b = max(nxt.end_b, n.end_b)
                    nxt.confidence = max(nxt.confidence, n.confidence)
                    nxt.velocity = max(nxt.velocity, n.velocity)
                    continue
                n.dur_t = nxt.start_t - n.start_t
            out.append(n)
    return sorted(out, key=lambda n: (n.start_t, n.pitch))


LEGATO_FILL = 2 * SIXTEENTH    # writer closes gaps up to this (ticks)
RELEASE = (0.7, 1.0)         # pianists let go at 70-100% of the written value
RELEASE_SD_S = 0.035         # release timing noise, seconds
P_NEXT = 0.85                # a note usually lasts until the next note in the same hand
P_LATER = 0.06               # ... or until a later one (held note under moving voices)
P_REST = 0.09                # ... or is followed by a rest


def _release_lik(x, D, sd):
    """Likelihood of sounding x beats when D beats are written: released uniformly in
    RELEASE*D, blurred by timing noise."""
    from math import erf, sqrt
    a, b = RELEASE[0] * D, RELEASE[1] * D
    cdf = lambda z: 0.5 * (1 + erf(z / (sd * sqrt(2))))  # noqa: E731
    return max((cdf(x - a) - cdf(x - b)) / (b - a), 1e-12)


def _grid_points(t0, t1, beat_div):
    """Positions (ticks) in (t0, t1] on each beat's grid."""
    out = []
    for k in range(t0 // TPQ, t1 // TPQ + 1):
        G = beat_div.get(k, 4)
        step = TPQ // G
        out += [k * TPQ + j * step for j in range(G) if t0 < k * TPQ + j * step <= t1]
    return out


def _value_cost(start, end):
    """Plain values that end on a beat are what a score would show; odd lengths and ends
    off the beat need ties or dots."""
    d = end - start
    c = 0.0
    if end % TPQ:
        c += 0.5 if end % (TPQ // 2) == 0 else 1.0
    if d not in (3, 4, 6, 8, 9, 12, 16, 18, 24, 36, 48, 72, 96) and d % TPQ:
        c += 0.5
    return c


def durations(notes, beat_div):
    """Written lengths. For each note, every plausible written end is scored by how well it
    explains the sounding length (early release) and by how musical it is: ending exactly
    where the same hand plays next is by far the most common in piano scores."""
    by_staff = defaultdict(list)
    for n in notes:
        by_staff[getattr(n, "staff", 1)].append(n)
    for ns in by_staff.values():
        onsets = sorted({n.start_t for n in ns})
        same = defaultdict(list)
        for n in ns:
            same[n.pitch].append(n.start_t)
        for n in ns:
            S = n.start_t
            x = n.end_b - S / TPQ
            sd = RELEASE_SD_S / n.beat_s
            limit = S + int(TPQ * max(x / RELEASE[0] + 3 * sd, 0.25)) + 1
            nxt_same = min([t for t in same[n.pitch] if t > S], default=None)
            if nxt_same is not None:
                limit = min(limit, nxt_same)
            later = [t for t in onsets if S < t <= limit]
            cands = {}
            for i, t in enumerate(later):
                cands[t] = math.log(P_NEXT if i == 0 else P_LATER / i)
            pts = [t for t in _grid_points(S, limit, beat_div) if t not in cands]
            for t in pts:
                cands[t] = math.log(P_REST / max(len(pts), 1))
            if not cands:   # (cannot happen unless limit <= S)
                continue
            best = max(cands, key=lambda t: cands[t] + math.log(_release_lik(x, (t - S) / TPQ, sd))
                       - _value_cost(S, t))
            n.dur_t = best - S
            n.dur_q = max(1, int(round(n.dur_t / SIXTEENTH)))
