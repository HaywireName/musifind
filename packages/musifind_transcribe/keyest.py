"""Key estimation from harmony, the way a musician hears it.

Pitch-class profiles alone confuse a key with its dominant / subdominant / relative key
(C-G-Am-F has as much F-major as C-major in its chroma). Musicians decide from the
chords: which chords are diatonic, which chord feels like home (long, first, last, on
strong beats) and which cadences (V-I, IV-I, V-i) resolve to it. So:

  1. read the chords with no key bias (chords.estimate with key=None)
  2. score each of the 24 keys on that chord sequence:
       diatonic fit, tonic-chord share, first/last chord, cadences into the tonic,
       plus a small chroma-profile term as a tie-breaker
  3. key changes: the same score over a sliding window, smoothed with a Viterbi that
     only switches key when a new key wins clearly for several bars.
"""
from __future__ import annotations

import numpy as np

from .analysis import key_dict, key_scores

MAJOR = (0, 2, 4, 5, 7, 9, 11)
NAT_MINOR = (0, 2, 3, 5, 7, 8, 10)
HARM_EXTRA = (11,)          # leading tone: V and vii° in minor
# Weights (chosen on the synthetic + GuitarSet comp sets; see packages/eval_context)
W = dict(diatonic=1.5, tonic=0.6, dominant=0.0, edges=0.6, cadence=0.3, chroma=0.2,
         minor_bias=-0.03, first=1.0, last=0.6, iterate=1)


def _chord_list(chords):
    out = []
    for c in chords:
        if c.get("label", "N") == "N" or c.get("root_pc") is None:
            continue
        d = float(c["end"] - c["start"])
        if d <= 0:
            continue
        out.append((int(c["root_pc"]), str(c.get("quality") or "maj"), set(c.get("pcs") or []), d))
    return out


def _is_minorish(q):
    return q in ("min", "min7", "dim", "hdim7")


def _score_keys(seq, chroma_prof=None):
    """seq: list of (root, quality, pcs, dur). Returns 24 scores (index tonic*2 + minor)."""
    scores = np.zeros(24)
    if not seq:
        return scores
    total = sum(d for *_, d in seq)
    roots = [r for r, *_ in seq]
    quals = [q for _, q, _, _ in seq]
    for tonic in range(12):
        for m, mode in enumerate(("major", "minor")):
            scale = {(tonic + i) % 12 for i in (MAJOR if mode == "major" else NAT_MINOR)}
            if mode == "minor":
                scale_h = scale | {(tonic + 11) % 12}
            else:
                scale_h = scale
            dia = tonic_share = dom = 0.0
            for r, q, pcs, d in seq:
                if pcs and pcs <= scale_h:
                    dia += d
                elif pcs:
                    dia += d * (len(pcs & scale_h) / len(pcs)) * 0.5
                if r == tonic and (_is_minorish(q) == (mode == "minor")) and q not in ("dim", "hdim7"):
                    tonic_share += d
                if r == (tonic + 7) % 12:
                    dom += d
            edges = 0.0
            for idx in (0, -1):
                r, q = roots[idx], quals[idx]
                if r == tonic and (_is_minorish(q) == (mode == "minor")):
                    edges += W["last"] if idx == -1 else W["first"]
            cad = 0.0
            for (r1, q1, _, d1), (r2, q2, _, d2) in zip(seq[:-1], seq[1:]):
                if r2 == tonic and (_is_minorish(q2) == (mode == "minor")):
                    if r1 == (tonic + 7) % 12 and not _is_minorish(q1):
                        cad += 1.0           # V(7) -> I / i
                    elif r1 == (tonic + 5) % 12:
                        cad += 0.4           # plagal IV -> I
                    elif r1 == (tonic + 11) % 12 and q1 in ("dim", "hdim7"):
                        cad += 0.6
            n_changes = max(1, len(seq) - 1)
            s = (W["diatonic"] * dia / total + W["tonic"] * tonic_share / total
                 + W["dominant"] * dom / total + W["edges"] * edges / 1.6
                 + W["cadence"] * min(1.0, cad / max(1.0, n_changes * 0.25)))
            if mode == "minor":
                s += W["minor_bias"]
            scores[2 * tonic + m] = s
    if chroma_prof is not None and np.sum(chroma_prof) > 0:
        ks = key_scores(chroma_prof)
        scores += W["chroma"] * ks
    return scores


def _confidence(scores):
    o = np.sort(scores)[::-1]
    return float(np.clip((o[0] - o[1]) * 4, 0, 1))


def _kd(idx, conf):
    return key_dict(idx // 2, "major" if idx % 2 == 0 else "minor", conf)


def estimate_key(F, beats=None, chords=None):
    """Returns (global key dict, key segments). chords: a key-neutral chord reading; computed
    here when not given."""
    if chords is None:
        from . import chords as chords_mod
        if beats is None:
            beats = np.arange(0, F.duration, 0.5)
        chords = chords_mod.estimate(F, beats, None)
    seq = _chord_list(chords)
    prof = F.chroma.sum(axis=1) + 0.5 * F.bass_chroma.sum(axis=1)
    s = _score_keys(seq, prof)
    best = int(np.argmax(s))
    key = _kd(best, _confidence(s))
    for _ in range(int(W["iterate"]) if beats is not None else 0):
        # re-read the chords with that key as a soft prior (fixes e.g. D:min vs D:maj
        # confusions that pulled the first reading toward the wrong key), then re-score
        from . import chords as chords_mod
        prior = dict(key, confidence=min(0.5, key["confidence"]))
        chords = chords_mod.estimate(F, beats, prior, params={"joint_key": 0})
        seq = _chord_list(chords)
        s = _score_keys(seq, prof)
        best = int(np.argmax(s))
        key = _kd(best, _confidence(s))
    segments = _segments(seq, chords, F, best, key)
    return key, segments


def _segments(seq, chords, F, best, key, win_s=None, switch_cost=2.5):
    """Key changes: per-window key scores -> Viterbi with a switch penalty. Only keys that
    hold for >= ~8 bars survive. Returns segments covering the song."""
    dur = F.duration
    named = [c for c in chords if c.get("label", "N") != "N" and c.get("root_pc") is not None]
    if len(named) < 8 or dur < 30:
        return [dict(key, start=0.0, end=round(dur, 3))]
    # window = ~8 chord changes or 16 s, hop = half
    win = win_s or max(12.0, min(24.0, dur / 4))
    hop = win / 2
    starts = np.arange(0, max(hop, dur - win / 2), hop)
    obs = []
    for t0 in starts:
        t1 = t0 + win
        sub = []
        for c in named:
            ov = min(t1, c["end"]) - max(t0, c["start"])
            if ov > 0:
                sub.append((int(c["root_pc"]), str(c.get("quality") or "maj"), set(c.get("pcs") or []), ov))
        sc = _score_keys(sub) if sub else np.zeros(24)
        obs.append(sc)
    obs = np.array(obs) * 4.0            # sharpen
    n = len(obs)
    D = obs[0].copy()
    D[best] += 0.5
    bp = np.zeros((n, 24), int)
    for i in range(1, n):
        stay = D
        j = int(np.argmax(D))
        sw = D[j] - switch_cost
        choose_sw = sw > stay
        bp[i] = np.where(choose_sw, j, np.arange(24))
        D = np.where(choose_sw, sw, stay) + obs[i]
    path = [int(np.argmax(D))]
    for i in range(n - 1, 0, -1):
        path.append(int(bp[i, path[-1]]))
    path = path[::-1]
    segs = []
    for i, k in enumerate(path):
        t0 = 0.0 if i == 0 else float(starts[i] + hop / 2)
        if segs and segs[-1]["_k"] == k:
            continue
        if segs:
            segs[-1]["end"] = round(t0, 3)
        segs.append({"_k": k, "start": round(t0, 3)})
    segs[-1]["end"] = round(dur, 3)
    out = []
    for sg in segs:
        sub = [x for x in seq]  # confidence: local score margin
        kd = key if sg["_k"] == best else _kd(sg["_k"], 0.5)
        out.append(dict(kd, start=sg["start"], end=sg["end"]))
    # one segment, or global key not used anywhere: make the global key the longest segment
    longest = max(out, key=lambda x: x["end"] - x["start"])
    if longest["tonic_pc"] != key["tonic_pc"] or longest["mode"] != key["mode"]:
        out = [dict(key, start=0.0, end=round(dur, 3))] if len(out) == 1 else out
    return out
