"""Chord estimation for the shared musical context (called by analysis.estimate_chords).

Method (all CPU, ~0.1-0.3 s per 3-minute song on top of analysis.Features):

1. Grid. The tracked beats are extended over the whole song and subdivided until no
   segment is longer than ~0.4 s, so a half-tempo beat track still has a beat-level
   grid and chord changes can land between beats. Each grid boundary carries a metric
   strength (subdivision < beat < inferred downbeat).
2. Observations per segment: treble chroma (median of frames, compressed and
   L2-normalised), bass chroma (E1..E3) and loudness. Quiet segments (well below the
   song's typical loudness) and segments with flat, toneless chroma favour "N".
3. Emissions: for each of 12 roots x {maj, min, 7, maj7, min7, dim, sus4, sus2, hdim7}
   the cosine between the chroma and a harmonic-aware chord template, plus bass
   evidence (root in the bass is best, another chord tone in the bass is an inversion,
   a non-chord tone in the bass is penalised), plus a per-quality prior (plain triads
   are the default reading; sevenths / sus / dim need clear evidence).
4. Music-theory prior in the transitions: a chord's tones outside the key's scale make
   it less likely to be chosen (secondary dominants and borrowed chords cost a little,
   chromatic ones more), scaled by the key confidence. The key used for this prior is
   re-picked as the one whose scale best explains a key-neutral first decoding (the
   given key gets a bonus), so a wrong global key estimate does not drag chords. Changes are allowed anywhere but
   are much cheaper on beats, and cheaper still on downbeats once the bar phase is
   inferred from a first decoding pass (period 2/3/4 beats, only used when the
   change pattern is clearly periodic).
5. Viterbi decoding, then forward-backward posteriors give a per-chord confidence.
   Inversions are labelled (C:maj/3) only when the bass clearly favours that chord tone.
"""
from __future__ import annotations

import numpy as np

PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10, 11)

# quality -> (intervals, log prior)
QUALITIES = {
    "maj":   ((0, 4, 7), 0.0),
    "min":   ((0, 3, 7), 0.0),
    "7":     ((0, 4, 7, 10), -0.03),
    "maj7":  ((0, 4, 7, 11), -0.04),
    "min7":  ((0, 3, 7, 10), -0.03),
    "dim":   ((0, 3, 6), -0.06),
    "sus4":  ((0, 5, 7), -0.06),
    "sus2":  ((0, 2, 7), -0.06),
    "hdim7": ((0, 3, 6, 10), -0.06),
}
INTERVAL_NAMES = {1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4", 6: "b5", 7: "5", 8: "b6", 9: "6",
                  10: "b7", 11: "7"}

# Tuned on GuitarSet players 00 (BN/Funk/Jazz/Rock comp) + the 3 synthetic test songs;
# reported on held-out GuitarSet player 03.
P = dict(
    harm=0.4,        # weight of the upper partials (fifth / third) of each chord note in templates
    compress=0.5,    # chroma ** compress before normalising
    kappa=30.0,      # emission temperature (log-likelihood per unit cosine)
    bass_w=0.0,      # bass evidence weight in the emission (0: on real guitar it hurt majmin;
                     # bass chroma is still used for bass_pc / inversions)
    bass_inv=0.5,    # credit for a non-root chord tone in the bass, relative to the root
    bass_bad=0.3,    # penalty when the strongest bass pc is not a chord tone
    key_w=0.6,       # log-penalty per chord tone outside the key scale (times key confidence term)
    p_beat=0.08,     # change probability at a beat boundary
    p_sub=0.08,      # change probability at a sub-beat boundary
    db_boost=3.0,    # multiplier on p_beat at inferred bar lines (periodic change positions)
    nb_cut=0.6,      # multiplier on p_beat at other beats when the bar phase is known
    quiet_db=-24.0,  # segments this far below the song's loud level lean to N
    n_base=0.35,     # N-state cosine-equivalent score for audible segments
    inv_margin=3.0,  # bass ratio needed to label an inversion (inversions mostly hurt the scores)
    max_seg=0.4,     # max grid segment length (s)
    root_w=0.0,      # extra template weight on the root
    q7=-0.03,        # extra log prior on all four-note qualities (triads are the default)
    qx=-0.06,        # extra log prior on dim / sus / hdim
    agg="median",    # frame aggregation within a segment (median rejects drum hits / passing notes)
    joint_key=0.5,   # >0: re-pick the key that best explains the chords (bonus for the given key)
)


def _template(ints, harm, root_w=0.0):
    t = np.zeros(12)
    for i in ints:
        t[i % 12] += 1.0 + (root_w if i == 0 else 0.0)
        if harm:
            t[(i + 7) % 12] += harm          # 3rd harmonic
            t[(i + 4) % 12] += harm ** 2     # 5th harmonic
    return t / np.linalg.norm(t)


def _states():
    st = []
    for q, (ints, _) in QUALITIES.items():
        for r in range(12):
            st.append((r, q))
    return st


def _grid(beats, duration, max_seg):
    """Boundaries covering [0, duration] and per-boundary strength (1 = beat, 0 = sub-beat)."""
    b = np.asarray(beats, float)
    b = b[(b > 0.05) & (b < duration - 0.05)]
    if len(b) < 2:
        b = np.arange(0.5, duration, 0.5)
    ibi = float(np.median(np.diff(b))) if len(b) > 1 else 0.5
    ibi = float(np.clip(ibi, 0.15, 3.0))
    pre = np.arange(b[0] - ibi, 0.05, -ibi)[::-1] if len(b) else np.array([])
    post = np.arange(b[-1] + ibi, duration - 0.05, ibi)
    beats_full = np.concatenate([pre, b, post])
    sub = int(max(1, np.ceil(ibi / max_seg)))
    bounds, strength, beat_idx = [0.0], [1.0], [-1]
    for k in range(len(beats_full)):
        t0 = beats_full[k]
        t1 = beats_full[k + 1] if k + 1 < len(beats_full) else min(t0 + ibi, duration)
        if t0 <= bounds[-1] + 0.02:
            if k > 0 and abs(t0 - bounds[-1]) <= 0.02:
                beat_idx[-1] = k
            continue
        bounds.append(t0); strength.append(1.0); beat_idx.append(k)
        for s in range(1, sub):
            ts = t0 + (t1 - t0) * s / sub
            if ts < duration - 0.05:
                bounds.append(ts); strength.append(0.0); beat_idx.append(-1)
    bounds.append(duration)
    return np.asarray(bounds), np.asarray(strength), np.asarray(beat_idx)


def _observations(F, bounds, agg=np.median):
    import librosa
    hop, sr = F.hop, F.sr
    T = F.chroma.shape[1]
    fr = np.clip(np.round(bounds * sr / hop).astype(int), 0, T)
    rms = librosa.feature.rms(y=F.y, frame_length=2048, hop_length=hop)[0][:T]
    if len(rms) < T:
        rms = np.pad(rms, (0, T - len(rms)))
    n = len(bounds) - 1
    C = np.zeros((12, n)); B = np.zeros((12, n)); E = np.zeros(n)
    for i in range(n):
        a, b = fr[i], max(fr[i + 1], fr[i] + 1)
        a = min(a, T - 1); b = min(b, T)
        C[:, i] = agg(F.chroma[:, a:b], axis=1)
        B[:, i] = np.mean(F.bass_chroma[:, a:b], axis=1)
        E[i] = np.sqrt(np.mean(rms[a:b] ** 2))
    db = 20 * np.log10(E + 1e-10)
    loud = np.percentile(db, 90) if n else 0.0
    return C, B, db - loud


def _key_penalty(states, key):
    if not key:
        return np.zeros(len(states))
    tonic = int(key.get("tonic_pc", 0)); mode = key.get("mode", "major")
    scale = {(tonic + s) % 12 for s in (MAJOR_SCALE if mode == "major" else MINOR_SCALE)}
    if mode != "major":   # minor keys freely use the major-key relative's chords + raised 6th
        scale |= {(tonic + 9) % 12}
    pen = np.zeros(len(states))
    for i, (r, q) in enumerate(states):
        out = sum(((r + iv) % 12) not in scale for iv in QUALITIES[q][0])
        pen[i] = out + (0.5 if r not in scale else 0.0)
    return pen


def _viterbi(logE, logA_change, stay_logp, change_logp):
    """logE: (S, n). Transition at boundary k (between seg k-1 and k): stay with stay_logp[k],
    or change to j with change_logp[k] + logA_change[j] (prior over destination)."""
    S, n = logE.shape
    delta = logE[:, 0] + logA_change
    psi = np.zeros((n, S), dtype=np.int32)
    for k in range(1, n):
        best = int(np.argmax(delta))
        stay = delta + stay_logp[k]
        move = delta[best] + change_logp[k] + logA_change
        use_move = move > stay
        psi[k] = np.where(use_move, best, np.arange(S))
        delta = np.where(use_move, move, stay) + logE[:, k]
    path = np.zeros(n, dtype=np.int32)
    path[-1] = int(np.argmax(delta))
    for k in range(n - 1, 0, -1):
        path[k - 1] = psi[k, path[k]]
    return path


def _posteriors(logE, logA_change, stay_logp, change_logp):
    from scipy.special import logsumexp
    S, n = logE.shape
    fw = np.zeros((S, n)); bw = np.zeros((S, n))
    fw[:, 0] = logE[:, 0] + logA_change
    for k in range(1, n):
        p = fw[:, k - 1]
        fw[:, k] = logE[:, k] + np.logaddexp(p + stay_logp[k], logsumexp(p) + change_logp[k] + logA_change)
    for k in range(n - 2, -1, -1):
        nx = bw[:, k + 1] + logE[:, k + 1]
        bw[:, k] = np.logaddexp(nx + stay_logp[k + 1], logsumexp(nx + logA_change) + change_logp[k + 1])
    post = fw + bw
    post -= logsumexp(post, axis=0, keepdims=True)
    return np.exp(post)


def _bar_phase(path, beat_idx, strength):
    """Infer a periodic chord-change position (period 2/3/4 beats) from a first decoding."""
    beat_pos = np.where(strength > 0.5)[0]
    changes = [int(beat_idx[k]) for k in beat_pos if k > 0 and beat_idx[k] >= 0 and path[k] != path[k - 1]]
    if len(changes) < 4:
        return None
    best = None
    for per in (4, 3, 2):
        counts = np.bincount(np.asarray(changes) % per, minlength=per)
        ph = int(np.argmax(counts)); frac = counts[ph] / len(changes)
        lift = frac * per          # vs. uniform
        if best is None or lift > best[2] + 0.15:
            best = (per, ph, lift, frac)
    per, ph, lift, frac = best
    if frac < 0.6:
        return None
    return per, ph


def estimate(F, beats, key, params=None):
    p = dict(P, **(params or {}))
    duration = float(len(F.y) / F.sr)
    bounds, strength, beat_idx = _grid(beats, duration, p["max_seg"])
    n = len(bounds) - 1
    C, B, rel_db = _observations(F, bounds, np.median if p["agg"] == "median" else np.mean)
    # treble: compress + L2 normalise; bass: normalise to max 1
    X = np.maximum(C, 0) ** p["compress"]
    X /= np.linalg.norm(X, axis=0, keepdims=True) + 1e-9
    Bn = B / (B.max(axis=0, keepdims=True) + 1e-9)
    bass_top = np.argmax(B, axis=0)

    states = _states()
    S = len(states) + 1                       # last = N
    T = np.array([np.roll(_template(QUALITIES[q][0], p["harm"], p["root_w"]), r) for r, q in states])
    cos = T @ X                                # (S-1, n)
    bass = np.zeros_like(cos)
    for i, (r, q) in enumerate(states):
        tones = [(r + iv) % 12 for iv in QUALITIES[q][0]]
        other = Bn[[t for t in tones if t != r]].max(axis=0)
        bass[i] = np.maximum(Bn[r], p["bass_inv"] * other)
        bass[i] -= p["bass_bad"] * (~np.isin(bass_top, tones))
    qprior = np.array([QUALITIES[q][1] + (p["q7"] if len(QUALITIES[q][0]) == 4 else 0.0)
                       + (p["qx"] if q in ("dim", "sus4", "sus2", "hdim7") else 0.0)
                       for _, q in states])[:, None]
    score = cos + p["bass_w"] * bass + qprior
    # N: audible -> constant; quiet -> strongly preferred; toneless chroma -> mildly
    flat = 1 - (X.max(axis=0) - X.mean(axis=0)) / (1 - 1 / np.sqrt(12))
    n_score = p["n_base"] + 0.4 * np.clip(flat - 0.5, 0, None)
    quiet = np.clip((p["quiet_db"] - rel_db) / 6.0, 0, 3)
    n_score = n_score + quiet
    score = np.vstack([score, n_score[None]])
    logE = p["kappa"] * score

    kc = float(np.clip((key or {}).get("confidence", 0.5), 0, 1))

    def key_logA(k):
        kpen = _key_penalty(states, k) * p["key_w"] * (0.4 + 0.6 * kc)
        la = np.concatenate([-kpen, [-1.0]])
        return la - np.log(np.exp(la).sum())

    logA = key_logA(key)

    def trans(phase):
        pc = np.where(strength > 0.5, p["p_beat"], p["p_sub"]).astype(float)
        if phase is not None:
            per, ph = phase
            on = (strength > 0.5) & (beat_idx >= 0) & ((beat_idx % per) == ph)
            off = (strength > 0.5) & ~on
            pc[on] *= p["db_boost"]; pc[off] *= p["nb_cut"]
        pc = np.clip(pc, 1e-4, 0.9)
        return np.log1p(-pc), np.log(pc)

    stay, chg = trans(None)
    if p["joint_key"] > 0 and key:
        # the key whose scale best explains a key-neutral chord reading (diatonic chords
        # cost nothing); the given key wins ties and gets a bonus scaled by its confidence
        flat = np.full(S, -np.log(S))
        path0 = _viterbi(logE, flat, stay, chg)
        dur = np.diff(bounds)
        best = None
        for tonic in range(12):
            for mode in ("major", "minor"):
                kk = {"tonic_pc": tonic, "mode": mode, "confidence": kc}
                la = key_logA(kk)
                sc = float(np.sum(la[path0] * dur))
                if tonic == key.get("tonic_pc") and mode == key.get("mode"):
                    sc += p["joint_key"] * (0.5 + kc) * dur.sum() * 0.1
                if best is None or sc > best[0]:
                    best = (sc, kk)
        logA = key_logA(best[1])
    path = _viterbi(logE, logA, stay, chg)
    phase = _bar_phase(path, beat_idx, strength)
    if phase is not None:
        stay, chg = trans(phase)
        path = _viterbi(logE, logA, stay, chg)
    post = _posteriors(logE, logA, stay, chg)

    out = []
    k = 0
    while k < n:
        j = k
        while j + 1 < n and path[j + 1] == path[k]:
            j += 1
        s = int(path[k])
        conf = float(np.mean(post[s, k:j + 1]))
        t0, t1 = float(bounds[k]), float(bounds[j + 1])
        if s == S - 1:
            out.append({"start": round(t0, 3), "end": round(t1, 3), "label": "N", "root_pc": None,
                        "quality": None, "pcs": [], "bass_pc": None, "confidence": round(conf, 3)})
        else:
            r, q = states[s]
            ints = QUALITIES[q][0]
            tones = sorted({(r + iv) % 12 for iv in ints})
            bsum = B[:, k:j + 1].sum(axis=1)
            bass_pc = r
            cand = max(((r + iv) % 12 for iv in ints if iv), key=lambda t: bsum[t])
            if bsum[cand] > p["inv_margin"] * bsum[r] and bsum[cand] >= bsum.max() * 0.99:
                bass_pc = cand
            label = f"{PC_NAMES[r]}:{q}"
            if bass_pc != r:
                label += "/" + INTERVAL_NAMES[(bass_pc - r) % 12]
            out.append({"start": round(t0, 3), "end": round(t1, 3), "label": label, "root_pc": int(r),
                        "quality": q, "pcs": tones, "bass_pc": int(bass_pc), "confidence": round(conf, 3)})
        k = j + 1
    # merge identical neighbours (can happen when only the inversion differed)
    merged = []
    for c in out:
        if merged and merged[-1]["label"] == c["label"]:
            m = merged[-1]
            w0, w1 = m["end"] - m["start"], c["end"] - c["start"]
            m["confidence"] = round((m["confidence"] * w0 + c["confidence"] * w1) / max(w0 + w1, 1e-9), 3)
            m["end"] = c["end"]
        else:
            merged.append(c)
    return merged
