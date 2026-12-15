"""Beat, tempo, meter and bar-line tracking for the shared MusicalContext (see analysis.py).

Stage functions picked up by analysis.analyze_audio:

    track_beats(F)               -> (beats s, tempo_bpm, info)
    meter_and_downbeats(F, beats) -> (beats_per_bar, downbeats s, meter dict)

Method (numpy/scipy only, no learned weights):
  1. Novelty: broadband spectral flux + low-band (<180 Hz, kick/bass) flux + chroma flux
     (harmonic change, so drum-less music still has a pulse).
  2. Tempo candidates from a windowed autocorrelation tempogram (computed on a hop of 8
     frames, robust to drift), plus the x2, /2, x3, /3, x3/2, x2/3 relatives of the best ones.
  3. Every candidate is tracked with a dynamic-programming tracker whose period follows the
     local tempogram (+-12 % around the candidate), so rubato / drift is followed.
  4. The candidates are compared the way a musician picks the notated beat: the beat
     positions must be clearly more accented than the positions between beats (this rules
     out the 4/3 and 3/2 "polyrhythm" errors), the subdivision must be regular (duple or
     triple), and the tempo must be plausible for the beat type (simple beat ~80-140 BPM,
     compound beat = dotted quarter ~45-90 BPM).
  5. Meter and downbeats: beat-synchronous evidence (bass/kick onsets, harmonic change,
     snare-like mid/high accents, onset density) scored against per-position templates for
     each meter; a Viterbi pass over (meter position) allows a skipped or extra beat, so
     a pickup bar or a dropped beat does not shift every later bar line.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- helpers


def _norm(x):
    x = np.asarray(x, float)
    s = np.percentile(x, 95) if len(x) else 1.0
    return x / (s + 1e-9)


def _novelty(F):
    """Combined novelty (frames), plus its parts."""
    ch = F.chroma / (F.chroma.max(axis=0, keepdims=True) + 1e-9)
    cf = np.concatenate([[0.0], np.maximum(0, np.diff(ch, axis=1)).sum(axis=0)])
    n = min(len(F.onset_env), len(F.low_onset), len(cf))
    o, lo, c = _norm(F.onset_env[:n]), _norm(F.low_onset[:n]), _norm(cf[:n])
    nov = o + 0.5 * lo + 0.2 * c
    return nov, o, lo, c


def _tempogram(x, win=512, step=8):
    """Windowed, normalised autocorrelation. Returns (acf[lag, window], centres in frames)."""
    n = len(x)
    pad = np.concatenate([np.zeros(win // 2), x, np.zeros(win // 2)])
    starts = np.arange(0, n, step)
    idx = starts[:, None] + np.arange(win)[None, :]
    fr = pad[idx] * np.hanning(win)[None, :]
    fr = fr - fr.mean(axis=1, keepdims=True)
    S = np.fft.rfft(fr, n=2 * win, axis=1)
    ac = np.fft.irfft(np.abs(S) ** 2, axis=1)[:, :win]
    ac = ac / (ac[:, :1] + 1e-9)
    return ac.T, starts


def _interp(A, lag):
    return np.interp(lag, np.arange(len(A)), A)


def _local_period(tg, centres, lag, n_frames, width=0.12):
    """Per-frame beat period (frames) following the tempogram near `lag`."""
    lo, hi = max(2, int(np.floor(lag / (1 + width)))), min(tg.shape[0] - 2, int(np.ceil(lag * (1 + width))))
    sub = tg[lo:hi + 1]
    k = np.argmax(sub, axis=0)
    # parabolic refinement
    k = np.clip(k, 1, sub.shape[0] - 2)
    cols = np.arange(sub.shape[1])
    a, b, c = sub[k - 1, cols], sub[k, cols], sub[k + 1, cols]
    den = a - 2 * b + c
    off = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / den, 0.0)
    per = lo + k + np.clip(off, -0.5, 0.5)
    strength = b
    # weak windows -> candidate lag
    per = np.where(strength > 0.1, per, lag)
    # smooth (median over ~6 s)
    from scipy.ndimage import median_filter, uniform_filter1d
    per = median_filter(per, size=max(3, int(round(6 * 43 / 8)) | 1), mode="nearest")
    per = uniform_filter1d(per, size=5, mode="nearest")
    return np.interp(np.arange(n_frames), centres, per)


def _dp_track(o, periods, tightness=300.0):
    """Ellis-style DP beat tracker, run for several candidates at once.

    o: novelty (n,), periods: (C, n) time-varying beat period in frames per candidate.
    Returns a list of C arrays of beat frames."""
    periods = np.atleast_2d(periods)
    C, n = periods.shape
    loc = o / (o.std() + 1e-9)
    loc = loc - 0.5 * loc.mean()
    W = int(np.ceil(periods.max() * 1.5)) + 1
    w = np.arange(1, W + 1)[None, :].astype(float)                  # distance back, 1..W
    logw = np.log(w)
    score = np.full((C, n + W), -1e9)
    score[:, :W] = 0.0                                              # virtual start region
    back = np.zeros((C, n), np.int32)
    logp = np.log(periods)
    rows = np.arange(C)
    for t in range(n):
        seg = score[:, t + W - 1::-1][:, :W] if t + W - 1 >= W - 1 else None
        seg = score[:, t:t + W][:, ::-1]                             # distances 1..W
        r = (logw - logp[:, t:t + 1])
        cand = seg - tightness * r * r
        j = np.argmax(cand, axis=1)
        best = cand[rows, j]
        score[:, t + W] = loc[t] + np.maximum(best, 0.0)
        back[:, t] = np.where(best > 0.0, t - (j + 1), -1)
    out = []
    for c in range(C):
        sc = score[c, W:]
        p_end = periods[c, -1]
        lo = max(0, int(n - p_end))
        t = lo + int(np.argmax(sc[lo:]))
        path = [t]
        while back[c, t] >= 0:
            t = int(back[c, t])
            path.append(t)
        out.append(np.asarray(path[::-1]))
    return out


FPS_K = 60.0 * 22050 / 512          # bpm * lag(frames) for the default sr/hop


def _peak_vals(x, pos):
    """max of x within +-1 frame of (fractional) frame positions."""
    i = np.clip(np.round(pos).astype(int), 1, len(x) - 2)
    return np.maximum(np.maximum(x[i - 1], x[i]), x[i + 1])


def _profile(x, bf, n=12):
    """Beat-synchronous profile: x sampled at n equal sub-positions of every beat interval.
    Returns (n_intervals, n)."""
    bf = np.asarray(bf, float)
    if len(bf) < 3:
        return np.zeros((0, n))
    d = np.diff(bf)
    pos = bf[:-1, None] + d[:, None] * (np.arange(n)[None, :] / n)
    return _peak_vals(x, pos)


def _trim(bf, x, frac=0.2, min_run=8):
    """Drop leading / trailing beats that sit in silence or a decaying tail. Keeps the span from
    the first to the last run of >= min_run active beats."""
    if len(bf) < 6:
        return bf
    s = _peak_vals(x, bf)
    from scipy.ndimage import maximum_filter1d
    lvl = maximum_filter1d(s, size=3, mode="nearest")
    act = lvl > frac * np.median(lvl)
    idx = np.nonzero(act)[0]
    if not len(idx):
        return bf
    runs, start = [], idx[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b != a + 1:
            runs.append((start, a)); start = b
    runs.append((start, idx[-1]))
    long = [r for r in runs if r[1] - r[0] + 1 >= min_run] or runs
    return bf[long[0][0]:long[-1][1] + 1]


def _strong_thr(x):
    """Onset value above which a peak counts as an accent (70th pct of local maxima)."""
    pk = (x[1:-1] >= x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] > 0)
    v = x[1:-1][pk]
    return np.percentile(v, 70) if len(v) else 1.0


FEATS = ("cs", "csl", "csc", "con", "conl", "tern", "A", "hit", "hsub", "z", "z2", "tz", "tz2")


def _cand_features(bf, nv, K):
    o, lo, c = nv["o"], nv["lo"], nv["c"]
    po, pl, pc = (_profile(x, bf).mean(axis=0) for x in (o, lo, c))
    def cs(m):
        return np.log((m[0] + 1e-3) / (max(m[6], 0.5 * (m[4] + m[8])) + 1e-3))
    def con(m):
        return np.log((m[0] + 1e-3) / (np.mean(m[1:]) + 1e-3))
    tern = float(np.clip(np.log((0.5 * (po[4] + po[8]) + 1e-3) / (po[6] + 1e-3)), -2, 2))
    ibi = float(np.polyfit(np.arange(len(bf)), bf, 1)[0])
    bpm = K / ibi
    thr = nv["thr"]
    hit = float(np.mean(_peak_vals(o, bf) >= thr))
    d = np.diff(bf)
    mids = np.concatenate([bf[:-1] + d / 2, bf[:-1] + d / 3, bf[:-1] + 2 * d / 3])
    hsub = float(np.mean(_peak_vals(o, mids) >= thr))
    z = np.log2(bpm / 110.0)
    t = 1.0 if tern > 0.3 else 0.0
    f = dict(cs=cs(po), csl=cs(pl), csc=cs(pc), con=con(po), conl=con(pl), tern=tern,
             A=float(_interp(nv["A"], ibi)), hit=hit, hsub=hsub, z=z, z2=z * z, tz=t * z, tz2=t * z * z)
    return np.array([f[k] for k in FEATS]), bpm


# weights for the candidate choice (conditional logit, fitted on GMD / GuitarSet / synthetic sets)
SEL_FEATS = ("con", "conl", "csl", "A", "tern", "z", "z2", "tz", "tz2")
SEL_W = np.array([1.5111, 1.8833, 0.6032, 4.4549, -0.5372, 0.7027, -1.8344, -0.552, 0.1873])
TERNARY = 0.3          # log(third-positions / half-position) onset ratio above which the beat is compound
SHIFT_S = -0.02        # onset-envelope peaks lag the physical onsets by ~1 frame


def _candidates(F, max_c=10):
    fps = F.sr / F.hop
    K = 60.0 * fps
    nov, o, lo, c = _novelty(F)
    tg, cen = _tempogram(nov)
    A = tg.mean(axis=1)
    lags = np.arange(2, len(A) - 1)
    bpm = K / lags
    ok = (bpm >= 30) & (bpm <= 260)
    pk = [l for l in lags[ok] if A[l] >= A[l - 1] and A[l] >= A[l + 1] and A[l] > 0.02]
    pk.sort(key=lambda l: -A[l])
    base = [K / l for l in pk[:4]]
    cands = list(base)
    for t0 in base[:2]:
        for f in (2, 0.5, 3, 1 / 3, 1.5, 2 / 3, 4 / 3, 0.75):
            cands.append(t0 * f)
    uniq = []
    for t in cands:
        if 30 <= t <= 260 and all(abs(np.log(t / u)) > 0.05 for u in uniq):
            uniq.append(t)
    uniq = uniq[:max_c]
    P = np.stack([_local_period(tg, cen, K / t, len(nov)) for t in uniq])
    tracks = _dp_track(nov, P)
    nv = dict(o=o, lo=lo, c=c, A=A, thr=_strong_thr(o))
    out = []
    for t, bf in zip(uniq, tracks):
        bf = _trim(bf, nov)
        if len(bf) < 6:
            continue
        for shift in (0, 1):
            b = bf if not shift else (bf[:-1] + bf[1:]) / 2.0
            x, bpm_ = _cand_features(b, nv, K)
            out.append(dict(bpm=bpm_, req=t, shift=shift, frames=b, x=x))
    return out, dict(nov=nov, o=o, lo=lo, c=c, tg=tg, cen=cen, A=A)


# --------------------------------------------------------------------------- public: beats
def track_beats(F):
    fps = F.sr / F.hop
    cands, st = _candidates(F)
    info = {"beat_method": "multi-hypothesis DP tracker (tempogram-guided, drift-following) + metrical-level choice"}
    if not cands:
        beats = np.arange(0, F.duration, 0.5)
        info["beat_fallback"] = "no reliable beats found; fixed 120 BPM grid"
        F._mf_beats = dict(beats=beats, compound=False)
        return beats, 120.0, info
    idx = [FEATS.index(k) for k in SEL_FEATS]
    sc = np.array([c["x"][idx] @ SEL_W for c in cands if c["shift"] == 0])
    c0 = [c for c in cands if c["shift"] == 0]
    order = np.argsort(sc)[::-1]
    best = c0[order[0]]
    tern = float(best["x"][FEATS.index("tern")])
    compound = tern > TERNARY
    beats = np.asarray(best["frames"], float) / fps + SHIFT_S
    beats = beats[beats >= 0]
    ibi = float(np.polyfit(np.arange(len(beats)), beats, 1)[0]) if len(beats) >= 8 else float(np.median(np.diff(beats)))
    tempo = 60.0 / ibi
    alts = []
    for j in order[1:4]:
        alts.append(round(float(c0[j]["bpm"]), 1))
    margin = float(sc[order[0]] - sc[order[1]]) if len(sc) > 1 else 5.0
    info.update({"tempo_alternatives_bpm": alts, "tempo_confidence": round(float(1 - np.exp(-max(margin, 0))), 3),
                 "beat_subdivision": 3 if compound else 2})
    loc = np.diff(beats)
    if len(loc) > 8:
        from scipy.ndimage import median_filter
        lt = 60.0 / median_filter(loc, size=9, mode="nearest")
        info["tempo_range_bpm"] = [round(float(np.percentile(lt, 5)), 1), round(float(np.percentile(lt, 95)), 1)]
    F._mf_beats = dict(beats=beats, compound=compound, novelty=st)
    return beats, tempo, info


# --------------------------------------------------------------------------- public: meter
# Musical templates over z-scored beat features: one row per feature in FEAT_NAMES order
# (H chord change, B bass-note change, K kick-band onset, Sn snare-band onset, Hh cymbal-band
# onset, D broadband accent), one column per beat of the bar. Two families, mixed by how
# pitched the audio is:
#   tonal: chords and bass notes change on the downbeat (less often on the mid-bar strong beat),
#          bass / kick attacks on 1 (and 3), the bar's first beat is the most accented;
#   drums: back beat (snare, cymbal and overall accent on 2 and 4, or 2 and 3 in 3/4), kick
#          on 1 and rarely on 3 (measured on Groove MIDI: kick on 3 is less common than on 2-and).
_T_TONAL = {
    4: np.array([[1.0, -0.4, -0.1, -0.4], [1.0, -0.3, 0.0, -0.3], [1.0, -0.5, 0.3, -0.5],
                 [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.3, -0.2, 0.0, -0.1]]),
    3: np.array([[1.0, -0.5, -0.5], [1.0, -0.5, -0.5], [1.0, -0.5, -0.5],
                 [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.4, -0.2, -0.2]]),
    2: np.array([[1.0, -1.0], [1.0, -1.0], [1.0, -1.0], [0.0, 0.0], [0.0, 0.0], [0.3, -0.3]]),
}
_T_DRUM = {
    4: np.array([[0.0] * 4, [0.0] * 4, [0.6, 0.1, -0.7, 0.0],
                 [-0.4, 0.6, -0.5, 0.4], [-0.3, 0.5, -0.4, 0.3], [-0.9, 1.0, -1.0, 0.9]]),
    3: np.array([[0.0] * 3, [0.0] * 3, [1.0, -0.5, -0.5],
                 [-0.6, 0.3, 0.3], [-0.2, 0.1, 0.1], [-0.4, 0.2, 0.2]]),
    2: np.array([[0.0] * 2, [0.0] * 2, [1.0, -1.0], [-0.7, 0.7], [-0.2, 0.2], [-0.4, 0.4]]),
}
BAR_BEATS = {(4, 4): 4, (3, 4): 3, (6, 8): 2, (12, 8): 4}


def _template(meter, tw):
    M = BAR_BEATS[meter]
    return tw * _T_TONAL[M] + (1.0 - tw) * _T_DRUM[M]


def _z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-9)


def _fixed_phase_scores(E):
    K, M = E.shape
    return np.array([E[np.arange(K), (np.arange(K) - ph) % M].sum() for ph in range(M)])


def _band_onsets(F):
    """Onset strength in drum-relevant bands: kick (30-120 Hz), snare crack (1.5-5 kHz),
    cymbals (> 7 kHz). Cached on F."""
    bo = getattr(F, "_mf_bands", None)
    if bo is not None:
        return bo
    import scipy.signal
    n_fft = 1024
    y = np.pad(F.y, n_fft // 2, mode="reflect")
    fr = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::F.hop]
    S = np.abs(np.fft.rfft(fr * np.hanning(n_fft)[None, :], axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / F.sr)
    out = []
    for lo, hi in ((30, 120), (1500, 5000), (7000, 11000)):
        e = np.log1p(1e3 * S[:, (freqs >= lo) & (freqs < hi)].sum(axis=1))
        d = np.maximum(0, np.diff(e, prepend=e[0]))
        out.append(_norm(d))
    F._mf_bands = out
    return out


FEAT_NAMES = ("H", "B", "K", "Sn", "Hh", "D")


def _tonal_weight(F):
    """0 for drum-only audio (flat chroma), 1 for clearly pitched music. Harmonic-change evidence
    is only trusted in proportion (a drum kit's chroma 'changes' with every snare hit)."""
    C = F.chroma
    e = np.abs(F.onset_env[:C.shape[1]])
    act = e > 0.05 * np.percentile(e, 95) if len(e) == C.shape[1] else np.ones(C.shape[1], bool)
    P = C / (C.sum(axis=0, keepdims=True) + 1e-9)
    ent = -(P * np.log(P + 1e-9)).sum(axis=0)
    h = float(np.median(ent[act])) if act.any() else float(np.median(ent))
    return float(np.clip((2.2 - h) / 0.35, 0.0, 1.0))


def _beat_features(F, beats):
    fps = F.sr / F.hop
    n = F.chroma.shape[1]
    fr = np.clip(np.round(beats * fps).astype(int), 0, n - 1)
    edges = np.concatenate([fr, [min(n, fr[-1] + int(np.median(np.diff(fr))))]])

    def seg_mean(M):
        cs = np.concatenate([np.zeros((M.shape[0], 1)), np.cumsum(M, axis=1)], axis=1)
        a, b = edges[:-1], np.maximum(edges[1:], edges[:-1] + 1)
        b = np.minimum(b, M.shape[1])
        return (cs[:, b] - cs[:, a]) / np.maximum(b - a, 1)[None, :]

    def change(M):
        S = seg_mean(M)
        S = S / (np.linalg.norm(S, axis=0, keepdims=True) + 1e-9)
        ch = np.zeros(S.shape[1])
        ch[1:] = 1 - np.sum(S[:, 1:] * S[:, :-1], axis=0)
        ch[0] = np.median(ch[1:]) if len(ch) > 1 else 0
        return ch
    H = change(F.chroma)
    B = change(F.bass_chroma)
    kick, snare, hat = _band_onsets(F)
    o = _norm(F.onset_env)
    pv = lambda x: _peak_vals(x, np.minimum(fr + 1, len(x) - 2))
    X = np.stack([_z(H), _z(B), _z(pv(kick)), _z(pv(snare)), _z(pv(hat)), _z(pv(o))])
    return np.nan_to_num(X)


VIT_EPS = 0.003


def _viterbi_meter(E, eps=None):
    """E[k, p]: emission score of beat k at bar position p. Positions advance by one per beat;
    with prob eps the tracker has dropped (skip one position) or added (stay) a beat.
    Returns (best path positions, best total score)."""
    eps = VIT_EPS if eps is None else eps
    K, M = E.shape
    lstay, lskip, lnext = np.log(eps), np.log(eps), np.log(1 - 2 * eps)
    if M == 2:
        lskip = -np.inf
    D = E[0].copy()
    bp = np.zeros((K, M), int)
    for k in range(1, K):
        nxt = np.roll(D, 1) + lnext       # from p-1
        stay = D + lstay
        skip = np.roll(D, 2) + lskip      # from p-2
        stack = np.stack([nxt, stay, skip])
        a = np.argmax(stack, axis=0)
        D = stack[a, np.arange(M)] + E[k]
        bp[k] = np.where(a == 0, (np.arange(M) - 1) % M, np.where(a == 1, np.arange(M), (np.arange(M) - 2) % M))
    p = int(np.argmax(D)); best = float(D[p])
    path = [p]
    for k in range(K - 1, 0, -1):
        p = int(bp[k, p]); path.append(p)
    return np.asarray(path[::-1]), best


def _profiles(X, M, seg=32):
    """Per-segment position profiles (phase 0 = first beat of each segment is position k % M)."""
    K = X.shape[1]
    pos = np.arange(K) % M
    out = []
    for s in range(0, max(1, K - seg // 2), seg):
        e = min(K, s + seg)
        if e - s < 2 * M:
            continue
        P = np.stack([X[:, s:e][:, pos[s:e] == p].mean(axis=1) for p in range(M)], axis=1)
        out.append(P)
    return out


def _bar_periodicity(X, M):
    """How strongly the beat features repeat every M beats: mean over segments of the
    variance of the position profile (phase-free), weighted per feature."""
    w = np.array([1.0, 0.8, 1.0, 1.0, 0.5, 0.5])
    profs = _profiles(X, M)
    if not profs:
        return 0.0
    return float(np.mean([np.sum(w * P.var(axis=1)) for P in profs]))


def meter_and_downbeats_wip(F, beats):
    # EXPERIMENTAL, not used: renamed so analysis.py keeps its baseline meter/downbeat code.
    # On the eval set it raised GuitarSet-comp downbeat F (0.14 -> 0.24) but lowered it on
    # solo guitar (0.24 -> 0.09) and synthetic songs (0.72 -> 0.69). Rename back to
    # meter_and_downbeats to try it again once it beats the baseline everywhere.
    beats = np.asarray(beats, float)
    st = getattr(F, "_mf_beats", None)
    compound = bool(st and st.get("compound") and len(st["beats"]) == len(beats) and np.allclose(st["beats"], beats))
    if len(beats) < 8:
        return 4, beats[:1], {"numerator": 4, "denominator": 4, "confidence": 0.0, "downbeat_confidence": 0.0,
                              "subdivision": 3 if compound else 2}
    X = _beat_features(F, beats)                      # (6, K)
    tw = _tonal_weight(F)
    # ---- meter: bar-level periodicity of the evidence (3 vs 4 beats; for compound beats also 2)
    per = {M: _bar_periodicity(X, M) for M in (2, 3, 4)}
    # 4-beat profiles have more free means than 3-beat ones: correct the noise floor
    s3, s4 = per[3] * (4 / 3), per[4] * 1.1
    if compound and s4 >= s3:
        # a 4-beat grouping always explains at least as much as the nested 2-beat one
        score = {(6, 8): per[2] * 1.35, (12, 8): per[4]}
    elif compound:
        # three beats per bar, each divided in three: a waltz with triplets is
        # notated 3/4 far more often than 9/8
        score = {(3, 4): s3, (12, 8): s4}
    else:
        score = {(4, 4): s4, (3, 4): s3}
    best = max(score, key=score.get)
    other = [m for m in score if m != best][0]
    meter_margin = (score[best] - score[other]) / (score[best] + 1e-9)
    M = BAR_BEATS[best]
    # ---- downbeat phase: musical template, Viterbi over bar position (allows a dropped / extra beat)
    T = _template(best, tw)
    E1 = X.T @ T
    E2 = E1
    path, _ = _viterbi_meter(E2)
    down = beats[path == 0]
    fixed = _fixed_phase_scores(E2) / len(beats)
    fs = np.sort(fixed)[::-1]
    db_margin = (fs[0] - fs[1]) if len(fs) > 1 else 1.0
    meter = {"numerator": int(best[0]), "denominator": int(best[1]),
             "confidence": round(float(np.clip(meter_margin * 2, 0, 1)), 3),
             "downbeat_confidence": round(float(np.clip(db_margin / 0.5, 0, 1)), 3),
             "subdivision": 3 if compound else 2}
    if compound and best[1] == 8:
        meter["beat_unit"] = "dotted quarter"
    return int(M), down, meter
