"""Piano key signature and pitch spelling, from the notes alone.

Music-theory model (all in "line of fifths" terms: ... Bb=-2 F=-1 C=0 G=1 D=2 ... F#=6 C#=7,
so a letter name + accidental is one integer and enharmonics are 12 apart):

1. Local keys. The piece is cut into 4-quarter segments. Each segment's set of pitch classes
   is scored against the 24 keys with Temperley's (Kostka-Payne) key profiles, which are
   probabilities that a scale degree occurs in a segment of music in that key. A Viterbi path
   with a fixed modulation cost finds the key of every segment: tonal music stays in a key
   for a while and modulates rarely.
2. Key signature. Pieces open in the home key, so the signature is the key of the opening
   segment of that path (with its relative major/minor sharing the signature). Enharmonic
   keys follow common practice: at most 6 flats/sharps for major keys except F#/Gb,
   Eb minor rather than D# minor.
3. Spelling. Each note gets the spelling (among its enharmonic names) closest on the line of
   fifths to (a) the centre of its local key and (b) the centre of gravity of the notes
   sounding around it (Temperley / Chew-Chen / Meredith ps13 idea: notes heard together are
   spelled so they sit compactly on the line of fifths, so chords come out as stacked thirds:
   E-G#-B, not E-Ab-B). The local-key centre sits a little sharp of the tonic in major
   (raised 4th/5th/1st from secondary dominants are more common than lowered degrees) and
   just above the tonic in minor (raised 6th and 7th, e.g. G# in A minor), so the usual
   chromatic notes come out right: Bb and F# in C major, G# in A minor, B natural (not Cb)
   in F minor.
"""
from __future__ import annotations

import numpy as np

# Temperley (2007), Kostka-Payne corpus: P(scale degree present in a segment | key)
T_MAJOR = np.array([0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400])
T_MINOR = np.array([0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330])

SEG_Q = 16            # segment length in 16ths (4 quarters)
MODULATION = -7.0     # log-cost of a key change between segments
MAJOR_CENTRE = 2.5    # centre of a major key on the line of fifths, relative to its tonic
MINOR_CENTRE = 1.5    # ... of a minor key (raised 6th/7th pull it sharp of the tonic)
SIGMA_Q = 4.0         # time scale (16ths) of the "notes heard together" neighbourhood
KEY_PULL = 0.5        # weight of the local-key centre vs. the neighbourhood centre
HOME_PULL = 0.3       # enharmonic choice of a local key: few accidentals, near the home key

STEPS_BY_FIFTHS = "FCGDAEB"         # line-of-fifths order of the letters (F = -1)
STEP_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def lof_to_name(q: int):
    """Line-of-fifths position -> (step, alter)."""
    return STEPS_BY_FIFTHS[(q + 1) % 7], (q + 1) // 7


def name_to_lof(step: str, alter: int) -> int:
    return STEPS_BY_FIFTHS.index(step) - 1 + 7 * alter


def lof_candidates(pc: int):
    """All spellings of a pitch class with at most a double sharp / double flat."""
    q0 = (pc * 7) % 12
    return [q for q in (q0 - 12, q0, q0 + 12) if -15 <= q <= 19]


def spelled_tuple(pitch: int, q: int):
    """(step, alter, written octave). The octave follows the letter: B#3 sounds as C4."""
    step, alter = lof_to_name(q)
    return step, alter, (pitch - alter - STEP_PC[step]) // 12 - 1


def key_name(fifths: int, mode: str) -> str:
    step, alter = lof_to_name(fifths if mode == "major" else fifths + 3)
    return f"{step}{'#' * alter if alter > 0 else 'b' * -alter} {mode}"


def signature_of(tonic_pc: int, mode: str, home: int | None = None) -> int:
    """Key-signature fifths for a key. With home=None (the global key): common-practice
    choice, at most 6 accidentals (Gb major -6, Db major -5, Eb minor -6, G# minor +5).
    With a home signature (a local key): few accidentals, but stay near the home key."""
    rel_major = tonic_pc if mode == "major" else (tonic_pc + 3) % 12
    cands = [q for q in lof_candidates(rel_major)]
    if home is None:
        # Six flats beats six sharps (Gb major / Eb minor rather than F# major / D# minor):
        # the more common piano spelling, and what the dev scores use (2 of 3).
        return min(cands, key=lambda q: (abs(q), q))
    return min(cands, key=lambda q: abs(q) + HOME_PULL * abs(q - home))


def _segment_profiles(notes, t0, n_seg):
    present = np.zeros((n_seg, 12))
    for n in notes:
        s = (n.start_q - t0) // SEG_Q
        e = max(s, (n.start_q + max(1, n.dur_q or 1) - 1 - t0) // SEG_Q)
        present[s:min(e, n_seg - 1) + 1, n.pitch % 12] = 1
    return present


def _key_loglik(present):
    """(segments, 24) log-likelihood; keys 0-11 major tonics, 12-23 minor tonics."""
    out = np.zeros((len(present), 24))
    for m, prof in enumerate((T_MAJOR, T_MINOR)):
        for t in range(12):
            p = np.roll(prof, t)
            out[:, m * 12 + t] = present @ np.log(p) + (1 - present) @ np.log(1 - p)
    return out


def _viterbi(L, change=None):
    change = MODULATION if change is None else change
    S, K = L.shape
    dp = L[0].copy()
    back = np.zeros((S, K), int)
    for s in range(1, S):
        best, arg = dp.max(), int(dp.argmax())
        stay = dp >= best + change
        back[s] = np.where(stay, np.arange(K), arg)
        dp = np.where(stay, dp, best + change) + L[s]
    path = [int(dp.argmax())]
    for s in range(S - 1, 0, -1):
        path.append(int(back[s, path[-1]]))
    return path[::-1]


def analyse_keys(notes):
    """Global key dict + per-segment local keys [(tonic_pc, mode), ...] and the first q."""
    if not notes:
        return {"fifths": 0, "mode": "major", "name": "C major", "confidence": 0.0}, [], 0
    t0 = min(n.start_q for n in notes)
    n_seg = (max(n.start_q for n in notes) - t0) // SEG_Q + 1
    L = _key_loglik(_segment_profiles(notes, t0, n_seg))
    path = _viterbi(L)
    local = [(k % 12, "major" if k < 12 else "minor") for k in path]
    home = path[0]
    tonic, mode = local[0]
    fifths = signature_of(tonic, mode)
    # confidence: how clearly the opening (until the first modulation) prefers this key
    span = next((i for i, k in enumerate(path) if k != home), len(path))
    tot = L[:span].sum(0)
    second = np.max(np.delete(tot, home))
    conf = float(np.clip((tot[home] - second) / (2.0 * span), 0, 1))
    return ({"fifths": fifths, "mode": mode, "name": key_name(fifths, mode),
             "confidence": conf, "local_keys": len(set(path))}, local, t0)


def _key_centre(fifths, mode):
    return fifths + (MAJOR_CENTRE if mode == "major" else 3 + MINOR_CENTRE)


def _context_key(context):
    k = getattr(context, "key", None)
    if isinstance(k, dict) and "fifths" in k:
        return {"fifths": int(k["fifths"]), "mode": k.get("mode", "major"),
                "name": k.get("name") or key_name(int(k["fifths"]), k.get("mode", "major")),
                "confidence": float(k.get("confidence", 1.0))}
    return None


def key_and_spelling(notes, bpb=4, context=None, iterations=3):
    """Estimate the key signature and set n.spelled = (step, alter, octave) on every note.

    context (optional): shared musical context with .key (dict with 'fifths') and/or
    .key_at(t_seconds) -> dict with 'fifths' (and 'mode'); used instead of our own analysis.
    """
    key, local, t0 = analyse_keys(notes)
    if not notes:
        return key
    ck = _context_key(context) if context is not None else None
    if ck is not None:
        key = {**ck, "source": "context"}
    home = key["fifths"]

    # local-key centre of every note
    centre = np.empty(len(notes))
    key_at = getattr(context, "key_at", None) if context is not None else None
    for i, n in enumerate(notes):
        lk = key_at(n.onset) if key_at is not None else None
        if isinstance(lk, dict) and "fifths" in lk:
            centre[i] = _key_centre(int(lk["fifths"]), lk.get("mode", "major"))
        else:
            tonic, mode = local[min(len(local) - 1, (n.start_q - t0) // SEG_Q)]
            centre[i] = _key_centre(signature_of(tonic, mode, home), mode)

    # spell against the local key, then iterate with the neighbourhood centre of gravity
    order = sorted(range(len(notes)), key=lambda i: notes[i].start_q)
    t = np.array([notes[i].start_q for i in order], float)
    w = np.array([max(0.05, notes[i].offset - notes[i].onset) for i in order])
    c0 = centre[order]
    cands = [lof_candidates(notes[i].pitch % 12) for i in order]
    q = np.array([min(c, key=lambda x: abs(x - g)) for c, g in zip(cands, c0)], float)
    reach = 4 * SIGMA_Q
    lo = np.searchsorted(t, t - reach, "left")
    hi = np.searchsorted(t, t + reach, "right")
    for _ in range(iterations):
        new = q.copy()
        for j in range(len(t)):
            a, b = lo[j], hi[j]
            g = np.exp(-0.5 * ((t[a:b] - t[j]) / SIGMA_Q) ** 2) * w[a:b]
            g[j - a] = 0.0                       # the note's own spelling does not count
            cog = float(g @ q[a:b] / g.sum()) if g.sum() > 0 else c0[j]
            new[j] = min(cands[j], key=lambda x: KEY_PULL * abs(x - c0[j]) + abs(x - cog))
        q = new
    for j, i in enumerate(order):
        notes[i].spelled = spelled_tuple(notes[i].pitch, int(q[j]))
    return key
