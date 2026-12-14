"""Key-signature estimation (Krumhansl-Kessler profiles) and pitch spelling."""
from __future__ import annotations

import numpy as np

MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
# circle-of-fifths position of each major tonic pitch class (prefer <= 6 accidentals)
MAJOR_FIFTHS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}


def estimate_key(notes):
    """Duration-weighted pitch-class profile vs. 24 key profiles.

    Returns dict(fifths, mode, name, confidence). confidence is the margin between the
    best and second-best correlation, scaled to 0..1 (not a probability).
    """
    hist = np.zeros(12)
    for n in notes:
        hist[n.pitch % 12] += max(0.05, n.offset - n.onset)
    if hist.sum() == 0:
        return {"fifths": 0, "mode": "major", "name": "C major", "confidence": 0.0}
    scores = []
    for tonic in range(12):
        for mode, prof in (("major", MAJOR), ("minor", MINOR)):
            r = np.corrcoef(hist, np.roll(prof, tonic))[0, 1]
            scores.append((r, tonic, mode))
    scores.sort(reverse=True)
    r, tonic, mode = scores[0]
    rel_major = tonic if mode == "major" else (tonic + 3) % 12
    fifths = MAJOR_FIFTHS[rel_major]
    names = NAMES_FLAT if fifths < 0 else NAMES_SHARP
    conf = float(np.clip((scores[0][0] - scores[1][0]) * 5, 0, 1))
    return {"fifths": fifths, "mode": mode, "name": f"{names[tonic]} {mode}",
            "correlation": float(r), "confidence": conf}


_SHARP_SPELL = [("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
                ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0)]
_FLAT_SPELL = [("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
               ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0)]


def spell(pitch: int, fifths: int):
    """Return (step, alter, octave) for a MIDI pitch in the given key."""
    table = _FLAT_SPELL if fifths < 0 else _SHARP_SPELL
    step, alter = table[pitch % 12]
    octave = pitch // 12 - 1
    # E#/B# and Cb/Fb in extreme keys are not handled; enharmonic simplicity wins.
    return step, alter, octave


def key_alters(fifths: int):
    """Map step -> alter implied by the key signature."""
    sharps_order = ["F", "C", "G", "D", "A", "E", "B"]
    flats_order = ["B", "E", "A", "D", "G", "C", "F"]
    alters = {s: 0 for s in "CDEFGAB"}
    if fifths > 0:
        for s in sharps_order[:fifths]:
            alters[s] = 1
    elif fifths < 0:
        for s in flats_order[:-fifths]:
            alters[s] = -1
    return alters
