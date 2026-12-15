"""Audio analysis behind context.analyze(): beats -> meter/downbeats -> key -> chords.

Each stage lives in its own function so it can be improved and measured separately
(packages/eval_context/run_eval.py scores every stage against ground truth).
"""
from __future__ import annotations

import numpy as np
import librosa

from . import rhythm
from .context import MusicalContext, PC_NAMES

SR = 22050
HOP = 512
import os as _os
FAST_HPSS = _os.environ.get("MUSIFIND_SLOW_HPSS") != "1"


def _progress(cb, frac, msg):
    if cb:
        try:
            cb(frac, msg)
        except Exception:
            pass


# ---------------------------------------------------------------------------- features
class Features:
    """Everything computed from the audio once, shared by all stages."""

    def __init__(self, path: str):
        y, sr = librosa.load(path, sr=SR, mono=True)
        self.y, self.sr, self.hop = y, sr, HOP
        self.duration = len(y) / sr
        self.onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
        if FAST_HPSS:
            # Harmonic/percussive split on the CQT (216 bins) instead of the STFT (1025 bins):
            # same idea, ~8x cheaper. Bass chroma reuses the low CQT bins.
            fmin = librosa.note_to_hz("C1")
            C = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP, fmin=fmin, n_bins=36 * 7,
                                   bins_per_octave=36))
            H, _ = librosa.decompose.hpss(C, margin=2.0, kernel_size=(17, 17))
            self.chroma = librosa.feature.chroma_cqt(C=H[: 36 * 6], sr=sr, hop_length=HOP,
                                                     fmin=fmin, bins_per_octave=36)
            lo = 36 * 4 // 12        # E1 is 4 semitones above C1
            self.bass_chroma = librosa.feature.chroma_cqt(C=H[lo: lo + 72], sr=sr, hop_length=HOP,
                                                          fmin=librosa.note_to_hz("E1"),
                                                          bins_per_octave=36)
        else:
            y_h = librosa.effects.harmonic(y, margin=2.0)
            self.chroma = librosa.feature.chroma_cqt(y=y_h, sr=sr, hop_length=HOP, n_octaves=6,
                                                     bins_per_octave=36)
            self.bass_chroma = librosa.feature.chroma_cqt(y=y_h, sr=sr, hop_length=HOP,
                                                          fmin=librosa.note_to_hz("E1"), n_octaves=2,
                                                          bins_per_octave=36)
        self.low_onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, fmax=180, n_mels=32)
        self.times = librosa.frames_to_time(np.arange(self.chroma.shape[1]), sr=sr, hop_length=HOP)


# ---------------------------------------------------------------------------- beats
def track_beats(F: Features):
    tempo, beats = librosa.beat.beat_track(onset_envelope=F.onset_env, sr=F.sr, hop_length=F.hop,
                                           units="time")
    beats = np.asarray(beats, float)
    info = {"beat_method": "librosa.beat.beat_track"}
    if len(beats) < 4:
        beats = np.arange(0, F.duration, 0.5)
        info["beat_fallback"] = "no reliable beats found; fixed 120 BPM grid"
    ibi = float(np.polyfit(np.arange(len(beats)), beats, 1)[0]) if len(beats) >= 8 \
        else float(np.median(np.diff(beats)))
    return beats, 60.0 / ibi, info


# ---------------------------------------------------------------------------- meter
def meter_and_downbeats(F: Features, beats: np.ndarray):
    frames = np.clip(librosa.time_to_frames(beats, sr=F.sr, hop_length=F.hop), 0, F.chroma.shape[1] - 1)
    sync = librosa.util.sync(F.chroma, frames, aggregate=np.median)
    c = sync[:, 1:len(beats) + 1]
    c = c / (np.linalg.norm(c, axis=0, keepdims=True) + 1e-9)
    nov = np.zeros(len(beats))
    n = c.shape[1]
    nov[1:n] = 1 - np.sum(c[:, 1:] * c[:, :-1], axis=0)[: n - 1]
    lowb = np.array([F.low_onset[max(0, f - 2): f + 3].max() if f < len(F.low_onset) else 0
                     for f in frames])
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    scores = z(nov) + 0.5 * z(lowb)
    bpb, phase, margin, meter_margin = rhythm.choose_meter_and_phase(scores)
    downbeats = beats[phase::bpb]
    meter = {"numerator": int(bpb), "denominator": 4,
             "confidence": round(float(np.clip(meter_margin, 0, 1)), 3),
             "downbeat_confidence": round(float(np.clip(margin, 0, 1)), 3)}
    return bpb, downbeats, meter


# ---------------------------------------------------------------------------- key
# Temperley (Kostka-Payne) profiles: better than Krumhansl on pop/rock chroma.
KP_MAJOR = np.array([0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400])
KP_MINOR = np.array([0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330])
MAJOR_FIFTHS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def key_dict(tonic, mode, confidence):
    rel_major = tonic if mode == "major" else (tonic + 3) % 12
    fifths = MAJOR_FIFTHS[rel_major]
    names = FLAT_NAMES if fifths < 0 else SHARP_NAMES
    return {"tonic_pc": int(tonic), "mode": mode, "fifths": int(fifths),
            "name": f"{names[tonic]} {mode}", "confidence": round(float(confidence), 3)}


def key_scores(profile12: np.ndarray) -> np.ndarray:
    """24 correlations: index tonic*2 + (0 major, 1 minor)."""
    out = np.zeros(24)
    for t in range(12):
        out[2 * t] = np.corrcoef(profile12, np.roll(KP_MAJOR, t))[0, 1]
        out[2 * t + 1] = np.corrcoef(profile12, np.roll(KP_MINOR, t))[0, 1]
    return np.nan_to_num(out)


def estimate_key(F: Features, chords=None):
    prof = F.chroma.sum(axis=1) + 0.5 * F.bass_chroma.sum(axis=1)
    s = key_scores(prof)
    order = np.argsort(s)[::-1]
    best = int(order[0])
    conf = float(np.clip((s[order[0]] - s[order[1]]) * 5, 0, 1))
    k = key_dict(best // 2, "major" if best % 2 == 0 else "minor", conf)
    return k, [dict(k, start=0.0, end=F.duration)]


# ---------------------------------------------------------------------------- chords
def estimate_chords(F: Features, beats, key):
    from . import chords as chords_mod
    return chords_mod.estimate(F, beats, key)


# ---------------------------------------------------------------------------- driver
def _stage(module, name, default):
    """Use the improved stage from its own module when present (beats.py, keyest.py, ...)."""
    try:
        mod = __import__(f"{__package__}.{module}", fromlist=[name])
        return getattr(mod, name)
    except (ImportError, AttributeError):
        return default


def analyze_audio(path: str, progress=None) -> MusicalContext:
    _progress(progress, 0.0, "Analysing the whole song")
    F = Features(path)
    beats, tempo, info = _stage("beats", "track_beats", track_beats)(F)
    _progress(progress, 0.3, "Finding bar lines")
    bpb, downbeats, meter = _stage("beats", "meter_and_downbeats", meter_and_downbeats)(F, beats)
    _progress(progress, 0.5, "Finding the key")
    try:
        from . import keyest
        key, key_segments = keyest.estimate_key(F, beats)
        info["key_method"] = "chord-based (diatonic fit, tonic chord, cadences) + chroma profile"
    except ImportError:
        key, key_segments = estimate_key(F)
    _progress(progress, 0.7, "Finding chords")
    try:
        chords = estimate_chords(F, beats, key)
    except ImportError:
        chords = []
    info.setdefault("key_method", "Temperley profiles on harmonic chroma + bass")
    _progress(progress, 1.0, "Song analysed")
    return MusicalContext(beats=beats, downbeats=downbeats, tempo_bpm=tempo, beats_per_bar=bpb,
                          meter=meter, key=key, key_segments=key_segments, chords=chords,
                          duration=F.duration, info=info)
