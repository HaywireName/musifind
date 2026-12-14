"""Beat tracking and quantization.

Notes are quantized against the *tracked beat grid*, not a fixed tempo, so
gradual tempo drift in a live recording does not push notes off the grid.

Assumptions (all reported in the output as guesses):
  * 4/4 or 3/4 only, chosen from beat-level harmonic change + low-end accents
  * 16th-note grid (no triplets / swing yet)
  * downbeat phase chosen as the beat phase with the most accented onsets
"""
from __future__ import annotations

import numpy as np
import librosa

SUBDIV = 4          # 16ths per beat
BEATS_PER_BAR = 4   # 4/4 assumed
BAR_Q = SUBDIV * BEATS_PER_BAR


def track_beats(audio_path: str, sr: int = 22050):
    """Return (beat_times, tempo_bpm, info). Uses librosa's dynamic-programming tracker."""
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    duration = len(y) / sr
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    beats = np.asarray(beats, dtype=float)
    info = {"method": "librosa.beat.beat_track", "audio": audio_path}
    if len(beats) < 4 or tempo <= 0:
        # Not enough rhythmic evidence: fall back to a fixed 120 BPM grid and say so.
        tempo = 120.0
        beats = np.arange(0, duration + 0.5, 60.0 / tempo)
        info["fallback"] = "no reliable beats found; using fixed 120 BPM grid"
    # Beat times sit on ~23 ms frames; a straight-line fit over all beats gives a
    # steadier average tempo than any single interval.
    if len(beats) >= 8:
        ibi = float(np.polyfit(np.arange(len(beats)), beats, 1)[0])
    else:
        ibi = float(np.median(np.diff(beats)))
    tempo = 60.0 / ibi
    return beats, tempo, duration, info


def extend_grid(beats: np.ndarray, start: float, end: float) -> np.ndarray:
    """Extend the beat grid before the first and after the last beat using local IBI."""
    beats = list(beats)
    head_ibi = np.median(np.diff(beats[:5])) if len(beats) > 1 else 0.5
    tail_ibi = np.median(np.diff(beats[-5:])) if len(beats) > 1 else 0.5
    while beats[0] > start - 1e-6:
        beats.insert(0, beats[0] - head_ibi)
    while beats[-1] < end + tail_ibi:
        beats.append(beats[-1] + tail_ibi)
    return np.asarray(beats)


def time_to_beat(t, grid):
    """Fractional beat index of time t on the (extended) grid, by linear interpolation."""
    return np.interp(t, grid, np.arange(len(grid)))


def beat_features(audio_path: str, beats: np.ndarray, sr: int = 22050):
    """Per-beat downbeat evidence from audio: harmonic change (chroma novelty) and
    low-frequency onsets (kick / bass). Bar lines usually fall where both peak."""
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    hop = 512
    frames = librosa.time_to_frames(beats, sr=sr, hop_length=hop)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    frames = np.clip(frames, 0, chroma.shape[1] - 1)
    sync = librosa.util.sync(chroma, frames, aggregate=np.median)  # segment i = beats[i-1]..beats[i]
    # chroma for the beat starting at beats[i] is column i+1
    c = sync[:, 1:len(beats) + 1]
    c = c / (np.linalg.norm(c, axis=0, keepdims=True) + 1e-9)
    nov = np.zeros(len(beats))
    nov[1:c.shape[1]] = 1 - np.sum(c[:, 1:] * c[:, :-1], axis=0)[: c.shape[1] - 1]
    low = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, fmax=180, n_mels=32)
    lowb = np.array([low[max(0, f - 2): f + 3].max() if f < len(low) else 0 for f in frames])

    def z(x):
        return (x - x.mean()) / (x.std() + 1e-9)
    return z(nov) + 0.5 * z(lowb)


def choose_meter_and_phase(beat_scores: np.ndarray, allowed=(4, 3)):
    """Pick beats-per-bar and downbeat phase from per-beat evidence.
    Returns (beats_per_bar, phase, phase_margin, meter_margin)."""
    best = []
    for P in allowed:
        means = np.array([beat_scores[p::P].mean() if len(beat_scores[p::P]) else -9 for p in range(P)])
        order = np.argsort(means)[::-1]
        contrast = means[order[0]] - np.mean(np.delete(means, order[0]))
        best.append((contrast, P, int(order[0]), float(means[order[0]] - means[order[1]])))
    best.sort(reverse=True)
    meter_margin = float(best[0][0] - best[1][0]) if len(best) > 1 else 1.0
    return best[0][1], best[0][2], best[0][3], meter_margin


def choose_downbeat_phase(onset_beats: np.ndarray, weights: np.ndarray) -> tuple[int, float]:
    """Pick which beat (mod 4) is beat 1: the phase where the most weighted onsets land on the beat.
    Returns (phase, margin) where margin in [0,1] is how clearly it won."""
    scores = np.zeros(BEATS_PER_BAR)
    for b, w in zip(onset_beats, weights):
        nearest = int(round(b))
        if abs(b - nearest) < 0.125:  # onset sits on a beat
            scores[nearest % BEATS_PER_BAR] += w
    if scores.sum() == 0:
        return 0, 0.0
    order = np.argsort(scores)[::-1]
    margin = float((scores[order[0]] - scores[order[1]]) / scores.sum())
    return int(order[0]), margin


def quantize(events, grid, phase: int, get_end=True, beats_per_bar: int = BEATS_PER_BAR):
    """Set start_q / dur_q (in 16ths) on events in place.

    Bar 1 starts at the first grid beat with index == phase (mod 4) at or before the
    first event, so an anacrusis becomes leading rests rather than a shifted bar line.
    """
    if not events:
        return 0
    first = min(e.onset for e in events)
    fb = time_to_beat(first, grid)
    bar0 = int(np.floor(fb + 0.25))   # a note slightly ahead of the beat still counts as on it
    while bar0 % beats_per_bar != phase:
        bar0 -= 1
    if bar0 < 0:
        raise ValueError("beat grid not extended far enough before the first note")
    for e in events:
        sb = time_to_beat(e.onset, grid) - bar0
        e.start_q = max(0, int(round(sb * SUBDIV)))
        if get_end:
            eb = time_to_beat(e.offset, grid) - bar0
            end_q = int(round(eb * SUBDIV))
            e.dur_q = max(1, end_q - e.start_q)
    return bar0


def bar0_time(grid, bar0):
    if not 0 <= bar0 < len(grid):
        raise ValueError("bar 1 fell outside the beat grid")
    return float(grid[bar0])
