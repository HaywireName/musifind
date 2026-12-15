"""Shared musical context for one song: beats, tempo, meter, bar lines, key(s) and chords.

Computed ONCE per song from the full mix (never from one isolated stem) and shared by
every instrument, so the guitar, piano and drum scores agree on tempo, bar lines, key
signature and harmony. Nothing here creates notes: it is the "music theory prior"
that per-instrument code uses to decide between plausible readings of the audio.

Public API (stable; the guitar / piano / drums threads build on it):

    ctx = analyze(mix_wav, cache_dir=None)            # -> MusicalContext (cached by file hash)
    ctx = MusicalContext.from_dict(d); d = ctx.to_dict()

    ctx.beats              np.ndarray, beat times (s), tracked on the mix
    ctx.downbeats          np.ndarray, bar-line times (s)
    ctx.tempo_bpm          float, average tempo
    ctx.beats_per_bar      int (3 or 4; 6/8 reported as beats_per_bar=2, beat_unit=8... see meter)
    ctx.meter              dict(numerator, denominator, confidence)
    ctx.key                dict(tonic_pc, mode, fifths, name, confidence)   # global key
    ctx.key_segments       list[dict(start, end, tonic_pc, mode, fifths, name, confidence)]
    ctx.chords             list[dict(start, end, label, root_pc, quality, pcs, bass_pc, confidence)]
                           label is mir_eval style ("C:maj", "A:min7", "N" = no chord)

    ctx.key_at(t)                  -> key dict in force at time t
    ctx.chord_at(t)                -> chord dict at time t (or the "N" chord)
    ctx.scale_pcs(t)               -> set of 7 pitch classes of the key at t
    ctx.pc_prior(t0, t1)           -> np.ndarray(12), how expected each pitch class is in
                                      [t0, t1): chord tones > scale tones > chromatic, sums to 1
    ctx.note_prior(pitch, t0, t1)  -> float in (0, 1]: 1 = chord tone, ~0.5 scale tone,
                                      ~0.15 chromatic. A *prior*, not a verdict: only use it to
                                      break ties between readings the audio already supports.
    ctx.beat_position(t)           -> (bar_index, beat_in_bar_float); bar 0 = first full bar
    ctx.metric_weight(t)           -> 1.0 downbeat, 0.75 mid-bar strong beat, 0.5 beat,
                                      0.25 8th, 0.125 16th off-beat
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10, 11)   # natural minor + leading tone (harmonic minor)
NO_CHORD = {"start": 0.0, "end": 0.0, "label": "N", "root_pc": None, "quality": None,
            "pcs": [], "bass_pc": None, "confidence": 0.0}
CACHE_VERSION = 1


@dataclass
class MusicalContext:
    beats: np.ndarray
    downbeats: np.ndarray
    tempo_bpm: float
    beats_per_bar: int
    meter: dict
    key: dict
    key_segments: list = field(default_factory=list)
    chords: list = field(default_factory=list)
    duration: float = 0.0
    info: dict = field(default_factory=dict)   # method names, confidences, warnings

    # ------------------------------------------------------------------ lookups
    def key_at(self, t: float) -> dict:
        for seg in self.key_segments:
            if seg["start"] <= t < seg["end"]:
                return seg
        return self.key

    def chord_at(self, t: float) -> dict:
        if not self.chords:
            return NO_CHORD
        starts = [c["start"] for c in self.chords]
        i = int(np.searchsorted(starts, t, side="right")) - 1
        if 0 <= i < len(self.chords) and t < self.chords[i]["end"]:
            return self.chords[i]
        return NO_CHORD

    def scale_pcs(self, t: float) -> set:
        k = self.key_at(t)
        scale = MAJOR_SCALE if k["mode"] == "major" else MINOR_SCALE
        return {(k["tonic_pc"] + s) % 12 for s in scale}

    def pc_prior(self, t0: float, t1: Optional[float] = None) -> np.ndarray:
        """Expected-ness of each pitch class over [t0, t1), mixing chord and key."""
        t1 = t0 + 1e-3 if t1 is None or t1 <= t0 else t1
        w = np.full(12, 0.15)
        for pc in self.scale_pcs((t0 + t1) / 2):
            w[pc] = 0.5
        # chord tones, weighted by how much of [t0, t1) each chord covers
        span = t1 - t0
        for c in self.chords:
            ov = min(t1, c["end"]) - max(t0, c["start"])
            if ov <= 0 or c["label"] == "N":
                continue
            share = min(1.0, ov / span) * (0.5 + 0.5 * float(c.get("confidence", 0.5)))
            for pc in c["pcs"]:
                w[pc] = max(w[pc], 0.5 + 0.5 * share)
        return w / w.sum()

    def note_prior(self, pitch: int, t0: float, t1: Optional[float] = None) -> float:
        p = self.pc_prior(t0, t1)
        return float(p[pitch % 12] / p.max())

    def beat_position(self, t: float):
        """(bar index, beat-in-bar as float). Bars counted from the first downbeat."""
        grid = self._grid()
        b = float(np.interp(t, grid, np.arange(len(grid)))) - self._grid_first_downbeat_index()
        bpb = self.beats_per_bar
        return int(np.floor(b / bpb)), b - bpb * np.floor(b / bpb)

    def metric_weight(self, t: float) -> float:
        _, pos = self.beat_position(t)
        frac = pos - np.floor(pos + 1e-6)
        near = lambda x: abs(x - round(x)) < 0.06
        if near(pos) and int(round(pos)) % self.beats_per_bar == 0:
            return 1.0
        if near(pos) and self.beats_per_bar == 4 and int(round(pos)) % 4 == 2:
            return 0.75
        if near(pos):
            return 0.5
        if abs(frac - 0.5) < 0.06:
            return 0.25
        return 0.125

    # ------------------------------------------------------------------ helpers
    def _grid(self):
        if not hasattr(self, "_grid_cache"):
            from .rhythm import extend_grid
            b = self.beats if len(self.beats) >= 2 else np.arange(0, max(self.duration, 1) + 1, 0.5)
            self._grid_cache = extend_grid(b, -8.0, self.duration + 8.0)
        return self._grid_cache

    def _grid_first_downbeat_index(self):
        g = self._grid()
        if len(self.downbeats):
            return int(np.argmin(np.abs(g - self.downbeats[0])))
        return int(np.argmin(np.abs(g - (self.beats[0] if len(self.beats) else 0.0))))

    def downbeat_phase_on(self, beats: np.ndarray) -> int:
        """Index (mod beats_per_bar) of the first downbeat within a given beat array."""
        if not len(self.downbeats) or not len(beats):
            return 0
        i = int(np.argmin(np.abs(beats - self.downbeats[0])))
        return i % self.beats_per_bar

    # ------------------------------------------------------------------ (de)serialise
    def to_dict(self) -> dict:
        return {"version": CACHE_VERSION, "beats": [round(float(x), 4) for x in self.beats],
                "downbeats": [round(float(x), 4) for x in self.downbeats],
                "tempo_bpm": round(float(self.tempo_bpm), 2), "beats_per_bar": int(self.beats_per_bar),
                "meter": self.meter, "key": self.key, "key_segments": self.key_segments,
                "chords": self.chords, "duration": round(float(self.duration), 3), "info": self.info}

    @classmethod
    def from_dict(cls, d: dict) -> "MusicalContext":
        return cls(beats=np.asarray(d["beats"], float), downbeats=np.asarray(d["downbeats"], float),
                   tempo_bpm=float(d["tempo_bpm"]), beats_per_bar=int(d["beats_per_bar"]),
                   meter=d["meter"], key=d["key"], key_segments=d.get("key_segments", []),
                   chords=d.get("chords", []), duration=float(d.get("duration", 0.0)),
                   info=d.get("info", {}))


# ---------------------------------------------------------------------------- analysis
def _file_hash(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def analyze(mix_wav: str, cache_dir: Optional[str] = None, progress=None) -> MusicalContext:
    """Analyse the full mix once. Cached as <cache_dir>/context-<hash>.json when cache_dir
    is given (the backend passes the job folder, so every instrument reuses it)."""
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"context-v{CACHE_VERSION}-{_file_hash(mix_wav)}.json")
        if os.path.exists(cache_path):
            try:
                with open(cache_path) as f:
                    return MusicalContext.from_dict(json.load(f))
            except Exception:
                pass
    from . import analysis
    ctx = analysis.analyze_audio(mix_wav, progress=progress)
    if cache_path:
        tmp = cache_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(ctx.to_dict(), f)
        os.replace(tmp, cache_path)
    return ctx
