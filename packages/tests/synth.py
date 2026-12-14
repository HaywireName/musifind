"""Synthesize test stems with exactly known notes (ground truth), since no reference
datasets are reachable from the build environment. These are SYNTHETIC sounds: they test
the pipeline end to end and give real measured numbers, but they are easier than real
recordings, so scores here are an upper bound, not a claim about real-world accuracy."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import soundfile as sf

SR = 44100
rng = np.random.default_rng(0)


def hz(p):
    return 440.0 * 2 ** ((p - 69) / 12)


def karplus(p, dur, sr=SR):
    n = int(dur * sr)
    period = int(round(sr / hz(p)))
    buf = rng.uniform(-1, 1, period)
    out = np.zeros(n)
    for i in range(n):
        out[i] = buf[i % period]
        buf[i % period] = 0.996 * 0.5 * (buf[i % period] + buf[(i + 1) % period])
    fade = np.ones(n)
    k = min(n, int(0.02 * sr))
    fade[-k:] = np.linspace(1, 0, k)
    return out * fade


def piano_tone(p, dur, sr=SR):
    n = int(dur * sr) + int(0.08 * sr)
    t = np.arange(n) / sr
    f0 = hz(p)
    B = 0.0004
    y = np.zeros(n)
    for k in range(1, 9):
        fk = k * f0 * np.sqrt(1 + B * k * k)
        if fk > sr / 2.2:
            break
        y += (1.0 / k ** 1.2) * np.sin(2 * np.pi * fk * t) * np.exp(-t * (1.2 + 0.6 * k) * (f0 / 440) ** 0.3)
    env = np.ones(n)
    a = int(0.004 * sr)
    env[:a] = np.linspace(0, 1, a)
    rel = int(dur * sr)
    env[rel:] = np.exp(-np.arange(n - rel) / (0.02 * sr))
    return y * env


def place(buf, sig, t, gain):
    i = int(t * SR)
    j = min(len(buf), i + len(sig))
    buf[i:j] += gain * sig[: j - i]


def guitar_piece(bpm=100.0, t0=0.5):
    beat = 60 / bpm
    notes = []
    # bars 1-4: chord strums (whole/half notes), bars 5-8: melody in 8ths and quarters
    chords = [[40, 47, 52, 55, 59, 64], [45, 52, 57, 61, 64], [50, 57, 62, 66], [43, 47, 50, 55, 59, 67]]
    for bar, ch in enumerate(chords):
        for half in range(2):
            start = (bar * 4 + half * 2)
            for i, p in enumerate(ch):
                notes.append((p, start + i * 0.0, 2.0))   # simultaneous (block chord)
    melody = [(64, .5), (66, .5), (67, 1), (69, .5), (71, .5), (72, 1),
              (71, .5), (69, .5), (67, .5), (66, .5), (64, 2),
              (59, 1), (62, 1), (64, .5), (62, .5), (59, 1),
              (57, 1), (55, 1), (52, 2)]
    pos = 16
    for p, d in melody:
        notes.append((p, pos, d))
        pos += d
    return _render(notes, bpm, t0, karplus, 0.25)


def piano_piece(bpm=90.0, t0=0.5):
    notes = []
    prog = [[48, 55, 64, 67, 72], [45, 52, 60, 64, 69], [41, 48, 57, 60, 65], [43, 50, 59, 62, 67]]
    for bar, ch in enumerate(prog * 2):
        base = bar * 4
        notes.append((ch[0], base, 4.0))            # LH whole-note bass
        notes.append((ch[1], base, 2.0))
        notes.append((ch[1], base + 2, 2.0))
        # RH: quarter-note broken chord
        for b in range(4):
            notes.append((ch[2 + (b % 3)], base + b, 1.0))
        if bar % 2 == 1:
            notes.append((ch[4] + 12, base + 2.5, 0.5))  # off-beat 8th accent
    return _render(notes, bpm, t0, piano_tone, 0.2)


def _render(notes, bpm, t0, fn, gain):
    beat = 60 / bpm
    end = max(s + d for _, s, d in notes) * beat + t0 + 2
    buf = np.zeros(int(end * SR))
    truth = []
    for p, s, d in notes:
        on = t0 + s * beat
        dur = d * beat * 0.95
        place(buf, fn(p, dur), on, gain * (0.8 + 0.4 * rng.random()))
        truth.append({"pitch": p, "onset": on, "offset": on + dur, "beat": s, "beats": d})
    buf /= np.max(np.abs(buf)) * 1.1
    return buf, {"bpm": bpm, "t0": t0, "notes": truth}


def drum_piece(bpm=110.0, t0=0.5, bars=8):
    beat = 60 / bpm
    end = t0 + bars * 4 * beat + 2
    buf = np.zeros(int(end * SR))
    truth = []

    def kick():
        n = int(0.3 * SR)
        t = np.arange(n) / SR
        f = 50 + 100 * np.exp(-t * 30)
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 12)

    def snare():
        n = int(0.25 * SR)
        t = np.arange(n) / SR
        noise = rng.normal(0, 1, n)
        from scipy.signal import butter, lfilter
        b, a = butter(2, [1500 / (SR / 2), 8000 / (SR / 2)], "band")
        return 0.6 * lfilter(b, a, noise) * np.exp(-t * 18) + 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25)

    def hat(length=0.06, decay=60):
        n = int(max(length, 0.06) * SR)
        t = np.arange(n) / SR
        from scipy.signal import butter, lfilter
        b, a = butter(4, 7000 / (SR / 2), "high")
        return 0.5 * lfilter(b, a, rng.normal(0, 1, n)) * np.exp(-t * decay)

    sounds = {"kick": kick, "snare": snare, "hihat_closed": hat,
              "crash": lambda: hat(1.5, 2.5) * 1.4}
    for bar in range(bars):
        b0 = bar * 4
        hits = []
        for e in range(8):
            hits.append(("hihat_closed", b0 + e * 0.5))
        hits += [("kick", b0), ("kick", b0 + 2.5 if bar % 2 else b0 + 2), ("snare", b0 + 1), ("snare", b0 + 3)]
        if bar % 4 == 0:
            hits.append(("crash", b0))
            hits = [h for h in hits if not (h[0] == "hihat_closed" and h[1] == b0)]
        for comp, s in hits:
            on = t0 + s * beat
            place(buf, sounds[comp](), on, 0.5)
            truth.append({"component": comp, "onset": on, "beat": s})
    buf /= np.max(np.abs(buf)) * 1.1
    return buf, {"bpm": bpm, "t0": t0, "events": truth}


def bass_leak(guitar_truth, bpm, length):
    """Bass line (E1/A1 region) to mix *under* the guitar stem as simulated leakage."""
    beat = 60 / bpm
    buf = np.zeros(length)
    for bar, root in enumerate([28, 33, 38, 31]):
        for b in range(4):
            on = guitar_truth["t0"] + (bar * 4 + b) * beat
            place(buf, piano_tone(root, beat * 0.9), on, 1.0)
    return buf


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name, fn in (("guitar", guitar_piece), ("piano", piano_piece), ("drums", drum_piece)):
        y, truth = fn()
        sf.write(os.path.join(out, f"{name}.wav"), np.stack([y, y], 1), SR)
        json.dump(truth, open(os.path.join(out, f"{name}.truth.json"), "w"), indent=1)
    # guitar with bass leakage at about -12 dB relative to the guitar
    y, truth = guitar_piece()
    leak = bass_leak(truth, truth["bpm"], len(y))
    leak *= 0.25 * np.max(np.abs(y)) / (np.max(np.abs(leak)) + 1e-9)
    sf.write(os.path.join(out, "guitar_bassleak.wav"), np.stack([y + leak] * 2, 1), SR)
    json.dump(truth, open(os.path.join(out, "guitar_bassleak.truth.json"), "w"), indent=1)
    print("wrote", out)
