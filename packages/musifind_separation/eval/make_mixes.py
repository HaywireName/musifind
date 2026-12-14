"""Render synthetic test songs with known stems (ground truth for separation).

GM SoundFont rendered with tinysoundfont. Synthesized instruments are cleaner
than real recordings, so scores here are an optimistic upper bound for real
music; they are for catching regressions and leakage, not for marketing.

usage: python make_mixes.py SOUNDFONT.sf2 OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import tinysoundfont as tsf

SR = 44100
BPM = 104
BEAT = 60 / BPM
BARS = 12
PROG = [(48, "maj"), (43, "maj"), (45, "min"), (41, "maj")]  # C G Am F (roots, MIDI)


def triad(root, q):
    return [root, root + (4 if q == "maj" else 3), root + 7]


def guitar_arpeggio(rng):
    ev = []
    for bar in range(BARS):
        root, q = PROG[bar % 4]
        notes = [n + 12 for n in triad(root, q)] + [root + 24]
        pattern = [0, 1, 2, 3, 2, 1, 2, 3]
        for i, k in enumerate(pattern):
            t = (bar * 4 + i * 0.5) * BEAT
            ev.append((t, notes[k] - 12 + (12 if k == 3 else 0), int(rng.integers(70, 100)), BEAT * 0.9))
    return ev


def guitar_power(rng):
    ev = []
    for bar in range(BARS):
        root, _ = PROG[bar % 4]
        r = root - 12 + 12 if root - 12 >= 40 else root
        for i in range(8):
            t = (bar * 4 + i * 0.5) * BEAT
            for k in (r, r + 7, r + 12):
                ev.append((t, k, 100 if i % 2 == 0 else 80, BEAT * 0.45))
    return ev


def piano_part(rng):
    ev = []
    scale = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76]
    for bar in range(BARS):
        root, q = PROG[bar % 4]
        for half in (0, 2):
            t = (bar * 4 + half) * BEAT
            for k in triad(root - 12 + 12, q):
                ev.append((t, k, 60, 2 * BEAT * 0.95))
        for i in range(4):  # right-hand melody, quarter notes
            t = (bar * 4 + i) * BEAT
            ev.append((t, int(rng.choice(scale)) + 12, int(rng.integers(70, 95)), BEAT * 0.9))
    return ev


def drums_part(rng):
    ev = []
    for bar in range(BARS):
        for i in range(8):
            t = (bar * 4 + i * 0.5) * BEAT
            ev.append((t, 46 if (i == 7 and bar % 2) else 42, 70, 0.1))  # hats
            if i in (0, 3, 4):
                ev.append((t, 36, 110, 0.1))  # kick
            if i in (2, 6):
                ev.append((t, 38, 105, 0.1))  # snare
        if bar % 4 == 0:
            ev.append((bar * 4 * BEAT, 49, 100, 0.1))  # crash
    return ev


def bass_part(rng):
    ev = []
    for bar in range(BARS):
        root, _ = PROG[bar % 4]
        for i in range(4):
            ev.append(((bar * 4 + i) * BEAT, root - 12, 95, BEAT * 0.85))
    return ev


def render(sf_path, events, program, drums=False):
    s = tsf.Synth(samplerate=SR)
    sfid = s.sfload(sf_path)
    s.program_select(9 if drums else 0, sfid, 128 if drums else 0, program, is_drums=drums)
    ch = 9 if drums else 0
    msgs = []
    for t, k, v, d in events:
        msgs.append((t, 1, k, v))
        msgs.append((t + d, 0, k, 0))
    msgs.sort(key=lambda m: (m[0], m[1]))
    total = int((BARS * 4 * BEAT + 2.0) * SR)
    out = np.zeros((total, 2), np.float32)
    pos = 0
    for t, on, k, v in msgs:
        n = int(t * SR)
        if n > pos:
            out[pos:n] = np.frombuffer(s.generate(n - pos), np.float32).reshape(-1, 2)
            pos = n
        if on:
            s.noteon(ch, k, v)
        else:
            s.noteoff(ch, k)
    if total > pos:
        out[pos:] = np.frombuffer(s.generate(total - pos), np.float32).reshape(-1, 2)
    return out.T  # (2, n)


SCENES = {
    "acoustic_full": {"guitar": ("arp", 25), "piano": 0, "drums": 0, "bass": 33},
    "electric_full": {"guitar": ("power", 29), "piano": 0, "drums": 0, "bass": 33},
    "no_piano": {"guitar": ("arp", 25), "drums": 0, "bass": 33},
    "no_guitar": {"piano": 0, "drums": 0, "bass": 33},
    "no_drums": {"guitar": ("arp", 27), "piano": 0, "bass": 33},
}
GAIN_DB = {"guitar": 0, "piano": -2, "drums": -1, "bass": -3}


def main(sf_path, out):
    out = Path(out)
    for name, parts in SCENES.items():
        rng = np.random.default_rng(abs(hash(name)) % 2**32)
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        stems = {}
        for inst, prog in parts.items():
            if inst == "guitar":
                style, p = prog
                ev = (guitar_arpeggio if style == "arp" else guitar_power)(rng)
            else:
                ev, p = {"piano": piano_part, "drums": drums_part, "bass": bass_part}[inst](rng), prog
            x = render(sf_path, ev, p, drums=inst == "drums")
            x = x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * 0.08 * 10 ** (GAIN_DB[inst] / 20)
            stems[inst] = x
        mix = sum(stems.values())
        peak = np.max(np.abs(mix))
        scale = 0.9 / peak if peak > 0.9 else 1.0
        for inst, x in stems.items():
            sf.write(d / f"{inst}.wav", (x * scale).T, SR, subtype="FLOAT")
        sf.write(d / "mix.wav", (mix * scale).T, SR, subtype="FLOAT")
        (d / "meta.json").write_text(json.dumps({"parts": list(parts)}))
        print(name, list(parts))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
