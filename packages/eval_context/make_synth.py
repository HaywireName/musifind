"""Synthetic songs with exact beat / downbeat / meter / key / chord truth.

Each song is composed from a roman-numeral progression, rendered with FluidSynth + the
FluidR3 General MIDI soundfont (apt: fluidsynth fluid-soundfont-gm) and saved as mono
22050 Hz mix.wav + truth.json (+ song.mid).

Variety covered: all 24 keys, tempos ~60-180 BPM, meters 4/4, 3/4 and 6/8 (6/8 counted
as 2 dotted-quarter beats per bar: beats_per_bar=2, tempo in dotted quarters), pickup
beats (anacrusis), non-zero start offsets (leading silence), key changes midway, 7th
chords, inversions, borrowed chords, half-bar and two-bar harmonic rhythm, textures
(strummed guitar, fingerpicked nylon, piano arpeggio, block piano, e-piano, pads,
organ, bass, melody, drums; some songs without drums or bass).

Truth conventions:
  beats      every beat from the first sounded beat (the pickup, if any) to the end
  downbeats  bar lines (first full bar onward); pickup beats are not downbeats
  chords     [start, end, label] mir_eval syntax; 'N' over leading silence/pickup
  key        global key = home key (first segment); key_segments for modulations

Usage: python make_synth.py OUT_DIR [--only NAME]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import tempfile

import numpy as np
import pretty_midi
import soundfile as sf

SF2 = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
SR = 22050
NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
QUAL = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11),
        "min7": (0, 3, 7, 10), "hdim7": (0, 3, 6, 10), "dim": (0, 3, 6), "sus4": (0, 5, 7),
        "dim7": (0, 3, 6, 9)}
BASS_IV = {"3": 4, "b3": 3, "5": 7, "b7": 10, "7": 11}
MAJ_SCALE = (0, 2, 4, 5, 7, 9, 11)
MIN_SCALE = (0, 2, 3, 5, 7, 8, 10)

# chord token: (semitones above tonic, quality, bass-interval or None)
R = {
    "I": (0, "maj"), "Imaj7": (0, "maj7"), "I7": (0, "7"), "ii": (2, "min"), "ii7": (2, "min7"),
    "iii": (4, "min"), "iii7": (4, "min7"), "IV": (5, "maj"), "IVmaj7": (5, "maj7"), "IV7": (5, "7"),
    "iv": (5, "min"), "V": (7, "maj"), "V7": (7, "7"), "vi": (9, "min"), "vi7": (9, "min7"),
    "bVII": (10, "maj"), "bVI": (8, "maj"), "bIII": (3, "maj"), "V/V": (2, "maj"), "V7/V": (2, "7"),
    "Vsus4": (7, "sus4"), "viio7": (11, "dim7"),
    # minor-key tokens
    "i": (0, "min"), "i7": (0, "min7"), "iio": (2, "dim"), "iiø7": (2, "hdim7"), "III": (3, "maj"),
    "IIImaj7": (3, "maj7"), "iv7": (5, "min7"), "v": (7, "min"), "v7": (7, "min7"), "VI": (8, "maj"),
    "VImaj7": (8, "maj7"), "VII": (10, "maj"), "VII7": (10, "7"), "bII": (1, "maj"),
}


def tok(t):
    """'V/3' -> inversion with the 3rd in the bass (except tokens like 'V/V')."""
    if t in R:
        return R[t] + (None,)
    base, inv = t.rsplit("/", 1)
    return R[base] + (inv,)


PROGS = {
    "pop": ["I", "V", "vi", "IV"],
    "fifties": ["I", "vi", "IV", "V"],
    "ii-V-I": ["ii7", "V7", "Imaj7", "Imaj7"],
    "jazz_turn": ["Imaj7", "vi7", "ii7", "V7", "iii7", "vi7", "ii7", "V7"],
    "blues12": ["I7", "I7", "I7", "I7", "IV7", "IV7", "I7", "I7", "V7", "IV7", "I7", "V7"],
    "canon_inv": ["I", "V/3", "vi", "iii", "IV", "I/3", "IV", "V"],
    "borrowed": ["I", "bVII", "IV", "I", "I", "iv", "I", "V7"],
    "mixolydian": ["I", "bVI", "bVII", "I"],
    "I-IV-ii-V": ["I", "IV", "ii7", "V7"],
    "secdom": ["I", "V7/V", "V", "I", "IVmaj7", "V/V", "Vsus4", "V7"],
    "waltz_major": ["I", "IV/5", "I", "V7", "I", "vi", "ii7", "V7"],
    "min_pop": ["i", "VI", "III", "VII"],
    "andalusian": ["i", "VII", "VI", "V7"],
    "min_cad": ["i", "iv", "V7", "i"],
    "min_jazz": ["iiø7", "V7", "i7", "i7"],
    "min_blues": ["i", "i", "iv", "iv", "i", "i", "V7", "VI", "V7", "i", "V7", "i"],
    "min_epic": ["i", "VI", "VII", "i", "iv", "VI", "V", "V7"],
    "min_inv": ["i", "V/3", "i/b3", "iv", "VImaj7", "iiø7", "V7", "i"],
    "min_phryg": ["i", "bII", "i", "VII", "VI", "VII", "i", "V7"],
}
MINOR_PROGS = {k for k in PROGS if k.startswith("min") or k == "andalusian"}


def label(tonic, t):
    iv, q, inv = tok(t)
    root = (tonic + iv) % 12
    lab = f"{NAMES[root]}:{q}"
    if inv:
        lab += "/" + inv
    return lab


def chord_pcs(tonic, t):
    iv, q, inv = tok(t)
    root = (tonic + iv) % 12
    pcs = [(root + x) % 12 for x in QUAL[q]]
    bass = (root + BASS_IV[inv]) % 12 if inv else root
    return root, pcs, bass


def near(pc, lo):
    """lowest midi pitch >= lo with pitch class pc"""
    return lo + ((pc - lo) % 12)


def voicing(pcs, bass, lo=52, hi=72, n=4):
    notes = sorted({near(pc, lo) for pc in pcs})
    while len(notes) < n:
        notes.append(notes[len(notes) - len(pcs)] + 12)
    return [p for p in notes if p <= hi + 7]


def guitar_shape(pcs, bass):
    b = near(bass, 40)
    if b > 47:
        b -= 12
    out = [b]
    cur = b
    cyc = [pc for pc in pcs if pc != bass] + [bass]
    i = 0
    while len(out) < 6 and i < 12:
        nxt = near(cyc[i % len(cyc)], cur + 3)
        if nxt <= 67:
            out.append(nxt)
            cur = nxt
        i += 1
    return out


SPEC = [
    # name, tonic, mode, bpm, meter, prog, harmonic rhythm (chords per bar), offset_s, pickup beats, texture, key change
    ("s01_pop_C", 0, "major", 96, "4/4", "pop", 1, 0.0, 0, "guitar_band", None),
    ("s02_fifties_G", 7, "major", 72, "4/4", "fifties", 1, 0.8, 1, "piano_arp", None),
    ("s03_jazz_Bb", 10, "major", 132, "4/4", "jazz_turn", 2, 0.3, 0, "epiano_jazz", None),
    ("s04_blues_E", 4, "major", 118, "4/4", "blues12", 1, 0.0, 0, "guitar_band", None),
    ("s05_canon_D", 2, "major", 84, "4/4", "canon_inv", 1, 1.2, 2, "piano_arp", None),
    ("s06_borrowed_A", 9, "major", 140, "4/4", "borrowed", 1, 0.0, 1, "rock", None),
    ("s07_mixo_F", 5, "major", 108, "4/4", "mixolydian", 1, 0.5, 0, "pad_band", ("up2", 0.5)),
    ("s08_iivi_Eb", 3, "major", 160, "4/4", "ii-V-I", 1, 0.0, 0, "epiano_jazz", None),
    ("s09_waltz_Ab", 8, "major", 150, "3/4", "waltz_major", 1, 0.4, 1, "waltz_band", None),
    ("s10_waltz_B", 11, "major", 96, "3/4", "pop", 1, 0.0, 0, "nylon", None),
    ("s11_68_Db", 1, "major", 62, "6/8", "fifties", 1, 0.7, 0, "68_band", None),
    ("s12_secdom_F#", 6, "major", 124, "4/4", "secdom", 1, 0.0, 2, "organ_band", None),
    ("s13_minpop_Am", 9, "minor", 100, "4/4", "min_pop", 1, 0.0, 0, "guitar_band", None),
    ("s14_andal_Em", 4, "minor", 112, "4/4", "andalusian", 1, 0.6, 1, "nylon", None),
    ("s15_mincad_Dm", 2, "minor", 76, "4/4", "min_cad", 1, 0.0, 0, "pad_band", None),
    ("s16_minjazz_Gm", 7, "minor", 144, "4/4", "min_jazz", 2, 0.2, 0, "epiano_jazz", None),
    ("s17_minblues_Cm", 0, "minor", 92, "4/4", "min_blues", 1, 0.0, 0, "rock", None),
    ("s18_epic_F#m", 6, "minor", 170, "4/4", "min_epic", 1, 0.9, 2, "rock", None),
    ("s19_mininv_Bm", 11, "minor", 66, "4/4", "min_inv", 1, 0.0, 1, "piano_arp", None),
    ("s20_phryg_C#m", 1, "minor", 128, "4/4", "min_phryg", 1, 0.0, 0, "guitar_band", None),
    ("s21_waltz_Fm", 5, "minor", 120, "3/4", "min_cad", 1, 0.0, 1, "waltz_band", None),
    ("s22_waltz_Ebm", 3, "minor", 88, "3/4", "andalusian", 1, 1.0, 0, "piano_arp", None),
    ("s23_68_G#m", 8, "minor", 56, "6/8", "min_pop", 1, 0.0, 1, "68_band", None),
    ("s24_68_Bbm", 10, "minor", 70, "6/8", "min_epic", 1, 0.3, 0, "nylon", None),
    ("s25_mod_C_to_Am", 0, "major", 104, "4/4", "pop", 1, 0.0, 0, "guitar_band", ("rel", 0.5)),
    ("s26_mod_Em_to_G", 4, "minor", 136, "4/4", "min_pop", 1, 0.0, 0, "organ_band", ("rel", 0.5)),
    ("s27_mod_D_to_A", 2, "major", 116, "4/4", "I-IV-ii-V", 1, 0.4, 1, "pad_band", ("dom", 0.5)),
    ("s28_blues_Bb_slow", 10, "major", 60, "4/4", "blues12", 1, 0.0, 0, "epiano_jazz", None),
    ("s29_68_A", 9, "major", 52, "6/8", "borrowed", 1, 0.0, 1, "68_band", ("up1", 0.5)),
    ("s30_block_Gb", 6, "major", 180, "4/4", "canon_inv", 2, 0.0, 0, "block_piano", None),
    ("s31_waltz_jazz_Am", 9, "minor", 138, "3/4", "min_jazz", 1, 0.0, 0, "epiano_jazz", None),
    ("s32_twobar_E", 4, "major", 150, "4/4", "pop", 0.5, 0.0, 0, "rock", None),
]

TEXTURES = {
    # parts, gm programs
    "guitar_band": dict(parts=["strum", "bass", "drums"], prog={"strum": 25, "bass": 33}),
    "rock": dict(parts=["strum", "bass", "drums", "melody"], prog={"strum": 29, "bass": 34, "melody": 30}),
    "piano_arp": dict(parts=["arp", "melody"], prog={"arp": 0, "melody": 73}),
    "epiano_jazz": dict(parts=["comp", "walk", "drums_ride"], prog={"comp": 4, "walk": 32}),
    "pad_band": dict(parts=["pad", "bass", "drums", "melody"], prog={"pad": 89, "bass": 38, "melody": 81}),
    "nylon": dict(parts=["arp"], prog={"arp": 24}),
    "waltz_band": dict(parts=["strum", "bass", "drums"], prog={"strum": 24, "bass": 32}),
    "68_band": dict(parts=["arp", "bass", "drums", "pad"], prog={"arp": 25, "bass": 33, "pad": 48}),
    "organ_band": dict(parts=["pad", "strum", "bass", "drums"], prog={"pad": 16, "strum": 27, "bass": 33}),
    "block_piano": dict(parts=["block", "bass", "melody"], prog={"block": 0, "bass": 32, "melody": 65}),
}


def build(spec, seed):
    name, tonic, mode, bpm, meter, prog, cpb, offset, pickup, texture, mod = spec
    rng = random.Random(seed)
    num = {"4/4": 4, "3/4": 3, "6/8": 2}[meter]
    sub = 3 if meter == "6/8" else 2          # subdivisions per beat for 8th-note parts
    spb = 60.0 / bpm
    bar = num * spb
    nbars = int(np.clip(round(32.0 / bar), 8, 40))
    plist = PROGS[prog]
    # harmonic rhythm: cpb chords per bar (2 = half bars, 0.5 = two bars per chord)
    slots = []  # (start_beat, n_beats, token, key_tonic, key_mode)
    t0 = pickup * spb + offset   # time of first downbeat
    nchords = int(round(nbars * cpb))
    chord_beats = num / cpb
    mod_at = None
    if mod:
        mod_at = int(round(nchords * mod[1] / len(plist))) * len(plist) or len(plist)
        if mod_at >= nchords:
            mod_at = max(len(plist), nchords // 2)
    for i in range(nchords):
        kt, km = tonic, mode
        if mod_at is not None and i >= mod_at:
            kind = mod[0]
            if kind == "up2":
                kt = (tonic + 2) % 12
            elif kind == "up1":
                kt = (tonic + 1) % 12
            elif kind == "dom":
                kt = (tonic + 7) % 12
            elif kind == "rel":
                kt, km = ((tonic + 9) % 12, "minor") if mode == "major" else ((tonic + 3) % 12, "major")
        p = plist if km == mode else (PROGS["min_pop"] if km == "minor" else PROGS["pop"])
        tk = p[(i if mod_at is None or i < mod_at else i - mod_at) % len(p)]
        if i == nchords - 1:
            tk = "I" if km == "major" else "i"     # end on the tonic
        slots.append((i * chord_beats, chord_beats, tk, kt, km))
    total_beats = nbars * num
    end_t = t0 + total_beats * spb

    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm * (1.5 if meter == "6/8" else 1))
    T = TEXTURES[texture]
    inst = {}
    for part in T["parts"]:
        if part.startswith("drums"):
            inst[part] = pretty_midi.Instrument(0, is_drum=True, name=part)
        else:
            inst[part] = pretty_midi.Instrument(T["prog"].get(part, 0), name=part)
    jit = lambda: rng.gauss(0, 0.006)
    bt = lambda b: t0 + b * spb  # beat (float, from first downbeat) -> seconds

    def add(part, pitch, s, e, v):
        s = max(0.0, s + jit())
        inst[part].notes.append(pretty_midi.Note(int(np.clip(v + rng.randint(-6, 6), 20, 127)),
                                                 int(pitch), s, max(s + 0.05, e)))

    for (b0, nb, tk, kt, km) in slots:
        root, pcs, bass = chord_pcs(kt, tk)
        s, e = bt(b0), bt(b0 + nb)
        steps = int(round(nb * sub))
        step = spb / sub
        for part in inst:
            if part == "strum":
                shape = guitar_shape(pcs, bass)
                pattern = {2: [1, 0, 1, 1, 0, 1, 1, 1], 3: [1, 0, 1, 1, 1, 1]}.get(sub, [1] * 6)
                if num == 3:
                    pattern = [1, 0, 1, 1, 1, 1]
                for k in range(steps):
                    if not pattern[k % len(pattern)]:
                        continue
                    ts = s + k * step
                    down = k % 2 == 0
                    acc = 100 if k % (num * sub) == 0 else (85 if down else 70)
                    seq = shape if down else shape[::-1][:4]
                    for j, p in enumerate(seq):
                        add(part, p, ts + j * 0.012, ts + step * 2.2, acc)
            elif part == "arp":
                shape = guitar_shape(pcs, bass) if T["prog"]["arp"] in (24, 25) else \
                    [near(bass, 36)] + voicing(pcs, bass, 55, 74)
                order = [0, 2, 1, 3, 2, 4, 3, 1] if sub == 2 else [0, 2, 3, 4, 3, 2]
                for k in range(steps):
                    p = shape[order[k % len(order)] % len(shape)]
                    ts = s + k * step
                    add(part, p, ts, ts + step * (3 if k % len(order) == 0 else 1.6),
                        92 if k % (num * sub) == 0 else 70)
            elif part in ("pad",):
                for p in voicing(pcs, bass, 55, 72):
                    add(part, p, s, e, 62)
            elif part == "block":
                for b in range(int(nb)):
                    for p in voicing(pcs, bass, 57, 74):
                        add(part, p, bt(b0 + b), bt(b0 + b + 0.8), 88 if (b0 + b) % num == 0 else 70)
            elif part == "comp":
                vs = voicing(pcs, bass, 53, 70)
                hits = [0, 1.5] if nb >= 2 else [0]
                if nb >= 4:
                    hits = [0, 1.5, 2.5]
                if num == 3:
                    hits = [0, 1, 2][: int(nb)]
                for h in hits:
                    for p in vs:
                        add(part, p, bt(b0 + h), bt(b0 + h + 0.9), 80 if h == 0 else 66)
            elif part == "bass":
                rb = near(bass, 33)
                r5 = near((root + 7) % 12, rb)
                for b in range(int(round(nb))):
                    p = rb if (b % num == 0 or num == 2) else (r5 if b % 2 else rb)
                    if num == 2:   # 6/8: dotted-quarter pulse
                        add(part, rb if b % 2 == 0 else r5, bt(b0 + b), bt(b0 + b + 0.9), 92)
                        continue
                    dur = 0.45 if texture == "rock" else 0.9
                    add(part, p, bt(b0 + b), bt(b0 + b + dur), 98 if b % num == 0 else 82)
                    if texture == "rock":
                        add(part, p, bt(b0 + b + 0.5), bt(b0 + b + 0.95), 76)
            elif part == "walk":
                scale = MAJ_SCALE if km == "major" else MIN_SCALE
                rb = near(bass, 36)
                for b in range(int(round(nb))):
                    if b == 0:
                        p = rb
                    else:
                        cand = [near(pc, 36) for pc in pcs] + [near((kt + d) % 12, 36) for d in scale]
                        p = rng.choice(cand)
                    add(part, p, bt(b0 + b), bt(b0 + b + 0.85), 95 if b == 0 else 80)
            elif part == "melody":
                scale = MAJ_SCALE if km == "major" else MIN_SCALE
                for b in range(int(round(nb))):
                    if rng.random() < 0.25:
                        continue
                    if b == 0 or rng.random() < 0.6:
                        pc = rng.choice(pcs)
                    else:
                        pc = (kt + rng.choice(scale)) % 12
                    p = near(pc, 67)
                    d = rng.choice([1.0, 1.0, 0.5, 2.0])
                    add(part, p, bt(b0 + b), bt(b0 + b + d * 0.95), 84)

    # drums across the whole song, bar by bar
    def drum(p, b, v):
        inst[dk].notes.append(pretty_midi.Note(int(np.clip(v + rng.randint(-8, 8), 20, 127)), p,
                                                  max(0, bt(b) + jit()), bt(b) + 0.1))
    dk = next((k for k in inst if k.startswith("drums")), None)
    if dk:
        for bar_i in range(nbars):
            b = bar_i * num
            if bar_i % 8 == 0:
                drum(49, b, 100)
            if dk == "drums_ride":
                for k in range(num):
                    drum(51, b + k, 80)
                    if num == 4 or num == 3:
                        drum(51, b + k + 2 / 3, 60)
                    if k % 2 == 1 and num == 4:
                        drum(44, b + k, 70)
                drum(36, b, 60)
            elif num == 4:
                for k in range(8):
                    drum(42, b + k / 2, 75 if k % 2 == 0 else 55)
                drum(36, b, 105); drum(36, b + 2, 95)
                if rng.random() < 0.5:
                    drum(36, b + 2.5, 80)
                drum(38, b + 1, 100); drum(38, b + 3, 100)
            elif num == 3:
                drum(36, b, 105)
                for k in range(3):
                    drum(42, b + k, 80 if k == 0 else 60)
                drum(38, b + 1, 70); drum(38, b + 2, 70)
            else:  # 6/8: 2 beats x 3 eighths
                for k in range(6):
                    drum(42, b + k / 3, 75 if k % 3 == 0 else 52)
                drum(36, b, 105); drum(38, b + 1, 95)
        drum(49, nbars * num, 90)

    # pickup: melody notes (or arp notes) leading into bar 1
    if pickup:
        scale = MAJ_SCALE if mode == "major" else MIN_SCALE
        lead = [(tonic + scale[4]) % 12, (tonic + scale[6]) % 12 if mode == "major" else (tonic + 11) % 12]
        target = next(k for k in inst if not k.startswith("drums"))
        for k in range(pickup):
            pc = lead[k % 2] if pickup == 1 else lead[k % 2]
            add(target, near(pc, 64), bt(-pickup + k), bt(-pickup + k + 0.9), 85)
            if dk:
                drum(42, -pickup + k, 70)
    # final chord ring-out
    root, pcs, bass = chord_pcs(slots[-1][3], slots[-1][2])
    tgt = next(k for k in inst if not k.startswith("drums"))
    for p in voicing(pcs, bass, 52, 70):
        add(tgt, p, end_t, end_t + 1.5, 80)
    for k in inst.values():
        pm.instruments.append(k)

    # ---------------- truth
    first_beat = t0 - pickup * spb
    beats = [first_beat + i * spb for i in range(pickup + total_beats + 1)]
    downbeats = [t0 + i * bar for i in range(nbars + 1)]
    chords = []
    if t0 > 0.05:
        chords.append({"start": 0.0, "end": t0, "label": "N"})
    for (b0, nb, tk, kt, km) in slots:
        chords.append({"start": bt(b0), "end": bt(b0 + nb), "label": label(kt, tk), "roman": tk})
    chords.append({"start": end_t, "end": end_t + 1.5, "label": label(slots[-1][3], slots[-1][2])})
    segs = []
    for (b0, nb, tk, kt, km) in slots:
        if not segs or segs[-1]["tonic_pc"] != kt or segs[-1]["mode"] != km:
            segs.append({"start": bt(b0), "end": bt(b0 + nb), "tonic_pc": kt, "mode": km,
                         "name": f"{NAMES[kt]} {km}"})
        else:
            segs[-1]["end"] = bt(b0 + nb)
    segs[0]["start"] = 0.0
    segs[-1]["end"] = end_t + 1.5
    g = segs[0]   # global key = home key (first segment)
    truth = {"name": name, "source": "synthetic (FluidSynth + FluidR3_GM)", "tempo_bpm": bpm,
             "meter": meter, "beats_per_bar": num, "beat_unit": "dotted quarter" if meter == "6/8" else "quarter",
             "offset_s": offset, "pickup_beats": pickup, "first_downbeat_s": t0,
             "key": g["name"], "key_tonic_pc": g["tonic_pc"], "mode": g["mode"], "key_segments": segs,
             "progression": prog, "chords_per_bar": cpb, "texture": texture, "parts": T["parts"],
             "beats": beats, "downbeats": downbeats, "chords": chords}
    return pm, truth


def render(pm, out_wav, max_s=None):
    with tempfile.TemporaryDirectory() as td:
        mid = os.path.join(td, "s.mid")
        wav = os.path.join(td, "s.wav")
        pm.write(mid)
        subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.6", "-r", str(SR), "-F", wav, SF2, mid],
                       check=True, capture_output=True)
        y, sr = sf.read(wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if max_s:
        y = y[: int(max_s * SR)]
        y[-int(0.3 * SR):] *= np.linspace(1, 0, int(0.3 * SR))
    y = y / (np.abs(y).max() + 1e-9) * 0.9
    sf.write(out_wav, y, SR, subtype="PCM_16")
    return len(y) / SR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--only")
    a = ap.parse_args()
    for i, spec in enumerate(SPEC):
        if a.only and spec[0] != a.only:
            continue
        pm, truth = build(spec, seed=1000 + i)
        d = os.path.join(a.out, spec[0])
        os.makedirs(d, exist_ok=True)
        truth["duration_s"] = round(render(pm, os.path.join(d, "mix.wav"), truth["chords"][-1]["end"] + 0.5), 3)
        pm.write(os.path.join(d, "song.mid"))
        with open(os.path.join(d, "truth.json"), "w") as f:
            json.dump(truth, f, indent=1)
        print(spec[0], truth["key"], truth["meter"], truth["tempo_bpm"], f"{truth['duration_s']:.1f}s",
              len(truth["key_segments"]), "segs", flush=True)


if __name__ == "__main__":
    main()
