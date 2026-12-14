"""Build a reference test set with exact ground truth.

Each song is composed programmatically, rendered per instrument with FluidSynth and the
FluidR3 General MIDI soundfont, and mixed. Outputs per song:

    <song>/mix.mp3, mix.wav                 the instrumental mix (test input)
    <song>/<inst>.wav, <inst>.mp3           each isolated instrument (separation reference)
    <song>/<inst>.mid                       ground-truth MIDI per instrument
    <song>/truth.json                       ground-truth notes / drum hits + tempo, meter, key

Caveat: synthesized audio is cleaner and more consistent than real recordings, so scores
measured on it are an optimistic upper bound for real-world accuracy.

Usage: python eval/make_testset.py OUT_DIR
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

SF2 = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
SR = 44100

# GM drum keys -> MusiFind component names
DRUM = {"kick": 36, "snare": 38, "hihat_closed": 42, "hihat_open": 46, "crash": 49, "ride": 51,
        "tom_high": 50, "tom_mid": 47, "tom_floor": 43}

CHORDS = {  # root-position voicings used to derive parts (MIDI pitches)
    "C": [48, 52, 55], "G": [43, 47, 50], "Am": [45, 48, 52], "F": [41, 45, 48],
    "Dm": [50, 53, 57], "Em": [40, 43, 47], "E": [40, 44, 47], "D": [50, 54, 57], "A": [45, 49, 52],
}
# Open-position guitar shapes (low to high), playable in standard tuning.
GUITAR_SHAPES = {
    "C": [48, 52, 55, 60, 64], "G": [43, 47, 50, 55, 59, 67], "Am": [45, 52, 57, 60, 64],
    "F": [41, 48, 53, 57, 60, 65], "Dm": [50, 57, 62, 65], "Em": [40, 47, 52, 55, 59, 64],
    "E": [40, 47, 52, 56, 59, 64], "D": [50, 57, 62, 66], "A": [45, 52, 57, 61, 64],
}


def add(inst, pitch, start, end, vel):
    inst.notes.append(pretty_midi.Note(velocity=int(vel), pitch=int(pitch), start=float(start), end=float(end)))


def song(name, bpm, beats_per_bar, progression, bars_per_chord, style, seed, key):
    rng = random.Random(seed)
    spb = 60.0 / bpm
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(beats_per_bar, 4, 0))
    guitar = pretty_midi.Instrument(program=25 if style != "rock" else 27, name="guitar")
    piano = pretty_midi.Instrument(program=0, name="piano")
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
    bass = pretty_midi.Instrument(program=33, name="bass")
    lead_in = 1  # one bar of count-in on hi-hat/ride so the grid is established
    t0 = lead_in * beats_per_bar * spb
    for b in range(beats_per_bar):
        add(drums, DRUM["hihat_closed"], b * spb, b * spb + 0.1, 70)

    bar = 0
    for chord in progression:
        for _ in range(bars_per_chord):
            bs = t0 + bar * beats_per_bar * spb
            tones = CHORDS[chord]
            shape = GUITAR_SHAPES[chord]
            # --- bass: root on beats 1 (and 3)
            for beat in range(beats_per_bar):
                if beat % 2 == 0:
                    add(bass, tones[0] - 12 if tones[0] >= 40 else tones[0], bs + beat * spb, bs + (beat + 0.9) * spb, 90)
            # --- piano: left hand root+fifth, right hand chord tones an octave up
            if style == "waltz":
                add(piano, tones[0] - 12, bs, bs + spb * 0.95, 80)
                for beat in (1, 2):
                    for p in tones:
                        add(piano, p + 12, bs + beat * spb, bs + (beat + 0.9) * spb, 65)
            elif style == "rock":
                for i in range(beats_per_bar * 2):  # eighth-note arpeggio in right hand
                    p = (tones + [tones[0] + 12])[i % 4] + 24
                    add(piano, p, bs + i * spb / 2, bs + (i + 1) * spb / 2 - 0.02, 70)
                add(piano, tones[0] - 12, bs, bs + beats_per_bar * spb - 0.05, 75)
            else:
                add(piano, tones[0] - 12, bs, bs + 2 * spb - 0.05, 75)
                add(piano, tones[0] - 5, bs + 2 * spb, bs + 4 * spb - 0.05, 70)
                for beat in (0, 2):
                    for p in tones:
                        add(piano, p + 12, bs + beat * spb, bs + (beat + 1.5) * spb, 68)
                add(piano, tones[2] + 24, bs + 3.5 * spb, bs + 4 * spb - 0.03, 72)
            # --- guitar
            if style == "rock":  # single-note riff in eighths + 16ths on the last beat
                scale_notes = [shape[-1], shape[-2], shape[-1] + 2, shape[-2] + 3]
                pos = 0.0
                while pos < beats_per_bar - 1e-6:
                    dur = 0.5 if pos < beats_per_bar - 1 else 0.25
                    p = rng.choice(scale_notes)
                    add(guitar, p, bs + pos * spb, bs + (pos + dur) * spb - 0.02, 95)
                    pos += dur
            elif style == "waltz":  # arpeggio per beat
                for beat in range(beats_per_bar):
                    for k, p in enumerate(shape[-3:]):
                        st = bs + (beat + k / 3) * spb
                        add(guitar, p, st, st + spb / 3 - 0.02, 80)
            else:  # strum on 1 and 3 (with 15 ms strum spread), melody notes between
                for beat in (0, 2):
                    for k, p in enumerate(shape):
                        st = bs + beat * spb + k * 0.015
                        add(guitar, p, st, bs + (beat + 1.4) * spb, 85)
                for beat in (1.5, 3, 3.5):
                    p = rng.choice(shape[-3:]) + 12
                    add(guitar, p, bs + beat * spb, bs + (beat + 0.45) * spb, 90)
            # --- drums
            for beat in range(beats_per_bar):
                st = bs + beat * spb
                if style == "waltz":
                    add(drums, DRUM["ride"], st, st + 0.1, 70)
                    if beat == 0:
                        add(drums, DRUM["kick"], st, st + 0.1, 100)
                    else:
                        add(drums, DRUM["snare"], st, st + 0.1, 55)
                else:
                    add(drums, DRUM["hihat_closed"], st, st + 0.1, 80)
                    add(drums, DRUM["hihat_closed"] if not (style == "rock" and beat == 3) else DRUM["hihat_open"],
                        st + spb / 2, st + spb / 2 + 0.1, 65)
                    if beat in (0, 2):
                        add(drums, DRUM["kick"], st, st + 0.1, 105)
                    if beat in (1, 3):
                        add(drums, DRUM["snare"], st, st + 0.1, 100)
                    if style == "rock" and beat == 2:
                        add(drums, DRUM["kick"], st + spb / 2, st + spb / 2 + 0.1, 95)
            if bar == 0:
                add(drums, DRUM["crash"], bs, bs + 0.1, 110)
            bar += 1
    # tom fill + final crash
    fill_start = t0 + (bar - 1) * beats_per_bar * spb + (beats_per_bar - 1) * spb
    if style != "waltz":
        for i, tom in enumerate([DRUM["tom_high"], DRUM["tom_high"], DRUM["tom_mid"], DRUM["tom_floor"]]):
            add(drums, tom, fill_start + i * spb / 4, fill_start + i * spb / 4 + 0.1, 100)
    end = t0 + bar * beats_per_bar * spb
    add(drums, DRUM["crash"], end, end + 0.1, 110)
    add(drums, DRUM["kick"], end, end + 0.1, 110)
    for inst in (guitar, piano, drums, bass):
        pm.instruments.append(inst)
    return pm, {"name": name, "bpm": bpm, "beats_per_bar": beats_per_bar, "key": key,
                "first_downbeat_s": 0.0, "progression": progression, "bars_per_chord": bars_per_chord}


def render(inst: pretty_midi.Instrument, bpm: float, path_mid: Path, path_wav: Path):
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    pm.instruments.append(inst)
    pm.write(str(path_mid))
    subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.5", "-r", str(SR), "-F", str(path_wav), SF2, str(path_mid)],
                   check=True, capture_output=True)


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    specs = [
        ("pop_100bpm", 100, 4, ["C", "G", "Am", "F"] * 2, 1, "pop", 1, "C major"),
        ("rock_132bpm", 132, 4, ["Em", "D", "A", "Em"] * 2, 1, "rock", 2, "E minor"),
        ("waltz_84bpm", 84, 3, ["F", "C", "Dm", "C"] * 2, 1, "waltz", 3, "F major"),
    ]
    inv = {v: k for k, v in DRUM.items()}
    for name, bpm, bpb, prog, bpc, style, seed, key in specs:
        d = out / name
        d.mkdir(exist_ok=True)
        pm, meta = song(name, bpm, bpb, prog, bpc, style, seed, key)
        stems = {}
        truth = {**meta, "instruments": {}}
        for inst in pm.instruments:
            render(inst, bpm, d / f"{inst.name}.mid", d / f"{inst.name}.wav")
            y, sr = sf.read(d / f"{inst.name}.wav", always_2d=True)
            stems[inst.name] = y
            if inst.is_drum:
                truth["instruments"]["drums"] = [
                    {"time": round(n.start, 4), "component": inv.get(n.pitch, str(n.pitch)), "velocity": n.velocity}
                    for n in sorted(inst.notes, key=lambda n: (n.start, n.pitch))]
            else:
                truth["instruments"][inst.name] = [
                    {"pitch": n.pitch, "start": round(n.start, 4), "end": round(n.end, 4), "velocity": n.velocity}
                    for n in sorted(inst.notes, key=lambda n: (n.start, n.pitch))]
        n = max(len(y) for y in stems.values())
        for k, y in stems.items():
            stems[k] = np.pad(y, ((0, n - len(y)), (0, 0)))
            sf.write(d / f"{k}.wav", stems[k], SR, subtype="FLOAT")
        mix = sum(stems.values())
        peak = np.abs(mix).max()
        if peak > 0.98:  # keep stems consistent with the mix: scale everything together
            g = 0.98 / peak
            mix *= g
            for k in stems:
                sf.write(d / f"{k}.wav", stems[k] * g, SR, subtype="FLOAT")
        sf.write(d / "mix.wav", mix, SR, subtype="FLOAT")
        for k in list(stems) + ["mix"]:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(d / f"{k}.wav"), "-b:a", "192k", str(d / f"{k}.mp3")], check=True)
        truth["duration_s"] = round(n / SR, 3)
        (d / "truth.json").write_text(json.dumps(truth, indent=1))
        print(name, f"{n / SR:.1f}s", {k: len(v) for k, v in truth["instruments"].items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
