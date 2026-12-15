"""Build a drum-score test set from the Groove MIDI Dataset (GMD).

GMD (Gillick et al. 2019, CC BY 4.0) is ~13 h of human drumming recorded on an electronic
kit while the drummers played to a click. That gives what the synthetic test songs lack:
real human timing (pushes, drags, swing, ghost notes, fills) with a known tempo, meter and
bar-1 position, so we can check whether the *written score* is right, not just the hit times.

Each clip is rendered with FluidSynth (FluidR3 GM kit) and written as

    <out>/<clip>/drums.wav     the audio we transcribe (a clean drum stem)
    <out>/<clip>/truth.json    bpm, beats_per_bar, first_downbeat_s, style, and every hit
                               as {time, beat (fractional beats from bar 1), component, cls5,
                               velocity}

Usage: python make_gmd.py GMD_DIR OUT_DIR [--max-seconds 30] [--split test]
GMD_DIR is the unzipped groove-v1.0.0-midionly folder (containing info.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import pretty_midi

SF2 = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
SR = 44100

# GMD's roland TD-11 note numbers -> MusiFind component, and the 5 classes ADTOF can output.
GM_TO_COMP = {
    36: "kick",
    38: "snare", 40: "snare", 37: "snare",            # head, rim, x-stick
    42: "hihat_closed", 22: "hihat_closed", 44: "hihat_closed",   # 44 = pedal
    46: "hihat_open", 26: "hihat_open",
    43: "tom_floor", 58: "tom_floor",
    47: "tom_mid", 45: "tom_mid",
    48: "tom_high", 50: "tom_high",
    49: "crash", 55: "crash", 57: "crash", 52: "crash",
    51: "ride", 59: "ride", 53: "ride",
}
COMP_TO_CLS5 = {"kick": "kick", "snare": "snare", "hihat_closed": "hihat", "hihat_open": "hihat",
                "tom_floor": "tom", "tom_mid": "tom", "tom_high": "tom", "crash": "cymbal",
                "ride": "cymbal"}
# GMD keys rendered with GM equivalents that FluidR3 has a sample for
RENDER_KEY = {22: 42, 26: 46, 58: 43, 55: 49, 57: 49, 52: 49, 59: 51, 53: 51}


def build(gmd: Path, out: Path, max_s: float, split: str, min_s: float = 12.0):
    rows = [r for r in csv.DictReader(open(gmd / "info.csv"))
            if r["split"] == split and r["beat_type"] == "beat" and float(r["duration"]) >= min_s]
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for r in rows:
        pm = pretty_midi.PrettyMIDI(str(gmd / r["midi_filename"]))
        bpm = float(r["bpm"])
        num, den = (int(v) for v in r["time_signature"].split("-"))
        notes = [n for inst in pm.instruments for n in inst.notes if n.start < max_s]
        notes.sort(key=lambda n: n.start)
        if len(notes) < 16:
            continue
        name = f"{Path(r['midi_filename']).stem}_{r['drummer']}"
        d = out / name
        d.mkdir(exist_ok=True)
        # GMD tempo is constant per file and time 0 is the start of bar 1 (recorded to a click).
        spb = 60.0 / bpm
        hits = []
        rpm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        kit = pretty_midi.Instrument(program=0, is_drum=True)
        for n in notes:
            comp = GM_TO_COMP.get(n.pitch)
            if comp is None:
                continue
            hits.append({"time": round(n.start, 4), "beat": round(n.start / spb, 4), "component": comp,
                         "cls5": COMP_TO_CLS5[comp], "velocity": n.velocity})
            kit.notes.append(pretty_midi.Note(n.velocity, RENDER_KEY.get(n.pitch, n.pitch), n.start, n.start + 0.1))
        rpm.instruments.append(kit)
        mid = d / "drums.mid"
        rpm.write(str(mid))
        wav = d / "drums.wav"
        subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.6", "-r", str(SR), "-F", str(wav), SF2, str(mid)],
                       check=True, capture_output=True)
        truth = {"name": name, "source": f"Groove MIDI Dataset {r['midi_filename']} (CC BY 4.0)",
                 "style": r["style"], "bpm": bpm, "beats_per_bar": num, "beat_unit": den,
                 "first_downbeat_s": 0.0, "duration_s": min(max_s, float(r["duration"])), "hits": hits}
        json.dump(truth, open(d / "truth.json", "w"), indent=0)
        index.append({"name": name, "style": r["style"], "bpm": bpm, "n_hits": len(hits)})
        print(name, r["style"], bpm, len(hits))
    json.dump(index, open(out / "index.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("gmd")
    ap.add_argument("out")
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    build(Path(a.gmd), Path(a.out), a.max_seconds, a.split)
