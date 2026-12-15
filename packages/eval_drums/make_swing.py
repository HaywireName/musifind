"""Build a swung-8ths drum test set from straight Groove MIDI Dataset clips.

The GMD test clips have almost no swing, so swing handling cannot be measured on them.
This takes the straight clips whose groove is built on 8th notes (at most 20% of hits on the
"e"/"a" 16ths), moves every off-beat 8th to 2/3 of the beat (a 2:1 triplet swing, the way
a shuffle or swung groove is played), keeps each hit's human timing deviation, drops the
few 16th-position hits, and re-renders with FluidSynth.

The truth stays the STRAIGHT positions: a swung groove is written as straight 8ths with a
"swing" marking, so that is what a correct score shows.

Usage: python make_swing.py GMD_CLIPS_DIR OUT_DIR [--ratio 0.6667]
GMD_CLIPS_DIR is the output of make_gmd.py.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pretty_midi

from make_gmd import SF2, SR

CLS5_KEY = {"kick": 36, "snare": 38, "hihat_closed": 42, "hihat_open": 46, "tom_floor": 43,
            "tom_mid": 47, "tom_high": 50, "crash": 49, "ride": 51}


def build(src: Path, out: Path, ratio: float):
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for tj in sorted(src.glob("*/truth.json")):
        t = json.load(open(tj))
        b = np.array([h["beat"] for h in t["hits"]])
        offs = np.linspace(-0.125, 0.125, 51)
        res = [np.abs((b + o) * 4 - np.round((b + o) * 4)).mean() for o in offs]
        o = offs[int(np.argmin(res))]
        if min(res) > 0.2:
            continue
        p = np.round((b + o) * 4).astype(int)
        if np.mean(p % 2 == 1) > 0.2 or np.mean(p % 4 == 2) < 0.15:
            continue                      # not an 8th-note groove
        spb = 60.0 / t["bpm"]
        pm = pretty_midi.PrettyMIDI(initial_tempo=t["bpm"])
        kit = pretty_midi.Instrument(program=0, is_drum=True)
        hits = []
        for h, pq, bb in zip(t["hits"], p, b):
            if pq % 2 == 1:
                continue
            dev = bb - pq / 4.0                          # the drummer's own timing
            beat_sw = (pq // 4) + (ratio if pq % 4 == 2 else 0.0) + dev
            tm = max(0.0, beat_sw * spb)
            kit.notes.append(pretty_midi.Note(h["velocity"], CLS5_KEY[h["component"]], tm, tm + 0.1))
            hits.append({**h, "time": round(tm, 4), "beat": pq / 4.0})
        name = t["name"] + "_swing"
        d = out / name
        d.mkdir(exist_ok=True)
        pm.instruments.append(kit)
        pm.write(str(d / "drums.mid"))
        subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.6", "-r", str(SR), "-F", str(d / "drums.wav"),
                        SF2, str(d / "drums.mid")], check=True, capture_output=True)
        json.dump({**t, "name": name, "swing_ratio": ratio, "hits": hits,
                   "source": t["source"] + f"; off-beat 8ths moved to {ratio:.3f} of the beat"},
                  open(d / "truth.json", "w"), indent=0)
        made.append(name)
        print(name, len(hits))
    return made


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--ratio", type=float, default=2 / 3)
    a = ap.parse_args()
    build(Path(a.src), Path(a.out), a.ratio)
