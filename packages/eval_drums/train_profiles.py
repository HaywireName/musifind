"""Count where in the bar each drum plays, from the Groove MIDI Dataset TRAIN split.

Produces P(16th position in a 4/4 bar | drum class) and the tempo distribution, used as
the groove prior in musifind_transcribe/drum_meter.py. The test split (used by
score_eval.py) is not read here.

Usage: python train_profiles.py GMD_DIR
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pretty_midi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_gmd import GM_TO_COMP, COMP_TO_CLS5  # noqa: E402

MIN_VEL = 60
CLASSES = ("kick", "snare", "hihat", "cymbal", "tom")


def main(gmd):
    gmd = Path(gmd)
    rows = [r for r in csv.DictReader(open(gmd / "info.csv"))
            if r["split"] == "train" and r["time_signature"] == "4-4"]
    BANDS = ((0, 85), (85, 115), (115, 999))
    counts = {(bt, c, b): np.ones(16) for bt in ("beat", "fill") for c in CLASSES for b in BANDS}  # add-one
    bpms = []
    for r in rows:
        pm = pretty_midi.PrettyMIDI(str(gmd / r["midi_filename"]))
        spb = 60.0 / float(r["bpm"])
        notes = [n for i in pm.instruments for n in i.notes if n.pitch in GM_TO_COMP]
        if len(notes) < 8:
            continue
        b = np.array([n.start / spb for n in notes])
        offs = np.linspace(-0.125, 0.125, 51)
        o = offs[int(np.argmin([np.abs((b + x) * 4 - np.round((b + x) * 4)).mean() for x in offs]))]
        pos = np.round((b + o) * 4).astype(int) % 16
        for n, p in zip(notes, pos):
            if n.velocity < MIN_VEL:       # ghost notes: the drum model rarely hears them
                continue
            band = next(b for b in BANDS if b[0] <= float(r["bpm"]) < b[1])
            counts[(r["beat_type"], COMP_TO_CLS5[GM_TO_COMP[n.pitch]], band)][p] += 1
        if r["beat_type"] == "beat":
            bpms.append(float(r["bpm"]))
    prof = {}
    for b in BANDS:
        for c in CLASSES:
            tot = counts[("beat", c, b)] + 0.25 * counts[("fill", c, b)]   # fills: real, rarer in songs
            prof[f"{b[0]}-{b[1]}:{c}"] = [round(float(v) * 100, 1) for v in tot / tot.sum()]
    out = {"bar_profile_4_4": prof, "bpm_log_mean": float(np.mean(np.log(bpms))),
           "bpm_log_std": float(np.std(np.log(bpms))), "n_performances": len(rows)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
