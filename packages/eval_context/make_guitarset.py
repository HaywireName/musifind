"""Extract a GuitarSet subset (HF `jhartquist/guitarset`, CC BY 4.0) for the context eval.

Usage:
    python make_guitarset.py OUT_DIR PARQUET [PARQUET ...] [--solo-per-file 3] [--delete]

Per track writes OUT_DIR/<track_id>/mix.wav (mono mic, 22050 Hz) and truth.json:
    tempo_bpm, key (tonic name), mode, key_tonic_pc, style, player, kind (comp|solo),
    beats (s), downbeats (s, inferred: see below), beats_per_bar, chords [start,end,label].

Annotation notes (checked on the data, see README):
  * beats_s is a perfectly isochronous click grid starting at 0.0 (players recorded to a
    metronome / backing track), so tempo truth is exact.
  * GuitarSet chords here are the *performed* chord labels inferred from the comp take
    (e.g. 'D#:sus2(7)/1', 'G#:maj6(2,b5,*5)/1'); the solo takes carry the same chords
    (the harmony the soloist played over). They are valid mir_eval syntax.
  * No downbeat annotation is shipped; every chord onset falls on a beat index that is a
    multiple of 4 counted from beat 0, i.e. beat 0 is a downbeat and the meter is 4/4.
    We infer beats_per_bar as the largest of (4, 3) dividing every chord-onset index
    and store downbeats = beats[::bpb] with downbeats_inferred = true.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import librosa

PC = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6,
      "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11}
SR = 22050


def infer_meter(beats, chords):
    b = np.asarray(beats)
    idx = [int(np.argmin(np.abs(b - c["onset_s"]))) for c in chords]
    for bpb in (4, 3):
        if all(i % bpb == 0 for i in idx):
            return bpb, True
    return 4, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("parquets", nargs="+")
    ap.add_argument("--solo-per-file", type=int, default=3)
    ap.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cols = ["track_id", "player", "style", "tempo_bpm", "key", "mode", "duration_s",
            "audio_mono_mic", "chords", "beats_s"]
    for p in a.parquets:
        f = pq.ParquetFile(p)
        nsolo = 0
        for rg in range(f.num_row_groups):
            for r in f.read_row_group(rg, columns=cols).to_pylist():
                kind = r["style"]
                if kind == "solo":
                    if nsolo >= a.solo_per_file:
                        continue
                    nsolo += 1
                tid = r["track_id"]
                d = os.path.join(a.out, tid)
                os.makedirs(d, exist_ok=True)
                y, sr = sf.read(io.BytesIO(r["audio_mono_mic"]["bytes"]), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                if sr != SR:
                    y = librosa.resample(y, orig_sr=sr, target_sr=SR)
                sf.write(os.path.join(d, "mix.wav"), y, SR, subtype="PCM_16")
                beats = [float(x) for x in r["beats_s"]]
                bpb, ok = infer_meter(beats, r["chords"])
                style = tid.split("_")[1].split("-")[0].rstrip("0123456789")
                truth = {
                    "name": tid, "source": "GuitarSet (CC BY 4.0) via HF jhartquist/guitarset",
                    "player": int(r["player"]), "style": style, "kind": kind,
                    "tempo_bpm": float(r["tempo_bpm"]), "key": f"{r['key']} {r['mode']}",
                    "key_tonic_pc": PC[r["key"]], "mode": r["mode"],
                    "beats_per_bar": bpb, "meter_inferred_from_chords": ok,
                    "beats": beats, "downbeats": beats[::bpb], "downbeats_inferred": True,
                    "chords": [{"start": c["onset_s"], "end": c["offset_s"], "label": c["label"]}
                               for c in r["chords"]],
                    "chord_annotation": "performed (inferred from comp take)",
                    "duration_s": float(len(y) / SR),
                }
                with open(os.path.join(d, "truth.json"), "w") as fh:
                    json.dump(truth, fh, indent=1)
                print(tid, kind, bpb, flush=True)
        if a.delete:
            os.remove(p)


if __name__ == "__main__":
    main()
