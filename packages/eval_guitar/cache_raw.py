"""Build the guitar score-correctness test set and cache raw model notes.

For each GuitarSet track in the given parquet files (CC BY 4.0, HF jhartquist/guitarset):
writes <out>/<track_id>/{guitar.wav, truth.json, raw_notes.json}. raw_notes.json is the
guitar model's output BEFORE any post-processing, so the post-processing (music theory)
steps can be re-run and measured in seconds instead of re-running the model.

usage: python cache_raw.py OUT_DIR gs-0000.parquet [gs-0006.parquet ...] [--clip 30]
       python cache_raw.py OUT_DIR --synthetic $MUSIFIND_TESTDATA   (FluidSynth set)
"""
import argparse
import io
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from musifind_transcribe import engines  # noqa: E402


def raw_notes(wav):
    if engines.hr_guitar_available():
        notes, meta = engines.hr_guitar_notes(wav, "standard")
    else:
        notes, meta = engines.basic_pitch_notes(wav, "guitar", "standard")
    return {"model": meta["model"],
            "notes": [dict(onset=n.onset, offset=n.offset, pitch=n.pitch, velocity=n.velocity,
                           confidence=n.confidence) for n in notes]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("parquets", nargs="*")
    ap.add_argument("--clip", type=float, default=30.0)
    ap.add_argument("--synthetic")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.synthetic:
        for song in sorted(os.listdir(a.synthetic)):
            src = os.path.join(a.synthetic, song)
            if not os.path.exists(os.path.join(src, "guitar.wav")):
                continue
            d = os.path.join(a.out, "synth_" + song)
            os.makedirs(d, exist_ok=True)
            truth = json.load(open(os.path.join(src, "truth.json")))
            notes = truth["instruments"]["guitar"]
            bpm, bpb, fd = truth["bpm"], truth["beats_per_bar"], truth["first_downbeat_s"]
            beats = list(np.arange(fd, truth["duration_s"], 60.0 / bpm))
            k = truth["key"].split()
            json.dump({"source": song, "kind": "synthetic", "tempo_bpm": bpm, "beats_per_bar": bpb,
                       "key_mode": f"{k[0]}:{k[1]}", "beats_s": beats, "clip_s": truth["duration_s"],
                       "notes": [dict(onset_s=n["start"], offset_s=n["end"], midi=n["pitch"],
                                      string=None) for n in notes]},
                      open(os.path.join(d, "truth.json"), "w"))
            for f in ("guitar.wav", "mix.wav"):
                if not os.path.exists(os.path.join(d, f)):
                    os.symlink(os.path.join(src, f), os.path.join(d, f))
            if not os.path.exists(os.path.join(d, "raw_notes.json")):
                json.dump(raw_notes(os.path.join(d, "guitar.wav")), open(os.path.join(d, "raw_notes.json"), "w"))
            print(song, flush=True)
        return
    import pyarrow.parquet as pq
    cols = ["track_id", "player", "style", "tempo_bpm", "key_mode", "audio_mono_mic", "notes",
            "chords", "beats_s"]
    for p in a.parquets:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=2, columns=cols):
            for r in batch.to_pylist():
                d = os.path.join(a.out, r["track_id"])
                if os.path.exists(os.path.join(d, "raw_notes.json")):
                    continue
                os.makedirs(d, exist_ok=True)
                x, sr = sf.read(io.BytesIO(r["audio_mono_mic"]["bytes"]), dtype="float32")
                x = x[: int(a.clip * sr)]
                sf.write(os.path.join(d, "guitar.wav"), x, sr)
                clip = len(x) / sr
                truth = {"source": r["track_id"], "kind": "guitarset", "player": r["player"],
                         "style": r["style"], "tempo_bpm": r["tempo_bpm"], "key_mode": r["key_mode"],
                         "notes": [n for n in r["notes"] if n["onset_s"] < clip],
                         "chords": [c for c in r["chords"] if c["onset_s"] < clip],
                         "beats_s": [b for b in r["beats_s"] if b < clip], "clip_s": clip}
                json.dump(truth, open(os.path.join(d, "truth.json"), "w"))
                json.dump(raw_notes(os.path.join(d, "guitar.wav")), open(os.path.join(d, "raw_notes.json"), "w"))
                print(r["track_id"], len(truth["notes"]), flush=True)


if __name__ == "__main__":
    main()
