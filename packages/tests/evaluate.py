"""Measure transcription accuracy against ground truth.

usage: python -m tests.evaluate <testdata_dir> [<synth_dir>] > results.md

testdata_dir: the shared FluidSynth set (song/{mix,guitar,piano,drums}.wav + truth.json)
synth_dir:    output of tests/synth.py (guitar/piano/drums.wav + *.truth.json)
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import mir_eval

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from musifind_transcribe import transcribe, TranscriptionError  # noqa: E402

COLLAPSE = {"hihat_closed": "hihat", "hihat_open": "hihat", "hihat": "hihat",
            "crash": "cymbal", "ride": "cymbal", "cymbal": "cymbal",
            "tom_high": "tom", "tom_mid": "tom", "tom_floor": "tom", "tom": "tom",
            "kick": "kick", "snare": "snare", "unknown": "unknown"}


def note_scores(ref, est):
    if not est:
        return dict(P=0, R=0, F=0, F_off=0)
    ri = np.array([[n["start"], max(n["end"], n["start"] + 0.02)] for n in ref])
    rp = np.array([mir_eval.util.midi_to_hz(n["pitch"]) for n in ref])
    ei = np.array([[n["start"], max(n["end"], n["start"] + 0.02)] for n in est])
    ep = np.array([mir_eval.util.midi_to_hz(n["pitch"]) for n in est])
    P, R, F, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, offset_ratio=None)
    _, _, Fo, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep)
    return dict(P=P, R=R, F=F, F_off=Fo)


def drum_scores(ref, est):
    out = {}
    classes = sorted({COLLAPSE[r["component"]] for r in ref})
    tot_ref = np.array(sorted(set(round(r["time"], 3) for r in ref)))
    tot_est = np.array(sorted(set(round(e["time"], 3) for e in est)))
    out["any_hit"] = mir_eval.onset.f_measure(tot_ref, tot_est, window=0.05)[0] if len(tot_est) else 0
    for c in classes:
        r = np.array(sorted(x["time"] for x in ref if COLLAPSE[x["component"]] == c))
        e = np.array(sorted(x["time"] for x in est if COLLAPSE[x["component"]] == c))
        out[c] = mir_eval.onset.f_measure(r, e, window=0.05)[0] if len(e) and len(r) else 0.0
    return out


def bar_check(res, truth_bpm, first_downbeat, beats_per_bar):
    """Is bar 1 of the score on a true downbeat? (within 1/8 beat)"""
    bar_s = 60 / truth_bpm * beats_per_bar
    beat_s = 60 / truth_bpm
    b1 = res["beat_tracking"]["bar1_time"]
    off = ((b1 - first_downbeat) % bar_s)
    off = min(off, bar_s - off)
    return off < beat_s / 8


def quant_check(res, truth_bpm, first_downbeat):
    """Fraction of matched notes whose quantized position equals the true 16th position
    (relative to the score's own bar 1)."""
    s16 = 60 / truth_bpm / 4
    b1 = res["beat_tracking"]["bar1_time"]
    good = 0
    tot = 0
    for n in res["notes"]:
        true_q = round((n["start"] - b1) / s16)
        tot += 1
        good += int(true_q == n["start_q"])
    return good / tot if tot else 0


def run(label, inst, stem, mix, truth_notes, bpm, downbeat, bpb, rows, out_dir):
    t = time.time()
    try:
        res = transcribe(inst, stem, mix_wav=mix, out_dir=out_dir)
    except TranscriptionError as e:
        rows.append(f"| {label} | {inst} | ERROR: {e.user_message} | | | | | |")
        return None
    dt = time.time() - t
    tempo_err = abs(res["tempo_bpm"] - bpm) / bpm
    bar_ok = bar_check(res, bpm, downbeat, bpb) if downbeat is not None else "n/a"
    if inst == "drums":
        s = drum_scores(truth_notes, res["drum_events"])
        detail = ", ".join(f"{k} {v:.2f}" for k, v in s.items())
        rows.append(f"| {label} | drums | hit F1 {s['any_hit']:.2f} | {detail} | "
                    f"{res['tempo_bpm']} ({tempo_err:.0%}) | {bar_ok} | n/a | {dt:.0f}s |")
    else:
        s = note_scores(truth_notes, res["notes"])
        q = quant_check(res, bpm, downbeat) if downbeat is not None else float("nan")
        key = res["key"]["name"]
        rows.append(f"| {label} | {inst} | P {s['P']:.2f} R {s['R']:.2f} **F1 {s['F']:.2f}** | "
                    f"F1 w/ offsets {s['F_off']:.2f}; removed {res['removed']}; key {key} | "
                    f"{res['tempo_bpm']} ({tempo_err:.0%}) | {bar_ok} | {q:.2f} | {dt:.0f}s |")
    return res


def main():
    td = sys.argv[1]
    synth = sys.argv[2] if len(sys.argv) > 2 else None
    out_root = os.environ.get("EVAL_OUT", "/tmp/musifind_eval")
    rows = ["| clip | inst | notes / hits | detail | tempo (err) | bar 1 on downbeat | 16th grid exact | time |",
            "|---|---|---|---|---|---|---|---|"]
    for song in sorted(os.listdir(td)):
        d = os.path.join(td, song)
        if not os.path.isdir(d):
            continue
        truth = json.load(open(os.path.join(d, "truth.json")))
        for inst in ("guitar", "piano", "drums"):
            ref = truth["instruments"][inst]
            if inst == "drums":
                ref = [{"time": r.get("time", r.get("start")), "component": r.get("component", r.get("name"))}
                       for r in ref]
            run(f"{song} stem", inst, os.path.join(d, f"{inst}.wav"), os.path.join(d, "mix.wav"),
                ref, truth["bpm"], truth["first_downbeat_s"], truth["beats_per_bar"], rows,
                os.path.join(out_root, song))
        # contamination baseline: transcribe the full mix as if it were the guitar
        ref = truth["instruments"]["guitar"]
        run(f"{song} FULL MIX as guitar (no isolation)", "guitar", os.path.join(d, "mix.wav"), None,
            ref, truth["bpm"], truth["first_downbeat_s"], truth["beats_per_bar"], rows,
            os.path.join(out_root, song + "_mix"))
    if synth:
        for name in ("guitar", "piano", "drums", "guitar_bassleak"):
            tr = json.load(open(os.path.join(synth, f"{name}.truth.json")))
            inst = name.split("_")[0]
            if inst == "drums":
                ref = [{"time": e["onset"], "component": e["component"]} for e in tr["events"]]
            else:
                ref = [{"pitch": n["pitch"], "start": n["onset"], "end": n["offset"]} for n in tr["notes"]]
            run(f"synth {name}", inst, os.path.join(synth, f"{name}.wav"), None, ref, tr["bpm"],
                tr["t0"], 4, rows, os.path.join(out_root, "synth_" + name))
    print("\n".join(rows))


if __name__ == "__main__":
    main()
