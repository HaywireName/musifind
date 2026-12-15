"""Score-level guitar evaluation: is the *written score* right, not just the raw notes?

Runs the full transcribe("guitar", ...) on each cached test track (see cache_raw.py), with
the guitar model replaced by its cached raw output, so every post-processing step is
measured exactly as it runs in the app, in seconds.

Metrics per track (mean over tracks is printed per set):
  F        note F1 of the notes list (onset 50 ms, pitch)           -> what the model + cleanup found
  F_score  note F1 of the WRITTEN score: each note's quantized position (bar/16th) is mapped
           back to seconds through the beat grid, so a note snapped to the wrong 16th, a
           chord split over two 16ths, or a wrong tempo all count as errors
  Fo_score same, also requiring the written note length to match (mir_eval offset rule)
  tempo_ok tracked tempo within 4% of the true tempo (no half/double-time error)
  key_ok   key signature (number of sharps/flats) equals the true key's
  acc_rate share of written notes that need an accidental (lower = easier to read)
  sym_note written symbols (notes + rests + tied pieces) per true note (lower = simpler)
  chord_split  share of true chords (>=2 notes within 30 ms) written at more than one position
  string_acc   share of correctly found notes put on the string the player actually used

usage: python score_eval.py TEST_DIR [--true-beats] [--only PREFIX] [--json out.json] [-v]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings
from collections import defaultdict

import numpy as np
import mir_eval

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from musifind_transcribe import core, engines, rhythm, guitar_theory  # noqa: E402
from musifind_transcribe.events import NoteEvent  # noqa: E402

_CAP = {}
_orig_quantize = guitar_theory.quantize
_orig_track = rhythm.track_beats
TRUE_BEATS = {"on": False, "beats": None}


def _quantize_spy(events, grid, phase, *a, **k):
    bar0, info = _orig_quantize(events, grid, phase, *a, **k)
    # the quantizer may calibrate a constant offset of the grid; the written beats are then
    # at grid + offset in the audio
    _CAP["grid"] = np.asarray(grid, dtype=float) + float(info.get("grid_offset_s", 0.0))
    _CAP["bar0"] = bar0
    return bar0, info


def _track_spy(path, *a, **k):
    beats, tempo, duration, info = _orig_track(path, *a, **k)
    if TRUE_BEATS["on"] and TRUE_BEATS["beats"] is not None and len(TRUE_BEATS["beats"]) >= 4:
        beats = np.asarray(TRUE_BEATS["beats"], dtype=float)
        tempo = 60.0 / float(np.median(np.diff(beats)))
        info = {**info, "method": "ground-truth beats (evaluation only)"}
    return beats, tempo, duration, info


guitar_theory.quantize = _quantize_spy
rhythm.track_beats = _track_spy

FIFTHS_MAJOR = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "Gb": -6, "Db": -5, "C#": -5,
                "Ab": -4, "G#": -4, "Eb": -3, "D#": -3, "Bb": -2, "A#": -2, "F": -1, "Cb": 5}


def true_fifths(key_mode):
    tonic, mode = key_mode.split(":")
    if mode.startswith("min"):
        # relative major is 3 semitones up
        pcs = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
        alias = {"C#": "Db", "D#": "Eb", "F#": "Gb", "G#": "Ab", "A#": "Bb", "Cb": "B"}
        tonic = pcs[(pcs.index(alias.get(tonic, tonic)) + 3) % 12]
    return FIFTHS_MAJOR[tonic]


def same_signature(a, b):
    return a == b or {a, b} in ({6, -6}, {5, -7}, {-5, 7})   # F#/Gb, B/Cb, Db/C# enharmonic


def _iv(ns, on, off):
    # +10 s on both sides: a note written on a beat just before 0 s maps to a negative time,
    # which mir_eval rejects; a constant shift does not change any matching
    return np.array([[n[on] + 10.0, max(n[off], n[on] + 0.02) + 10.0] for n in ns])


def f1(ref, est, offsets=False):
    if not est or not ref:
        return 0.0, 0.0, 0.0
    ri, ei = _iv(ref, "on", "off"), _iv(est, "on", "off")
    rp = mir_eval.util.midi_to_hz(np.array([n["pitch"] for n in ref], dtype=float))
    ep = mir_eval.util.midi_to_hz(np.array([n["pitch"] for n in est], dtype=float))
    P, R, F, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ri, rp, ei, ep, offset_ratio=0.2 if offsets else None, offset_min_tolerance=0.1)
    return P, R, F


def match(ref, est, window=0.05):
    """Greedy onset+pitch match; returns list of (ref_i, est_i)."""
    used, pairs = set(), []
    for i, r in enumerate(ref):
        best, bj = window, None
        for j, e in enumerate(est):
            if j in used or e["pitch"] != r["pitch"]:
                continue
            d = abs(e["on"] - r["on"])
            if d <= best:
                best, bj = d, j
        if bj is not None:
            used.add(bj)
            pairs.append((i, bj))
    return pairs


def run_track(d):
    truth = json.load(open(os.path.join(d, "truth.json")))
    raw = json.load(open(os.path.join(d, "raw_notes.json")))
    wav = os.path.join(d, "guitar.wav")
    mix = os.path.join(d, "mix.wav") if os.path.exists(os.path.join(d, "mix.wav")) else wav

    def fake_engine(stem, mode="standard", device=None):
        ns = [NoteEvent(onset=n["onset"], offset=n["offset"], pitch=n["pitch"], velocity=n["velocity"],
                        confidence=n["confidence"], source=stem) for n in raw["notes"]]
        return ns, {"model": raw["model"], "params": {}, "confidence_meaning": "cached"}
    engines.hr_guitar_available = lambda: True
    engines.hr_guitar_notes = fake_engine
    _CAP.clear()
    TRUE_BEATS["beats"] = truth.get("beats_s")
    res = core.transcribe("guitar", {"stem_wav": wav}, mix_wav=mix)
    grid, bar0 = _CAP["grid"], _CAP["bar0"]
    idx = np.arange(len(grid))

    def q2t(q):
        return float(np.interp(bar0 + q / rhythm.SUBDIV, idx, grid))
    ref = [dict(on=n["onset_s"], off=n["offset_s"], pitch=int(round(n["midi"])), string=n.get("string"))
           for n in truth["notes"]]
    est = [dict(on=n["start"], off=n["end"], pitch=n["pitch"], string=n.get("string"),
                q=n["start_q"]) for n in res["notes"]]
    est_q = [dict(on=q2t(n["start_q"]), off=q2t(n["start_q"] + n["dur_q"]), pitch=n["pitch"])
             for n in res["notes"]]
    out = {}
    out["P"], out["R"], out["F"] = f1(ref, est)
    _, _, out["F_score"] = f1(ref, est_q)
    _, _, out["Fo_score"] = f1(ref, est_q, offsets=True)
    tb = truth.get("tempo_bpm")
    out["tempo_est"] = res["tempo_bpm"]
    out["tempo_ok"] = float(abs(res["tempo_bpm"] / tb - 1) < 0.04) if tb else None
    est_f = res["key"]["fifths"]
    out["key_est"] = res["key"]["name"]
    out["key_ok"] = float(same_signature(est_f, true_fifths(truth["key_mode"]))) if truth.get("key_mode") else None
    xml = res["musicxml"]
    notes_xml = re.findall(r"<note[ >].*?</note>", xml)
    pitched = [x for x in notes_xml if "<pitch>" in x and '<tie type="stop"/>' not in x]
    out["acc_rate"] = sum("<accidental>" in x for x in pitched) / max(1, len(pitched))
    out["sym_note"] = len(notes_xml) / max(1, len(ref))
    # chord splitting
    pairs = match(ref, est)
    e_of = {i: j for i, j in pairs}
    chords, cur = [], []
    for i in sorted(range(len(ref)), key=lambda i: ref[i]["on"]):
        if cur and ref[i]["on"] - ref[cur[0]]["on"] > 0.03:
            chords.append(cur)
            cur = []
        cur.append(i)
    if cur:
        chords.append(cur)
    chords = [c for c in chords if len(c) >= 2]
    splits = tot = 0
    for c in chords:
        qs = {est[e_of[i]]["q"] for i in c if i in e_of}
        if len([i for i in c if i in e_of]) >= 2:
            tot += 1
            splits += len(qs) > 1
    out["chord_split"] = splits / tot if tot else None
    sp = [(ref[i]["string"], est[j]["string"]) for i, j in pairs if ref[i]["string"] is not None]
    # GuitarSet strings are 0 = low E .. 5 = high E; MusiFind 1 = high E .. 6 = low E
    out["string_acc"] = (sum(6 - r == e for r, e in sp) / len(sp)) if sp else None
    out["n_ref"], out["n_est"] = len(ref), len(est)
    return out


def summarize(rows, keys):
    out = {}
    for k in keys:
        v = [r[k] for r in rows if r.get(k) is not None]
        out[k] = round(float(np.mean(v)), 3) if v else None
    return out


KEYS = ["F", "F_score", "Fo_score", "tempo_ok", "key_ok", "acc_rate", "sym_note", "chord_split", "string_acc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test_dir")
    ap.add_argument("--only", default="")
    ap.add_argument("--json")
    ap.add_argument("--label", default="")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--true-beats", action="store_true",
                    help="use the ground-truth beat times instead of the beat tracker, to measure "
                         "the guitar-side notation steps separately from beat-tracking errors")
    a = ap.parse_args()
    TRUE_BEATS["on"] = a.true_beats
    rows = {}
    for name in sorted(os.listdir(a.test_dir)):
        d = os.path.join(a.test_dir, name)
        if not name.startswith(a.only) or not os.path.exists(os.path.join(d, "raw_notes.json")):
            continue
        try:
            rows[name] = run_track(d)
        except core.TranscriptionError as ex:
            rows[name] = {"error": ex.user_message}
        if a.v:
            print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[name].items()}, flush=True)
    sets = defaultdict(list)
    for name, r in rows.items():
        if "error" in r:
            continue
        if name.startswith("synth_"):
            sets["synthetic"].append(r)
        else:
            sets["guitarset_" + name.rsplit("_", 1)[1]].append(r)
    print(f"{'set':18s} n  " + " ".join(f"{k:>11s}" for k in KEYS))
    summ = {}
    for s in sorted(sets):
        summ[s] = summarize(sets[s], KEYS)
        print(f"{s:18s} {len(sets[s]):2d} " + " ".join(
            f"{summ[s][k] if summ[s][k] is not None else '-':>11}" for k in KEYS))
    allr = [r for v in sets.values() for r in v]
    summ["all"] = summarize(allr, KEYS)
    print(f"{'all':18s} {len(allr):2d} " + " ".join(f"{summ['all'][k] if summ['all'][k] is not None else '-':>11}" for k in KEYS))
    errs = {k: v["error"] for k, v in rows.items() if "error" in v}
    if errs:
        print("errors:", errs)
    if a.json:
        json.dump({"label": a.label, "summary": summ, "tracks": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
