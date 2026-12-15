"""Piano notation benchmark: ground-truth scores -> simulated transcriber output ->
piano.notate -> MusicXML -> compare with the score.

usage: python run_eval.py <piano_truth.json> [--split dev|test|all] [--clean] [--json out.json]
       [--only SUBSTR] [--max N]

What is simulated (seeded, so every run sees the same input):
  * expressive timing: a smooth random tempo curve (+-15%), base 60-130 quarter BPM
  * onset jitter (sd 12 ms) and chord spread, early releases (articulation 70-100%),
    release jitter (sd 30 ms)
  * beat-tracker error on the grid (sd 15 ms) -- downbeat and meter are given (the shared
    context thread owns those)
  * transcriber errors (skipped with --clean): 2% missed notes, 3% extra short quiet notes
    (octave/12th ghosts of real notes, or neighbours)

What is measured, on the notes the score shows (parsed back from the written MusicXML):
  note_f1      pitch + onset within 1/2 quarter; extras/misses hurt it
  onset        matched notes whose notated onset is exactly the score's
  dur          matched notes whose notated (tied) length is exactly the score's
  dur_close    ... within 25%
  spell        matched notes with the score's letter name + accidental
  staff        matched notes on the score's staff (treble / bass)
  key          excerpts whose key signature equals the score's
  truncated    (diagnostic) chords shortened by voice allocation, per score note
  symbols      (notes + tied pieces + visible rests written) / (same in the score); 1.0 = as
               busy as the score, higher = more clutter
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import warnings
from collections import defaultdict

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import partitura as pt  # noqa: E402
from musifind_transcribe import piano, rhythm  # noqa: E402
from musifind_transcribe.events import NoteEvent  # noqa: E402

SKIP = ("_repeat",)


def simulate(piece, seed, clean=False):
    rng = np.random.default_rng(seed)
    notes = piece["notes"]
    bpb = piece["bpb"]
    q_first = min(n[0] for n in notes)
    q_last = max(n[0] + n[1] for n in notes)
    q0 = int(np.floor(q_first)) - 8
    q1 = int(np.ceil(q_last)) + 8
    qs = np.arange(q0, q1 + 1)
    base = 60.0 / rng.uniform(60, 130)
    walk = np.cumsum(rng.normal(0, 0.03, len(qs)))
    walk = np.convolve(walk, np.ones(5) / 5, mode="same")
    walk = np.clip(walk - walk.mean(), -0.15, 0.15)
    ibi = base * np.exp(walk)
    times = np.concatenate([[0.0], np.cumsum(ibi[:-1])]) + 1.0 - (0 - q0) * 0  # q0 at t=1s
    times = times - times[0] + 1.0

    def t_of(q):
        return float(np.interp(q, qs, times))

    events, truth_idx = [], []
    for i, (q_on, q_dur, pitch, *_r) in enumerate(notes):
        if not clean and rng.random() < 0.02:
            continue
        on = t_of(q_on) + rng.normal(0, 0.012)
        art = rng.uniform(0.7, 1.0)
        off = t_of(q_on + q_dur * art) + rng.normal(0, 0.03)
        off = max(off, on + 0.04)
        events.append(NoteEvent(onset=max(0.0, on), offset=off, pitch=int(pitch),
                                velocity=int(rng.integers(40, 100)), confidence=0.8, source="sim"))
        truth_idx.append(i)
    if not clean:
        n_extra = int(0.03 * len(notes))
        for _ in range(n_extra):
            j = int(rng.integers(len(notes)))
            q_on, q_dur, pitch = notes[j][:3]
            p = int(pitch + rng.choice([12, 19, -12, 1, -1, 2, -2]))
            if not 21 <= p <= 108:
                continue
            on = t_of(q_on) + rng.normal(0, 0.012)
            events.append(NoteEvent(onset=on, offset=on + rng.uniform(0.05, 0.25), pitch=p,
                                    velocity=int(rng.integers(15, 40)), confidence=0.8, source="extra"))
            truth_idx.append(-1)
    grid = times + rng.normal(0, 0.015, len(times))
    grid = np.maximum.accumulate(grid + np.arange(len(grid)) * 1e-6)
    phase = int((-q0) % bpb)      # grid index i has quarter q0+i; bar lines where q % bpb == 0
    tempo = 60.0 / float(np.median(np.diff(grid)))
    return events, grid, phase, tempo, qs


def parse_out(xml):
    with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=False) as f:
        f.write(xml)
        path = f.name
    try:
        s = pt.load_musicxml(path)
    finally:
        os.unlink(path)
    p = s.parts[0]
    qm = p.quarter_map
    out = []
    for n in p.notes_tied:
        on = float(qm(n.start.t))
        dur = float(qm(n.start.t + n.duration_tied)) - on
        out.append((on, dur, int(n.midi_pitch), n.step, int(n.alter or 0), int(n.staff or 1)))
    pieces = len(p.notes)  # every written notehead incl. tied continuations
    rests = sum(1 for r in p.iter_all(pt.score.Rest) if not getattr(r, "hidden", False))
    ks = sorted(p.iter_all(pt.score.KeySignature), key=lambda k: k.start.t)
    return out, pieces, rests, (ks[0].fifths if ks else 0)


def truth_symbols(piece):
    # tied pieces in the truth are not exported; approximate by notes (ties are rare-ish)
    return len(piece["notes"]) + piece["rests"]


def match(truth, out, shift):
    """Greedy match by pitch, nearest onset, within half a quarter."""
    by_pitch = defaultdict(list)
    for j, o in enumerate(out):
        by_pitch[o[2]].append(j)
    used = set()
    pairs = []
    cands = []
    for i, t in enumerate(truth):
        for j in by_pitch.get(t[2], []):
            d = abs(out[j][0] + shift - t[0])
            if d <= 0.5 + 1e-9:
                cands.append((d, i, j))
    cands.sort()
    ti = set()
    for d, i, j in cands:
        if i in ti or j in used:
            continue
        ti.add(i)
        used.add(j)
        pairs.append((i, j))
    return pairs


def eval_piece(piece, seed, clean):
    events, grid, phase, tempo, qs = simulate(piece, seed, clean)
    res = piano.notate(events, grid, phase, piece["bpb"], tempo)
    out, n_written, rests, fifths = parse_out(res["musicxml"])
    shift = float(qs[0] + res["bar0"])   # score quarter of the output's bar 1
    truth = piece["notes"]
    pairs = match(truth, out, shift)
    m = len(pairs)
    eq = lambda a, b: abs(a - b) < 1e-3  # noqa: E731
    r = {
        "n_truth": len(truth), "n_out": len(out), "matched": m,
        "onset": sum(eq(out[j][0] + shift, truth[i][0]) for i, j in pairs),
        "dur": sum(eq(out[j][1], truth[i][1]) for i, j in pairs),
        "dur_close": sum(abs(out[j][1] - truth[i][1]) <= 0.25 * truth[i][1] + 1e-6 for i, j in pairs),
        "spell": sum(out[j][3] == truth[i][3] and out[j][4] == truth[i][4] for i, j in pairs),
        "staff": sum(out[j][5] == truth[i][5] for i, j in pairs),
        "key": int(fifths == piece["fifths"]),
        "sym_out": n_written + rests, "sym_truth": truth_symbols(piece),
        # diagnostic: chords shortened because a staff ran out of voices
        "truncated": res["notation_report"].get("truncated_for_voicing", 0),
    }
    return r


def summarize(rows):
    tot = defaultdict(float)
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (int, float)):
                tot[k] += v
    m = max(tot["matched"], 1)
    P = tot["matched"] / max(tot["n_out"], 1)
    R = tot["matched"] / max(tot["n_truth"], 1)
    return {
        "pieces": len(rows), "notes": int(tot["n_truth"]),
        "note_f1": round(2 * P * R / max(P + R, 1e-9), 4), "precision": round(P, 4), "recall": round(R, 4),
        "onset": round(tot["onset"] / m, 4), "dur": round(tot["dur"] / m, 4),
        "dur_close": round(tot["dur_close"] / m, 4), "spell": round(tot["spell"] / m, 4),
        "staff": round(tot["staff"] / m, 4), "key": round(tot["key"] / max(len(rows), 1), 4),
        "symbols": round(tot["sym_out"] / max(tot["sym_truth"], 1), 4),
        "truncated": round(tot["truncated"] / max(tot["n_truth"], 1), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("truth")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--only")
    ap.add_argument("--max", type=int)
    a = ap.parse_args()
    data = json.load(open(a.truth))
    pieces = [p for p in data["pieces"] if not p["name"].endswith(SKIP)
              and (a.split == "all" or p["split"] == a.split)
              and (not a.only or a.only in p["name"])]
    if a.max:
        pieces = pieces[: a.max]
    rows = []
    for k, p in enumerate(pieces):
        seed = int.from_bytes(p["name"].encode()[:8].ljust(8, b"x"), "little") % (2**31)
        try:
            r = eval_piece(p, seed, a.clean)
        except Exception as ex:  # noqa: BLE001
            print(f"FAIL {p['name']}: {type(ex).__name__}: {ex}", file=sys.stderr)
            r = {"n_truth": len(p["notes"]), "n_out": 0, "matched": 0, "key": 0,
                 "sym_out": 0, "sym_truth": truth_symbols(p), "error": str(ex)}
        r["name"] = p["name"]
        rows.append(r)
    summ = summarize(rows)
    print(json.dumps(summ))
    if a.json:
        json.dump({"summary": summ, "rows": rows, "split": a.split, "clean": a.clean},
                  open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
