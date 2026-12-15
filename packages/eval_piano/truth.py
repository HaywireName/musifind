"""Extract ground-truth piano notation from ASAP (MusicXML scores) and the shared pop set.

usage: python truth.py <asap_dir> <testdata_dir> <out.json>

Each piece -> {name, split, bpb, notes: [[q_on, q_dur, pitch, step, alter, staff]], fifths,
rests (visible rests in the excerpt)}. Times are in quarter notes from bar 1 beat 1.
Only constant x/4 meters (2/4, 3/4, 4/4) and single-part scores are kept; grace notes are
dropped (they have no metrical position). Each piece is cut to its first EXCERPT_Q quarters.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import partitura as pt  # noqa: E402

EXCERPT_Q = 96  # quarters (24 bars of 4/4)


def split_of(name):
    # stable dev/test split: tune on dev, report on test
    return "dev" if int(hashlib.md5(name.encode()).hexdigest(), 16) % 2 == 0 else "test"


def score_notes(path):
    s = pt.load_musicxml(path)
    if len(s.parts) != 1:
        return None, "parts"
    p = s.parts[0]
    ts = list(p.iter_all(pt.score.TimeSignature))
    if not ts or len({(t.beats, t.beat_type) for t in ts}) != 1:
        return None, "meter changes"
    if ts[0].beat_type != 4 or ts[0].beats not in (2, 3, 4):
        return None, f"meter {ts[0].beats}/{ts[0].beat_type}"
    qm = p.quarter_map
    ks = sorted(p.iter_all(pt.score.KeySignature), key=lambda k: k.start.t)
    meas = sorted(p.iter_all(pt.score.Measure), key=lambda m: m.start.t)
    # bar 1 = first full measure (skip a pickup)
    bpb = ts[0].beats
    m0 = meas[0]
    q_m0 = float(qm(m0.start.t))
    if float(qm(m0.end.t)) - q_m0 < bpb - 1e-6:   # pickup
        q_bar1 = float(qm(m0.end.t))
    else:
        q_bar1 = q_m0
    notes = {}
    for n in p.notes_tied:
        if isinstance(n, pt.score.GraceNote):
            continue
        on = float(qm(n.start.t)) - q_bar1
        dur = float(qm(n.start.t + n.duration_tied)) - float(qm(n.start.t))
        if on >= EXCERPT_Q or dur <= 0:
            continue
        k = (round(on, 4), n.midi_pitch)
        cur = notes.get(k)
        if cur is None or dur > cur[1]:
            notes[k] = [round(on, 4), round(dur, 4), int(n.midi_pitch), n.step, int(n.alter or 0),
                        int(n.staff or 1)]
    rests = 0
    for r in p.iter_all(pt.score.Rest):
        if float(qm(r.start.t)) - q_bar1 < EXCERPT_Q and not getattr(r, "hidden", False):
            rests += 1
    fifths = ks[0].fifths if ks else 0
    return {"bpb": bpb, "fifths": int(fifths), "notes": sorted(notes.values()),
            "rests": rests, "pickup_q": round(q_bar1 - q_m0, 4)}, "ok"


SCALE_STEPS = "CDEFGAB"




def main(asap, testdata, out):
    pieces, skipped = [], {}
    for path in sorted(glob.glob(os.path.join(asap, "**", "xml_score.musicxml"), recursive=True)):
        name = os.path.relpath(os.path.dirname(path), asap)
        try:
            d, why = score_notes(path)
        except Exception as ex:  # noqa: BLE001
            d, why = None, f"parse error {type(ex).__name__}"
        if d is None or len(d["notes"]) < 40:
            skipped[why if d is None else "too few notes"] = skipped.get(why if d is None else "too few notes", 0) + 1
            continue
        d.update(name=name, split=split_of(name), source="ASAP")
        pieces.append(d)
        print(name, d["bpb"], d["fifths"], len(d["notes"]), file=sys.stderr)
    json.dump({"pieces": pieces, "skipped": skipped, "excerpt_q": EXCERPT_Q}, open(out, "w"))
    print(f"{len(pieces)} pieces kept; skipped {skipped}", file=sys.stderr)


if __name__ == "__main__":
    main(*sys.argv[1:4])
