"""Score musifind_transcribe.context.analyze() against ground truth.

Usage (from anywhere):
    python packages/eval_context/run_eval.py [--sets guitarset,synth,testdata] [--limit N]
        [--jobs 4] [--out results.json] [--per-song] [--only SUBSTRING]

Sets (data root /mnt/project-files/musifind/eval/context/, override with --data):
    guitarset   real guitar recordings (GuitarSet, mic): split into guitarset_comp / guitarset_solo
    synth       synthetic songs with exact truth (make_synth.py)
    testdata    the 3 reference songs in /mnt/project-files/musifind/testdata/

Metrics per song, averaged per set:
    tempo_acc1      |est/ref - 1| <= 4 %
    tempo_acc2      same, also allowing x2, /2, x3, /3 (octave / 6/8 ambiguity)
    beat_f          mir_eval.beat.f_measure (70 ms window, no trimming: clips are short)
    beat_amlt       mir_eval continuity AMLt (accepts double/half tempo and off-beat)
    downbeat_f      mir_eval.beat.f_measure on bar lines (GuitarSet: inferred, see README)
    meter_ok        beats_per_bar matches (6/8 truth = 2 dotted-quarter beats; est 6/8 also ok)
    key_weighted    mir_eval.key.weighted_score (1 exact, .5 fifth, .3 relative, .2 parallel)
    key_exact       global key exactly right
    keyseg_acc      time fraction where ctx.key_at(t) is right (songs with key_segments truth)
    chord_root / chord_majmin / chord_mirex / chord_sevenths   mir_eval.chord.evaluate
    sec             wall time of analyze() for the song
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGES = os.path.dirname(HERE)
DATA = "/mnt/project-files/musifind/eval/context/"
TESTDATA = "/mnt/project-files/musifind/testdata/"
KEY_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
PC = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6,
      "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11}
METRICS = ["sec", "tempo_acc1", "tempo_acc2", "beat_f", "beat_amlt", "downbeat_f", "meter_ok",
           "key_weighted", "key_exact", "keyseg_acc", "chord_root", "chord_majmin", "chord_mirex",
           "chord_sevenths"]


# ---------------------------------------------------------------------------- datasets
def _testdata_truth(d):
    t = json.load(open(os.path.join(d, "truth.json")))
    spb = 60.0 / t["bpm"]
    bpb = t["beats_per_bar"]
    bar = bpb * spb
    t0 = t["first_downbeat_s"] + bar          # one count-in bar, then the progression
    nbars = len(t["progression"]) * t["bars_per_chord"]
    end = t0 + nbars * bar
    chords = [{"start": 0.0, "end": t0, "label": "N"}]
    for i, c in enumerate(t["progression"]):
        root = c.rstrip("m") if not c.endswith("maj") else c
        lab = f"{root}:min" if c.endswith("m") else f"{c}:maj"
        s = t0 + i * t["bars_per_chord"] * bar
        chords.append({"start": s, "end": s + t["bars_per_chord"] * bar, "label": lab})
    tonic, mode = t["key"].split()
    return {"name": t["name"], "tempo_bpm": float(t["bpm"]), "beats_per_bar": bpb,
            "beats": list(np.arange(t["first_downbeat_s"], end + 1e-6, spb)),
            "downbeats": list(np.arange(t["first_downbeat_s"], end + 1e-6, bar)),
            "key_tonic_pc": PC[tonic], "mode": mode, "chords": chords}


def discover(sets, data, limit=None, only=None):
    jobs = []
    for s in sets:
        if s == "testdata":
            dirs = sorted(d for d in glob.glob(os.path.join(TESTDATA, "*")) if os.path.exists(os.path.join(d, "truth.json")))
        else:
            dirs = sorted(glob.glob(os.path.join(data, s, "*")))
            dirs = [d for d in dirs if os.path.exists(os.path.join(d, "truth.json"))]
        if only:
            dirs = [d for d in dirs if only in os.path.basename(d)]
        if limit:
            dirs = dirs[:limit]
        jobs += [(s, d) for d in dirs]
    return jobs


def load_truth(setname, d):
    if setname == "testdata":
        return _testdata_truth(d)
    return json.load(open(os.path.join(d, "truth.json")))


# ---------------------------------------------------------------------------- scoring
def _key_str(pc, mode):
    return f"{KEY_NAMES[int(pc) % 12]} {mode}"


def _chord_arrays(chords, dur):
    import mir_eval
    iv, lab = [], []
    for c in chords or []:
        s, e = float(c["start"]), min(float(c["end"]), dur)
        if e - s <= 1e-3:
            continue
        l = c.get("label") or "N"
        try:
            mir_eval.chord.validate([l], [l])
        except Exception:
            l = "X"
        iv.append([s, e])
        lab.append(l)
    if not iv:
        return np.array([[0.0, dur]]), ["N"]
    order = np.argsort([x[0] for x in iv], kind="stable")
    # make intervals non-overlapping (mir_eval requires it): an earlier chord keeps its span
    out_iv, out_lab, prev = [], [], 0.0
    for i in order:
        s, e = max(iv[i][0], prev), iv[i][1]
        if e - s > 1e-3:
            out_iv.append([s, e])
            out_lab.append(lab[i])
            prev = e
    if not out_iv:
        return np.array([[0.0, dur]]), ["N"]
    return np.array(out_iv), out_lab


def score(truth, ctx, dur):
    import mir_eval
    r = {}
    ref_t, est_t = float(truth["tempo_bpm"]), float(ctx.tempo_bpm)
    ratio = est_t / ref_t if ref_t > 0 else 0
    r["tempo_ref"], r["tempo_est"] = ref_t, round(est_t, 2)
    r["tempo_acc1"] = float(abs(ratio - 1) <= 0.04)
    r["tempo_acc2"] = float(any(abs(ratio / m - 1) <= 0.04 for m in (1, 2, 0.5, 3, 1 / 3)))
    rb = np.asarray(truth["beats"], float)
    rb = rb[rb <= dur + 0.05]
    eb = np.sort(np.asarray(ctx.beats, float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r["beat_f"] = float(mir_eval.beat.f_measure(rb, eb))
        try:
            r["beat_amlt"] = float(mir_eval.beat.continuity(rb, eb)[3]) if len(eb) > 1 else 0.0
        except Exception:
            r["beat_amlt"] = 0.0
        if truth.get("downbeats") is not None:
            rd = np.asarray(truth["downbeats"], float)
            rd = rd[rd <= dur + 0.05]
            r["downbeat_f"] = float(mir_eval.beat.f_measure(rd, np.sort(np.asarray(ctx.downbeats, float))))
    ref_bpb = int(truth["beats_per_bar"])
    m = ctx.meter or {}
    est_meter = f"{m.get('numerator', ctx.beats_per_bar)}/{m.get('denominator', 4)}"
    r["meter_ref"] = truth.get("meter", f"{ref_bpb}/4")
    r["meter_est"] = est_meter
    r["meter_ok"] = float(int(ctx.beats_per_bar) == ref_bpb or
                          (r["meter_ref"] == "6/8" and est_meter in ("6/8", "2/4")))
    ref_key = _key_str(truth["key_tonic_pc"], truth["mode"])
    est_key = _key_str(ctx.key["tonic_pc"], ctx.key["mode"])
    r["key_ref"], r["key_est"] = ref_key, est_key
    r["key_weighted"] = float(mir_eval.key.weighted_score(ref_key, est_key))
    r["key_exact"] = float(ref_key == est_key)
    segs = truth.get("key_segments")
    if segs:
        ts = np.arange(0.0, dur, 0.25)
        ok = 0
        for t in ts:
            ref = next((s for s in segs if s["start"] <= t < s["end"]), segs[-1])
            k = ctx.key_at(float(t))
            ok += int(int(k["tonic_pc"]) % 12 == int(ref["tonic_pc"]) % 12 and k["mode"] == ref["mode"])
        r["keyseg_acc"] = ok / max(1, len(ts))
    riv, rlab = _chord_arrays(truth["chords"], dur)
    eiv, elab = _chord_arrays(ctx.chords, dur)
    r["n_est_chords"] = int(sum(l != "N" for l in elab))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ce = mir_eval.chord.evaluate(riv, rlab, eiv, elab)
            for k in ("root", "majmin", "mirex", "sevenths"):
                v = float(ce[k])
                r[f"chord_{k}"] = v if math.isfinite(v) else None
        except Exception as e:  # keep the run going; record why
            r["chord_error"] = repr(e)
    return r


def run_one(job):
    setname, d = job
    if PACKAGES not in sys.path:
        sys.path.insert(0, PACKAGES)
    name = os.path.basename(d.rstrip("/"))
    try:
        import soundfile as sf
        from musifind_transcribe.context import analyze
        wav = os.path.join(d, "mix.wav")
        dur = sf.info(wav).duration
        truth = load_truth(setname, d)
        t = time.time()
        ctx = analyze(wav)
        sec = time.time() - t
        r = score(truth, ctx, dur)
        r["sec"] = round(sec, 2)
        sub = setname
        if setname == "guitarset":
            sub = f"guitarset_{truth.get('kind', 'comp')}"
            r["style"] = truth.get("style")
        return {"set": sub, "song": name, **r}
    except Exception as e:
        import traceback
        return {"set": setname, "song": name, "error": repr(e), "trace": traceback.format_exc()[-2000:]}


def summarize(rows):
    out = {}
    for s in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == s and "error" not in r]
        agg = {"n": len(rs), "errors": sum(1 for r in rows if r["set"] == s and "error" in r)}
        for m in METRICS:
            v = [r[m] for r in rs if r.get(m) is not None]
            agg[m] = round(float(np.mean(v)), 3) if v else None
        out[s] = agg
    return out


SHORT = {"sec": "s/song", "tempo_acc1": "tempo1", "tempo_acc2": "tempo2", "beat_f": "beatF",
         "beat_amlt": "AMLt", "downbeat_f": "dbF", "meter_ok": "meter", "key_weighted": "keyW",
         "key_exact": "key=", "keyseg_acc": "keySeg", "chord_root": "root", "chord_majmin": "majmin",
         "chord_mirex": "mirex", "chord_sevenths": "7ths"}


def table(summary):
    cols = ["n"] + METRICS
    lines = ["| set | " + " | ".join(SHORT.get(c, c) for c in cols) + " |",
             "|---|" + "---|" * len(cols)]
    for s, a in summary.items():
        cells = []
        for c in cols:
            v = a.get(c)
            cells.append("-" if v is None else (str(v) if c == "n" else f"{v:.2f}" if c == "sec" else f"{v:.3f}"))
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def song_table(rows):
    cols = ["tempo_ref", "tempo_est", "beat_f", "downbeat_f", "meter_ref", "meter_est", "key_ref",
            "key_est", "chord_root", "chord_majmin", "sec"]
    lines = ["| set | song | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['set']} | {r['song']} | ERROR {r['error'][:80]} |")
            continue
        f = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
        lines.append(f"| {r['set']} | {r['song']} | " + " | ".join(f(r.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="guitarset,synth,testdata")
    ap.add_argument("--limit", type=int, default=None, help="max songs per set")
    ap.add_argument("--only", default=None, help="only songs whose folder name contains this")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "latest.json"))
    ap.add_argument("--per-song", action="store_true")
    a = ap.parse_args()
    jobs = discover([s.strip() for s in a.sets.split(",") if s.strip()], a.data, a.limit, a.only)
    if not jobs:
        sys.exit("no songs found")
    t = time.time()
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(a.jobs) as pool:
            rows = []
            for i, r in enumerate(pool.imap_unordered(run_one, jobs)):
                rows.append(r)
                print(f"\r{i + 1}/{len(jobs)} {r['set']}/{r['song']}" + (" ERROR" if "error" in r else ""),
                      end="", file=sys.stderr, flush=True)
            print(file=sys.stderr)
    else:
        rows = [run_one(j) for j in jobs]
    rows.sort(key=lambda r: (r["set"], r["song"]))
    summary = summarize(rows)
    for r in rows:
        if "error" in r:
            print(f"ERROR {r['set']}/{r['song']}: {r['error']}\n{r.get('trace', '')}", file=sys.stderr)
    if a.per_song:
        print(song_table(rows) + "\n")
    print(table(summary))
    print(f"\n{len(rows)} songs in {time.time() - t:.0f} s wall")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"summary": summary, "songs": rows, "sets": a.sets,
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1, default=float)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
