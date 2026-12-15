"""Score-level drum evaluation: is the *written* drum part right?

Hit-time F1 (the old metric) says whether a hit was heard. A drummer reading the sheet
cares whether each hit is written on the right 16th of the right beat of the bar. So for
every clip we run the real transcribe() (with ADTOF's raw hits read from a cache so a run
takes seconds) and compare the written positions with the truth:

  score_f1     hit counts only if the same drum class sits on the same 16th as the truth,
               after the best whole-BAR shift (bar 1 may legitimately start a bar later,
               e.g. after a pickup). A beat shift (backbeat written on 1 and 3) is an error.
  beat_f1      same, but any whole-BEAT shift allowed: isolates quantization from downbeat.
  onset_f1     hit times vs truth times (50 ms), drum class must match: detection only.
  meter_ok     time signature matches; tempo_ratio = estimated / true tempo;
  downbeat_ok  best shift is a whole number of bars.

Truth positions are the drummer's hits on the GMD click grid, rounded to the nearest 16th
after removing the clip's constant latency (best offset within +-1/8 beat). Clips whose
hits do not sit on a 16th grid even then (shuffles, very loose takes: mean distance >0.2
of a 16th) are reported but left out of the averages because their "true score" is unclear.

Usage: python score_eval.py OUT_JSON [--sets gmd,synth] [--only NAME]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from musifind_transcribe import core, drums as drums_mod  # noqa: E402
from musifind_transcribe.events import DrumEvent  # noqa: E402

GMD_DIR = Path("/mnt/project-files/musifind/eval/drums_gmd")
SYNTH_DIR = Path("/mnt/project-files/musifind/testdata")
# swung-8ths variants of straight GMD clips (make_swing.py); truth = straight positions
SWING_DIR = Path(os.environ.get("MUSIFIND_SWING_DIR", "/mnt/project-files/musifind/eval/drums_gmd_swing"))
CLS5 = {"hihat_closed": "hihat", "hihat_open": "hihat", "hihat": "hihat", "crash": "cymbal",
        "ride": "cymbal", "cymbal": "cymbal", "tom_high": "tom", "tom_mid": "tom", "tom_floor": "tom",
        "tom": "tom", "kick": "kick", "snare": "snare", "unknown": "unknown"}

_CACHE = {}


def _cached_adtof(stem_wav, mode="standard", thresholds=None):
    data = _CACHE[str(stem_wav)]
    ev = [DrumEvent(onset=e["onset"], component=e["component"], velocity=e["velocity"],
                    confidence=e["confidence"], source=str(stem_wav)) for e in data["events"]]
    return ev, dict(data["meta"])


def load_clips(sets):
    clips = []
    for set_name, set_dir in (("gmd", GMD_DIR), ("swing", SWING_DIR)):
        if set_name not in sets:
            continue
        for d in sorted(set_dir.glob("*/truth.json")):
            t = json.load(open(d))
            clips.append({"name": t["name"], "set": set_name, "dir": d.parent, "stem": d.parent / "drums.wav",
                          "mix": None, "bpm": t["bpm"], "bpb": t["beats_per_bar"], "t0": 0.0,
                          "hits": [(h["time"], h["beat"], h["cls5"]) for h in t["hits"]], "style": t["style"]})
    if "synth" in sets:
        for d in sorted(SYNTH_DIR.glob("*/truth.json")):
            t = json.load(open(d))
            spb = 60.0 / t["bpm"]
            t0 = t.get("first_downbeat_s", 0.0)
            hits = [(h["time"], (h["time"] - t0) / spb, CLS5[h["component"]]) for h in t["instruments"]["drums"]]
            clips.append({"name": t["name"], "set": "synth", "dir": d.parent, "stem": d.parent / "drums.wav",
                          "mix": d.parent / "mix.wav", "bpm": t["bpm"], "bpb": t["beats_per_bar"], "t0": t0,
                          "hits": hits, "style": "synthetic"})
    return clips


def truth_positions(clip):
    b = np.array([h[1] for h in clip["hits"]])
    offs = np.linspace(-0.125, 0.125, 51)
    res = [np.abs((b + o) * 4 - np.round((b + o) * 4)).mean() for o in offs]
    o = offs[int(np.argmin(res))]
    pos = np.round((b + o) * 4).astype(int)
    return [(int(p), h[2]) for p, h in zip(pos, clip["hits"])], float(min(res))


def _f1(match, n_est, n_ref):
    p = match / n_est if n_est else 0.0
    r = match / n_ref if n_ref else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def _count(est, ref):
    from collections import Counter
    ce, cr = Counter(est), Counter(ref)
    return sum(min(v, cr[k]) for k, v in ce.items())


def score_clip(clip, result):
    ref, looseness = truth_positions(clip)
    ref = list(set(ref))                     # duplicate hits on one 16th are one written note
    est = list({(int(e["start_q"]), CLS5.get(e["component"], e["component"])) for e in result["drum_events"]})
    ts = result.get("time_signature", "4/4")
    bpb_est = int(ts.split("/")[0])
    # positions are in 16ths: candidate shifts in beats (4 sixteenths) over a wide range
    best = (-1, 0)
    for sh_beats in range(-40, 41):
        sh = sh_beats * 4
        m = _count([(p + sh, c) for p, c in est], ref)
        if m > best[0]:
            best = (m, sh_beats)
    beat_m, beat_shift = best
    bar_best = (-1, 0)
    for k in range(-12, 13):
        sh = k * clip["bpb"] * 4
        m = _count([(p + sh, c) for p, c in est], ref)
        if m > bar_best[0]:
            bar_best = (m, k)
    # onset F1, class must match
    import mir_eval
    on = []
    for cls in set(c for _, _, c in clip["hits"]) | set(CLS5.get(e["component"]) for e in result["drum_events"]):
        r = np.array(sorted(h[0] for h in clip["hits"] if h[2] == cls))
        e = np.array(sorted(x["time"] for x in result["drum_events"] if CLS5.get(x["component"]) == cls))
        m = len(mir_eval.util.match_events(r, e, 0.05)) if len(r) and len(e) else 0
        on.append((m, len(e), len(r)))
    om, oe, orf = (sum(x[i] for x in on) for i in range(3))
    tempo_ratio = result["tempo_bpm"] / clip["bpm"]
    return {"name": clip["name"], "set": clip["set"], "style": clip["style"],
            "truth_looseness": round(looseness, 3), "excluded": bool(looseness > 0.2),
            "score_f1": round(_f1(bar_best[0], len(est), len(ref)), 4),
            "beat_f1": round(_f1(beat_m, len(est), len(ref)), 4),
            "onset_f1": round(_f1(om, oe, orf), 4),
            "meter_ok": bpb_est == clip["bpb"], "time_signature": ts,
            "tempo_ratio": round(tempo_ratio, 3), "tempo_ok": bool(abs(tempo_ratio - 1) < 0.04),
            "downbeat_ok": bool(beat_shift % clip["bpb"] == 0) if bpb_est == clip["bpb"] else False,
            "n_est": len(est), "n_ref": len(ref),
            "drum_meter_margin": (result.get("drum_meter") or {}).get("margin_per_hit")}


def run(sets, only=None, quiet=True):
    drums_mod.adtof_available = lambda: True
    drums_mod.adtof_drums = _cached_adtof
    rows = []
    for clip in load_clips(sets):
        if only and only not in clip["name"]:
            continue
        cache = clip["dir"] / "adtof_events.json"
        if not cache.exists():
            continue
        _CACHE[str(clip["stem"])] = json.load(open(cache))
        if clip["mix"]:
            _CACHE[str(clip["mix"])] = {"events": [], "meta": {}}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
            try:
                res = core.transcribe("drums", {"stem_wav": str(clip["stem"])},
                                      mix_wav=str(clip["mix"]) if clip["mix"] else None)
            except core.TranscriptionError as ex:
                rows.append({"name": clip["name"], "set": clip["set"], "error": ex.user_message})
                continue
        rows.append(score_clip(clip, res))
    return rows


def summarize(rows):
    out = {}
    for s in ("gmd", "swing", "synth"):
        r = [x for x in rows if x.get("set") == s and "error" not in x and not x.get("excluded")]
        if not r:
            continue
        out[s] = {"clips": len(r),
                  **{k: round(float(np.mean([x[k] for x in r])), 4) for k in ("score_f1", "beat_f1", "onset_f1")},
                  **{k: round(float(np.mean([x[k] for x in r])), 3) for k in ("meter_ok", "tempo_ok", "downbeat_ok")},
                  "errors": sum(1 for x in rows if x.get("set") == s and "error" in x)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sets", default="gmd,synth")
    ap.add_argument("--only")
    a = ap.parse_args()
    rows = run(a.sets.split(","), a.only)
    summ = summarize(rows)
    json.dump({"summary": summ, "clips": rows}, open(a.out, "w"), indent=1)
    for r in rows:
        if "error" in r:
            print(r["name"][:44], "ERROR", r["error"])
        else:
            print(f"{r['name'][:44]:44s} score={r['score_f1']:.3f} beat={r['beat_f1']:.3f} onset={r['onset_f1']:.3f} "
                  f"ts={r['time_signature']} tempo×{r['tempo_ratio']} db={'ok' if r['downbeat_ok'] else 'NO'}"
                  f"{' (excluded)' if r['excluded'] else ''}")
    print(json.dumps(summ, indent=1))
