"""Measure separation and transcription quality against the reference test set.

For every song and instrument it runs the real pipeline (through app.pipeline, exactly as
the job worker does) and reports:

  separation   SDR of the isolated stem vs the true stem, and the share of the stem's
               energy that is explained by *other* instruments (leakage)
  notes        onset-only and onset+offset note P/R/F1 (mir_eval, 50 ms onset tolerance)
               on the full mix (end to end) and on the true solo stem (transcriber only)
  contamination  notes in the output that match another instrument's truth but not the
               selected instrument's truth ("foreign notes")
  drums        per-component and overall hit P/R/F1 (50 ms tolerance)
  timing       wall-clock seconds per stage

Usage: python eval/run_eval.py TESTSET_DIR OUT_JSON [song ...]
Set MUSIFIND_EVAL_QUALITY=high|fast to evaluate another separation quality (default standard).
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import mir_eval
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import pipeline  # noqa: E402

TOL = 0.05
QUALITY = __import__("os").environ.get("MUSIFIND_EVAL_QUALITY", "standard")


def load_mono(p):
    y, sr = sf.read(p, always_2d=True, dtype="float32")
    return y.mean(axis=1), sr


def separation_metrics(est_path: Path, song: Path, inst: str) -> dict:
    est, _ = load_mono(est_path)
    refs = {}
    for name in ("guitar", "piano", "drums", "bass"):
        r, _ = load_mono(song / f"{name}.wav")
        refs[name] = r
    n = min(len(est), *(len(r) for r in refs.values()))
    est = est[:n]
    R = np.stack([refs[k][:n] for k in refs], axis=1)
    target = refs[inst][:n]
    sdr = 10 * np.log10(np.sum(target ** 2) / max(np.sum((target - est) ** 2), 1e-12))
    # Least-squares projection of the estimate onto all true stems: how much of the
    # estimate's energy is explained by each instrument.
    coef, *_ = np.linalg.lstsq(R, est, rcond=None)
    parts = {k: float(np.sum((coef[i] * R[:, i]) ** 2)) for i, k in enumerate(refs)}
    total = sum(parts.values()) or 1e-12
    resid = float(np.sum((est - R @ coef) ** 2))
    return {
        "sdr_db": round(float(sdr), 2),
        "energy_share": {k: round(v / total, 4) for k, v in parts.items()},
        "leakage_share": round(sum(v for k, v in parts.items() if k != inst) / total, 4),
        "unexplained_residual_ratio": round(resid / max(float(np.sum(est ** 2)), 1e-12), 4),
    }


def note_arrays(notes):
    if not notes:
        return np.zeros((0, 2)), np.zeros(0)
    iv = np.array([[n["start"], max(n["end"], n["start"] + 0.01)] for n in notes])
    p = np.array([mir_eval.util.midi_to_hz(n["pitch"]) for n in notes])
    return iv, p


def note_metrics(est_notes, ref_notes):
    ri, rp = note_arrays(ref_notes)
    ei, ep = note_arrays(est_notes)
    if len(ei) == 0:
        return {"onset": {"p": 0, "r": 0, "f1": 0}, "onset_offset": {"p": 0, "r": 0, "f1": 0}, "n_est": 0, "n_ref": len(ref_notes)}
    p1, r1, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=TOL, offset_ratio=None)
    p2, r2, f2, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=TOL, offset_ratio=0.2)
    return {
        "onset": {"p": round(p1, 3), "r": round(r1, 3), "f1": round(f1, 3)},
        "onset_offset": {"p": round(p2, 3), "r": round(r2, 3), "f1": round(f2, 3)},
        "n_est": len(est_notes), "n_ref": len(ref_notes),
    }


def foreign_notes(est_notes, truth, inst):
    """Output notes that match another instrument's note (same pitch, onset within 50 ms)
    but no note of the selected instrument."""
    def matches(n, refs):
        return any(r["pitch"] == n["pitch"] and abs(r["start"] - n["start"]) <= TOL for r in refs)
    own = truth["instruments"][inst]
    others = {k: v for k, v in truth["instruments"].items() if k not in (inst, "drums")}
    counts = {k: 0 for k in others}
    for n in est_notes:
        if matches(n, own):
            continue
        for k, refs in others.items():
            if matches(n, refs):
                counts[k] += 1
                break
    return {"foreign_by_source": counts, "foreign_total": sum(counts.values()), "n_est": len(est_notes)}


DRUM_GROUPS = {  # compare at the granularity the transcriber claims, and at a coarse level
    "kick": {"kick"}, "snare": {"snare"}, "hihat": {"hihat_closed", "hihat_open"},
    "cymbal": {"crash", "ride"}, "tom": {"tom_high", "tom_mid", "tom_floor"},
}


def drum_metrics(est, ref):
    def group(c):
        for g, members in DRUM_GROUPS.items():
            if c in members or c == g:
                return g
        return "other"
    out = {}
    all_ref = np.array(sorted(e["time"] for e in ref))
    all_est = np.array(sorted(e["time"] for e in est))
    f, p, r = mir_eval.onset.f_measure(all_ref, all_est, window=TOL) if len(all_est) and len(all_ref) else (0, 0, 0)
    out["any_hit"] = {"p": round(p, 3), "r": round(r, 3), "f1": round(f, 3), "n_est": len(all_est), "n_ref": len(all_ref)}
    for g in DRUM_GROUPS:
        rt = np.array(sorted(e["time"] for e in ref if group(e["component"]) == g))
        et = np.array(sorted(e["time"] for e in est if group(e["component"]) == g))
        if len(rt) == 0 and len(et) == 0:
            continue
        f, p, r = mir_eval.onset.f_measure(rt, et, window=TOL) if len(rt) and len(et) else (0.0, 0.0, 0.0)
        out[g] = {"p": round(p, 3), "r": round(r, 3), "f1": round(f, 3), "n_est": len(et), "n_ref": len(rt)}
    return out


def run(testset: Path, out_json: Path, songs: list[str]):
    report = {"tolerance_s": TOL, "quality": QUALITY, "songs": {}}
    for song in sorted(testset.iterdir()):
        if not (song / "truth.json").exists() or (songs and song.name not in songs):
            continue
        truth = json.loads((song / "truth.json").read_text())
        cache = Path(tempfile.mkdtemp(prefix=f"eval-{song.name}-"))
        mix = cache / "mix.wav"
        # Same preprocessing as an upload: decode the MP3 the user would upload.
        from app import audio
        audio.decode_to_wav(song / "mix.mp3", mix)
        sr = {"duration_s": truth["duration_s"]}
        t = time.time()
        try:
            sr["presence"] = pipeline.analyze_presence(mix, cache / "sep")
        except pipeline.PipelineError as e:
            sr["presence"] = {"error": e.user_message}
        sr["presence_s"] = round(time.time() - t, 2)
        for inst in ("guitar", "piano", "drums"):
            r: dict = {}
            prog = lambda f, m="": None
            try:
                t = time.time()
                iso = pipeline.isolate(mix, inst, cache / "sep", QUALITY, prog)
                r["separation_s"] = round(time.time() - t, 2)
                r["isolation"] = pipeline.isolation_summary(iso)
                stem = pipeline.stem_path(iso)
                if stem:
                    r["separation"] = separation_metrics(stem, song, inst)
                t = time.time()
                res = pipeline.transcribe(inst, iso, mix, "standard", prog)
                r["transcription_s"] = round(time.time() - t, 2)
                r["removed"] = res.get("removed")
                if inst == "drums":
                    r["drums_end_to_end"] = drum_metrics(res.get("drum_events") or [], truth["instruments"]["drums"])
                else:
                    r["notes_end_to_end"] = note_metrics(res.get("notes") or [], truth["instruments"][inst])
                    r["contamination"] = foreign_notes(res.get("notes") or [], truth, inst)
                r["tempo_est"] = res.get("tempo_bpm")
                r["time_signature_est"] = res.get("time_signature")
                r["key_est"] = res.get("key")
            except pipeline.PipelineError as e:
                r["error"] = e.user_message
            # Transcriber alone, on the true isolated stem (upper bound without separation error).
            try:
                solo = {"instrument": inst, "stem_wav": str(song / f"{inst}.wav"), "confidence": 1.0, "reliable": True,
                        "warnings": [], "model": "ground-truth stem (eval only)"}
                t = time.time()
                res = pipeline.transcribe(inst, solo, mix, "standard", lambda f, m="": None)
                r["solo_transcription_s"] = round(time.time() - t, 2)
                if inst == "drums":
                    r["drums_on_true_stem"] = drum_metrics(res.get("drum_events") or [], truth["instruments"]["drums"])
                else:
                    r["notes_on_true_stem"] = note_metrics(res.get("notes") or [], truth["instruments"][inst])
            except pipeline.PipelineError as e:
                r["solo_error"] = e.user_message
            sr[inst] = r
            print(song.name, inst, json.dumps({k: v for k, v in r.items() if k not in ("isolation",)})[:600], flush=True)
        report["songs"][song.name] = sr
    out_json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
