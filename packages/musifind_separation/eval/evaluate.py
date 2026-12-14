"""Measure isolation quality on the synthetic mixes from make_mixes.py.

For each scene: encode the mix to 320 kbps MP3 (the real upload path), run
analyze_presence and isolate() for guitar, piano and drums, then compare each
stem with the ground truth:

  SDR (dB)        10 log10(|ref|^2 / |ref - est|^2). Higher is better.
  mix SDR (dB)    same with the untouched mix as the estimate (baseline).
  leakage (dB)    least-squares fit est ~ sum_j a_j * ref_j; energy of each
                  other source's term relative to the target's term. More
                  negative is better; above about -15 dB is audible.
  absent stem     when the instrument is not in the mix: stem energy vs mix
                  (should be very low) and the status the pipeline reports.

usage: python -m musifind_separation.eval.evaluate MIXES_DIR CACHE_DIR [--quality high]
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from musifind_separation import analyze_presence, isolate

INSTR = ("guitar", "piano", "drums")


def db(v):
    return float(10 * np.log10(max(v, 1e-12)))


def align(est, ref):
    """MP3 round trip can shift by a few samples; find the lag by cross-correlation."""
    a, b = est.mean(0)[: 44100 * 10], ref.mean(0)[: 44100 * 10]
    best, lag = -1, 0
    for l in range(-2048, 2049, 1):
        x = a[max(0, l): len(a) + min(0, l)]
        y = b[max(0, -l): len(b) + min(0, -l)]
        n = min(len(x), len(y))
        c = float(x[:n] @ y[:n])
        if c > best:
            best, lag = c, l
    return lag


def shift(x, lag, n):
    out = np.zeros((2, n), np.float32)
    if lag >= 0:
        seg = x[:, lag: lag + n]
    else:
        seg = np.concatenate([np.zeros((2, -lag), np.float32), x[:, : n + lag]], 1)
    out[:, : seg.shape[1]] = seg
    return out


def main(mixes, cache, quality="standard"):
    rows = []
    for scene in sorted(Path(mixes).iterdir()):
        if not (scene / "mix.wav").exists():
            continue
        refs = {p.stem: sf.read(p, dtype="float32", always_2d=True)[0].T for p in scene.glob("*.wav") if p.stem != "mix"}
        mix = sf.read(scene / "mix.wav", dtype="float32", always_2d=True)[0].T
        mp3 = scene / "mix.mp3"
        if not mp3.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(scene / "mix.wav"), "-b:a", "320k", str(mp3)], check=True)
        t = time.time()
        pres = analyze_presence(mp3, cache)
        pres_t = time.time() - t
        for inst in INSTR:
            r = isolate(mp3, inst, cache, quality)
            est = sf.read(r.stem_wav, dtype="float32", always_2d=True)[0].T
            n = mix.shape[1]
            row = {"scene": scene.name, "instrument": inst, "present": inst in refs,
                   "presence_p": pres["instruments"][inst]["probability"],
                   "presence_conf": pres["instruments"][inst]["confidence"],
                   "status": r.status, "confidence": r.confidence, "warnings": r.warnings,
                   "sep_time_s": r.elapsed_s, "presence_time_s": round(pres_t, 1),
                   "audio_s": round(n / 44100, 1)}
            lag = align(est, mix) if inst in refs else 0
            est = shift(est, lag, n)
            if inst in refs:
                ref = refs[inst][:, :n]
                row["sdr_db"] = round(db(np.sum(ref ** 2) / np.sum((ref - est) ** 2)), 2)
                row["mix_sdr_db"] = round(db(np.sum(ref ** 2) / np.sum((ref - mix[:, :n]) ** 2)), 2)
                names = list(refs)
                A_ = np.stack([refs[k][:, :n].ravel() for k in names], 1)
                coef, *_ = np.linalg.lstsq(A_, est.ravel(), rcond=None)
                e = {k: coef[i] ** 2 * float(np.sum(refs[k][:, :n] ** 2)) for i, k in enumerate(names)}
                row["leakage_db"] = {k: round(db(e[k] / e[inst]), 1) for k in names if k != inst}
            else:
                row["absent_stem_vs_mix_db"] = round(db(np.sum(est ** 2) / np.sum(mix ** 2)), 1)
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


if __name__ == "__main__":
    q = "high" if "--quality" in sys.argv and sys.argv[sys.argv.index("--quality") + 1] == "high" else "standard"
    rows = main(sys.argv[1], sys.argv[2], q)
    Path(sys.argv[2], f"eval_{q}.json").write_text(json.dumps(rows, indent=2))
