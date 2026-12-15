"""Measure separation speed on this machine's GPU (or CPU), and check that faster
settings do not cost accuracy.

    python -m musifind_separation.benchmark --check
        Print the device, precision and GPU that separation will use. Exits with
        status 1 if an NVIDIA GPU is present but PyTorch cannot use it.

    python -m musifind_separation.benchmark SONG [SONG ...] [--seconds 60] [--out results.json]
        For each song, run BS-RoFormer SW (the default model) once per precision
        setting (fp32, autocast, fp16 on a GPU) and Demucs htdemucs_6s, and report:
          * time and real-time factor (seconds of compute per second of audio; lower is faster),
          * agreement with the fp32 output for each stem, in dB (SDR of the stem against the
            fp32 stem). Above ~40 dB the difference is far below audibility and below what
            transcription can notice; below ~25 dB, keep fp32,
          * if the song is a folder holding mix.wav plus guitar.wav / piano.wav / drums.wav
            (the synthetic test set from backend/eval/make_testset.py), the true SDR of each
            stem against the known part, for every setting.

Each setting is timed after one warm-up pass (model loading and CUDA kernel selection are
excluded, as they happen once per server start). Peak GPU memory is reported too.
Options: --precisions fp32,autocast,fp16  --compile (also try torch.compile)  --no-demucs
  --compare-cpu  also time BS-RoFormer SW on the CPU (useful with DirectML, to see whether the
                 GPU actually helps and gives the same result)
  --batches 1,2,4,8  GPU: time several chunks per forward pass (MUSIFIND_BATCH); prints the fastest
  --workers 1,2,4    CPU: time several chunks in parallel threads (MUSIFIND_SEP_WORKERS); on a 4-core
                 CPU 1 is fastest, a PC with many cores may gain from 2 or more
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from . import audio as A
from . import device as D

INSTR = ("guitar", "piano", "drums")


def _sdr(ref: np.ndarray, est: np.ndarray) -> float | None:
    n = min(ref.shape[-1], est.shape[-1])
    r, e = ref[..., :n].astype(np.float64), est[..., :n].astype(np.float64)
    num, den = float(np.sum(r ** 2)), float(np.sum((r - e) ** 2))
    if num < 1e-9:
        return None  # part is silent in this excerpt
    return round(float(10 * np.log10(num / max(den, 1e-20))), 2)


def _sync():
    import torch
    if D.device() == "cuda":
        torch.cuda.synchronize()
    # DirectML: separate() copies results back to the CPU, which waits for the GPU anyway.
    elif D.device() == "mps":
        torch.mps.synchronize()


def _peak_reset():
    import torch
    if D.device() == "cuda":
        torch.cuda.reset_peak_memory_stats()


def _peak_gb():
    import torch
    if D.device() == "cuda":
        return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return None


def _load_song(path: Path, seconds: float | None):
    refs = {}
    if path.is_dir():
        mix_path = path / "mix.wav"
        if not mix_path.exists():
            mix_path = path / "mix.mp3"
        x = A.decode(mix_path)
        import soundfile as sf
        for inst in INSTR:
            f = path / f"{inst}.wav"
            if f.exists():
                r, sr = sf.read(str(f), dtype="float32", always_2d=True)
                if sr == A.TARGET_SR:
                    refs[inst] = r.T if r.shape[1] == 2 else np.repeat(r.T, 2, 0)
    else:
        x = A.decode(path)
    if seconds:
        n = int(seconds * A.TARGET_SR)
        x = x[:, :n]
        refs = {k: v[:, :n] for k, v in refs.items()}
    return x, refs


def _time(fn, x):
    fn(x)  # warm-up: loads weights, selects kernels, compiles if enabled
    _sync()
    _peak_reset()
    t = time.perf_counter()
    out = fn(x)
    _sync()
    return out, time.perf_counter() - t


def _sweep(row, x, dur, baseline, refs, var: str, values: list[int], label: str):
    """Time BS-RoFormer SW for each value of MUSIFIND_BATCH or MUSIFIND_SEP_WORKERS."""
    from . import roformer
    old = os.environ.get(var)
    best = None
    try:
        for v in values:
            os.environ[var] = str(v)
            roformer._batch.clear()
            try:
                stems, t = _time(lambda a: roformer.separate(a, A.TARGET_SR), x)
            except Exception as e:  # noqa: BLE001
                print(f"  roformer {label}={v:<3d}  FAILED: {e!r}", flush=True)
                row["runs"].append({"model": "roformer_sw", label: v, "error": repr(e)})
                continue
            r = {"model": "roformer_sw", label: v, "resolved": roformer.describe(), "time_s": round(t, 2),
                 "rtf": round(t / dur, 3), "peak_gpu_gb": _peak_gb()}
            if baseline is not None:
                r["agreement_with_baseline_db"] = {k: _sdr(baseline[k], stems[k]) for k in INSTR}
            if refs:
                r["sdr_vs_truth_db"] = {k: _sdr(refs[k], stems[k]) for k in refs}
            row["runs"].append(r)
            print(f"  roformer {label}={v:<3d}  {t:7.1f} s  ({t / dur:.3f}x real time)"
                  + (f"  agreement dB {r['agreement_with_baseline_db']}" if baseline is not None else ""), flush=True)
            if best is None or t < best[1]:
                best = (v, t)
    finally:
        if old is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = old
        roformer._batch.clear()
    if best:
        print(f"  fastest: {var}={best[0]}", flush=True)
        row.setdefault("fastest", {})[var] = best[0]


def run(songs: list[Path], seconds: float | None, precisions: list[str], compile_: bool, demucs: bool,
        compare_cpu: bool = False, batches: list[int] | None = None, workers: list[int] | None = None) -> dict:
    from . import roformer
    from .separate import get_model, run_demucs

    env = D.describe()
    configs = [(p, False) for p in precisions] + ([(precisions[-1], True)] if compile_ else [])
    report = {"machine": {**env, "platform": platform.platform(), "python": platform.python_version()},
              "seconds_limit": seconds, "songs": []}
    for song in songs:
        x, refs = _load_song(song, seconds)
        dur = x.shape[1] / A.TARGET_SR
        row = {"song": str(song), "audio_s": round(dur, 2), "runs": []}
        print(f"\n{song}  ({dur:.1f} s of audio)", flush=True)
        baseline = None
        for prec, comp in configs:
            os.environ["MUSIFIND_PRECISION"] = prec
            os.environ["MUSIFIND_TORCH_COMPILE"] = "1" if comp else "0"
            roformer.reset()
            try:
                stems, t = _time(lambda a: roformer.separate(a, A.TARGET_SR), x)
            except Exception as e:  # noqa: BLE001 - report and continue with the next setting
                print(f"  roformer {prec:9s} compile={comp!s:5s}  FAILED: {e!r}")
                row["runs"].append({"model": "roformer_sw", "precision": prec, "compile": comp, "error": repr(e)})
                continue
            resolved = roformer.describe()
            r = {"model": "roformer_sw", "precision": prec, "resolved": resolved, "compile": comp,
                 "time_s": round(t, 2), "rtf": round(t / dur, 3), "peak_gpu_gb": _peak_gb()}
            if baseline is None and prec == "fp32" and not comp:
                baseline = stems
            if baseline is not None and stems is not baseline:
                r["agreement_with_fp32_db"] = {k: _sdr(baseline[k], stems[k]) for k in INSTR}
            if refs:
                r["sdr_vs_truth_db"] = {k: _sdr(refs[k], stems[k]) for k in refs}
            row["runs"].append(r)
            msg = f"  roformer {prec:9s} compile={comp!s:5s}  {t:7.1f} s  ({t / dur:.3f}x real time)"
            if "agreement_with_fp32_db" in r:
                msg += f"  agreement vs fp32 dB {r['agreement_with_fp32_db']}"
            if refs:
                msg += f"  SDR {r['sdr_vs_truth_db']}"
            print(msg, flush=True)
        if batches:
            os.environ["MUSIFIND_PRECISION"] = precisions[-1]
            os.environ["MUSIFIND_TORCH_COMPILE"] = "0"
            roformer.reset()
            _sweep(row, x, dur, baseline, refs, "MUSIFIND_BATCH", batches, "batch")
        if workers:
            os.environ["MUSIFIND_PRECISION"] = "fp32"
            if D.device() != "cpu":
                D.force_cpu()
            roformer.reset()
            _sweep(row, x, dur, baseline, refs, "MUSIFIND_SEP_WORKERS", workers, "cpu_workers")
            D._forced_cpu = False
            D.device.cache_clear()
        if compare_cpu and D.device() != "cpu":
            D.force_cpu()
            os.environ["MUSIFIND_PRECISION"] = "fp32"
            roformer.reset()
            stems, t = _time(lambda a: roformer.separate(a, A.TARGET_SR), x)
            r = {"model": "roformer_sw", "precision": "fp32", "device": "cpu", "time_s": round(t, 2),
                 "rtf": round(t / dur, 3)}
            if baseline is not None:
                r["agreement_with_gpu_fp32_db"] = {k: _sdr(baseline[k], stems[k]) for k in INSTR}
            if refs:
                r["sdr_vs_truth_db"] = {k: _sdr(refs[k], stems[k]) for k in refs}
            row["runs"].append(r)
            print(f"  roformer on CPU fp32      {t:7.1f} s  ({t / dur:.3f}x real time)"
                  + (f"  agreement vs GPU dB {r['agreement_with_gpu_fp32_db']}" if baseline is not None else ""), flush=True)
            D._forced_cpu = False
            D.device.cache_clear()
        roformer.reset()
        if demucs:
            model = get_model("htdemucs_6s")
            stems, t = _time(lambda a: run_demucs(a, model), x)
            r = {"model": "htdemucs_6s", "precision": "fp32", "time_s": round(t, 2), "rtf": round(t / dur, 3),
                 "peak_gpu_gb": _peak_gb()}
            if refs:
                r["sdr_vs_truth_db"] = {k: _sdr(refs[k], stems[k]) for k in refs}
            row["runs"].append(r)
            print(f"  htdemucs_6s fp32          {t:7.1f} s  ({t / dur:.3f}x real time)"
                  + (f"  SDR {r['sdr_vs_truth_db']}" if refs else ""), flush=True)
            D.empty_cache()
        report["songs"].append(row)
    return report


def check() -> int:
    info = D.describe()
    for k, v in info.items():
        print(f"{k:24s} {v}")
    if info.get("warning"):
        print("\nPROBLEM: " + info["warning"])
        return 1
    if info["device"] == "cpu":
        print("\nNo GPU found: separation will run on the CPU (about 4-5x slower than real time).")
    else:
        where = info.get("gpu_backend") or info["device"].upper()
        print(f"\nOK: separation will run on {where}"
              + (f" ({info.get('gpu')})" if info.get("gpu") else "") + f" with {info['precision']} precision.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m musifind_separation.benchmark",
                                 description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="*", type=Path, help="audio files, or test-set folders with mix.wav + stems")
    ap.add_argument("--check", action="store_true", help="only report the device that will be used")
    ap.add_argument("--seconds", type=float, default=60.0, help="use only the first N seconds (0 = whole song)")
    ap.add_argument("--precisions", default=None, help="comma list of fp32,autocast,fp16 (default: all on GPU, fp32 on CPU)")
    ap.add_argument("--compile", action="store_true", help="also time torch.compile (Linux; slow first run)")
    ap.add_argument("--no-demucs", action="store_true")
    ap.add_argument("--compare-cpu", action="store_true", help="also time BS-RoFormer SW on the CPU")
    ap.add_argument("--batches", default=None,
                    help="GPU: also time these chunk batch sizes, e.g. 1,2,4,8 (MUSIFIND_BATCH)")
    ap.add_argument("--workers", default=None,
                    help="CPU: also time this many chunks in parallel, e.g. 1,2,4 (MUSIFIND_SEP_WORKERS)")
    ap.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    a = ap.parse_args(argv)
    if a.check:
        return check()
    if not a.songs:
        ap.error("give at least one song, or --check")
    if a.precisions:
        precs = [p.strip() for p in a.precisions.split(",") if p.strip()]
    else:
        precs = ["fp32"] if D.device() in ("cpu", "directml") else ["fp32", "autocast", "fp16"]
    if "fp32" in precs:  # the reference must run first
        precs.remove("fp32")
        precs.insert(0, "fp32")
    ints = lambda v: [int(t) for t in v.split(",") if t.strip()] if v else None  # noqa: E731
    rep = run(a.songs, a.seconds or None, precs, a.compile, not a.no_demucs, a.compare_cpu,
              ints(a.batches), ints(a.workers))
    text = json.dumps(rep, indent=2)
    if a.out:
        a.out.write_text(text)
        print(f"\nWrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
