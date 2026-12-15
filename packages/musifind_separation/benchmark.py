"""Measure separation speed on this machine's GPU (or CPU), and check that faster
settings do not cost accuracy.

    python -m musifind_separation.benchmark --check
        Print the device, backend, precision and GPU that separation will use, and the
        ONNX Runtime providers. Exits with status 1 if an NVIDIA GPU is present but PyTorch
        cannot use it.

    python -m musifind_separation.benchmark SONG [SONG ...] [--compare-cpu] [--out results.json]
        Times BS-RoFormer SW (the default model) on each song with every setting that applies
        to this machine, and prints a one-line summary such as
            "3:05 song: separation 21 s on AMD Radeon RX 6600 XT (DirectML fp16), 8.8x faster
             than real time; the CPU would take 7.4 min"

        Settings tried:
          DirectML GPU (onnxruntime-directml):  ONNX fp16 (app default, incl. the one-time fp16
                                                self-check), ONNX fp32
          CUDA / ROCm / Apple MPS:              PyTorch fp32, autocast, fp16 (--precisions)
          CPU (always on a CPU-only machine,    ONNX fp32 (app default), PyTorch fp32
               else with --compare-cpu)

        For each run: time, speed versus real time, and agreement with the fp32 CPU result
        (or the GPU fp32 result without --compare-cpu) per stem, in dB (SDR of the stem
        against the reference stem). Above ~40 dB the difference is far below audibility and
        below what transcription can notice; below ~25 dB, keep fp32. If the song is a folder
        holding mix.wav plus guitar.wav / piano.wav / drums.wav (the synthetic test set from
        backend/eval/make_testset.py), the true SDR of each stem is reported too.

        By default the whole song is used when it is at most 5 minutes long, otherwise its
        first 2 minutes; --full always uses the whole song, --seconds N the first N seconds.
        Every run uses the same chunk overlap (the app's setting for the best device found:
        2 on a GPU, 1 on the CPU; override with --overlap), so the results are comparable.
        Model loading, the one-time ONNX export and kernel selection happen in an untimed
        warm-up on the first 10 s, as they happen once per server start in the app.

Options: --precisions fp32,autocast,fp16 (CUDA/MPS)  --compile (also try torch.compile)
  --demucs (also time htdemucs_6s)  --compare-cpu  --full  --seconds N  --overlap N  --out FILE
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
    fn(x[:, : 10 * A.TARGET_SR])  # warm-up: loads weights, exports ONNX once, selects kernels
    _sync()
    _peak_reset()
    t = time.perf_counter()
    out = fn(x)
    _sync()
    return out, time.perf_counter() - t


ENV_KEYS = ("MUSIFIND_DEVICE", "MUSIFIND_SEPARATION_BACKEND", "MUSIFIND_PRECISION",
            "MUSIFIND_ONNX_PRECISION", "MUSIFIND_TORCH_COMPILE")


def _configs(best: str, precisions: list[str] | None, compile_: bool, compare_cpu: bool) -> list[dict]:
    """Settings to time on this machine, each {label, env, gpu}."""
    cfgs = []
    if best == "directml":
        for p in precisions or ["auto", "fp32"]:
            if p not in ("auto", "fp16", "fp32"):
                continue
            cfgs.append({"label": f"DirectML ONNX {'fp16, app default' if p == 'auto' else p}", "gpu": True,
                         "env": {"MUSIFIND_DEVICE": "directml", "MUSIFIND_ONNX_PRECISION": p}})
    elif best in ("cuda", "mps"):
        for p in precisions or ["fp32", "autocast", "fp16"]:
            cfgs.append({"label": f"{best.upper()} PyTorch {p}", "gpu": True,
                         "env": {"MUSIFIND_DEVICE": best, "MUSIFIND_PRECISION": p}})
        if compile_:
            p = (precisions or ["autocast"])[-1]
            cfgs.append({"label": f"{best.upper()} PyTorch {p} + torch.compile", "gpu": True,
                         "env": {"MUSIFIND_DEVICE": best, "MUSIFIND_PRECISION": p, "MUSIFIND_TORCH_COMPILE": "1"}})
    if best == "cpu" or compare_cpu:
        cfgs.append({"label": "CPU ONNX fp32" + (", app default" if best == "cpu" else ""), "gpu": False,
                     "env": {"MUSIFIND_DEVICE": "cpu", "MUSIFIND_SEPARATION_BACKEND": "onnx"}})
        cfgs.append({"label": "CPU PyTorch fp32", "gpu": False,
                     "env": {"MUSIFIND_DEVICE": "cpu", "MUSIFIND_SEPARATION_BACKEND": "torch"}})
    return cfgs


def _apply(env: dict):
    from . import roformer
    for k in ENV_KEYS:
        os.environ.pop(k, None)
    os.environ.update({k: v for k, v in env.items() if v != "auto"})
    D._forced_cpu = False
    D._onnx_broken = False
    D.device.cache_clear()
    roformer.reset()


def _fmt_len(sec: float) -> str:
    return f"{int(sec // 60)}:{int(round(sec % 60)):02d}"


def _fmt_time(sec: float) -> str:
    return f"{sec:.0f} s" if sec < 120 else f"{sec / 60:.1f} min"


def run(songs: list[Path], seconds: float | None, precisions: list[str] | None, compile_: bool, demucs: bool,
        compare_cpu: bool = False, overlap: float | None = None, full_limit: float | None = 300.0) -> dict:
    from . import roformer

    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    best = D.device()
    info = D.describe()
    if overlap is None:
        overlap = roformer.overlap()  # the app's setting on the best device
    cfgs = _configs(best, precisions, compile_, compare_cpu)
    report = {"machine": {**info, "platform": platform.platform(), "python": platform.python_version()},
              "overlap": overlap, "songs": [], "summary": []}
    try:
        for song in songs:
            x, refs = _load_song(song, seconds)
            if seconds is None and full_limit and x.shape[1] > full_limit * A.TARGET_SR:
                x = x[:, : int(120 * A.TARGET_SR)]
                refs = {k: v[:, : x.shape[1]] for k, v in refs.items()}
            dur = x.shape[1] / A.TARGET_SR
            row = {"song": str(song), "audio_s": round(dur, 2), "runs": []}
            print(f"\n{song}  ({_fmt_len(dur)} of audio, chunk overlap {overlap:g})", flush=True)
            outputs = []
            for cfg in cfgs:
                _apply(cfg["env"])
                try:
                    stems, t = _time(lambda a: roformer.separate(a, A.TARGET_SR, overlap=overlap), x)
                    resolved = roformer.describe()
                except Exception as e:  # noqa: BLE001 - report and continue with the next setting
                    print(f"  {cfg['label']:34s} FAILED: {e!r}", flush=True)
                    row["runs"].append({"setting": cfg["label"], "error": repr(e)})
                    continue
                fell_back = cfg["gpu"] and resolved.get("device") == "cpu"
                r = {"setting": cfg["label"], "resolved": resolved, "time_s": round(t, 2),
                     "speed_x_realtime": round(dur / t, 2), "peak_gpu_gb": _peak_gb(), "gpu": cfg["gpu"],
                     "fell_back_to_cpu": fell_back}
                if refs:
                    r["sdr_vs_truth_db"] = {k: _sdr(refs[k], stems[k]) for k in refs}
                row["runs"].append(r)
                outputs.append((r, {k: stems[k] for k in INSTR}))
                msg = f"  {cfg['label']:34s} {t:7.1f} s  ({dur / t:5.2f}x real time)"
                if fell_back:
                    msg += "  FELL BACK TO CPU (see log above)"
                if refs:
                    msg += f"  SDR {r['sdr_vs_truth_db']}"
                print(msg, flush=True)
            # agreement with the reference: fp32 on the CPU if run, else the first fp32 run
            ref = next((o for o in outputs if not o[0]["gpu"]), None) or \
                next((o for o in outputs if "fp32" in o[0]["setting"]), None)
            if ref is not None:
                print(f"  agreement with '{ref[0]['setting']}' per stem, dB (higher = closer; >40 inaudible):")
                for r, st in outputs:
                    if r is ref[0]:
                        continue
                    r["agreement_db"] = {k: _sdr(ref[1][k], st[k]) for k in INSTR}
                    print(f"    {r['setting']:32s} {r['agreement_db']}", flush=True)
            gpu = [o[0] for o in outputs if o[0]["gpu"] and not o[0]["fell_back_to_cpu"]]
            cpu = [o[0] for o in outputs if not o[0]["gpu"]]
            main_run = gpu[0] if gpu else (cpu[0] if cpu else None)
            if main_run:
                where = (f"{info.get('gpu') or best.upper()} ({main_run['setting'].split(',')[0]})"
                         if gpu else "the CPU (ONNX Runtime)")
                sp = main_run["speed_x_realtime"]
                pace = f"{sp:.1f}x faster than real time" if sp >= 1 else f"{1 / sp:.1f}x slower than real time"
                line = f"{_fmt_len(dur)} song: separation {_fmt_time(main_run['time_s'])} on {where}, {pace}"
                if gpu and cpu:
                    line += f"; the CPU would take {_fmt_time(min(c['time_s'] for c in cpu))}"
                report["summary"].append(line)
                row["summary"] = line
            if demucs:
                from .separate import get_model, run_demucs
                _apply({})
                model = get_model("htdemucs_6s")
                stems, t = _time(lambda a: run_demucs(a, model), x)
                r = {"setting": "htdemucs_6s", "time_s": round(t, 2), "speed_x_realtime": round(dur / t, 2)}
                if refs:
                    r["sdr_vs_truth_db"] = {k: _sdr(refs[k], stems[k]) for k in refs}
                row["runs"].append(r)
                print(f"  {'htdemucs_6s fp32':34s} {t:7.1f} s  ({dur / t:5.2f}x real time)", flush=True)
                D.empty_cache()
            report["songs"].append(row)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        D._forced_cpu = False
        D.device.cache_clear()
        roformer.reset()
    if report["summary"]:
        print("\nSUMMARY")
        for line in report["summary"]:
            print("  " + line)
    return report


def check() -> int:
    info = D.describe()
    for k, v in info.items():
        print(f"{k:24s} {v}")
    if "onnxruntime_providers" not in info:
        print(f"{'onnxruntime_providers':24s} onnxruntime not installed")
    if info.get("warning"):
        print("\nPROBLEM: " + info["warning"])
        return 1
    if info["device"] == "cpu":
        print("\nNo usable GPU found: separation will run on the CPU "
              f"({'ONNX Runtime' if info.get('backend') == 'onnx' else 'PyTorch'}).")
        if platform.system() == "Windows":
            print("For an AMD/Intel GPU on Windows install onnxruntime-directml "
                  "(scripts/setup-windows.ps1 does this).")
    else:
        where = info.get("gpu_backend") or info["device"].upper()
        print(f"\nOK: separation will run on {where}"
              + (f" ({info.get('gpu')})" if info.get("gpu") else "") + f" with {info['precision']} precision.")
    return 0


def main(argv=None) -> int:
    import logging
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    ap = argparse.ArgumentParser(prog="python -m musifind_separation.benchmark",
                                 description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="*", type=Path, help="audio files, or test-set folders with mix.wav + stems")
    ap.add_argument("--check", action="store_true", help="only report the device that will be used")
    ap.add_argument("--seconds", type=float, default=None,
                    help="use only the first N seconds (default: whole song up to 5 min, else first 2 min)")
    ap.add_argument("--full", action="store_true", help="always use the whole song")
    ap.add_argument("--precisions", default=None,
                    help="comma list: fp32,autocast,fp16 on CUDA/MPS; auto,fp16,fp32 on DirectML")
    ap.add_argument("--compile", action="store_true", help="also time torch.compile (Linux; slow first run)")
    ap.add_argument("--demucs", action="store_true", help="also time htdemucs_6s")
    ap.add_argument("--no-demucs", action="store_true", help=argparse.SUPPRESS)  # old default, kept for scripts
    ap.add_argument("--compare-cpu", action="store_true", help="also time BS-RoFormer SW on the CPU")
    ap.add_argument("--overlap", type=float, default=None, help="chunk overlap for every run (default: app setting)")
    ap.add_argument("--out", type=Path, default=None, help="write the JSON report here")
    a = ap.parse_args(argv)
    if a.check:
        return check()
    if not a.songs:
        ap.error("give at least one song, or --check")
    precs = [p.strip() for p in a.precisions.split(",") if p.strip()] if a.precisions else None
    if precs and "fp32" in precs:  # the reference runs first
        precs.remove("fp32")
        precs.insert(0, "fp32") if D.device() in ("cuda", "mps") else precs.append("fp32")
    rep = run(a.songs, None if a.full else (a.seconds or None), precs, a.compile, a.demucs and not a.no_demucs,
              a.compare_cpu, a.overlap, None if a.full else 300.0)
    text = json.dumps(rep, indent=2, default=str)
    if a.out:
        a.out.write_text(text)
        print(f"\nWrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
