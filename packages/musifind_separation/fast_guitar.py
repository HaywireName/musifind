"""Quick guitar draft: a fast first guitar stem while BS-RoFormer SW is still running.

Why: BS-RoFormer SW (the accurate default) takes ~2.2x real time on a 4-core CPU, so a
3 minute song waits ~7 minutes for its guitar score. htdemucs_6s's guitar stem is ~7x
faster and, fed to the guitar transcriber, loses only a little accuracy. Measured on
the real-guitar test mixes (GuitarSet guitar over MUSDB drums/bass/vocals, 2 with piano;
mean note F1 with the guitar-fl transcriber, 4-core CPU, 25 s clips):

    guitar stem from      separation time   note F1 (real mixes)   synthetic songs
    BS-RoFormer SW        ~50 s             0.882                  0.908 / 1.0 (+ backup 0.99)
    htdemucs_6s (draft)   ~7 s              0.832                  0.844 / 0.821 / 0.862
    no separation (mix)   0 s               0.508                  invents 110-330 notes/min
                                                                   when there is no guitar

So the web app shows a draft from htdemucs_6s within about a minute (first 30 s of the
song much sooner) and replaces it with the BS-RoFormer SW score when that is done.
Transcribing the mix directly was rejected: it writes piano and vocal lines as guitar.

The draft runs in two pieces, the first PREVIEW_S seconds and then the rest, overlapping
by OVERLAP_S and cross-faded, so the first part of the score can be shown early.
On the CPU Demucs splits its chunks across worker threads (1 torch thread each), which
was 12% faster than one 4-thread run on a 4-core CPU (3 min song: 43 s vs 49 s).
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio as A
from .errors import SeparationError

MODEL = "htdemucs_6s"
LABEL = "Demucs htdemucs_6s (quick draft)"
PREVIEW_S = 30.0
OVERLAP_S = 4.0
DRAFT_VERSION = "1"


def _apply(model, x: np.ndarray) -> dict[str, np.ndarray]:
    """htdemucs_6s on (2, n); chunk-parallel on the CPU."""
    import torch
    from demucs.apply import apply_model
    from .separate import _device

    dev = _device()
    wav = torch.from_numpy(np.ascontiguousarray(x))
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    workers = 0
    prev = torch.get_num_threads()
    if dev == "cpu":
        workers = max(1, min(8, os.cpu_count() or 1))
        torch.set_num_threads(1)
    try:
        with torch.no_grad():
            out = apply_model(model, wav[None], device=dev, shifts=1, split=True, overlap=0.25,
                              progress=False, num_workers=workers)[0]
    finally:
        if dev == "cpu":
            torch.set_num_threads(prev)
    out = (out.cpu() * std + mean).numpy().astype(np.float32)
    return {src: out[i] for i, src in enumerate(model.sources)}


def _join(a: dict, b: dict, b_start: int, n: int) -> dict:
    """Cross-fade piece b (starting at sample b_start) into piece a over their overlap."""
    out = {}
    for k in a:
        y = np.zeros((2, n), np.float32)
        la = a[k].shape[1]
        y[:, :la] = a[k][:, :n]
        ov = la - b_start
        if ov > 0:
            ramp = np.linspace(0.0, 1.0, ov, dtype=np.float32)
            y[:, b_start:la] = a[k][:, b_start:la] * (1 - ramp) + b[k][:, :ov] * ramp
        y[:, la:] = b[k][:, max(ov, 0):max(ov, 0) + n - la]
        out[k] = y
    return out


def is_cached(path: str | Path, instrument: str, cache_dir: str | Path, quality: str = "standard") -> bool:
    """True when isolate(path, instrument, quality) would return at once from the cache."""
    from .separate import QUALITY, _cache_root, _tag
    backend, _ = QUALITY[quality][instrument]
    root = _cache_root(cache_dir, A.probe(path).sha256)
    tag = _tag(backend)
    return (root / f"{instrument}_{tag}.json").exists() or (root / tag / "complete").exists()


# ---- holding the main model while the draft runs ------------------------------------
_hold = threading.Event()


class hold_main_model:
    """Context manager: BS-RoFormer SW (e.g. a prefetch already running) waits between
    chunks while the draft uses the processor, then carries on where it stopped."""

    def __enter__(self):
        _hold.set()
        return self

    def __exit__(self, *exc):
        _hold.clear()


def wait_if_held(cancel: Callable[[], bool] | None = None) -> None:
    while _hold.is_set() and not (cancel and cancel()):
        time.sleep(0.05)


def draft_isolate(path: str | Path, instrument: str = "guitar", cache_dir: str | Path = "./musifind_cache",
                  progress: Callable[[float, str], None] | None = None,
                  on_preview: Callable[[object], None] | None = None):
    """Quick draft isolation with htdemucs_6s. Returns an IsolationResult (quality "draft").

    on_preview(result) is called once with the first PREVIEW_S seconds (result has
    preview_until_s and preview_mix_wav, as with isolate()), when the song is long enough.
    """
    from .separate import get_model, _cache_root, _assess_and_save, IsolationResult

    if instrument != "guitar":
        raise SeparationError("bad_instrument", "The quick draft is only available for guitar.")
    p = progress or (lambda f, m: None)
    t0 = time.time()
    info = A.probe(path)
    root = _cache_root(cache_dir, info.sha256)
    d = root / f"draft_{MODEL}_v{DRAFT_VERSION}"
    result_json = d / f"{instrument}.json"
    if result_json.exists():
        r = IsolationResult(**json.loads(result_json.read_text()))
        r.cached = True
        return r
    p(0.0, "Quick draft: reading audio")
    x = A.decode(path)
    if A.level_stats(x)["silent"]:
        raise A.AudioError("silent", "The recording is silent.")
    n = x.shape[1]
    sr = A.TARGET_SR
    model = get_model(MODEL)
    d.mkdir(parents=True, exist_ok=True)
    cut = int(PREVIEW_S * sr)
    ov = int(OVERLAP_S * sr)
    t_sep = time.time()
    if n > cut + 15 * sr:
        p(0.05, "Quick draft: separating the first 30 seconds")
        first = _apply(model, x[:, :cut + ov])
        sep_s = time.time() - t_sep
        if on_preview is not None:
            try:
                pd = d / "preview"
                pd.mkdir(exist_ok=True)
                part = {k: v[:, :cut] for k, v in first.items()}
                for k, v in part.items():
                    A.write_wav(pd / f"{k}.wav", v)
                A.write_wav(pd / "mix.wav", x[:, :cut])
                r = _assess_and_save(instrument, "draft", MODEL, x[:, :cut], part, instrument,
                                     pd / f"{instrument}.wav", pd / "result", LABEL, [], info, t0, None)
                r.preview_until_s = round(cut / sr, 2)
                r.preview_mix_wav = str(pd / "mix.wav")
                if r.status != "not_detected":
                    on_preview(r)
            except Exception:  # noqa: BLE001 - the preview must not break the draft
                import logging
                logging.getLogger("musifind_separation").exception("draft preview failed")
        p(0.4, "Quick draft: separating the rest")
        t1 = time.time()
        rest = _apply(model, x[:, cut - ov:])
        sep_s += time.time() - t1
        stems = _join(first, rest, cut - ov, n)
    else:
        p(0.05, "Quick draft: separating")
        stems = _apply(model, x)
        sep_s = time.time() - t_sep
    for k, v in stems.items():
        A.write_wav(d / f"{k}.wav", v)
    p(0.9, "Quick draft: checking isolation")
    res = _assess_and_save(instrument, "draft", MODEL, x, stems, instrument, d / f"{instrument}.wav",
                           d / instrument, LABEL, [], info, t0, round(sep_s, 2))
    res.warnings = ["Quick draft from a faster separation model; the more accurate score replaces it "
                    "when ready."] + list(res.warnings)
    tmp = result_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(res.to_dict(), indent=2))
    tmp.replace(result_json)
    p(1.0, "Quick draft isolated")
    return res
