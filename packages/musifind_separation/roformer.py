"""BS-RoFormer SW (6 stems: bass, drums, other, vocals, guitar, piano).

Loaded through python-audio-separator, which downloads the checkpoint
(BS-Roformer-SW.ckpt, ~700 MB) on first use into MUSIFIND_MODEL_DIR.
Published per-stem SDR (MVSEP multisong): guitar 9.05 dB, piano 7.83 dB,
versus "so-so" guitar and 2.23 dB piano for htdemucs_6s.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Callable

import numpy as np

MODEL_FILE = "BS-Roformer-SW.ckpt"
MODEL_DIR = os.environ.get("MUSIFIND_MODEL_DIR", str(Path.home() / ".cache" / "musifind" / "models"))
SOURCES = ("bass", "drums", "other", "vocals", "guitar", "piano")

_sep = None
_lock = threading.Lock()
log = logging.getLogger("musifind_separation")
_tls = threading.local()


def _get_separator():
    global _sep
    with _lock:
        if _sep is None:
            from audio_separator.separator import Separator
            Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
            from . import device as D
            try:
                s = _build(Separator, D)
            except (Exception, SystemExit):  # audio-separator calls sys.exit() on some load errors
                if D.device() != "directml":
                    raise
                log.exception("Loading BS-RoFormer SW on DirectML failed; using the CPU")
                D.force_cpu()
                s = _build(Separator, D)
            _install_progress_hook()
            _sep = s
        return _sep


def _build(Separator, D):
    """Create the separator for the current device/precision and load BS-RoFormer SW."""
    prec = D.precision()
    dev = D.device()
    s = Separator(log_level=logging.WARNING, model_file_dir=MODEL_DIR, output_format="WAV",
                  use_autocast=prec == "autocast", use_native_fp16=prec == "fp16",
                  use_torch_compile=D.torch_compile(), use_directml=dev == "directml")
    if dev == "cpu" and s.torch_device.type != "cpu":
        # MUSIFIND_DEVICE=cpu: audio-separator picks the GPU on its own; honour the override.
        import torch
        s.torch_device = torch.device("cpu")
        s.onnx_execution_provider = ["CPUExecutionProvider"]
    s.load_model(MODEL_FILE)
    return s


def _install_progress_hook():
    import audio_separator.separator.architectures.mdxc_separator as mx
    if getattr(mx, "_musifind_hooked", False):
        return

    def tqdm_shim(iterable, *a, **kw):
        items = list(iterable)
        cb = getattr(_tls, "cb", None)
        for i, it in enumerate(items):
            yield it
            if cb:
                cb((i + 1) / len(items))

    mx.tqdm = tqdm_shim
    mx._musifind_hooked = True


def separate(x: np.ndarray, sr: int, progress: Callable[[float], None] | None = None) -> dict[str, np.ndarray]:
    """x: (2, n) float32 at sr. Returns {source: (2, n)} for the six sources."""
    from . import device as D
    sep = _get_separator()
    _tls.cb = progress
    try:
        try:
            with _lock:  # one inference at a time per process; the model is large
                out = sep.separate_numpy(np.ascontiguousarray(x.T), sr)
        except Exception:
            if D.device() != "directml":
                raise
            # Experimental DirectML failed (unsupported op, out of GPU memory): use the CPU from now on.
            log.exception("BS-RoFormer SW failed on DirectML; switching separation to the CPU")
            D.force_cpu()
            reset()
            sep = _get_separator()
            if progress:
                progress(0.0)
            with _lock:
                out = sep.separate_numpy(np.ascontiguousarray(x.T), sr)
    finally:
        _tls.cb = None
    stems = {}
    n = x.shape[1]
    for k, v in out.items():
        name = k.lower().strip("()")
        v = np.asarray(v, dtype=np.float32).T[:, :n]
        if v.shape[1] < n:
            v = np.pad(v, ((0, 0), (0, n - v.shape[1])))
        stems[name] = v
    missing = set(SOURCES) - set(stems)
    if missing:
        raise RuntimeError(f"BS-RoFormer SW returned no {sorted(missing)} stems (got {sorted(stems)})")
    return stems


def describe() -> dict:
    """Device and precision audio-separator actually resolved for the loaded model."""
    sep = _get_separator()
    m = sep.model_instance
    return {"device": getattr(getattr(m, "torch_device", sep.torch_device), "type", str(sep.torch_device)),
            "precision": getattr(m, "effective_precision", None) or getattr(sep, "effective_precision", None),
            "torch_compile": bool(getattr(m, "effective_torch_compile", False))}


def preload():
    _get_separator()


def reset():
    """Drop the loaded model so the next call reloads it with the current settings (benchmark use)."""
    global _sep
    with _lock:
        _sep = None
    from . import device as D
    D.empty_cache()
