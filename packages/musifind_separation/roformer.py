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
_tls = threading.local()


def _get_separator():
    global _sep
    with _lock:
        if _sep is None:
            from audio_separator.separator import Separator
            Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
            s = Separator(log_level=logging.WARNING, model_file_dir=MODEL_DIR, output_format="WAV")
            s.load_model(MODEL_FILE)
            _install_progress_hook()
            _sep = s
        return _sep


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
    sep = _get_separator()
    _tls.cb = progress
    try:
        with _lock:  # one inference at a time per process; the model is large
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


def preload():
    _get_separator()
