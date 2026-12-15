"""BS-RoFormer SW (6 stems: bass, drums, other, vocals, guitar, piano).

Loaded through python-audio-separator, which downloads the checkpoint
(BS-Roformer-SW.ckpt, ~700 MB) on first use into MUSIFIND_MODEL_DIR.
Published per-stem SDR (MVSEP multisong): guitar 9.05 dB, piano 7.83 dB,
versus "so-so" guitar and 2.23 dB piano for htdemucs_6s.

Speed (see README "Speed"): audio-separator's pre/post-processing, device and
precision handling are kept, but the chunk loop is our own so that

  * the chunk overlap is configurable (MUSIFIND_OVERLAP; default "auto" = 1 on
    the CPU, i.e. no overlapping windows, and the model's own 2 on a GPU, which
    computes every second of audio twice for a few tenths of a dB),
  * finished audio is reported while the rest is still running, so the web app
    can show the start of the score early (on_partial),
  * a running separation can be cancelled between chunks (cancel),
  * rotary position embeddings use cached cos/sin tables (same numbers, ~14%
    less CPU time per chunk),
  * on the CPU, fastpath.py fuses the attention and norm layers (same numbers to
    100+ dB, 1.26x faster) and, on CPUs with native bfloat16 math, the matrix
    products run in bf16 (device.precision(); another 1.8x, within 0.05 dB).
"""
from __future__ import annotations

import logging
import os
import threading
import types
from pathlib import Path
from typing import Callable

import numpy as np

MODEL_FILE = "BS-Roformer-SW.ckpt"
MODEL_DIR = os.environ.get("MUSIFIND_MODEL_DIR", str(Path.home() / ".cache" / "musifind" / "models"))
SOURCES = ("bass", "drums", "other", "vocals", "guitar", "piano")
NORMALIZATION_PEAK = 0.9  # audio-separator's default normalization_threshold

_sep = None
_lock = threading.Lock()
log = logging.getLogger("musifind_separation")
_tls = threading.local()


class Cancelled(Exception):
    """Raised inside separate() when its cancel() callback returns True."""


def overlap() -> float:
    """Chunk overlap factor: 1 = windows side by side, 2 = every sample computed twice.

    MUSIFIND_OVERLAP=auto (default): 1 on the CPU, where it halves the wait, and 2 on a
    GPU, where speed matters less than the last few tenths of a dB.
    """
    v = os.environ.get("MUSIFIND_OVERLAP", "auto").strip().lower() or "auto"
    if v == "auto":
        from . import device as D
        return 1.0 if D.device() == "cpu" else 2.0
    f = float(v)
    if not 1.0 <= f <= 8.0:
        raise ValueError(f"MUSIFIND_OVERLAP must be auto or a number from 1 to 8 (got {v!r})")
    return f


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
            mi = s.model_instance
            if getattr(mi, "is_roformer", False) and len(mi.model_data_cfgdict.training.instruments) > 1 \
                    and not mi.model_data_cfgdict.training.target_instrument:
                mi._musifind_orig_demix = mi.demix
                mi.demix = types.MethodType(_streaming_demix, mi)
            _install_fast_rotary()
            if D.device() == "cpu":
                from . import fastpath
                fastpath.apply(mi.model_run)
            _sep = s
        return _sep


def _build(Separator, D):
    """Create the separator for the current device/precision and load BS-RoFormer SW."""
    prec = D.precision()
    dev = D.device()
    s = Separator(log_level=logging.WARNING, model_file_dir=MODEL_DIR, output_format="WAV",
                  normalization_threshold=NORMALIZATION_PEAK,
                  use_autocast=prec == "autocast", use_native_fp16=prec == "fp16",
                  use_torch_compile=D.torch_compile(), use_directml=dev == "directml")
    if dev == "cpu" and s.torch_device.type != "cpu":
        # MUSIFIND_DEVICE=cpu: audio-separator picks the GPU on its own; honour the override.
        import torch
        s.torch_device = torch.device("cpu")
        s.onnx_execution_provider = ["CPUExecutionProvider"]
    s.load_model(MODEL_FILE)
    return s


# ---------------------------------------------------------------------------------------
# Rotary embeddings: audio-separator rebuilds cos/sin and concatenates edge tensors on
# every call (24 attention layers x 2 x every chunk). Cache the tables per sequence length.
_rot_cache: dict = {}


def _install_fast_rotary():
    import audio_separator.separator.uvr_lib_v5.roformer.bs_roformer as br
    if getattr(br, "_musifind_fast_rotary", False):
        return
    from audio_separator.separator.uvr_lib_v5.roformer.rotary import _float32_frequencies
    orig = br._rotate_queries_or_keys

    def fast(rot, t):
        seq_dim = rot.default_seq_dim
        n = t.shape[seq_dim]
        if t.device.type not in ("cpu", "cuda", "mps") or rot.learned_freq:
            return orig(rot, t)
        key = (id(rot), n, str(t.device), seq_dim)
        tabs = _rot_cache.get(key)
        if tabs is None:
            f = _float32_frequencies(rot, seq_len=n, device=t.device)
            if seq_dim == -3:
                f = f[:, None, :]
            if f.shape[-1] != t.shape[-1]:
                return orig(rot, t)  # partial-dimension rotary: keep the library path
            sin = f.sin().clone()
            sin[..., 0::2] *= -1  # rotate_half on interleaved pairs: (x1, x2) -> (-x2, x1)
            tabs = (f.cos(), sin)
            if len(_rot_cache) > 64:
                _rot_cache.clear()
            _rot_cache[key] = tabs
        cos, sin = tabs
        tf = t.float()
        swapped = tf.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
        return (tf * cos + swapped * sin).to(t.dtype)

    br._rotate_queries_or_keys = fast
    br._musifind_fast_rotary = True


# ---------------------------------------------------------------------------------------
def _streaming_demix(self, mix: np.ndarray, override_model_segment_size: bool | None = None) -> dict:
    """Replacement for MDXCSeparator.demix (multi-stem RoFormer, no pitch shift).

    Same chunking and Hamming-window overlap-add as audio-separator, but with our
    overlap factor, per-chunk progress, partial results and cancellation.
    """
    import torch

    if self.pitch_shift != 0:
        return self._musifind_orig_demix(mix, override_model_segment_size)
    if override_model_segment_size is None:
        override_model_segment_size = self.override_model_segment_size
    cfg = self.model_data_cfgdict
    seg = self.segment_size if override_model_segment_size else cfg.inference.dim_t
    hop = getattr(cfg.model, "stft_hop_length", None) or cfg.audio.hop_length
    chunk = int(hop) * (int(seg) - 1)
    ov = getattr(_tls, "overlap", None) or overlap()
    step = max(1, min(chunk, int(round(chunk / ov))))
    instruments = list(cfg.training.instruments)

    device = next(self.model_run.parameters()).device
    from . import device as D
    import contextlib
    bf16 = device.type == "cpu" and D.precision() == "bf16"
    n = mix.shape[1]
    x_all = torch.tensor(mix, dtype=torch.float32)
    result = torch.zeros((len(instruments), mix.shape[0], n), dtype=torch.float32)
    counter = torch.zeros((n,), dtype=torch.float32)
    import scipy.signal
    window = torch.tensor(scipy.signal.windows.hamming(chunk), dtype=torch.float32)
    starts = self._roformer_chunk_starts(n, chunk, step)

    try:
        from audio_separator.separator.architectures.mdxc_separator import _release_dml_memory_if_needed as _release_dml
    except ImportError:
        _release_dml = None
    cb = getattr(_tls, "cb", None)
    on_partial = getattr(_tls, "on_partial", None)
    cancel = getattr(_tls, "cancel", None)

    def snapshot(upto: int) -> dict:
        c = counter[:upto].clamp(min=1e-10)
        return {k: (result[i, :, :upto] / c).numpy().copy() for i, k in enumerate(instruments)}

    with torch.no_grad():
        for i, s0 in enumerate(starts):
            if cancel and cancel():
                raise Cancelled()
            part = x_all[:, s0: s0 + chunk]
            length = part.shape[-1]
            with (torch.autocast("cpu", dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()):
                out = self._run_roformer_model(part.to(device))
            out = out.float().cpu()
            if _release_dml is not None:
                _release_dml(device)
            safe = min(length, out.shape[-1], chunk)
            result[..., s0: s0 + safe] += out[..., :safe] * window[:safe]
            counter[s0: s0 + safe] += window[:safe]
            if cb:
                cb((i + 1) / len(starts))
            if on_partial:
                final = starts[i + 1] if i + 1 < len(starts) else n
                on_partial(final, snapshot)
    result /= counter.clamp(min=1e-10)
    return {k: result[i].numpy() for i, k in enumerate(instruments)}


def separate(x: np.ndarray, sr: int, progress: Callable[[float], None] | None = None,
             on_partial: Callable[[int, Callable[[], dict]], None] | None = None,
             cancel: Callable[[], bool] | None = None,
             overlap: float | None = None) -> dict[str, np.ndarray]:
    """x: (2, n) float32 at sr. Returns {source: (2, n)} for the six sources.

    on_partial(n_final, get) is called after each chunk: the first n_final samples
    are final; get() returns {source: (2, n_final)} for them (computed on demand).
    cancel() is polled between chunks; returning True raises Cancelled.
    overlap overrides MUSIFIND_OVERLAP for this call.
    """
    sep = _get_separator()
    # audio-separator scales the input to NORMALIZATION_PEAK when it is louder;
    # partial stems come from inside that scaling, so undo it for them.
    peak = float(np.abs(x).max()) if x.size else 0.0
    gain = NORMALIZATION_PEAK / peak if peak > NORMALIZATION_PEAK else 1.0

    def partial(n_final, snap):
        def get():
            return {k.lower(): (v / gain).astype(np.float32) for k, v in snap(n_final).items()}
        on_partial(n_final, get)

    from . import device as D

    def run(sep):
        with _lock:  # one inference at a time per process; the model is large
            _tls.cb, _tls.on_partial, _tls.cancel = progress, (partial if on_partial else None), cancel
            _tls.overlap = overlap
            try:
                return sep.separate_numpy(np.ascontiguousarray(x.T), sr)
            finally:
                _tls.cb = _tls.on_partial = _tls.cancel = _tls.overlap = None

    try:
        out = run(sep)
    except Cancelled:
        raise
    except Exception:
        if D.device() != "directml":
            raise
        # Experimental DirectML failed (unsupported op, out of GPU memory): use the CPU from now on.
        log.exception("BS-RoFormer SW failed on DirectML; switching separation to the CPU")
        D.force_cpu()
        reset()
        if progress:
            progress(0.0)
        out = run(_get_separator())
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
    from . import device as D
    dev = getattr(getattr(m, "torch_device", sep.torch_device), "type", str(sep.torch_device))
    prec = getattr(m, "effective_precision", None) or getattr(sep, "effective_precision", None)
    if dev == "cpu" and D.precision() == "bf16":
        prec = "bf16"
    return {"device": dev, "precision": prec,
            "fastpath": bool(getattr(m.model_run, "_musifind_fastpath", False)),
            "torch_compile": bool(getattr(m, "effective_torch_compile", False)),
            "overlap": overlap()}


def preload():
    _get_separator()


def reset():
    """Drop the loaded model so the next call reloads it with the current settings (benchmark use)."""
    global _sep
    with _lock:
        _sep = None
        _rot_cache.clear()
    from . import device as D
    D.empty_cache()
