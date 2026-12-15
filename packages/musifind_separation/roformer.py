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
    less CPU time per chunk).
"""
from __future__ import annotations

import logging
import os
import sys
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

    def add(i: int, out: torch.Tensor) -> None:
        s0 = starts[i]
        length = min(chunk, n - s0)
        safe = min(length, out.shape[-1], chunk)
        result[..., s0: s0 + safe] += out[..., :safe] * window[:safe]
        counter[s0: s0 + safe] += window[:safe]

    def done(upto: int) -> None:
        """Chunks [0, upto) are added: report progress and the finished prefix."""
        if cb:
            cb(upto / len(starts))
        if on_partial:
            final = starts[upto] if upto < len(starts) else n
            on_partial(final, snapshot)

    def chunk_tensor(i: int) -> torch.Tensor:
        part = x_all[:, starts[i]: starts[i] + chunk]
        if part.shape[-1] < chunk and len(starts) > 1:  # never happens with the library's schedule
            part = torch.nn.functional.pad(part, (0, chunk - part.shape[-1]))
        return part

    workers = cpu_workers() if device.type == "cpu" else 1
    with torch.no_grad():
        if workers > 1:
            _demix_cpu_parallel(self, starts, chunk_tensor, add, done, cancel, workers)
        else:
            i = 0
            while i < len(starts):
                if cancel and cancel():
                    raise Cancelled()
                bs = _batch_size(device) if len(starts) > 1 else 1
                idx = list(range(i, min(i + bs, len(starts))))
                try:
                    outs = _run_batch(self, [chunk_tensor(j) for j in idx], device)
                except Exception as e:  # noqa: BLE001
                    if len(idx) == 1 or not _is_oom(e):
                        raise
                    _shrink_batch(device, len(idx))
                    continue  # retry the same chunks with a smaller batch
                if _release_dml is not None:
                    _release_dml(device)
                for j, out in zip(idx, outs):
                    add(j, out)
                i = idx[-1] + 1
                done(i)
    result /= counter.clamp(min=1e-10)
    return {k: result[i].numpy() for i, k in enumerate(instruments)}



# ---------------------------------------------------------------------------------------
# Running chunks side by side.
#
# GPU: several 8 s chunks go through the model in one forward pass (a batch). With one
# chunk at a time a GPU spends most of its time waiting on launches and copies; a batch
# keeps it busy. The output of every chunk is the same as when it runs alone (the model
# has no cross-sample operations), only the order of floating-point work changes.
# CPU: measured on a 4-core cloud CPU, a batch of 2 or 4 is 25-35% SLOWER per chunk than
# one at a time, and 2 or 4 chunks in parallel threads are no faster (14.2 s vs 14.0 s per
# chunk): one chunk already keeps every core busy. So the CPU default is one at a time.
# MUSIFIND_SEP_WORKERS lets a many-core PC try parallel chunks (benchmark --workers).
_batch: dict = {}


def batch_size_setting() -> str:
    v = os.environ.get("MUSIFIND_BATCH", "auto").strip().lower() or "auto"
    if v != "auto" and not (v.isdigit() and 1 <= int(v) <= 32):
        raise ValueError(f"MUSIFIND_BATCH must be auto or a number from 1 to 32 (got {v!r})")
    return v


def _auto_batch(device) -> int:
    if device.type == "cpu":
        return 1
    if device.type == "cuda":
        import torch
        try:
            free, _total = torch.cuda.mem_get_info(device)
        except Exception:  # noqa: BLE001
            return 2
        # One 8 s chunk needs roughly 1 GB of activations in fp32 (about half with
        # autocast); keep 1.5 GB per chunk free to be safe, plus headroom for the STFT.
        return max(1, min(8, int((free / 2**30 - 1.0) // 1.5)))
    return 2  # DirectML and Apple MPS cannot report free memory: start small, grow never


def _batch_size(device) -> int:
    key = str(device)
    if key not in _batch:
        v = batch_size_setting()
        _batch[key] = 1 if device.type == "cpu" and v == "auto" else (_auto_batch(device) if v == "auto" else int(v))
    return _batch[key]


def _shrink_batch(device, tried: int) -> None:
    new = max(1, tried // 2)
    _batch[str(device)] = new
    log.warning("Separation batch of %d chunks did not fit in GPU memory; using %d from now on", tried, new)
    from . import device as D
    D.empty_cache()


def _is_oom(e: BaseException) -> bool:
    import torch
    if isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    m = str(e).lower()
    return any(k in m for k in ("out of memory", "not enough memory", "allocate", "e_outofmemory",
                                "0x8007000e", "mps backend out of memory"))


def _run_batch(self, parts: list, device) -> list:
    """Run the model on a list of (2, chunk) tensors at once; returns their outputs, on the CPU."""
    import torch
    if len(parts) == 1:
        return [self._run_roformer_model(parts[0].to(device)).float().cpu()]
    x = torch.stack(parts).to(device)
    try:
        out = self.model_run(x)
    except Exception:
        if not getattr(self, "is_torch_compiled", False) or _is_oom(sys.exc_info()[1]):
            raise
        self._disable_model_compilation()
        out = self.model_run(x)
    out = out.float().cpu()
    return [out[k] for k in range(out.shape[0])]


def cpu_workers() -> int:
    """MUSIFIND_SEP_WORKERS: chunks separated at the same time on the CPU (default 1).
    Each worker gets an equal share of the cores (torch threads)."""
    v = os.environ.get("MUSIFIND_SEP_WORKERS", "1").strip().lower() or "1"
    if v == "auto":
        return 1  # measured: no gain on 4 cores; see the note above
    if not v.isdigit() or not 1 <= int(v) <= 64:
        raise ValueError(f"MUSIFIND_SEP_WORKERS must be a number from 1 to 64 (got {v!r})")
    return int(v)


def _demix_cpu_parallel(self, starts, chunk_tensor, add, done, cancel, workers):
    """Separate `workers` chunks at a time in threads that share the one model, each with
    1/workers of the cores. Results are added in song order so partial results stay exact."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    total = torch.get_num_threads()
    torch.set_num_threads(max(1, total // workers))
    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="musifind-sep") as ex:
            def job(i):
                if cancel and cancel():
                    raise Cancelled()
                with torch.no_grad():
                    return self.model_run(chunk_tensor(i)[None])[0].float()
            futs = [ex.submit(job, i) for i in range(len(starts))]
            try:
                for i, f in enumerate(futs):
                    add(i, f.result())
                    done(i + 1)
            except BaseException:
                for f in futs:
                    f.cancel()
                raise
    finally:
        torch.set_num_threads(total)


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
    return {"device": getattr(getattr(m, "torch_device", sep.torch_device), "type", str(sep.torch_device)),
            "precision": getattr(m, "effective_precision", None) or getattr(sep, "effective_precision", None),
            "torch_compile": bool(getattr(m, "effective_torch_compile", False)),
            "overlap": overlap(), "batch": _batch.get(str(sep.torch_device), batch_size_setting()),
            "cpu_workers": cpu_workers()}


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
