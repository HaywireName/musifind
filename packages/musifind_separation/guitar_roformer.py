"""Dedicated guitar model: Mel-Band RoFormer guitar by becruily (guitar vs rest).

Used only as the guitar backup in separate._second_opinion: when BS-RoFormer SW
files a guitar under its "other" stem (seen with a clean electric guitar), this
model pulls the guitar back out of that "other" stem.

Why not as the main guitar model: on our tests it is clearly worse than BS-RoFormer SW
on full mixes (real-guitar test 9.6 to 12.5 dB vs 16.3 to 17.4 dB), and it misses
steel-string acoustic guitar in the synthetic songs (about 1 to 3 dB). Averaging the
two models was also worse than SW alone. Run on SW's "other" stem in the misfiled
case, it scored 15.0 dB vs 11.6 dB for the htdemucs_6s backup it replaces, with far
less piano in it (-31.6 dB vs -13.9 dB). See README "Guitar backup".

Weights (~45 MB) come from Hugging Face (becruily/mel-band-roformer-guitar), cached in
MUSIFIND_MODEL_DIR. The repo publishes no license file; check before commercial use.

Device: with the ONNX backend (device.backend() == "onnx": DirectML GPUs, and the CPU when
ONNX Runtime is installed) the network runs through ONNX Runtime (melroformer_onnx.py),
on the DirectML GPU or the CPU. Any ONNX failure falls back to PyTorch on the CPU.
Elsewhere it runs in PyTorch on the main model's device (CUDA, MPS or CPU).
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Callable

import numpy as np

REPO = "becruily/mel-band-roformer-guitar"
CKPT = "becruily_guitar.ckpt"
CONFIG = "config_guitar_becruily.yaml"
MODEL_DIR = os.environ.get("MUSIFIND_MODEL_DIR", str(Path.home() / ".cache" / "musifind" / "models"))
LABEL = "Mel-Band RoFormer guitar (becruily)"

log = logging.getLogger("musifind_separation")

_model = None
_chunk = None
_runner = None  # melroformer_onnx.Runner when the ONNX backend is in use
_onnx_failed = False
_lock = threading.Lock()


def _device():
    """PyTorch device: the main model's (device.py) for CUDA/MPS, else the CPU. Under DirectML
    the network itself runs through ONNX Runtime (_onnx_runner); the PyTorch copy on the CPU
    is the source of the weights and the fallback."""
    from . import device
    dev = device.device()
    return dev if dev in ("cuda", "mps") else "cpu"


def _onnx_runner(model, chunk):
    """ONNX Runtime runner (DirectML GPU or CPU) when device.backend() is 'onnx', else None.
    Any failure is logged and leaves the PyTorch path in use."""
    global _runner, _onnx_failed
    if _runner is not None or _onnx_failed:
        return _runner
    from . import device as D
    try:
        if D.backend() != "onnx" or next(model.parameters()).device.type != "cpu":
            return None
        from . import melroformer_onnx as M
        provider = "DmlExecutionProvider" if D.device() == "directml" else "CPUExecutionProvider"
        frames = chunk // model.stft_kwargs["hop_length"] + 1
        _runner = M.Runner(model, Path(_fetch(CKPT)), frames, provider)
    except Exception as e:  # noqa: BLE001 - export / ONNX Runtime problem: stay on PyTorch
        _onnx_failed = True
        log.warning("Guitar model: ONNX Runtime unavailable (%s); using PyTorch on the CPU.", e)
    return _runner


def _fetch(name: str) -> str:
    p = Path(MODEL_DIR) / name
    if not p.exists():
        from huggingface_hub import hf_hub_download
        Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
        hf_hub_download(REPO, name, local_dir=MODEL_DIR)
    return str(p)


def _load():
    global _model, _chunk
    with _lock:
        if _model is None:
            import torch
            import yaml
            import audio_separator.separator.uvr_lib_v5.roformer.mel_band_roformer as mbr

            class _Loader(yaml.SafeLoader):
                pass
            _Loader.add_constructor("tag:yaml.org,2002:python/tuple",
                                    lambda l, n: tuple(l.construct_sequence(n)))
            cfg = yaml.load(Path(_fetch(CONFIG)).read_text(), Loader=_Loader)
            params = dict(cfg["model"])
            params["flash_attn"] = False  # plain attention: same result, works on any device
            # audio-separator 0.49.1 does not pass mlp_expansion_factor on to MaskEstimator;
            # this checkpoint uses 1 (the default is 4), so inject it while building.
            orig = mbr.MaskEstimator
            factor = params.get("mlp_expansion_factor", 4)
            mbr.MaskEstimator = lambda **kw: orig(**kw, mlp_expansion_factor=factor)
            try:
                m = mbr.MelBandRoformer(**params)
            finally:
                mbr.MaskEstimator = orig
            sd = torch.load(_fetch(CKPT), map_location="cpu", weights_only=True)
            m.load_state_dict(sd.get("state_dict", sd))
            _model = m.eval().to(_device())
            _chunk = int(cfg["audio"]["chunk_size"])
        _onnx_runner(_model, _chunk)
        return _model, _chunk


def separate(x: np.ndarray, progress: Callable[[float], None] | None = None,
             overlap: int = 2) -> np.ndarray:
    """x: (2, n) float32 at 44.1 kHz. Returns the guitar estimate, (2, n).

    Chunked inference with linear cross-fades between overlapping chunks
    (the scheme used by Music-Source-Separation-Training)."""
    import torch
    import torch.nn.functional as F

    global _runner, _onnx_failed
    model, chunk = _load()
    dev = next(model.parameters()).device
    n = x.shape[1]
    step = chunk // overlap
    fade = chunk // 10
    border = chunk - step
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    padded = n > 2 * border
    if padded:
        xt = F.pad(xt[None], (border, border), mode="reflect")[0]
    total = xt.shape[1]
    out = torch.zeros(2, total)
    weight = torch.zeros(total)
    starts = list(range(0, total, step))
    with _lock, torch.inference_mode():
        for k, i in enumerate(starts):
            part = xt[:, i:i + chunk]
            ln = part.shape[1]
            if ln < chunk:
                part = F.pad(part, (0, chunk - ln), mode="reflect" if ln > chunk // 2 + 1 else "constant")
            y = None
            if _runner is not None:
                try:
                    y = _runner.run(part[None])[0, 0]
                except Exception as e:  # noqa: BLE001 - e.g. GPU out of memory: finish on PyTorch
                    log.warning("Guitar model: ONNX Runtime failed (%s); continuing with PyTorch.", e)
                    _runner, _onnx_failed = None, True
            if y is None:
                y = model(part[None].to(dev))[0].float().cpu()
                if y.dim() == 3:
                    y = y[0]
            y = F.pad(y, (0, max(0, chunk - y.shape[-1])))[:, :chunk]
            w = torch.ones(chunk)
            if i > 0:
                w[:fade] = torch.linspace(0, 1, fade)
            if i + chunk < total:
                w[-fade:] = torch.linspace(1, 0, fade)
            out[:, i:i + ln] += (y * w)[:, :ln]
            weight[i:i + ln] += w[:ln]
            if progress:
                progress((k + 1) / len(starts))
    out = out / weight.clamp_min(1e-8)
    if padded:
        out = out[:, border:border + n]
    return out.numpy().astype(np.float32)


def preload():
    _load()


def describe() -> dict:
    """How the guitar model runs (after it has been loaded)."""
    if _runner is not None:
        return {"device": "directml" if _runner.on_gpu else "cpu", **_runner.describe()}
    if _model is None:
        return {}
    return {"device": next(_model.parameters()).device.type, "backend": "torch"}


def reset():
    """Forget the loaded model and runner (tests, device changes)."""
    global _model, _chunk, _runner, _onnx_failed
    with _lock:
        _model = _chunk = _runner = None
        _onnx_failed = False
