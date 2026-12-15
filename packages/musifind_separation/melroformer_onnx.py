"""Run the Mel-Band RoFormer guitar model (guitar_roformer.py) through ONNX Runtime.

Same approach as roformer_onnx.py (BS-RoFormer SW), and it reuses that module's pieces:
the export-friendly network (_core_module: explicit reshapes/matmuls, precomputed rotary
tables, fp16 that mirrors autocast), the session settings (_session), the precision
setting (MUSIFIND_ONNX_PRECISION) and the fp16 self-check against fp32 on the CPU.

What differs for Mel-Band RoFormer: its bands overlap (mel filters), so the STFT bins are
gathered into bands with an index list, and the per-band masks are scatter-added back
and averaged over the bands that share a bin. That gather/scatter, the STFT, the complex
mask multiply and the inverse STFT stay in PyTorch on the CPU (cheap and exact; DirectML
has no complex numbers). Only the network (band split, transformers, mask estimators)
goes to ONNX: its input is the gathered features (B, T, sum of band sizes), the same
layout BS-RoFormer's network takes, so roformer_onnx._core_module exports it unchanged
(Mel-Band RoFormer has no final norm; it is replaced by an identity).

The ONNX file is exported from the checkpoint on this machine the first time it is needed
(a few seconds for this ~45 MB model) and cached next to the checkpoint.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from . import roformer_onnx as O

log = logging.getLogger("musifind_separation")

EXPORT_VERSION = 1  # bump when the exported graph changes, so old caches are rebuilt



def _cache_path(ckpt: Path, prec: str, frames: int) -> Path:
    st = ckpt.stat()
    key = f"{ckpt.name}:{st.st_size}:mel{EXPORT_VERSION}:{O.EXPORT_VERSION}:{frames}:{prec}"
    h = hashlib.sha1(key.encode()).hexdigest()[:10]
    return ckpt.with_name(f"{ckpt.stem}.musifind-{prec}-{h}.onnx")


def core_module(model, frames: int, half: bool = False):
    """nn.Module: gathered band features (B, T, K*2) -> masks (B, stems, T, K*2).

    Works on a copy of the model (roformer_onnx._core_module wraps Linear layers in place)."""
    import torch

    m = copy.deepcopy(model).float().eval().cpu()
    if not hasattr(m, "final_norm"):
        m.final_norm = torch.nn.Identity()
    return O._core_module(m, frames, half=half)


def export(model, ckpt: Path, frames: int, feat: int, prec: str) -> Path:
    """Export (once) and return the cached ONNX path for this checkpoint, length and precision."""
    out = _cache_path(ckpt, prec, frames)
    if out.exists():
        return out
    import torch

    t0 = time.time()
    log.warning("Preparing the ONNX version of the guitar model (%s, one time)...", prec)
    core = core_module(model, frames, half=prec == "fp16")
    tmp = out.with_suffix(".tmp")
    kw = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    try:
        with torch.no_grad():
            torch.onnx.export(core, (torch.zeros(1, frames, feat),), str(tmp), opset_version=O.OPSET,
                              input_names=["x"], output_names=["mask"],
                              dynamic_axes={"x": {0: "batch"}, "mask": {0: "batch"}},
                              do_constant_folding=True, **kw)
        os.replace(tmp, out)
    finally:
        del core
        if tmp.exists():
            tmp.unlink()
    log.warning("Guitar model ONNX ready in %.0f s (cached at %s)", time.time() - t0, out)
    return out


class Runner:
    """ONNX Runtime session for the network plus the STFT / band gather-scatter in PyTorch."""

    def __init__(self, model, ckpt: Path, frames: int, provider: str):
        import torch

        self.provider = provider
        self.on_gpu = provider == "DmlExecutionProvider"
        self.precision = O.precision(self.on_gpu)
        self.frames = frames
        self.stft_kwargs = dict(model.stft_kwargs)
        self.window = model.stft_window_fn().float().cpu()
        self.channels = model.audio_channels
        self.stems = model.num_stems
        self.freq_indices = model.freq_indices.detach().cpu().long()
        self.denom = model.num_bands_per_freq.detach().cpu().float().repeat_interleave(
            self.channels).clamp(min=1e-8)  # (F*S,), bins ordered (f s)
        self.feat = int(self.freq_indices.numel()) * 2
        if sum(model.band_split.dim_inputs) != self.feat:
            raise RuntimeError("band sizes do not match the frequency index list")
        self.selfcheck: dict | None = None
        t0 = time.time()
        self._model, self._ckpt = model, ckpt
        self.session = O._session(export(model, ckpt, frames, self.feat, self.precision), self.on_gpu)
        if self.on_gpu and self.precision == "fp16" and \
                (os.environ.get("MUSIFIND_ONNX_PRECISION", "auto").strip().lower() or "auto") == "auto":
            self._check_fp16()
        self._model = None  # the runner does not need the PyTorch weights after this
        self.load_seconds = time.time() - t0
        log.warning("Guitar model runs on ONNX Runtime %s (%s)", "DirectML GPU" if self.on_gpu else "CPU",
                    self.precision)

    def _check_fp16(self):
        """Once per GPU and ORT version: fp16 on the GPU against fp32 on the CPU (cached)."""
        import onnxruntime as ort
        import torch

        model, ckpt = self._model, self._ckpt
        cache = ckpt.with_name(f"{ckpt.stem}.musifind-fp16-check.json")
        key = f"{O.gpu_name()}|ort {ort.__version__}|export {O.EXPORT_VERSION}.{EXPORT_VERSION}"
        try:
            known = json.loads(cache.read_text()) if cache.exists() else {}
        except Exception:  # noqa: BLE001 - corrupt cache: redo the check
            known = {}
        res = known.get(key)
        if res is None:
            log.warning("Checking the guitar model's fp16 accuracy on the GPU (one time)...")
            n = (self.frames - 1) * self.stft_kwargs["hop_length"]
            x = torch.from_numpy(O.test_signal(n))[None]
            t = time.time()
            gpu = self.run(x)[0].numpy()
            t_gpu = time.time() - t
            gpu_sess = self.session
            self.session = O._session(export(model, ckpt, self.frames, self.feat, "fp32"), on_gpu=False)
            try:
                ref = self.run(x)[0].numpy()
            finally:
                self.session = gpu_sess
            dbs = O._agreement(ref, gpu)
            res = {"agreement_db": dict(zip(range(len(dbs)), dbs)), "min_db": min(dbs),
                   "gpu_chunk_s": round(t_gpu, 2), "passed": bool(min(dbs) >= O.SELFCHECK_MIN_DB)}
            known[key] = res
            try:
                cache.write_text(json.dumps(known, indent=1))
            except OSError:
                pass
        self.selfcheck = res
        if not res.get("passed"):
            log.warning("Guitar model fp16 on this GPU differs from fp32 by too much (%.1f dB); using fp32.",
                        res.get("min_db", float("nan")))
            self.precision = "fp32"
            self.session = None
            self.session = O._session(export(model, ckpt, self.frames, self.feat, "fp32"), on_gpu=True)

    def run(self, chunks):
        """chunks: torch float32 (B, channels, L) -> (B, stems, channels, L), like the model
        with num_stems > 1 (the torch model drops the stem axis when num_stems == 1)."""
        import torch

        n = chunks.shape[-1]
        want = (self.frames - 1) * self.stft_kwargs["hop_length"]
        if n < want:
            chunks = torch.nn.functional.pad(chunks, (0, want - n))
        with torch.no_grad():
            b, s, ln = chunks.shape
            spec = torch.stft(chunks.reshape(b * s, ln).float(), **self.stft_kwargs, window=self.window,
                              return_complex=True)
            f, t = spec.shape[1], spec.shape[2]
            if n > want or t != self.frames:
                raise RuntimeError(f"chunk gives {t} STFT frames, the ONNX model expects {self.frames}")
            spec = torch.view_as_real(spec).reshape(b, s, f, t, 2).permute(0, 2, 1, 3, 4).reshape(b, f * s, t, 2)
            feats = spec[:, self.freq_indices].permute(0, 2, 1, 3).reshape(b, t, self.feat)  # b t (k c)
            mask = self.session.run(["mask"], {"x": np.ascontiguousarray(feats.numpy())})[0]
            mask = torch.from_numpy(mask).float().reshape(b, self.stems, t, -1, 2).permute(0, 1, 3, 2, 4)
            summed = torch.zeros(b, self.stems, f * s, t, 2).index_add_(2, self.freq_indices, mask)
            avg = summed / self.denom[:, None, None]
            y = torch.view_as_complex(spec.unsqueeze(1).contiguous()) * torch.view_as_complex(avg.contiguous())
            y = y.reshape(b, self.stems, f, s, t).permute(0, 1, 3, 2, 4).reshape(b * self.stems * s, f, t)
            audio = torch.istft(y, **self.stft_kwargs, window=self.window, return_complex=False,
                                length=chunks.shape[-1])
            return audio.reshape(b, self.stems, s, -1)[..., :n]

    def describe(self) -> dict:
        d = {"backend": "onnxruntime", "onnx_provider": self.provider, "precision": self.precision,
             "onnx_setup_s": round(self.load_seconds, 1)}
        if self.selfcheck:
            d["fp16_check_min_db"] = self.selfcheck.get("min_db")
        return d
