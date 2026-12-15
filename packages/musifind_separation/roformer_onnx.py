"""Run BS-RoFormer SW through ONNX Runtime, on any DirectX 12 GPU (DirectML) or the CPU.

Why: PyTorch has no GPU support for Radeon RX 6000 cards on Windows (ROCm on Windows only
covers RX 7000/9000), and torch-directml cannot run RoFormer models: audio-separator quietly
moves them back to the CPU because torch-directml runs out of memory after a few chunks.
ONNX Runtime's DirectML provider runs the same network on the GPU in fp16, which is what makes a 3 minute song separable in seconds instead of minutes.

How:
  * Only the neural network (band split, 12 x time/frequency transformers, mask estimators)
    goes to ONNX. The STFT, complex mask multiply and inverse STFT stay in PyTorch on the
    CPU, where they are cheap and exact (DirectML has no complex numbers).
  * The ONNX file is exported from the checkpoint on this machine the first time it is
    needed (about a minute), then cached next to the checkpoint. Nothing is downloaded and
    the model weights are not redistributed.
  * fp16: matrix products in half precision; the norms, softmax and the network's input and
    output stay in fp32 (the same split PyTorch autocast uses, which the model was trained
    with). Check the difference on your own GPU with
    `python -m musifind_separation.benchmark SONG --compare-cpu`.

Settings (environment variables, all optional):
  MUSIFIND_ONNX_PRECISION  auto (default) | fp16 | fp32   auto = fp16 on the GPU, fp32 on CPU
  MUSIFIND_ONNX_BATCH      auto (default) | 1..8           chunks per GPU call; auto = 1
                           (one 9.3 s chunk already fills the GPU; its attention matrix
                           alone is about 1.3 GB, so larger batches risk an 8 GB card)
  MUSIFIND_DML_DEVICE      0 (default)                     DirectX adapter index

On the GPU, fp16 is checked once against fp32 on the CPU (one fixed test chunk, ~15 s of
CPU time, result cached next to the model). If any stem agrees by less than
SELFCHECK_MIN_DB, the GPU runs fp32 instead.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("musifind_separation")

EXPORT_VERSION = 1  # bump when the exported graph changes, so old caches are rebuilt
OPSET = 17
SELFCHECK_MIN_DB = 30.0

_lock = threading.Lock()
_runner = None


# --------------------------------------------------------------------------- availability
def available_providers() -> list[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except Exception:  # noqa: BLE001 - not installed or broken install
        return []


def dml_available() -> bool:
    return "DmlExecutionProvider" in available_providers()


def precision(on_gpu: bool) -> str:
    p = os.environ.get("MUSIFIND_ONNX_PRECISION", "auto").strip().lower() or "auto"
    if p not in ("auto", "fp16", "fp32"):
        raise ValueError(f"MUSIFIND_ONNX_PRECISION must be auto, fp16 or fp32 (got {p!r})")
    if p == "auto":
        return "fp16" if on_gpu else "fp32"
    return p


def batch_size() -> int:
    v = os.environ.get("MUSIFIND_ONNX_BATCH", "auto").strip().lower() or "auto"
    if v == "auto":
        return 1
    b = int(v)
    if not 1 <= b <= 8:
        raise ValueError(f"MUSIFIND_ONNX_BATCH must be auto or 1..8 (got {v!r})")
    return b


# --------------------------------------------------------------------------- export
def _core_module(model, frames: int, half: bool = False):
    """nn.Module: STFT features (B, T, F*S*2) -> masks (B, stems, T, F*S*2), real-valued.

    Same maths as BSRoformer.forward between the STFT and the mask multiply, written with
    explicit reshapes, matmuls and precomputed rotary tables so that it exports to plain
    ONNX ops that DirectML runs well (einops pack/unpack and einsum lose tensor ranks in the
    exporter).

    half=True mirrors PyTorch autocast, which the model was trained with: every Linear layer
    and the two attention matmuls run in fp16; norms, softmax, activations and the residual
    stream stay fp32. The model passed in is changed (Linear layers wrapped), so pass a copy.
    """
    import torch
    from audio_separator.separator.uvr_lib_v5.roformer.rotary import _float32_frequencies

    n_bands = len(model.band_split.dim_inputs)

    def tables(rot, n):
        f = _float32_frequencies(rot, seq_len=n, device=torch.device("cpu")).float()
        sin = f.sin().clone()
        sin[..., 0::2] *= -1  # rotate_half on interleaved pairs: (x1, x2) -> (-x2, x1)
        return f.cos().contiguous(), sin.contiguous()

    class HalfLinear(torch.nn.Module):
        def __init__(self, lin):
            super().__init__()
            self.lin = lin.half()

        def forward(self, x):
            return self.lin(x.half()).float()

    def wrap_linears(mod):
        for name, child in mod.named_children():
            if isinstance(child, torch.nn.Linear):
                setattr(mod, name, HalfLinear(child))
            else:
                wrap_linears(child)

    class Core(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.half = half
            if half:
                wrap_linears(m)
            first = m.layers[0][-2].layers[0][0]  # time transformer, first attention
            self.heads, self.scale = first.heads, first.scale
            rot_t = m.layers[0][-2].layers[0][0].rotary_embed
            rot_f = m.layers[0][-1].layers[0][0].rotary_embed
            ct, st = tables(rot_t, frames)
            cf, sf = tables(rot_f, n_bands)
            self.register_buffer("cos_t", ct, persistent=False)
            self.register_buffer("sin_t", st, persistent=False)
            self.register_buffer("cos_f", cf, persistent=False)
            self.register_buffer("sin_f", sf, persistent=False)

        def rotate(self, t, cos, sin):  # t: (B, h, N, d)
            d = t.shape[-1]
            pairs = t.reshape(t.shape[0], t.shape[1], t.shape[2], d // 2, 2)
            swapped = torch.stack((pairs[..., 1], pairs[..., 0]), dim=-1).reshape(t.shape)
            return t * cos + swapped * sin

        def attention(self, a, x, cos, sin):  # x: (B, N, D)
            x = a.norm(x)
            b, n = x.shape[0], x.shape[1]
            qkv = a.to_qkv(x).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            if a.rotary_embed is not None:
                q, k = self.rotate(q, cos, sin), self.rotate(k, cos, sin)
            if self.half:
                q, k, v = (q * self.scale).half(), k.half(), v.half()
                attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)).float(), dim=-1)
                out = torch.matmul(attn.half(), v).float()  # (B, h, N, d)
            else:
                attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
                out = torch.matmul(attn, v)
            out = out * torch.sigmoid(a.to_gates(x)).permute(0, 2, 1).unsqueeze(-1)
            out = out.permute(0, 2, 1, 3).reshape(b, n, -1)
            return a.to_out(out)

        def transformer(self, tr, x, cos, sin):
            for attn, ff in tr.layers:
                x = self.attention(attn, x, cos, sin) + x
                x = ff(x) + x
            return tr.norm(x)

        def forward(self, x):
            m = self.m
            b, t = x.shape[0], x.shape[1]
            feats, o = [], 0
            for dim_in, net in zip(m.band_split.dim_inputs, m.band_split.to_features):
                feats.append(net(x[:, :, o:o + dim_in]))
                o += dim_in
            x = torch.stack(feats, dim=2)  # (B, T, bands, D)
            d = x.shape[-1]
            for block in m.layers:
                if len(block) == 3:
                    raise NotImplementedError("linear-attention RoFormer variants are not exported")
                time_t, freq_t = block
                x = x.permute(0, 2, 1, 3).reshape(b * n_bands, t, d)
                x = self.transformer(time_t, x, self.cos_t, self.sin_t)
                x = x.reshape(b, n_bands, t, d).permute(0, 2, 1, 3).reshape(b * t, n_bands, d)
                x = self.transformer(freq_t, x, self.cos_f, self.sin_f)
                x = x.reshape(b, t, n_bands, d)
            x = m.final_norm(x)
            masks = [torch.cat([mlp(x[:, :, i, :]) for i, mlp in enumerate(est.to_freqs)], dim=2)
                     for est in m.mask_estimators]
            return torch.stack(masks, dim=1)

    return Core(model)


def _cache_path(ckpt: Path, prec: str) -> Path:
    st = ckpt.stat()
    key = f"{ckpt.name}:{st.st_size}:{EXPORT_VERSION}:{prec}"
    h = hashlib.sha1(key.encode()).hexdigest()[:10]
    return ckpt.with_name(f"{ckpt.stem}.musifind-{prec}-{h}.onnx")


def export(model, ckpt: Path, frames: int, feat: int, prec: str) -> Path:
    """Export (once) and return the cached ONNX path for this checkpoint and precision.

    Uses PyTorch's TorchScript-based exporter, which needs only torch (not the onnx or
    onnxscript packages). Newer PyTorch (2.9+) defaults to the dynamo exporter, so it is
    turned off explicitly where the argument exists.
    """
    out = _cache_path(ckpt, prec)
    if out.exists():
        return out
    import copy
    import inspect

    import torch
    t0 = time.time()
    log.warning("Preparing the ONNX version of BS-RoFormer SW (%s, one time, about a minute)...", prec)
    core = _core_module(copy.deepcopy(model).float().eval().cpu(), frames, half=prec == "fp16")
    tmp = out.with_suffix(".tmp")
    dummy = torch.zeros(1, frames, feat)
    kw = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    try:
        with torch.no_grad():
            torch.onnx.export(core, (dummy,), str(tmp), opset_version=OPSET,
                              input_names=["x"], output_names=["mask"],
                              dynamic_axes={"x": {0: "batch"}, "mask": {0: "batch"}},
                              do_constant_folding=True, **kw)
        os.replace(tmp, out)
    finally:
        del core
        if tmp.exists():
            tmp.unlink()
    log.warning("ONNX model ready in %.0f s (cached at %s)", time.time() - t0, out)
    return out


# --------------------------------------------------------------------------- runtime
def _session(path: Path, on_gpu: bool):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    providers: list = ["CPUExecutionProvider"]
    if on_gpu:
        # DirectML needs memory patterns off and sequential execution (ONNX Runtime DirectML docs).
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = [("DmlExecutionProvider", {"device_id": int(os.environ.get("MUSIFIND_DML_DEVICE", "0"))}),
                     "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(path), sess_options=so, providers=providers)
    used = sess.get_providers()
    if on_gpu and "DmlExecutionProvider" not in used:
        raise RuntimeError(f"ONNX Runtime did not enable DirectML (providers: {used})")
    return sess


def test_signal(n: int, sr: int = 44100, seed: int = 1234):
    """Deterministic stereo music-like chunk for the fp16 check: chords, bass, clicks, noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    x = np.zeros((2, n), np.float32)
    beat = 0.5
    for i, f0 in enumerate([110.0, 146.83, 164.81, 220.0]):  # bass-ish line
        on = (t >= i * 2.0) & (t < i * 2.0 + 2.0)
        x[:, on] += 0.25 * np.sin(2 * np.pi * f0 * t[on])
    for j, f in enumerate([261.63, 329.63, 392.0, 523.25, 659.25]):  # chord partials, panned
        env = 0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t + j)
        sig = 0.08 * env * np.sign(np.sin(2 * np.pi * f * t)) * 0.5 + 0.06 * env * np.sin(2 * np.pi * 2 * f * t)
        x[j % 2] += sig.astype(np.float32)
    clicks = np.zeros(n, np.float32)
    idx = (np.arange(0, t[-1], beat) * sr).astype(int)
    for k in idx:
        m = min(n - k, 2000)
        clicks[k:k + m] += (rng.standard_normal(m) * np.exp(-np.arange(m) / 300)).astype(np.float32) * 0.5
    x += clicks
    x += 0.005 * rng.standard_normal((2, n)).astype(np.float32)
    return (x / max(1e-6, np.abs(x).max()) * 0.8).astype(np.float32)


def _agreement(ref, est) -> list[float]:
    """Per-stem SDR (dB) of est against ref; arrays (stems, ch, n)."""
    out = []
    for a, b in zip(ref, est):
        a, b = a.astype(np.float64), b.astype(np.float64)
        num, den = float((a ** 2).sum()), float(((a - b) ** 2).sum())
        if not np.isfinite(den):
            out.append(float("-inf"))
        elif num < 1e-12:
            out.append(float("inf"))
        else:
            out.append(round(float(10 * np.log10(num / max(den, 1e-30))), 1))
    return out


def gpu_name() -> str:
    from . import device as D
    return D.gpu_name() or "unknown GPU"


class Runner:
    """Holds an ONNX Runtime session plus the STFT settings of the wrapped model."""

    def __init__(self, model, ckpt: Path, frames: int, provider: str):
        import torch

        self.provider = provider
        self.on_gpu = provider == "DmlExecutionProvider"
        self.precision = precision(self.on_gpu)
        self.batch = batch_size() if self.on_gpu else 1
        self.frames = frames
        self.stft_kwargs = dict(model.stft_kwargs)
        self.window = model.stft_window_fn().float().cpu()
        self.channels = model.audio_channels
        self.stems = model.num_stems
        self.selfcheck: dict | None = None
        with torch.no_grad():
            freqs = torch.stft(torch.zeros(1, 4096), **self.stft_kwargs, window=self.window,
                               return_complex=True).shape[1]
        self.feat = freqs * self.channels * 2
        t0 = time.time()
        path = export(model, ckpt, frames, self.feat, self.precision)
        self.session = _session(path, self.on_gpu)
        if self.on_gpu and self.precision == "fp16" and \
                (os.environ.get("MUSIFIND_ONNX_PRECISION", "auto").strip().lower() or "auto") == "auto":
            self._check_fp16(model, ckpt)
        self.load_seconds = time.time() - t0
        log.warning("BS-RoFormer SW runs on ONNX Runtime %s (%s%s)", "DirectML GPU" if self.on_gpu else "CPU",
                    self.precision, f", {gpu_name()}" if self.on_gpu else "")

    def _check_fp16(self, model, ckpt: Path):
        """Once per GPU / driver-independent ORT version: compare fp16 on the GPU with fp32 on the CPU."""
        import onnxruntime as ort

        cache = ckpt.with_name(f"{ckpt.stem}.musifind-fp16-check.json")
        key = f"{gpu_name()}|ort {ort.__version__}|export {EXPORT_VERSION}"
        try:
            known = json.loads(cache.read_text()) if cache.exists() else {}
        except Exception:  # noqa: BLE001 - corrupt cache: redo the check
            known = {}
        res = known.get(key)
        if res is None:
            log.warning("Checking fp16 accuracy on %s against fp32 on the CPU (one time, ~15-30 s)...", gpu_name())
            n = (self.frames - 1) * self.stft_kwargs["hop_length"]
            import torch
            x = torch.from_numpy(test_signal(n))[None]
            t = time.time()
            gpu = self.run(x)[0].numpy()
            t_gpu = time.time() - t
            cpu_sess = _session(export(model, ckpt, self.frames, self.feat, "fp32"), on_gpu=False)
            gpu_sess, self.session = self.session, cpu_sess
            try:
                ref = self.run(x)[0].numpy()
            finally:
                self.session = gpu_sess
            del cpu_sess
            dbs = _agreement(ref, gpu)
            res = {"agreement_db": dict(zip(range(len(dbs)), dbs)), "min_db": min(dbs),
                   "gpu_chunk_s": round(t_gpu, 2), "passed": bool(min(dbs) >= SELFCHECK_MIN_DB)}
            known[key] = res
            try:
                cache.write_text(json.dumps(known, indent=1))
            except OSError:
                pass
        self.selfcheck = res
        if not res.get("passed"):
            log.warning("fp16 on this GPU differs from fp32 by too much (worst stem %.1f dB < %.0f dB); "
                        "using fp32 on the GPU instead.", res.get("min_db", float("nan")), SELFCHECK_MIN_DB)
            self.precision = "fp32"
            self.session = None
            self.session = _session(export(model, ckpt, self.frames, self.feat, "fp32"), on_gpu=True)

    # -- STFT side (CPU, PyTorch) ---------------------------------------------------------
    def _features(self, chunks):
        """chunks: torch (B, S, L) -> (features (B, T, F), complex stft (B, F*S, T))."""
        import torch
        from einops import rearrange

        b, s, n = chunks.shape
        spec = torch.stft(chunks.reshape(b * s, n), **self.stft_kwargs, window=self.window,
                          return_complex=True)
        spec = torch.view_as_real(spec).reshape(b, s, *spec.shape[1:], 2)  # b s f t c
        spec = rearrange(spec, "b s f t c -> b (f s) t c")
        feats = rearrange(spec, "b f t c -> b t (f c)").contiguous()
        return feats, spec

    def _reconstruct(self, spec, mask, length: int):
        import torch
        from einops import rearrange

        mask = torch.from_numpy(mask).float()
        mask = rearrange(mask, "b n t (f c) -> b n f t c", c=2)
        y = torch.view_as_complex(spec.unsqueeze(1).contiguous()) * torch.view_as_complex(mask.contiguous())
        y = rearrange(y, "b n (f s) t -> (b n s) f t", s=self.channels)
        audio = torch.istft(y, **self.stft_kwargs, window=self.window, return_complex=False, length=length)
        return rearrange(audio, "(b n s) t -> b n s t", s=self.channels, n=self.stems)

    def run(self, chunks):
        """chunks: torch float32 (B, channels, chunk_len) -> (B, stems, channels, chunk_len)."""
        import torch

        n = chunks.shape[-1]
        want = (self.frames - 1) * self.stft_kwargs["hop_length"]
        if n < want:  # song shorter than one chunk: pad, then cut back
            chunks = torch.nn.functional.pad(chunks, (0, want - n))
        with torch.no_grad():
            feats, spec = self._features(chunks)
            if n > want or feats.shape[1] != self.frames:
                raise RuntimeError(f"chunk gives {feats.shape[1]} STFT frames, the ONNX model expects {self.frames}")
            mask = self.session.run(["mask"], {"x": feats.numpy()})[0]
            return self._reconstruct(spec, mask, chunks.shape[-1])[..., :n]


def get_runner(model, ckpt: Path, frames: int, provider: str) -> Runner:
    global _runner
    with _lock:
        if _runner is None or _runner.provider != provider:
            _runner = Runner(model, ckpt, frames, provider)
        return _runner


def reset():
    global _runner
    with _lock:
        _runner = None


def current():
    return _runner


def describe() -> dict:
    r = _runner
    if r is None:
        return {}
    d = {"backend": "onnxruntime", "onnx_provider": r.provider, "precision": r.precision,
         "onnx_batch": r.batch, "onnx_setup_s": round(r.load_seconds, 1)}
    if r.selfcheck:
        d["fp16_check_min_db"] = r.selfcheck.get("min_db")
    return d
