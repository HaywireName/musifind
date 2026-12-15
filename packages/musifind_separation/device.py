"""Which device and precision separation runs with.

One place decides this for every model in the package (BS-RoFormer SW through
audio-separator, and the Demucs models), so the result and the benchmark can
report what was actually used.

Environment variables (all optional):

  MUSIFIND_DEVICE     auto (default) | cuda | mps | cpu
                      auto picks CUDA, then Apple MPS, then CPU. "cuda" also covers AMD GPUs
                      through PyTorch's ROCm build (Linux, and Windows 11 for RX 7000/9000),
                      which PyTorch exposes under the same name.
                      "directml" (Windows, experimental) uses any DirectX 12 GPU through
                      torch-directml, e.g. Radeon RX 6000 cards that ROCm does not support.
                      Only the RoFormer transformer runs on the GPU there; its STFT and the
                      Demucs models stay on the CPU. auto picks it after CUDA and MPS when
                      torch-directml is installed. If it fails, separation retries on the CPU.
  MUSIFIND_PRECISION  auto (default) | fp32 | autocast | fp16
                      auto = autocast on CUDA, fp32 elsewhere. autocast runs the big matrix
                      products in half precision and keeps the numerically sensitive parts
                      (STFT, norms, softmax) in fp32. fp16 converts the whole RoFormer to
                      half precision (fastest, largest numeric change). Use the benchmark
                      script to check that the quality difference against fp32 is negligible
                      on your GPU before switching away from the default.
  MUSIFIND_TORCH_COMPILE  0 (default) | 1
                      Compile the RoFormer transformer blocks with torch.compile. Faster after a
                      one-off warm-up per process on Linux. Needs Triton, which PyTorch does not
                      ship for Windows, so it falls back to normal execution there.
"""
from __future__ import annotations

import logging
import os
import platform
import shutil
from functools import lru_cache

log = logging.getLogger("musifind_separation")

DEVICES = ("auto", "cuda", "mps", "directml", "cpu")
PRECISIONS = ("auto", "fp32", "autocast", "fp16")


def _env(name: str, allowed: tuple[str, ...], default: str) -> str:
    v = os.environ.get(name, default).strip().lower() or default
    if v not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)} (got {v!r})")
    return v


def _directml_available() -> bool:
    try:
        import torch_directml
        return bool(torch_directml.is_available())
    except Exception:  # noqa: BLE001 - not installed, or no DirectX 12 device
        return False


_forced_cpu = False


def force_cpu() -> None:
    """Switch to the CPU for the rest of the process (after a GPU backend failed)."""
    global _forced_cpu
    _forced_cpu = True
    device.cache_clear()


@lru_cache(maxsize=1)
def device() -> str:
    """The device separation runs on: 'cuda', 'mps', 'directml' or 'cpu'."""
    import torch

    if _forced_cpu:
        return "cpu"
    want = _env("MUSIFIND_DEVICE", DEVICES, "auto")
    cuda = torch.cuda.is_available()
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if want == "directml":
        if not _directml_available():
            raise RuntimeError("MUSIFIND_DEVICE=directml but torch-directml is not installed or finds no GPU.")
        return "directml"
    if want == "auto" and not cuda and not mps and _directml_available():
        log.warning("Using DirectML (experimental) for separation.")
        return "directml"
    if want == "cuda" and not cuda:
        raise RuntimeError("MUSIFIND_DEVICE=cuda but PyTorch cannot see a CUDA GPU. " + gpu_hint())
    if want == "mps" and not mps:
        raise RuntimeError("MUSIFIND_DEVICE=mps but PyTorch reports Apple MPS as unavailable.")
    if want != "auto":
        dev = want
    else:
        dev = "cuda" if cuda else "mps" if mps else "cpu"
    if dev == "cpu":
        hint = gpu_hint()
        if hint:
            log.warning(hint)
    if dev == "cuda":
        # Fixed-size chunks: let cuDNN pick the fastest kernels once. Results are unchanged.
        torch.backends.cudnn.benchmark = True
    return dev


def precision() -> str:
    """Resolved precision: 'fp32', 'autocast' or 'fp16'."""
    p = _env("MUSIFIND_PRECISION", PRECISIONS, "auto")
    if p == "auto":
        return "autocast" if device() == "cuda" else "fp32"
    if p != "fp32" and device() in ("cpu", "directml"):
        return "fp32"  # CPU: slower and less accurate; DirectML: autocast unsupported
    return p


def torch_compile() -> bool:
    if os.environ.get("MUSIFIND_TORCH_COMPILE", "0").strip() not in ("1", "true", "yes"):
        return False
    if platform.system() == "Windows":
        try:
            import triton  # noqa: F401
        except ImportError:
            log.warning("MUSIFIND_TORCH_COMPILE=1 ignored: Triton is not installed (PyTorch does not ship it for Windows).")
            return False
    return True


def gpu_hint() -> str:
    """Explain the most common reason a present NVIDIA GPU goes unused, or ''."""
    try:
        import torch
    except ImportError:
        return ""
    if torch.cuda.is_available():
        return ""
    if not shutil.which("nvidia-smi"):
        try:
            import torch_directml  # noqa: F401
            if not _directml_available():
                return "torch-directml is installed but finds no DirectX 12 GPU. Update the graphics driver."
        except ImportError:
            pass
        if getattr(torch.version, "hip", None):
            return (f"PyTorch is the AMD ROCm build (HIP {torch.version.hip}) but cannot use the GPU. "
                    "Check that the card is on AMD's supported list and the Adrenalin driver is current.")
        return ""
    if torch.version.cuda is None:
        return ("An NVIDIA GPU is present but the installed PyTorch is the CPU-only build "
                f"({torch.__version__}). Reinstall PyTorch from the CUDA index, e.g. "
                "pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128")
    return (f"PyTorch was built for CUDA {torch.version.cuda} but cannot use the GPU. "
            "Update the NVIDIA driver, or install a PyTorch build for an older CUDA version.")


def describe() -> dict:
    """What separation will run on, for logs, /api/health and the benchmark."""
    import torch

    hip = getattr(torch.version, "hip", None)
    d = {"device": device(), "precision": precision(), "torch_compile": torch_compile(),
         "torch": torch.__version__, "torch_cuda": torch.version.cuda}
    if hip:
        d["torch_rocm"] = hip
    if d["device"] == "directml":
        import torch_directml
        d["gpu_backend"] = "DirectML (experimental)"
        d["gpu"] = torch_directml.device_name(torch_directml.default_device())
    if d["device"] == "cuda":
        d["gpu_backend"] = "ROCm (AMD)" if hip else "CUDA (NVIDIA)"
        props = torch.cuda.get_device_properties(0)
        d["gpu"] = props.name
        d["gpu_memory_gb"] = round(props.total_memory / 2**30, 1)
    try:
        import onnxruntime as ort
        d["onnxruntime_providers"] = ort.get_available_providers()
    except ImportError:
        pass
    hint = gpu_hint()
    if hint:
        d["warning"] = hint
    return d


def empty_cache() -> None:
    """Release cached GPU memory between models (RoFormer then Demucs on an 8 GB card)."""
    try:
        import torch
        if device() == "cuda":
            torch.cuda.empty_cache()
        elif device() == "mps":
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001 - best effort
        pass
