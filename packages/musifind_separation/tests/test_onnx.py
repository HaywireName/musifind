"""ONNX export of BS-RoFormer (tiny random model, CPU only): same output as PyTorch, fp16 graph
loads, the fp16 self-check, and the chunk loop with the ONNX runner.

run: python -m pytest musifind_separation/tests/test_onnx.py -q
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
bsr = pytest.importorskip("audio_separator.separator.uvr_lib_v5.roformer.bs_roformer")

from musifind_separation import roformer as R  # noqa: E402
from musifind_separation import roformer_onnx as O  # noqa: E402

FRAMES = 21  # STFT frames per chunk -> chunk = 512 * 20 samples
BANDS = tuple([8] * 8 + [16] * 4 + [32] * 4 + [769])  # sums to 1025


def tiny_model(seed=0):
    torch.manual_seed(seed)
    R._install_fast_rotary()  # the export uses the same rotary tables as the fast path
    m = bsr.BSRoformer(dim=32, depth=2, stereo=True, num_stems=3, time_transformer_depth=1,
                       freq_transformer_depth=1, freqs_per_bands=BANDS, dim_head=16, heads=2,
                       flash_attn=True, mask_estimator_depth=2, mlp_expansion_factor=2)
    return m.eval()


@pytest.fixture
def ckpt(tmp_path):
    p = tmp_path / "tiny.ckpt"
    p.write_bytes(b"x" * 100)  # only name and size key the ONNX cache
    return p


def audio(n, seed=1):
    return torch.from_numpy(np.random.default_rng(seed).standard_normal((1, 2, n)).astype(np.float32) * 0.3)


def test_fp32_onnx_matches_torch(ckpt, monkeypatch):
    monkeypatch.setenv("MUSIFIND_ONNX_PRECISION", "fp32")
    m = tiny_model()
    r = O.Runner(m, ckpt, FRAMES, "CPUExecutionProvider")
    n = 512 * (FRAMES - 1)
    x = audio(n)
    with torch.no_grad():
        ref = m(x)
    out = r.run(x)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-4), float((out - ref).abs().max())
    assert O._cache_path(ckpt, "fp32").exists()


def test_short_audio_is_padded(ckpt, monkeypatch):
    monkeypatch.setenv("MUSIFIND_ONNX_PRECISION", "fp32")
    r = O.Runner(tiny_model(), ckpt, FRAMES, "CPUExecutionProvider")
    out = r.run(audio(3000))
    assert out.shape == (1, 3, 2, 3000) and torch.isfinite(out).all()


def test_fp16_graph_exports_and_is_close(ckpt, monkeypatch):
    m = tiny_model()
    monkeypatch.setenv("MUSIFIND_ONNX_PRECISION", "fp32")
    ref = O.Runner(m, ckpt, FRAMES, "CPUExecutionProvider").run(audio(512 * (FRAMES - 1)))
    monkeypatch.setenv("MUSIFIND_ONNX_PRECISION", "fp16")
    r = O.Runner(m, ckpt, FRAMES, "CPUExecutionProvider")
    assert r.precision == "fp16" and O._cache_path(ckpt, "fp16").exists()
    out = r.run(audio(512 * (FRAMES - 1)))
    db = O._agreement(ref[0].numpy(), out[0].numpy())
    assert min(db) > 25, db


def test_selfcheck_falls_back_to_fp32(ckpt, monkeypatch):
    """Pretend the GPU is the CPU provider and its fp16 is bad: the runner must pick fp32."""
    m = tiny_model()
    monkeypatch.delenv("MUSIFIND_ONNX_PRECISION", raising=False)
    monkeypatch.setattr(O, "gpu_name", lambda: "Test GPU")
    real_session = O._session
    monkeypatch.setattr(O, "_session", lambda path, on_gpu: real_session(path, False))
    monkeypatch.setattr(O, "SELFCHECK_MIN_DB", 1000.0)
    r = O.Runner(m, ckpt, FRAMES, "DmlExecutionProvider")
    assert r.selfcheck and not r.selfcheck["passed"]
    assert r.precision == "fp32"
    cache = ckpt.with_name("tiny.musifind-fp16-check.json")
    assert cache.exists()
    monkeypatch.setattr(O, "SELFCHECK_MIN_DB", 0.0)
    r2 = O.Runner(m, ckpt, FRAMES, "DmlExecutionProvider")  # cached result is reused
    assert r2.precision == "fp32"


def test_export_needs_no_onnxscript(ckpt, monkeypatch):
    """The TorchScript exporter needs the onnx package (listed in requirements) but not onnxscript."""
    import sys
    monkeypatch.setitem(sys.modules, "onnxscript", None)
    p = O.export(tiny_model(), ckpt, FRAMES, 1025 * 2 * 2, "fp32")
    assert p.exists() and p.stat().st_size > 0


def test_test_signal_is_deterministic():
    a, b = O.test_signal(44100), O.test_signal(44100)
    assert np.array_equal(a, b) and a.shape == (2, 44100) and np.abs(a).max() <= 0.8 + 1e-6
