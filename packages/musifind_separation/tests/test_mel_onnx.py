"""ONNX export of Mel-Band RoFormer (tiny random model, CPU only): the ONNX runner with
the band gather/scatter in PyTorch gives the same output as the PyTorch model.

run: python -m pytest musifind_separation/tests/test_mel_onnx.py -q
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
mbr = pytest.importorskip("audio_separator.separator.uvr_lib_v5.roformer.mel_band_roformer")

from musifind_separation import melroformer_onnx as M  # noqa: E402
from musifind_separation import roformer_onnx as O  # noqa: E402

HOP = 441
FRAMES = 21


def tiny_model(seed=0, stems=1):
    torch.manual_seed(seed)
    m = mbr.MelBandRoformer(dim=32, depth=2, stereo=True, num_stems=stems, time_transformer_depth=1,
                            freq_transformer_depth=1, num_bands=16, dim_head=16, heads=2,
                            attn_dropout=0.0, ff_dropout=0.0, flash_attn=False, mask_estimator_depth=2,
                            stft_hop_length=HOP)
    return m.eval()


@pytest.fixture
def ckpt(tmp_path):
    p = tmp_path / "tiny_mel.ckpt"
    p.write_bytes(b"x" * 100)  # only name and size key the ONNX cache
    return p


def audio(n, seed=1):
    return torch.from_numpy(np.random.default_rng(seed).standard_normal((1, 2, n)).astype(np.float32) * 0.3)


@pytest.mark.parametrize("stems", [1, 2])
def test_fp32_onnx_matches_torch(ckpt, monkeypatch, stems):
    monkeypatch.setenv("MUSIFIND_ONNX_PRECISION", "fp32")
    m = tiny_model(stems=stems)
    r = M.Runner(m, ckpt, FRAMES, "CPUExecutionProvider")
    x = audio(HOP * (FRAMES - 1))
    with torch.no_grad():
        ref = m(x)
    if stems == 1:
        ref = ref[:, None]
    out = r.run(x)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-4), float((out - ref).abs().max())
    assert M._cache_path(ckpt, "fp32", FRAMES).exists()


def test_short_audio_is_padded(ckpt, monkeypatch):
    monkeypatch.setenv("MUSIFIND_ONNX_PRECISION", "fp32")
    out = M.Runner(tiny_model(), ckpt, FRAMES, "CPUExecutionProvider").run(audio(3000))
    assert out.shape == (1, 1, 2, 3000) and torch.isfinite(out).all()


def test_fp16_graph_is_close(ckpt, monkeypatch):
    m = tiny_model()
    x = audio(HOP * (FRAMES - 1))
    monkeypatch.setenv("MUSIFIND_ONNX_PRECISION", "fp32")
    ref = M.Runner(m, ckpt, FRAMES, "CPUExecutionProvider").run(x)
    monkeypatch.setenv("MUSIFIND_ONNX_PRECISION", "fp16")
    r = M.Runner(m, ckpt, FRAMES, "CPUExecutionProvider")
    assert r.precision == "fp16" and M._cache_path(ckpt, "fp16", FRAMES).exists()
    db = O._agreement(ref[0].numpy(), r.run(x)[0].numpy())
    assert min(db) > 25, db


def test_selfcheck_falls_back_to_fp32(ckpt, monkeypatch):
    """Pretend the GPU is the CPU provider and its fp16 is bad: the runner must pick fp32."""
    monkeypatch.delenv("MUSIFIND_ONNX_PRECISION", raising=False)
    monkeypatch.setattr(O, "gpu_name", lambda: "Test GPU")
    real_session = O._session
    monkeypatch.setattr(O, "_session", lambda path, on_gpu: real_session(path, False))
    monkeypatch.setattr(O, "SELFCHECK_MIN_DB", 1000.0)
    r = M.Runner(tiny_model(), ckpt, FRAMES, "DmlExecutionProvider")
    assert r.precision == "fp32" and r.selfcheck and not r.selfcheck["passed"]
    assert r.run(audio(HOP * (FRAMES - 1))).shape == (1, 1, 2, HOP * (FRAMES - 1))
