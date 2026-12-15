"""fastpath.apply() must not change BS-RoFormer's output (small random model, no weights)."""
import copy

import pytest
import torch

br = pytest.importorskip("audio_separator.separator.uvr_lib_v5.roformer.bs_roformer")
from musifind_separation import fastpath  # noqa: E402
from musifind_separation.roformer import _install_fast_rotary  # noqa: E402


def _model():
    torch.manual_seed(0)
    m = br.BSRoformer(dim=32, depth=2, stereo=True, num_stems=3, time_transformer_depth=1,
                      freq_transformer_depth=1, freqs_per_bands=(2,) * 8 + (4,) * 8 + (48,) * 4 + (785,),
                      dim_head=16, heads=2, stft_n_fft=2048, stft_hop_length=512, stft_win_length=2048,
                      mask_estimator_depth=2, flash_attn=True)
    for p in m.parameters():  # RMSNorm gains start at 1; randomise so folding is really tested
        p.data += 0.1 * torch.randn_like(p)
    return m.eval()


def test_fastpath_is_exact():
    _install_fast_rotary()
    a = _model()
    b = copy.deepcopy(a)
    assert fastpath.apply(b)
    assert fastpath.apply(b)  # idempotent
    x = 0.1 * torch.randn(1, 2, 512 * 40)
    with torch.inference_mode():
        ya, yb = a(x), b(x)
    assert ya.shape == yb.shape
    err = (ya - yb).abs().max().item()
    assert err <= 1e-4 * max(1.0, ya.abs().max().item()), err


def test_fastpath_bf16_runs():
    _install_fast_rotary()
    a = _model()
    b = copy.deepcopy(a)
    fastpath.apply(b)
    x = 0.1 * torch.randn(1, 2, 512 * 40)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        y = b(x)
    assert torch.isfinite(y.float()).all()
