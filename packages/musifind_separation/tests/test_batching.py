"""Chunk batching in roformer._streaming_demix, with a tiny fake model (no weights needed)."""
import types

import numpy as np
import pytest
import torch

from musifind_separation import roformer


class FakeModel(torch.nn.Module):
    """Per-sample, position-dependent output so wrong chunk bookkeeping shows up."""

    def __init__(self, n_inst=2, fail_above=None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))
        self.n_inst, self.fail_above, self.calls = n_inst, fail_above, []

    def forward(self, x):  # (B, 2, n) -> (B, n_inst, 2, n)
        self.calls.append(x.shape[0])
        if self.fail_above and x.shape[0] > self.fail_above:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return torch.stack([x * (k + 1) + torch.tanh(x.cumsum(-1)) for k in range(self.n_inst)], 1)


def fake_self(model, chunk=1000):
    cfg = types.SimpleNamespace(
        inference=types.SimpleNamespace(dim_t=chunk // 10 + 1),
        model=types.SimpleNamespace(stft_hop_length=10),
        audio=types.SimpleNamespace(hop_length=10),
        training=types.SimpleNamespace(instruments=["a", "b"]))
    s = types.SimpleNamespace(pitch_shift=0, override_model_segment_size=False, segment_size=None,
                              model_data_cfgdict=cfg, model_run=model)
    from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator
    s._roformer_chunk_starts = MDXCSeparator._roformer_chunk_starts
    s._run_roformer_model = lambda part: model(part.unsqueeze(0))[0]
    return s


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    roformer._batch.clear()
    monkeypatch.setenv("MUSIFIND_OVERLAP", "2")
    yield
    roformer._batch.clear()


def run(monkeypatch, batch, model, n=5300, workers="1"):
    monkeypatch.setenv("MUSIFIND_BATCH", str(batch))
    monkeypatch.setenv("MUSIFIND_SEP_WORKERS", workers)
    x = np.random.default_rng(0).standard_normal((2, n)).astype(np.float32) * 0.1
    parts = []
    roformer._tls.on_partial = lambda final, snap: parts.append((final, snap(final)["a"].shape))
    try:
        out = roformer._streaming_demix(fake_self(model), x)
    finally:
        roformer._tls.on_partial = None
    return out, parts


def test_batches_give_same_result(monkeypatch):
    ref, _ = run(monkeypatch, 1, FakeModel())
    roformer._batch.clear()
    m = FakeModel()
    out, parts = run(monkeypatch, 4, m)
    assert max(m.calls) == 4
    for k in ref:
        np.testing.assert_allclose(out[k], ref[k], rtol=1e-5, atol=1e-6)
    finals = [p[0] for p in parts]
    assert finals == sorted(finals) and finals[-1] == 5300  # finished prefix only grows


def test_out_of_memory_halves_batch(monkeypatch):
    ref, _ = run(monkeypatch, 1, FakeModel())
    roformer._batch.clear()
    m = FakeModel(fail_above=2)
    out, _ = run(monkeypatch, 8, m)
    assert m.calls[:3] == [8, 4, 2]
    assert roformer._batch["cpu"] == 2
    for k in ref:
        np.testing.assert_allclose(out[k], ref[k], rtol=1e-5, atol=1e-6)


def test_cpu_workers_same_result(monkeypatch):
    ref, _ = run(monkeypatch, 1, FakeModel())
    out, parts = run(monkeypatch, 1, FakeModel(), workers="3")
    for k in ref:
        np.testing.assert_allclose(out[k], ref[k], rtol=1e-5, atol=1e-6)
    assert [p[0] for p in parts] == sorted(p[0] for p in parts)


def test_short_song_single_chunk(monkeypatch):
    out, _ = run(monkeypatch, 4, FakeModel(), n=700)
    assert out["a"].shape == (2, 700)


def test_bad_settings(monkeypatch):
    monkeypatch.setenv("MUSIFIND_BATCH", "0")
    with pytest.raises(ValueError):
        roformer.batch_size_setting()
    monkeypatch.setenv("MUSIFIND_SEP_WORKERS", "x")
    with pytest.raises(ValueError):
        roformer.cpu_workers()
