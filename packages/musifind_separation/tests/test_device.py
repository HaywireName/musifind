"""Device selection and the DirectML -> CPU fallback, without loading any model."""
import numpy as np
import pytest

from musifind_separation import device as D
from musifind_separation import roformer


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("MUSIFIND_DEVICE", "MUSIFIND_PRECISION", "MUSIFIND_TORCH_COMPILE"):
        monkeypatch.delenv(k, raising=False)
    D._forced_cpu = False
    D.device.cache_clear()
    yield
    D._forced_cpu = False
    D.device.cache_clear()
    roformer._sep = None


def test_cpu_defaults_to_fp32(monkeypatch):
    monkeypatch.setenv("MUSIFIND_DEVICE", "cpu")
    assert D.device() == "cpu"
    monkeypatch.setenv("MUSIFIND_PRECISION", "fp16")
    assert D.precision() == "fp32"


def test_bad_values_rejected(monkeypatch):
    monkeypatch.setenv("MUSIFIND_PRECISION", "fp8")
    with pytest.raises(ValueError):
        D.precision()


def test_directml_requested_but_missing(monkeypatch):
    monkeypatch.setenv("MUSIFIND_DEVICE", "directml")
    monkeypatch.setattr(D, "_directml_available", lambda: False)
    with pytest.raises(RuntimeError):
        D.device()


def test_directml_failure_falls_back_to_cpu(monkeypatch):
    monkeypatch.setenv("MUSIFIND_DEVICE", "directml")
    monkeypatch.setattr(D, "_directml_available", lambda: True)
    assert D.device() == "directml"
    assert D.precision() == "fp32"

    class Broken:
        def separate_numpy(self, *a):
            raise RuntimeError("op not supported on DirectML")

    class Works:
        def separate_numpy(self, audio, sr):
            return {f"({s.title()})": audio for s in roformer.SOURCES}

    calls = []

    def fake_get():
        calls.append(D.device())
        return Broken() if D.device() == "directml" else Works()

    monkeypatch.setattr(roformer, "_get_separator", fake_get)
    x = np.zeros((2, 1000), np.float32)
    stems = roformer.separate(x, 44100)
    assert set(stems) == set(roformer.SOURCES)
    assert calls == ["directml", "cpu"]
    assert D.device() == "cpu"


def test_cpu_auto_precision_follows_native_bf16(monkeypatch):
    monkeypatch.setenv("MUSIFIND_DEVICE", "cpu")
    monkeypatch.setattr(D, "cpu_native_bf16", lambda: True)
    assert D.precision() == "bf16"
    monkeypatch.setattr(D, "cpu_native_bf16", lambda: False)
    assert D.precision() == "fp32"
    monkeypatch.setenv("MUSIFIND_PRECISION", "bf16")
    assert D.precision() == "bf16"  # explicit request is honoured on the CPU
    monkeypatch.setenv("MUSIFIND_PRECISION", "fp32")
    monkeypatch.setattr(D, "cpu_native_bf16", lambda: True)
    assert D.precision() == "fp32"


def test_bf16_never_used_on_gpu(monkeypatch):
    monkeypatch.setenv("MUSIFIND_DEVICE", "directml")
    monkeypatch.setattr(D, "_directml_available", lambda: True)
    monkeypatch.setattr(D, "cpu_native_bf16", lambda: True)
    assert D.precision() == "fp32"
    monkeypatch.setenv("MUSIFIND_PRECISION", "bf16")
    assert D.precision() == "fp32"
