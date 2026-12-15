"""Shared runs, prefetch and early previews, with the model replaced by a fake backend
(no inference). run: python -m pytest musifind_separation/tests -q"""
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from musifind_separation import isolate, prefetch, separate as S
from musifind_separation.roformer import Cancelled

SR = 44100


def song(tmp_path, seconds=70):
    t = np.arange(int(SR * seconds)) / SR
    gtr = 0.3 * np.sin(2 * np.pi * 196 * t) * (np.sin(2 * np.pi * 2 * t) > 0)
    drm = 0.2 * np.random.default_rng(0).standard_normal(t.size) * ((t * 2) % 1 < 0.05)
    mix = np.stack([gtr + drm, gtr + drm]).T.astype(np.float32)
    f = tmp_path / "song.wav"
    sf.write(f, mix, SR, subtype="FLOAT")
    return f


@pytest.fixture
def fake_backend(monkeypatch):
    calls = {"n": 0, "gate": None}

    def run_backend(backend, x, progress, on_partial=None, cancel=None):
        calls["n"] += 1
        n = x.shape[1]
        chunk = 10 * SR
        stems = {k: np.zeros_like(x) for k in ("bass", "other", "vocals", "piano")}
        # The fake "model": the guitar is everything below 1 kHz-ish, drums the rest (good enough).
        stems["guitar"] = x * 0.9
        stems["drums"] = x * 0.1
        for s0 in range(0, n, chunk):
            if calls["gate"] is not None:
                calls["gate"].wait(5)
            if cancel and cancel():
                raise Cancelled()
            final = min(n, s0 + chunk)
            progress(final / n)
            if on_partial:
                on_partial(final, lambda final=final: {k: v[:, :final].copy() for k, v in stems.items()})
            time.sleep(0.01)
        return stems

    monkeypatch.setattr(S, "run_backend", run_backend)
    monkeypatch.setattr(S, "_compute_info", lambda b: {})
    return calls


def test_previews_then_final(tmp_path, fake_backend):
    f = song(tmp_path)
    previews = []
    r = isolate(f, "guitar", tmp_path / "c", on_preview=previews.append)
    assert r.preview_until_s is None and r.status in ("ok", "low_confidence")
    # First preview once 30 s are done (chunk boundary at 30 s), then every >= 60 s;
    # none within 10 s of the end.
    assert [p.preview_until_s for p in previews] == [30.0]
    p = previews[0]
    assert sf.info(p.stem_wav).frames == 30 * SR
    assert sf.info(p.preview_mix_wav).frames == 30 * SR
    assert fake_backend["n"] == 1


def test_prefetch_is_joined_not_repeated(tmp_path, fake_backend):
    f = song(tmp_path)
    gate = threading.Event()
    fake_backend["gate"] = gate
    t = threading.Thread(target=prefetch, args=(f, tmp_path / "c"))
    t.start()
    time.sleep(0.2)
    seen = []
    res = {}
    j = threading.Thread(target=lambda: res.update(r=isolate(f, "drums", tmp_path / "c",
                                                               progress=lambda fr, m: seen.append(fr))))
    j.start()
    end = time.time() + 10  # wait until the job has joined the running prefetch
    while time.time() < end and not any(len(r.listeners) >= 2 for r in list(S._runs.values())):
        time.sleep(0.02)
    gate.set()
    t.join(10)
    j.join(10)
    assert res["r"].status in ("ok", "low_confidence")
    assert fake_backend["n"] == 1  # one model run served both
    assert max(seen) == 1.0 and any(0.05 < x < 0.9 for x in seen)  # the job saw real progress
    # A later instrument reuses the cached stems.
    isolate(f, "guitar", tmp_path / "c")
    assert fake_backend["n"] == 1


def test_cancelled_prefetch_then_job_runs(tmp_path, fake_backend):
    f = song(tmp_path)
    assert prefetch(f, tmp_path / "c", cancel=lambda: True) is False
    r = isolate(f, "guitar", tmp_path / "c")
    assert r.status in ("ok", "low_confidence")
    assert fake_backend["n"] == 2
