"""Fast checks for input validation and typed errors (no model inference).
run: python -m pytest musifind_separation/tests -q"""
import subprocess
import numpy as np
import pytest
import soundfile as sf

from musifind_separation import isolate, analyze_presence, SeparationError, AudioError, probe


def test_missing_file(tmp_path):
    with pytest.raises(AudioError) as e:
        probe(tmp_path / "nope.mp3")
    assert e.value.code == "not_found"


def test_not_audio(tmp_path):
    f = tmp_path / "fake.mp3"
    f.write_bytes(b"this is not an mp3" * 100)
    with pytest.raises(AudioError) as e:
        probe(f)
    assert e.value.code in ("unreadable", "no_audio")


def test_empty(tmp_path):
    f = tmp_path / "empty.mp3"
    f.write_bytes(b"")
    with pytest.raises(AudioError) as e:
        probe(f)
    assert e.value.code == "empty_file"


def test_silent_rejected(tmp_path):
    f = tmp_path / "silent.wav"
    sf.write(f, np.zeros((44100 * 3, 2), np.float32), 44100)
    with pytest.raises(SeparationError) as e:
        isolate(f, "guitar", tmp_path / "cache")
    assert e.value.code == "silent"


def test_bad_instrument(tmp_path):
    with pytest.raises(SeparationError) as e:
        isolate("x.mp3", "violin", tmp_path)
    assert e.value.code == "bad_instrument"
    assert "guitar" in e.value.user_message


def test_bad_quality(tmp_path):
    with pytest.raises(SeparationError) as e:
        isolate("x.mp3", "drums", tmp_path, quality="ultra")
    assert e.value.code == "bad_quality"


def test_probe_mp3_metadata(tmp_path):
    w = tmp_path / "tone.wav"
    t = np.arange(44100 * 2) / 44100
    sf.write(w, np.stack([np.sin(2 * np.pi * 440 * t)] * 2, 1).astype(np.float32) * 0.3, 44100)
    m = tmp_path / "tone.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(w), "-b:a", "192k", str(m)], check=True)
    info = probe(m)
    assert info.codec == "mp3" and info.channels == 2 and info.sample_rate == 44100
    assert 1.9 < info.duration_s < 2.2
