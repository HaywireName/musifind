"""Pipeline tests. Run: python -m pytest -q tests/test_pipeline.py
Needs the shared test set at $MUSIFIND_TESTDATA (default /mnt/project-files/musifind/testdata)."""
import os
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from musifind_transcribe import transcribe, TranscriptionError  # noqa: E402
from musifind_transcribe import musicxml  # noqa: E402
from musifind_transcribe.musicxml import Head  # noqa: E402
from tests.check_musicxml import check  # noqa: E402

TD = os.environ.get("MUSIFIND_TESTDATA", "/mnt/project-files/musifind/testdata")
SONG = os.path.join(TD, "rock_132bpm")
needs_data = pytest.mark.skipif(not os.path.isdir(SONG), reason="shared test set not found")


def _dominance(stem, mix, hop=0.02):
    """Simulate the isolation step's curve: stem energy share of the mix per 20 ms."""
    s, sr = sf.read(stem, always_2d=True)
    m, _ = sf.read(mix, always_2d=True)
    n = int(hop * sr)
    k = min(len(s), len(m)) // n
    es = (s[: k * n].mean(1).reshape(k, n) ** 2).mean(1)
    em = (m[: k * n].mean(1).reshape(k, n) ** 2).mean(1)
    return {"hop_s": hop, "values": np.clip(es / (em + 1e-12), 0, 1).tolist()}


def test_silent_stem_raises():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "silent.wav")
        sf.write(p, np.zeros((44100 * 3, 2)), 44100)
        with pytest.raises(TranscriptionError) as e:
            transcribe("guitar", {"stem_wav": p})
        assert e.value.code == "silent_stem"


def test_missing_stem_raises():
    with pytest.raises(TranscriptionError):
        transcribe("piano", {"stem_wav": "/nonexistent.wav"})


def test_noise_only_does_not_invent_a_score():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "noise.wav")
        sf.write(p, 0.001 * rng.normal(size=(44100 * 4, 2)), 44100)
        with pytest.raises(TranscriptionError):
            transcribe("piano", {"stem_wav": p})


def test_pieces_fill_bar():
    for start in range(16):
        for dur in range(1, 40):
            ps = musicxml._pieces(start, dur)
            assert sum(d for _, d in ps) == dur
            for s, d in ps:   # no piece crosses a bar line
                assert (s % 16) + d <= 16


@needs_data
@pytest.mark.parametrize("inst", ["guitar", "piano", "drums"])
def test_contract_and_valid_xml(inst):
    progress = []
    r = transcribe(inst, {"stem_wav": os.path.join(SONG, f"{inst}.wav")},
                   mix_wav=os.path.join(SONG, "mix.wav"), progress=lambda f, m: progress.append(f))
    for k in ("instrument", "source", "tempo_bpm", "time_signature", "key", "notes", "drum_events",
              "pedal", "removed", "musicxml", "musicxml_tab", "overall_harmony", "warnings", "guesses"):
        assert k in r, k
    assert r["is_simulated"] is False
    assert progress == sorted(progress) and progress[-1] == 1.0
    with tempfile.TemporaryDirectory() as d:
        for key in ("musicxml", "musicxml_tab"):
            if r[key]:
                p = os.path.join(d, key + ".xml")
                open(p, "w").write(r[key])
                n, errs = check(p)
                assert not errs, errs[:3]
                assert n > 0
    if inst == "guitar":
        assert all(n["string"] in range(1, 7) and 0 <= n["fret"] <= 22 for n in r["notes"])
        # tab and standard notation carry exactly the same notes
        a = ET.fromstring(r["musicxml"].split("?>", 1)[1].split(">", 1)[1])
        b = ET.fromstring(r["musicxml_tab"].split("?>", 1)[1].split(">", 1)[1])
        pa = [(x.findtext("step"), x.findtext("octave")) for x in a.iter("pitch")]
        pb = [(x.findtext("step"), x.findtext("octave")) for x in b.iter("pitch")]
        assert pa == pb
    if inst == "drums":
        assert r["drum_events"] and not r["notes"]


@needs_data
def test_dominance_curve_keeps_quiet_instrument():
    """Piano is quiet in the rock mix; its dominance is low but its notes are real and
    must survive the curve (regression: a 0.15 gate used to delete most of them)."""
    stem = os.path.join(SONG, "piano.wav")
    dom = _dominance(stem, os.path.join(SONG, "mix.wav"))
    plain = transcribe("piano", {"stem_wav": stem}, mix_wav=os.path.join(SONG, "mix.wav"))
    with_curve = transcribe("piano", {"stem_wav": stem, "dominance": dom},
                            mix_wav=os.path.join(SONG, "mix.wav"))
    assert len(with_curve["notes"]) >= 0.95 * len(plain["notes"])


def test_pedal_marks_written():
    chords = musicxml.build_chords([(0, 8, Head(pitch=48)), (8, 8, Head(pitch=43))])
    d = '<direction placement="below"><direction-type><pedal type="{t}" line="yes"/></direction-type><staff>{{staff}}</staff></direction>'
    xml, _ = musicxml.write_score(
        title="t", part_name="Piano", fifths=0, tempo_bpm=100,
        staves=[{"clef": ("G", 2, 0), "kind": "pitched", "chords": []},
                {"clef": ("F", 4, 0), "kind": "pitched", "chords": chords,
                 "directions": [(0, d.format(t="start")), (12, d.format(t="stop"))]}])
    assert xml.count("<pedal") == 2 and "<staff>2</staff></direction>" in xml


@needs_data
def test_not_detected_status_raises():
    with pytest.raises(TranscriptionError) as e:
        transcribe("piano", {"stem_wav": os.path.join(SONG, "piano.wav"), "status": "not_detected"})
    assert e.value.code == "not_detected"


@needs_data
def test_cross_stem_check_keeps_clean_stem():
    """A clean piano stem checked against the guitar stem should lose (almost) nothing."""
    r = transcribe("piano", {"stem_wav": os.path.join(SONG, "piano.wav"),
                             "other_stems": {"guitar": os.path.join(SONG, "guitar.wav")}},
                   mix_wav=os.path.join(SONG, "mix.wav"))
    assert r["source"]["cross_stem_checked_against"] == ["guitar"]
    assert r["removed"].get("flagged_louder_in_guitar_stem", 0) <= 2
    assert len(r["notes"]) >= 70   # flag-only: nothing is deleted
