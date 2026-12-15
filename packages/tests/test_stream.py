"""Streaming transcription tests. Run: python -m pytest -q -s tests/test_stream.py
Needs the shared test set at $MUSIFIND_TESTDATA for the data tests (default
/mnt/project-files/musifind/testdata). -s shows the measured F1 and timing numbers."""
import json
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from musifind_transcribe import transcribe, TranscriptionError  # noqa: E402
from musifind_transcribe import stream  # noqa: E402
from tests.check_musicxml import check  # noqa: E402

TD = os.environ.get("MUSIFIND_TESTDATA", "/mnt/project-files/musifind/testdata")
SONG = os.path.join(TD, "rock_132bpm")
needs_data = pytest.mark.skipif(not os.path.isdir(SONG), reason="shared test set not found")


def _fake_grid(bpm=120.0, bpb=4, duration=30.0, t0=0.05):
    """A grid shaped like prepare_grid's output, without audio."""
    ibi = 60.0 / bpm
    beats = list(np.arange(t0 - 2 * bpb * ibi, duration + 3 * bpb * ibi, ibi))
    bar0 = int(np.argmin(np.abs(np.array(beats) - t0)))
    bar_times = []
    for i in range(bar0, len(beats), bpb):
        bar_times.append(beats[i])
        if beats[i] >= duration:
            break
    return {"tempo_bpm": bpm, "beats_per_bar": bpb, "time_signature": f"{bpb}/4", "phase": bar0 % bpb,
            "beats": beats, "bar0": bar0, "bar_times": bar_times, "duration_s": duration,
            "beat_tracking": {"method": "fake", "bar1_time": t0}, "guesses": [], "warnings": []}


def _fake_events(grid, instrument):
    """One event per beat across the whole song (notes ring for 3 beats to cross bar lines)."""
    ibi = 60.0 / grid["tempo_bpm"]
    out = []
    for i, t in enumerate(np.arange(grid["bar_times"][0], grid["duration_s"] - 0.1, ibi)):
        if instrument == "drums":
            out.append({"kind": "drum", "onset": float(t), "component": ("kick", "snare")[i % 2],
                        "velocity": 90, "confidence": 0.9, "flags": []})
        else:
            p = [52, 55, 59, 64, 67][i % 5] if instrument == "guitar" else [48, 60, 64, 67, 72][i % 5]
            out.append({"kind": "note", "onset": float(t), "offset": float(t + 3 * ibi), "pitch": p,
                        "velocity": 90, "confidence": 0.9, "flags": []})
    return out


def _measures(xml):
    root = ET.fromstring(xml.split("?>", 1)[1].split(">", 1)[1])
    return root.findall(".//measure")


def _check_xml(xml):
    with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=False) as f:
        f.write(xml)
    try:
        return check(f.name)
    finally:
        os.unlink(f.name)


# ----------------------------------------------------------------------------- (a)
@pytest.mark.parametrize("bpm,bpb,dur", [(120, 4, 30.0), (84, 3, 26.0), (132, 4, 7.0), (60, 4, 181.3)])
def test_segment_bars_cover_song_with_whole_bars(bpm, bpb, dur):
    g = _fake_grid(bpm, bpb, dur)
    n = len(g["bar_times"]) - 1
    segs = stream.segment_bars(g, 8.0)
    assert segs[0]["bar_from"] == 1 and segs[-1]["bar_to"] == n
    assert segs[0]["start_s"] == 0.0 and abs(segs[-1]["end_s"] - dur) < 1e-3
    for a, b in zip(segs, segs[1:]):
        assert b["bar_from"] == a["bar_to"] + 1          # whole bars, no gap, no overlap
        assert b["start_s"] == a["end_s"]
    for i, s in enumerate(segs):
        assert s["index"] == i
        if 1 < s["bar_from"]:
            assert abs(s["start_s"] - g["bar_times"][s["bar_from"] - 1]) < 1e-3   # starts on a bar line
        if len(segs) > 1:
            assert 3.0 <= s["end_s"] - s["start_s"] <= 14.0
    # every measure is ready once all segments are covered
    assert stream.ready_measures(g, [(s["start_s"], s["end_s"]) for s in segs]) == list(range(1, n + 1))


@needs_data
def test_prepare_grid_is_json_safe_and_reaches_the_end():
    g = stream.prepare_grid(os.path.join(SONG, "mix.wav"))
    json.dumps(g)
    assert abs(g["tempo_bpm"] - 132) < 3 and g["beats_per_bar"] == 4
    bt = g["bar_times"]
    assert bt[0] <= 0.25 and bt[-1] >= g["duration_s"] and bt[-2] < g["duration_s"]
    assert all(b > a for a, b in zip(bt, bt[1:]))
    segs = stream.segment_bars(g)
    assert segs[-1]["bar_to"] == len(bt) - 1


# ----------------------------------------------------------------------------- (b)
@pytest.mark.parametrize("instrument", ["guitar", "piano", "drums"])
def test_assemble_half_covered_marks_pending_measures(instrument):
    g = _fake_grid(120, 4, 32.0)
    total = len(g["bar_times"]) - 1
    segs = stream.segment_bars(g, 8.0)
    done = segs[::2]                                   # every other segment
    covered = [(s["start_s"], s["end_s"]) for s in done]
    expect = sorted(m for s in done for m in range(s["bar_from"], s["bar_to"] + 1))
    events = [e for e in _fake_events(g, instrument)
              if any(a <= e["onset"] < b for a, b in covered)]
    r = stream.assemble(instrument, g, events, covered)
    assert r["measures"] == {"total": total, "ready": expect}
    assert r["is_simulated"] is False and r["time_signature"] == "4/4"
    for k in ("musicxml", "musicxml_tab", "notes", "drum_events", "tempo_bpm", "key", "warnings",
              "guesses", "summary", "engine", "removed"):
        assert k in r, k
    pending = set(range(1, total + 1)) - set(expect)
    starts = {m for m in pending if m - 1 not in pending}
    for key in ("musicxml", "musicxml_tab"):
        xml = r[key]
        if not xml:
            continue
        n_notes, errs = _check_xml(xml)
        assert not errs, errs[:3]
        assert n_notes > 0
        ms = _measures(xml)
        assert [int(m.get("number")) for m in ms] == list(range(1, total + 1))
        for m in ms:
            num = int(m.get("number"))
            notes = m.findall("note")
            words = [w.text for w in m.iter("words")]
            if num in pending:
                assert notes and all(n.find("rest") is not None and n.get("print-object") == "no"
                                     for n in notes), num
                assert words == (["Not transcribed yet"] if num in starts else [])
            else:
                assert not words
                assert any(n.find("rest") is None for n in notes), num   # real notes present
    # nothing was invented in pending time
    times = [n["start"] for n in r["notes"]] + [e["time"] for e in r["drum_events"]]
    assert all(any(a <= t < b for a, b in covered) for t in times)


def test_assemble_empty_and_final_rules():
    g = _fake_grid(100, 3, 20.0)
    total = len(g["bar_times"]) - 1
    r = stream.assemble("piano", g, [], [])            # first partial: nothing transcribed
    assert r["measures"] == {"total": total, "ready": []}
    assert len(_measures(r["musicxml"])) == total
    assert not _check_xml(r["musicxml"])[1]
    assert r["musicxml"].count("Not transcribed yet") == 1
    with pytest.raises(TranscriptionError) as e:
        stream.assemble("piano", g, [], [(0, 20.0)], final=True)
    assert e.value.code == "too_few_events"


# ----------------------------------------------------------------------------- (c) + (d)
def _run_streamed(instrument, song_dir, workers=4, target_s=8.0):
    from tests.evaluate import note_scores  # noqa: F401  (import check)
    g = stream.prepare_grid(os.path.join(song_dir, "mix.wav"))
    segs = stream.segment_bars(g, target_s)
    tmp = tempfile.mkdtemp()

    def one(seg):
        a = stream.cut_segment(os.path.join(song_dir, f"{instrument}.wav"), seg,
                               os.path.join(tmp, f"seg{seg['index']}.wav"))
        return stream.detect_segment(instrument, a["stem_wav"], a["offset_s"], a["keep_from_s"],
                                     a["keep_to_s"])
    with ThreadPoolExecutor(workers) as ex:            # also exercises concurrent detection
        outs = list(ex.map(one, segs))
    events = [e for o in outs for e in o["events"]]
    covered = [(s["start_s"], s["end_s"]) for s in segs]
    return g, segs, outs, stream.assemble(instrument, g, events, covered, final=True)


@needs_data
def test_streamed_matches_transcribe_f1():
    from tests.evaluate import note_scores
    truth = json.load(open(os.path.join(SONG, "truth.json")))
    ref = truth["instruments"]["guitar"]
    g, segs, outs, rs = _run_streamed("guitar", SONG)
    rb = transcribe("guitar", os.path.join(SONG, "guitar.wav"), mix_wav=os.path.join(SONG, "mix.wav"))
    fs, fb = note_scores(ref, rs["notes"])["F"], note_scores(ref, rb["notes"])["F"]
    print(f"\n[stream] rock_132bpm guitar ({rs['engine'].get('model')}): note F1 streamed {fs:.3f} "
          f"vs transcribe() {fb:.3f}; notes {len(rs['notes'])} vs {len(rb['notes'])}")
    assert abs(fs - fb) <= 0.03
    assert rs["measures"]["ready"] == list(range(1, rs["measures"]["total"] + 1))
    assert "Not transcribed yet" not in rs["musicxml"]
    for key in ("musicxml", "musicxml_tab"):
        assert not _check_xml(rs[key])[1]


@needs_data
@pytest.mark.parametrize("instrument", ["guitar", "piano", "drums"])
def test_timing_per_segment(instrument):
    g = stream.prepare_grid(os.path.join(SONG, "mix.wav"))
    t = time.time()
    g = stream.prepare_grid(os.path.join(SONG, "mix.wav"))
    t_grid = time.time() - t
    seg = stream.segment_bars(g, 8.0)[1]
    with tempfile.TemporaryDirectory() as d:
        a = stream.cut_segment(os.path.join(SONG, f"{instrument}.wav"), seg, os.path.join(d, "s.wav"))
        stream.detect_segment(instrument, **a)          # warm-up: model load
        t = time.time()
        o = stream.detect_segment(instrument, **a)
        t_det = time.time() - t
    t = time.time()
    r = stream.assemble(instrument, g, o["events"], [(seg["start_s"], seg["end_s"])])
    t_asm = time.time() - t
    print(f"\n[stream] {instrument} ({o['engine'].get('model')}): grid {t_grid:.2f}s, "
          f"detect {seg['end_s'] - seg['start_s']:.1f}s segment {t_det:.2f}s, assemble {t_asm:.3f}s, "
          f"{len(o['events'])} events, ready {r['measures']['ready']}")
    assert t_asm < 1.0
